"""Границы документов в упакованных окнах (</s>): внимание, DeltaNet, PLE.

Регрессия: окна обучения — случайные срезы сплошного корпуса, где документы
разделены только токеном </s>. Без маски полное внимание и состояние
Gated DeltaNet смешивали соседние (несвязанные) документы, а softmax при
исправленном масштабе размазывался на чужие документы.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from moe_llm.config import ModelConfig
from moe_llm.model import QwenMoE, GatedDeltaNet, doc_conv1d

EOS = 2


def tiny_config(**kw) -> ModelConfig:
    base = dict(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_linear_value_heads=2,
        linear_value_head_dim=32,
        linear_layers_ratio=2,   # full_attention_last=True: слои 1,3 — GQA; 0,2 — DeltaNet
        num_experts=4,
        num_experts_per_tok=2,
        router_top_k=2,
        num_shared_experts=1,
        moe_intermediate_size=32,
        shared_intermediate_size=64,
        num_mtp_layers=0,
        max_position_embeddings=256,
        use_engram=True,
        engram_orders=(2, 3),
        engram_heads_per_order=8,
        engram_head_bucket=64,
        engram_ple_layer=1,
        engram_conv_kernel=4,
    )
    base.update(kw)
    return ModelConfig(**base)


def make_packed(lens, seed=0):
    g = torch.Generator().manual_seed(seed)
    # токены 4..250, чтобы не задеть служебные id и EOS=2
    docs = [torch.randint(4, 250, (n,), generator=g) for n in lens]
    packed = torch.cat([torch.cat((d, torch.tensor([EOS]))) for d in docs])
    return docs, packed


def test_packed_equals_standalone_docs():
    """Упакованное окно с маской == каждый документ отдельно (позиции с 0)."""
    torch.manual_seed(0)
    cfg = tiny_config()
    cfg.validate()
    model = QwenMoE(cfg)
    model.eval()
    docs, packed = make_packed([37, 53, 21])
    with torch.no_grad():
        out = model(packed.unsqueeze(0), use_mtp=False)["logits"][0]
    pos = 0
    max_diff = 0.0
    for d in docs:
        seg = torch.cat((d, torch.tensor([EOS]))).unsqueeze(0)
        with torch.no_grad():
            ref = model(seg, use_mtp=False)["logits"][0]
        L = seg.shape[1]
        max_diff = max(max_diff,
                       (out[pos:pos + L] - ref).abs().max().item())
        pos += L
    assert pos == packed.shape[0]
    print(f"OK: packed == standalone, max_diff={max_diff:.2e}")
    assert max_diff < 1e-4, max_diff


def test_no_cross_document_leak():
    """Правка первого документа не влияет на последний при mask_documents."""
    torch.manual_seed(1)
    docs, packed = make_packed([31, 44, 27], seed=3)
    a = torch.cat((docs[0], torch.tensor([EOS])))
    b = torch.cat((docs[1], torch.tensor([EOS])))
    c = torch.cat((docs[2], torch.tensor([EOS])))
    changed_a = (a.clone() + 1) % 200 + 20  # другие токены, EOS не трогаем
    changed_a[-1] = EOS
    ids1 = packed.unsqueeze(0)
    ids2 = torch.cat((changed_a, b, c)).unsqueeze(0)
    c_start = a.numel() + b.numel()

    for masked, expect_change in ((True, False), (False, True)):
        torch.manual_seed(7)
        cfg = tiny_config(mask_documents=masked)
        model = QwenMoE(cfg)
        model.eval()
        with torch.no_grad():
            o1 = model(ids1, use_mtp=False)["logits"][0]
            o2 = model(ids2, use_mtp=False)["logits"][0]
        diff = (o1[c_start:] - o2[c_start:]).abs().max().item()
        if expect_change:
            assert diff > 1e-5, f"без маски утечки нет?! diff={diff}"
        else:
            assert diff < 1e-6, f"утечка между документами: diff={diff}"
        print(f"OK: mask_documents={masked}, Δ документа 3 = {diff:.2e}")


def test_doc_conv1d_matches_per_document():
    torch.manual_seed(2)
    B, C, T, K, dil = 2, 5, 40, 4, 3
    x = torch.randn(B, C, T)
    w = torch.randn(C, 1, K)
    doc_ids = torch.tensor([
        [0] * 10 + [1] * 15 + [2] * 15,
        [0] * 40,
    ])
    segs_all = [[(0, 10), (10, 25), (25, 40)], [(0, 40)]]
    got = doc_conv1d(x, w, doc_ids, dilation=dil, segments=segs_all)
    ref = torch.empty_like(x)
    pad = (K - 1) * dil
    for b in range(B):
        for s, e in segs_all[b]:
            seg = F.pad(x[b:b + 1, :, s:e], (pad, 0))
            ref[b:b + 1, :, s:e] = F.conv1d(
                seg, w, None, dilation=dil, groups=C)
    err = (got - ref).abs().max().item()
    assert err < 1e-5, err
    # и градиенты (in-place коррекция границ не должна ломать autograd)
    xg = x.detach().double().requires_grad_(True)
    wg = w.detach().double().requires_grad_(True)
    got_g = doc_conv1d(xg, wg, doc_ids, dilation=dil, segments=segs_all)
    g = torch.randn_like(got_g)
    ref_g = torch.empty_like(got_g)
    for b in range(B):
        for s, e in segs_all[b]:
            seg = F.pad(xg[b:b + 1, :, s:e], (pad, 0))
            ref_g[b:b + 1, :, s:e] = F.conv1d(
                seg, wg, None, dilation=dil, groups=C)
    gx, gw = torch.autograd.grad((got_g * g).sum(), (xg, wg))
    rx, rw = torch.autograd.grad((ref_g * g).sum(), (xg, wg))
    gerr = max((gx - rx).abs().max().item(), (gw - rw).abs().max().item())
    assert gerr < 1e-10, gerr
    print(f"OK: doc_conv1d == per-doc conv, max_err={err:.2e}, grad_err={gerr:.2e}")


def test_delta_segments_reset_state():
    """DeltaNet: состояние и conv не переносятся через границу документа."""
    torch.manual_seed(3)
    cfg = tiny_config()
    delta = GatedDeltaNet(cfg)
    delta.eval()
    lens = [9, 6, 9]
    T = sum(lens)
    x = torch.randn(1, T, cfg.hidden_size)
    doc_ids = torch.repeat_interleave(
        torch.arange(len(lens)), torch.tensor(lens)).unsqueeze(0)
    segs = [(0, 9), (9, 15), (15, 24)]
    with torch.no_grad():
        got = delta(x, (doc_ids, [segs]))
        ref = torch.cat([
            delta(x[:, s:e], None) for s, e in segs], dim=1)
    err = (got - ref).abs().max().item()
    print(f"OK: DeltaNet doc_ctx == per-document, max_err={err:.2e}")
    assert err < 1e-5, err

    # независимость последнего документа от первого
    x2 = x.clone()
    x2[:, :9] += 1.0
    with torch.no_grad():
        got2 = delta(x2, (doc_ids, [segs]))
    d = (got[:, 15:] - got2[:, 15:]).abs().max().item()
    # ~1e-6 — округление float32 внутри WY-решателя чанка (exp(-60) ~ 1e-26)
    assert d < 1e-4, d
    print("OK: DeltaNet состояние сбрасывается на границе документа")


def main():
    test_packed_equals_standalone_docs()
    test_no_cross_document_leak()
    test_doc_conv1d_matches_per_document()
    test_delta_segments_reset_state()
    print("ALL OK: document mask")


if __name__ == "__main__":
    main()
