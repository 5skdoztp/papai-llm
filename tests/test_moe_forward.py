"""Групповой проход MoE эквивалентен старому (полный padded-буфер).

Регрессия: чтобы не держать (E*maxc, H) на seq 8192, эксперты считаются
группами. Математика (top-k, capacity/drop, веса, shared) не должна меняться.
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig
from moe_llm.model import MoEBlock


def tiny_cfg(chunk=3, down_chunk=0):
    return ModelConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_linear_value_heads=4,
        linear_value_head_dim=8,
        linear_layers_ratio=2,
        num_experts=8,
        num_experts_per_tok=2,
        router_top_k=2,
        num_shared_experts=1,
        moe_intermediate_size=16,
        shared_intermediate_size=24,
        num_mtp_layers=0,
        moe_capacity_factor=2.0,
        moe_expert_chunk=chunk,
        moe_down_chunk=down_chunk,
    )


def reference(block, x):
    """Старая реализация: один padded-буфер на всех экспертов."""
    cfg = block.cfg
    B, T, H = x.shape
    n = B * T
    k = cfg.router_top_k
    x2d = x.reshape(n, H)
    logits = block.router(x2d).float()
    scores = torch.sigmoid(logits) + block.router_bias.float()
    ids = scores.topk(k, dim=-1).indices
    w = torch.softmax(logits.gather(-1, ids), dim=-1)
    w = w / w.sum(-1, keepdim=True)
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    sid = flat[order]
    counts = torch.bincount(sid, minlength=cfg.num_experts)
    maxc = int(counts.max().item())
    cap = max(1, int(cfg.moe_capacity_factor * n * k / cfg.num_experts))
    if maxc > cap:
        starts0 = counts.cumsum(0) - counts
        pos0 = torch.arange(flat.numel()) - starts0.repeat_interleave(counts)
        keep = pos0 < cap
        order, sid = order[keep], sid[keep]
        counts = counts.clamp_max(cap)
        maxc = cap
    starts = counts.cumsum(0) - counts
    pos = torch.arange(sid.numel()) - starts.repeat_interleave(counts)
    slot = sid * maxc + pos
    src = order.div(k, rounding_mode="floor")
    rep = x2d[src]
    ws = w.reshape(-1)[order]
    padded = rep.new_zeros(cfg.num_experts * maxc, H)
    padded[slot] = rep
    out = block.experts(padded.view(cfg.num_experts, maxc, H)).view(
        cfg.num_experts * maxc, H
    )
    out = (out[slot] * ws.unsqueeze(-1)).to(x2d.dtype)
    acc = torch.zeros_like(x2d)
    acc.index_add_(0, src, out)
    for e in block.shared:
        acc = acc + e(x2d)
    return acc.view(B, T, H)


def check(train: bool, chunk=3, down_chunk=0):
    torch.manual_seed(0)
    block = MoEBlock(tiny_cfg(chunk, down_chunk))
    ref = copy.deepcopy(block)
    block.train(train)
    ref.train(train)
    x = torch.randn(2, 7, 32)
    y = block(x)[0]
    y_ref = reference(ref, x)
    assert torch.allclose(y, y_ref, atol=1e-5), (y - y_ref).abs().max()

    y.square().mean().backward()
    y_ref.square().mean().backward()
    for name, p in block.named_parameters():
        rp = dict(ref.named_parameters())[name]
        if p.grad is None:
            assert rp.grad is None, name
            continue
        assert torch.allclose(p.grad, rp.grad, atol=1e-5), (
            name, (p.grad - rp.grad).abs().max()
        )


def main():
    check(train=True)   # capacity/drop путь
    check(train=False)  # dropless eval
    # подгруппы down: 1 эксперт, неполная подгруппа, несколько на группу
    for chunk, down in ((3, 1), (3, 2), (1, 1), (8, 3), (8, 8)):
        check(train=True, chunk=chunk, down_chunk=down)
        check(train=False, chunk=chunk, down_chunk=down)
    print("OK: MoE grouped forward == reference (train + eval, down-чанки)")


if __name__ == "__main__":
    main()
