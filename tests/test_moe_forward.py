"""Групповой проход MoE эквивалентен старому (полный padded-буфер).

Регрессия: чтобы не держать (E*maxc, H) на seq 8192, эксперты считаются
группами. Математика (top-k, capacity/drop, веса, shared) не должна меняться.
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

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
    scores = logits + block.router_bias.float()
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
    # Старая математика: отдельные gate/up, два матмула (weights — из
    # объединённого gate_up, но строки/эксперты те же).
    padded3 = padded.view(cfg.num_experts, maxc, H)
    gate, up = block.experts.gate_up.chunk(2, dim=1)
    h = F.silu(padded3 @ gate.transpose(1, 2)) * (
        padded3 @ up.transpose(1, 2)
    )
    out = (h @ block.experts.down.transpose(1, 2)).view(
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


def check_router_scale_robust():
    """Роутинг не должен зависеть от абсолютного уровня логитов.

    Регрессия: sigmoid(logits)+bias при уехавших в -15..-35 логитах давал
    sigmoid~0, и выбор определял только bias — все токены слоя выбирали один
    и тот же набор экспертов. Проверяем на масштабированных логитах, что
    top-k по-прежнему различается от токена к токену.
    """
    torch.manual_seed(0)
    cfg = tiny_cfg()
    block = MoEBlock(cfg)
    x = torch.randn(2, 64, cfg.hidden_size)
    with torch.no_grad():
        # большой отрицательный сдвиг логитов: sigmoid(logit) -> 0
        block.router.weight.mul_(40.0)
    logits = block.router(x.reshape(-1, cfg.hidden_size)).float()
    assert logits.abs().max() > 20 and logits.std() > 5, (
        f"логиты не уехали в насыщение: max|.|={logits.abs().max():.1f} "
        f"std={logits.std():.1f}")

    ids = block(x)[0]  # прогон с сильно отрицательными логитами не должен падать
    assert torch.isfinite(ids).all()

    with torch.no_grad():
        scores = logits + block.router_bias.float()
        top1 = scores.topk(cfg.router_top_k, dim=-1).indices[:, 0]
        # при вырожденном sigmoid+bias top1 был бы один и тот же эксперт
        assert torch.unique(top1).numel() > cfg.router_top_k, (
            f"роутинг вырожден: разных top-1 всего {torch.unique(top1).numel()}"
        )
        # маленький bias (в логитах) не должен менять выбор
        old = block.router_bias.clone()
        block.router_bias = torch.randn_like(old) * 1e-3
        ids_b = (logits + block.router_bias.float()).topk(
            cfg.router_top_k, dim=-1).indices
        block.router_bias = old
        ids_0 = logits.topk(cfg.router_top_k, dim=-1).indices
        assert torch.equal(ids_b, ids_0), "bias 1e-3 не должен переранжировать логиты"
    print("OK: роутинг устойчив к дрейфу уровня логитов")


def check_grouped_mm_fallback():
    """Неподдерживаемый alignment -> fallback-цикл, но математика та же."""
    from moe_llm.model import _can_use_grouped_mm, _grouped_mm

    torch.manual_seed(1)
    M, K, N, E = 10, 10, 18, 4  # K=10 не кратен выравниванию 16 байт для fp32
    x = torch.randn(M, K, requires_grad=True)
    w = torch.randn(E, N, K, requires_grad=True)  # (E,K,N) после transpose
    offs = torch.tensor([2, 2, 5, 10], dtype=torch.int32)
    wt = w.transpose(1, 2)
    assert not _can_use_grouped_mm(x, wt, offs)
    out = _grouped_mm(x, wt, offs)

    xr = x.detach().clone().requires_grad_()
    wr = w.detach().clone().requires_grad_()
    parts = []
    starts = [0, 2, 2, 5]
    for e, (s, t) in enumerate(zip(starts, offs.tolist())):
        if t > s:
            parts.append(xr[s:t] @ wr[e].T)
    ref = torch.cat(parts, dim=0)
    assert torch.allclose(out, ref, atol=1e-6), (out - ref).abs().max()
    mask = torch.randn_like(out)
    (out * mask).sum().backward()
    (ref * mask).sum().backward()
    assert torch.allclose(x.grad, xr.grad, atol=1e-5)
    assert torch.allclose(w.grad, wr.grad, atol=1e-5)


def main():
    check(train=True)   # capacity/drop путь
    check(train=False)  # dropless eval
    # подгруппы down: 1 эксперт, неполная подгруппа, несколько на группу
    for chunk, down in ((3, 1), (3, 2), (1, 1), (8, 3), (8, 8)):
        check(train=True, chunk=chunk, down_chunk=down)
        check(train=False, chunk=chunk, down_chunk=down)
    check_router_scale_robust()
    check_grouped_mm_fallback()
    print("OK: MoE grouped forward == reference (train + eval, fallback)")


if __name__ == "__main__":
    main()
