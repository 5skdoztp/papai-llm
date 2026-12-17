"""Регрессии CPU-оптимизаций: PLE step, int8-AdamW, AGC.

Все три меняют разбиение на чанки и раскладку промежуточных проходов, но
математика должна остаться прежней (с точностью до порядка fp32-округлений).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

import moe_llm.engram as engram_mod
import moe_llm.optimizer as opt_mod
from moe_llm.clipping import adaptive_clip_grad_
from moe_llm.config import ModelConfig
from moe_llm.engram import EngramTable
from moe_llm.optimizer import BLOCK, Int8AdamW


def tiny_ple_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        num_linear_value_heads=2, linear_value_head_dim=8, num_experts=4,
        num_experts_per_tok=2, router_top_k=2, shared_intermediate_size=32,
        moe_intermediate_size=16, max_position_embeddings=64,
        use_engram=True, engram_orders=(2, 3), engram_heads_per_order=2,
        engram_head_bucket=16, engram_ple_layer=0,
    )


def _engram_reference_step(eng: EngramTable, lr: float, eps: float = 1e-8) -> None:
    """Прежняя (до оптимизации) реализация шага — эталон для сверки."""
    idx = torch.unique(torch.cat(eng._pending))
    eng._pending.clear()
    if eng._m is None:
        eng._p32 = eng.table.float()
        eng._m = torch.zeros(eng.rows, eng.width, dtype=torch.bfloat16)
        eng._v = torch.zeros(eng.rows, eng.width, dtype=torch.bfloat16)
        eng._row_step = torch.zeros(eng.rows, dtype=torch.int32)
    eng.opt_steps += 1
    b1, b2 = 0.9, 0.95
    t = (eng._row_step.index_select(0, idx) + 1).float()
    bc1 = (1 - b1 ** t).unsqueeze(1)
    bc2 = (1 - b2 ** t).unsqueeze(1)
    g = eng._grad.index_select(0, idx)
    m = eng._m.index_select(0, idx).float()
    v = eng._v.index_select(0, idx).float()
    m.mul_(b1).add_(g, alpha=1 - b1)
    eng._m.index_copy_(0, idx, m.to(torch.bfloat16))
    v.mul_(b2).addcmul_(g, g, value=1 - b2)
    eng._v.index_copy_(0, idx, v.to(torch.bfloat16))
    m.div_(bc1)
    v.div_(bc2).sqrt_().add_(eps)
    m.div_(v).mul_(lr)
    p = eng._p32.index_select(0, idx).sub_(m)
    eng._p32.index_copy_(0, idx, p)
    eng.table.index_copy_(0, idx, p.to(torch.bfloat16))
    eng._row_step.index_copy_(0, idx, t.to(torch.int32))
    eng._grad.index_fill_(0, idx, 0.0)


def test_engram_step_chunked_matches_reference():
    cfg = tiny_ple_cfg()
    torch.manual_seed(0)
    eng = EngramTable(cfg)
    ref = EngramTable(cfg)
    ref.table.copy_(eng.table)

    old_chunk = engram_mod._STEP_CHUNK_ELEMS
    try:
        for step in range(4):
            # несколько разных индексов, чтобы чанк реально резал выборку
            perm = torch.randperm(eng.rows)[: max(1, eng.rows // 3)]
            g = torch.randn(perm.numel(), eng.width,
                            dtype=torch.bfloat16) * 0.01
            if eng._grad is None:
                eng._grad = torch.zeros(eng.rows, eng.width,
                                        dtype=torch.bfloat16)
                ref._grad = torch.zeros_like(eng._grad)
            eng._grad.index_add_(0, perm, g)
            ref._grad.index_add_(0, perm, g)
            eng._pending = [perm]
            ref._pending = [perm]

            engram_mod._STEP_CHUNK_ELEMS = eng.width  # чанк = 1 строка
            n_touched = eng.step(5e-4)
            _engram_reference_step(ref, 5e-4)
            assert n_touched == perm.numel()

            assert torch.equal(eng._m, ref._m) or torch.allclose(
                eng._m.float(), ref._m.float(), rtol=0.02, atol=1e-4)
            assert torch.allclose(eng.table.float(), ref.table.float(),
                                  rtol=1e-5, atol=1e-7)
            assert torch.allclose(eng._p32, ref._p32, rtol=1e-5, atol=1e-6)
            assert torch.equal(eng._row_step, ref._row_step)
            # незатронутые строки остаются нулевыми/нетронутыми
            untouched = torch.ones(eng.rows, dtype=torch.bool)
            untouched[perm] = False
            assert torch.count_nonzero(eng._grad[untouched]) == 0
    finally:
        engram_mod._STEP_CHUNK_ELEMS = old_chunk
    print("OK: EngramTable.step чанками == прежняя математика")


def test_int8_adamw_chunk_invariance():
    torch.manual_seed(0)
    old_chunk = opt_mod.CHUNK
    try:
        # кратно и не кратно BLOCK (проверяем паддинг последнего чанка)
        for shape in [(192, 32), (64, 32), (31, 32), (320, 32)]:
            p1 = torch.randn(*shape, dtype=torch.bfloat16)
            p2 = p1.clone()
            p1.requires_grad_(True)
            p2.requires_grad_(True)
            o1 = Int8AdamW([p1], lr=1e-3, weight_decay=0.1)
            o2 = Int8AdamW([p2], lr=1e-3, weight_decay=0.1)
            for _ in range(4):
                g = torch.randn(*shape, dtype=torch.bfloat16) * 0.01
                p1.grad = g.clone()
                p2.grad = g.clone()
                opt_mod.CHUNK = BLOCK * 2  # много маленьких чанков + паддинг
                o1.step()
                opt_mod.CHUNK = 1 << 24   # один-два больших чанка
                o2.step()
            st1, st2 = o1.state[p1], o2.state[p2]
            assert torch.equal(p1, p2), shape
            for k in ("m_q", "m_s", "l_q", "l_s"):
                assert torch.equal(st1[k], st2[k]), (shape, k)
    finally:
        opt_mod.CHUNK = old_chunk
    print("OK: Int8AdamW не зависит от размера чанка (и паддинга)")


def test_agc_analytic_post_norm_matches_actual():
    torch.manual_seed(0)
    E, F, H = 4, 8, 8
    pe = nn.Parameter(torch.randn(E, F, H))
    ge = torch.randn(E, F, H) * 1e-4
    ge[2] = torch.randn(F, H) * 50.0
    pe.grad = ge.clone()

    pw = nn.Parameter(torch.randn(16, 16))
    gw = torch.randn(16, 16) * 0.1
    pw.grad = gw.clone()

    bias = nn.Parameter(torch.randn(16))
    gb = torch.randn(16) * 0.02
    bias.grad = gb.clone()
    gb0 = gb.clone()

    st = adaptive_clip_grad_(
        [("experts", pe), ("w", pw), ("bias", bias)],
        clip_factor=0.01, eps=1e-3, expert_dim0=E,
    )
    assert st["clipped"] >= 2, st
    actual = torch.sqrt(
        pe.grad.float().square().sum()
        + pw.grad.float().square().sum()
        + bias.grad.float().square().sum()
    ).item()
    assert abs(st["clipped_norm"] - actual) < 1e-4, (st, actual)
    assert torch.equal(bias.grad, gb0), "1D не должен меняться"

    # backstop должен срабатывать по аналитической норме после AGC
    pe.grad = ge.clone()
    pw.grad = gw.clone()
    bias.grad = gb.clone()
    st2 = adaptive_clip_grad_(
        [("experts", pe), ("w", pw), ("bias", bias)],
        clip_factor=0.01, eps=1e-3, expert_dim0=E, backstop=0.1,
    )
    assert st2["backstop"] > 0, st2
    assert abs(st2["clipped_norm"] - 0.1) < 1e-5, st2
    actual2 = torch.sqrt(
        pe.grad.float().square().sum()
        + pw.grad.float().square().sum()
        + bias.grad.float().square().sum()
    ).item()
    assert abs(actual2 - 0.1) < 1e-3, actual2
    print("OK: AGC аналитическая post-норма совпадает с фактической")


def main():
    test_engram_step_chunked_matches_reference()
    test_int8_adamw_chunk_invariance()
    test_agc_analytic_post_norm_matches_actual()
    print("ALL OK: CPU-оптимизации")


if __name__ == "__main__":
    main()
