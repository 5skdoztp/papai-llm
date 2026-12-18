"""Тесты адаптивного покомпонентного клипа (AGC)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

from moe_llm.clipping import adaptive_clip_grad_


def test_no_clip_when_below_factor():
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(8, 8))
    p.grad = torch.randn(8, 8) * 1e-3
    g0 = p.grad.clone()
    st = adaptive_clip_grad_([("w", p)], clip_factor=0.01, eps=0.0)
    assert st["clipped"] == 0, st
    assert torch.equal(p.grad, g0), "градиент не должен меняться"
    assert abs(st["global_norm"] - g0.norm().item()) < 1e-5, st


def test_2d_clip_preserves_direction():
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(8, 8))
    g = torch.randn(8, 8) * 100
    p.grad = g.clone()
    pn, gn = p.detach().norm().item(), g.norm().item()
    st = adaptive_clip_grad_([("w", p)], clip_factor=0.01, eps=0.0)
    assert st["clipped"] == 1, st
    assert abs(p.grad.norm().item() - 0.01 * pn) < 1e-5, p.grad.norm().item()
    cos = torch.nn.functional.cosine_similarity(
        p.grad.reshape(1, -1), g.reshape(1, -1)
    ).item()
    assert abs(cos - 1.0) < 1e-5, cos


def test_1d_is_skipped():
    torch.manual_seed(0)
    b = nn.Parameter(torch.randn(16))
    b.grad = torch.randn(16) * 1000
    g0 = b.grad.clone()
    st = adaptive_clip_grad_([("bias", b)], clip_factor=0.01, eps=0.0)
    assert st["clipped"] == 0, st
    assert torch.equal(b.grad, g0), "1D-градиент не должен клипаться"


def test_per_expert_clips_only_spiking_expert():
    torch.manual_seed(0)
    E, F, H = 4, 3, 3
    p = nn.Parameter(torch.randn(E, F, H))
    g = torch.randn(E, F, H) * 1e-4
    g[2] = torch.randn(F, H) * 1000.0
    p.grad = g.clone()
    pn = p.detach().reshape(E, -1).norm(dim=1)
    st = adaptive_clip_grad_([("experts", p)], clip_factor=0.01,
                             eps=0.0, expert_dim0=E)
    assert st["clipped"] == 1, st
    gn_after = p.grad.reshape(E, -1).norm(dim=1)
    assert abs(gn_after[2].item() - 0.01 * pn[2].item()) < 1e-4, gn_after
    for i in (0, 1, 3):
        assert torch.equal(p.grad[i], g[i]), f"эксперт {i} не должен меняться"


def test_per_expert_bf16_matches_fp32_target():
    """В обучении веса bf16: клип должен работать и не менять dtype."""
    torch.manual_seed(0)
    E, F, H = 4, 64, 32
    p = nn.Parameter(torch.randn(E, F, H, dtype=torch.bfloat16))
    g = torch.randn(E, F, H, dtype=torch.bfloat16) * 1e-3
    g[1] = torch.randn(F, H, dtype=torch.bfloat16) * 100.0
    p.grad = g.clone()
    pn = p.detach().reshape(E, -1).norm(dim=1)
    st = adaptive_clip_grad_([("experts", p)], clip_factor=0.01,
                             eps=1e-3, expert_dim0=E)
    assert st["clipped"] == 1, st
    assert p.grad.dtype == torch.bfloat16, p.grad.dtype
    after = p.grad.reshape(E, -1).norm(dim=1)
    # bf16 грубее fp32, допускаем относительную ошибку ~5%
    assert abs(after[1].item() - 0.01 * pn[1].item()) < 0.05 * 0.01 * pn[1].item()
    for i in (0, 2, 3):
        assert torch.equal(p.grad[i], g[i]), f"эксперт {i} не должен меняться"


def test_backstop_bounds_global_norm():
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(8, 8))
    p.grad = torch.randn(8, 8) * 100
    st = adaptive_clip_grad_([("w", p)], clip_factor=1e9, eps=0.0,
                             backstop=1.0)
    assert st["clipped"] == 0, st
    assert st["backstop"] > 0, st
    assert abs(p.grad.norm().item() - 1.0) < 1e-4, p.grad.norm().item()


def test_backstop_works_with_generator():
    """trainer передаёт named_parameters() — генератор, а не список.

    Регрессия: повторная итерация по уже исчерпанному генератору молча
    пропускала backstop.
    """
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(8, 8))
    p.grad = torch.randn(8, 8) * 100
    gen = ((name, prm) for name, prm in [("w", p)])
    st = adaptive_clip_grad_(gen, clip_factor=1e9, eps=0.0, backstop=1.0)
    assert st["backstop"] > 0, st
    assert abs(p.grad.norm().item() - 1.0) < 1e-4, p.grad.norm().item()


def test_clipped_norm_reports_post_clip():
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(8, 8))
    p.grad = torch.randn(8, 8) * 100
    st = adaptive_clip_grad_([("w", p)], clip_factor=0.01, eps=0.0)
    assert st["clipped"] == 1, st
    assert st["clipped_norm"] > 0, st
    assert st["clipped_norm"] < st["global_norm"] * 0.1, st
    assert abs(st["clipped_norm"] - p.grad.norm().item()) < 1e-4, st
    # если клипа не было, поле остаётся нулём (лишний проход не делается)
    p2 = nn.Parameter(torch.randn(4, 4))
    p2.grad = torch.randn(4, 4) * 1e-4
    st2 = adaptive_clip_grad_([("w2", p2)], clip_factor=0.01, eps=0.0)
    assert st2["clipped"] == 0 and st2["clipped_norm"] == 0.0, st2


def test_backstop_applies_after_agc():
    """Страховка режет суммарную норму уже после AGC.

    Регрессия: на шаге 83.4k AGC сжал выброс до нормы ~115 (обычно 0.5),
    и этого хватило, чтобы разбить модель. Абсолютный предел обязан
    срабатывать по норме ПОСЛЕ AGC.
    """
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(16, 16))
    q = nn.Parameter(torch.randn(16, 16))
    p.grad = torch.randn(16, 16) * 1e3
    q.grad = torch.randn(16, 16) * 1e3
    st = adaptive_clip_grad_([("p", p), ("q", q)], clip_factor=0.01,
                             eps=0.0, backstop=0.5)
    assert st["clipped"] == 2, st
    assert st["backstop"] > 0, st
    total = torch.cat([p.grad.reshape(-1), q.grad.reshape(-1)]).norm().item()
    assert abs(total - 0.5) < 1e-4, total
    assert abs(st["clipped_norm"] - total) < 1e-4, st

    # норма ниже предела — backstop не трогает
    p2 = nn.Parameter(torch.randn(4, 4))
    p2.grad = torch.randn(4, 4) * 1e-3
    g0 = p2.grad.clone()
    st2 = adaptive_clip_grad_([("w", p2)], clip_factor=0.01, eps=0.0,
                              backstop=1.0)
    assert st2["backstop"] == 0.0, st2
    assert torch.equal(p2.grad, g0), "backstop не должен менять мелкий градиент"


def test_top_lists_worst_tensor():
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(4, 4))
    q = nn.Parameter(torch.randn(4, 4))
    p.grad = torch.randn(4, 4) * 1e-3
    q.grad = torch.randn(4, 4) * 100
    st = adaptive_clip_grad_([("small", p), ("huge", q)],
                             clip_factor=0.01, eps=0.0)
    assert st["max_name"] == "huge", st
    assert st["top"][0][0] == "huge", st
    assert st["top"][0][1] >= st["top"][-1][1], st



def test_gate_up_agc_matches_split_gate_up():
    """Объединённый experts.gate_up клипается как старые отдельные gate/up."""
    torch.manual_seed(0)
    E, F_, H = 4, 5, 3
    p_gate = nn.Parameter(torch.randn(E, F_, H))
    p_up = nn.Parameter(torch.randn(E, F_, H))
    g_gate = torch.randn(E, F_, H) * 1e-4
    g_up = torch.randn(E, F_, H) * 1e-4
    g_gate[1] = torch.randn(F_, H) * 100.0
    g_up[3] = torch.randn(F_, H) * 50.0
    p_gate.grad = g_gate.clone()
    p_up.grad = g_up.clone()
    ref_gate = p_gate.detach().clone()
    ref_up = p_up.detach().clone()

    # per-expert режим (agc_per_expert=True)
    st_old = adaptive_clip_grad_(
        [("layers.0.moe.experts.gate", p_gate),
         ("layers.0.moe.experts.up", p_up)],
        clip_factor=0.01, eps=0.0, expert_dim0=E,
    )
    p = nn.Parameter(torch.cat((ref_gate, ref_up), dim=1))
    p.grad = torch.cat((g_gate, g_up), dim=1).clone()
    st_new = adaptive_clip_grad_(
        [("layers.0.moe.experts.gate_up", p)],
        clip_factor=0.01, eps=0.0, expert_dim0=E,
    )
    expected = torch.cat((p_gate.grad, p_up.grad), dim=1)
    assert torch.allclose(p.grad, expected, rtol=1e-6, atol=1e-7), (
        "gate_up AGC разошёлся с gate/up",
        (p.grad - expected).abs().max(),
    )
    assert st_new["clipped"] == st_old["clipped"], (st_new, st_old)
    assert abs(st_new["global_norm"] - st_old["global_norm"]) < 1e-5
    assert abs(st_new["clipped_norm"] - st_old["clipped_norm"]) < 1e-5
    assert abs(st_new["max_ratio"] - st_old["max_ratio"]) < 1e-6
    assert st_new["max_name"] == st_old["max_name"], (st_new, st_old)

    # глобальный режим (agc_per_expert=False): отдельные нормы gate/up целиком
    p_gate.grad = g_gate.clone()
    p_up.grad = g_up.clone()
    st_old2 = adaptive_clip_grad_(
        [("layers.0.moe.experts.gate", p_gate),
         ("layers.0.moe.experts.up", p_up)],
        clip_factor=0.01, eps=0.0,
    )
    p2 = nn.Parameter(torch.cat((ref_gate, ref_up), dim=1))
    p2.grad = torch.cat((g_gate, g_up), dim=1).clone()
    st_new2 = adaptive_clip_grad_(
        [("layers.0.moe.experts.gate_up", p2)],
        clip_factor=0.01, eps=0.0,
    )
    expected2 = torch.cat((p_gate.grad, p_up.grad), dim=1)
    assert torch.allclose(p2.grad, expected2, rtol=1e-6, atol=1e-7), (
        "gate_up AGC (global) разошёлся",
        (p2.grad - expected2).abs().max(),
    )
    assert st_new2["clipped"] == st_old2["clipped"]
    assert abs(st_new2["global_norm"] - st_old2["global_norm"]) < 1e-5
    assert abs(st_new2["max_ratio"] - st_old2["max_ratio"]) < 1e-6


def main():
    test_no_clip_when_below_factor()
    test_2d_clip_preserves_direction()
    test_1d_is_skipped()
    test_per_expert_clips_only_spiking_expert()
    test_per_expert_bf16_matches_fp32_target()
    test_backstop_bounds_global_norm()
    test_backstop_works_with_generator()
    test_clipped_norm_reports_post_clip()
    test_top_lists_worst_tensor()
    test_gate_up_agc_matches_split_gate_up()
    print("OK: AGC tests passed")


if __name__ == "__main__":
    main()
