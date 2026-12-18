"""Fused Triton int8-AdamW на CUDA: скорость и близость к эталону."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import moe_llm.optimizer as opt_mod
from moe_llm.optimizer import BLOCK, Int8AdamW


def main():
    if not torch.cuda.is_available() or not opt_mod._HAS_TRITON:
        print("SKIP: fused int8 AdamW (нет GPU/Triton)")
        return
    torch.manual_seed(0)
    shape = (16, 512)  # 8192 = 4 * BLOCK
    p_ref = torch.randn(*shape, dtype=torch.bfloat16, device="cuda",
                        requires_grad=True)
    p_new = p_ref.detach().clone().requires_grad_(True)
    o_ref = Int8AdamW([p_ref], lr=1e-3, weight_decay=0.1)
    o_new = Int8AdamW([p_new], lr=1e-3, weight_decay=0.1)
    for _ in range(3):
        g = torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * 0.01
        p_ref.grad = g.clone()
        p_new.grad = g.clone()
        # эталон — старый чанковый путь
        old_has = opt_mod._HAS_TRITON
        opt_mod._HAS_TRITON = False
        try:
            o_ref.step()
        finally:
            opt_mod._HAS_TRITON = old_has
        o_new.step()
    st_ref, st_new = o_ref.state[p_ref], o_new.state[p_new]
    # квантованные состояния отличаются максимум на 1 LSB в редких элементах
    for k in ("m_q", "l_q"):
        d = (st_ref[k].int() - st_new[k].int()).abs()
        assert d.max().item() <= 1, (k, d.max().item())
        assert (d > 0).float().mean().item() < 1e-2, k
    for k in ("m_s", "l_s"):
        assert torch.allclose(st_ref[k], st_new[k], rtol=1e-4, atol=1e-5), k
    assert torch.isfinite(p_new).all()
    assert torch.allclose(p_ref.float(), p_new.float(), rtol=2e-2, atol=2e-3)
    assert (p_ref != p_new).float().mean().item() < 1e-2

    # fused должен быть заметно быстрее старого чанкового пути на большом тензоре
    big = (112, 512, 1536)  # gate_up реальной модели (~88M параметров)
    torch.manual_seed(0)
    pb = torch.randn(*big, dtype=torch.bfloat16, device="cuda",
                     requires_grad=True)
    pb.grad = torch.randn(*big, dtype=torch.bfloat16, device="cuda") * 0.01
    ob = Int8AdamW([pb], lr=1e-3, weight_decay=0.1)
    import time
    import statistics

    def timeit(fast: bool):
        old_has = opt_mod._HAS_TRITON
        opt_mod._HAS_TRITON = fast and old_has
        try:
            for _ in range(2):
                ob.step()
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                torch.cuda.synchronize()
                t = time.perf_counter()
                ob.step()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t) * 1e3)
        finally:
            opt_mod._HAS_TRITON = old_has
        return statistics.median(ts)

    old_ms = timeit(False)
    fast_ms = timeit(True)
    assert fast_ms < old_ms * 0.5, (old_ms, fast_ms)
    print(f"OK: fused int8 AdamW {old_ms:.1f} -> {fast_ms:.1f} ms, "
          "состояния/веса близки к эталону")


if __name__ == "__main__":
    main()
