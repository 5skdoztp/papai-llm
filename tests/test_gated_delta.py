"""Числовая эквивалентность чанкового и наивного Gated DeltaNet."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.gated_delta import chunk_gated_delta_torch, gated_delta_naive


def ref_inputs(B, H, T, K, V, seed=0, decay=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(B, H, T, K, generator=g, dtype=torch.float64)
    k = torch.nn.functional.normalize(
        torch.randn(B, H, T, K, generator=g, dtype=torch.float64), dim=-1
    )
    v = torch.randn(B, H, T, V, generator=g, dtype=torch.float64)
    # alpha в (0,1): log alpha = -softplus(...)  ~ exp(-e^x) — как -exp(A_log)·softplus
    alpha_log = -decay * torch.nn.functional.softplus(
        torch.randn(B, H, T, generator=g, dtype=torch.float64) - 1.0
    )
    beta = torch.sigmoid(
        torch.randn(B, H, T, generator=g, dtype=torch.float64)
    )
    return q, k, v, alpha_log, beta


def main():
    torch.manual_seed(0)
    ok = True
    for (B, H, T, K, V, chunk) in [
        (2, 3, 24, 32, 48, 8),
        (1, 2, 12, 16, 16, 4),
        (1, 2, 17, 16, 16, 8),  # T не делится на chunk
        (2, 2, 32, 32, 64, 64),  # T == chunk
        (1, 2, 24, 32, 32, 24),  # T == chunk (один чанк)
        (2, 2, 300, 32, 48, 256),  # рабочий чанк 256, хвост 44
    ]:
        args = ref_inputs(B, H, T, K, V, seed=T + K + V)
        ref = gated_delta_naive(*args)
        got = chunk_gated_delta_torch(*args, chunk=chunk)
        err = (got - ref).abs().max().item()
        scale = ref.abs().max().item()
        status = "OK " if err < 2e-5 * max(1.0, scale) else "FAIL"
        ok = ok and status == "OK "
        print(f"{status} B={B} H={H} T={T} K={K} V={V} chunk={chunk:3d} "
              f"max_err={err:.2e} ref_scale={scale:.2f}")

        # backward: конечность + совпадение с автоградом эталона (float64).
        # На сильном decay здесь ловился 0*inf=NaN при большом чанке.
        base = ref_inputs(B, H, T, K, V, seed=chunk, decay=3.0)
        a_ref = tuple(t.clone().requires_grad_(True) for t in base)
        a_chk = tuple(t.clone().requires_grad_(True) for t in base)
        gated_delta_naive(*a_ref).sum().backward()
        chunk_gated_delta_torch(*a_chk, chunk=chunk).sum().backward()
        gerr = max(
            (t_chk.grad - t_ref.grad).abs().max().item()
            / max(t_ref.grad.abs().max().item(), 1e-30)
            for t_chk, t_ref in zip(a_chk, a_ref)
        )
        finite = all(torch.isfinite(t.grad).all() for t in a_chk)
        if not finite or gerr != gerr or gerr > 1e-6:  # gerr != gerr ⇔ NaN
            ok = False
            print(f"FAIL backward finite={finite} rel_err={gerr:.2e} chunk={chunk}")

    # torch-путь против Triton-ядра fla (только на GPU; bf16 -> грубее допуск)
    if torch.cuda.is_available():
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401

            B, H, T, K, V = 2, 4, 256, 64, 64
            args = ref_inputs(B, H, T, K, V, seed=7)
            ref = gated_delta_naive(*args)
            got = chunk_gated_delta_torch(*args, chunk=256)
            args16 = tuple(a.to(torch.bfloat16).cuda() for a in args)
            from moe_llm.gated_delta import chunk_gated_delta

            o_fla = chunk_gated_delta(*args16, use_fla=True)
            o_t = chunk_gated_delta(*args16, use_fla=False)
            e_fl = (o_fla.double().cpu() - ref).abs().max().item()
            e_tt = (o_t.double().cpu() - ref).abs().max().item()
            status = "OK " if e_fl < 5e-2 else "FAIL"
            ok = ok and status == "OK "
            print(f"{status} fla vs naive: max_err={e_fl:.2e}  (torch-bf16: {e_tt:.2e})")

            # in-kernel q/k L2norm == внешняя normalize в fp32 + fla
            g = torch.Generator(device="cuda").manual_seed(19)
            qr = torch.randn(2, 4, 128, 64, generator=g, device="cuda",
                             dtype=torch.bfloat16)
            kr = torch.randn(2, 4, 128, 64, generator=g, device="cuda",
                             dtype=torch.bfloat16)
            vr = torch.randn(2, 4, 128, 64, generator=g, device="cuda",
                             dtype=torch.bfloat16)
            al = -torch.rand(2, 4, 128, generator=g, device="cuda").float() * 0.1
            be = torch.rand(2, 4, 128, generator=g, device="cuda").float()
            qe = torch.nn.functional.normalize(qr.float(), p=2, dim=-1).to(vr.dtype)
            ke = torch.nn.functional.normalize(kr.float(), p=2, dim=-1).to(vr.dtype)
            o_ext = chunk_gated_delta(qe, ke, vr, al, be, use_fla=True)
            o_ink = chunk_gated_delta(qr, kr, vr, al, be, use_fla=True,
                                      use_qk_l2norm_in_kernel=True)
            e_norm = (o_ext - o_ink).abs().max().item()
            status = "OK " if e_norm < 2e-2 else "FAIL"
            ok = ok and status == "OK "
            print(f"{status} fla in-kernel qk l2norm: max_err={e_norm:.2e}")
        except ImportError:
            print("SKIP fla (не установлен)")

    # initial_state/output_final_state: продолжение с состояния == полный проход
    args = ref_inputs(2, 3, 29, 16, 24, seed=123)
    o_full, st_full = chunk_gated_delta_torch(*args, chunk=8,
                                              output_final_state=True)
    q, k, v, alpha_log, beta = args
    split = 13
    o1, st1 = chunk_gated_delta_torch(
        q[:, :, :split], k[:, :, :split], v[:, :, :split],
        alpha_log[:, :, :split], beta[:, :, :split],
        chunk=8, output_final_state=True,
    )
    o2, st2 = chunk_gated_delta_torch(
        q[:, :, split:], k[:, :, split:], v[:, :, split:],
        alpha_log[:, :, split:], beta[:, :, split:],
        chunk=8, initial_state=st1, output_final_state=True,
    )
    e_o = (torch.cat((o1, o2), dim=2) - o_full).abs().max().item()
    e_s = (st2 - st_full).abs().max().item()
    status = "OK " if (e_o < 1e-10 and e_s < 1e-10) else "FAIL"
    ok = ok and status == "OK "
    print(f"{status} state carry: o_err={e_o:.2e} state_err={e_s:.2e}")

    # стресс: очень сильный decay (log alpha ~ -20) — проверка на overflow в fp32
    args = ref_inputs(1, 2, 48, 32, 32, seed=99, decay=20.0)
    args64 = args
    ref = gated_delta_naive(*args64)
    args32 = tuple(a.float() for a in args64)
    got32 = chunk_gated_delta_torch(*args32, chunk=16)
    err = (got32.double() - ref).abs().max().item()
    scale = ref.abs().max().item()
    status = "OK " if (torch.isfinite(got32).all() and err < 1e-2 * max(1.0, scale)) else "FAIL"
    ok = ok and status == "OK "
    print(f"{status} strong-decay fp32: max_err={err:.2e} scale={scale:.2f}")
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
