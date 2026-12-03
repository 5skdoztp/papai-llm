"""Gated DeltaNet (линейное внимание) — эталонная реализация на torch.

Если установлен flash-linear-attention (fla), модель использует его Triton-ядро;
здесь — чанковый алгоритм на torch.linalg, эквивалентный наивному рекуррентному
определению из статьи (проверка: tests/test_gated_delta.py).

Рекуррентное определение (состояние S — (V, K)):
    S_t = alpha_t * S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T
    o_t = S_t q_t
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def gated_delta_naive(q, k, v, alpha_log, beta, scale=None):
    """Эталон: построчный цикл. q,k: (B,H,T,K); v: (B,H,T,V); alpha_log,beta: (B,H,T)."""
    B, H, T, K = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K**-0.5
    q = q * scale
    state = q.new_zeros(B, H, V, K)
    out = torch.empty_like(v)
    for t in range(T):
        kt = k[:, :, t]                       # (B,H,K)
        vt = v[:, :, t]                       # (B,H,V)
        qt = q[:, :, t]
        at = alpha_log[:, :, t].exp()[..., None, None]  # (B,H,1,1)
        bt = beta[:, :, t][..., None]         # (B,H,1)
        pred = (state * kt[..., None, :]).sum(-1)      # (B,H,V)
        state = state * at + (bt * (vt - pred))[..., None] * kt[..., None, :]
        out[:, :, t] = (state * qt[..., None, :]).sum(-1)
    return out


def chunk_gated_delta_torch(q, k, v, alpha_log, beta, scale=None, chunk=64):
    """Чанковая реализация через WY-представление в относительных декаях.

    q,k: (B,H,T,K)  v: (B,H,T,V)  alpha_log,beta: (B,H,T)
    Возвращает o: (B,H,T,V). Обратное распространение — через autograd.

    Математика (внутри чанка, g_i = cumsum log alpha):
        S_i = P_i S0 + Σ_{j<=i} exp(g_i - g_j) d_j k_j^T
        d_i = β_i v_i - β_i exp(g_{i-1}) S0 k_i
              - β_i Σ_{l<i} exp(g_{i-1} - g_l) ⟨k_l,k_i⟩ d_l
    Все экспоненты — из non-positive аргументов (g монотонно убывает), так что
    overflow невозможен даже при очень сильном decay.
    """
    B, H, T, K = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K**-0.5
    q = q * scale
    dev = q.device
    out_dtype = q.dtype
    # half -> fp32 для численной устойчивости; float64 сохраняем (тесты)
    work = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    q, k, v = (x.to(work) for x in (q, k, v))
    alpha_log, beta = alpha_log.to(work), beta.to(work)

    n_chunks = T // chunk if T % chunk == 0 else T // chunk + 1
    pad = n_chunks * chunk - T
    if pad:
        # alpha=1 (log 0) и beta=0 для padding-шагов: ни decay, ни записи
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha_log = F.pad(alpha_log, (0, pad))
        beta = F.pad(beta, (0, pad))

    C = chunk
    q = q.view(B, H, n_chunks, C, K)
    k = k.view(B, H, n_chunks, C, K)
    v = v.view(B, H, n_chunks, C, V)
    alpha_log = alpha_log.view(B, H, n_chunks, C)
    beta = beta.view(B, H, n_chunks, C)

    g = alpha_log.cumsum(-1)                            # (B,H,NC,C)
    gp = F.pad(g[..., :-1], (1, 0))                     # g_{i-1}, 0 для i=0
    eye = torch.eye(C, device=dev, dtype=work)
    state = q.new_zeros(B, H, V, K)
    out = q.new_empty(B, H, n_chunks, C, V)

    for c in range(n_chunks):
        q_c, k_c, v_c = q[:, :, c], k[:, :, c], v[:, :, c]
        g_c, gp_c, b_c = g[:, :, c], gp[:, :, c], beta[:, :, c]

        # A = I + diag(β) ⊙ tril( exp(g_{i-1} - g_j) ⊙ K K^T, -1 )
        kk = k_c @ k_c.transpose(-1, -2)
        ratio_prev = torch.exp(gp_c.unsqueeze(-1) - g_c.unsqueeze(-2))  # (B,H,C,C)
        A = b_c.unsqueeze(-1) * (kk * ratio_prev).tril(-1) + eye
        # rhs = diag(β) V − diag(β·exp(g_{i-1})) K S0^T
        rhs = b_c.unsqueeze(-1) * v_c - (
            (b_c * torch.exp(gp_c)).unsqueeze(-1) * (k_c @ state.transpose(-1, -2))
        )
        D = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)

        # O = diag(exp(g)) (Q S0^T) + tril_incl( exp(g_i - g_j) ⊙ Q K^T ) D
        qk = q_c @ k_c.transpose(-1, -2)
        ratio_out = torch.exp(g_c.unsqueeze(-1) - g_c.unsqueeze(-2))
        o_c = torch.exp(g_c).unsqueeze(-1) * (q_c @ state.transpose(-1, -2))
        o_c = o_c + (qk * ratio_out).tril() @ D
        out[:, :, c] = o_c

        # S_C = exp(g_C) S0 + Σ_j exp(g_C - g_j) d_j k_j^T
        g_last = g_c[..., -1]
        d_scaled = D * torch.exp((g_last.unsqueeze(-1) - g_c)).unsqueeze(-1)
        state = torch.exp(g_last[..., None, None]) * state \
            + d_scaled.transpose(-1, -2) @ k_c

    o = out.reshape(B, H, -1, V)[:, :, :T]
    return o.to(out_dtype)


def chunk_gated_delta(q, k, v, alpha_log, beta, scale=None):
    """Диспетчер: fla -> torch-эталон."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore

        # fla ожидает (B,T,H,·); возвращает (o, None)
        o, _ = chunk_gated_delta_rule(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            g=alpha_log.transpose(1, 2), beta=beta.transpose(1, 2),
            scale=scale,
        )
        return o.transpose(1, 2)
    except ImportError:
        return chunk_gated_delta_torch(q, k, v, alpha_log, beta, scale=scale)
