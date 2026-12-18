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
    """Эталон: построчный цикл. q,k: (B,H,T,K); v: (B,H,T,V); alpha_log,beta: (B,H,T).

    Рекуррентное определение Gated DeltaNet (Yang et al., 2024; как в fla):
        S_t = α_t S_{t-1} (I − β_t k_t k_t^T) + β_t v_t k_t^T
    т.е. старое значение вычитается уже из затухшего состояния.
    """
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
        state = state * at
        pred = (state * kt[..., None, :]).sum(-1)      # (B,H,V) — из затухшего S
        state = state + (bt * (vt - pred))[..., None] * kt[..., None, :]
        out[:, :, t] = (state * qt[..., None, :]).sum(-1)
    return out


def chunk_gated_delta_torch(q, k, v, alpha_log, beta, scale=None, chunk=64,
                            initial_state=None, output_final_state=False):
    """Чанковая реализация через WY-представление в относительных декаях.

    q,k: (B,H,T,K)  v: (B,H,T,V)  alpha_log,beta: (B,H,T)
    initial_state: (B,H,V,K) или None; при output_final_state=True возвращает
    (o, final_state) с тем же layout состояния, что и initial_state.
    Возвращает o: (B,H,T,V). Обратное распространение — через autograd.

    Математика (внутри чанка, g_i = cumsum log alpha; рекурсия Yang et al.,
    старое значение вычитается из затухшего состояния — совпадает с fla):
        S_i = P_i S0 + Σ_{j<=i} exp(g_i - g_j) d_j k_j^T
        d_i = β_i v_i - β_i exp(g_i) S0 k_i
              - Σ_{l<i} β_i exp(g_i - g_l) ⟨k_l,k_i⟩ d_l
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
    eye = torch.eye(C, device=dev, dtype=work)
    if initial_state is None:
        state = q.new_zeros(B, H, V, K)
    else:
        state = initial_state.to(device=dev, dtype=work)
    out = q.new_empty(B, H, n_chunks, C, V)

    for c in range(n_chunks):
        q_c, k_c, v_c = q[:, :, c], k[:, :, c], v[:, :, c]
        g_c, b_c = g[:, :, c], beta[:, :, c]

        # ratio[i,l] = exp(g_i - g_l) ≤ 1 (g убывает); верхний треугольник обнулён
        # ДО exp: иначе exp(+большое)=inf и в backward даёт 0*inf=NaN
        ex = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).tril()
        ratio = torch.exp(ex)                                # (B,H,C,C)
        # A = I + diag(β) ⊙ tril( ratio ⊙ K K^T, -1 )
        kk = k_c @ k_c.transpose(-1, -2)
        A = b_c.unsqueeze(-1) * (kk * ratio).tril(-1) + eye
        # rhs = diag(β) V − diag(β·exp(g)) K S0^T
        rhs = b_c.unsqueeze(-1) * v_c - (
            (b_c * torch.exp(g_c)).unsqueeze(-1) * (k_c @ state.transpose(-1, -2))
        )
        D = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)

        # O = diag(exp(g)) (Q S0^T) + tril_incl( ratio ⊙ Q K^T ) D
        qk = q_c @ k_c.transpose(-1, -2)
        o_c = torch.exp(g_c).unsqueeze(-1) * (q_c @ state.transpose(-1, -2))
        o_c = o_c + (qk * ratio).tril() @ D
        out[:, :, c] = o_c

        # S_C = exp(g_C) S0 + Σ_j exp(g_C - g_j) d_j k_j^T
        g_last = g_c[..., -1]
        d_scaled = D * torch.exp((g_last.unsqueeze(-1) - g_c)).unsqueeze(-1)
        state = torch.exp(g_last[..., None, None]) * state \
            + d_scaled.transpose(-1, -2) @ k_c

    o = out.reshape(B, H, -1, V)[:, :, :T].to(out_dtype)
    if output_final_state:
        return o, state
    return o


_USE_FLA: bool | None = None


def _fla_available() -> bool:
    global _USE_FLA
    if _USE_FLA is None:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401

            _USE_FLA = True
        except ImportError:
            _USE_FLA = False
    return _USE_FLA


def chunk_gated_delta(q, k, v, alpha_log, beta, scale=None, chunk=64,
                      use_fla: bool | None = None, initial_state=None,
                      output_final_state: bool = False,
                      use_qk_l2norm_in_kernel: bool = False):
    """Диспетчер: Triton-ядро fla (CUDA) -> torch-реализация (везде остальное).

    fla даёт на порядок меньшую константу на GPU (ядро вместо Python-цикла по
    чанкам); torch-путь численно эквивалентен (tests/test_gated_delta.py) и
    служит эталоном для fla: тест сравнивает оба пути между собой.

    ``initial_state``/``output_final_state`` — для инкрементального инференса.
    Наружный layout состояния единый: (B, H, V, K); fla внутри использует
    (B, H, K, V), поэтому на границе делаем transpose.

    ``use_qk_l2norm_in_kernel``: q/k переданы ненормированными; fla нормирует
    их внутри Triton-ядра (без внешних fp32-копий), а torch-фолбэк — тем же
    fp32 L2-norm перед вызовом.
    """
    if use_fla is None:
        use_fla = q.is_cuda and _fla_available()
    if use_fla:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore

        # fla ожидает (B,T,H,·); возвращает (o, final_state).
        # Все входы (включая g/beta) приводим к одному dtype: Triton-ядро
        # падает на tl.dot(fp32, bf16), если dtype смешаны.
        dt = v.dtype
        qf, kf, vf = q.to(dt), k.to(dt), v.to(dt)
        g = alpha_log.transpose(1, 2).to(dt).contiguous()
        b = beta.transpose(1, 2).to(dt).contiguous()
        init = None
        if initial_state is not None:
            # Состояние (B,H,K,V) в fp32: ht у fla всегда fp32, не теряем
            # точность декодирования, понижая его до bf16 dt.
            init = initial_state.transpose(-1, -2).to(torch.float32).contiguous()
        o, final_state = chunk_gated_delta_rule(
            qf.transpose(1, 2).contiguous(), kf.transpose(1, 2).contiguous(),
            vf.transpose(1, 2).contiguous(),
            g=g, beta=b, scale=scale,
            initial_state=init,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        o = o.transpose(1, 2)
        if output_final_state:
            if final_state is not None:
                final_state = final_state.transpose(-1, -2)
            return o, final_state
        return o
    if use_qk_l2norm_in_kernel:
        q = F.normalize(q.float(), p=2, dim=-1).to(v.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(v.dtype)
    return chunk_gated_delta_torch(
        q, k, v, alpha_log, beta, scale=scale, chunk=chunk,
        initial_state=initial_state, output_final_state=output_final_state,
    )
