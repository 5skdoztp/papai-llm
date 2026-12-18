"""Fused causal depthwise conv1d + SiLU with document-boundary masking.

Training/eval hot path (BTC layout, no cache): one Triton forward kernel and
three small backward kernels replace F.pad + F.conv1d + doc_conv1d boundary
correction + F.silu.  The reference torch path (doc_conv1d + silu) is used on
CPU and as a fallback for unsupported dtypes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _conv_silu_fwd_kernel(
        x_ptr, w_ptr, y_ptr, out_ptr, doc_ptr,
        T, C,
        K: tl.constexpr, DILATION: tl.constexpr,
        HAS_DOC: tl.constexpr, STORE_Y: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)

        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = c < C
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        doc_t = 0
        if HAS_DOC:
            doc_t = tl.load(doc_ptr + pid_b * T + pid_t)

        for k in range(0, K):
            lag = (K - 1 - k) * DILATION
            src_t = pid_t - lag
            valid_t = src_t >= 0
            src_safe = tl.where(valid_t, src_t, 0)
            if HAS_DOC:
                same = tl.load(
                    doc_ptr + pid_b * T + src_safe, mask=valid_t, other=-1
                ) == doc_t
                valid_t = valid_t & same
            mask = cmask & valid_t
            xv = tl.load(
                x_ptr + pid_b * T * C + src_safe * C + c,
                mask=mask, other=0.0,
            ).to(tl.float32)
            wv = tl.load(
                w_ptr + c * K + k, mask=cmask, other=0.0
            ).to(tl.float32)
            acc += xv * wv

        y_val = acc.to(out_ptr.dtype.element_ty)
        yf = y_val.to(tl.float32)
        out = yf * tl.sigmoid(yf)
        off = pid_b * T * C + pid_t * C + c
        if STORE_Y:
            tl.store(y_ptr + off, y_val, mask=cmask)
        tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=cmask)

    @triton.jit
    def _silu_bwd_kernel(y_ptr, dy_ptr, g_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(y)
        dsilu = sig * (1.0 + y * (1.0 - sig))
        tl.store(
            g_ptr + offs,
            (dy * dsilu).to(g_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _conv_bwd_dx_kernel(
        g_ptr, w_ptr, dx_ptr, doc_ptr,
        T, C,
        K: tl.constexpr, DILATION: tl.constexpr,
        HAS_DOC: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = c < C
        doc_t = 0
        if HAS_DOC:
            doc_t = tl.load(doc_ptr + pid_b * T + pid_t)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for k in range(0, K):
            lag = (K - 1 - k) * DILATION
            dst_t = pid_t + lag
            valid_t = dst_t < T
            dst_safe = tl.where(valid_t, dst_t, 0)
            if HAS_DOC:
                same = tl.load(
                    doc_ptr + pid_b * T + dst_safe, mask=valid_t, other=-1
                ) == doc_t
                valid_t = valid_t & same
            gv = tl.load(
                g_ptr + pid_b * T * C + dst_safe * C + c,
                mask=cmask & valid_t, other=0.0,
            ).to(tl.float32)
            wv = tl.load(
                w_ptr + c * K + k, mask=cmask, other=0.0
            ).to(tl.float32)
            acc += gv * wv
        off = pid_b * T * C + pid_t * C + c
        tl.store(dx_ptr + off, acc.to(dx_ptr.dtype.element_ty), mask=cmask)

    @triton.jit
    def _conv_bwd_dw_partial_kernel(
        x_ptr, g_ptr, partial_ptr, doc_ptr,
        T, B, C,
        K: tl.constexpr, BLOCK_K: tl.constexpr,
        DILATION: tl.constexpr, HAS_DOC: tl.constexpr,
        CHUNK_T: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_chunk = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = c < C
        k_idx = tl.arange(0, BLOCK_K)
        kmask = k_idx < K
        lag = (K - 1 - k_idx) * DILATION

        acc = tl.zeros((BLOCK_K, BLOCK_C), dtype=tl.float32)
        t_start = pid_chunk * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, T)
        base_x = pid_b * T * C
        for u in range(t_start, t_end):
            src_t = u - lag
            valid_t = (src_t >= 0) & kmask
            src_safe = tl.where(valid_t, src_t, 0)
            if HAS_DOC:
                doc_u = tl.load(doc_ptr + pid_b * T + u)
                doc_src = tl.load(
                    doc_ptr + pid_b * T + src_safe,
                    mask=valid_t, other=-1,
                )
                valid_t = valid_t & (doc_src == doc_u)
            mask = valid_t[:, None] & cmask[None, :]
            xv = tl.load(
                x_ptr + base_x + src_safe[:, None] * C + c[None, :],
                mask=mask, other=0.0,
            ).to(tl.float32)
            gv = tl.load(
                g_ptr + base_x + u * C + c,
                mask=cmask, other=0.0,
            ).to(tl.float32)
            acc += xv * gv[None, :]

        off = (
            ((pid_chunk * B + pid_b) * K + k_idx[:, None]) * C
            + c[None, :]
        )
        tl.store(
            partial_ptr + off, acc,
            mask=kmask[:, None] & cmask[None, :],
        )

    @triton.jit
    def _conv_bwd_dw_reduce_kernel(
        partial_ptr, dw_ptr,
        B, C, K, NUM_CHUNKS,
        BLOCK_C: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_c = tl.program_id(1)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = c < C
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for b in range(0, B):
            for ch in range(0, NUM_CHUNKS):
                off = ((ch * B + b) * K + pid_k) * C + c
                acc += tl.load(partial_ptr + off, mask=cmask, other=0.0)
        tl.store(
            dw_ptr + c * K + pid_k,
            acc.to(dw_ptr.dtype.element_ty),
            mask=cmask,
        )


class _FusedCausalConvSiluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, doc_ids: Tensor | None,
                dilation: int):
        B, T, C = x.shape
        K = weight.shape[-1]
        has_doc = doc_ids is not None
        doc_arg = doc_ids if has_doc else x
        y = torch.empty_like(x)
        out = torch.empty_like(x)
        BLOCK_C = 256
        grid = (T, triton.cdiv(C, BLOCK_C), B)
        _conv_silu_fwd_kernel[grid](
            x, weight, y, out, doc_arg,
            T, C,
            K=K, DILATION=dilation,
            HAS_DOC=has_doc, STORE_Y=True,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.save_for_backward(x, weight, y, doc_arg)
        ctx.has_doc = has_doc
        ctx.dilation = dilation
        ctx.K = K
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, weight, y, doc_arg = ctx.saved_tensors
        B, T, C = x.shape
        K = ctx.K
        dilation = ctx.dilation
        has_doc = ctx.has_doc
        grad_out = grad_out.contiguous()

        g = torch.empty_like(grad_out)
        n = g.numel()
        BLOCK = 1024
        _silu_bwd_kernel[(triton.cdiv(n, BLOCK),)](
            y, grad_out, g, n,
            BLOCK=BLOCK, num_warps=4,
        )

        BLOCK_C = 256
        dx = torch.empty_like(x)
        grid_dx = (T, triton.cdiv(C, BLOCK_C), B)
        _conv_bwd_dx_kernel[grid_dx](
            g, weight, dx, doc_arg,
            T, C,
            K=K, DILATION=dilation,
            HAS_DOC=has_doc, BLOCK_C=BLOCK_C,
            num_warps=4,
        )

        CHUNK_T = 128
        num_chunks = max(1, triton.cdiv(T, CHUNK_T))
        BLOCK_K = triton.next_power_of_2(K)
        partial = torch.empty(
            (num_chunks, B, K, C), device=x.device, dtype=torch.float32
        )
        grid_dw = (num_chunks, triton.cdiv(C, BLOCK_C), B)
        _conv_bwd_dw_partial_kernel[grid_dw](
            x, g, partial, doc_arg,
            T, B, C,
            K=K, BLOCK_K=BLOCK_K,
            DILATION=dilation, HAS_DOC=has_doc,
            CHUNK_T=CHUNK_T, BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        dw = torch.empty((C, K), device=x.device, dtype=weight.dtype)
        grid_red = (K, triton.cdiv(C, BLOCK_C))
        _conv_bwd_dw_reduce_kernel[grid_red](
            partial, dw,
            B, C, K, num_chunks,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        return dx, dw.view_as(weight), None, None


def fused_causal_conv_silu(
    x: Tensor,
    weight: Tensor,
    doc_ids: Tensor | None = None,
    dilation: int = 1,
) -> Tensor:
    """Causal depthwise conv1d + SiLU for x in (B, T, C) layout.

    weight: (C, 1, K) (как у nn.Conv1d groups=C, без bias).
    doc_ids: optional (B, T); taps from another document (or < 0) are zero.
    """
    if not (x.is_cuda and _HAS_TRITON
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)):
        if doc_ids is None:
            B, T, C = x.shape
            K = weight.shape[-1]
            pad = (K - 1) * dilation
            y = F.conv1d(
                F.pad(x.transpose(1, 2), (pad, 0)),
                weight, None, dilation=dilation, groups=C,
            )
        else:
            from .model import doc_conv1d
            y = doc_conv1d(
                x.transpose(1, 2), weight, doc_ids, dilation=dilation,
            )
        return F.silu(y).transpose(1, 2)
    x = x.contiguous()
    w = weight.reshape(weight.shape[0], weight.shape[-1]).contiguous()
    if doc_ids is not None:
        doc_ids = doc_ids.contiguous()
    if not (torch.is_grad_enabled() and (x.requires_grad or w.requires_grad)):
        B, T, C = x.shape
        K = w.shape[-1]
        has_doc = doc_ids is not None
        doc_arg = doc_ids if has_doc else x
        out = torch.empty_like(x)
        BLOCK_C = 256
        grid = (T, triton.cdiv(C, BLOCK_C), B)
        _conv_silu_fwd_kernel[grid](
            x, w, out, out, doc_arg,
            T, C,
            K=K, DILATION=int(dilation),
            HAS_DOC=has_doc, STORE_Y=False,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        return out
    return _FusedCausalConvSiluFn.apply(x, w, doc_ids, int(dilation))
