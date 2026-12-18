"""Fused linear cross-entropy: логиты чанками, CE-эпилог в Triton.

В отличие от ``checkpoint(F.cross_entropy(hidden @ weight.T))`` здесь нет
повторного счёта логитов на backward и нет полного fp32-log-softmax:

* логиты чанка (M, V) считаются обычным matmul (bf16/fp16/fp32);
* Triton-керн делает online-softmax по строке, сразу пишет loss и (если нужен
  backward) перезаписывает буфер логитов в dlogits;
* градиенты hidden/weight считаются тут же, в forward, и сохраняются для
  backward. Поэтому backward не пересчитывает логиты.

Пиковая память — один чанк логитов вместо полного (T, V) и без fp32-копии
log-softmax. Математически это тот же средний CE, что F.cross_entropy.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


DEFAULT_CE_CHUNK = 512
_BLOCK_V = 1024


if _HAS_TRITON:

    @triton.jit
    def _ce_fwd_bwd_kernel(
        logits_ptr, labels_ptr, loss_ptr,
        V, inv_denom_ptr,
        ignore_index,
        WRITE_DLOGITS: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_off = row.to(tl.int64) * V
        inv_denom = tl.load(inv_denom_ptr).to(tl.float32)

        label = tl.load(labels_ptr + row)
        is_ignore = label == ignore_index
        # Для ignore_index не читаем logits[label] (он может быть вне словаря).
        safe_label = tl.where(is_ignore, 0, label)

        # pass 1: online max/sumexp по словарю
        m = -float("inf")
        s = 0.0
        for start in range(0, V, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(
                logits_ptr + row_off + offs, mask=mask,
                other=-float("inf"),
            ).to(tl.float32)
            block_max = tl.max(x, axis=0)
            m_new = tl.maximum(m, block_max)
            s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new

        label_logit = tl.load(logits_ptr + row_off + safe_label).to(tl.float32)
        loss = tl.log(s) + m - label_logit
        loss = tl.where(is_ignore, 0.0, loss)
        tl.store(loss_ptr + row, loss)

        if WRITE_DLOGITS:
            inv_s = 1.0 / s
            for start in range(0, V, BLOCK_V):
                offs = start + tl.arange(0, BLOCK_V)
                mask = offs < V
                x = tl.load(
                    logits_ptr + row_off + offs, mask=mask, other=0.0,
                ).to(tl.float32)
                d = tl.exp(x - m) * inv_s
                d = tl.where(offs == safe_label, d - 1.0, d)
                d = tl.where(is_ignore, 0.0, d) * inv_denom
                tl.store(
                    logits_ptr + row_off + offs,
                    d.to(logits_ptr.dtype.element_ty), mask=mask,
                )


def _ce_chunk_reference(hidden: Tensor, weight: Tensor, labels: Tensor,
                        ignore_index: int) -> Tensor:
    return F.cross_entropy(hidden @ weight.t(), labels,
                           ignore_index=ignore_index, reduction="sum")


def _chunked_ce_reference(hidden: Tensor, weight: Tensor, labels: Tensor,
                          ignore_index: int, chunk: int) -> Tensor:
    H = hidden.shape[-1]
    h = hidden.reshape(-1, H)
    y = labels.reshape(-1)
    total = torch.zeros((), device=h.device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled()
    for s in range(0, h.shape[0], chunk):
        hc = h[s:s + chunk]
        yc = y[s:s + chunk]
        if use_ckpt:
            l = checkpoint(_ce_chunk_reference, hc, weight, yc, ignore_index,
                           use_reentrant=False, preserve_rng_state=False)
        else:
            l = _ce_chunk_reference(hc, weight, yc, ignore_index)
        total = total + l.float()
    denom = (y != ignore_index).sum().clamp_min(1).to(total.dtype)
    return total / denom


class _FusedLinearCrossEntropy(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, weight, labels, ignore_index, chunk,
                need_grad_h, need_grad_w):
        h = hidden.reshape(-1, hidden.shape[-1])
        y = labels.reshape(-1)
        M, H = h.shape
        V = weight.shape[0]
        device = h.device

        denom = (y != ignore_index).sum().clamp_min(1).to(torch.float32)
        inv_denom = (1.0 / denom).to(torch.float32)
        total = torch.zeros((), device=device, dtype=torch.float32)

        need_grad = need_grad_h or need_grad_w
        grad_h = torch.zeros_like(h) if need_grad_h else None
        grad_w = torch.zeros_like(weight) if need_grad_w else None

        for s in range(0, M, chunk):
            hc = h[s:s + chunk]
            yc = y[s:s + chunk]
            rows = hc.shape[0]
            logits = hc @ weight.t()
            loss_rows = torch.empty((rows,), device=device, dtype=torch.float32)
            _ce_fwd_bwd_kernel[(rows,)](
                logits, yc, loss_rows,
                V, inv_denom, ignore_index,
                WRITE_DLOGITS=need_grad, BLOCK_V=_BLOCK_V,
                num_warps=max(1, _BLOCK_V // 256),
            )
            total = total + loss_rows.sum()
            if need_grad:
                # Керн перезаписал logits в dlogits (масштаб 1/denom).
                if need_grad_h:
                    grad_h[s:s + rows] = logits @ weight
                if need_grad_w:
                    # addmm_ без временного (V, H) тензора: пик CE меньше на
                    # размер градиента веса (~200 МиБ для V=65536, H=1536).
                    grad_w.addmm_(logits.t(), hc)

        ctx.save_for_backward(grad_h, grad_w)
        ctx.hidden_shape = hidden.shape
        ctx.need_grad_h = need_grad_h
        ctx.need_grad_w = need_grad_w
        return total * inv_denom

    @staticmethod
    def backward(ctx, grad_output):
        grad_h, grad_w = ctx.saved_tensors
        if grad_h is not None:
            grad_h.mul_(grad_output.to(grad_h.dtype))
            grad_h = grad_h.reshape(ctx.hidden_shape)
        if grad_w is not None:
            grad_w.mul_(grad_output.to(grad_w.dtype))
        return grad_h, grad_w, None, None, None, None, None


def fused_linear_cross_entropy(hidden: Tensor, weight: Tensor, labels: Tensor,
                               ignore_index: int = -100,
                               chunk: int = DEFAULT_CE_CHUNK) -> Tensor:
    """Средний CE без полного тензора логитов и без recompute на backward.

    CUDA + bf16/fp16/fp32 и Triton — быстрый путь; остальное — прежний
    чанковый torch-путь с checkpoint (численно тот же).
    """
    supported = (
        hidden.is_cuda and weight.is_cuda and _HAS_TRITON
        and hidden.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.dtype == hidden.dtype
    )
    if not supported:
        return _chunked_ce_reference(hidden, weight, labels,
                                     ignore_index, chunk)

    need_grad = torch.is_grad_enabled() and (
        hidden.requires_grad or weight.requires_grad
    )
    if not need_grad:
        return _FusedLinearCrossEntropy.apply(
            hidden, weight, labels, ignore_index, chunk, False, False
        )
    return _FusedLinearCrossEntropy.apply(
        hidden, weight, labels, ignore_index, chunk,
        hidden.requires_grad, weight.requires_grad,
    )
