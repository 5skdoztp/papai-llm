"""Fused causal depthwise conv1d + SiLU (Triton) == doc_conv1d + silu."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from moe_llm.fused_conv import fused_causal_conv_silu
from moe_llm.model import doc_conv1d, doc_segments_from_ids


def reference(x, weight, doc_ids, dilation):
    B, T, C = x.shape
    xb = x.transpose(1, 2).contiguous()
    if doc_ids is None:
        pad = (weight.shape[-1] - 1) * dilation
        y = F.conv1d(F.pad(xb, (pad, 0)), weight, None,
                     dilation=dilation, groups=C)
    else:
        y = doc_conv1d(xb, weight, doc_ids, dilation=dilation,
                       segments=doc_segments_from_ids(doc_ids))
    return F.silu(y).transpose(1, 2)


def check(dtype, dilation, with_docs, device="cpu"):
    torch.manual_seed(0)
    B, T, C, K = 2, 97, 192, 4
    x = torch.randn(B, T, C, dtype=dtype, device=device, requires_grad=True)
    w = torch.randn(C, 1, K, dtype=dtype, device=device, requires_grad=True)
    go = torch.randn(B, T, C, dtype=dtype, device=device)
    if with_docs:
        doc_ids = torch.zeros(B, T, dtype=torch.long, device=device)
        for b in range(B):
            cuts = [0, 11 + b * 7, 40 + b * 3, T]
            for i in range(len(cuts) - 1):
                doc_ids[b, cuts[i]:cuts[i + 1]] = i
    else:
        doc_ids = None

    xr, wr = x.detach().clone().requires_grad_(True), \
        w.detach().clone().requires_grad_(True)
    xf, wf = x.detach().clone().requires_grad_(True), \
        w.detach().clone().requires_grad_(True)
    yr = reference(xr, wr, doc_ids, dilation)
    yf = fused_causal_conv_silu(xf, wf, doc_ids, dilation)
    yr.backward(go)
    yf.backward(go)
    rels = []
    for a, b in ((yf, yr), (xf.grad, xr.grad), (wf.grad, wr.grad)):
        rels.append(((a - b).norm()
                     / b.norm().clamp_min(1e-30)).item())
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    assert max(rels) < tol, (dtype, dilation, with_docs, device, rels)
    print(f"OK: fused_conv {device} {dtype} dil={dilation} "
          f"docs={with_docs} rel={max(rels):.2e}")


def main():
    check(torch.float32, 1, True)
    check(torch.float32, 3, True)
    check(torch.float32, 1, False)
    cuda = torch.cuda.is_available()
    if cuda:
        check(torch.float32, 1, True, "cuda")
        check(torch.float32, 3, True, "cuda")
        check(torch.float32, 1, False, "cuda")
        check(torch.bfloat16, 1, True, "cuda")
        check(torch.bfloat16, 3, True, "cuda")
        check(torch.bfloat16, 1, False, "cuda")
    print("ALL OK: fused conv" + ("" if cuda else " (CPU fallback)"))


if __name__ == "__main__":
    main()
