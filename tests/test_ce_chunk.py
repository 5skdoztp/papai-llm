"""Чанковый CE эквивалентен полному F.cross_entropy (loss + градиенты)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from moe_llm.model import chunked_cross_entropy


def check(chunk_a: int, chunk_b: int):
    torch.manual_seed(0)
    T, H, V = 37, 24, 128
    hidden = torch.randn(T, H, requires_grad=True)
    weight = torch.randn(V, H, requires_grad=True)
    labels = torch.randint(0, V, (T,))
    labels[3] = -100
    labels[11] = -100
    labels[-1] = -100

    loss_a = chunked_cross_entropy(hidden, weight, labels, chunk=chunk_a)
    loss_b = chunked_cross_entropy(
        hidden.detach(), weight.detach(), labels, chunk=chunk_b
    )
    assert torch.allclose(loss_a, loss_b, atol=1e-5), (loss_a, loss_b)

    ref_loss = F.cross_entropy(hidden @ weight.t(), labels)
    assert abs(loss_a.item() - ref_loss.item()) < 1e-5, (
        loss_a.item(), ref_loss.item()
    )

    g_h, g_w = torch.autograd.grad(loss_a, (hidden, weight))
    g_h_ref, g_w_ref = torch.autograd.grad(ref_loss, (hidden, weight))
    assert torch.allclose(g_h, g_h_ref, atol=1e-5), (
        (g_h - g_h_ref).abs().max()
    )
    assert torch.allclose(g_w, g_w_ref, atol=1e-5), (
        (g_w - g_w_ref).abs().max()
    )

    # eval/no_grad и полностью замаскированные метки
    with torch.no_grad():
        assert torch.allclose(
            chunked_cross_entropy(hidden.detach(), weight.detach(), labels,
                                  chunk=chunk_a),
            ref_loss.detach(),
            atol=1e-5,
        )
        none = torch.full((T,), -100, dtype=torch.long)
        assert chunked_cross_entropy(
            hidden.detach(), weight.detach(), none, chunk=chunk_a
        ).item() == 0.0


def check_cuda():
    if not torch.cuda.is_available():
        print("SKIP: fused CE CUDA (нет GPU)")
        return
    device = "cuda"
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        T, H, V = 64, 32, 512
        hidden = torch.randn(T, H, device=device, dtype=dtype)
        weight = torch.randn(V, H, device=device, dtype=dtype)
        labels = torch.randint(0, V, (T,), device=device)
        labels[3] = -100
        labels[11] = -100
        labels[-1] = -100
        tol = 1e-5 if dtype == torch.float32 else 1e-2
        for chunk in (1, 7, 64):
            h = hidden.detach().clone().requires_grad_(True)
            w = weight.detach().clone().requires_grad_(True)
            loss = chunked_cross_entropy(h, w, labels, chunk=chunk)
            (loss * 1.7).backward()

            hr = hidden.detach().clone().requires_grad_(True)
            wr = weight.detach().clone().requires_grad_(True)
            ref = F.cross_entropy(hr @ wr.t(), labels, ignore_index=-100)
            (ref * 1.7).backward()

            assert abs(loss.item() - ref.item()) < tol * max(1.0, abs(ref.item())), (
                dtype, chunk, loss.item(), ref.item()
            )
            for a, b, name in ((h.grad, hr.grad, "dh"),
                               (w.grad, wr.grad, "dw")):
                rel = ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
                assert rel < tol, (dtype, chunk, name, rel)

        with torch.no_grad():
            got = chunked_cross_entropy(hidden, weight, labels, chunk=7)
            ref = F.cross_entropy(hidden @ weight.t(), labels,
                                  ignore_index=-100)
            assert abs(got.item() - ref.item()) < tol * max(1.0, abs(ref.item()))
            none = torch.full((T,), -100, dtype=torch.long, device=device)
            assert chunked_cross_entropy(
                hidden, weight, none, chunk=7
            ).item() == 0.0

    # многомерный hidden и частичный requires_grad
    hidden = torch.randn(2, 5, 32, device=device, requires_grad=True)
    weight = torch.randn(128, 32, device=device, requires_grad=True)
    labels = torch.randint(0, 128, (2, 5), device=device)
    chunked_cross_entropy(hidden, weight, labels, chunk=4).backward()
    assert hidden.grad.shape == hidden.shape
    assert weight.grad.shape == weight.shape


def main():
    check(1, 7)
    check(5, 1024)
    check_cuda()
    print("OK: chunked CE == F.cross_entropy (loss, grads, ignore_index)")


if __name__ == "__main__":
    main()
