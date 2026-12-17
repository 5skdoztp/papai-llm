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


def main():
    check(1, 7)
    check(5, 1024)
    print("OK: chunked CE == F.cross_entropy (loss, grads, ignore_index)")


if __name__ == "__main__":
    main()
