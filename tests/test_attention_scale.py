"""Масштаб SDPA: attention_scaling — множитель к 1/sqrt(head_dim).

Регрессия: в SDPA передавался scale=attention_scaling (по умолчанию 1.0),
из-за чего логиты q·k после RMSNorm были в sqrt(head_dim) раз больше нормы.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from moe_llm.config import ModelConfig
from moe_llm.model import GatedAttention


def tiny_config(**kw) -> ModelConfig:
    return ModelConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_linear_value_heads=4,
        linear_value_head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        router_top_k=2,
        moe_intermediate_size=32,
        shared_intermediate_size=64,
        **kw,
    )


def test_default_is_standard_scale():
    attn = GatedAttention(tiny_config())
    assert math.isclose(attn.attn_scale, 1.0 / math.sqrt(16), rel_tol=1e-7)
    # именно это значение SDPA использовала бы при scale=None
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    actual = F.scaled_dot_product_attention(
        q, k, v, is_causal=True, scale=attn.attn_scale)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_scaling_is_a_multiplier():
    attn = GatedAttention(tiny_config(attention_scaling=2.0))
    assert math.isclose(attn.attn_scale, 2.0 / math.sqrt(16), rel_tol=1e-7)


def test_logits_are_not_overheated():
    """После RMSNorm q/k стандартный масштаб даёт логиты порядка 1."""
    attn = GatedAttention(tiny_config())
    torch.manual_seed(0)
    q = F.rms_norm(torch.randn(4096, 16), (16,))
    k = F.rms_norm(torch.randn(4096, 16), (16,))
    logits = (q @ k.T) * attn.attn_scale
    std = logits.std().item()
    assert 0.5 < std < 2.0, f"std логитов {std:.3f}, ожидался ~1"


def main():
    test_default_is_standard_scale()
    test_scaling_is_a_multiplier()
    test_logits_are_not_overheated()
    print("OK: attention scale tests passed")


if __name__ == "__main__":
    main()
