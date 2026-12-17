"""RoPE-кэш должен достраиваться при позициях больше max_pos.

Регрессия: seq_len подняли 4096 -> 8192, а кэш был на 4096 позиций;
cos[positions] уходил за границы и давал CUDA device-side assert.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.model import Rotary


def test_extends_beyond_max_pos():
    rope = Rotary(head_dim=64, theta=1_000_000.0, max_pos=4096)
    cos, sin = rope(torch.arange(8192))
    assert cos.shape == (8192, 64), cos.shape
    assert sin.shape == (8192, 64), sin.shape
    assert rope.max_pos == 8192


def test_does_not_rebuild_when_cache_is_big_enough():
    rope = Rotary(head_dim=32, theta=1_000_000.0, max_pos=4096)
    rope(torch.arange(4096))
    ptr = rope._cache[0].data_ptr()
    rope(torch.arange(4096))
    assert rope._cache[0].data_ptr() == ptr


def test_short_after_long_keeps_cache():
    rope = Rotary(head_dim=32, theta=1_000_000.0, max_pos=4096)
    rope(torch.arange(8192))
    cos, _ = rope(torch.arange(64))
    assert cos.shape == (64, 32)
    assert rope._cache[0].shape == (8192, 32)


def test_position_limit_matches_max():
    pos = torch.arange(128)
    a = Rotary(head_dim=32, theta=1_000_000.0, max_pos=4096)
    b = Rotary(head_dim=32, theta=1_000_000.0, max_pos=4096)
    cos_a, sin_a = a(pos)
    cos_b, sin_b = b(pos, position_limit=128)
    assert torch.equal(cos_a, cos_b) and torch.equal(sin_a, sin_b)
    # предел больше max_pos достраивает кэш без max() по позициям
    c = Rotary(head_dim=32, theta=1_000_000.0, max_pos=64)
    c(pos, position_limit=8192)
    assert c.max_pos == 8192
    # короткий вызов с пределом не уменьшает уже построенный кэш
    ptr = b._cache[0].data_ptr()
    b(pos, position_limit=64)
    assert b._cache[0].data_ptr() == ptr


def main():
    test_extends_beyond_max_pos()
    test_does_not_rebuild_when_cache_is_big_enough()
    test_short_after_long_keeps_cache()
    test_position_limit_matches_max()
    print("OK: RoPE cache tests passed")


if __name__ == "__main__":
    main()
