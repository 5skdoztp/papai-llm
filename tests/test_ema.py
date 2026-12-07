"""Тесты EMA весов: инициализация, обновление, сброс, горизонт из конфига."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

from moe_llm.config import TrainConfig
from moe_llm.optimizer import EMA


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))


def test_init_matches_model():
    m = make_model()
    ema = EMA(m, decay=0.99, dtype=torch.float32, offload=True)
    for name, p in m.named_parameters():
        assert torch.equal(ema.shadow[name], p.detach().float().cpu()), name


def test_update_moves_toward_model():
    m = make_model()
    ema = EMA(m, decay=0.5, dtype=torch.float32, offload=True)
    old = {n: p.detach().clone() for n, p in m.named_parameters()}
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    ema.update(m)
    for name, p in m.named_parameters():
        expected = 0.5 * old[name] + 0.5 * p.detach()
        assert torch.allclose(ema.shadow[name], expected, atol=1e-5), name


def test_decay_zero_copies_model():
    m = make_model()
    ema = EMA(m, decay=0.0, dtype=torch.float32, offload=False)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(2.0)
    ema.update(m)
    for name, p in m.named_parameters():
        assert torch.allclose(ema.shadow[name], p.detach(), atol=1e-6), name


def test_reset_snapshot_equals_current_weights():
    """--reset-ema: новая EMA = текущие веса, старая история забыта."""
    m = make_model()
    ema = EMA(m, decay=0.9, dtype=torch.float32)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    ema.update(m)
    ema = EMA(m, decay=0.99, dtype=torch.float32)
    for name, p in m.named_parameters():
        assert torch.allclose(ema.shadow[name], p.detach(), atol=1e-6), name


def test_config_horizon_is_sane():
    tc = TrainConfig()
    horizon = tc.ema_update_every / (1.0 - tc.ema_decay)
    # горизонт должен быть в пределах нескольких тысяч шагов, а не десятков
    assert 500 <= horizon <= 5000, horizon


def main():
    test_init_matches_model()
    test_update_moves_toward_model()
    test_decay_zero_copies_model()
    test_reset_snapshot_equals_current_weights()
    test_config_horizon_is_sane()
    print("OK: EMA tests passed")


if __name__ == "__main__":
    main()
