"""Селективный torch.compile MoE-блока: эквивалентность и dynamic drop/M."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.checkpoint import checkpoint

from moe_llm.config import ModelConfig, TrainConfig
from moe_llm.model import MoEBlock


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_linear_value_heads=4,
        linear_value_head_dim=16,
        linear_layers_ratio=2,
        num_experts=8,
        num_experts_per_tok=2,
        router_top_k=2,
        num_shared_experts=1,
        moe_intermediate_size=32,
        shared_intermediate_size=64,
        num_mtp_layers=0,
        moe_capacity_factor=0.9,  # ненулевой и разный по батчам drop/M
    )


def run(block, x):
    block.zero_grad(set_to_none=True)
    out, aux = checkpoint(block, x, use_reentrant=False)
    loss = out.float().square().mean()
    loss.backward()
    grads = [None if p.grad is None else p.grad.detach().clone()
             for p in block.parameters()]
    return (out.detach().clone(), loss.detach().clone(), grads,
            aux["dropped"].detach().clone())


def main():
    if not torch.cuda.is_available():
        print("SKIP: torch.compile MoE (нет GPU)")
        return
    assert TrainConfig().torch_compile is True, \
        "torch_compile должен быть включён по умолчанию"
    torch.manual_seed(0)
    cfg = tiny_cfg()
    cfg.validate()
    block = MoEBlock(cfg).cuda().to(torch.bfloat16).train()
    xs = [
        torch.randn(1, 256, cfg.hidden_size, device="cuda",
                    dtype=torch.bfloat16,
                    generator=torch.Generator(device="cuda").manual_seed(i),
                    requires_grad=True)
        for i in range(3)
    ]
    eager = [run(block, x) for x in xs]
    drops_e = [float(r[3].item()) for r in eager]
    assert min(drops_e) > 0 and len(set(drops_e)) > 1, drops_e

    keys_before = list(block.state_dict().keys())
    block.forward = torch.compile(block.forward, dynamic=True)
    # первый вход компилирует граф; последующие проверяют dynamic M без
    # повторной специализации под конкретный размер удержанных токенов
    outs = []
    for i, x in enumerate(xs):
        out, loss, grads, drop = run(block, x)
        eo, el, eg, ed = eager[i]
        assert keys_before == list(block.state_dict().keys())
        assert all("_orig_mod" not in k for k in keys_before)
        assert abs(float(drop.item()) - float(ed.item())) < 1e-6
        assert torch.isfinite(out).all()
        assert torch.allclose(out, eo, rtol=1e-2, atol=0.05), (
            i, (out - eo).abs().max().item()
        )
        assert abs(float(loss.item()) - float(el.item())) < 1e-3, i
        mx = max(
            (a - b).abs().max().item()
            for a, b in zip(grads, eg) if a is not None and b is not None
        )
        assert mx < 1e-3, (i, mx)
        outs.append(out)
    print("OK: torch.compile MoE (dynamic drop/M, checkpoint, grads)")


if __name__ == "__main__":
    main()
