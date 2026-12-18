"""torch.compile GatedDeltaNet: эквивалентность, разные границы документов."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig
from moe_llm.model import GatedDeltaNet, doc_segments_from_ids
from moe_llm.trainer import quiet_compile_warnings


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_linear_value_heads=2,
        linear_value_head_dim=32,
        linear_layers_ratio=2,
        num_experts=4,
        num_experts_per_tok=2,
        router_top_k=2,
        num_shared_experts=1,
        moe_intermediate_size=32,
        shared_intermediate_size=64,
        num_mtp_layers=0,
        max_position_embeddings=512,
    )


def make_ctx(bounds, T):
    doc_ids = torch.zeros(1, T, dtype=torch.long, device="cuda")
    for i in range(1, len(bounds)):
        doc_ids[:, bounds[i - 1]:bounds[i]] = i
    return doc_ids, doc_segments_from_ids(doc_ids)


def run(module, x, ctx):
    module.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    out = module(x, doc_ctx=ctx)
    out.float().square().mean().backward()
    grads = [
        None if p.grad is None else p.grad.detach().clone()
        for p in module.parameters()
    ]
    return out.detach().clone(), grads


def main():
    if not torch.cuda.is_available():
        print("SKIP: torch.compile DeltaNet (нет GPU)")
        return
    quiet_compile_warnings()
    cfg = tiny_cfg()
    cfg.validate()
    torch.manual_seed(0)
    T = 256
    module = GatedDeltaNet(cfg).cuda().to(torch.bfloat16).train()
    x = torch.randn(1, T, cfg.hidden_size, device="cuda",
                    dtype=torch.bfloat16,
                    generator=torch.Generator(device="cuda").manual_seed(0))
    ctxs = [make_ctx([0, 100, 180, T], T), make_ctx([0, T], T)]
    ref = [run(module, x, ctx) for ctx in ctxs]
    module.forward = torch.compile(module.forward, dynamic=True)
    for i, ctx in enumerate(ctxs):
        out, grads = run(module, x, ctx)
        ro, rg = ref[i]
        assert torch.allclose(out, ro, rtol=1e-2, atol=5e-2), (
            i, (out - ro).abs().max().item()
        )
        mx = max(
            (a - b).abs().max().item()
            for a, b in zip(grads, rg) if a is not None and b is not None
        )
        assert mx < 5e-3, (i, mx)
    print("OK: torch.compile DeltaNet (эквивалентность, разные doc_ctx)")


if __name__ == "__main__":
    main()
