"""fp32-master для dim<=1: gains норм не должны «замерзать» в bf16.

Без мастера шаг lr (~1e-3) меньше половины ULP bf16 при |p|=1 (~0.004),
поэтому каждое обновление округляется обратно и параметр стоит на месте.
Проверяем, что с мастером он реально двигается, состояние fp32 и переживает
state_dict/load.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig
from moe_llm.model import QwenMoE
from moe_llm.optimizer import Int8AdamW


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        num_linear_value_heads=2, linear_value_head_dim=32,
        linear_layers_ratio=2, num_experts=4, num_experts_per_tok=2,
        router_top_k=2, num_shared_experts=1, moe_intermediate_size=32,
        shared_intermediate_size=64, num_mtp_layers=0,
        max_position_embeddings=64,
    )


def main():
    mc = tiny_config()
    mc.validate()
    torch.manual_seed(0)
    model = QwenMoE(mc).to(torch.bfloat16)
    opt = Int8AdamW(model.trainable_groups(0.1), lr=1e-3, betas=(0.9, 0.95))

    params = dict(model.named_parameters())
    norm_name = "layers.0.input_norm.weight"
    p = params[norm_name]
    assert p.dtype == torch.bfloat16 and torch.equal(
        p.detach(), torch.ones_like(p)), "норма должна стартовать с 1.0"

    # постоянный градиент, как при реальном обучении (Adam даёт шаг ~lr)
    for _ in range(200):
        for q in model.parameters():
            q.grad = None
        p.grad = torch.full_like(p, -1.0)
        opt.step()

    delta = float((p.detach().float() - 1.0).abs().max())
    st = opt.state[p]
    print(f"norm Δmax за 200 шагов: {delta:.5f}  p32 dtype={st['p32'].dtype}")
    assert delta > 0.01, "bf16-норма не сдвинулась — fp32-master не работает"
    assert st["p32"].dtype == torch.float32, "мастер должен быть fp32"
    assert st["step"] == 200, st["step"]
    print("OK: dim<=1 двигается через fp32-master")

    # 2D-параметры по-прежнему на int8-состояниях
    name2d = next(n for n, q in model.named_parameters() if q.dim() > 1)
    model.zero_grad(set_to_none=True)
    params[name2d].grad = torch.zeros_like(params[name2d])
    opt.step()
    st2 = opt.state[params[name2d]]
    assert st2["m_q"].dtype == torch.int8, "2D-параметр ушёл с int8-пути"
    print("OK: 2D-параметры остаются на int8")

    # state_dict/load сохраняет мастер и счётчик шага
    sd = opt.state_dict()
    torch.manual_seed(0)
    model2 = QwenMoE(mc).to(torch.bfloat16)
    opt2 = Int8AdamW(model2.trainable_groups(0.1), lr=1e-3, betas=(0.9, 0.95))
    opt2.load_state_dict(sd)
    p2 = dict(model2.named_parameters())[norm_name]
    st2b = opt2.state[p2]
    assert st2b["p32"].dtype == torch.float32, st2b["p32"].dtype
    assert st2b["step"] == 200, st2b["step"]
    assert torch.equal(st2b["p32"], st["p32"]), "мастер не восстановился"
    print("OK: fp32-master переживает state_dict/load")

    print("ALL OK: fp32-master для dim<=1")


if __name__ == "__main__":
    main()
