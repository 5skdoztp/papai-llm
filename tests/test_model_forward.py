"""Smoke: forward/backward, градиенты, сходимость на игрушечной конфигурации."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig
from moe_llm.model import QwenMoE
from moe_llm.optimizer import Int8AdamW


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=4096,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_linear_value_heads=4,
        linear_value_head_dim=64,
        linear_layers_ratio=2,
        num_experts=8,
        num_experts_per_tok=2,
        router_top_k=2,
        num_shared_experts=1,
        moe_intermediate_size=128,
        shared_intermediate_size=256,
        num_mtp_layers=1,
    )


def main():
    torch.manual_seed(0)
    cfg = tiny_config()
    cfg.validate()
    model = QwenMoE(cfg)
    model.train()

    B, T = 2, 128
    ids = torch.randint(0, cfg.vocab_size, (B, T))
    out = model(ids, labels=ids)
    loss = out["loss"]
    print(f"initial loss: {loss.item():.4f} (ожидается ~ln({cfg.vocab_size})={torch.tensor(float(cfg.vocab_size)).log():.3f})")
    assert torch.isfinite(loss)
    assert "mtp0" in out["mtp_losses"]

    total_loss = loss + 0.1 * sum(out["mtp_losses"].values())
    total_loss.backward()

    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert not no_grad, f"нет градиентов: {no_grad[:5]}"
    nan = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not nan, f"NaN/Inf градиенты: {nan[:5]}"
    print("градиенты есть у всех параметров, NaN нет")

    # шаг int8-AdamW: должен уменьшать loss на маленькой выборке
    opt = Int8AdamW(model.trainable_groups(0.1), lr=3e-3, betas=(0.9, 0.95))
    losses = []
    for step in range(30):
        out = model(ids, labels=ids)
        l = out["loss"] + 0.1 * sum(out["mtp_losses"].values())
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(l.item())
        if not torch.isfinite(torch.tensor(losses[-1])):
            print("FAIL: нечисленный loss на шаге", step)
            sys.exit(1)
    print("loss по шагам:", " ".join(f"{x:.3f}" for x in losses[::5]))
    assert losses[-1] < losses[0] * 0.9, "loss не уменьшается — оптимизатор сломан"

    # int8 AdamW должен повторять fp32 AdamW (exact) на той же задаче
    torch.manual_seed(0)
    model2 = QwenMoE(cfg)
    opt2 = Int8AdamW(model2.trainable_groups(0.1), lr=3e-3, betas=(0.9, 0.95), exact=True)
    losses2 = []
    for step in range(30):
        out = model2(ids, labels=ids)
        l = out["loss"] + 0.1 * sum(out["mtp_losses"].values())
        opt2.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model2.parameters(), 1.0)
        opt2.step()
        losses2.append(l.item())
    # Сравниваем с начальным loss: у финального почти нулевого loss
    # относительная разница нестабильна (траектории чуть расходятся).
    rel = abs(losses[-1] - losses2[-1]) / max(1e-9, abs(losses[0]))
    print(f"int8 vs exact: {losses[-1]:.4f} / {losses2[-1]:.4f} (rel diff {rel:.1%} от старта)")
    assert rel < 0.15, "int8 AdamW слишком далеко от fp32 — квантование сломано"

    # --resume: загрузка состояния не должна менять dtype int8/fp32 и шаг
    sd = opt.state_dict()
    model3 = QwenMoE(cfg)
    opt3 = Int8AdamW(model3.trainable_groups(0.1), lr=3e-3, betas=(0.9, 0.95))
    opt3.load_state_dict(sd)
    p3 = next(p for p in opt3.param_groups[0]["params"] if p in opt3.state)
    s3 = opt3.state[p3]
    assert s3["m_q"].dtype == torch.int8, "m_q после resume не int8"
    assert s3["l_q"].dtype == torch.int8, "l_q после resume не int8"
    assert s3["m_s"].dtype == torch.float32, "m_s после resume не fp32"
    assert s3["l_s"].dtype == torch.float32, "l_s после resume не fp32"
    assert s3["step"] == 30, f"шаг Adam после resume = {s3['step']}, ожидали 30"
    out3 = model3(ids, labels=ids)
    opt3.zero_grad(set_to_none=True)
    out3["loss"].backward()
    opt3.step()
    print("OK: resume оптимизатора сохраняет dtype int8/fp32 и шаг")

    # балансировка MoE: обновление bias не должно ломать forward
    loads = [out["aux"]["load"]]
    model.update_moe_balance(loads)
    _ = model(ids, labels=ids)
    b = model.layers[0].moe.router_bias
    assert b.dtype == torch.float32, f"router_bias после шага = {b.dtype}, ожидали fp32"
    # resume: буфер должен вернуться в fp32 после загрузки в bf16-модель
    model_bf16 = QwenMoE(cfg).to(torch.bfloat16)
    model_bf16.load_state_dict(model.state_dict())
    assert model_bf16.layers[0].moe.router_bias.dtype == torch.bfloat16
    model_bf16.router_bias_fp32()
    assert model_bf16.layers[0].moe.router_bias.dtype == torch.float32
    print("OK: forward/backward/int8-adamw/balance/router_bias-fp32")


if __name__ == "__main__":
    main()
