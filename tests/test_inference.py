"""Проверка инференса на крошечной модели (без обучения, CPU).

Покрывает: логиты, причинность, сэмплирование, генерацию, perplexity,
загрузку чекпоинта и EMA-весов.
"""

import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig
from moe_llm.inference import (generate, load_model, perplexity,
                               sample_next_token)
from moe_llm.model import QwenMoE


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
        max_position_embeddings=512,
    )


def main():
    torch.manual_seed(0)
    cfg = tiny_config()
    cfg.validate()
    model = QwenMoE(cfg)
    model.eval()
    ids = torch.randint(1, cfg.vocab_size, (1, 24))

    # логиты
    out = model(ids, use_mtp=False)
    assert out["logits"].shape == (1, 24, cfg.vocab_size)
    assert torch.isfinite(out["logits"]).all()
    # last_logits_only — тот же последний логит
    last = model(ids, use_mtp=False, last_logits_only=True)["logits"]
    assert last.shape == (1, 1, cfg.vocab_size)
    assert torch.allclose(last[0, -1], out["logits"][0, -1],
                          rtol=1e-4, atol=1e-5)
    print("OK: логиты + last_logits_only")

    # bf16 без autocast (как в инференсе): RoPE не должен раздувать q/k до fp32
    mbf = QwenMoE(cfg).to(torch.bfloat16).eval()
    o_bf = mbf(ids, use_mtp=False)["logits"]
    assert o_bf.dtype == torch.bfloat16
    assert torch.isfinite(o_bf).all()
    print("OK: bf16 forward без autocast")

    # причинность без capacity-дропа
    old_cap = cfg.moe_capacity_factor
    cfg.moe_capacity_factor = 0
    try:
        full = model(ids, use_mtp=False)["logits"][0]
        pref = model(ids[:, :-1], use_mtp=False)["logits"][0, -1]
        delta = (full[-2] - pref).abs().max().item()
        assert delta < 0.5, f"причинность нарушена: max|Δ|={delta}"
        assert int(full[-2].argmax()) == int(pref.argmax())
    finally:
        cfg.moe_capacity_factor = old_cap
    print(f"OK: причинность (max|Δ|={delta:.3g})")

    # сэмплирование
    logits = out["logits"][0, -1]
    assert sample_next_token(logits, temperature=0) == int(logits.argmax())
    assert sample_next_token(logits, temperature=1.0, top_k=1, top_p=1.0) == int(
        logits.argmax()
    )
    g = torch.Generator().manual_seed(1)
    a = sample_next_token(logits, temperature=0.8, top_k=10, top_p=0.9, generator=g)
    assert 0 <= a < cfg.vocab_size
    print("OK: greedy/top-k/top-p сэмплирование")

    # генерация: greedy детерминирована, seed воспроизводим
    prompt = ids[0, :8].tolist()
    a, _ = generate(model, prompt, max_new_tokens=4, temperature=0, seed=1, device="cpu")
    b, _ = generate(model, prompt, max_new_tokens=4, temperature=0, seed=1, device="cpu")
    assert a == b
    t1, _ = generate(model, prompt, max_new_tokens=4, temperature=0.8, top_k=20,
                     top_p=0.9, seed=7, device="cpu")
    t2, _ = generate(model, prompt, max_new_tokens=4, temperature=0.8, top_k=20,
                     top_p=0.9, seed=7, device="cpu")
    assert t1 == t2
    # max_context меньше промпта не должен падать
    t3, _ = generate(model, prompt, max_new_tokens=2, temperature=0, max_context=4,
                     device="cpu")
    assert len(t3) == 2
    print("OK: генерация (greedy/seed/max_context)")

    # perplexity
    toks = torch.randint(1, cfg.vocab_size, (100,)).tolist()
    res = perplexity(model, toks, seq_len=32, device="cpu")
    assert res["tokens"] == 99, res
    assert 0 < res["loss"] < 100
    assert res["bits_per_token"] > 0
    print(f"OK: perplexity (loss={res['loss']:.3f}, ppl={res['ppl']:.1f})")

    # чекпоинт + EMA через load_model
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema = {name: (p.detach().float() * 0.5).to(torch.bfloat16)
               for name, p in model.named_parameters() if p.requires_grad}
        torch.save({"step": 42, "model": raw, "ema": ema}, td / "model.pt")
        (td / "config.json").write_text(
            json.dumps({"model": asdict(cfg)}, ensure_ascii=False), encoding="utf-8"
        )

        m_raw, cfg_raw, meta = load_model(td, device="cpu", dtype="float32")
        assert meta["step"] == 42
        assert meta["ema"] is False
        assert meta["has_ema"] is True
        assert cfg_raw.vocab_size == cfg.vocab_size
        assert torch.equal(m_raw.embed_tokens.weight.cpu(),
                           raw["embed_tokens.weight"].float())

        m_ema, _, meta_ema = load_model(td, device="cpu", dtype="float32",
                                        use_ema=True)
        assert meta_ema["ema"] is True
        assert torch.allclose(
            m_ema.embed_tokens.weight.cpu(),
            raw["embed_tokens.weight"].float() * 0.5,
            rtol=1e-2, atol=1e-3,
        )
        out_ema = m_ema(ids, use_mtp=False)["logits"]
        assert torch.isfinite(out_ema).all()
    print("OK: load_model (raw + EMA, config.json)")

    print("ALL OK: инференс")


if __name__ == "__main__":
    main()
