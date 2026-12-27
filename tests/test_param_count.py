"""Сверка аналитических формул с реальными весами модели (meta-устройство)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig
from moe_llm.model import QwenMoE, estimate_counts


def build_meta(cfg: ModelConfig) -> QwenMoE:
    with torch.device("meta"):
        return QwenMoE(cfg)


def real_counts(model: QwenMoE) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    return total, sum(b.numel() for b in model.buffers() if b.is_floating_point())


def main():
    cfg = ModelConfig()
    cfg.validate()
    model = build_meta(cfg)
    total, buffers = real_counts(model)
    est = estimate_counts(cfg)

    print(
        f"hidden={cfg.hidden_size} layers={cfg.num_hidden_layers} "
        f"({cfg.n_attn_layers} attn + {cfg.n_linear_layers} delta)  "
        f"experts={cfg.num_experts} (активных {cfg.num_experts_per_tok}"
        f"+{cfg.num_shared_experts} shared)  vocab={cfg.vocab_size}"
    )
    print(f"реальные веса (meta): {total:,}  (буферы {buffers:,})")
    print(f"аналитика:            {est['total']:,}")
    print(f"активные (аналитика): {est['active']:,}  ratio {est['ratio']:.2f}x")
    print(f"                          {(est['active']/total)*100:.1f}% от полных")

    assert total == est["total"], (
        f"расхождение: model={total:,} vs формула={est['total']:,}"
    )
    assert est["active"] < total
    assert cfg.num_hidden_layers == 12
    assert cfg.num_experts == 128
    assert cfg.full_attention_last is True
    attn_layers = [i for i in range(cfg.num_hidden_layers)
                   if not cfg.is_linear_layer(i)]
    assert attn_layers == [3, 7, 11], attn_layers
    legacy = ModelConfig.from_dict({"num_hidden_layers": 12, "num_experts": 112})
    assert legacy.full_attention_last is False
    legacy_attn = [i for i in range(legacy.num_hidden_layers)
                   if not legacy.is_linear_layer(i)]
    assert legacy_attn == [0, 4, 8], legacy_attn
    # эмбеддинги завязаны: lm_head отсутствует
    head = model.embed_tokens if cfg.tie_word_embeddings else model.lm_head
    assert head is model.embed_tokens, "ожидалась привязка lm_head к эмбеддингам"
    print("OK: формулы совпадают с реальными весами")


if __name__ == "__main__":
    main()
