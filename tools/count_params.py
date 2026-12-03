"""Поиск конфигурации под целевое число полных и активных параметров.

Формулы — из moe_llm.model.estimate_counts (сверены с реальными весами модели,
tests/test_param_count.py), поэтому результат поиска точен.

    python3 tools/count_params.py --total 2.0 --active 0.4 --active-experts 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_llm.config import ModelConfig
from moe_llm.model import estimate_counts


def search(target_total: float, target_active: float, active_experts: int,
           vocabs=(65536,), hidden_sizes=(1536, 1664, 1792),
           layers=(8, 10, 12, 14), experts=(48, 64, 96, 112, 128),
           ffns=(192, 224, 256, 288, 320, 384, 448, 512), top: int = 8):
    results = []
    for vocab in vocabs:
        for hidden in hidden_sizes:
            for nl in layers:
                for ne in experts:
                    if ne <= active_experts:
                        continue
                    for ffn in ffns:
                        cfg = ModelConfig(
                            vocab_size=vocab,
                            hidden_size=hidden,
                            num_hidden_layers=nl,
                            num_attention_heads=hidden // 128,
                            num_key_value_heads=2,
                            num_linear_value_heads=hidden // 128,
                            num_experts=ne,
                            num_experts_per_tok=active_experts,
                            router_top_k=active_experts,
                            moe_intermediate_size=ffn,
                            shared_intermediate_size=2 * ffn,
                        )
                        try:
                            cfg.validate()
                        except ValueError:
                            continue
                        c = estimate_counts(cfg)
                        # полные параметры важнее: перебор по памяти фатален
                        err = (
                            2 * abs(c["total"] - target_total) / target_total
                            + abs(c["active"] - target_active) / target_active
                        )
                        results.append((err, cfg, c))
    results.sort(key=lambda r: r[0])
    return results[:top]


def show(cfg: ModelConfig, c: dict, err: float | None = None) -> None:
    if err is not None:
        print(f"[отклонение {err * 100:.1f}%]")
    print(
        f"  hidden={cfg.hidden_size}  layers={cfg.num_hidden_layers} "
        f"({cfg.n_attn_layers} attn + {cfg.n_linear_layers} delta)  vocab={cfg.vocab_size}"
    )
    print(
        f"  experts={cfg.num_experts} (top-{cfg.num_experts_per_tok}) "
        f"+ shared={cfg.num_shared_experts}, ffn={cfg.moe_intermediate_size}"
    )
    print(
        f"  TOTAL {c['total'] / 1e9:.3f} B   ACTIVE {c['active'] / 1e9:.3f} B   "
        f"(sparse ratio {c['ratio']:.1f}x)"
    )
    print(f"  experts {c['experts'] / 1e9:.3f} B, embeddings {c['embeddings'] / 1e6:.0f} M")
    print()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--total", type=float, default=2.0, help="целевые полные параметры, млрд")
    p.add_argument("--active", type=float, default=0.4, help="целевые активные, млрд")
    p.add_argument("--active-experts", type=int, default=8)
    p.add_argument("--current", action="store_true", help="показать текущий конфиг по умолчанию")
    args = p.parse_args()

    if args.current:
        cfg = ModelConfig()
        cfg.validate()
        show(cfg, estimate_counts(cfg))
        return

    for err, cfg, c in search(args.total * 1e9, args.active * 1e9, args.active_experts):
        show(cfg, c, err)


if __name__ == "__main__":
    main()
