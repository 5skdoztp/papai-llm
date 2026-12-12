#!/usr/bin/env python3
"""Замер стоимости PLE-таблицы на CPU (без GPU).

Считает, сколько времени на шаг уходит на:
  * hash + gather на CPU (forward каждого микробатча),
  * перенос собранных строк на GPU (оценка по PCIe 4.0 x16 ~ 20 ГБ/с),
  * backward-накопление строк,
  * шаг Adam по затронутым строкам.

    .venv/bin/python tools/bench_engram.py
    .venv/bin/python tools/bench_engram.py --tokens 16384 --accum 8
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig
from moe_llm.engram import EngramTable


def human(n: float) -> str:
    for unit in ("Б", "КиБ", "МиБ", "ГиБ", "ТиБ"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} ПиБ"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=8,
                    help="голов на каждый порядок n-граммы")
    ap.add_argument("--head-bucket", type=int, default=20,
                    help="log2 базы простых модулей (20 -> 2^20)")
    ap.add_argument("--hidden", type=int, default=1536,
                    help="hidden_size модели (головы x head_dim)")
    ap.add_argument("--orders", default="2,3")
    ap.add_argument("--ple-layer", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--pcie-gbs", type=float, default=20.0)
    args = ap.parse_args()

    cfg = ModelConfig(
        hidden_size=args.hidden,
        engram_heads_per_order=args.heads,
        engram_head_bucket=1 << args.head_bucket,
        engram_ple_layer=args.ple_layer,
        engram_orders=tuple(int(x) for x in args.orders.split(",")),
        use_engram=True,
    )
    cfg.validate()

    t0 = time.perf_counter()
    eng = EngramTable(cfg)
    t_init = time.perf_counter() - t0
    params = eng.n_params
    print(f"таблица: {params/1e6:.0f}M параметров "
          f"({eng.rows/1e6:.1f}M строк x {eng.width}), "
          f"{human(eng.ram_bytes(with_optim=False))} (bf16), "
          f"{human(eng.ram_bytes())} с состояниями Adam и градиентом")
    print(f"инициализация: {t_init:.1f} с")

    x = torch.randint(0, cfg.vocab_size, (1, args.tokens))

    # ---- forward: hash + gather (CPU) ----
    n = 3
    t0 = time.perf_counter()
    for _ in range(n):
        e = eng(x)
    t_fwd = (time.perf_counter() - t0) / n
    moved = e.numel() * e.element_size()
    print(f"forward (hash+gather): {t_fwd*1000:.0f} мс/микробатч, "
          f"на GPU уходит {human(moved)}")

    rng = torch.Generator().manual_seed(0)

    def batch_idx():
        # в реальном прогоне индексы даёт ngram_ids_ple; здесь важен только
        # объём случайных обращений к строкам (rows), а не их распределение
        return torch.randint(0, eng.rows, (args.tokens * eng.ngram_heads,),
                             generator=rng)

    # градиент в реальном обучении уже посчитан на GPU; здесь меряем только
    # CPU-часть накопления (D2H оцениваем отдельно), поэтому randn — заранее
    g_pool = torch.randn(args.tokens * eng.ngram_heads, eng.width,
                         dtype=torch.float32).to(torch.bfloat16)

    # ---- backward: накопление разреженного градиента (весь accum) ----
    for _ in range(args.accum):
        eng.accumulate(batch_idx(), g_pool)
    t0 = time.perf_counter()
    for _ in range(args.accum):
        eng.accumulate(batch_idx(), g_pool)
    t_bwd = (time.perf_counter() - t0) / args.accum
    print(f"backward (accumulate строк): {t_bwd*1000:.0f} мс/микробатч")

    # ---- optimizer: шаг по затронутым строкам за весь accum ----
    eng.step(5e-4)  # аллокация состояний (вне замера)
    for _ in range(args.accum):
        eng.accumulate(batch_idx(), g_pool)
    t0 = time.perf_counter()
    touched = eng.step(5e-4)
    t_opt = time.perf_counter() - t0
    print(f"шаг Adam: {t_opt:.2f} с, затронуто {touched/1e3:.0f}k строк")

    transfer = moved * args.accum / (args.pcie_gbs * 1e9) * 2  # туда и обратно
    per_step = args.accum * (t_fwd + t_bwd) + t_opt + transfer
    print(f"\nна шаг ({args.accum} микробатчей x {args.tokens} токенов):")
    print(f"  CPU gather+backward: {args.accum*(t_fwd+t_bwd):.2f} с")
    print(f"  Adam по строкам:     {t_opt:.2f} с")
    print(f"  H2D+D2H (оценка):    {transfer:.2f} с")
    print(f"  итого:               {per_step:.2f} с")
    print(f"  при шаге ~20 с это +{per_step/20*100:.0f}% к времени обучения")


if __name__ == "__main__":
    main()
