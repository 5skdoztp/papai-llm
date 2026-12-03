#!/usr/bin/env python3
"""Собрать BPE-токенизатор на ru-корпусах.

    python3 tools/build_tokenizer.py --tokens 300000000 --out data/ru/bpe-64k.json

Внимание: BpeTrainer не интерливит источники — здесь используется свой
интерливинг-генератор, чтобы пропорции обучения совпадали с будущим корпусом.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_llm.data import (  # noqa: E402
    DEFAULT_SOURCES,
    SOURCE_ITERS,
    normalize,
    passes_filter,
)


def interleaved_corpus(sources, seed=0):
    active = {s.name: SOURCE_ITERS[s.name]() for s in sources if s.enabled}
    total_w = sum(s.weight for s in sources if s.enabled)
    weights = {s.name: s.weight / total_w for s in sources if s.enabled}
    rng = random.Random(seed)
    while active:
        name = rng.choices(list(active), [weights[n] for n in active])[0]
        try:
            raw = next(active[name])
        except StopIteration:
            del active[name]
            continue
        t = normalize(raw)
        if passes_filter(t):
            yield t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=300_000_000,
                    help="примерный объём обучающей выборки в токенах (символов/4)")
    ap.add_argument("--vocab", type=int, default=65536)
    ap.add_argument("--out", default="data/ru/bpe-64k.json")
    args = ap.parse_args()

    budget_chars = args.tokens * 4
    gen = interleaved_corpus(DEFAULT_SOURCES)
    seen = 0

    def window():
        nonlocal seen
        for t in gen:
            seen += len(t)
            if seen > budget_chars:
                return
            yield t

    from moe_llm.data import build_bpe

    build_bpe(window(), args.vocab, args.out)
    print(f"токенизатор сохранён: {args.out} (обучающих символов ~{seen/1e6:.0f}M)")


if __name__ == "__main__":
    main()
