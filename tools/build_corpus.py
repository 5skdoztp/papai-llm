#!/usr/bin/env python3
"""Токенизация корпусов в uint16-бинарники для обучения.

    python3 tools/build_corpus.py --tokens 500000000 --tokenizer data/ru/bpe-64k-math.json \
        --out-prefix data/ru/train

Создаёт train.bin + eval.bin (последние 0.1% — в eval, источники те же).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_llm.data import DEFAULT_SOURCES, load_tokenizer, tokenize_corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=500_000_000, help="итого токенов (train+eval)")
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--out-prefix", default="data/ru/train")
    ap.add_argument("--eval-frac", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    n_eval = max(1_000_000, int(args.tokens * args.eval_frac))
    n_train = args.tokens - n_eval
    print(f"train {n_train/1e6:.0f}M, eval {n_eval/1e6:.0f}M токенов")
    tokenize_corpus(tok, DEFAULT_SOURCES, args.out_prefix, n_train, seed=args.seed)
    # ВАЖНО: это НЕ held-out по документам. Источники читаются с начала, а seed
    # влияет только на порядок интерливинга, поэтому eval-документы входят в train.
    # Для честного eval используйте tools/build_heldout_eval.py: он берёт
    # неиспользованные файлы FineWeb2 после отсечки train.
    tokenize_corpus(tok, DEFAULT_SOURCES, args.out_prefix + "_eval", n_eval,
                    seed=args.seed + 1)


if __name__ == "__main__":
    main()
