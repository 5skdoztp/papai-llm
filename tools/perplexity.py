#!/usr/bin/env python3
"""Loss/perplexity чекпоинта на тексте или eval-бинарнике.

    # на clean held-out (uint16 .bin из tools/build_heldout_eval.py)
    .venv/bin/python tools/perplexity.py --eval-bin data/ru/heldout_fw2.bin

    # на своём тексте
    .venv/bin/python tools/perplexity.py --text-file README.md --limit-tokens 200000

    # сравнить EMA и обычные веса
    .venv/bin/python tools/perplexity.py --eval-bin data/ru/train_eval.bin --ema
"""

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from moe_llm.data import load_tokenizer  # noqa: E402
from moe_llm.inference import load_model, perplexity  # noqa: E402


def read_tokens(args, tok) -> tuple[np.ndarray, str]:
    if args.eval_bin:
        arr = np.memmap(args.eval_bin, dtype=np.uint16, mode="r")
        return np.asarray(arr, dtype=np.int64), f"eval-bin {args.eval_bin}"
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
        ids = tok.encode(text, add_special_tokens=False).ids
        return np.asarray(ids, dtype=np.int64), f"text-file {args.text_file}"
    if args.text is not None:
        ids = tok.encode(args.text, add_special_tokens=False).ids
        return np.asarray(ids, dtype=np.int64), "text"
    raise SystemExit("укажите --eval-bin, --text-file или --text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k.json")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--eval-bin", default=None,
                     help="uint16-бинарник (train_eval.bin)")
    src.add_argument("--text-file", default=None)
    src.add_argument("--text", default=None)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--limit-tokens", type=int, default=1_000_000,
                    help="0 — весь поток")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16" if torch.cuda.is_available() else "float32",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--no-fla", action="store_true")
    args = ap.parse_args()

    if args.no_fla:
        import moe_llm.gated_delta as gd

        gd._USE_FLA = False

    if args.eval_bin:
        arr = np.memmap(args.eval_bin, dtype=np.uint16, mode="r")
        if args.limit_tokens > 0:
            arr = arr[: args.limit_tokens]
        tokens = np.asarray(arr, dtype=np.int64)
        source = f"eval-bin {args.eval_bin}"
    else:
        tok = load_tokenizer(args.tokenizer)
        tokens, source = read_tokens(args, tok)

    limit = args.limit_tokens if args.limit_tokens > 0 else None
    model, cfg, meta = load_model(
        args.ckpt, device=args.device, dtype=args.dtype, use_ema=args.ema
    )
    print(f"чекпоинт: {meta['path']} (шаг {meta['step']}, "
          f"EMA={'да' if meta['ema'] else 'нет'}, {meta['dtype']}/{meta['device']})")
    print(f"источник: {source}; окно {args.seq_len}; "
          f"токенов для оценки: {len(tokens)}")

    res = perplexity(model, tokens, seq_len=args.seq_len, limit_tokens=limit,
                     device=args.device)
    print(f"токенов: {res['tokens']} ({res['windows']} окон)")
    print(f"loss: {res['loss']:.4f}   log ppl: {res['log_ppl']:.4f}   "
          f"ppl: {res['ppl']:.2f}   bits/token: {res['bits_per_token']:.4f}")


if __name__ == "__main__":
    main()
