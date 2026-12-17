#!/usr/bin/env python3
"""Генерация текста обученным чекпоинтом.

    # последний чекпоинт из runs/papai0.2-moe-2b (дефолт в inference.py)
    .venv/bin/python tools/generate.py --prompt "Москва — столица"

    # конкретный шаг текущего прогона, жадная генерация
    .venv/bin/python tools/generate.py --ckpt runs/papai03-moe-2b/step-500 \
        --prompt "Нейросети — это" --temperature 0 --max-new-tokens 64

    # EMA-веса (если сохранялись) и промпт из stdin
    .venv/bin/python tools/generate.py --ema --prompt - < prompt.txt
"""

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from moe_llm.data import load_tokenizer  # noqa: E402
from moe_llm.inference import generate, load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None,
                    help="model.pt, папка step-* или корень runs (по умолчанию — последний)")
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--prompt", default=None,
                    help="текст промпта; '-' — читать stdin")
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="0 — жадная генерация")
    ap.add_argument("--top-k", type=int, default=50, help="0 — без ограничения")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--max-context", type=int, default=None,
                    help="по умолчанию max_position_embeddings модели")
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16" if torch.cuda.is_available() else "float32",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--ema", action="store_true", help="взять EMA-веса из чекпоинта")
    ap.add_argument("--no-fla", action="store_true",
                    help="torch-путь GatedDeltaNet вместо Triton-ядра")
    args = ap.parse_args()

    if args.no_fla:
        import moe_llm.gated_delta as gd

        gd._USE_FLA = False

    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text(encoding="utf-8")
    elif args.prompt == "-":
        prompt_text = sys.stdin.read()
    elif args.prompt is not None:
        prompt_text = args.prompt
    else:
        prompt_text = "Москва — столица"
    prompt_text = prompt_text.rstrip("\n")

    tok = load_tokenizer(args.tokenizer)
    eos_id = tok.token_to_id("</s>")
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False).ids

    model, cfg, meta = load_model(
        args.ckpt, device=args.device, dtype=args.dtype, use_ema=args.ema
    )
    print(f"чекпоинт: {meta['path']} (шаг {meta['step']}, "
          f"EMA={'да' if meta['ema'] else 'нет'}, {meta['dtype']}/{meta['device']})")
    if meta["missing_keys"]:
        print(f"внимание: нет ключей: {meta['missing_keys'][:5]}")
    if meta["unexpected_keys"]:
        print(f"внимание: лишние ключи: {meta['unexpected_keys'][:5]}")
    print(f"промпт ({len(prompt_ids)} токенов): {prompt_text!r}")
    print("-" * 70)

    for i in range(args.num_samples):
        new_ids, dt = generate(
            model, prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            max_context=args.max_context,
            eos_id=eos_id,
            seed=args.seed + i,
        )
        text = tok.decode(prompt_ids + new_ids)
        print(text)
        speed = len(new_ids) / dt if dt > 0 else 0.0
        stop = " (EOS)" if eos_id is not None and new_ids and new_ids[-1] == eos_id else ""
        print(f"\n[{len(new_ids)} токенов за {dt:.1f} c = {speed:.1f} ток/с{stop}]")
        if i + 1 < args.num_samples:
            print("-" * 70)


if __name__ == "__main__":
    main()
