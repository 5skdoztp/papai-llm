#!/usr/bin/env python3
"""Автоматическая проверка инференса чекпоинта.

Проверяет:
  1. round-trip токенизатора на русских строках;
  2. форму/конечность логитов;
  3. причинность (логит префикса == логит на той же позиции полной последовательности);
  4. детерминизм жадной генерации;
  5. загрузку EMA-весов (если есть);
  6. скорость генерации.

    # реальный чекпоинт
    .venv/bin/python tools/infer_check.py --ckpt runs/papai0.2-moe-2b/step-4000

    # проверка самого скрипта без обучения (крошечная случайная модель)
    .venv/bin/python tools/infer_check.py --random
"""

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from moe_llm.config import ModelConfig  # noqa: E402
from moe_llm.data import load_tokenizer  # noqa: E402
from moe_llm.inference import generate, load_model  # noqa: E402
from moe_llm.model import QwenMoE  # noqa: E402

SAMPLES = [
    "Привет, мир! Это проверка токенизатора.",
    "Москва — столица России; Санкт-Петербург — культурная столица.",
    "Нейросети учатся предсказывать следующий токен.",
    "Ёжик, объём, съезд, подъезд — кириллица и пунктуация.",
]


def tiny_random_model(device: str, dtype: str):
    cfg = ModelConfig(
        vocab_size=65536,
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
    model = QwenMoE(cfg).to(device=device,
                            dtype=torch.bfloat16 if dtype == "bfloat16" else torch.float32)
    model.router_bias_fp32()
    model.eval()
    return model, cfg, {"path": "<random>", "step": None, "ema": False,
                        "dtype": dtype, "device": device,
                        "missing_keys": [], "unexpected_keys": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--random", action="store_true",
                    help="крошечная случайная модель (проверка без обучения)")
    ap.add_argument("--prompt", default="Искусственный интеллект — это")
    ap.add_argument("--gen-tokens", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16" if torch.cuda.is_available() else "float32",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--no-fla", action="store_true")
    args = ap.parse_args()

    if args.no_fla:
        import moe_llm.gated_delta as gd

        gd._USE_FLA = False

    failures = []

    def check(name, fn):
        t0 = time.perf_counter()
        try:
            detail = fn()
        except Exception as e:  # noqa: BLE001
            failures.append(f"{name}: {type(e).__name__}: {e}")
            print(f"FAIL  {name}  ({time.perf_counter() - t0:.1f}s)")
            return
        dt = time.perf_counter() - t0
        print(f"OK    {name}  ({dt:.1f}s){' — ' + detail if detail else ''}")

    # ---- токенизатор
    tok = None
    if Path(args.tokenizer).is_file():
        tok = load_tokenizer(args.tokenizer)

        def tok_roundtrip():
            n = 0
            for s in SAMPLES:
                ids = tok.encode(s, add_special_tokens=False).ids
                back = tok.decode(ids)
                assert back == s, f"round-trip: {s!r} -> {back!r}"
                n += len(ids)
            return f"{len(SAMPLES)} строк, {n} токенов"

        check("токенизатор round-trip", tok_roundtrip)
    else:
        print(f"SKIP  токенизатор не найден: {args.tokenizer}")

    # ---- модель
    if args.random:
        model, cfg, meta = tiny_random_model(args.device, args.dtype)
    else:
        model, cfg, meta = load_model(args.ckpt, device=args.device,
                                      dtype=args.dtype, use_ema=False)
    print(f"модель: {meta['path']} (шаг {meta['step']}, {meta['dtype']}/{meta['device']})")

    if tok is None:
        ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    else:
        ids = tok.encode(args.prompt, add_special_tokens=False).ids
    x = torch.tensor([ids], dtype=torch.long, device=args.device)

    def logits_check():
        out = model(x, use_mtp=False)
        logits = out["logits"]
        assert logits.shape == (1, len(ids), cfg.vocab_size), f"форма {tuple(logits.shape)}"
        assert torch.isfinite(logits).all(), "в логитах NaN/Inf"
        return f"{tuple(logits.shape)}, max={logits.max().item():.2f}"

    check("логиты: форма и конечность", logits_check)

    def causality_check():
        old_cap = cfg.moe_capacity_factor
        cfg.moe_capacity_factor = 0  # без дропа: сравнение должно быть точным
        try:
            full = model(x, use_mtp=False)["logits"][0]
            pref = model(x[:, :-1], use_mtp=False)["logits"][0, -1]
            delta = (full[-2] - pref).abs().max().item()
            same_top1 = int(full[-2].argmax()) == int(pref.argmax())
            # порог относительный: в bf16 шум масштабируется с величиной логита,
            # у обученной модели абсолютный 0.5 иногда почти достигается
            scale = max(1.0, full[-2].abs().max().item())
            rel = delta / scale
            assert same_top1, f"top-1 не совпал (delta={delta:.3g})"
            assert rel < 0.1, f"logits префикса расходятся: {delta:.3g} ({rel:.1%})"
            return f"max|Δ|={delta:.3g} ({rel:.1%} от max), top-1 совпал"
        finally:
            cfg.moe_capacity_factor = old_cap

    check("причинность (префикс vs полная последовательность)", causality_check)

    def greedy_determinism():
        a, _ = generate(model, ids, max_new_tokens=args.gen_tokens,
                        temperature=0, top_k=0, top_p=1.0, seed=1,
                        device=args.device)
        b, _ = generate(model, ids, max_new_tokens=args.gen_tokens,
                        temperature=0, top_k=0, top_p=1.0, seed=1,
                        device=args.device)
        assert a == b, f"жадная генерация недетерминирована: {a} vs {b}"
        return f"{len(a)} токенов: {a[:8]}"

    check("детерминизм greedy-генерации", greedy_determinism)

    def speed_check():
        _, dt = generate(model, ids, max_new_tokens=args.gen_tokens,
                         temperature=0, top_k=0, top_p=1.0, seed=1,
                         device=args.device)
        speed = args.gen_tokens / dt if dt > 0 else 0.0
        return f"{speed:.1f} ток/с (контекст {len(ids)})"

    check("скорость генерации", speed_check)

    # ---- EMA (только для реального чекпоинта)
    if not args.random:
        def ema_check():
            if not meta.get("has_ema"):
                return "EMA в чекпоинте нет — пропущено"
            model_ema, _, meta_ema = load_model(
                args.ckpt, device=args.device, dtype=args.dtype, use_ema=True
            )
            out = model_ema(x, use_mtp=False)["logits"]
            assert torch.isfinite(out).all(), "EMA: NaN/Inf"
            return f"EMA-веса загружены, max={out.max().item():.2f}"

        check("загрузка EMA-весов", ema_check)

    print()
    if failures:
        print(f"ПРОВАЛЕНО проверок: {len(failures)}")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("ВСЕ ПРОВЕРКИ ИНФЕРЕНСА ПРОЙДЕНЫ")


if __name__ == "__main__":
    main()
