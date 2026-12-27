#!/usr/bin/env python3
"""Fine-tuning (SFT) поверх pretrained чекпоинта с prompt-маскированием.

Пример:

    .venv/bin/python -u tools/finetune.py \
        --config configs/sft_papai03.json

    # smoke на CPU / короткий прогон
    .venv/bin/python -u tools/finetune.py --config configs/sft_papai03.json \
        --steps 5 --device cpu --no-compile --output-dir /tmp/opencode/sft-smoke

    # продолжить с последнего чекпоинта своего output_dir
    .venv/bin/python -u tools/finetune.py --config configs/sft_papai03.json --resume

Базовые веса (``init_from``, каталог step-* или model.pt) загружаются один раз
без optimizer/EMA/step; новые чекпоинты пишутся в отдельный ``output_dir`` и
совместимы с ``load_model``/``eval_compare.py``/``reasoning_bench.py``.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import fields  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from moe_llm.config import ModelConfig, TrainConfig  # noqa: E402
from moe_llm.data import load_corpus_tokenizer  # noqa: E402
from moe_llm.model import estimate_counts  # noqa: E402
from moe_llm.optimizer import EMA  # noqa: E402
from moe_llm.sft import sft_paths, tokenizer_fingerprint  # noqa: E402
from moe_llm.trainer import (  # noqa: E402
    Trainer,
    latest_ckpt,
    load_ckpt,
    load_pretrained_weights,
    save_ckpt,
)


def _resolve_ckpt_dir(value: str) -> Path:
    p = Path(value)
    if p.is_file():
        return p.parent
    if (p / "model.pt").is_file():
        return p
    if p.is_dir():
        ck = latest_ckpt(str(p))
        if ck:
            return Path(ck).parent
    raise SystemExit(f"не найден базовый чекпоинт: {value}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sft_papai03.json")
    ap.add_argument("--init-from", default=None,
                    help="каталог step-* / model.pt базовой модели")
    ap.add_argument("--tokenizer", default=None,
                    help="токенизатор SFT-корпуса (сверяется по sha256)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--mb", type=int, default=None)
    ap.add_argument("--log-interval", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--save-interval", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-from", default=None,
                    help="явный путь к model.pt fine-tune-прогона")
    ap.add_argument("--reset-ema", action="store_true")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-fla", action="store_true")
    ap.add_argument("--sft-tokens", default=None)
    ap.add_argument("--sft-mask", default=None)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--replay-prob", type=float, default=None)
    ap.add_argument("--eval-manifest", default=None)
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise SystemExit(f"нет конфига: {cfg_path}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    init_from = args.init_from or raw.get("init_from")
    if not init_from:
        raise SystemExit("не задан init_from (в конфиге или --init-from)")
    model_dir = _resolve_ckpt_dir(init_from)
    model_pt = model_dir / "model.pt"
    ckpt_cfg_path = model_dir / "config.json"
    if not ckpt_cfg_path.is_file():
        raise SystemExit(f"нет {ckpt_cfg_path}")
    ckpt_raw = json.loads(ckpt_cfg_path.read_text(encoding="utf-8"))
    known = {f.name for f in fields(ModelConfig)}
    base_mc = ModelConfig.from_dict({
        k: v for k, v in ckpt_raw.get("model", {}).items() if k in known
    })
    overrides = {k: v for k, v in raw.get("model", {}).items() if k in known}
    mc = ModelConfig(**{**base_mc.to_dict(), **overrides})

    tc = TrainConfig(**{**TrainConfig().to_dict(), **raw.get("train", {})})
    if args.steps:
        tc.max_steps = args.steps
    if args.seq_len:
        tc.seq_len = args.seq_len
    if args.accum:
        tc.gradient_accumulation_steps = args.accum
    if args.mb:
        tc.micro_batch_seqs = args.mb
    if args.log_interval:
        tc.log_interval = args.log_interval
    if args.eval_interval:
        tc.eval_interval = args.eval_interval
    if args.save_interval:
        tc.save_interval = args.save_interval
    if args.output_dir:
        tc.output_dir = args.output_dir
    if args.no_ema:
        tc.use_ema = False
    if args.no_compile:
        tc.torch_compile = False
    if args.sft_tokens:
        tc.sft_tokens_manifest = args.sft_tokens
    if args.sft_mask:
        tc.sft_mask_manifest = args.sft_mask
    if args.replay:
        tc.sft_replay_manifest = args.replay
    if args.replay_prob is not None:
        tc.sft_replay_prob = args.replay_prob
    if args.eval_manifest:
        tc.eval_manifest = args.eval_manifest
    if args.no_fla:
        import moe_llm.gated_delta as _gd

        _gd._USE_FLA = False
    mc.validate()

    if not (tc.sft_tokens_manifest and tc.sft_mask_manifest):
        raise SystemExit(
            "fine-tuning требует sft_tokens_manifest и sft_mask_manifest "
            "(соберите tools/build_sft_data.py или задайте в конфиге)"
        )
    tokens_p, mask_p, meta_p = sft_paths(tc.sft_tokens_manifest)
    if not tokens_p.is_file() or not mask_p.is_file() or not meta_p.is_file():
        raise SystemExit(
            f"SFT-артефакты не найдены: {tokens_p}, {mask_p}, {meta_p}"
        )
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    tok_path = Path(args.tokenizer or raw.get("tokenizer")
                    or "data/ru/bpe-64k-math.json")
    if not tok_path.is_file():
        raise SystemExit(f"нет токенизатора: {tok_path}")
    tok_sha = tokenizer_fingerprint(tok_path)
    if meta.get("tokenizer_sha256") != tok_sha:
        raise SystemExit(
            "SFT-корпус собран другим токенизатором: "
            f"meta={meta.get('tokenizer_sha256')}, {tok_path}={tok_sha}. "
            "ID-пространства несовместимы — пересоберите датасет."
        )
    meta_vocab = int(meta.get("vocab_size") or 0)
    if not (0 < meta_vocab <= mc.vocab_size):
        raise SystemExit(
            f"vocab_size SFT ({meta_vocab}) не помещается в словарь модели "
            f"({mc.vocab_size})"
        )
    tok = load_corpus_tokenizer(str(tok_path))
    if tok.token_to_id("</s>") != mc.eos_token_id:
        raise SystemExit(
            f"EOS токенизатора ({tok.token_to_id('</s>')}) != "
            f"eos_token_id модели ({mc.eos_token_id})"
        )
    if int(meta.get("eos_token_id", mc.eos_token_id)) != mc.eos_token_id:
        raise SystemExit("eos_token_id SFT не совпадает с моделью")

    out_res = Path(tc.output_dir).resolve()
    base_res = model_dir.resolve()
    if base_res == out_res or base_res.is_relative_to(out_res):
        raise SystemExit(
            "output_dir не должен совпадать с базовым прогоном/его родителем: "
            f"output_dir={out_res}, base={base_res}"
        )

    c = estimate_counts(mc)
    print(
        f"fine-tune: база {model_pt}\n"
        f"  {c['total']/1e9:.3f}B полных / {c['active']/1e9:.3f}B активных, "
        f"seq {tc.seq_len}, accum {tc.gradient_accumulation_steps}, "
        f"global batch {tc.seq_len * tc.micro_batch_seqs * tc.gradient_accumulation_steps} токенов/шаг\n"
        f"  SFT: {meta['examples']} примеров, "
        f"{meta['tokens']/1e6:.2f}M токенов, "
        f"{meta['supervised_tokens']/1e6:.2f}M с loss "
        f"({100 * meta['supervised_tokens'] / max(1, meta['tokens']):.1f}%)\n"
        f"  replay: {tc.sft_replay_manifest or '—'} "
        f"(p={tc.sft_replay_prob:.2f})\n"
        f"  lr {tc.lr:.1e} -> {tc.min_lr:.1e}, warmup {tc.warmup_steps}, "
        f"steps {tc.max_steps}, engram_lr {tc.engram_lr:.1e}\n"
        f"  токенизатор: {tok_path} (sha {str(tok_sha)[:12]}…)\n"
        f"  вывод: {tc.output_dir}",
        flush=True,
    )

    tr = Trainer(mc, tc, device=args.device)
    if args.resume or args.resume_from:
        ck = args.resume_from or latest_ckpt(tc.output_dir)
        if ck:
            step = load_ckpt(
                ck, tr.model, tr.opt,
                None if args.reset_ema else tr.ema, tr.rng,
                tr.engram_opt,
            )
            tr.step = step
            if args.reset_ema and tr.ema is not None:
                tr.ema = EMA(tr.model, tc.ema_decay, offload=tc.ema_offload)
                print("EMA сброшена на текущие веса модели")
            print(f"resumed from {ck} (step {step})", flush=True)
        else:
            print("fine-tune чекпоинтов нет — гружу базовые веса", flush=True)
            load_pretrained_weights(str(model_pt), tr.model)
            if tr.ema is not None:
                tr.ema = EMA(tr.model, tc.ema_decay, offload=tc.ema_offload)
            print(f"init from {model_pt} (step 0)", flush=True)
        stop = Path(tc.output_dir) / "STOP"
        if stop.exists():
            print(f"внимание: найден {stop} — после первого шага обучение "
                  f"остановится; удалите файл, чтобы продолжить", flush=True)
    else:
        load_pretrained_weights(str(model_pt), tr.model)
        if tr.ema is not None:
            tr.ema = EMA(tr.model, tc.ema_decay, offload=tc.ema_offload)
        print(f"init from {model_pt} (step 0)", flush=True)

    try:
        tr.fit()
    except KeyboardInterrupt:
        if tr.step > 0:
            p = save_ckpt(
                tr.model, tr.opt, tr.ema, tc, tr.step, tr.rng,
                tr.losses_hist, tr.engram_opt,
            )
            print(f"\nпрервано, чекпоинт -> {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
