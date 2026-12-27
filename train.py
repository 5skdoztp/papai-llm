#!/usr/bin/env python3
"""Точка входа предобучения.

    python3 train.py                          # полный прогон (нужен GPU)
    python3 train.py --steps 5                # быстрый smoke-прогон
    python3 train.py --resume                 # продолжить с последнего чекпоинта
"""

import os

# В torch 2.9 читается именно PYTORCH_CUDA_ALLOC_CONF (PYTORCH_ALLOC_CONF
# молча игнорируется). Дублируем оба имени на случай смены версии.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

import torch  # noqa: E402

from moe_llm.config import ModelConfig, TrainConfig  # noqa: E402
from moe_llm.model import estimate_counts  # noqa: E402
from moe_llm.optimizer import EMA  # noqa: E402
from moe_llm.trainer import Trainer, latest_ckpt, load_ckpt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="json с секциями model/train")
    ap.add_argument("--steps", type=int, default=None, help="переопределить max_steps")
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--mb", type=int, default=None, help="micro-batch (посл. в батче)")
    ap.add_argument("--moe-expert-chunk", type=int, default=None,
                    help="устаревшее поле padded-пути (сейчас ignored)")
    ap.add_argument("--offload-activations", action="store_true", default=None,
                    help="складывать сохранённые активации checkpoint-сегментов "
                         "в CPU RAM (экономит VRAM ценой скорости)")
    ap.add_argument("--no-fla", action="store_true", help="отключить Triton-ядро fla")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-from", default=None,
                    help="явный путь к model.pt (например, после смены "
                         "архитектуры); подразумевает --resume")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--engram", action="store_true",
                    help="включить PLE-таблицу n-грамм в RAM (Qwen4-style); "
                         "нужно указывать при каждом resume, пока флаг не "
                         "попадёт в config.json чекпоинта")
    ap.add_argument("--reset-ema", action="store_true",
                    help="при resume пересоздать EMA из текущих весов модели "
                         "(нужно после смены ema_decay)")
    ap.add_argument("--train-manifest", default=None)
    ap.add_argument("--eval-manifest", default=None)
    ap.add_argument("--eval-manifests", default=None,
                    help="несколько eval: name=path,name=path (RU, code, enwiki)")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    mc, tc = ModelConfig(), TrainConfig()
    if args.config:
        import json
        from dataclasses import fields

        raw = json.loads(Path(args.config).read_text())
        model_raw = raw.get("model", {})
        if model_raw:
            known = {f.name for f in fields(ModelConfig)}
            model_raw = {k: v for k, v in model_raw.items() if k in known}
            # Старые config.json (в них не было full_attention_last и был
            # 112-экспертный MoE) сохраняют старый порядок слоёв. Для новых
            # конфигов без поля действует умолчание ModelConfig() — True.
            if ("full_attention_last" not in model_raw
                    and model_raw.get("num_experts") == 112):
                model_raw["full_attention_last"] = False
            mc = ModelConfig.from_dict({**mc.to_dict(), **model_raw})
        tc = TrainConfig(**{**tc.to_dict(), **raw.get("train", {})})
    if args.steps:
        tc.max_steps = args.steps
    if args.seq_len:
        tc.seq_len = args.seq_len
    if args.accum:
        tc.gradient_accumulation_steps = args.accum
    if args.mb:
        tc.micro_batch_seqs = args.mb
    if args.moe_expert_chunk:
        mc.moe_expert_chunk = args.moe_expert_chunk
    if args.offload_activations:
        tc.offload_activations = True
    if args.no_fla:
        import moe_llm.gated_delta as _gd

        _gd._USE_FLA = False
    if args.no_ema:
        tc.use_ema = False
    if args.train_manifest:
        tc.train_manifest = args.train_manifest
    if args.eval_manifest:
        tc.eval_manifest = args.eval_manifest
    if args.eval_manifests:
        tc.eval_manifests = {}
        for item in args.eval_manifests.split(","):
            if "=" not in item:
                raise SystemExit("--eval-manifests: ожидается name=path,...")
            name, path = item.split("=", 1)
            tc.eval_manifests[name.strip()] = path.strip()
    if args.output_dir:
        tc.output_dir = args.output_dir

    # При resume берём engram-геометрию из config.json чекпоинта: иначе
    # новый PLE-прогон после рестарта соберётся с другими модулями/головами
    # и таблица не загрузится. Явные CLI-флаги ниже имеют приоритет.
    if args.resume or args.resume_from:
        ckpt = args.resume_from or latest_ckpt(tc.output_dir)
        if ckpt:
            cfg_path = Path(ckpt)
            if cfg_path.is_dir():
                cfg_path = cfg_path / "config.json"
            else:
                cfg_path = cfg_path.parent / "config.json"
            if cfg_path.is_file():
                import json

                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                saved = raw.get("model", {})
                engram_fields = (
                    "use_engram", "engram_orders", "engram_ple_layer",
                    "engram_heads_per_order", "engram_head_bucket",
                    "engram_conv_kernel", "engram_eos_token_id", "engram_seed",
                )
                for k in engram_fields:
                    if k in saved:
                        setattr(mc, k, saved[k])
                # У старых чекпоинтов поля full_attention_last нет — там
                # полное внимание было на 0,4,8, а не на 3,7,11.
                mc.full_attention_last = saved.get("full_attention_last", False)
    if args.engram:
        mc.use_engram = True
    mc.validate()

    c = estimate_counts(mc)
    print(
        f"конфиг: {c['total']/1e9:.3f}B полных / {c['active']/1e9:.3f}B активных, "
        f"seq {tc.seq_len}, accum {tc.gradient_accumulation_steps}, "
        f"global batch {tc.seq_len*tc.gradient_accumulation_steps} токенов/шаг"
    )
    train_path = Path(tc.train_manifest)
    if train_path.exists():
        print(f"данные: {tc.train_manifest} "
              f"({train_path.stat().st_size // 2 / 1e9:.2f}B токенов)")
    else:
        print(f"данные: {tc.train_manifest} (файл не найден!)")
    if tc.use_ema:
        print(
            f"EMA: decay {tc.ema_decay}, update_every {tc.ema_update_every}, "
            f"горизонт ~{tc.ema_update_every / (1 - tc.ema_decay):.0f} шагов"
        )
    else:
        print("EMA: выключена")
    if mc.use_engram:
        print(
            f"PLE: layer {mc.engram_ple_layer}, orders {mc.engram_orders}, "
            f"{mc.engram_heads_per_order} голов/порядок "
            f"({mc.engram_ngram_heads} голов x {mc.engram_ple_head_dim}), "
            f"prime-база {mc.engram_head_bucket} -> таблица "
            f"{c['engram_table']/1e9:.2f}B в RAM "
            f"(~{c['engram_table']*12/1e9:.1f} ГБ с состояниями Adam), "
            f"conv k{mc.engram_conv_kernel}/d{max(mc.engram_orders)}, "
            f"LR {tc.engram_lr:.1e}"
        )

    tr = Trainer(mc, tc, device=args.device)
    if args.resume or args.resume_from:
        ck = args.resume_from or latest_ckpt(tc.output_dir)
        if ck:
            # --reset-ema: не грузим старое (возможно, отравленное) состояние,
            # а после загрузки весов создаём EMA заново из них.
            step = load_ckpt(ck, tr.model, tr.opt,
                             None if args.reset_ema else tr.ema, tr.rng,
                             tr.engram_opt)
            tr.step = step
            if args.reset_ema and tr.ema is not None:
                tr.ema = EMA(tr.model, tc.ema_decay, offload=tc.ema_offload)
                print("EMA сброшена на текущие веса модели")
            print(f"resumed from {ck} (step {step})")
        else:
            print("чекпоинтов не найдено — начинаем с нуля")
        stop = Path(tc.output_dir) / "STOP"
        if stop.exists():
            print(f"внимание: найден {stop} — после первого шага обучение "
                  f"остановится; удалите файл, чтобы продолжить")

    try:
        tr.fit()
    except KeyboardInterrupt:
        from moe_llm.trainer import save_ckpt

        if tr.step > 0:
            p = save_ckpt(tr.model, tr.opt, tr.ema, tc, tr.step, tr.rng,
                          tr.losses_hist, tr.engram_opt)
            print(f"\nпрервано, чекпоинт -> {p}")


if __name__ == "__main__":
    main()
