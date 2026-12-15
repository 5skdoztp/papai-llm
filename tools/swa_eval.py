#!/usr/bin/env python3
"""SWA-диагностика: усреднить последние N чекпоинтов и посчитать CE на срезе eval.

Зачем: raw-веса при высоком LR осциллируют, и обычный eval завышает loss.
Среднее нескольких соседних чекпоинтов показывает «центр» траектории.

    # разовый замер по последним 3 чекпоинтам (CPU, обучение не трогаем)
    .venv/bin/python tools/swa_eval.py --last 3

    # то же + raw на том же срезе для сравнения
    .venv/bin/python tools/swa_eval.py --last 3 --compare-raw

    # фоновый режим: проверять раз в час и мерить каждые +10k шагов
    .venv/bin/python tools/swa_eval.py --watch --interval 3600 --min-step-delta 10000

Результаты дописываются в runs/papai0.2-moe-2b/swa_eval.log.
"""

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from moe_llm.config import ModelConfig  # noqa: E402
from moe_llm.inference import perplexity  # noqa: E402
from moe_llm.model import QwenMoE  # noqa: E402

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def list_ckpts(run_dir: str) -> list[Path]:
    d = Path(run_dir)
    ck = [
        p for p in d.iterdir()
        if p.is_dir() and p.name.startswith("step-") and (p / "model.pt").is_file()
    ]
    return sorted(ck, key=lambda p: int(p.name.split("-")[1]))


def pick_recent(ck: list[Path], n: int, min_gap: int) -> list[Path]:
    """Последние n чекпоинтов, разнесённых хотя бы на min_gap шагов.

    STOP-сохранение оставляет почти-дубликат (step-63000 и step-63001).
    Без этого фильтра SWA усредняла бы один и тот же вес дважды и теряла
    более старый, реально отличающийся чекпоинт.
    """
    picked: list[Path] = []
    for p in reversed(ck):
        step = int(p.name.split("-")[1])
        if picked and int(picked[-1].name.split("-")[1]) - step < min_gap:
            continue
        picked.append(p)
        if len(picked) == n:
            break
    return list(reversed(picked))


def load_engram(ckpt_dir: Path) -> dict | None:
    """Таблица engram из чекпоинта (mmap: не тянем инт8-состояния в RAM)."""
    ep = ckpt_dir / "engram.pt"
    if not ep.is_file():
        return None
    try:
        # mmap: не тянем в RAM инт8-состояния Adam, они нам не нужны
        return torch.load(ep, map_location="cpu", weights_only=False,
                          mmap=True)["engram"]
    except (RuntimeError, TypeError):  # старый формат без zipfile
        return torch.load(ep, map_location="cpu", weights_only=False)["engram"]


def average_engram(dirs: list[Path]) -> dict:
    """Среднее engram-таблиц по тем же чекпоинтам, что и SWA весов.

    Таблица — часть модели, поэтому усреднять её нужно вместе с весами,
    иначе проекции будут от «средних» весов, а lookup — от одного из них.
    Читаем через mmap и копим чанками: три таблицы 1.6B в fp32 заняли бы
    ~20 ГБ, а так достаточно ~256 МиБ под временный буфер.
    """
    sds = [load_engram(d) for d in dirs]
    if any(sd is None for sd in sds):
        raise RuntimeError(f"у чекпоинтов {dirs} нет engram.pt")
    tables = [sd["table"] for sd in sds]
    rows, width = tables[0].shape
    out = torch.empty(rows, width, dtype=tables[0].dtype)
    chunk = max(1, (256 << 20) // (width * 4))
    for s in range(0, rows, chunk):
        e = min(rows, s + chunk)
        acc = tables[0][s:e].float()
        for t in tables[1:]:
            acc += t[s:e]
        out[s:e] = (acc / len(tables)).to(out.dtype)
    base = {k: v for k, v in sds[0].items()
            if k not in ("table", "m_q", "m_s", "l_q", "l_s")}
    base["table"] = out
    return base


def load_cfg(ckpt_dir: Path) -> ModelConfig:
    raw = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    known = {f.name for f in fields(ModelConfig)}
    return ModelConfig(**{k: v for k, v in raw.get("model", {}).items() if k in known})


def average_states(paths: list[Path]) -> dict:
    """Среднее весов в float32, обратно в исходный dtype."""
    states = [torch.load(p, map_location="cpu", weights_only=False)["model"] for p in paths]
    avg = {}
    for k in states[0]:
        acc = states[0][k].float()
        for s in states[1:]:
            acc += s[k].float()
        avg[k] = (acc / len(states)).to(states[0][k].dtype)
    return avg


def eval_state(state: dict, cfg: ModelConfig, tokens: np.ndarray, args,
               engram: dict | None = None) -> dict:
    model = QwenMoE(cfg)
    model.load_state_dict(state)
    if model.engram is not None:
        if engram is None:
            raise RuntimeError("конфиг требует engram-таблицу, но engram.pt не найден")
        # состояния Adam инференсу не нужны (with_optim=False)
        model.engram.load_state_dict(engram, with_optim=False)
    model.router_bias_fp32()
    model.to(device=args.device, dtype=_DTYPES[args.dtype])
    model.eval()
    res = perplexity(model, tokens, seq_len=args.seq_len, limit_tokens=None,
                     device=args.device)
    del model
    return res


def run_once(args, tokens: np.ndarray) -> int | None:
    ck = list_ckpts(args.run_dir)
    if len(ck) < args.last:
        print(f"мало чекпоинтов: {len(ck)} < {args.last}", flush=True)
        return None
    use = pick_recent(ck, args.last, args.min_gap)
    if len(use) < 2:
        print(f"мало разнесённых чекпоинтов: {len(use)} < 2", flush=True)
        return None
    steps = [int(p.name.split("-")[1]) for p in use]
    print(f"SWA из {len(use)} чекпоинтов: {steps}", flush=True)

    avg = average_states([p / "model.pt" for p in use])
    cfg = load_cfg(use[-1])
    eng = average_engram(use) if cfg.use_engram else None
    res = eval_state(avg, cfg, tokens, args, eng)
    line = (f"step {max(steps)}  swa {len(use)}  loss {res['loss']:.4f}  "
            f"ppl {res['ppl']:.2f}  tokens {res['tokens']}  windows {res['windows']}")
    del avg, eng

    if args.compare_raw:
        raw = torch.load(use[-1] / "model.pt", map_location="cpu",
                         weights_only=False)["model"]
        eng_raw = load_engram(use[-1]) if cfg.use_engram else None
        rres = eval_state(raw, cfg, tokens, args, eng_raw)
        line += (f"  raw_loss {rres['loss']:.4f}  raw_ppl {rres['ppl']:.2f}")
        del raw

    print(line, flush=True)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return max(steps)


def last_logged_step(out: str) -> int:
    p = Path(out)
    if not p.is_file():
        return 0
    last = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("step "):
            try:
                last = max(last, int(line.split()[1]))
            except ValueError:
                pass
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/papai0.2-moe-2b")
    ap.add_argument("--last", type=int, default=3, help="сколько последних чекпоинтов усреднять")
    ap.add_argument("--min-gap", type=int, default=100,
                    help="не брать чекпоинты ближе N шагов (STOP-двойники)")
    ap.add_argument("--eval-bin", default="data/ru/heldout_fw2-math.bin",
                    help="clean held-out (не train_eval.bin: он пересекается с train)")
    ap.add_argument("--limit-tokens", type=int, default=40_000,
                    help="фиксированный срез eval (CPU-замер должен быть быстрым)")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=sorted(_DTYPES))
    ap.add_argument("--no-fla", action="store_true")
    ap.add_argument("--compare-raw", action="store_true",
                    help="посчитать ещё и последний raw-чекпоинт на том же срезе")
    ap.add_argument("--out", default="runs/papai0.2-moe-2b/swa_eval.log")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=3600, help="период проверки, сек")
    ap.add_argument("--min-step-delta", type=int, default=10_000,
                    help="мерить, когда появился чекпоинт на +N шагов")
    args = ap.parse_args()

    if args.no_fla:
        import moe_llm.gated_delta as gd

        gd._USE_FLA = False

    arr = np.memmap(args.eval_bin, dtype=np.uint16, mode="r")
    tokens = np.asarray(arr[: args.limit_tokens], dtype=np.int64)
    print(f"срез eval: {len(tokens)} токенов из {args.eval_bin}", flush=True)

    if not args.watch:
        run_once(args, tokens)
        return

    last_step = last_logged_step(args.out)
    print(f"watch: последний замер step {last_step}, порог +{args.min_step_delta}", flush=True)
    while True:
        ck = list_ckpts(args.run_dir)
        if ck:
            latest = int(ck[-1].name.split("-")[1])
            if latest >= last_step + args.min_step_delta:
                print(f"[watch] новый чекпоинт {latest} — запускаю SWA", flush=True)
                s = run_once(args, tokens)
                if s is not None:
                    last_step = s
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
