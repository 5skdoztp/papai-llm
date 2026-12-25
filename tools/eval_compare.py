#!/usr/bin/env python3
"""Сравнение чекпоинтов по чистому CE на одном и том же held-out.

Считает forward в eval-режиме (dropless MoE) на окнах из `--eval-bin` с тем же
протоколом, что и trainer.evaluate(): `random.Random(42)` + seq_len. Поэтому
цифры для seq_len=4096 должны совпадать с `eval loss` в train.log.

    .venv/bin/python tools/eval_compare.py \
        runs/papai0.2-moe-2b/step-73000 runs/papai0.2-moe-2b/step-74000 \
        --seq-lens 4096,16384 --tokens 410000

Модель строится по config.json самого чекпоинта (поэтому можно сравнивать
8k-модель с MTP и 16k-модель без него), max_position_embeddings при
необходимости растягивается через RoPE auto-extend.

Для оценки сразу по нескольким held-out корпусам (RU + code + enwiki):

    .venv/bin/python tools/eval_compare.py runs/.../step-76000 \
        --eval-manifests ru=data/ru/heldout_fw2-code.bin,code=data/ru/heldout_code-code.bin,enwiki=data/ru/heldout_enwiki-code.bin
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from moe_llm.config import ModelConfig  # noqa: E402
from moe_llm.data import MmapDataset  # noqa: E402
from moe_llm.model import QwenMoE  # noqa: E402

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16,
          "float32": torch.float32}


def resolve(p: str) -> Path:
    path = Path(p)
    if path.is_dir():
        path = path / "model.pt"
    if not path.is_file():
        raise SystemExit(f"нет файла: {path}")
    return path


def build(model_pt: Path, max_pos: int) -> tuple[QwenMoE, ModelConfig]:
    raw = json.loads((model_pt.parent / "config.json").read_text(encoding="utf-8"))
    known = {f.name for f in fields(ModelConfig)}
    cfg = ModelConfig(**{k: v for k, v in raw.get("model", {}).items() if k in known})
    cfg.max_position_embeddings = max(cfg.max_position_embeddings, max_pos)
    model = QwenMoE(cfg)
    state = torch.load(model_pt, map_location="cpu", weights_only=False)
    res = model.load_state_dict(state["model"], strict=False)
    if res.unexpected_keys:
        raise SystemExit(f"{model_pt}: лишние ключи {res.unexpected_keys[:3]}")
    if res.missing_keys:
        raise SystemExit(f"{model_pt}: не хватает {res.missing_keys[:3]}")
    if model.engram is not None:
        # без таблицы модель считала бы lookup по случайным эмбеддингам
        ep = model_pt.parent / "engram.pt"
        if not ep.is_file():
            raise SystemExit(f"{model_pt}: нет {ep} (нужна engram-таблица)")
        try:  # mmap: не тянем в RAM инт8-состояния Adam
            es = torch.load(ep, map_location="cpu", weights_only=False,
                            mmap=True)
        except (RuntimeError, TypeError):
            es = torch.load(ep, map_location="cpu", weights_only=False)
        model.engram.load_state_dict(es["engram"], with_optim=False)
    return model, cfg


@torch.no_grad()
def evaluate(model: QwenMoE, cfg: ModelConfig, ds: MmapDataset, seq_len: int,
             tokens: int, device: str, dtype: torch.dtype) -> tuple[float, int]:
    n_win = max(1, tokens // seq_len)
    rng = random.Random(42)
    total = 0.0
    seen = 0
    for _ in range(n_win):
        x, y = ds.random_block(rng)
        xb = torch.from_numpy(x).unsqueeze(0).to(device)
        yb = torch.from_numpy(y).unsqueeze(0).to(device)
        with torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
            out = model(xb, labels=yb, use_mtp=False)
        # CE средний по окну; веса окон одинаковые, поэтому сумма/число окон
        total += float(out["ce"])
        seen += int(yb.numel())
        del out, xb, yb
    return total / n_win, seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", help="каталоги step-* или пути к model.pt")
    ap.add_argument("--eval-bin", default="data/ru/heldout_fw2-math.bin")
    ap.add_argument("--eval-manifests", default=None,
                    help="несколько held-out корпусов: name=path,name=path")
    ap.add_argument("--seq-lens", default="4096")
    ap.add_argument("--tokens", type=int, default=410_000,
                    help="сколько токенов на каждую длину (окна кратные seq_len)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPES))
    args = ap.parse_args()

    seq_lens = [int(s) for s in args.seq_lens.split(",") if s]
    dtype = DTYPES[args.dtype]
    dev = torch.device(args.device)
    eval_map: dict[str, str] = {}
    if args.eval_manifests:
        for item in args.eval_manifests.split(","):
            if "=" not in item:
                raise SystemExit("--eval-manifests: ожидается name=path,...")
            name, path = item.split("=", 1)
            eval_map[name.strip()] = path.strip()
    else:
        eval_map["eval"] = args.eval_bin
    print(f"eval {', '.join(f'{k}={v}' for k, v in eval_map.items())}, "
          f"{args.tokens} токенов на длину, {args.device}/{args.dtype}",
          flush=True)

    results: list[tuple[str, int, str, float, int]] = []
    for ck in args.ckpts:
        model_pt = resolve(ck)
        model, cfg = build(model_pt, max(seq_lens))
        model.to(dev, dtype).eval()
        model.router_bias_fp32()
        n_par = sum(p.numel() for p in model.parameters())
        print(f"\n{ck}: {n_par/1e9:.3f}B, mtp={cfg.num_mtp_layers}, "
              f"max_pos={cfg.max_position_embeddings}", flush=True)
        for seq in seq_lens:
            for name, path in eval_map.items():
                ds = MmapDataset(path, seq)
                ce, ntok = evaluate(model, cfg, ds, seq, args.tokens,
                                    str(dev), dtype)
                results.append((str(ck), seq, name, ce, ntok))
                print(f"  {name:>10} seq {seq:>6}: ce {ce:.4f}  "
                      f"ppl {math.exp(ce):8.2f}  "
                      f"bits/token {ce/math.log(2):.4f}  токенов {ntok}",
                      flush=True)
                del ds
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            if len(eval_map) > 1:
                avg = sum(r[3] for r in results
                          if r[0] == str(ck) and r[1] == seq) / len(eval_map)
                print(f"  {'mean':>10} seq {seq:>6}: ce {avg:.4f}  "
                      f"ppl {math.exp(avg):8.2f}", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(flush=True)

    print("итог:")
    for ck, seq, name, ce, _ in results:
        print(f"  {Path(ck).parent.name:>22}  {name:>10}  seq {seq:>6}  "
              f"ce {ce:.4f}  ppl {math.exp(ce):8.2f}")


if __name__ == "__main__":
    main()
