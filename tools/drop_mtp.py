#!/usr/bin/env python3
"""Убирает MTP-головы из чекпоинта, сохраняя веса и состояния оптимизатора.

    .venv/bin/python tools/drop_mtp.py runs/papai03-moe-2b/step-73435 \
        --seq-len 16384 --accum 8

Создаёт рядом `<src>-nomtp` с model.pt/config.json, совместимый с моделью без
MTP (`num_mtp_layers=0`).

Состояния Int8AdamW хранятся по индексам в порядке групп оптимизатора, а не по
именам. После удаления MTP индексы следующих за ними параметров (`norm` и т.д.)
сдвигаются, поэтому состояния переносятся через отображение имя -> новый индекс.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from moe_llm.config import ModelConfig  # noqa: E402
from moe_llm.model import QwenMoE  # noqa: E402
from moe_llm.optimizer import Int8AdamW  # noqa: E402


def param_order(model: torch.nn.Module) -> list[str]:
    """Порядок параметров в Int8AdamW = порядок групп trainable_groups.

    trainable_groups раскладывает параметры в (decay, nodecay) в порядке
    named_parameters; Optimizer.state_dict нумерует их подряд по группам.
    """
    decay: list[str] = []
    nodecay: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() <= 1 or "A_log" in name or "bias" in name or "router" in name:
            nodecay.append(name)
        else:
            decay.append(name)
    return decay + nodecay


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--dst", type=Path, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--accum", type=int, default=None)
    ap.add_argument("--max-pos", type=int, default=None)
    args = ap.parse_args()

    src: Path = args.src
    dst = args.dst or src.with_name(src.name + "-nomtp")
    cfg_raw = json.loads((src / "config.json").read_text())
    old_cfg = ModelConfig.from_dict(cfg_raw["model"])
    if old_cfg.num_mtp_layers == 0:
        print("в чекпоинте уже нет MTP — миграция не нужна")
        return

    new_model_raw = dict(cfg_raw["model"])
    new_model_raw["num_mtp_layers"] = 0
    if args.max_pos:
        new_model_raw["max_position_embeddings"] = args.max_pos
    new_cfg = ModelConfig.from_dict(new_model_raw)

    with torch.device("meta"):
        m_old = QwenMoE(old_cfg)
        m_new = QwenMoE(new_cfg)
    old_order = param_order(m_old)
    new_order = param_order(m_new)
    name2new = {n: i for i, n in enumerate(new_order)}

    ck = torch.load(src / "model.pt", map_location="cpu", weights_only=False)
    model_state = {k: v for k, v in ck["model"].items()
                   if not k.startswith("mtp.")}

    # шаблон групп — из нового оптимизатора (правильные новые индексы)
    opt_tmpl = Int8AdamW(m_new.trainable_groups(0.1), lr=1e-3).state_dict()
    opt_tmpl["state"] = {}
    kept = dropped = 0
    for idx, st in ck["optimizer"]["state"].items():
        name = old_order[int(idx)]
        if name.startswith("mtp."):
            dropped += 1
            continue
        opt_tmpl["state"][name2new[name]] = st
        kept += 1

    ema = ck.get("ema")
    if ema:
        ema = {k: v for k, v in ema.items() if not k.startswith("mtp.")}

    cfg_raw["model"] = new_cfg.to_dict()
    if args.seq_len:
        cfg_raw["train"]["seq_len"] = args.seq_len
    if args.accum:
        cfg_raw["train"]["gradient_accumulation_steps"] = args.accum

    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / "model.pt.tmp"
    torch.save({**ck, "model": model_state, "optimizer": opt_tmpl, "ema": ema},
               tmp)
    (dst / "config.json").write_text(
        json.dumps(cfg_raw, ensure_ascii=False, indent=2))
    os.replace(tmp, dst / "model.pt")

    print(f"MTP параметров в модели: {len(old_order) - len(new_order)}")
    print(f"состояний оптимизатора: перенесено {kept}, выброшено {dropped}")
    print(f"новый чекпоинт: {dst}")


if __name__ == "__main__":
    main()
