#!/usr/bin/env python3
"""Склеить несколько uint16-корпусов в один и собрать общий meta.json.

    .venv/bin/python tools/combine_corpus.py \
        --out data/corpus/train2x.bin \
        data/ru/train.bin data/corpus/train_extra.bin

Размер каждого входа сверяется с его meta.json (`tokens * 2`), затем
`written` суммируется по источникам. Формат остаётся тем же, что у
`tools/build_corpus.py`: плоский поток uint16 LE, документы через EOS.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path


def load_meta(bin_path: Path) -> dict:
    # build_corpus.py пишет <prefix>.meta.json (data/ru/train.meta.json),
    # build_corpus_extra.py — <bin>.meta.json. Поддерживаем оба варианта.
    for meta_path in (
        Path(str(bin_path) + ".meta.json"),
        bin_path.with_suffix(".meta.json"),
    ):
        if meta_path.is_file():
            return json.loads(meta_path.read_text())
    raise SystemExit(f"нет метаданных: {bin_path}[.meta.json]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="куда писать объединённый .bin")
    ap.add_argument("inputs", nargs="+", help="входные .bin (порядок сохраняется)")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} уже существует — удалите или укажите другой путь")
    out.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    written: dict[str, int] = {}
    parts = []
    for name in args.inputs:
        p = Path(name)
        meta = load_meta(p)
        size = p.stat().st_size
        if size != meta["tokens"] * 2:
            raise SystemExit(
                f"{p}: размер {size} != tokens*2 ({meta['tokens'] * 2})")
        total += meta["tokens"]
        for k, v in meta.get("written", {}).items():
            written[k] = written.get(k, 0) + v
        parts.append({
            "path": str(p),
            "tokens": meta["tokens"],
            "written": meta.get("written", {}),
        })

    with open(out, "wb") as dst:
        for name in args.inputs:
            with open(name, "rb") as src:
                shutil.copyfileobj(src, dst, length=64 << 20)
            print(f"склеен {name}", flush=True)

    if out.stat().st_size != total * 2:
        raise SystemExit("итоговый размер не совпал с суммой токенов")

    meta = {
        "tokens": total,
        "written": written,
        "target": total,
        "vocab_size": load_meta(Path(args.inputs[0])).get("vocab_size", 65536),
        "parts": parts,
    }
    payload = json.dumps(meta, ensure_ascii=False, indent=2)
    Path(str(out) + ".meta.json").write_text(payload)
    # заодно <prefix>.meta.json — как у build_corpus.py
    alt = out.with_suffix(".meta.json")
    if alt != Path(str(out) + ".meta.json"):
        alt.write_text(payload)
    print(f"итог: {total / 1e9:.3f}B токенов -> {out}")
    for k, v in written.items():
        print(f"  {k}: {v / 1e9:.3f}B ({v / total * 100:.1f}%)")


if __name__ == "__main__":
    sys.exit(main())
