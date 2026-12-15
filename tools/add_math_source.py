#!/usr/bin/env python3
"""Токенизация сгенерированных математических текстов и добавление в микс.

Читает JSONL, созданный tools/generate_math_synth.py, пишет отдельный шард
<out-dir>/math_synth.bin (uint16 LE, документы через EOS=2), дописывает его
в конец итогового trainmix-math.bin и обновляет meta.json/мету финального
файла. Операция идемпотентна: повторный запуск после успешного добавления
ничего не меняет; прерывание между дописыванием шарда и обновлением меты
распознаётся по размеру файла.

Пример:

    .venv/bin/python tools/add_math_source.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_llm.data import load_tokenizer, normalize, passes_filter  # noqa: E402

JSONL_DEFAULT = Path("data/raw/math_synth/math_synth.jsonl")
OUT_DIR_DEFAULT = Path("data/corpus/mix-math")
FINAL_DEFAULT = Path("data/corpus/trainmix-math.bin")
NAME_DEFAULT = "math_synth"


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, path)


def load_docs(path: Path) -> tuple[list[str], str]:
    docs: list[str] = []
    seen: set[str] = set()
    h = hashlib.sha256()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            h.update(line.encode("utf-8"))
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            content = rec.get("content")
            if not isinstance(content, str):
                continue
            text = normalize(content)
            if not passes_filter(text):
                continue
            key = " ".join(text.lower().split())
            if key in seen:
                continue
            seen.add(key)
            docs.append(text)
    return docs, h.hexdigest()


def build_shard(jsonl: Path, shard: Path, tok, eos: int,
                batch: int = 64) -> dict:
    docs, jsonl_sha = load_docs(jsonl)
    if not docs:
        raise SystemExit(f"в {jsonl} нет подходящих документов")
    tmp = shard.with_suffix(shard.suffix + ".tmp")
    tokens = 0
    chars = 0
    with tmp.open("wb") as f:
        for i in range(0, len(docs), batch):
            chunk = docs[i:i + batch]
            encs = tok.encode_batch(chunk, add_special_tokens=False)
            for doc, enc in zip(chunk, encs):
                ids = enc.ids
                if not ids:
                    continue
                arr = np.asarray(ids + [eos], dtype=np.uint16)
                f.write(arr.tobytes())
                tokens += len(arr)
                chars += len(doc)
    os.replace(tmp, shard)
    return {
        "tokens": tokens,
        "docs": len(docs),
        "chars": chars,
        "jsonl": str(jsonl),
        "jsonl_sha256": jsonl_sha,
        "shard": str(shard),
        "shard_bytes": shard.stat().st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Добавить math_synth.jsonl в trainmix-math.bin.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--jsonl", type=Path, default=JSONL_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    ap.add_argument("--final", type=Path, default=FINAL_DEFAULT)
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--name", default=NAME_DEFAULT)
    args = ap.parse_args()

    if not args.jsonl.is_file():
        raise SystemExit(f"нет файла {args.jsonl}")
    if not args.final.is_file():
        raise SystemExit(f"нет итогового корпуса {args.final} "
                         f"(сначала дождитесь окончания build_mix.py)")
    meta_path = args.out_dir / "meta.json"
    final_meta_path = Path(str(args.final) + ".meta.json")
    if not meta_path.is_file():
        raise SystemExit(f"нет {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    already = any(p.get("name") == args.name or p.get("path", "").endswith(
        f"/{args.name}.bin") for p in meta.get("parts", []))
    tok = load_tokenizer(args.tokenizer)
    eos = tok.token_to_id("</s>")
    assert eos is not None
    shard = args.out_dir / f"{args.name}.bin"
    info = build_shard(args.jsonl, shard, tok, eos)
    shard_bytes = info["shard_bytes"]
    if shard_bytes != info["tokens"] * 2:
        raise SystemExit("размер шарда не равен tokens*2")

    old_tokens = int(meta["tokens"])
    old_size = old_tokens * 2
    final_size = args.final.stat().st_size

    if already:
        if final_size != old_size or meta["tokens"] != old_tokens:
            raise SystemExit("math-часть уже отмечена в мете, но размер "
                             "финального корпуса не сходится")
        if meta.get(args.name, {}).get("tokens") != info["tokens"]:
            raise SystemExit("math-часть уже добавлена, но токены в мете "
                             "отличаются от текущего JSONL — пересборка "
                             "требует ручного решения")
        print(f"{args.name} уже добавлен: {info['tokens']} ток., "
              f"{info['docs']} док.")
        return 0

    if final_size == old_size:
        print(f"дописываю {shard} ({shard_bytes / 1e6:.2f} MB) в {args.final}",
              flush=True)
        with args.final.open("ab") as dst, shard.open("rb") as src:
            while True:
                chunk = src.read(16 << 20)
                if not chunk:
                    break
                dst.write(chunk)
        final_size = args.final.stat().st_size
    elif final_size == old_size + shard_bytes:
        print("хвост уже дописан прошлым запуском, обновляю только мету",
              flush=True)
    else:
        raise SystemExit(
            f"неожиданный размер {args.final}: {final_size} != "
            f"{old_size} или {old_size + shard_bytes}")

    new_tokens = old_tokens + info["tokens"]
    if final_size != new_tokens * 2:
        raise SystemExit(f"после дописывания размер {final_size} != "
                         f"(tokens)*2 {new_tokens * 2}")

    parts = list(meta.get("parts", []))
    parts.append({
        "name": args.name,
        "path": str(shard),
        "tokens": info["tokens"],
        "docs": info["docs"],
    })
    shards = list(meta.get("shards", []))
    shards.append(str(shard))
    written = dict(meta.get("written", {}))
    written[args.name] = info["tokens"]
    fw2_tokens = int(written.get("fw2", 0))
    meta.update({
        "tokens": new_tokens,
        "written": written,
        "target": int(meta.get("target", 0)) + info["tokens"],
        "shards": shards,
        "parts": parts,
        "fw2_share": fw2_tokens / new_tokens if new_tokens else 0.0,
    })
    meta[args.name] = {
        "tokens": info["tokens"],
        "docs": info["docs"],
        "chars": info["chars"],
        "share": info["tokens"] / new_tokens,
        "jsonl": info["jsonl"],
        "jsonl_sha256": info["jsonl_sha256"],
        "shard": info["shard"],
    }
    atomic_json(meta_path, meta)
    atomic_json(final_meta_path, meta)
    atomic_json(args.out_dir / f"{args.name}.state.json", {
        "name": args.name,
        **info,
        "final_tokens": new_tokens,
    })
    print(f"готово: +{info['tokens']} ток. ({info['docs']} док.), "
          f"итого {new_tokens} токенов; доля {args.name} "
          f"{info['tokens'] / new_tokens * 100:.4f}%", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
