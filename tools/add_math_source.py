#!/usr/bin/env python3
"""Токенизация сгенерированных математических текстов и добавление в микс.

Читает JSONL, созданный tools/generate_math_synth.py, пишет шард
<out-dir>/<name>.bin (uint16 LE, документы через EOS=2), дописывает его
в конец итогового trainmix-math.bin и обновляет meta.json/мету финального
файла.

Поддерживается несколько последовательных запусков генерации: если в мете
уже есть часть math_synth, из JSONL берутся только новые документы, а шард
получает имя math_synth_2, math_synth_3 и т.д. Операция идемпотентна:
повторный запуск без новых документов ничего не меняет; прерывание между
дописыванием шарда и обновлением меты распознаётся по размеру файла.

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

from moe_llm.data import load_corpus_tokenizer, normalize, passes_filter  # noqa: E402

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


def prefix_sha256(path: Path, n_lines: int) -> str:
    h = hashlib.sha256()
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_lines:
                break
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def write_shard(docs: list[str], shard: Path, tok, eos: int,
                batch: int = 64) -> dict:
    if not docs:
        raise SystemExit("нет документов для шарда")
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
        "shard": str(shard),
        "shard_bytes": shard.stat().st_size,
    }


def math_parts(parts: list[dict], name: str) -> list[dict]:
    out = []
    for p in parts:
        pname = p.get("name", "")
        path_name = Path(p.get("path", "")).name
        if pname == name or pname.startswith(name + "_") or path_name in {
            f"{name}.bin", *(f"{name}_{i}.bin" for i in range(2, 100)),
        }:
            out.append(p)
    return out


def next_part_name(parts: list[dict], base: str) -> str:
    used = {p.get("name", "") for p in parts}
    if base not in used:
        return base
    i = 2
    while f"{base}_{i}" in used:
        i += 1
    return f"{base}_{i}"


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
    parts = list(meta.get("parts", []))
    old_parts = math_parts(parts, args.name)
    old_docs = sum(int(p.get("docs", 0)) for p in old_parts)
    old_math_tokens = sum(int(p.get("tokens", 0)) for p in old_parts)
    old_math_chars = sum(int(p.get("chars", 0)) for p in old_parts)
    if old_docs and not old_math_chars:
        # в первой версии части меты chars не сохранялся
        old_math_chars = int(meta.get(args.name, {}).get("chars", 0))

    docs, jsonl_sha = load_docs(args.jsonl)
    if len(docs) < old_docs:
        raise SystemExit(f"в JSONL {len(docs)} док., а в мете уже {old_docs}")
    if old_docs:
        last_name = old_parts[-1].get("name") or args.name
        state_path = args.out_dir / f"{last_name}.state.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            stored = state.get("jsonl_sha256")
            if stored and prefix_sha256(args.jsonl, old_docs) != stored:
                raise SystemExit(
                    "первые уже добавленные строки JSONL изменились; "
                    "автоматическое добавление небезопасно")
    new_docs = docs[old_docs:]
    if not new_docs:
        print(f"новых документов нет: в JSONL {len(docs)} док., "
              f"все уже в корпусе")
        return 0

    tok = load_corpus_tokenizer(args.tokenizer)
    eos = tok.token_to_id("</s>")
    assert eos is not None
    part_name = next_part_name(parts, args.name)
    shard = args.out_dir / f"{part_name}.bin"
    info = write_shard(new_docs, shard, tok, eos)
    info.update({"jsonl": str(args.jsonl), "jsonl_sha256": jsonl_sha})
    shard_bytes = info["shard_bytes"]
    if shard_bytes != info["tokens"] * 2:
        raise SystemExit("размер шарда не равен tokens*2")

    old_tokens = int(meta["tokens"])
    old_size = old_tokens * 2
    final_size = args.final.stat().st_size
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

    total_math_tokens = old_math_tokens + info["tokens"]
    total_math_docs = old_docs + info["docs"]
    total_math_chars = old_math_chars + info["chars"]
    parts.append({
        "name": part_name,
        "path": str(shard),
        "tokens": info["tokens"],
        "docs": info["docs"],
        "chars": info["chars"],
    })
    shards = list(meta.get("shards", []))
    shards.append(str(shard))
    written = dict(meta.get("written", {}))
    written[args.name] = total_math_tokens
    fw2_tokens = int(written.get("fw2", 0))
    group_tokens = dict(meta.get("group_tokens", {}))
    if group_tokens:
        group_tokens[args.name] = total_math_tokens
    meta.update({
        "tokens": new_tokens,
        "written": written,
        "group_tokens": group_tokens,
        "target": int(meta.get("target", 0)) + info["tokens"],
        "shards": shards,
        "parts": parts,
        "fw2_share": fw2_tokens / new_tokens if new_tokens else 0.0,
    })
    meta[args.name] = {
        "tokens": total_math_tokens,
        "docs": total_math_docs,
        "chars": total_math_chars,
        "share": total_math_tokens / new_tokens if new_tokens else 0.0,
        "jsonl": str(args.jsonl),
        "jsonl_sha256": jsonl_sha,
        "parts": [p.get("name") for p in old_parts] + [part_name],
        "shards": [p.get("path") for p in old_parts] + [str(shard)],
    }
    atomic_json(meta_path, meta)
    atomic_json(final_meta_path, meta)
    atomic_json(args.out_dir / f"{part_name}.state.json", {
        "name": part_name,
        **info,
        "final_tokens": new_tokens,
    })
    print(f"готово: +{info['tokens']} ток. ({info['docs']} док.) "
          f"в {part_name}; всего {new_tokens} токенов; "
          f"доля {args.name} {total_math_tokens / new_tokens * 100:.4f}%",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
