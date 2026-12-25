#!/usr/bin/env python3
"""Собрать held-out eval для всех корпусов: RU, code (12 языков), en-wiki.

Использует только данные, не попавшие в обучение:
  * RU  — 25 файлов FineWeb2-HQ после отсечки train (как в
    tools/build_heldout_eval.py);
  * code — зарезервированные eval-шарды каждого языка;
  * en-wiki — зарезервированные eval-шарды 20231101.en.

Пишет три бинарника uint16 LE с EOS=2 и meta.json к каждому:

    .venv/bin/python tools/build_eval_splits.py \
        --tokenizer data/ru/bpe-64k-code.json --tokens-ru 20000000 \
        --tokens-code 20000000 --tokens-enwiki 20000000
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from moe_llm.data import (  # noqa: E402
    load_corpus_tokenizer,
    normalize,
    passes_filter,
)
from code_corpus import (  # noqa: E402
    _chunk_text_normalized,
    code_column,
    code_files,
    iter_code_file,
    lang_weights,
    wiki_en_files,
)

FW2_ROOT = (
    "data/huggingface/hub/datasets--epfml--FineWeb2-HQ/snapshots/"
    "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e/rus_Cyrl"
)


def _write_bin(path: Path, tokens: list[int] | np.ndarray, meta: dict) -> None:
    arr = np.asarray(tokens, dtype=np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(arr.tobytes())
    meta = dict(meta)
    meta.update({"tokens": int(len(arr)), "bytes": int(arr.nbytes),
                 "format": "uint16 LE, EOS=2"})
    path.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"готово: {len(arr):,} токенов -> {path}", flush=True)


def _trim_at_eos(ids: list[int], target: int, eos: int) -> list[int]:
    if len(ids) <= target:
        return ids
    cut = target
    while cut > 0 and ids[cut - 1] != eos:
        cut -= 1
    return ids[:cut] if cut > 0 else ids[:target]


def _heldout_ru_files(args) -> list[str]:
    """Файлы FineWeb2 из meta heldout (те, что train гарантированно не читал)."""
    meta_path = Path("data/ru/heldout_fw2.meta.json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        names = list(meta.get("files", []))
        if names:
            return names
    # fallback: та же детерминированная отсечка, что в build_heldout_eval.py
    files = sorted(glob.glob(FW2_ROOT + "/*.parquet"))
    order = list(range(len(files)))
    random.Random(args.seed).shuffle(order)
    n = max(1, args.ru_files)
    idxs = [500 + int(i * (1200 - 500) / max(1, n - 1)) for i in range(n)]
    idxs = [min(max(0, j), len(order) - 1) for j in idxs]
    return [Path(files[order[j]]).name for j in idxs]


def build_ru(tok, eos: int, tokens: int, out: Path, args) -> None:
    files = sorted(glob.glob(FW2_ROOT + "/*.parquet"))
    by_name = {Path(f).name: f for f in files}
    names = _heldout_ru_files(args)
    chosen = [by_name[name] for name in names if name in by_name]
    if not chosen:
        raise SystemExit("не найдены held-out файлы FineWeb2")
    n = len(chosen)
    per_file = max(2048, tokens // n)
    streams: list[np.ndarray] = []
    for fp in chosen:
        ids: list[int] = []
        stop = False
        pf = pq.ParquetFile(fp)
        for rb in pf.iter_batches(columns=["text"], batch_size=args.batch):
            texts = [normalize(s) for s in rb.column(0).to_pylist() if s]
            texts = [t for t in texts if passes_filter(t)]
            if not texts:
                continue
            for enc in tok.encode_batch(texts, add_special_tokens=False):
                if enc.ids:
                    ids.extend(enc.ids)
                    ids.append(eos)
                if len(ids) >= per_file:
                    stop = True
                    break
            if stop:
                break
        ids = _trim_at_eos(ids, per_file, eos)
        streams.append(np.asarray(ids, dtype=np.uint16))
        print(f"  [ru] {Path(fp).name}: {len(streams[-1]):,}", flush=True)
    out_parts: list[np.ndarray] = []
    pos = [0] * len(streams)
    chunk = args.chunk
    total = 0
    while total < tokens:
        added = False
        for i, s in enumerate(streams):
            if pos[i] < len(s):
                take = s[pos[i]:pos[i] + chunk]
                out_parts.append(take)
                pos[i] += len(take)
                total += len(take)
                added = True
                if total >= tokens:
                    break
        if not added:
            break
    arr = np.concatenate(out_parts)[:tokens] if out_parts else np.zeros(0, np.uint16)
    _write_bin(out, arr, {
        "source": "FineWeb2-HQ rus_Cyrl heldout files (after train cutoff)",
        "files": [Path(f).name for f in chosen],
        "tokenizer": args.tokenizer,
        "chunk": chunk,
    })


def build_code(tok, eos: int, tokens: int, out: Path, args) -> None:
    weights = lang_weights()
    all_ids: list[int] = []
    per_lang: dict[str, int] = {}
    for lang, w in weights.items():
        target = max(1, int(tokens * w))
        files = code_files(lang, "eval")
        if not files:
            raise SystemExit(f"[code/{lang}] нет eval-шардов")
        col = code_column(lang)
        ids: list[int] = []
        for fp in files:
            batch: list[str] = []
            stop = False
            for doc in iter_code_file(fp, col, max_chars=args.max_chars):
                batch.append(doc)
                if len(batch) >= args.batch:
                    for enc in tok.encode_batch(batch, add_special_tokens=False):
                        if enc.ids:
                            ids.extend(enc.ids)
                            ids.append(eos)
                    batch = []
                    if len(ids) >= target:
                        stop = True
                        break
            if batch and not stop:
                for enc in tok.encode_batch(batch, add_special_tokens=False):
                    if enc.ids:
                        ids.extend(enc.ids)
                        ids.append(eos)
            if len(ids) >= target:
                break
        ids = _trim_at_eos(ids, target, eos)
        per_lang[lang] = len(ids)
        all_ids.extend(ids)
        print(f"  [code/{lang}] {len(ids):,} токенов "
              f"(цель {target:,})", flush=True)
    _write_bin(out, all_ids, {
        "source": "reserved heldout shards: ruediste/codeparrot-github-code-10G"
                  " + hasankursun/github-code-2025-language-split (Kotlin)",
        "per_language_tokens": per_lang,
        "tokenizer": args.tokenizer,
    })


def build_enwiki(tok, eos: int, tokens: int, out: Path, args) -> None:
    files = wiki_en_files("eval")
    if not files:
        raise SystemExit("нет eval-шардов enwiki")
    per_file = max(1, tokens // len(files))
    all_ids: list[int] = []
    for fp in files:
        ids: list[int] = []
        stop = False
        pf = pq.ParquetFile(fp)
        batch: list[str] = []
        for rb in pf.iter_batches(columns=["text"], batch_size=256):
            for s in rb.column(0).to_pylist():
                if not s:
                    continue
                for doc in _chunk_text_normalized(s, max_chars=args.max_chars):
                    batch.append(doc)
                    if len(batch) >= args.batch:
                        for enc in tok.encode_batch(batch, add_special_tokens=False):
                            if enc.ids:
                                ids.extend(enc.ids)
                                ids.append(eos)
                        batch = []
                        if len(ids) >= per_file:
                            stop = True
                            break
                if stop:
                    break
            if stop:
                break
        if batch and not stop:
            for enc in tok.encode_batch(batch, add_special_tokens=False):
                if enc.ids:
                    ids.extend(enc.ids)
                    ids.append(eos)
        ids = _trim_at_eos(ids, per_file, eos)
        all_ids.extend(ids)
        print(f"  [enwiki] {fp.name}: {len(ids):,}", flush=True)
    _write_bin(out, all_ids[:tokens], {
        "source": "wikimedia/wikipedia 20231101.en reserved heldout shards",
        "files": [p.name for p in files],
        "tokenizer": args.tokenizer,
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-code.json")
    ap.add_argument("--out-dir", type=Path, default=Path("data/ru"))
    ap.add_argument("--prefix", default="heldout")
    ap.add_argument("--tokens-ru", type=int, default=20_000_000)
    ap.add_argument("--tokens-code", type=int, default=20_000_000)
    ap.add_argument("--tokens-enwiki", type=int, default=20_000_000)
    ap.add_argument("--ru-files", type=int, default=25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-chars", type=int, default=120_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--skip-ru", action="store_true")
    ap.add_argument("--skip-code", action="store_true")
    ap.add_argument("--skip-enwiki", action="store_true")
    args = ap.parse_args()

    tok = load_corpus_tokenizer(args.tokenizer)
    eos = tok.token_to_id("</s>")
    assert eos is not None
    if not args.skip_ru:
        build_ru(tok, eos, args.tokens_ru,
                 args.out_dir / f"{args.prefix}_ru-code.bin", args)
    if not args.skip_code:
        build_code(tok, eos, args.tokens_code,
                   args.out_dir / f"{args.prefix}_code-code.bin", args)
    if not args.skip_enwiki:
        build_enwiki(tok, eos, args.tokens_enwiki,
                     args.out_dir / f"{args.prefix}_enwiki-code.bin", args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
