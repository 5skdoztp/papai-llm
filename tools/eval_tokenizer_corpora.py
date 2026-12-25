#!/usr/bin/env python3
"""Сравнить токенизаторы по сжатию и round-trip на всех корпусах.

Сэмплы берутся только из held-out шардов:
  * RU  — held-out файлы FineWeb2-HQ (после отсечки train);
  * code — eval-шарды каждого языка;
  * enwiki — eval-шарды 20231101.en.

Печатает bytes/token и проверяет, что decode(encode(text)) == text для
каждого документа (важно для кода со строками `<s>`/`</s>` и отступами).

    .venv/bin/python tools/eval_tokenizer_corpora.py \
        --tokenizers math=data/ru/bpe-64k-math.json,code=data/ru/bpe-64k-code.json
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

import pyarrow.parquet as pq  # noqa: E402

from moe_llm.data import (  # noqa: E402
    load_corpus_tokenizer,
    normalize,
    passes_filter,
)
from code_corpus import (  # noqa: E402
    LANG_META,
    _chunk_text_normalized,
    code_column,
    code_files,
    iter_code_file,
    wiki_en_files,
)

FW2_ROOT = (
    "data/huggingface/hub/datasets--epfml--FineWeb2-HQ/snapshots/"
    "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e/rus_Cyrl"
)


def take_docs(itr, limit_bytes: int, max_chars: int = 120_000) -> list[str]:
    docs: list[str] = []
    n = 0
    for doc in itr:
        if len(doc.encode("utf-8", "ignore")) > max_chars:
            doc = doc[:max_chars]
        docs.append(doc)
        n += len(doc.encode("utf-8", "ignore"))
        if n >= limit_bytes:
            break
    return docs


def ru_docs(limit: int) -> list[str]:
    files = sorted(glob.glob(FW2_ROOT + "/*.parquet"))
    order = list(range(len(files)))
    random.Random(0).shuffle(order)
    chosen = [files[order[min(500 + i * 20, len(order) - 1)]] for i in range(8)]

    def it():
        for fp in chosen:
            col = pq.read_table(fp, columns=["text"]).column("text")
            for s in col.to_pylist():
                if not s:
                    continue
                t = normalize(s)
                if passes_filter(t):
                    yield t

    return take_docs(it(), limit)


def code_docs(lang: str, limit: int) -> list[str]:
    files = code_files(lang, "eval")
    if not files:
        return []
    return take_docs(iter_code_file(files[0], code_column(lang)), limit)


def enwiki_docs(limit: int) -> list[str]:
    files = wiki_en_files("eval")
    if not files:
        return []

    def it():
        pf = pq.ParquetFile(files[0])
        for rb in pf.iter_batches(columns=["text"], batch_size=128):
            for s in rb.column(0).to_pylist():
                if s:
                    yield from _chunk_text_normalized(s)

    return take_docs(it(), limit)


def measure(tok, docs: list[str]) -> dict:
    encs = tok.encode_batch(docs, add_special_tokens=False)
    ids = [x.ids for x in encs]
    n_tokens = sum(len(x) for x in ids)
    n_bytes = sum(len(d.encode("utf-8", "ignore")) for d in docs)
    bad = 0
    for doc, toks in zip(docs, ids):
        if tok.decode(toks, skip_special_tokens=False) != doc:
            bad += 1
    return {
        "bytes": n_bytes,
        "tokens": n_tokens,
        "bytes_per_token": n_bytes / n_tokens if n_tokens else 0.0,
        "docs": len(docs),
        "roundtrip_bad": bad,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizers", default=(
        "math=data/ru/bpe-64k-math.json,"
        "code=data/ru/bpe-64k-code.json"))
    ap.add_argument("--ru-bytes", type=int, default=3_000_000)
    ap.add_argument("--code-bytes", type=int, default=1_000_000)
    ap.add_argument("--enwiki-bytes", type=int, default=2_000_000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok_paths: list[tuple[str, str]] = []
    for item in args.tokenizers.split(","):
        if "=" not in item:
            raise SystemExit("--tokenizers: ожидается name=path,...")
        name, path = item.split("=", 1)
        tok_paths.append((name.strip(), path.strip()))

    samples: dict[str, list[str]] = {
        "ru": ru_docs(args.ru_bytes),
        "enwiki": enwiki_docs(args.enwiki_bytes),
    }
    for lang in LANG_META:
        samples[f"code/{lang}"] = code_docs(lang, args.code_bytes)
    samples["code/all"] = [d for lang in LANG_META
                           for d in samples[f"code/{lang}"]]

    results: dict[str, dict] = {}
    for name, path in tok_paths:
        tok = load_corpus_tokenizer(path)
        results[name] = {}
        print(f"\n== {name} ({path}) ==", flush=True)
        for corpus, docs in samples.items():
            if not docs:
                continue
            r = measure(tok, docs)
            results[name][corpus] = r
            print(f"  {corpus:18s} {r['tokens']:>10,} ток.  "
                  f"{r['bytes_per_token']:.3f} B/tok  "
                  f"bad_rt={r['roundtrip_bad']}", flush=True)
    if args.out:
        Path(args.out).write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"\nсохранено: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
