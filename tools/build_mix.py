#!/usr/bin/env python3
"""Собрать сбалансированный русский корпус для нового прогона.

Состав по умолчанию (цель ~11B токенов):

  * FineWeb2-HQ rus_Cyrl, quality_score >= 0.5   ~5.0B  (<= 50%)
  * Librusec, только оригинальные русские книги   ~2.5B
  * Taiga: проза + новости/журналы                ~1.75B
  * Wikipedia ru                                  ~1.3B
  * Habr                                          ~0.49B

Формат результата тот же, что у train2x.bin: плоский поток uint16 LE,
документы разделены EOS (</s>, id 2). Источники пишутся отдельными
шардами, затем склеиваются в один файл.

Примеры:

    # полная сборка (можно прерывать и запускать снова)
    .venv/bin/python tools/build_mix.py

    # быстрый смоук на одном файле каждого источника
    .venv/bin/python tools/build_mix.py --scale 0.002 --limit-files 1 \
        --out-dir data/corpus/mix_smoke --no-final

    # только один источник
    .venv/bin/python tools/build_mix.py --only librusec
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.ipc as ipc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from moe_llm.data import (  # noqa: E402
    FW2_SNAPSHOT,
    HABR_DIR,
    WIKI_DIR,
    load_corpus_tokenizer,
    normalize,
    passes_filter,
)

RAW = Path("data/raw")
OUT_DEFAULT = Path("data/corpus/mix-math")
FINAL_DEFAULT = Path("data/corpus/trainmix-math.bin")
HELDOUT_META = Path("data/ru/heldout_fw2.meta.json")

# цели в токенах; масштабируются --scale
TARGETS = {
    "fw2": 5_000_000_000,
    "librusec": 2_500_000_000,
    "taiga": 1_750_000_000,
    "wiki": 1_300_000_000,
    "habr": 490_000_000,
}
TAIGA_BOOKS = 1_370_000_000  # из общего taiga
TAIGA_NEWS = 380_000_000

_SENT_RE = re.compile(r"(?<=[.!?…])\s+")
_SPACE_RE = re.compile(r"\s+")


# ---------- утилиты ----------
def human(n: float) -> str:
    return f"{n / 1e9:.3f}B"


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def chunk_text(text: str, max_chars: int) -> Iterator[str]:
    """Резать длинный текст по абзацам/предложениям, чтобы влез в контекст."""
    text = normalize(text)
    if not text:
        return
    if len(text) <= max_chars:
        yield text
        return

    def split_long(p: str) -> Iterator[str]:
        if len(p) <= max_chars:
            yield p
            return
        buf = ""
        for sent in _SENT_RE.split(p):
            if not sent:
                continue
            if len(buf) + len(sent) + 1 > max_chars and buf:
                yield buf
                buf = ""
            if len(sent) > max_chars:
                # совсем патологический абзац — режем по словам
                for word in sent.split():
                    if len(buf) + len(word) + 1 > max_chars and buf:
                        yield buf
                        buf = ""
                    buf = (buf + " " + word).strip() if buf else word
            else:
                buf = (buf + " " + sent).strip() if buf else sent
        if buf:
            yield buf

    buf: list[str] = []
    size = 0
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) > max_chars:
            if buf:
                yield "\n\n".join(buf)
                buf, size = [], 0
            yield from split_long(para)
            continue
        if buf and size + len(para) + 2 > max_chars:
            yield "\n\n".join(buf)
            buf, size = [], 0
        buf.append(para)
        size += len(para) + 2
    if buf:
        yield "\n\n".join(buf)


def prepare(text: str, max_chars: int) -> list[str]:
    return [c for c in chunk_text(text, max_chars) if passes_filter(c)]


def iter_arrow_text(path: Path, col: str) -> Iterator[str]:
    with pa.memory_map(str(path), "r") as mm:
        reader = ipc.open_stream(mm)
        if col not in reader.schema.names:
            return
        for batch in reader:
            arr = batch.column(col)
            chunks = arr.chunks if hasattr(arr, "chunks") else [arr]
            for chunk in chunks:
                for s in chunk.to_pylist():
                    if s:
                        yield s


def flatten_sections(obj) -> list[str]:
    """Достать строки из sections (список строк или вложенных dict/list)."""
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for x in obj:
            out.extend(flatten_sections(x))
    elif isinstance(obj, dict):
        for x in obj.values():
            out.extend(flatten_sections(x))
    return out


# ---------- источники ----------
def fw2_files() -> list[Path]:
    heldout = set()
    if HELDOUT_META.is_file():
        heldout = set(json.loads(HELDOUT_META.read_text()).get("files", []))
    files = [p for p in sorted(FW2_SNAPSHOT.glob("*.parquet"))
             if p.name not in heldout]
    return files


def iter_fw2(path: Path, qmin: float) -> Iterator[str]:
    pf = pq.ParquetFile(path)
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=["text", "quality_score"])
        texts = t["text"].to_pylist()
        scores = t["quality_score"].to_pylist()
        for text, score in zip(texts, scores):
            if text and score is not None and score >= qmin:
                yield text


def librusec_files() -> list[Path]:
    d = RAW / "librusec"
    return sorted(p for p in d.glob("*.jsonl.zst")
                  if re.fullmatch(r"\d{6}-\d{6}\.jsonl\.zst", p.name))


def iter_librusec(path: Path, seen_hash: set[int]) -> Iterator[str]:
    proc = subprocess.Popen(
        ["zstd", "-dc", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace",
    )
    try:
        for line in proc.stdout:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("lang") != "ru":
                continue
            src = (d.get("src_lang") or "").strip()
            if src not in ("", "ru"):
                continue
            if (d.get("translator") or "").strip():
                continue
            text = "\n\n".join(flatten_sections(d.get("sections") or []))
            if not text:
                continue
            h = int.from_bytes(
                hashlib.blake2b(text[:8192].encode("utf-8", "ignore"),
                                digest_size=8).digest(), "little")
            if h in seen_hash:
                continue
            seen_hash.add(h)
            yield text
    finally:
        proc.kill()


def taiga_proza_files() -> list[Path]:
    d = RAW / "taiga"
    files = sorted(d.glob("train-*.parquet"))
    if not files:
        files = sorted(d.glob("proza_*.parquet"))
    return files


def taiga_news_files() -> list[Path]:
    d = RAW / "taiga"
    return sorted(p for p in d.glob("*.parquet")
                  if not p.name.startswith(("proza_", "train-", "rest_")))


def iter_taiga(path: Path) -> Iterator[str]:
    t = pq.read_table(path, columns=["text"])
    for s in t["text"].to_pylist():
        if s:
            yield s


def wiki_files() -> list[Path]:
    return sorted(p for p in WIKI_DIR.rglob("*.arrow")
                  if not p.name.startswith("cache-"))


def habr_files() -> list[Path]:
    return sorted(p for p in HABR_DIR.rglob("*.arrow")
                  if not p.name.startswith("cache-"))


# ---------- запись ----------
@dataclass
class SourceSpec:
    name: str
    target: int
    files: list[Path]
    iterator: Callable[[Path], Iterator[str]]
    max_chars: int = 120_000
    dedup_by_text: bool = False
    state_name: str = ""
    full_target: int = 0
    part_index: int = 0
    part_count: int = 1


def load_state(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {"tokens": 0, "bytes": 0, "docs": 0, "files_done": []}


def build_source(spec: SourceSpec, out_dir: Path, tok, eos: int,
                 args) -> dict:
    stem = (spec.name if spec.part_count <= 1
            else f"{spec.name}.part{spec.part_index}")
    out = out_dir / f"{stem}.bin"
    state_path = out_dir / f"{stem}.state.json"
    state = load_state(state_path)
    done = set(state.get("files_done", []))

    if not out.exists():
        state = {"tokens": 0, "bytes": 0, "docs": 0, "files_done": []}
        done = set()
    elif out.stat().st_size != state.get("bytes", 0):
        # после аварийного завершения в хвосте мог остаться неполный файл
        print(f"[{spec.name}] обрезаю {out} до {state['bytes']} байт", flush=True)
        os.truncate(out, state["bytes"])

    files = list(spec.files)
    random.Random(args.seed).shuffle(files)
    if spec.part_count > 1:
        files = files[spec.part_index:: spec.part_count]
    if args.limit_files:
        files = files[: args.limit_files]

    seen_hash: set[int] = set()
    t0 = time.perf_counter()
    start_tokens = state["tokens"]

    with open(out, "ab", buffering=0) as f:
        for fp in files:
            key = f"{fp.parent.name}/{fp.name}"
            if key in done:
                continue
            file_start = f.tell()
            tok_start = state["tokens"]
            docs_start = state["docs"]
            batch: list[str] = []

            def flush() -> None:
                nonlocal batch
                if not batch:
                    return
                # готовим чанки и фильтруем
                docs: list[str] = []
                for raw in batch:
                    docs.extend(prepare(raw, spec.max_chars))
                batch = []
                if not docs:
                    return
                encs = tok.encode_batch(docs, add_special_tokens=False)
                for enc in encs:
                    ids = enc.ids
                    if not ids:
                        continue
                    arr = np.asarray(ids + [eos], dtype=np.uint16)
                    f.write(arr.tobytes())
                    state["tokens"] += len(arr)
                    state["docs"] += 1

            try:
                for raw in spec.iterator(fp):
                    batch.append(raw)
                    if len(batch) >= args.batch:
                        flush()
                        if state["tokens"] >= spec.target:
                            break
                flush()
            except Exception as e:
                # битый/недокачанный файл: откатываем всё, что успели
                f.truncate(file_start)
                f.seek(file_start)
                state["tokens"] = tok_start
                state["docs"] = docs_start
                msg = f"[{spec.name}] пропуск {fp.name}: {type(e).__name__}: {e}"
                if args.skip_errors:
                    print(msg, flush=True)
                    continue
                raise RuntimeError(msg) from e

            state["bytes"] = f.tell()
            state["files_done"] = sorted(done | {key})
            done.add(key)
            atomic_json(state_path, state)

            dt = time.perf_counter() - t0
            rate = (state["tokens"] - start_tokens) / max(1e-6, dt)
            print(
                f"[{spec.name}] {fp.name}: {human(state['tokens'])}/"
                f"{human(spec.target)}  {rate/1e6:.2f}M tok/s  "
                f"{dt/60:.1f} min",
                flush=True,
            )
            if state["tokens"] >= spec.target:
                break

    return state


def _split_target(total: int, n: int, i: int) -> int:
    return total // n + (1 if i < total % n else 0)


def _count_eos_range(path: Path, start: int, end: int) -> int:
    """Посчитать EOS (uint16 == 2) в байтовом диапазоне [start, end)."""
    total = 0
    with open(path, "rb") as f:
        f.seek(start)
        left = end - start
        while left > 0:
            buf = f.read(min(64 << 20, left))
            if not buf:
                break
            if len(buf) % 2:
                buf = buf[:-1]
            total += int((np.frombuffer(buf, dtype=np.uint16) == 2).sum())
            left -= len(buf)
    return total


def _trim_to_eos(path: Path, target_tokens: int) -> tuple[int, int]:
    """Обрезать .bin до <= target_tokens так, чтобы последний токен был EOS.

    Возвращает (новое число токенов, удалённое число документов).
    """
    old_bytes = path.stat().st_size
    old_tokens = old_bytes // 2
    if old_tokens <= target_tokens:
        return old_tokens, 0
    limit = target_tokens * 2
    new_bytes = 0
    with open(path, "r+b") as f:
        pos = limit
        while pos > 0:
            start = max(0, pos - (2 << 20))
            f.seek(start)
            buf = f.read(pos - start)
            a = np.frombuffer(buf, dtype=np.uint16)
            idx = np.nonzero(a == 2)[0]
            if idx.size:
                new_bytes = start + (int(idx[-1]) + 1) * 2
                break
            pos = start
        removed_docs = _count_eos_range(path, new_bytes, old_bytes)
        f.truncate(new_bytes)
    return new_bytes // 2, removed_docs


def merge_parts(specs: list[SourceSpec], wanted, out_dir: Path,
                args) -> dict:
    """Склеить part-шарды в обычные <source>.bin + state.json.

    Каждый part собирался отдельным процессом на своей доле файлов с тем же
    seed/токенизатором. Склейка идёт в порядке индексов part; при переборе
    цели (например, librusec обрабатывает файлы целиком) хвост режется по
    границе EOS до full_target.
    """
    results = {}
    for spec in specs:
        if wanted and spec.name not in wanted and not (
                spec.name.startswith("taiga_") and "taiga" in wanted):
            continue
        if args.part_count == 1:
            out = out_dir / f"{spec.name}.bin"
            if not out.is_file() or out.stat().st_size == 0:
                raise SystemExit(f"[{spec.name}] нет {out.name}")
            st = load_state(out_dir / f"{spec.name}.state.json")
            results[spec.name] = {
                "tokens": int(st.get("tokens", out.stat().st_size // 2)),
                "docs": int(st.get("docs", 0)),
            }
            print(f"[{spec.name}] одна часть: "
                  f"{human(results[spec.name]['tokens'])} ток.", flush=True)
            continue
        parts = [out_dir / f"{spec.name}.part{i}.bin"
                 for i in range(args.part_count)]
        missing = [p.name for p in parts
                   if not p.is_file() or p.stat().st_size == 0]
        if missing:
            raise SystemExit(f"[{spec.name}] нет part-шардов: {missing}")
        docs = 0
        files_done: set[str] = set()
        for i in range(args.part_count):
            st = load_state(
                out_dir / f"{spec.name}.part{i}.state.json")
            docs += int(st.get("docs", 0))
            files_done.update(st.get("files_done", []))
        out = out_dir / f"{spec.name}.bin"
        tmp = out.with_suffix(".bin.tmp")
        with open(tmp, "wb") as dst:
            for p in parts:
                with open(p, "rb") as src:
                    shutil.copyfileobj(src, dst, length=64 << 20)
        tokens, removed_docs = _trim_to_eos(tmp, spec.full_target)
        docs -= removed_docs
        os.replace(tmp, out)
        atomic_json(out_dir / f"{spec.name}.state.json", {
            "tokens": tokens,
            "bytes": out.stat().st_size,
            "docs": docs,
            "files_done": sorted(files_done),
        })
        for p in parts:
            p.unlink()
        results[spec.name] = {"tokens": tokens, "docs": docs}
        print(f"[{spec.name}] склеено из {args.part_count} частей: "
              f"{human(tokens)} ток., {docs} док.", flush=True)
    return results


def combine(shards: list[Path], final: Path, meta: dict) -> None:
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(final.suffix + ".tmp")
    total_bytes = 0
    with open(tmp, "wb") as dst:
        for p in shards:
            with open(p, "rb") as src:
                shutil.copyfileobj(src, dst, length=64 << 20)
            total_bytes += p.stat().st_size
            print(f"склеен {p} ({p.stat().st_size/1e9:.2f} GB)", flush=True)
    if final.exists() and final.stat().st_size == total_bytes:
        tmp.unlink()
    else:
        os.replace(tmp, final)
    if final.stat().st_size != meta["tokens"] * 2:
        raise SystemExit(
            f"размер {final.stat().st_size} != tokens*2 {meta['tokens']*2}")
    atomic_json(Path(str(final) + ".meta.json"), meta)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Собрать сбалансированный русский корпус.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--final", type=Path, default=FINAL_DEFAULT)
    ap.add_argument("--link", default="data/ru/trainmix-math.bin",
                    help="симлинк на итоговый .bin (пустая строка — не создавать)")
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--quality-threshold", type=float, default=0.5,
                    help="минимальный quality_score для FineWeb2-HQ")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="масштаб целевых токенов (для смоука)")
    ap.add_argument("--limit-files", type=int, default=0,
                    help="обработать не больше N файлов на источник")
    ap.add_argument("--only", default=None,
                    help="через запятую: fw2,librusec,taiga,wiki,habr")
    ap.add_argument("--no-final", action="store_true")
    ap.add_argument("--no-meta", action="store_true",
                    help="не писать out-dir/meta.json (для параллельных --only)")
    ap.add_argument("--skip-errors", action="store_true",
                    help="пропускать битые/недокачанные файлы")
    ap.add_argument("--force", action="store_true",
                    help="удалить старые шарды/state в out-dir")
    ap.add_argument("--part-index", type=int, default=None,
                    help="индекс части (0..part-count-1) для параллельной сборки")
    ap.add_argument("--part-count", type=int, default=1,
                    help="число параллельных частей источника")
    ap.add_argument("--part-full", default="",
                    help="через запятую источники, части которых читают файлы "
                         "целиком (без ранней остановки по цели)")
    ap.add_argument("--merge-parts", action="store_true",
                    help="склеить <source>.part*.bin в <source>.bin")
    args = ap.parse_args()

    out_dir = args.out_dir
    if args.force and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = load_corpus_tokenizer(args.tokenizer)
    eos = tok.token_to_id("</s>")
    assert eos is not None

    scale = args.scale
    taiga_total = int(TARGETS["taiga"] * scale)
    taiga_books = int(taiga_total * TAIGA_BOOKS / (TAIGA_BOOKS + TAIGA_NEWS))
    taiga_news = taiga_total - taiga_books

    specs = [
        SourceSpec(
            "fw2", int(TARGETS["fw2"] * scale),
            fw2_files(),
            lambda p: iter_fw2(p, args.quality_threshold),
            max_chars=120_000,
        ),
        SourceSpec(
            "librusec", int(TARGETS["librusec"] * scale),
            librusec_files(),
            lambda p: iter_librusec(p, _LIB_SEEN),
            max_chars=60_000,
        ),
        SourceSpec(
            "taiga_books", taiga_books, taiga_proza_files(),
            iter_taiga, max_chars=60_000,
        ),
        SourceSpec(
            "taiga_news", taiga_news, taiga_news_files(),
            iter_taiga, max_chars=60_000,
        ),
        SourceSpec(
            "wiki", int(TARGETS["wiki"] * scale), wiki_files(),
            lambda p: iter_arrow_text(p, "text"),
        ),
        SourceSpec(
            "habr", int(TARGETS["habr"] * scale), habr_files(),
            lambda p: iter_arrow_text(p, "text_markdown"),
        ),
    ]

    wanted = None if not args.only else {x.strip() for x in args.only.split(",")}
    for spec in specs:
        spec.full_target = spec.target
    if args.merge_parts:
        merge_parts(specs, wanted, out_dir, args)
        return 0
    if args.part_count < 1:
        raise SystemExit("--part-count должен быть >= 1")
    if args.part_count > 1:
        if args.part_index is None or not (
                0 <= args.part_index < args.part_count):
            raise SystemExit("нужен --part-index в диапазоне 0..part-count-1")
        full = {x.strip() for x in args.part_full.split(",") if x.strip()}
        for spec in specs:
            spec.part_index = args.part_index
            spec.part_count = args.part_count
            if spec.name not in full:
                spec.target = _split_target(
                    spec.full_target, args.part_count, args.part_index)
    results = {}
    for spec in specs:
        if wanted and spec.name not in wanted and not (
                spec.name.startswith("taiga_") and "taiga" in wanted):
            continue
        if not spec.files:
            print(f"[{spec.name}] нет файлов — пропускаю", flush=True)
            continue
        print(f"[{spec.name}] файлов {len(spec.files)}, цель {human(spec.target)}",
              flush=True)
        results[spec.name] = build_source(spec, out_dir, tok, eos, args)

    shards = [out_dir / f"{s.name}.bin" for s in specs
              if s.name in results and (out_dir / f"{s.name}.bin").is_file()]
    total_tokens = sum(r["tokens"] for r in results.values())
    fw2_tokens = results.get("fw2", {}).get("tokens", 0)
    meta = {
        "tokens": total_tokens,
        "written": {name: r["tokens"] for name, r in results.items()},
        "target": sum(s.target for s in specs
                      if s.name in results),
        "vocab_size": tok.get_vocab_size(),
        "tokenizer": args.tokenizer,
        "format": "uint16 LE, EOS=2",
        "quality_score_threshold": args.quality_threshold,
        "seed": args.seed,
        "shards": [str(p) for p in shards],
        "parts": [
            {"path": str(out_dir / f"{name}.bin"),
             "tokens": results[name]["tokens"]}
            for name in results
        ],
        "fw2_share": fw2_tokens / total_tokens if total_tokens else 0.0,
    }
    if not args.no_meta:
        atomic_json(out_dir / "meta.json", meta)
    print("итог по источникам:", flush=True)
    for name, r in results.items():
        print(f"  {name:12s} {human(r['tokens']):>8s}  {r['docs']} док.",
              flush=True)
    print(f"  {'ВСЕГО':12s} {human(meta['tokens']):>8s}", flush=True)

    if not args.no_final:
        combine(shards, args.final, meta)
        if args.link:
            link = Path(args.link)
            if link.is_symlink() or link.exists():
                if link.resolve() != args.final.resolve():
                    print(f"симлинк {link} уже существует — не трогаю", flush=True)
            else:
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(args.final.resolve())
        print(f"готово: {args.final}", flush=True)

        if wanted is None and scale == 1.0:
            share = meta["fw2_share"]
            print(f"FineWeb2-HQ: {share * 100:.1f}%  "
                  f"({human(fw2_tokens)} из {human(total_tokens)})",
                  flush=True)
            if total_tokens < 10_000_000_000:
                print("ВНИМАНИЕ: корпус меньше 10B токенов", flush=True)
            if share > 0.5:
                print("ВНИМАНИЕ: FineWeb2-HQ больше 50%", flush=True)
    return 0


_LIB_SEEN: set[int] = set()

if __name__ == "__main__":
    sys.exit(main())
