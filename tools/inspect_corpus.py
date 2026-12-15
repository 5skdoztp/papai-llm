#!/usr/bin/env python3
"""Просмотр документов в uint16-корпусе (trainmix-math.bin и подобных).

Формат корпуса (см. ``tools/build_corpus.py``): плоский поток uint16 LE,
каждый документ заканчивается EOS (``</s>``, id 2). Метаданные лежат рядом
в ``<bin>.meta.json``.

Примеры:

    # первые 3 документа
    .venv/bin/python tools/inspect_corpus.py --index 0 -n 3

    # документ номер 1_000_000
    .venv/bin/python tools/inspect_corpus.py --index 1000000

    # документ, содержащий токен на позиции 12_345_678_901
    .venv/bin/python tools/inspect_corpus.py --at 12345678901

    # 5 случайных документов из глубины корпуса
    .venv/bin/python tools/inspect_corpus.py --random -n 5

    # найти документы со словом «Москва» в первых 200M токенов
    .venv/bin/python tools/inspect_corpus.py --search Москва --scan-tokens 200000000

    # статистика по документам (полный проход, ~10-30 c)
    .venv/bin/python tools/inspect_corpus.py --stats
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from moe_llm.data import load_tokenizer  # noqa: E402

CHUNK = 1 << 26  # 64M токенов = 128 MB uint16


def _meta_path(bin_path: Path) -> Path | None:
    # data/ru/trainmix-math.bin — симлинк: метаданные лежат рядом с целью
    candidates = [bin_path, bin_path.resolve()]
    for b in candidates:
        for p in (
            Path(str(b) + ".meta.json"),
            b.with_suffix(".meta.json"),
        ):
            if p.is_file():
                return p
    return None


def load_meta(bin_path: Path) -> dict:
    p = _meta_path(bin_path)
    if p is None:
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def part_of_token(meta: dict, pos: int) -> str | None:
    """Имя входного .bin, в который попал токен pos (если есть parts)."""
    parts = meta.get("parts") or []
    acc = 0
    for part in parts:
        n = int(part.get("tokens", 0))
        if pos < acc + n:
            return Path(part.get("path", "?")).name
        acc += n
    return None


def prev_eos(arr: np.ndarray, pos: int, eos: int) -> int:
    """Индекс последнего EOS строго раньше pos; -1 если его нет."""
    end = min(pos, len(arr))
    while end > 0:
        start = max(0, end - CHUNK)
        idx = np.flatnonzero(arr[start:end] == eos)
        if len(idx):
            return start + int(idx[-1])
        end = start
    return -1


def next_eos(arr: np.ndarray, pos: int, eos: int) -> int:
    """Индекс первого EOS начиная с pos; -1 если его нет."""
    n = len(arr)
    start = max(0, pos)
    while start < n:
        end = min(n, start + CHUNK)
        idx = np.flatnonzero(arr[start:end] == eos)
        if len(idx):
            return start + int(idx[0])
        start = end
    return -1


def doc_start_by_index(arr: np.ndarray, index: int, eos: int) -> int:
    """Начало документа с 0-based номером index (по EOS)."""
    n = len(arr)
    seen = 0
    start = 0
    while start < n:
        end = min(n, start + CHUNK)
        idx = np.flatnonzero(arr[start:end] == eos)
        if seen + len(idx) > index:
            e = start + int(idx[index - seen])
            return prev_eos(arr, e, eos) + 1
        seen += len(idx)
        start = end
    raise SystemExit(f"документа с индексом {index} нет (всего {seen})")


def iter_docs(arr: np.ndarray, pos: int, eos: int, limit: int):
    """Документы подряд, начиная с содержащего токен pos."""
    start = prev_eos(arr, pos, eos) + 1
    n = len(arr)
    for _ in range(limit):
        if start >= n:
            return
        end = next_eos(arr, start, eos)
        if end < 0:
            yield start, n - 1
            return
        yield start, end
        start = end + 1


def decode_doc(ids: np.ndarray, tok) -> str:
    return tok.decode([int(x) for x in ids], skip_special_tokens=True)


def print_doc(tok, ids: np.ndarray, start: int, end: int, *,
              index: int | None = None, part: str | None = None,
              max_chars: int = 0) -> None:
    text = decode_doc(ids, tok)
    truncated = max_chars > 0 and len(text) > max_chars
    if truncated:
        text = text[:max_chars] + f"\n... [обрезано, всего {len(text)} символов]"
    head = "--- документ"
    if index is not None:
        head += f" #{index}"
    head += f" | токены [{start}, {end}] | длина {end - start + 1}"
    if part:
        head += f" | часть {part}"
    print(head + " ---")
    print(text)
    print()


def do_stats(arr: np.ndarray, eos: int, meta: dict) -> None:
    n = len(arr)
    total_docs = 0
    prev = -1
    lens: list[np.ndarray] = []
    start = 0
    while start < n:
        end = min(n, start + CHUNK)
        idx = np.flatnonzero(arr[start:end] == eos) + start
        if len(idx):
            d = np.diff(np.concatenate(([prev], idx)))
            lens.append(d)
            prev = int(idx[-1])
        total_docs += len(idx)
        start = end
    # последний хвост без EOS
    if n - 1 > prev:
        lens.append(np.asarray([n - 1 - prev]))
        total_docs += 1

    all_len = np.concatenate(lens) if lens else np.asarray([], dtype=np.int64)
    print(f"файл: {n} токенов, {n * 2 / 1e9:.2f} GB")
    print(f"документов: {total_docs}")
    if total_docs:
        print(
            "длина (токенов, включая EOS): "
            f"mean {all_len.mean():.1f}  median {np.median(all_len):.0f}  "
            f"p90 {np.percentile(all_len, 90):.0f}  "
            f"p99 {np.percentile(all_len, 99):.0f}  max {all_len.max()}"
        )
        print(f"итого токенов в документах: {int(all_len.sum())}")
    written = meta.get("written") or {}
    if written:
        print("источники:")
        for k, v in written.items():
            print(f"  {k}: {v / 1e9:.3f}B ({v / max(1, n) * 100:.1f}%)")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Показать документы из uint16-корпуса (EOS-разделитель).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("bin", nargs="?", default="data/ru/trainmix-math.bin",
                    help="путь к .bin")
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--eos", type=int, default=2, help="id разделителя </s>")
    ap.add_argument("--index", type=int, default=None,
                    help="номер документа с начала (0-based)")
    ap.add_argument("--at", type=int, default=None,
                    help="позиция токена; показать содержащий его документ")
    ap.add_argument("-n", "--docs", type=int, default=1,
                    help="сколько документов показать подряд")
    ap.add_argument("--random", action="store_true",
                    help="N случайных документов вместо подряд идущих")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--search", default=None,
                    help="подстрока для поиска (регистр не важен)")
    ap.add_argument("--scan-tokens", type=int, default=200_000_000,
                    help="сколько токенов просмотреть в режиме --search")
    ap.add_argument("--stats", action="store_true",
                    help="полная статистика по документам (долго)")
    ap.add_argument("--max-chars", type=int, default=0,
                    help="обрезать текст документа до N символов (0 = целиком)")
    args = ap.parse_args()

    bin_path = Path(args.bin)
    if not bin_path.is_file():
        raise SystemExit(f"нет файла: {bin_path}")

    meta = load_meta(bin_path)
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n = len(arr)

    if args.stats:
        do_stats(arr, args.eos, meta)
        return 0

    tok = load_tokenizer(args.tokenizer)

    if args.search is not None:
        needle = args.search.lower()
        start = args.at if args.at is not None else 0
        stop = min(n, start + args.scan_tokens)
        found = 0
        shown = 0
        for s, e in iter_docs(arr, start, args.eos, limit=10 ** 9):
            if e > stop:
                break
            text = decode_doc(arr[s:e + 1], tok)
            found += 1
            if needle in text.lower():
                print_doc(tok, arr[s:e + 1], s, e,
                          part=part_of_token(meta, s),
                          max_chars=args.max_chars)
                shown += 1
                if shown >= args.docs:
                    break
        print(f"просмотрено документов: {found}, найдено: {shown}")
        return 0 if shown else 1

    if args.random:
        rng = random.Random(args.seed)
        for _ in range(args.docs):
            pos = rng.randrange(0, n)
            s, e = next(iter_docs(arr, pos, args.eos, limit=1))
            print_doc(tok, arr[s:e + 1], s, e,
                      part=part_of_token(meta, s),
                      max_chars=args.max_chars)
        return 0

    if args.index is not None:
        start = doc_start_by_index(arr, args.index, args.eos)
        index = args.index
    else:
        pos = args.at if args.at is not None else 0
        start = prev_eos(arr, pos, args.eos) + 1
        index = None

    for i, (s, e) in enumerate(iter_docs(arr, start, args.eos, args.docs)):
        print_doc(tok, arr[s:e + 1], s, e,
                  index=None if index is None else index + i,
                  part=part_of_token(meta, s),
                  max_chars=args.max_chars)
    return 0


if __name__ == "__main__":
    sys.exit(main())
