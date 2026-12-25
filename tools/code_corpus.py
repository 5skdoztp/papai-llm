#!/usr/bin/env python3
"""Общие источники и утилиты для кодового корпуса и en-wiki.

Используется сборщиком токенизатора, полного корпуса и held-out eval.
Доли языков заданы в LANG_WEIGHTS (сырые веса из ТЗ: Python 10, TypeScript 10,
JavaScript 5, Go 10, Rust 10, Java 10, C++ 10, C# 6, Kotlin 4, SQL 3,
Shell 2, C 2; сумма 82 -> нормируются до 1).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

from moe_llm.data import normalize

RAW_CODE = Path("data/raw/code")

# Язык -> (источник, префикс, всего шардов, train-шардов, eval-шардов)
LANG_META = {
    "python": ("ruediste", "py", 22, 5, 1),
    "typescript": ("ruediste", "ts", 22, 5, 1),
    "javascript": ("ruediste", "js", 22, 3, 1),
    "go": ("ruediste", "go", 22, 4, 1),
    "rust": ("ruediste", "rs", 6, 5, 1),
    "java": ("ruediste", "java", 22, 5, 1),
    "cpp": ("ruediste", "cpp", 22, 4, 1),
    "csharp": ("ruediste", "cs", 22, 3, 1),
    "kotlin": ("hasankursun", "Kotlin", 107, 24, 2),
    "sql": ("ruediste", "sql", 13, 2, 1),
    "shell": ("ruediste", "sh", 7, 2, 1),
    "c": ("ruediste", "c", 22, 2, 1),
}

# Сырые доли из ТЗ; нормируем к 1, чтобы микс был 100%.
LANG_RAW_WEIGHTS = {
    "python": 10,
    "typescript": 10,
    "javascript": 5,
    "go": 10,
    "rust": 10,
    "java": 10,
    "cpp": 10,
    "csharp": 6,
    "kotlin": 4,
    "sql": 3,
    "shell": 2,
    "c": 2,
}

WIKI_TOTAL_SHARDS = 41
WIKI_TRAIN_SHARDS = 7
WIKI_EVAL_SHARDS = 2

# Целевые объёмы новых частей корпуса (токены новой токенизацией).
TARGET_RU_TOKENS = 11_000_000_000
TARGET_CODE_TOKENS = 5_000_000_000
TARGET_ENWIKI_TOKENS = 1_000_000_000


def lang_weights() -> dict[str, float]:
    total = sum(LANG_RAW_WEIGHTS.values())
    return {k: v / total for k, v in LANG_RAW_WEIGHTS.items()}


def _shard_index(path: Path) -> int:
    name = path.name
    if "train-" not in name:
        raise ValueError(path)
    return int(name.split("train-", 1)[1].split("-", 1)[0].split(".", 1)[0])


def code_files(lang: str, split: str = "train") -> list[Path]:
    source, prefix, total, n_train, n_eval = LANG_META[lang]
    root = RAW_CODE / ("ruediste" if source == "ruediste" else "hasankursun") / prefix
    files = sorted(root.rglob("*.parquet"))
    if split == "train":
        files = [p for p in files if _shard_index(p) < n_train]
    elif split == "eval":
        files = [p for p in files
                 if n_train <= _shard_index(p) < n_train + n_eval]
    else:
        raise ValueError(split)
    return files


def wiki_en_files(split: str = "train") -> list[Path]:
    root = RAW_CODE / "wiki_en"
    files = sorted(root.rglob("train-*.parquet"))
    if split == "train":
        return [p for p in files if _shard_index(p) < WIKI_TRAIN_SHARDS]
    if split == "eval":
        return [p for p in files
                if WIKI_TRAIN_SHARDS <= _shard_index(p)
                < WIKI_TRAIN_SHARDS + WIKI_EVAL_SHARDS]
    raise ValueError(split)


def code_column(lang: str) -> str:
    return "code" if lang != "kotlin" else "content"


def chunk_code(text: str, max_chars: int = 120_000) -> list[str]:
    """Разрезать длинный файл по строкам, не меняя пробелы/отступы/байты."""
    if not text or not text.strip():
        return []
    if len(text) <= max_chars:
        return [text]
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for line in text.splitlines(keepends=True):
        while len(line) > max_chars:
            if buf:
                out.append("".join(buf))
                buf, size = [], 0
            out.append(line[:max_chars])
            line = line[max_chars:]
        if buf and size + len(line) > max_chars:
            out.append("".join(buf))
            buf, size = [], 0
        buf.append(line)
        size += len(line)
    if buf:
        out.append("".join(buf))
    return out


def iter_code_file(path: Path, col: str, max_chars: int = 120_000) -> Iterator[str]:
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=[col], batch_size=512):
        for s in batch.column(0).to_pylist():
            if not s:
                continue
            yield from chunk_code(s, max_chars=max_chars)


def iter_code_lang(lang: str, split: str = "train", seed: int = 1234,
                   max_chars: int = 120_000) -> Iterator[str]:
    files = code_files(lang, split)
    random.Random(seed).shuffle(files)
    col = code_column(lang)
    for fp in files:
        yield from iter_code_file(fp, col, max_chars=max_chars)


def _chunk_text_normalized(text: str, max_chars: int = 120_000) -> list[str]:
    text = normalize(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for para in text.split("\n\n"):
        if not para:
            continue
        if len(para) > max_chars:
            if buf:
                out.append("\n\n".join(buf))
                buf, size = [], 0
            # режем длинный абзац по словам, сохраняя текст без потерь
            cur = ""
            for word in para.split(" "):
                if cur and len(cur) + 1 + len(word) > max_chars:
                    out.append(cur)
                    cur = word
                else:
                    cur = word if not cur else cur + " " + word
            if cur:
                out.append(cur)
            continue
        if buf and size + len(para) + 2 > max_chars:
            out.append("\n\n".join(buf))
            buf, size = [], 0
        buf.append(para)
        size += len(para) + 2
    if buf:
        out.append("\n\n".join(buf))
    return out


def iter_wiki_en(split: str = "train", seed: int = 1234,
                 max_chars: int = 120_000) -> Iterator[str]:
    files = wiki_en_files(split)
    random.Random(seed).shuffle(files)
    for fp in files:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(columns=["text"], batch_size=512):
            for s in batch.column(0).to_pylist():
                if not s:
                    continue
                yield from _chunk_text_normalized(s, max_chars=max_chars)


def iter_weighted_code(budget_chars: int, split: str = "train",
                       seed: int = 1234, stats: dict | None = None
                       ) -> Iterator[str]:
    """Интерливинг языков с квотами budget_chars * lang_weight."""
    weights = lang_weights()
    quotas = {lang: int(budget_chars * w) for lang, w in weights.items()}
    used = {lang: 0 for lang in weights}
    active = {
        lang: iter_code_lang(lang, split=split, seed=seed + i)
        for i, lang in enumerate(weights)
    }
    rng = random.Random(seed + 31)
    while active:
        lang = rng.choices(list(active), [weights[n] for n in active])[0]
        try:
            doc = next(active[lang])
        except StopIteration:
            del active[lang]
            continue
        used[lang] += len(doc)
        if stats is not None:
            stats[lang] = stats.get(lang, 0) + len(doc)
        yield doc
        if used[lang] >= quotas[lang]:
            del active[lang]
    if stats is not None:
        stats["_used"] = used
        stats["_quotas"] = quotas


def iter_enwiki_budget(budget_chars: int, split: str = "train",
                       seed: int = 1234, stats: dict | None = None
                       ) -> Iterator[str]:
    used = 0
    for doc in iter_wiki_en(split=split, seed=seed):
        yield doc
        used += len(doc)
        if stats is not None:
            stats["enwiki_chars"] = used
        if used >= budget_chars:
            break
