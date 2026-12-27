#!/usr/bin/env python3
"""Собрать новый 80B-корпус с исправлениями качества старого trainmix-code.

Формат результата: плоский поток uint16 LE, документы разделены EOS
(`</s>`, id 2), токенизатор `data/ru/bpe-64k-code.json`.

Итоговый файл пишется сразу в `data/corpus/trainmix-80b.bin`: каждому
source/part заранее выделен непересекающийся диапазон токенов, поэтому
не нужна вторая 160GB-копия; в конце небольшие зазоры (недобор до
EOS-границы) сжимаются in-place. Старые `trainmix-code.bin`,
`trainmix-math.bin`, токенизаторы и чекпоинты не изменяются.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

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
)
from code_corpus import (  # noqa: E402
    LANG_META,
    code_column,
    code_files,
    chunk_code,
)

RAW = Path("data/raw")
RAW2 = Path("/home/mirwide/moe-raw-v2")
FINAL_DEFAULT = Path("data/corpus/trainmix-80b.bin")
STATE_DEFAULT = RAW2 / "state_80b"
TOKENIZER_DEFAULT = "data/ru/bpe-64k-code.json"
HELDOUT_META = Path("data/ru/heldout_fw2.meta.json")
EOS = 2
TOTAL_TOKENS = 80_000_000_000
DOWNLOAD_TMP = Path("data/raw/tmp80b_fetch")
DOWNLOAD_SLOTS_DIR = RAW2 / "tmp_fetch_slots"
DOWNLOAD_MIN_FREE_GB = 12.0
DOWNLOAD_SLOTS = 14
FWP_SNAPSHOT = RAW2 / "finepdfs_edu/data"
HPLT_DIR = RAW2 / "hplt_ru"
RU_NEWS = RAW2 / "ru_news/ru_news.jsonl.zst"
WIKISOURCE_DIR = RAW2 / "wikisource_ru/20231201.ru"
WIKI_EN_EXTRA = RAW2 / "wiki_en/20231101.en"

# Цели в токенах; сумма ровно 80B. Все источники имеют запас по ёмкости
# относительно отфильтрованного выхода (см. отчёт/оценки в state/meta).
TARGETS: dict[str, int] = {
    "fw2": 21_500_000_000,
    "taiga_proza": 3_500_000_000,
    "librusec": 2_970_000_000,
    "taiga_news": 360_000_000,
    "wiki": 1_200_000_000,
    "habr": 450_000_000,
    "ru_news": 1_200_000_000,
    "wikisource": 650_000_000,
    "edutexts": 135_000_000,
    "finepdfs_ru": 8_630_000_000,
    "hplt_ru": 5_440_000_000,
    "finepdfs_en": 25_800_000_000,
    "wiki_en": 4_900_000_000,
    "python": 500_000_000,
    "typescript": 125_000_000,
    "javascript": 150_000_000,
    "go": 350_000_000,
    "rust": 480_000_000,
    "java": 560_000_000,
    "cpp": 410_000_000,
    "csharp": 160_000_000,
    "kotlin": 240_000_000,
    "shell": 130_000_000,
    "c": 160_000_000,
}
PARTS: dict[str, int] = {
    "fw2": 12, "taiga_proza": 8, "librusec": 7, "taiga_news": 4,
    "wiki": 4, "habr": 4, "ru_news": 1, "wikisource": 4,
    "edutexts": 1, "finepdfs_ru": 6, "hplt_ru": 8, "finepdfs_en": 6,
    "wiki_en": 8, "python": 5, "typescript": 5, "javascript": 3,
    "go": 4, "rust": 5, "java": 5, "cpp": 4, "csharp": 3,
    "kotlin": 4, "shell": 2, "c": 2,
}
# Примечание: первичная сборка 27.12.2026 упёрлась в фактическую
# ёмкость librusec (~2.988B токенов после фильтров) и дала 79.187B;
# остаток 812.5M добирался из неиспользованных файлов FinePDFs RU
# (tools/topup_80b.py). Ниже — исправленная рецептура на 80B.
assert sum(TARGETS.values()) == TOTAL_TOKENS
RU_SOURCES = (
    "fw2", "taiga_proza", "librusec", "taiga_news", "wiki", "habr",
    "ru_news", "wikisource", "edutexts", "finepdfs_ru", "hplt_ru",
)
EN_SOURCES = ("finepdfs_en", "wiki_en")
GROUPS = {
    **{k: "ru" for k in RU_SOURCES},
    **{k: "en" for k in EN_SOURCES},
    **{lang: "code" for lang in LANG_META if lang != "sql"},
}
CODE_LANGS = [l for l in LANG_META if l != "sql"]
SOURCE_ORDER = list(RU_SOURCES) + list(EN_SOURCES) + CODE_LANGS
assert set(SOURCE_ORDER) == set(TARGETS)

# ------------------------- фильтры качества -------------------------
CYR_RE = re.compile(r"[а-яёА-ЯЁ]")
LAT_RE = re.compile(r"[A-Za-z]")
UP_RE = re.compile(r"[A-ZА-ЯЁ]")
UKR_RE = re.compile(r"[іїєґІЇЄҐ]")
RUSP_RE = re.compile(r"[ыэъёЫЭЪЁ]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
WORD_EN_RE = re.compile(r"[a-z]+")

STRONG_BOILER = [re.compile(x, re.I) for x in [
    r"на данном сайте используются файлы cookie",
    r"продолжая использовать (этот|данный) сайт",
    r"показать комментарии", r"смотреть комментарии",
    r"copy and paste the embed code",
    r"your browser (does not support|is not supported)",
    r"enable javascript to", r"необходимо включить javascript",
    r"установите (flash|javascript)",
    r"проголосовало пользователей", r"подписаться на рассылку",
    r"перенаправлено с «", r"список однофамильцев, являющихся тёзками",
    r"\|\s*править\s*\|", r"войти на сайт",
]]
WEB_BOILER = STRONG_BOILER + [re.compile(x, re.I) for x in [
    r"вы можете (найти|прочитать|скачать).{0,80}(здесь|по ссылке)",
    r"все права защищены", r"при использовании материалов",
    r"читайте также", r"реклама на сайте",
]]
EN_BOILER = [re.compile(x, re.I) for x in [
    r"all rights reserved", r"terms and conditions", r"privacy policy",
    r"cookie policy", r"enable javascript to",
    r"your browser does not support", r"sign up for our newsletter",
    r"subscribe to our newsletter",
]]
STOP_EN = set(
    "the and of to in is for that with on as by this are be from or an at "
    "not which it was can has have their they we you will these such using "
    "used more than other into may also between both its our if but".split()
)
GEN_RE = re.compile(
    r"(auto-generated|autogenerated|generated by (the )?[\w .-]{0,30}"
    r"(tool|compiler|program)|code generated|do not edit|this file (is|was) "
    r"generated|@generated|generated file|automatically generated|"
    r"machine generated|сгенерировано автоматически)", re.I)
HEX_SEQ_RE = re.compile(r"(?:0x[0-9a-fA-F]{1,2}\s*,\s*){6,}|(?:\\x[0-9a-fA-F]{2}){6,}")
HEX_RE = re.compile(r"\b0x[0-9a-fA-F]{1,2}\b")


def _filter_ru(s: str | None, *, min_chars: int, min_cyr_frac: float = 0.08,
               min_cyr_abs: int = 60, min_alpha: float = 0.40,
               cyr_letter_min: float = 0.40, max_url_frac: float = 0.15,
               max_url_count: int | None = None, boiler: list | None = None,
               check_dup: bool = True, dup_thresh: float = 0.40,
               check_menu: bool = False, check_unique: bool = False,
               unique_min: float = 0.18, top_word_max: float = 0.15,
               upper_max: float = 0.55, ukr_check: bool = True) -> str | None:
    if not s:
        return None
    s = normalize(s)
    n = len(s)
    if n < min_chars:
        return None
    if s.count("\ufffd") > max(2, 0.0005 * n):
        return None
    if len(CTRL_RE.findall(s)) > max(2, 0.0005 * n):
        return None
    cyr = len(CYR_RE.findall(s))
    if cyr < max(min_cyr_abs, min_cyr_frac * n):
        return None
    lat = len(LAT_RE.findall(s))
    letters = cyr + lat
    if letters < min_alpha * n:
        return None
    if letters and cyr / letters < cyr_letter_min:
        return None
    if ukr_check:
        u = len(UKR_RE.findall(s))
        if u > 0.004 * max(1, cyr) and len(RUSP_RE.findall(s)) < 0.002 * max(1, cyr):
            return None
    low = s.lower()
    if boiler:
        for r in boiler:
            if r.search(low):
                return None
    urls = URL_RE.findall(s)
    if urls:
        if sum(len(u) for u in urls) > max_url_frac * n:
            return None
        if max_url_count is not None and len(urls) > max_url_count \
                and len(urls) > 0.0015 * n:
            return None
    if len(EMAIL_RE.findall(s)) > max(2, 0.002 * n):
        return None
    lines = [x.strip() for x in s.split("\n") if x.strip()]
    if check_dup and len(lines) >= 6:
        seen: dict[str, int] = {}
        for ln in lines:
            if len(ln) >= 16:
                seen[ln] = seen.get(ln, 0) + 1
        rep = sum((c - 1) * len(ln) for ln, c in seen.items() if c > 1)
        if rep > dup_thresh * n:
            return None
    if check_menu and len(lines) >= 15:
        short = sum(1 for ln in lines if len(ln) < 40)
        if short / len(lines) > 0.65:
            return None
    if letters > 200:
        up = len(UP_RE.findall(s))
        if up / letters > upper_max:
            return None
    if check_unique:
        sample = s if n <= 20000 else s[:10000] + " " + s[n // 2:n // 2 + 10000]
        words = WORD_RE.findall(sample.lower())
        if len(words) >= 80:
            if len(set(words)) / len(words) < unique_min:
                return None
            if Counter(words).most_common(1)[0][1] / len(words) > top_word_max:
                return None
    return s


def filter_fw2(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=800, min_cyr_frac=0.10, min_cyr_abs=80, min_alpha=0.50,
        cyr_letter_min=0.50, max_url_frac=0.12, max_url_count=30,
        boiler=WEB_BOILER, check_dup=True, dup_thresh=0.35,
        check_menu=True, check_unique=True, unique_min=0.22,
        top_word_max=0.15)


def filter_taiga_book(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=500, min_cyr_frac=0.08, min_cyr_abs=60, min_alpha=0.40,
        cyr_letter_min=0.40, max_url_frac=0.08, max_url_count=10,
        boiler=WEB_BOILER, check_dup=True, dup_thresh=0.40,
        check_menu=False, check_unique=True, unique_min=0.16,
        top_word_max=0.12)


def filter_news(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=180, min_cyr_frac=0.06, min_cyr_abs=40, min_alpha=0.35,
        cyr_letter_min=0.35, max_url_frac=0.15, max_url_count=40,
        boiler=STRONG_BOILER, check_dup=True, dup_thresh=0.50,
        check_menu=False, check_unique=False, upper_max=0.60)


def filter_wiki(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=250, min_cyr_frac=0.06, min_cyr_abs=40, min_alpha=0.35,
        cyr_letter_min=0.40, max_url_frac=0.20, max_url_count=100,
        boiler=STRONG_BOILER, check_dup=True, dup_thresh=0.50,
        check_menu=False, check_unique=False)


def filter_habr(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=300, min_cyr_frac=0.04, min_cyr_abs=40, min_alpha=0.30,
        cyr_letter_min=0.15, max_url_frac=0.15, max_url_count=100,
        boiler=STRONG_BOILER, check_dup=True, dup_thresh=0.50,
        check_menu=False, check_unique=False, ukr_check=False)


def filter_wikisource(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=250, min_cyr_frac=0.06, min_cyr_abs=40, min_alpha=0.40,
        cyr_letter_min=0.45, max_url_frac=0.15, max_url_count=30,
        boiler=STRONG_BOILER, check_dup=True, dup_thresh=0.50,
        check_menu=False, check_unique=False)


def filter_edutext(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=300, min_cyr_frac=0.06, min_cyr_abs=40, min_alpha=0.35,
        cyr_letter_min=0.40, max_url_frac=0.20, max_url_count=100,
        boiler=STRONG_BOILER, check_dup=True, dup_thresh=0.50,
        check_menu=False, check_unique=False)


def filter_librusec(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=240, min_cyr_frac=0.06, min_cyr_abs=40, min_alpha=0.35,
        cyr_letter_min=0.35, max_url_frac=0.15, max_url_count=50,
        boiler=None, check_dup=True, dup_thresh=0.50,
        check_menu=False, check_unique=False, ukr_check=False)


def filter_finepdfs_ru(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=600, min_cyr_frac=0.10, min_cyr_abs=80, min_alpha=0.35,
        cyr_letter_min=0.45, max_url_frac=0.20, max_url_count=None,
        boiler=STRONG_BOILER, check_dup=True, dup_thresh=0.50,
        check_menu=False, check_unique=False)


def filter_finepdfs_en(s: str | None) -> str | None:
    if not s:
        return None
    s = normalize(s)
    n = len(s)
    if n < 600:
        return None
    if s.count("\ufffd") > max(2, 0.0005 * n):
        return None
    if len(CTRL_RE.findall(s)) > max(2, 0.0005 * n):
        return None
    low = s.lower()
    for r in EN_BOILER:
        if r.search(low):
            return None
    urls = URL_RE.findall(s)
    if urls and sum(len(u) for u in urls) > 0.20 * n:
        return None
    if len(EMAIL_RE.findall(s)) > max(5, 0.002 * n):
        return None
    lines = [x.strip() for x in s.split("\n") if x.strip()]
    if len(lines) >= 8:
        seen: dict[str, int] = {}
        for ln in lines:
            if len(ln) >= 16:
                seen[ln] = seen.get(ln, 0) + 1
        rep = sum((c - 1) * len(ln) for ln, c in seen.items() if c > 1)
        if rep > 0.50 * n:
            return None
    lat = len(LAT_RE.findall(s))
    cyr = len(CYR_RE.findall(s))
    letters = lat + cyr
    if letters < 0.35 * n:
        return None
    if lat < max(60, 0.08 * n) or letters and lat / letters < 0.85:
        return None
    if cyr > 0.25 * max(1, lat):
        return None
    words = WORD_EN_RE.findall(low)
    if len(words) >= 40:
        sw = [w for w in words if w in STOP_EN]
        if len(sw) / len(words) < 0.06 or len(set(sw)) < 4:
            return None
    if letters > 200:
        if len(UP_RE.findall(s)) / letters > 0.50:
            return None
    return s


def filter_enwiki(s: str | None) -> str | None:
    if not s:
        return None
    s = normalize(s)
    if len(s) < 200:
        return None
    if s.count("\ufffd") > max(2, 0.0005 * len(s)):
        return None
    return s


def filter_code(s: str | None, lang: str) -> str | None:
    if not s:
        return None
    n = len(s)
    minc = 500 if lang in ("typescript", "javascript", "shell") else 300
    if n < minc:
        return None
    if lang in ("typescript", "javascript") and n > 120_000:
        return None
    if n > 400_000:
        return None
    if s.count("\ufffd") > max(2, 0.001 * n):
        return None
    if len(CTRL_RE.findall(s)) > max(4, 0.001 * n):
        return None
    head = s[:16384]
    if GEN_RE.search(head):
        return None
    hs = head.lstrip().lower()
    if hs.startswith(("<?xml", "<!doctype", "<html", "<svg", "<ts",
                      "<trans-unit")):
        return None
    if lang in ("typescript", "javascript"):
        low_head = hs
        if "<ts language=" in low_head or "<trans-unit" in low_head \
                or '"featurecollection"' in low_head \
                or '"type":"featurecollection"' in low_head:
            return None
    if HEX_SEQ_RE.search(s):
        return None
    lines = s.splitlines()
    nonempty = [ln.strip() for ln in lines if ln.strip()]
    if len(nonempty) < 4:
        return None
    if sum(len(ln) for ln in nonempty if len(ln) > 1000) > 0.4 * n:
        return None
    if n / max(1, len(nonempty)) > 300:
        return None
    if len(nonempty) >= 10:
        c = Counter(nonempty)
        dup = sum((v - 1) * len(k) for k, v in c.items() if v > 1)
        if dup > 0.45 * n:
            return None
    if len(lines) >= 10 and len(HEX_RE.findall(s)) > max(50, 2 * len(lines)):
        return None
    code_lines = [ln for ln in nonempty if not ln.startswith(
        ("#", "//", "/*", "*", "*/", "--", ";", "<!--", '"""', "'''"))]
    if len(code_lines) < 4:
        return None
    commas = s.count(",")
    digits = len(re.findall(r"\d", s))
    if commas > 0.12 * n and digits > 0.10 * n:
        return None
    if lang in ("typescript", "javascript"):
        impexp = sum(1 for ln in nonempty if re.match(
            r"^(import\b|export\b|require\s*\(|module\.exports|"
            r"const\s+\w+\s*=\s*require\()", ln))
        if impexp / max(1, len(nonempty)) > 0.70 and len(nonempty) < 1000:
            return None
        barrel = sum(1 for ln in code_lines if re.match(
            r"^export\s+(\*|\{.*\})\s+from\b", ln))
        if barrel / max(1, len(code_lines)) > 0.60:
            return None
    if lang == "shell":
        if len(nonempty) < 6:
            return None
        if not re.search(r"\b(if|for|while|case|function)\b|do\b|then\b", s) \
                and len(nonempty) < 12:
            return None
    return s


def chunk_text(text: str, max_chars: int) -> Iterator[str]:
    """Резать длинный текст по абзацам/предложениям."""
    text = normalize(text)
    if not text:
        return
    if len(text) <= max_chars:
        yield text
        return
    sent_re = re.compile(r"(?<=[.!?…])\s+")

    def split_long(p: str) -> Iterator[str]:
        if len(p) <= max_chars:
            yield p
            return
        buf = ""
        for sent in sent_re.split(p):
            if not sent:
                continue
            if len(buf) + len(sent) + 1 > max_chars and buf:
                yield buf
                buf = ""
            if len(sent) > max_chars:
                for word in sent.split():
                    if len(buf) + len(word) + 1 > max_chars and buf:
                        yield buf
                        buf = ""
                    buf = (buf + " " + word).strip() if buf else word
            else:
                buf = (buf + " " + sent).strip() if buf else sent
        if buf:
            yield buf

    buf = []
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


# ------------------------- HPLT и чтение сырых файлов -------------------------
def filter_hplt(s: str | None) -> str | None:
    return _filter_ru(
        s, min_chars=400, min_cyr_frac=0.08, min_cyr_abs=60, min_alpha=0.40,
        cyr_letter_min=0.40, max_url_frac=0.15, max_url_count=None,
        boiler=WEB_BOILER, check_dup=True, dup_thresh=0.40,
        check_menu=True, check_unique=True, unique_min=0.15,
        top_word_max=0.18)


def _flatten_sections(obj, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for x in obj:
            _flatten_sections(x, out)
    elif isinstance(obj, dict):
        for x in obj.values():
            _flatten_sections(x, out)


def _iter_zstd_lines(path: Path) -> Iterator[str]:
    proc = subprocess.Popen(
        ["zstd", "-dc", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace",
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            yield line
    finally:
        try:
            proc.kill()
        except Exception:
            pass


def _iter_arrow_col(path: Path, col: str) -> Iterator[str]:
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


def _avg_score(v) -> float:
    if not v:
        return 0.0
    try:
        return float(sum(v) / len(v))
    except Exception:
        try:
            return float(sum(float(x or 0) for x in v) / len(v))
        except Exception:
            return 0.0


def iter_raw(source: str, fref: dict, local_path: Path,
             fw2_qmin: float = 0.15) -> Iterator:
    """Вернуть сырые элементы файла в детерминированном порядке.

    Простые текстовые источники отдают str/None; FineWeb2 — (text, score);
    FinePDFs/HPLT — (text, meta_ok). Для кодовых языков отдаётся str.
    """
    if source == "fw2":
        pf = pq.ParquetFile(local_path)
        for batch in pf.iter_batches(
                batch_size=512, columns=["text", "quality_score"]):
            d = batch.to_pydict()
            for s, q in zip(d["text"], d["quality_score"]):
                yield (s, q)
    elif source in ("taiga_proza", "taiga_news", "wiki", "habr",
                    "wikisource", "edutexts", "wiki_en"):
        col = fref.get("col") or "text"
        if source in ("wiki", "habr"):
            yield from _iter_arrow_col(local_path, col)
        else:
            pf = pq.ParquetFile(local_path)
            for batch in pf.iter_batches(batch_size=256, columns=[col]):
                for s in batch.column(0).to_pylist():
                    yield s
    elif source == "librusec":
        for line in _iter_zstd_lines(local_path):
            try:
                d = json.loads(line)
            except Exception:
                yield None
                continue
            if d.get("lang") != "ru":
                yield None
                continue
            src_lang = (d.get("src_lang") or "").strip()
            if src_lang not in ("", "ru"):
                yield None
                continue
            if (d.get("translator") or "").strip():
                yield None
                continue
            parts: list[str] = []
            _flatten_sections(d.get("sections") or [], parts)
            yield "\n\n".join(parts) if parts else None
    elif source == "ru_news":
        for line in _iter_zstd_lines(local_path):
            try:
                d = json.loads(line)
            except Exception:
                yield None
                continue
            title = d.get("title") or ""
            text = d.get("text") or ""
            yield (title + "\n\n" + text).strip() if (title or text) else None
    elif source in ("finepdfs_ru", "finepdfs_en"):
        want = "rus_Cyrl" if source == "finepdfs_ru" else "eng_Latn"
        pf = pq.ParquetFile(local_path)
        cols = ["text", "full_doc_lid", "full_doc_lid_score",
                "page_average_lid_score", "minhash_cluster_size",
                "duplicate_count", "fw_edu_scores"]
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            d = batch.to_pydict()
            for i in range(len(d["text"])):
                lid = d["full_doc_lid"][i]
                lid_sc = d["full_doc_lid_score"][i] or 0.0
                pg_sc = d["page_average_lid_score"][i] or 0.0
                mh = d["minhash_cluster_size"][i]
                dup = d["duplicate_count"][i]
                avg = _avg_score(d["fw_edu_scores"][i])
                ok = (
                    lid == want and lid_sc >= 0.8 and pg_sc >= 0.7
                    and (mh is None or mh <= 10)
                    and (dup is None or dup <= 5)
                    and avg >= 1.2)
                yield (d["text"][i], ok)
    elif source == "hplt_ru":
        pf = pq.ParquetFile(local_path)
        cols = ["text", "doc_scores", "lang", "filter"]
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            d = batch.to_pydict()
            for i in range(len(d["text"])):
                lng = d["lang"][i]
                flt = d["filter"][i]
                avg = _avg_score(d["doc_scores"][i])
                ok = (
                    flt == "keep" and bool(lng) and "rus_Cyrl" in lng
                    and avg >= 6.0)
                yield (d["text"][i], ok)
    elif source in CODE_LANGS:
        col = fref.get("col") or code_column(source)
        pf = pq.ParquetFile(local_path)
        for batch in pf.iter_batches(batch_size=256, columns=[col]):
            for s in batch.column(0).to_pylist():
                yield s
    else:
        raise ValueError(f"неизвестный источник {source}")


# ------------------------- списки файлов и layout -------------------------
def _fref(name: str, path: Path | None, url: str | None,
          size: int, col: str | None = None) -> dict:
    key = str(path) if path is not None else str(url)
    return {"name": name, "path": str(path) if path is not None else None,
            "url": url, "size": int(max(1, size)), "col": col, "key": key}


def _local_or_remote(name: str, local: Path, url: str, guess: int,
                     col: str | None = None) -> dict:
    if local.is_file() and local.stat().st_size > 0:
        return _fref(name, local, None, local.stat().st_size, col)
    return _fref(name, None, url, guess, col)


def _list_fw2() -> list[dict]:
    heldout = set()
    if HELDOUT_META.is_file():
        heldout = set(json.loads(HELDOUT_META.read_text()).get("files", []))
    out = []
    for p in sorted(FW2_SNAPSHOT.glob("*.parquet")):
        if p.name in heldout:
            continue
        out.append(_fref(p.name, p, None, p.stat().st_size))
    return out


def _list_taiga_proza() -> list[dict]:
    by_idx: dict[int, Path] = {}
    for d in (RAW / "taiga", RAW2 / "taiga_proza"):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("train-*.parquet")):
            m = re.match(r"train-(\d+)-of-", p.name)
            if not m:
                continue
            idx = int(m.group(1))
            # локальный 0-й шард не хуже нового; дубликаты не берём
            if idx not in by_idx:
                by_idx[idx] = p
    return [_fref(p.name, p, None, p.stat().st_size)
            for _, p in sorted(by_idx.items())]


def _list_librusec() -> list[dict]:
    return [_fref(p.name, p, None, p.stat().st_size)
            for p in sorted((RAW / "librusec").glob("*.jsonl.zst"))
            if re.fullmatch(r"\d{6}-\d{6}\.jsonl\.zst", p.name)]


def _list_taiga_news() -> list[dict]:
    out = []
    for p in sorted((RAW / "taiga").glob("*.parquet")):
        if p.name.startswith(("train-", "proza_", "rest_")):
            continue
        out.append(_fref(p.name, p, None, p.stat().st_size))
    return out


def _list_arrow_parquet(d: Path, col: str) -> list[dict]:
    out = []
    for p in sorted(d.rglob("*.arrow")):
        if p.name.startswith("cache-"):
            continue
        out.append(_fref(p.name, p, None, p.stat().st_size, col))
    return out


def _list_wikisource() -> list[dict]:
    return [_fref(p.name, p, None, p.stat().st_size)
            for p in sorted(WIKISOURCE_DIR.glob("*.parquet"))]


def _list_edutexts() -> list[dict]:
    out = []
    for name, col in (("documents.parquet", "document_text"),
                      ("presentations.parquet", "slide_text")):
        p = RAW2 / "edutexts" / name
        if p.is_file():
            out.append(_fref(name, p, None, p.stat().st_size, col))
    return out


def _list_finepdfs(lang: str, n_files: int, guess: int) -> list[dict]:
    out = []
    for i in range(n_files):
        name = f"000_{i:05d}.parquet"
        local = FWP_SNAPSHOT / lang / "train" / name
        url = ("https://huggingface.co/datasets/HuggingFaceFW/"
               f"finepdfs-edu/resolve/main/data/{lang}/train/{name}")
        out.append(_local_or_remote(name, local, url, guess))
    return out


def _list_hplt(configs: tuple[tuple[str, int], ...] = (
        ("rus_Cyrl_1", 156), ("rus_Cyrl_2", 423))) -> list[dict]:
    out = []
    for cfg, n_files in configs:
        for i in range(n_files):
            name = f"train-{i:05d}-of-{n_files:05d}.parquet"
            local = HPLT_DIR / cfg / name
            url = ("https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned/"
                   f"resolve/main/{cfg}/{name}")
            out.append(_local_or_remote(name, local, url, 225_000_000))
    return out


def _wiki_en_parquet_files() -> list[tuple[int, Path]]:
    by_idx: dict[int, Path] = {}
    roots = [RAW / "code/wiki_en/20231101.en", WIKI_EN_EXTRA]
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.glob("train-*.parquet")):
            m = re.match(r"train-(\d+)-of-", p.name)
            if not m:
                continue
            idx = int(m.group(1))
            if idx in (7, 8):  # held-out eval, никогда не используем
                continue
            if idx not in by_idx:
                by_idx[idx] = p
    return sorted(by_idx.items())


def _list_wiki_en() -> list[dict]:
    return [_fref(p.name, p, None, p.stat().st_size, "text")
            for idx, p in _wiki_en_parquet_files()]


def _list_code(lang: str) -> list[dict]:
    col = code_column(lang)
    return [_fref(p.name, p, None, p.stat().st_size, col)
            for p in code_files(lang, "train")]


def build_source_files(limit_files: int = 0) -> dict[str, list[dict]]:
    specs = {
        "fw2": _list_fw2(),
        "taiga_proza": _list_taiga_proza(),
        "librusec": _list_librusec(),
        "taiga_news": _list_taiga_news(),
        "wiki": _list_arrow_parquet(WIKI_DIR, "text"),
        "habr": _list_arrow_parquet(HABR_DIR, "text_markdown"),
        "ru_news": [_fref("ru_news.jsonl.zst", RU_NEWS, None,
                          RU_NEWS.stat().st_size)],
        "wikisource": _list_wikisource(),
        "edutexts": _list_edutexts(),
        "finepdfs_ru": _list_finepdfs("rus_Cyrl", 28, 1_500_000_000),
        "hplt_ru": _list_hplt(),
        "finepdfs_en": _list_finepdfs("eng_Latn", 32, 3_100_000_000),
        "wiki_en": _list_wiki_en(),
    }
    for lang in CODE_LANGS:
        specs[lang] = _list_code(lang)
    if limit_files > 0:
        for name in specs:
            specs[name] = specs[name][:limit_files]
    return specs


def _partition_files(files: list[dict], nparts: int) -> list[list[dict]]:
    """LPT-балансировка по размеру файлов (учитывает разные размеры шардов)."""
    parts: list[list[dict]] = [[] for _ in range(nparts)]
    weights = [0 for _ in range(nparts)]
    for f in sorted(files, key=lambda x: (-x["size"], x["key"])):
        j = min(range(nparts), key=lambda k: (weights[k], len(parts[k]), k))
        parts[j].append(f)
        weights[j] += f["size"]
    for p in parts:
        p.sort(key=lambda x: x["key"])
    return parts


def _split_proportional(target: int, weights: list[int]) -> list[int]:
    total = sum(weights)
    if total <= 0:
        return [0 for _ in weights]
    raw = [target * w / total for w in weights]
    q = [int(math.floor(x)) for x in raw]
    rem = target - sum(q)
    order = sorted(range(len(weights)), key=lambda i: (-(raw[i] - q[i]), i))
    for i in order[:rem]:
        q[i] += 1
    return q


def make_layout(files_by_source: dict[str, list[dict]],
                scale: float = 1.0, fw2_qmin: float = 0.15,
                seed: int = 1234) -> dict:
    if scale == 1.0:
        targets = dict(TARGETS)
    else:
        targets = {k: max(1, int(round(v * scale)))
                   for k, v in TARGETS.items()}
    tasks = []
    offset = 0
    for source in SOURCE_ORDER:
        files = files_by_source.get(source, [])
        if not files:
            continue
        nparts = min(PARTS[source], max(1, len(files)))
        parts = _partition_files(files, nparts)
        weights = [sum(f["size"] for f in p) for p in parts]
        quotas = _split_proportional(int(targets[source]), weights)
        for i, (pfiles, quota) in enumerate(zip(parts, quotas)):
            if quota <= 0 or not pfiles:
                continue
            tasks.append({
                "source": source,
                "group": GROUPS[source],
                "part": i,
                "nparts": nparts,
                "range_start": offset,
                "quota": int(quota),
                "files": pfiles,
                "weights": weights,
            })
            offset += int(quota)
    meta = {
        "version": 1,
        "total_tokens": offset,
        "scale": scale,
        "targets": targets,
        "targets_full": TARGETS,
        "parts": PARTS,
        "groups": GROUPS,
        "source_order": SOURCE_ORDER,
        "tokenizer": TOKENIZER_DEFAULT,
        "fw2_qmin": float(fw2_qmin),
        "seed": int(seed),
        "assigned_target_tokens": offset,
        "unassigned_tokens": int(sum(targets.values()) - offset),
        "tasks": tasks,
    }
    return meta


# ------------------------- состояние, загрузка, фильтры -------------------------
def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, default: dict | None = None) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {} if default is None else default


def _valid_parquet(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 16:
            return False
        with open(path, "rb") as f:
            head = f.read(4)
            f.seek(path.stat().st_size - 4)
            tail = f.read(4)
        return head == b"PAR1" and tail == b"PAR1"
    except Exception:
        return False


def _free_gb(path: Path) -> float:
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize / 1e9
    except Exception:
        return 0.0


def _acquire_slot() -> object:
    DOWNLOAD_SLOTS_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(DOWNLOAD_SLOTS):
            fh = open(DOWNLOAD_SLOTS_DIR / f"slot{i}.lock", "a+")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fh
            except BlockingIOError:
                fh.close()
        time.sleep(1.5)


def _release_slot(fh) -> None:
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def _download_file(source: str, fref: dict) -> Path:
    dest = DOWNLOAD_TMP / source / fref["name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _valid_parquet(dest):
        return dest
    url = fref["url"]
    if not url:
        raise FileNotFoundError(f"нет локального файла {fref.get('path')}")
    part = dest.with_suffix(dest.suffix + ".part")
    # Ждём место до захвата слота, чтобы не блокировать другие загрузки.
    for _ in range(360):
        if _free_gb(DOWNLOAD_TMP) >= DOWNLOAD_MIN_FREE_GB:
            break
        time.sleep(5)
    fh = _acquire_slot()
    try:
        for attempt in range(1, 41):
            while _free_gb(DOWNLOAD_TMP) < DOWNLOAD_MIN_FREE_GB:
                _release_slot(fh)
                time.sleep(5)
                fh = _acquire_slot()
            cmd = [
                "curl", "-L", "--fail", "--silent", "--show-error",
                "--connect-timeout", "20", "--speed-limit", "150000",
                "--speed-time", "25", "-C", "-", "-o", str(part), url,
            ]
            rc = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE).returncode
            if _valid_parquet(part):
                os.replace(part, dest)
                return dest
            time.sleep(min(15, 1 + attempt))
        raise RuntimeError(f"не скачан {url} "
                           f"(part={part.stat().st_size if part.exists() else 0})")
    finally:
        _release_slot(fh)


def _get_input(source: str, fref: dict) -> tuple[Path, bool]:
    """Вернуть (локальный путь, временный_ли)."""
    if fref.get("path"):
        p = Path(fref["path"])
        if p.is_file():
            return p, False
    p = _download_file(source, fref)
    return p, True


def prepare_chunks(source: str, raw, fw2_qmin: float) -> list[str]:
    if raw is None:
        return []
    if source == "fw2":
        if not isinstance(raw, tuple):
            return []
        s, q = raw
        if not s or q is None or q < fw2_qmin:
            return []
        fs = filter_fw2(s)
        return list(chunk_text(fs, 120_000)) if fs else []
    if source in ("finepdfs_ru", "finepdfs_en", "hplt_ru"):
        if not isinstance(raw, tuple):
            return []
        s, ok = raw
        if not ok or not s:
            return []
        if source == "finepdfs_ru":
            fs = filter_finepdfs_ru(s)
        elif source == "finepdfs_en":
            fs = filter_finepdfs_en(s)
        else:
            fs = filter_hplt(s)
        return list(chunk_text(fs, 120_000)) if fs else []
    if source == "taiga_proza":
        fs = filter_taiga_book(raw)
        return list(chunk_text(fs, 60_000)) if fs else []
    if source == "librusec":
        fs = filter_librusec(raw)
        return list(chunk_text(fs, 60_000)) if fs else []
    if source in ("taiga_news", "ru_news"):
        fs = filter_news(raw)
        return list(chunk_text(fs, 60_000)) if fs else []
    if source == "wiki":
        fs = filter_wiki(raw)
        return list(chunk_text(fs, 120_000)) if fs else []
    if source == "habr":
        fs = filter_habr(raw)
        return list(chunk_text(fs, 120_000)) if fs else []
    if source == "wikisource":
        fs = filter_wikisource(raw)
        return list(chunk_text(fs, 120_000)) if fs else []
    if source == "edutexts":
        fs = filter_edutext(raw)
        return list(chunk_text(fs, 120_000)) if fs else []
    if source == "wiki_en":
        fs = filter_enwiki(raw)
        return list(chunk_text(fs, 120_000)) if fs else []
    if source in CODE_LANGS:
        if not isinstance(raw, str):
            return []
        fs = filter_code(raw, source)
        return chunk_code(fs, 120_000) if fs else []
    raise ValueError(f"нет фильтра для {source}")


_WORKER: dict = {}


def _worker_init(tokenizer_path: str, final_path: str, state_dir: str,
                 download_slots: int, min_free_gb: float) -> None:
    global DOWNLOAD_SLOTS, DOWNLOAD_MIN_FREE_GB
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
    except Exception:
        pass
    DOWNLOAD_SLOTS = max(1, int(download_slots))
    DOWNLOAD_MIN_FREE_GB = float(min_free_gb)
    tok = load_corpus_tokenizer(tokenizer_path)
    _WORKER.clear()
    _WORKER.update({
        "tok": tok,
        "final_path": final_path,
        "state_dir": Path(state_dir),
    })


def run_part(task: dict) -> dict:
    tok = _WORKER["tok"]
    final_path = Path(_WORKER["final_path"])
    state_dir = Path(_WORKER["state_dir"])
    source = task["source"]
    part = int(task["part"])
    quota = int(task["quota"])
    range_start = int(task["range_start"])
    batch_size = int(task.get("batch", 256))
    fw2_qmin = float(task.get("fw2_qmin", 0.15))
    state_path = state_dir / f"{source}.part{part:02d}.state.json"
    state = load_json(state_path)
    tokens = int(state.get("tokens", 0))
    docs = int(state.get("docs", 0))
    files_done = set(state.get("files_done", []))
    if (state.get("finished") and tokens <= quota
            and int(state.get("quota", quota)) == quota):
        return {"source": source, "part": part, "tokens": tokens,
                "docs": docs, "quota": quota, "finished": True,
                "short": tokens < quota, "resumed_done": True}
    if tokens > quota:
        raise RuntimeError(f"{state_path}: tokens {tokens} > quota {quota}")
    current_file = state.get("current_file")
    current_raw = int(state.get("current_raw_done", 0) or 0)
    t0 = time.perf_counter()
    start_tokens = tokens
    files_processed = 0
    pending: list[str] = []
    last_save = time.time()
    finished = False

    def save_state(fin: bool, cur_file: str | None, cur_raw: int) -> None:
        nonlocal last_save
        atomic_json(state_path, {
            "source": source, "part": part, "range_start": range_start,
            "quota": quota, "tokens": tokens, "docs": docs,
            "files_done": sorted(files_done),
            "current_file": cur_file, "current_raw_done": int(cur_raw),
            "finished": bool(fin), "updated_at": time.time(),
        })
        last_save = time.time()

    def flush(raw_done: int, file_key: str, force_save: bool) -> bool:
        nonlocal tokens, docs, pending
        stopped = False
        if pending:
            encs = tok.encode_batch(pending, add_special_tokens=False)
            arrays = []
            for enc in encs:
                ids = enc.ids
                if not ids:
                    continue
                ntok = len(ids) + 1  # + EOS
                if tokens + ntok > quota:
                    stopped = True
                    break
                arrays.append(np.asarray(ids + [EOS], dtype=np.uint16))
                tokens += ntok
                docs += 1
            if arrays:
                if len(arrays) == 1:
                    final_f.write(arrays[0].tobytes())
                else:
                    final_f.write(np.concatenate(arrays).tobytes())
            pending = []
        if not stopped and (force_save or time.time() - last_save >= 5.0):
            save_state(False, file_key, raw_done)
        return stopped

    with open(final_path, "r+b", buffering=0) as final_f:
        final_f.seek((range_start + tokens) * 2)
        stop_file = False
        try:
            for fref in task["files"]:
                if tokens >= quota:
                    finished = True
                    save_state(True, None, 0)
                    break
                key = fref["key"]
                if key in files_done:
                    if current_file == key:
                        current_file, current_raw = None, 0
                    continue
                skip = current_raw if current_file == key else 0
                local, is_temp = _get_input(source, fref)
                file_raw_seen = skip
                pending = []
                seen_hash: set[int] = set()
                stop_file = False
                try:
                    for raw_idx, raw in enumerate(
                            iter_raw(source, fref, local, fw2_qmin), 1):
                        if raw_idx <= skip:
                            continue
                        file_raw_seen = raw_idx
                        if source == "librusec" and raw:
                            h = int.from_bytes(
                                hashlib.blake2b(
                                    raw[:8192].encode("utf-8", "ignore"),
                                    digest_size=8).digest(), "little")
                            if h in seen_hash:
                                continue
                            seen_hash.add(h)
                        chunks = prepare_chunks(source, raw, fw2_qmin)
                        if not chunks:
                            continue
                        pending.extend(chunks)
                        if len(pending) >= batch_size:
                            if flush(file_raw_seen, key, False):
                                finished = True
                                stop_file = True
                                break
                    if not stop_file:
                        if pending and flush(file_raw_seen, key, True):
                            finished = True
                            stop_file = True
                        elif tokens >= quota:
                            finished = True
                except Exception as e:
                    raise RuntimeError(
                        f"[{source}.part{part}] {fref['name']}: "
                        f"{type(e).__name__}: {e}") from e
                if stop_file:
                    if is_temp:
                        try:
                            local.unlink()
                        except Exception:
                            pass
                    save_state(True, key, file_raw_seen)
                    break
                if finished:
                    files_done.add(key)
                    files_processed += 1
                    current_file, current_raw = None, 0
                    save_state(True, None, 0)
                    if is_temp:
                        try:
                            local.unlink()
                        except Exception:
                            pass
                    break
                files_done.add(key)
                files_processed += 1
                current_file, current_raw = None, 0
                save_state(False, None, 0)
                if is_temp:
                    try:
                        local.unlink()
                    except Exception:
                        pass
                dt = time.perf_counter() - t0
                rate = (tokens - start_tokens) / max(1e-6, dt)
                print(f"[{source}.p{part}] {fref['name'][:44]}: "
                      f"{tokens/1e9:.3f}/{quota/1e9:.3f}B ток.  "
                      f"{docs} док.  {rate/1e6:.2f}M tok/s", flush=True)
            else:
                finished = True
                save_state(True, None, 0)
            if finished and not stop_file and tokens >= quota:
                save_state(True, None, 0)
            elif finished and not stop_file:
                save_state(True, None, 0)
        finally:
            pass
    dt = time.perf_counter() - t0
    return {"source": source, "part": part, "tokens": tokens,
            "docs": docs, "quota": quota, "finished": True,
            "short": tokens < quota, "shortfall": max(0, quota - tokens),
            "files_processed": files_processed, "elapsed_s": dt}


# ------------------------- прогресс и финализация -------------------------
def _state_path(state_dir: Path, task: dict) -> Path:
    return state_dir / f"{task['source']}.part{int(task['part']):02d}.state.json"


def collect_progress(layout: dict, state_dir: Path) -> dict:
    written: dict[str, int] = {}
    docs_by_source: dict[str, int] = {}
    quota_by_source: dict[str, int] = {}
    tasks_summary = []
    incomplete = []
    shortfall = 0
    for task in layout["tasks"]:
        st = load_json(_state_path(state_dir, task))
        toks = int(st.get("tokens", 0))
        docs = int(st.get("docs", 0))
        fin = bool(st.get("finished", False))
        quota = int(task["quota"])
        src = task["source"]
        written[src] = written.get(src, 0) + toks
        docs_by_source[src] = docs_by_source.get(src, 0) + docs
        quota_by_source[src] = quota_by_source.get(src, 0) + quota
        sf = max(0, quota - toks)
        shortfall += sf
        if not fin:
            incomplete.append(f"{src}.p{task['part']}")
        tasks_summary.append({
            "source": src, "part": int(task["part"]),
            "range_start": int(task["range_start"]), "quota": quota,
            "tokens": toks, "docs": docs, "finished": fin,
            "shortfall": sf,
        })
    total = sum(written.values())
    groups: dict[str, int] = {}
    for src, t in written.items():
        g = GROUPS[src]
        groups[g] = groups.get(g, 0) + t
    return {
        "tokens": total, "target": int(layout["total_tokens"]),
        "shortfall": int(layout["total_tokens"]) - total,
        "written": written, "quota": quota_by_source,
        "docs": docs_by_source, "group_tokens": groups,
        "incomplete_tasks": incomplete, "tasks": tasks_summary,
    }


def print_progress(prog: dict) -> None:
    print("итог по источникам:", flush=True)
    total = max(1, prog["tokens"])
    for src in SOURCE_ORDER:
        if src not in prog["written"]:
            continue
        tok = prog["written"][src]
        q = prog["quota"].get(src, 0)
        print(f"  {src:14s} {tok/1e9:7.3f}B / {q/1e9:7.3f}B  "
              f"{tok/total*100:5.1f}%  {prog['docs'].get(src, 0)} док.",
              flush=True)
    print(f"  {'ВСЕГО':14s} {prog['tokens']/1e9:7.3f}B / "
          f"{prog['target']/1e9:7.3f}B", flush=True)
    for g in ("ru", "en", "code"):
        gt = prog["group_tokens"].get(g, 0)
        print(f"  группа {g:6s} {gt/1e9:7.3f}B  {gt/total*100:5.1f}%",
              flush=True)
    if prog["incomplete_tasks"]:
        print("  незавершённые части: " +
              ", ".join(prog["incomplete_tasks"][:20]) +
              (" ..." if len(prog["incomplete_tasks"]) > 20 else ""),
              flush=True)
    if prog["shortfall"]:
        print(f"  недобор до цели: {prog['shortfall']:,} токенов", flush=True)



def finalize_corpus(layout: dict, final: Path, state_dir: Path,
                    tokenizer_path: str, seed: int = 1234) -> dict:
    final = final.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    prog_path = state_dir / "finalize_progress.json"
    fprog = load_json(prog_path)
    start_idx = int(fprog.get("next_task_index", 0))
    write_tokens = int(fprog.get("write_tokens", 0))
    eos_total = int(fprog.get("eos_tokens", 0))
    done_meta = fprog.get("done_tasks", {})
    copy_idx = fprog.get("copy_task_index")
    copy_off = int(fprog.get("copy_done_bytes", 0) or 0)
    if start_idx > 0 and copy_idx is None:
        copy_off = 0
    expected_size = int(layout["total_tokens"]) * 2
    if not final.is_file():
        raise SystemExit(f"нет итогового файла {final}")
    size = final.stat().st_size
    if copy_idx is None and start_idx == 0 and size != expected_size:
        raise SystemExit(
            f"размер {final} ({size}) не равен preallocated "
            f"{expected_size}; не финализирую")
    tasks = layout["tasks"]
    print(f"[finalize] старт с задачи {start_idx}/{len(tasks)}, "
          f"write_tokens={write_tokens}, eos={eos_total}", flush=True)
    t0 = time.time()

    def save_fprog(next_idx: int, cur_idx, off: int, done: dict) -> None:
        atomic_json(prog_path, {
            "next_task_index": int(next_idx),
            "write_tokens": int(write_tokens),
            "eos_tokens": int(eos_total),
            "copy_task_index": cur_idx,
            "copy_done_bytes": int(off),
            "done_tasks": done,
        })

    with open(final, "r+b", buffering=0) as f:
        for idx in range(start_idx, len(tasks)):
            task = tasks[idx]
            st = load_json(_state_path(state_dir, task))
            src_tokens = int(st.get("tokens", 0))
            quota = int(task["quota"])
            if src_tokens > quota:
                raise SystemExit(f"state tokens > quota: {task}")
            key = f"{task['source']}.p{task['part']}"
            if src_tokens > 0:
                src_start = int(task["range_start"]) * 2
                dst_start = write_tokens * 2
                nbytes = src_tokens * 2
                off = copy_off if copy_idx == idx else 0
                if off > nbytes:
                    raise SystemExit(f"copy_off > nbytes для {key}")
                while off < nbytes:
                    chunk = min(64 << 20, nbytes - off)
                    f.seek(src_start + off)
                    data = f.read(chunk)
                    if len(data) != chunk:
                        raise SystemExit(
                            f"неожиданный EOF при финализации {key} "
                            f"off={off}/{nbytes}")
                    eos_total += int(
                        np.count_nonzero(
                            np.frombuffer(data, dtype="<u2") == EOS))
                    if src_start + off != dst_start + off:
                        f.seek(dst_start + off)
                        f.write(data)
                    off += chunk
                    save_fprog(idx, idx, off, done_meta)
                write_tokens += src_tokens
                copy_idx = None
                copy_off = 0
            done_meta[key] = {
                "tokens": src_tokens,
                "docs": int(st.get("docs", 0)),
                "source": task["source"],
                "part": int(task["part"]),
                "range_start": int(task["range_start"]),
                "quota": quota,
                "finished": bool(st.get("finished", False)),
            }
            save_fprog(idx + 1, None, 0, done_meta)
            if (idx + 1) % 5 == 0 or idx + 1 == len(tasks):
                print(f"[finalize] {idx+1}/{len(tasks)}  "
                      f"{write_tokens/1e9:.3f}B ток.  "
                      f"eos={eos_total/1e9:.3f}B  "
                      f"{(time.time()-t0)/60:.1f} мин", flush=True)
        f.truncate(write_tokens * 2)
    written: dict[str, int] = {}
    docs_by_source: dict[str, int] = {}
    quota_by_source: dict[str, int] = {}
    parts_meta = []
    incomplete = []
    total_docs = 0
    shortfall = 0
    for task in tasks:
        st = load_json(_state_path(state_dir, task))
        src = task["source"]
        toks = int(st.get("tokens", 0))
        docs = int(st.get("docs", 0))
        q = int(task["quota"])
        written[src] = written.get(src, 0) + toks
        docs_by_source[src] = docs_by_source.get(src, 0) + docs
        quota_by_source[src] = quota_by_source.get(src, 0) + q
        total_docs += docs
        sf = max(0, q - toks)
        shortfall += sf
        fin = bool(st.get("finished", False))
        if not fin:
            incomplete.append(f"{src}.p{task['part']}")
        parts_meta.append({
            "source": src, "part": int(task["part"]),
            "range_start": int(task["range_start"]), "quota": q,
            "tokens": toks, "docs": docs, "finished": fin,
            "files": len(task.get("files", [])),
        })
    groups: dict[str, int] = {}
    for src, toks in written.items():
        g = GROUPS[src]
        groups[g] = groups.get(g, 0) + toks
    tok_path = Path(tokenizer_path)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest() \
        if tok_path.is_file() else None
    tok = load_corpus_tokenizer(tokenizer_path)
    meta = {
        "tokens": int(write_tokens),
        "bytes": int(write_tokens) * 2,
        "eos_tokens": int(eos_total),
        "eos_matches_docs": bool(eos_total == total_docs),
        "target_tokens": int(layout["total_tokens"]),
        "shortfall_vs_target": int(layout["total_tokens"]) - int(write_tokens),
        "written": written,
        "quota": quota_by_source,
        "docs": docs_by_source,
        "total_docs": total_docs,
        "group_tokens": groups,
        "groups": GROUPS,
        "vocab_size": tok.get_vocab_size(),
        "tokenizer": tokenizer_path,
        "tokenizer_sha256": tok_sha,
        "format": "uint16 LE, EOS=2",
        "eos_id": EOS,
        "seed": seed,
        "scale": layout.get("scale", 1.0),
        "fw2_quality_threshold": layout.get("fw2_qmin", 0.15),
        "fw2_share": written.get("fw2", 0) / max(1, int(write_tokens)),
        "source_order": SOURCE_ORDER,
        "parts": parts_meta,
        "incomplete_tasks": incomplete,
        "layout_targets": layout.get("targets"),
        "final_file": str(final),
        "finalized_at": time.time(),
        "hplt_threshold": 6.0,
        "finepdfs_meta_filter": (
            "lid_score>=0.8 page_lid>=0.7 minhash<=10 dup<=5 "
            "fw_edu_scores_avg>=1.2"),
    }
    atomic_json(Path(str(final) + ".meta.json"), meta)
    atomic_json(state_dir / "meta.json", meta)
    atomic_json(state_dir / "finalized.json", {
        "final": str(final), "tokens": int(write_tokens),
        "bytes": int(write_tokens) * 2,
        "finalized_at": meta["finalized_at"],
    })
    return meta


# ------------------------- CLI -------------------------
def _acquire_state_lock(state_dir: Path):
    state_dir.mkdir(parents=True, exist_ok=True)
    fh = open(state_dir / "build.lock", "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit(f"state dir {state_dir} уже используется другим процессом")
    fh.seek(0)
    fh.truncate()
    fh.write(f"pid={os.getpid()} started={time.time()}\n")
    fh.flush()
    return fh


def _preallocate_final(final: Path, total_tokens: int) -> None:
    final.parent.mkdir(parents=True, exist_ok=True)
    want = int(total_tokens) * 2
    if final.exists():
        sz = final.stat().st_size
        if sz != want:
            raise SystemExit(
                f"существующий {final} имеет размер {sz}, ожидается {want}")
        return
    free = _free_gb(final.parent) * 1e9
    if free < want + 10e9:
        raise SystemExit(
            f"недостаточно места на {final.parent}: свободно {free/1e9:.1f}GB, "
            f"нужно {want/1e9:.1f}GB + запас 10GB")
    with open(final, "wb") as fh:
        fh.truncate(want)
    print(f"[init] preallocated sparse {final} size={want} bytes", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=str(FINAL_DEFAULT))
    ap.add_argument("--state", default=str(STATE_DEFAULT))
    ap.add_argument("--tokenizer", default=TOKENIZER_DEFAULT)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="масштаб целей (для smoke-теста, напр. 1e-4)")
    ap.add_argument("--fw2-qmin", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--download-slots", type=int, default=0,
                    help="по умолчанию = числу воркеров")
    ap.add_argument("--min-free-gb", type=float, default=12.0)
    ap.add_argument("--limit-files", type=int, default=0,
                    help="взять первые N файлов каждого источника")
    ap.add_argument("--local-only", action="store_true",
                    help="не использовать удалённые (HF) файлы")
    ap.add_argument("--progress", action="store_true",
                    help="только показать прогресс и выйти")
    ap.add_argument("--no-finalize", action="store_true")
    ap.add_argument("--finalize-only", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    final = Path(args.final)
    state_dir = Path(args.state)
    lock = _acquire_state_lock(state_dir)
    try:
        layout_path = state_dir / "layout.json"
        if layout_path.is_file():
            layout = load_json(layout_path)
            if layout.get("tokenizer") != args.tokenizer:
                raise SystemExit("layout tokenizer не совпадает с --tokenizer")
            if abs(float(layout.get("scale", 1.0)) - args.scale) > 1e-12:
                raise SystemExit("layout scale не совпадает с --scale")
            if abs(float(layout.get("fw2_qmin", 0.15)) - args.fw2_qmin) > 1e-12:
                raise SystemExit("layout fw2_qmin не совпадает")
        else:
            specs = build_source_files(args.limit_files)
            if args.local_only:
                for name in specs:
                    specs[name] = [
                        f for f in specs[name]
                        if f.get("path") and Path(f["path"]).is_file()]
            layout = make_layout(specs, scale=args.scale,
                                 fw2_qmin=args.fw2_qmin, seed=args.seed)
            layout["tokenizer"] = args.tokenizer
            atomic_json(layout_path, layout)
            print(f"[init] layout: tasks={len(layout['tasks'])} "
                  f"target={layout['total_tokens']:,} ток.",
                  flush=True)

        if args.progress:
            prog = collect_progress(layout, state_dir)
            print_progress(prog)
            return 0

        if not args.finalize_only:
            _preallocate_final(final, int(layout["total_tokens"]))
            unfinished = []
            for task in layout["tasks"]:
                st = load_json(_state_path(state_dir, task))
                if st.get("finished"):
                    continue
                unfinished.append(task)
            if unfinished:
                source_rank = {s: i for i, s in enumerate(SOURCE_ORDER)}

                remote_prio = {
                    "finepdfs_en": 0, "finepdfs_ru": 1, "hplt_ru": 2,
                }

                def remote_first(t: dict) -> tuple:
                    has_remote = any(not f.get("path") for f in t["files"])
                    return (0 if has_remote else 1,
                            remote_prio.get(t["source"],
                                            source_rank.get(t["source"], 99) + 10),
                            int(t["part"]))

                unfinished.sort(key=remote_first)
                n_remote = sum(
                    1 for t in unfinished
                    if any(not f.get("path") for f in t["files"]))
                workers = max(1, min(int(args.workers), len(unfinished)))
                slots = (int(args.download_slots)
                         if args.download_slots > 0 else workers)
                print(f"[build] старт: {len(unfinished)} задач "
                      f"(с удалёнными файлами: {n_remote}), "
                      f"воркеров={workers}, download_slots={slots}",
                      flush=True)
                init_args = (args.tokenizer, str(final), str(state_dir),
                             slots, float(args.min_free_gb))
                t0 = time.time()
                ctx = mp.get_context("spawn")
                with ctx.Pool(workers, initializer=_worker_init,
                              initargs=init_args) as pool:
                    done = 0
                    for r in pool.imap_unordered(run_part, unfinished):
                        done += 1
                        print(f"[done {done}/{len(unfinished)}] "
                              f"{r['source']}.p{r['part']} "
                              f"{r['tokens']/1e9:.3f}B/"
                              f"{r['quota']/1e9:.3f}B "
                              f"({r.get('elapsed_s', 0)/60:.1f} мин)",
                              flush=True)
                print(f"[build] все задачи завершены за "
                      f"{(time.time()-t0)/60:.1f} мин", flush=True)

        prog = collect_progress(layout, state_dir)
        print_progress(prog)
        if prog["incomplete_tasks"]:
            print(f"Есть незавершённые части: "
                  f"{len(prog['incomplete_tasks'])}; финализация не выполнена",
                  flush=True)
            return 2
        if args.no_finalize:
            print("--no-finalize: финализация пропущена", flush=True)
            return 0
        meta = finalize_corpus(layout, final, state_dir, args.tokenizer,
                               seed=args.seed)
        if not meta["incomplete_tasks"]:
            shutil.rmtree(DOWNLOAD_TMP, ignore_errors=True)
        print(f"[готово] {meta['tokens']:,} токенов, "
              f"{meta['bytes']:,} байт, eos={meta['eos_tokens']:,} "
              f"(совпадает с docs: {meta['eos_matches_docs']})",
              flush=True)
        print(f"          meta: {final}.meta.json", flush=True)
        return 0
    finally:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        finally:
            lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
