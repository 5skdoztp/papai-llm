#!/usr/bin/env python3
"""Скачать дополнительные источники для нового 80B-корпуса.

Все файлы складываются в отдельный каталог (`--out-dir`, по умолчанию
`/home/mirwide/moe-raw-v2`), существующие raw-данные и старые корпуса не
изменяются. Скрипт идемпотентный: уже скачанные файлы пропускаются.

Источники:
  * FinePDFs-Edu rus_Cyrl + eng_Latn (учебники, учебные и научные PDF);
  * nyuuzyou/edutexts (учебные документы/презентации, малый объём);
  * IlyaGusev/ru_news (новости RU);
  * wikimedia/wikisource 20231201.ru (общественное достояние);
  * wikimedia/wikipedia 20231101.en, train-шарды 9..24 (7 и 8 — held-out).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_OUT = Path("/home/mirwide/moe-raw-v2")
FWP = "HuggingFaceFW/finepdfs-edu"
WIKI_EN = "wikimedia/wikipedia"
WIKISOURCE = "wikimedia/wikisource"


def build_jobs(args) -> list[tuple[str, str]]:
    jobs: list[tuple[str, str]] = []
    # FinePDFs-Edu: первые N файлов каждого языка (`000_00000.parquet`, ...).
    for i in range(args.finepdfs_ru_files):
        jobs.append((FWP, f"data/rus_Cyrl/train/000_{i:05d}.parquet"))
    for i in range(args.finepdfs_en_files):
        jobs.append((FWP, f"data/eng_Latn/train/000_{i:05d}.parquet"))
    # Небольшой учебный корпус.
    for fn in ("documents.parquet", "presentations.parquet"):
        jobs.append(("nyuuzyou/edutexts", fn))
    # Новости.
    jobs.append(("IlyaGusev/ru_news", "ru_news.jsonl.zst"))
    # Wikisource ru.
    for i in range(19):
        jobs.append((WIKISOURCE, f"20231201.ru/train-{i:05d}-of-00019.parquet"))
    # Дополнительные train-шарды enwiki (held-out 7,8 не трогаем).
    for i in range(args.wiki_en_start, args.wiki_en_end + 1):
        jobs.append((WIKI_EN, f"20231101.en/train-{i:05d}-of-00041.parquet"))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--finepdfs-ru-files", type=int, default=24)
    ap.add_argument("--finepdfs-en-files", type=int, default=3)
    ap.add_argument("--wiki-en-start", type=int, default=9)
    ap.add_argument("--wiki-en-end", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    jobs = build_jobs(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def fetch(repo: str, fn: str) -> tuple[str, str, float]:
        sub = {
            FWP: "finepdfs_edu",
            "nyuuzyou/edutexts": "edutexts",
            "IlyaGusev/ru_news": "ru_news",
            WIKISOURCE: "wikisource_ru",
            WIKI_EN: "wiki_en",
        }[repo]
        t = time.time()
        p = hf_hub_download(
            repo_id=repo, repo_type="dataset", filename=fn,
            local_dir=str(args.out_dir / sub),
        )
        return repo, fn, time.time() - t

    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, repo, fn): (repo, fn) for repo, fn in jobs}
        for fut in as_completed(futs):
            repo, fn = futs[fut]
            try:
                _, _, dt = fut.result()
                ok += 1
                print(f"[{ok}/{len(jobs)}] {repo}/{fn}  {dt:.1f}s", flush=True)
            except Exception as e:
                print(f"ОШИБКА {repo}/{fn}: {type(e).__name__}: {e}",
                      file=sys.stderr, flush=True)
    print(f"скачано {ok}/{len(jobs)} за {(time.time()-t0)/60:.1f} мин",
          flush=True)
    return 0 if ok == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
