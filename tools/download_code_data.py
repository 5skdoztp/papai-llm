#!/usr/bin/env python3
"""Скачать выбранные шарды кодового корпуса и en-wiki.

Источники:
  * ruediste/codeparrot-github-code-10G — по конфигу на язык
    (py, ts, js, go, rs, java, cpp, cs, sql, sh, c);
  * hasankursun/github-code-2025-language-split — Kotlin;
  * wikimedia/wikipedia 20231101.en — en-wiki.

Для каждого языка последние выбранные шарды зарезервированы под held-out.
Первый `train`-набор используется только для обучения, `eval`-шарды — только
для оценки. Скрипт идемпотентный: уже скачанные файлы пропускаются.

    .venv/bin/python tools/download_code_data.py
    .venv/bin/python tools/download_code_data.py --only python,kotlin
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

RAW = Path("data/raw/code")

# (repo_id, path-prefix, suffix-fmt, total shards, train shards, eval shards)
RUEDISTE = "ruediste/codeparrot-github-code-10G"
HASANKURSUN = "hasankursun/github-code-2025-language-split"
WIKI = "wikimedia/wikipedia"

# train + eval counts; eval-шарды — последние из выбранных.
LANG_SHARDS = {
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
WIKI_SHARDS = (41, 7, 2)  # total, train, eval


def ruediste_filename(prefix: str, total: int, idx: int) -> str:
    return f"{prefix}/train-{idx:05d}-of-{total:05d}.parquet"


def shard_jobs(only: set[str] | None):
    jobs = []
    for lang, (source, prefix, total, n_train, n_eval) in LANG_SHARDS.items():
        if only and lang not in only:
            continue
        count = n_train + n_eval
        if count > total:
            raise SystemExit(f"{lang}: запрошено {count} > {total} шардов")
        for idx in range(count):
            if source == "ruediste":
                fn = ruediste_filename(prefix, total, idx)
                dst = RAW / "ruediste" / prefix
                split = "train" if idx < n_train else "eval"
                jobs.append((RUEDISTE, fn, dst, f"{lang}:{split}:{idx}"))
            elif source == "hasankursun":
                fn = f"{prefix}/train-{idx:05d}.parquet"
                dst = RAW / "hasankursun" / prefix
                split = "train" if idx < n_train else "eval"
                jobs.append((HASANKURSUN, fn, dst, f"{lang}:{split}:{idx}"))
            else:
                raise AssertionError(source)
    if not only or "enwiki" in only:
        total, n_train, n_eval = WIKI_SHARDS
        for idx in range(n_train + n_eval):
            fn = f"20231101.en/train-{idx:05d}-of-{total:05d}.parquet"
            dst = RAW / "wiki_en"
            split = "train" if idx < n_train else "eval"
            jobs.append((WIKI, fn, dst, f"enwiki:{split}:{idx}"))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None,
                    help="через запятую: python,kotlin,enwiki,...")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    only = None if not args.only else {
        x.strip() for x in args.only.split(",") if x.strip()}
    jobs = shard_jobs(only)
    print(f"шардов к скачиванию: {len(jobs)}", flush=True)

    def fetch(job):
        repo, fn, dst, key = job
        path = hf_hub_download(
            repo_id=repo, repo_type="dataset", filename=fn,
            local_dir=str(dst),
        )
        return key, path, Path(path).stat().st_size

    ok = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(fetch, j): j for j in jobs}
        for fut in as_completed(futs):
            key = futs[fut][3]
            try:
                key, path, size = fut.result()
                ok += 1
                print(f"[{ok}/{len(jobs)}] {key}: {size/1e6:.1f} MB -> {path}",
                      flush=True)
            except Exception as e:
                print(f"ОШИБКА {key}: {type(e).__name__}: {e}",
                      file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
