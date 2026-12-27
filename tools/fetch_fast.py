#!/usr/bin/env python3
"""Быстрая параллельная докачка отдельных HF-файлов через curl.

hf_hub_download на больших parquet иногда застревает на медленном XET-узле;
здесь каждый файл качается отдельным curl-процессом с докачкой и
перезапуском при зависании. Готовый файл появляется атомарно (os.replace),
недокачанный лежит рядом как *.part.

Пример:
    .venv/bin/python tools/fetch_fast.py finepdfs-en --indices 1-11
    .venv/bin/python tools/fetch_fast.py finepdfs-ru --indices 1-10
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RAW = Path("/home/mirwide/moe-raw-v2")


def finepdf_url(lang: str, idx: int) -> str:
    return (
        "https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/"
        f"data/{lang}/train/000_{idx:05d}.parquet"
    )


def parse_indices(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def curl_fetch(url: str, dest: Path, min_free_gb: float,
               max_tries: int = 20) -> tuple[Path, float, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.is_file() and dest.stat().st_size > 0:
        return dest, 0.0, 0
    t0 = time.time()
    for attempt in range(1, max_tries + 1):
        free_gb = os.statvfs(dest.parent).f_bavail * os.statvfs(dest.parent).f_frsize / 1e9
        if free_gb < min_free_gb:
            raise RuntimeError(f"мало места ({free_gb:.1f} GB < {min_free_gb})")
        cmd = [
            "curl", "-L", "--fail", "--silent", "--show-error",
            "--connect-timeout", "20",
            "--speed-limit", "150000", "--speed-time", "25",
            "-C", "-", "-o", str(part), url,
        ]
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE).returncode
        if rc == 0 and part.is_file() and part.stat().st_size > 0:
            # проверить, что это parquet (PAR1 в конце)
            with open(part, "rb") as f:
                head = f.read(4)
                f.seek(max(0, part.stat().st_size - 4))
                tail = f.read(4)
            if head == b"PAR1" and tail == b"PAR1":
                os.replace(part, dest)
                return dest, time.time() - t0, attempt
        # обрыв/медленный узел — пробуем снова с докачкой
        time.sleep(min(5, 0.5 * attempt))
    raise RuntimeError(f"не удалось скачать {url} (part={part.stat().st_size if part.exists() else 0})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["finepdfs-en", "finepdfs-ru",
                                      "wiki-en-extra", "taiga-proza",
                                      "taiga-rest"])
    ap.add_argument("--indices", required=False, default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-free-gb", type=float, default=8.0)
    args = ap.parse_args()
    jobs: list[tuple[str, Path]] = []
    if args.group in ("finepdfs-en", "finepdfs-ru"):
        lang = "eng_Latn" if args.group == "finepdfs-en" else "rus_Cyrl"
        sub = "eng_Latn" if args.group == "finepdfs-en" else "rus_Cyrl"
        for i in parse_indices(args.indices):
            url = finepdf_url(lang, i)
            dest = RAW / "finepdfs_edu/data" / sub / "train" / f"000_{i:05d}.parquet"
            jobs.append((url, dest))
    elif args.group == "wiki-en-extra":
        for i in parse_indices(args.indices):
            url = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
                   f"20231101.en/train-{i:05d}-of-00041.parquet")
            dest = RAW / "wiki_en/20231101.en" / f"train-{i:05d}-of-00041.parquet"
            jobs.append((url, dest))
    else:
        repo = ("cointegrated/taiga_stripped_proza"
                if args.group == "taiga-proza"
                else "cointegrated/taiga_stripped_rest")
        sub = "taiga_proza" if args.group == "taiga-proza" else "taiga_rest"
        u = (f"https://huggingface.co/api/datasets/{repo}/tree/main/data"
             "?limit=1000")
        entries = json.load(urllib.request.urlopen(
            urllib.request.Request(u, headers={"User-Agent": "moe-llm"}),
            timeout=30))
        wanted = set(parse_indices(args.indices))
        for e in entries:
            if e.get("type") != "file":
                continue
            base = os.path.basename(e["path"])
            # shard index: train-00030-of-00083-...; news: Fontanka-...
            parts = base.split("-")
            if parts[0] == "train":
                idx = int(parts[1])
            else:
                idx = int(parts[1]) if len(parts) > 2 else 0
            if idx not in wanted:
                continue
            url = (f"https://huggingface.co/datasets/{repo}/resolve/main/"
                   f"{e['path']}")
            jobs.append((url, RAW / sub / base))
    t0 = time.time()
    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(curl_fetch, u, d, args.min_free_gb): (u, d) for u, d in jobs}
        for fut in as_completed(futs):
            u, d = futs[fut]
            try:
                p, dt, tries = fut.result()
                ok += 1
                print(f"[{ok}/{len(jobs)}] {p.name}  {dt/60:.1f} мин, попыток {tries}", flush=True)
            except Exception as e:
                print(f"ОШИБКА {d.name}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    print(f"готово {ok}/{len(jobs)} за {(time.time()-t0)/60:.1f} мин", flush=True)
    return 0 if ok == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
