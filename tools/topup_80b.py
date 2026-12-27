#!/usr/bin/env python3
"""Добрать недобор первичной сборки trainmix-80b из неиспользованных
файлов FinePDFs RU и атомарно дописать их в конец корпуса.

Первичная сборка (state_80b) дала 79.187B токенов: librusec физически
дал 2.988B вместо целевых 3.8B. Здесь недобор (~812.5M) собирается из
четырёх файлов FinePDFs RU, которые не были использованы в state_80b.
Дописывание идёт в конец существующего файла, без перезаписи старых
документов; meta.json обновляется атомарно.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_80b as B  # noqa: E402

MAIN_FINAL = B.FINAL_DEFAULT
TOPUP_STATE = B.RAW2 / "state_80b_topup"
TOPUP_FILE = Path("data/corpus/trainmix-80b-topup.bin")
DEFAULT_FILES = ("000_00022.parquet", "000_00023.parquet",
                 "000_00024.parquet", "000_00027.parquet")


def _make_tasks(missing: int, names: tuple[str, ...]) -> dict:
    files = []
    for name in names:
        local = B.FWP_SNAPSHOT / "rus_Cyrl" / "train" / name
        url = ("https://huggingface.co/datasets/HuggingFaceFW/"
               f"finepdfs-edu/resolve/main/data/rus_Cyrl/train/{name}")
        files.append(B._local_or_remote(name, local, url, 1_500_000_000))
    quotas = B._split_proportional(missing, [f["size"] for f in files])
    tasks = []
    offset = 0
    for i, (f, q) in enumerate(zip(files, quotas)):
        tasks.append({
            "source": "finepdfs_ru", "group": "ru", "part": i,
            "quota": int(q), "range_start": offset, "files": [f],
        })
        offset += int(q)
    return {
        "version": 1, "total_tokens": offset, "scale": 1.0,
        "fw2_qmin": 0.15, "seed": 1234,
        "targets": {"finepdfs_ru": offset},
        "parts": {"finepdfs_ru": len(tasks)},
        "groups": B.GROUPS, "source_order": B.SOURCE_ORDER,
        "tokenizer": B.TOKENIZER_DEFAULT, "tasks": tasks,
    }


def _append_file(dst: Path, src: Path) -> int:
    total = 0
    with open(dst, "ab", buffering=0) as out, open(src, "rb") as inp:
        while True:
            chunk = inp.read(64 << 20)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=str(MAIN_FINAL))
    ap.add_argument("--state", default=str(TOPUP_STATE))
    ap.add_argument("--topup-file", default=str(TOPUP_FILE))
    ap.add_argument("--tokenizer", default=B.TOKENIZER_DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-free-gb", type=float, default=12.0)
    ap.add_argument("--files", default=",".join(DEFAULT_FILES))
    args = ap.parse_args()

    final = Path(args.final)
    topup_file = Path(args.topup_file)
    state_dir = Path(args.state)
    tokenizer = args.tokenizer
    names = tuple(x.strip() for x in args.files.split(",") if x.strip())
    meta_path = Path(str(final) + ".meta.json")
    meta = B.load_json(meta_path)
    if not meta:
        raise SystemExit(f"нет meta {meta_path}")
    if "topup" in meta:
        raise SystemExit("topup уже был применён к этому корпусу")
    if not final.is_file():
        raise SystemExit(f"нет файла {final}")
    existing_tokens = int(meta["tokens"])
    if final.stat().st_size != existing_tokens * 2:
        raise SystemExit("размер финального файла не совпадает с meta")
    missing = 80_000_000_000 - existing_tokens
    if missing <= 0:
        raise SystemExit(f"недобора нет: tokens={existing_tokens}")
    print(f"[topup] существующий корпус {existing_tokens:,} токенов, "
          f"недобор {missing:,}; файлы: {', '.join(names)}", flush=True)

    layout = _make_tasks(missing, names)
    state_dir.mkdir(parents=True, exist_ok=True)
    B.atomic_json(state_dir / "layout.json", layout)
    B._preallocate_final(topup_file, int(layout["total_tokens"]))
    workers = max(1, min(int(args.workers), len(layout["tasks"])))
    init_args = (tokenizer, str(topup_file), str(state_dir),
                 workers, float(args.min_free_gb))
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=B._worker_init,
                  initargs=init_args) as pool:
        for r in pool.imap_unordered(B.run_part, layout["tasks"]):
            print(f"[topup done] {r['source']}.p{r['part']} "
                  f"{r['tokens']/1e6:.3f}M/{r['quota']/1e6:.3f}M "
                  f"({r.get('elapsed_s', 0)/60:.1f} мин)", flush=True)
    print(f"[topup] сборка частей завершена за "
          f"{(time.time()-t0)/60:.1f} мин", flush=True)

    top_meta = B.finalize_corpus(layout, topup_file, state_dir, tokenizer,
                                 seed=1234)
    if top_meta["incomplete_tasks"]:
        raise SystemExit(f"незавершённые части: {top_meta['incomplete_tasks']}")
    added = int(top_meta["tokens"])
    added_docs = int(top_meta["total_docs"])
    if added <= 0 or not top_meta["eos_matches_docs"]:
        raise SystemExit("некорректный topup-файл; не дописываю")
    # Последний токен первичного файла обязан быть EOS, иначе дописывать
    # вплотную нельзя.
    with open(final, "rb") as f:
        f.seek(-2, 2)
        if int.from_bytes(f.read(2), "little") != B.EOS:
            raise SystemExit("основной файл не заканчивается EOS")
    backup = B.load_json(meta_path)
    B.atomic_json(state_dir / "main_meta_pre_topup.json", backup)
    t1 = time.time()
    nbytes = _append_file(final, topup_file)
    if nbytes != added * 2:
        raise SystemExit(f"дописано {nbytes} байт, ожидалось {added*2}")
    new_tokens = existing_tokens + added
    new_bytes = new_tokens * 2
    if final.stat().st_size != new_bytes:
        raise SystemExit("итоговый размер файла не совпадает")
    with open(final, "rb") as f:
        f.seek(-2, 2)
        if int.from_bytes(f.read(2), "little") != B.EOS:
            raise SystemExit("после дописывания файл не заканчивается EOS")
    meta["initial_quota"] = dict(meta.get("quota", {}))
    meta["tokens"] = new_tokens
    meta["bytes"] = new_bytes
    meta["eos_tokens"] = int(meta["eos_tokens"]) + int(top_meta["eos_tokens"])
    meta["total_docs"] = int(meta["total_docs"]) + added_docs
    meta["written"]["finepdfs_ru"] = (
        int(meta["written"].get("finepdfs_ru", 0)) + added)
    meta["docs"]["finepdfs_ru"] = (
        int(meta["docs"].get("finepdfs_ru", 0)) + added_docs)
    # Квоты в итоговом meta — исправленная рецептура (сумма ровно 80B);
    # исходные квоты первичного layout сохранены в initial_quota.
    if sum(B.TARGETS.values()) == B.TOTAL_TOKENS:
        meta["quota"] = dict(B.TARGETS)
        meta["corrected_targets"] = dict(B.TARGETS)
    meta["group_tokens"]["ru"] = (
        int(meta["group_tokens"]["ru"]) + added)
    meta["eos_matches_docs"] = bool(
        int(meta["eos_tokens"]) == int(meta["total_docs"]))
    meta["shortfall_vs_target"] = int(meta["target_tokens"]) - new_tokens
    meta["fw2_share"] = meta["written"]["fw2"] / max(1, new_tokens)
    meta["topup"] = {
        "reason": "librusec фактическая ёмкость 2.988B вместо 3.8B",
        "source": "finepdfs_ru",
        "files": list(names),
        "tokens": added,
        "docs": added_docs,
        "quota": missing,
        "eos_tokens": int(top_meta["eos_tokens"]),
        "finalized_at": time.time(),
    }
    meta["finalized_at"] = time.time()
    B.atomic_json(meta_path, meta)
    B.atomic_json(Path(state_dir / "meta_after_topup.json"), meta)
    try:
        topup_file.unlink()
        Path(str(topup_file) + ".meta.json").unlink()
    except FileNotFoundError:
        pass
    shutil.rmtree(B.DOWNLOAD_TMP, ignore_errors=True)
    print(f"[topup] дописано {added:,} токенов ({added_docs:,} док.) за "
          f"{(time.time()-t1):.1f} с; итого {new_tokens:,} токенов, "
          f"{final.stat().st_size:,} байт; eos_matches_docs="
          f"{meta['eos_matches_docs']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
