#!/usr/bin/env python3
"""Достроить корпус из файлов FineWeb2-HQ rus_Cyrl, не попавших в train.bin.

Оригинальный `tools/build_corpus.py` собирал fw2 с `seed=0`: список
`*.parquet` сортировался и перемешивался `random.Random(0)`. Бюджет fw2_ru
(16.48B токенов, 55% от target 29.97B) израсходовал первые ~380 файлов
в этом порядке. Здесь берём файлы после `--skip-files` (по умолчанию 500,
с запасом против пересечения), перемешиваем своим seed и пишем uint16-шарды.

    # 4 воркера (каждый — свой шард)
    for i in 0 1 2 3; do
      RAYON_NUM_THREADS=4 nice -n 15 \
        .venv/bin/python tools/build_corpus_extra.py \
        --shard "$i" --num-shards 4 \
        --out-dir data/corpus/extra &
    done

    # склейка шардов в один train_extra.bin
    .venv/bin/python tools/build_corpus_extra.py --merge \
        --out-dir data/corpus/extra \
        --final data/corpus/train_extra.bin

Прогресс и состояние пишутся после каждого файла, поэтому воркер можно
убить и запустить снова: он обрежет .bin до последнего целого файла и
продолжит с необработанных файлов.
"""

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from moe_llm.data import (  # noqa: E402
    FW2_SNAPSHOT,
    load_tokenizer,
    normalize,
    passes_filter,
)


def remaining_files(skip_files: int, seed: int) -> list[Path]:
    """Файлы fw2 после отсечки, перемешанные своим seed.

    Сначала воспроизводим порядок оригинального корпуса
    (`random.Random(0).shuffle`), затем отбрасываем уже израсходованные
    файлы и перемешиваем остаток, чтобы новый поток не шёл подряд по
    алфавиту/индексу.
    """
    files = sorted(FW2_SNAPSHOT.glob("*.parquet"))
    order = list(range(len(files)))
    random.Random(0).shuffle(order)
    rest = [files[i] for i in order[skip_files:]]
    random.Random(seed).shuffle(rest)
    return rest


def _paths(out_dir: Path, shard: int):
    return (
        out_dir / f"shard-{shard:02d}.bin",
        out_dir / f"shard-{shard:02d}.meta.json",
        out_dir / f"shard-{shard:02d}.state.json",
    )


def _save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def _add_file(f, tok, fp: Path, eos: int) -> int:
    """Токенизировать один parquet-файл, дописать в f, вернуть число токенов."""
    n = 0
    pf = pq.ParquetFile(fp)
    for rg in range(pf.metadata.num_row_groups):
        col = pf.read_row_group(rg, columns=["text"]).column("text")
        docs: list[str] = []
        for chunk in col.chunks:
            for s in chunk.to_pylist():
                if not s:
                    continue
                t = normalize(s)
                if passes_filter(t):
                    docs.append(t)
        if not docs:
            continue
        for enc in tok.encode_batch(docs, add_special_tokens=False):
            ids = enc.ids
            if not ids:
                continue
            arr = np.asarray(ids + [eos], dtype=np.uint16)
            f.write(arr.tobytes())
            n += len(arr)
    return n


def build_shard(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path, meta_path, state_path = _paths(out_dir, args.shard)

    files = remaining_files(args.skip_files, args.seed)
    my_files = files[args.shard :: args.num_shards]
    per_target = args.target_tokens // args.num_shards
    if args.shard < args.target_tokens % args.num_shards:
        per_target += 1

    state = {"tokens": 0, "bytes": 0, "files_done": []}
    if state_path.is_file():
        state = json.loads(state_path.read_text())
    if bin_path.is_file() and bin_path.stat().st_size != state["bytes"]:
        # после аварийного завершения в хвосте мог остаться неполный файл
        print(f"shard {args.shard}: обрезаю {bin_path} до {state['bytes']} байт",
              flush=True)
        os.truncate(bin_path, state["bytes"])

    done = set(state["files_done"])
    tok = load_tokenizer(args.tokenizer)
    eos = tok.token_to_id("</s>")
    assert eos is not None

    print(f"shard {args.shard}/{args.num_shards}: файлов {len(my_files)}, "
          f"цель {per_target/1e9:.3f}B токенов, уже {state['tokens']/1e9:.3f}B",
          flush=True)
    t0 = time.perf_counter()
    start_tokens = state["tokens"]

    with open(bin_path, "ab") as f:
        for i, fp in enumerate(my_files):
            if fp.name in done:
                continue
            if state["tokens"] >= per_target:
                break
            ft0 = time.perf_counter()
            n = _add_file(f, tok, fp, eos)
            f.flush()
            os.fsync(f.fileno())
            state["tokens"] += n
            state["bytes"] = f.tell()
            state["files_done"].append(fp.name)
            _save_state(state_path, state)
            dt = time.perf_counter() - ft0
            rate = (state["tokens"] - start_tokens) / max(
                time.perf_counter() - t0, 1e-9)
            print(f"shard {args.shard}: {i+1}/{len(my_files)} {fp.name} "
                  f"+{n/1e6:.1f}M -> {state['tokens']/1e9:.3f}B "
                  f"({dt:.0f}s, {rate/1e6:.2f}M tok/s)", flush=True)

    meta = {
        "shard": args.shard,
        "num_shards": args.num_shards,
        "tokens": state["tokens"],
        "bytes": state["bytes"],
        "files": state["files_done"],
        "target": per_target,
        "vocab_size": tok.get_vocab_size(),
        "skip_files": args.skip_files,
        "seed": args.seed,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"shard {args.shard}: готово {state['tokens']/1e9:.3f}B -> {bin_path}",
          flush=True)


def merge(args) -> None:
    out_dir = Path(args.out_dir)
    metas = sorted(out_dir.glob("shard-*.meta.json"))
    if not metas:
        raise SystemExit(f"нет шардов в {out_dir}")

    final = Path(args.final)
    final.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    files: list[str] = []
    shards = []
    with open(final, "wb") as out:
        for mp in metas:
            m = json.loads(mp.read_text())
            bp = out_dir / f"shard-{m['shard']:02d}.bin"
            size = bp.stat().st_size
            if size != m["bytes"] or size != m["tokens"] * 2:
                raise SystemExit(f"{bp}: размер {size} != токены*2 "
                                 f"({m['tokens']*2}) из {mp.name}")
            with open(bp, "rb") as src:
                shutil.copyfileobj(src, out, length=64 << 20)
            total += m["tokens"]
            files.extend(m["files"])
            shards.append({
                "shard": m["shard"],
                "tokens": m["tokens"],
                "files": len(m["files"]),
            })
            print(f"склеен shard-{m['shard']:02d}: {m['tokens']/1e9:.3f}B", flush=True)

    meta = {
        "tokens": total,
        "written": {"fw2_extra": total},
        "target": sum(json.loads(mp.read_text())["target"] for mp in metas),
        "vocab_size": 65536,
        "source": "FineWeb2-HQ rus_Cyrl, файлы после отсечки train.bin",
        "skip_files": json.loads(metas[0].read_text())["skip_files"],
        "seed": json.loads(metas[0].read_text())["seed"],
        "files_count": len(files),
        "shards": shards,
        "files": files,
    }
    Path(str(final) + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"итог: {total/1e9:.3f}B токенов, {len(files)} файлов -> {final}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/corpus/extra")
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--target-tokens", type=int, default=18_291_000_000,
                    help="сколько всего токенов добрать (по умолчанию x2)")
    ap.add_argument("--skip-files", type=int, default=500,
                    help="сколько первых файлов seed=0-порядка пропустить")
    ap.add_argument("--seed", type=int, default=1,
                    help="перемешивание оставшихся файлов")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--final", default="data/corpus/train_extra.bin")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.merge:
        merge(args)
    else:
        build_shard(args)


if __name__ == "__main__":
    main()
