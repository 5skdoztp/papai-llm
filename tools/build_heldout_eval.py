#!/usr/bin/env python3
"""Собрать чистый held-out eval из файлов FineWeb2, которые train не читал.

Зачем: `train_eval.bin` собран из тех же источников и того же начала потоков,
что и `train.bin` (см. build_corpus.py), поэтому он не является held-out.
FineWeb2-HQ огромен (~57B токенов), а train взял только первые ~348 файлов
в перемешанном порядке seed=0. Файлы после отсечки — чистый held-out.

    # 50M токенов из 25 файлов, равномерно между индексами 500 и 1200
    .venv/bin/python tools/build_heldout_eval.py --out data/ru/heldout_fw2-math.bin

    # быстрая проверка на 5M
    .venv/bin/python tools/build_heldout_eval.py --tokens 5000000 --out /tmp/heldout.bin

Результат — fw2-only (90% обучающей смеси). Habr/Wiki в train израсходованы
полностью, поэтому честного held-out по ним без пересборки корпуса нет.
"""

import argparse
import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from moe_llm.data import load_corpus_tokenizer, normalize, passes_filter  # noqa: E402

FW2_ROOT = (
    "data/huggingface/hub/datasets--epfml--FineWeb2-HQ/snapshots/"
    "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e/rus_Cyrl"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ru/heldout_fw2-math.bin")
    ap.add_argument("--tokens", type=int, default=50_000_000)
    ap.add_argument("--files", type=int, default=25, help="сколько файлов взять")
    ap.add_argument("--start-index", type=int, default=500,
                    help="индекс в перемешанном порядке seed=0 (train взял ~348)")
    ap.add_argument("--end-index", type=int, default=1200)
    ap.add_argument("--chunk", type=int, default=2048,
                    help="размер round-robin чанка (чтобы срез покрывал все файлы)")
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--fw2-root", default=FW2_ROOT)
    ap.add_argument("--seed", type=int, default=0, help="seed перемешивания файлов")
    args = ap.parse_args()

    files = sorted(glob.glob(args.fw2_root + "/*.parquet"))
    if not files:
        raise SystemExit(f"нет parquet в {args.fw2_root}")
    order = list(range(len(files)))
    random.Random(args.seed).shuffle(order)
    n = max(1, args.files)
    idxs = [
        args.start_index + int(i * (args.end_index - args.start_index) / max(1, n - 1))
        for i in range(n)
    ]
    idxs = [min(max(0, j), len(order) - 1) for j in idxs]
    chosen = [files[order[j]] for j in idxs]
    print("файлы:", [Path(f).name for f in chosen])

    tok = load_corpus_tokenizer(args.tokenizer)
    eos = tok.token_to_id("</s>")
    per_file = max(args.chunk, args.tokens // n)
    streams = []
    for fp in chosen:
        col = pq.read_table(fp, columns=["text"]).column("text")
        batch = [normalize(s) for s in col.to_pylist() if s]
        batch = [s for s in batch if passes_filter(s)]
        ids = []
        for enc in tok.encode_batch(batch, add_special_tokens=False):
            ids.extend(enc.ids)
            ids.append(eos)
            if len(ids) >= per_file:
                break
        streams.append(ids[:per_file])
        print(f"  {Path(fp).name}: {len(streams[-1]):,} токенов", flush=True)

    # round-robin: первые окна покрывают разные файлы, а не один
    out = []
    pos = [0] * len(streams)
    while len(out) < args.tokens:
        added = False
        for i, s in enumerate(streams):
            if pos[i] < len(s):
                out.extend(s[pos[i]:pos[i] + args.chunk])
                pos[i] += args.chunk
                added = True
                if len(out) >= args.tokens:
                    break
        if not added:
            break

    arr = np.asarray(out[:args.tokens], dtype=np.uint16)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(arr.tobytes())
    meta = {
        "tokens": len(arr),
        "source": "FineWeb2-HQ rus_Cyrl, files after train cutoff",
        "files": [Path(f).name for f in chosen],
        "file_indices_seed0": idxs,
        "chunk": args.chunk,
        "vocab_size": tok.get_vocab_size(),
        "tokenizer": args.tokenizer,
    }
    out_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2)
    )
    print(f"готово: {len(arr):,} токенов -> {out_path}")


if __name__ == "__main__":
    main()
