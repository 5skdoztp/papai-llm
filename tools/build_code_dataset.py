#!/usr/bin/env python3
"""Собрать кодовую и en-wiki части нового корпуса и склеить итоговый микс.

Русские шарды в `--out-dir/ru/` собираются `tools/build_mix.py` с новым
токенизатором; этот скрипт добавляет:
  * code/<lang>.bin — по языкам с нормированными долями ТЗ (сумма 5B токенов);
  * enwiki.bin      — 1B токенов en-wiki;
  * общий `trainmix-code.bin` + meta.json (RU + code + en-wiki + math_synth).

Формат везде uint16 LE, документы разделены EOS (`</s>`, id=2). Код не
нормализуется: отступы и переводы строк сохраняются; для токенизации
используется `load_corpus_tokenizer` (буквальные спецтокены в коде не
перехватываются).

    .venv/bin/python tools/build_code_dataset.py \
        --tokenizer data/ru/bpe-64k-code.json \
        --out-dir data/corpus/mix-code \
        --final data/corpus/trainmix-code.bin \
        --link data/ru/trainmix-code.bin

    # только код/enwiki (без финальной склейки)
    .venv/bin/python tools/build_code_dataset.py --no-combine
    # только склейка уже готовых частей
    .venv/bin/python tools/build_code_dataset.py --combine-only
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from moe_llm.data import load_corpus_tokenizer  # noqa: E402
from code_corpus import (  # noqa: E402
    LANG_META,
    TARGET_CODE_TOKENS,
    TARGET_ENWIKI_TOKENS,
    code_column,
    code_files,
    iter_code_file,
    iter_wiki_en,
    lang_weights,
    wiki_en_files,
)

OUT_DEFAULT = Path("data/corpus/mix-code")
FINAL_DEFAULT = Path("data/corpus/trainmix-code.bin")
RU_SOURCES = ["fw2", "librusec", "taiga_books", "taiga_news", "wiki", "habr"]


def human(n: float) -> str:
    return f"{n / 1e9:.3f}B"


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, path)


def load_state(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"tokens": 0, "docs": 0, "bytes": 0, "files_done": []}


def _encode_docs(tok, docs: list[str], eos: int) -> tuple[bytes, int]:
    encs = tok.encode_batch(docs, add_special_tokens=False)
    chunks = []
    ndocs = 0
    for enc in encs:
        ids = enc.ids
        if ids:
            chunks.append(np.asarray(ids + [eos], dtype=np.uint16).tobytes())
            ndocs += 1
    return b"".join(chunks), ndocs


def write_code_lang(lang: str, target: int, out_dir: Path, tok, eos: int,
                    args) -> dict:
    """Стриминг одного языка в code/<lang>.bin с сохранением состояния."""
    out = out_dir / "code" / f"{lang}.bin"
    state_path = out.with_suffix(".state.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    state = load_state(state_path)
    done = set(state.get("files_done", []))
    if not out.exists():
        state = {"tokens": 0, "docs": 0, "bytes": 0, "files_done": []}
        done = set()
    elif out.stat().st_size != state.get("bytes", 0):
        print(f"[{lang}] обрезаю {out} до {state['bytes']} байт", flush=True)
        os.truncate(out, state["bytes"])

    files = list(code_files(lang, "train"))
    if not files:
        raise SystemExit(f"[{lang}] нет скачанных train-шардов: "
                         f"сначала tools/download_code_data.py")
    random.Random(args.seed).shuffle(files)
    col = code_column(lang)
    t0 = time.perf_counter()
    start_tokens = state["tokens"]

    with open(out, "ab", buffering=0) as f:
        for fp in files:
            if state["tokens"] >= target:
                break
            key = str(fp.name)
            if key in done:
                continue
            file_start = f.tell()
            tok_start = state["tokens"]
            docs_start = state["docs"]
            batch: list[str] = []

            def flush():
                nonlocal batch
                if not batch:
                    return
                payload, ndocs = _encode_docs(tok, batch, eos)
                batch = []
                if payload:
                    f.write(payload)
                    state["tokens"] += len(payload) // 2
                    state["docs"] += ndocs

            try:
                for raw in iter_code_file(fp, col, max_chars=args.max_chars):
                    batch.append(raw)
                    if len(batch) >= args.batch:
                        flush()
                        if state["tokens"] >= target:
                            break
                flush()
            except Exception as e:
                f.truncate(file_start)
                f.seek(file_start)
                state["tokens"] = tok_start
                state["docs"] = docs_start
                msg = f"[{lang}] пропуск {fp.name}: {type(e).__name__}: {e}"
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
            print(f"[code/{lang}] {fp.name}: {human(state['tokens'])}/"
                  f"{human(target)}  {rate/1e6:.2f}M tok/s  {dt/60:.1f} min",
                  flush=True)
    return state


def write_enwiki(target: int, out_dir: Path, tok, eos: int, args) -> dict:
    out = out_dir / "enwiki.bin"
    state_path = out.with_suffix(".state.json")
    state = load_state(state_path)
    done = set(state.get("files_done", []))
    if not out.exists():
        state = {"tokens": 0, "docs": 0, "bytes": 0, "files_done": []}
        done = set()
    elif out.stat().st_size != state.get("bytes", 0):
        os.truncate(out, state["bytes"])

    files = list(wiki_en_files("train"))
    if not files:
        raise SystemExit("нет скачанных train-шардов enwiki")
    random.Random(args.seed).shuffle(files)
    t0 = time.perf_counter()
    start_tokens = state["tokens"]
    with open(out, "ab", buffering=0) as f:
        for fp in files:
            if state["tokens"] >= target:
                break
            key = str(fp.name)
            if key in done:
                continue
            file_start = f.tell()
            tok_start = state["tokens"]
            docs_start = state["docs"]
            batch: list[str] = []

            def flush():
                nonlocal batch
                if not batch:
                    return
                payload, ndocs = _encode_docs(tok, batch, eos)
                batch = []
                if payload:
                    f.write(payload)
                    state["tokens"] += len(payload) // 2
                    state["docs"] += ndocs

            try:
                # iter_wiki_en сам перемешивает файлы; берём документы именно
                # из текущего файла, чтобы состояние было пофайловым.
                from code_corpus import _chunk_text_normalized
                import pyarrow.parquet as pq

                pf = pq.ParquetFile(fp)
                for rb in pf.iter_batches(columns=["text"], batch_size=256):
                    for s in rb.column(0).to_pylist():
                        if not s:
                            continue
                        for doc in _chunk_text_normalized(
                                s, max_chars=args.max_chars):
                            batch.append(doc)
                            if len(batch) >= args.batch:
                                flush()
                                if state["tokens"] >= target:
                                    break
                        if state["tokens"] >= target:
                            break
                    if state["tokens"] >= target:
                        break
                flush()
            except Exception as e:
                f.truncate(file_start)
                f.seek(file_start)
                state["tokens"] = tok_start
                state["docs"] = docs_start
                msg = f"[enwiki] пропуск {fp.name}: {type(e).__name__}: {e}"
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
            print(f"[enwiki] {fp.name}: {human(state['tokens'])}/"
                  f"{human(target)}  {rate/1e6:.2f}M tok/s  {dt/60:.1f} min",
                  flush=True)
    return state


def part_info(path: Path) -> dict:
    state_path = path.with_suffix(".state.json")
    tokens = None
    docs = None
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if st.get("bytes") == path.stat().st_size:
                tokens = int(st.get("tokens", 0))
                docs = int(st.get("docs", 0))
        except Exception:
            pass
    if tokens is None:
        tokens = path.stat().st_size // 2
    if path.stat().st_size != tokens * 2:
        raise SystemExit(f"{path}: размер {path.stat().st_size} != tokens*2 "
                         f"({tokens * 2})")
    d = {"path": str(path), "tokens": tokens}
    if docs is not None:
        d["docs"] = docs
    return d


def combine(out_dir: Path, final: Path, link: str, tokenizer: str,
            scale: float) -> dict:
    parts: list[dict] = []
    written: dict[str, int] = {}

    for name in RU_SOURCES:
        p = out_dir / "ru" / f"{name}.bin"
        if p.is_file() and p.stat().st_size > 0:
            info = part_info(p)
            info["name"] = name
            info["group"] = "ru"
            parts.append(info)
            written[name] = info["tokens"]

    weights = lang_weights()
    for lang in LANG_META:
        p = out_dir / "code" / f"{lang}.bin"
        if p.is_file() and p.stat().st_size > 0:
            info = part_info(p)
            info["name"] = lang
            info["group"] = "code"
            parts.append(info)
            written[f"code/{lang}"] = info["tokens"]

    p = out_dir / "enwiki.bin"
    if p.is_file() and p.stat().st_size > 0:
        info = part_info(p)
        info["name"] = "enwiki"
        info["group"] = "enwiki"
        parts.append(info)
        written["enwiki"] = info["tokens"]

    # math_synth добавляется отдельным add_math_source.py; если уже есть — учтём
    for p in sorted(out_dir.glob("math_synth*.bin")):
        if not p.is_file() or p.stat().st_size == 0:
            continue
        info = part_info(p)
        info["name"] = p.stem
        info["group"] = "math_synth"
        parts.append(info)
        written[p.stem] = info["tokens"]

    if not parts:
        raise SystemExit(f"в {out_dir} нет готовых шардов")

    total_tokens = sum(p["tokens"] for p in parts)
    group_tokens: dict[str, int] = {}
    for p in parts:
        g = p["group"]
        group_tokens[g] = group_tokens.get(g, 0) + p["tokens"]

    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(final.suffix + ".tmp")
    print(f"склеиваю {len(parts)} шардов, {human(total_tokens)} токенов -> {tmp}",
          flush=True)
    with open(tmp, "wb") as dst:
        for p in parts:
            src_path = Path(p["path"])
            with open(src_path, "rb") as src:
                shutil.copyfileobj(src, dst, length=64 << 20)
            print(f"  + {src_path.name}: {human(p['tokens'])}", flush=True)
    if final.exists() and final.stat().st_size == total_tokens * 2:
        tmp.unlink()
    else:
        os.replace(tmp, final)
    if final.stat().st_size != total_tokens * 2:
        raise SystemExit(f"размер {final.stat().st_size} != tokens*2 "
                         f"{total_tokens * 2}")

    meta = {
        "tokens": total_tokens,
        "written": written,
        "group_tokens": group_tokens,
        "target": (
            int(11_000_000_000 * scale)
            + int(TARGET_CODE_TOKENS * scale)
            + int(TARGET_ENWIKI_TOKENS * scale)
        ),
        "target_groups": {
            "ru": int(11_000_000_000 * scale),
            "code": int(TARGET_CODE_TOKENS * scale),
            "enwiki": int(TARGET_ENWIKI_TOKENS * scale),
        },
        "vocab_size": load_corpus_tokenizer(tokenizer).get_vocab_size(),
        "tokenizer": tokenizer,
        "format": "uint16 LE, EOS=2",
        "seed": None,
        "shards": [p["path"] for p in parts],
        "parts": parts,
    }
    atomic_json(Path(str(final) + ".meta.json"), meta)
    atomic_json(out_dir / "meta.json", meta)
    if link:
        lp = Path(link)
        if lp.is_symlink() or lp.exists():
            if lp.resolve() != final.resolve():
                print(f"симлинк {lp} уже существует — не трогаю", flush=True)
        else:
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.symlink_to(final.resolve())
    print(f"готово: {final} ({human(total_tokens)} токенов)", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Собрать code + enwiki и склеить trainmix-code.bin.")
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-code.json")
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--final", type=Path, default=FINAL_DEFAULT)
    ap.add_argument("--link", default="data/ru/trainmix-code.bin")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-chars", type=int, default=120_000)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", default=None,
                    help="через запятую языки и/или enwiki")
    ap.add_argument("--skip-errors", action="store_true")
    ap.add_argument("--no-combine", action="store_true")
    ap.add_argument("--combine-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_corpus_tokenizer(args.tokenizer)
    eos = tok.token_to_id("</s>")
    assert eos is not None

    wanted = None if not args.only else {
        x.strip() for x in args.only.split(",") if x.strip()}

    if not args.combine_only:
        weights = lang_weights()
        results = {}
        for lang in LANG_META:
            if wanted and lang not in wanted and "code" not in wanted:
                continue
            target = max(1, int(TARGET_CODE_TOKENS * args.scale * weights[lang]))
            print(f"[code/{lang}] цель {human(target)}", flush=True)
            st = write_code_lang(lang, target, out_dir, tok, eos, args)
            if st["tokens"] < target:
                # допускаем небольшой недобор (<=1%) из-за округления/конца
                # шардов, но предупреждаем; большой недобор — ошибка данных
                if st["tokens"] < int(target * 0.99):
                    raise SystemExit(
                        f"[code/{lang}] не хватило данных: {st['tokens']:,} "
                        f"< цель {target:,} (докачайте шарды)")
                print(f"[code/{lang}] ВНИМАНИЕ: небольшой недобор "
                      f"{st['tokens']:,} < цель {target:,} "
                      f"({(target - st['tokens']) / target * 100:.3f}%)",
                      flush=True)
            results[f"code/{lang}"] = st
        if not wanted or "enwiki" in wanted:
            target = max(1, int(TARGET_ENWIKI_TOKENS * args.scale))
            print(f"[enwiki] цель {human(target)}", flush=True)
            st = write_enwiki(target, out_dir, tok, eos, args)
            if st["tokens"] < target:
                if st["tokens"] < int(target * 0.99):
                    raise SystemExit(
                        f"[enwiki] не хватило данных: {st['tokens']:,} "
                        f"< цель {target:,}")
                print(f"[enwiki] ВНИМАНИЕ: небольшой недобор "
                      f"{st['tokens']:,} < цель {target:,}", flush=True)
            results["enwiki"] = st
        print("итог code/enwiki:", flush=True)
        for name, r in results.items():
            print(f"  {name:18s} {human(r['tokens'])}", flush=True)

    if not args.no_combine:
        combine(out_dir, args.final, args.link, args.tokenizer, args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
