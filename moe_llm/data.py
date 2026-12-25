"""Данные: чтение ru-корпусов, нормализация, токенизация, mmap-датасет.

Источники для старого сборщика `tools/build_corpus.py` (все — только русский):
  * FineWeb2-HQ rus_Cyrl — локальные parquet (читаем только колонку text);
  * vypivshiy/habr      — arrow-шарды (text_markdown);
  * wikimedia/wikipedia 20231101.ru — arrow-шарды (text).

Полный trainmix-math (FineWeb2, Librusec, Taiga, Wikipedia, Habr + math_synth)
собирается `tools/build_mix.py`.

Токенизация в uint16: vocab 65536 id'ов помещается, 2 байта/токен.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    trainers,
)

# ---------- пути (только ru) ----------
FW2_SNAPSHOT = Path(
    "data/huggingface/hub/datasets--epfml--FineWeb2-HQ/snapshots/"
    "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e/rus_Cyrl"
)
HABR_DIR = Path(
    "data/huggingface/datasets/vypivshiy___habr/default/0.0.0/"
    "e90ec64d309db79e4f4eecf419343940a815e451"
)
WIKI_DIR = Path(
    "data/huggingface/datasets/wikimedia___wikipedia/20231101.ru/0.0.0/"
    "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
)


@dataclass
class SourceSpec:
    name: str
    weight: float  # доля потока при сборке корпуса
    enabled: bool = True


DEFAULT_SOURCES = [
    SourceSpec("fw2_ru", 0.55),
    SourceSpec("habr", 0.25),
    SourceSpec("wiki_ru", 0.20),
]


# ---------- нормализация и фильтры ----------
_WS_RE = re.compile(r"[ \t\u00a0\u200b\u200c\u200d\ufeff]+")
_NL_RE = re.compile(r"\n{3,}")
_CYR = re.compile(r"[а-яёА-ЯЁ]")


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


def passes_filter(text: str, min_chars: int = 240, max_chars: int = 120_000) -> bool:
    if not (min_chars <= len(text) <= max_chars):
        return False
    # доля кириллицы: источник должен быть реально русским
    if len(_CYR.findall(text)) < max(40, 0.06 * len(text)):
        return False
    # отсеиваем простыни ссылок
    lines = text.split("\n")
    if len(lines) > 8 and sum(ln.startswith("http") for ln in lines) > 0.5 * len(lines):
        return False
    return True


# ---------- итераторы сырого текста ----------
def iter_parquet_text(snapshot: Path, shuffle_files: bool = True,
                      seed: int = 0) -> Iterator[str]:
    files = sorted(snapshot.glob("*.parquet"))
    if shuffle_files:
        random.Random(seed).shuffle(files)
    for fp in files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.metadata.num_row_groups):
            col = pf.read_row_group(rg, columns=["text"]).column("text")
            for chunk in col.chunks:
                for s in chunk.to_pylist():
                    if s:
                        yield s


def _iter_arrow_dir(d: Path, col: str) -> Iterator[str]:
    for fp in sorted(d.glob("*.arrow")):
        # cache-*.arrow — кэш вычислений datasets, схема другая: пропускаем
        if fp.name.startswith("cache-"):
            continue
        with pa.memory_map(str(fp), "r") as mm:
            reader = pa.ipc.open_stream(mm)
            if col not in reader.schema.names:
                continue
            for batch in reader:
                arr = batch.column(col)
                # RecordBatch.column -> Array, Table.column -> ChunkedArray
                chunks = arr.chunks if hasattr(arr, "chunks") else [arr]
                for chunk in chunks:
                    for s in chunk.to_pylist():
                        if s:
                            yield s


def iter_habr() -> Iterator[str]:
    yield from _iter_arrow_dir(HABR_DIR, "text_markdown")


def iter_wiki() -> Iterator[str]:
    yield from _iter_arrow_dir(WIKI_DIR, "text")


SOURCE_ITERS = {
    "fw2_ru": lambda: iter_parquet_text(FW2_SNAPSHOT),
    "habr": iter_habr,
    "wiki_ru": iter_wiki,
}


# ---------- токенизатор ----------
SPECIALS = ["<unk>", "<s>", "</s>", "<pad>"]


def build_bpe(corpus: Iterator[str], vocab_size: int, out_path: str,
              progress: bool = True) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=progress,
        min_frequency=2,
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(out_path)
    return tok


def load_tokenizer(path: str) -> Tokenizer:
    tok = Tokenizer.from_file(path)
    tok.decoder = decoders.ByteLevel()
    return tok


def load_corpus_tokenizer(path: str) -> Tokenizer:
    """Токенизатор для сборки корпусов: спецтокены не перехватывают текст.

    В обычном `tokenizers` записи `special=True` из added_tokens совпадают с
    буквальными `<s>`/`</s>`/`<pad>`/`<unk>` в тексте даже при
    `add_special_tokens=False`, из-за чего код с такими строками теряет байты
    и может получить лишний EOS. Для корпусов убираем только special-записи
    из added_tokens, оставляя их id в vocab (EOS добавляется явно). Декодер и
    обычные added-токены (операторы/ключевые слова/отступы) сохраняются.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw["added_tokens"] = [
        a for a in raw.get("added_tokens", []) if not a.get("special", False)
    ]
    tok = Tokenizer.from_str(json.dumps(raw, ensure_ascii=False))
    tok.decoder = decoders.ByteLevel()
    return tok


# ---------- сборка токенизированного корпуса ----------
def tokenize_corpus(tok: Tokenizer, sources: list[SourceSpec], out_prefix: str,
                    target_tokens: int, seed: int = 0,
                    docs_per_pull: int = 64, log_every: int = 5_000_000) -> None:
    """Интерливинг источников по весам в единый uint16-поток.

    Формат: <prefix>.bin (uint16 LE) + <prefix>.meta.json.
    Документ добавляется с EOS (</s>) в конце — разделитель последовательностей.
    """
    out_bin = Path(out_prefix + ".bin")
    out_bin.parent.mkdir(parents=True, exist_ok=True)

    enabled = [s for s in sources if s.enabled]
    total_w = sum(s.weight for s in enabled)
    budgets = {s.name: int(target_tokens * s.weight / total_w) for s in enabled}
    written = {s.name: 0 for s in enabled}
    eos = tok.token_to_id("</s>")
    assert eos is not None

    rng = random.Random(seed)
    active = {s.name: SOURCE_ITERS[s.name]() for s in enabled}
    weights = {s.name: s.weight / total_w for s in enabled}

    total_done = 0
    next_log = log_every
    with open(out_bin, "wb") as f:
        while active and total_done < target_tokens:
            name = rng.choices(list(active), [weights[n] for n in active])[0]
            it = active[name]
            # набираем пачку документов из источника
            docs: list[str] = []
            while len(docs) < docs_per_pull:
                try:
                    raw = next(it)
                except StopIteration:
                    del active[name]
                    break
                t = normalize(raw)
                if passes_filter(t):
                    docs.append(t)
            if not docs:
                continue
            ids: list[int] = []
            for enc in tok.encode_batch(docs, add_special_tokens=False):
                ids.extend(enc.ids)
                ids.append(eos)
            # не выходим за бюджет источника
            room = budgets[name] - written[name]
            if len(ids) > room:
                # обрезаем по границам документов
                cut, acc = 0, 0
                for i, tok_id in enumerate(ids):
                    acc += 1
                    if tok_id == eos:
                        if acc > room:
                            break
                        cut = i + 1
                ids = ids[:cut]
            if not ids:
                del active[name]
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            f.write(arr.tobytes())
            written[name] += len(ids)
            total_done += len(ids)
            if total_done >= next_log:
                print(f"записано {total_done / 1e6:.1f}M токенов", flush=True)
                next_log += log_every

    meta = {
        "tokens": total_done,
        "written": written,
        "target": target_tokens,
        "vocab_size": tok.get_vocab_size(),
    }
    Path(out_prefix + ".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"корпус готов: {total_done / 1e9:.3f}B токенов -> {out_bin}")


# ---------- mmap-датасет ----------
class MmapDataset:
    """Случайные окна seq_len+1 из uint16-корпуса."""

    def __init__(self, bin_path: str, seq_len: int):
        self.path = bin_path
        self.seq_len = seq_len
        self._arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self._n = max(0, len(self._arr) - seq_len - 1)

    def __len__(self) -> int:
        return self._n

    def random_block(self, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
        start = rng.randrange(0, self._n)
        w = self._arr[start : start + self.seq_len + 1].astype(np.int64)
        return w[:-1], w[1:]
