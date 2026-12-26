"""Утилиты SFT: токенизация пар prompt/response с маской лосса и mmap-датасет.

Формат упакованного SFT-корпуса:

  * ``<prefix>.tokens.bin`` — плоский поток uint16 id токенов;
  * ``<prefix>.mask.bin``   — uint8 на каждый токен: 1, если токен является
    целью (response или завершающий EOS), 0 — prompt/контекст без лосса;
  * ``<prefix>.meta.json``  — метаданные сборки (токенизатор, sha256,
    объёмы по источникам).

Документы разделяются EOS (``</s>``, id 2).  Для окна длины T:

    x = tokens[s : s+T]
    y[t] = tokens[s+t+1], если mask[s+t+1] == 1, иначе IGNORE_INDEX (-100)

Таким образом на prompt-токенах лосс не считается, а на response и
закрывающем EOS — считается.  Границы документов уже изолированы моделью по
``</s>`` (``mask_documents=True``), поэтому упаковка нескольких примеров в
один поток безопасна: после EOS следующий prompt не видит предыдущий пример.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np

IGNORE_INDEX = -100


# --------------------------------------------------------------- токенизация
def _encode(tokenizer, text: str) -> list[int]:
    enc = tokenizer.encode(text, add_special_tokens=False)
    return [int(i) for i in enc.ids]


def encode_sft_example(tokenizer, prompt: str, response: str, *,
                       eos_id: int = 2,
                       raw_lm: bool = False) -> tuple[list[int], list[int]]:
    """Вернуть (tokens, mask) для одного примера.

    Обычный SFT-пример: ``prompt`` с mask=0, ``response`` + EOS с mask=1.
    ``raw_lm=True``: токенизирует ``prompt + response`` (или ``prompt``, если
    response пуст) как обычный документ, все токены + EOS с mask=1.

    Токенизация полной строки ``prompt + response`` используется так же, как
    в бенчмарке при скоринге продолжений: если BPE сливает границу, ответ
    всё равно получает ровно те токены, которые модель видит при inference.
    """
    if raw_lm:
        text = prompt + (response or "")
        ids = _encode(tokenizer, text)
        if not ids:
            raise ValueError("пустой документ")
        ids.append(int(eos_id))
        return ids, [1] * len(ids)

    if not prompt:
        raise ValueError("пустой prompt")
    if not response:
        raise ValueError("пустой response")

    ctx_ids = _encode(tokenizer, prompt)
    if not ctx_ids:
        raise ValueError("prompt не дал токенов")
    full_ids = _encode(tokenizer, prompt + response)
    if (
        len(full_ids) > len(ctx_ids)
        and full_ids[: len(ctx_ids)] == ctx_ids
    ):
        resp_ids = full_ids[len(ctx_ids):]
    else:
        # Редкий случай: BPE перестроил границу. Используем ту же стратегию,
        # что и _split_continuation бенчмарка.
        resp_ids = _encode(tokenizer, response)
    if not resp_ids:
        raise ValueError("response не дал токенов")

    tokens = ctx_ids + resp_ids + [int(eos_id)]
    mask = [0] * len(ctx_ids) + [1] * (len(resp_ids) + 1)
    return tokens, mask


def tokenizer_fingerprint(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sft_paths(prefix: str | Path) -> tuple[Path, Path, Path]:
    p = Path(prefix)
    s = str(p)
    if s.endswith(".tokens.bin"):
        base = p.with_name(p.name[: -len(".tokens.bin")])
    else:
        base = p
    return (
        Path(str(base) + ".tokens.bin"),
        Path(str(base) + ".mask.bin"),
        Path(str(base) + ".meta.json"),
    )


# ------------------------------------------------------------------- writer
class SFTWriter:
    """Потоковая запись упакованного SFT-корпуса с атомарным финалом."""

    def __init__(
        self,
        out_prefix: str | Path,
        tokenizer,
        *,
        tokenizer_path: str | Path | None = None,
        eos_id: int = 2,
        max_example_tokens: int = 8192,
        flush_tokens: int = 1_000_000,
        seed: int = 1234,
        format_version: int = 1,
    ):
        self.tokenizer = tokenizer
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path else None
        if tokenizer_path and not Path(tokenizer_path).is_file():
            raise FileNotFoundError(f"нет токенизатора: {tokenizer_path}")
        self.eos_id = int(eos_id)
        self.max_example_tokens = int(max_example_tokens)
        self.flush_tokens = int(flush_tokens)
        self.seed = int(seed)
        self.format_version = int(format_version)

        self.out_prefix = Path(out_prefix)
        self.out_prefix.parent.mkdir(parents=True, exist_ok=True)
        self.tokens_path, self.mask_path, self.meta_path = sft_paths(
            self.out_prefix
        )
        self._tok_tmp = Path(str(self.tokens_path) + ".tmp")
        self._mask_tmp = Path(str(self.mask_path) + ".tmp")
        self._meta_tmp = Path(str(self.meta_path) + ".tmp")
        self._ftok = self._tok_tmp.open("wb")
        self._fmask = self._mask_tmp.open("wb")
        self._buf_tok: list[np.ndarray] = []
        self._buf_mask: list[np.ndarray] = []
        self._buf_len = 0
        self._closed = False

        self.total_tokens = 0
        self.supervised_tokens = 0
        self.examples = 0
        self.sources: dict[str, dict] = {}

    # ---- статистика ----
    def _src(self, name: str) -> dict:
        return self.sources.setdefault(name, {
            "examples": 0,
            "prompt_tokens": 0,
            "response_tokens": 0,
            "supervised_tokens": 0,
            "tokens": 0,
            "skipped_empty": 0,
            "skipped_too_long": 0,
        })

    # ---- запись ----
    def _append(self, ids: np.ndarray, mask: np.ndarray) -> None:
        if len(ids) != len(mask):
            raise ValueError("длины ids и mask не совпадают")
        if ids.size:
            self._buf_tok.append(ids)
            self._buf_mask.append(mask)
            self._buf_len += int(ids.size)
        if self._buf_len >= self.flush_tokens:
            self._flush()

    def _flush(self) -> None:
        if not self._buf_tok:
            return
        tok = np.concatenate(self._buf_tok).astype(np.uint16, copy=False)
        mask = np.concatenate(self._buf_mask).astype(np.uint8, copy=False)
        self._ftok.write(tok.tobytes())
        self._fmask.write(mask.tobytes())
        self.total_tokens += int(tok.size)
        self.supervised_tokens += int(np.count_nonzero(mask))
        self._buf_tok.clear()
        self._buf_mask.clear()
        self._buf_len = 0

    def add_example(self, prompt: str, response: str, source: str,
                    *, raw_lm: bool = False) -> bool:
        st = self._src(source)
        try:
            ids, mask = encode_sft_example(
                self.tokenizer, prompt, response, eos_id=self.eos_id,
                raw_lm=raw_lm,
            )
        except ValueError:
            st["skipped_empty"] += 1
            return False
        if len(ids) > self.max_example_tokens:
            st["skipped_too_long"] += 1
            return False
        arr_ids = np.asarray(ids, dtype=np.uint16)
        arr_mask = np.asarray(mask, dtype=np.uint8)
        self._append(arr_ids, arr_mask)
        n_prompt = int(np.count_nonzero(arr_mask == 0))
        n_sup = int(arr_mask.sum())
        st["examples"] += 1
        st["prompt_tokens"] += n_prompt
        st["response_tokens"] += int(len(ids) - n_prompt)
        st["supervised_tokens"] += n_sup
        st["tokens"] += int(len(ids))
        self.examples += 1
        return True

    def add_preencoded(self, ids: np.ndarray, mask: np.ndarray, source: str,
                       *, examples: int = 0) -> None:
        """Добавить уже токенизированный фрагмент (например, replay LMs)."""
        ids = np.asarray(ids, dtype=np.uint16)
        mask = np.asarray(mask, dtype=np.uint8)
        if len(ids) != len(mask):
            raise ValueError("длины ids и mask не совпадают")
        if not len(ids):
            return
        st = self._src(source)
        self._append(ids, mask)
        st["examples"] += int(examples)
        st["tokens"] += int(len(ids))
        st["supervised_tokens"] += int(np.count_nonzero(mask))
        self.examples += int(examples)

    def close(self) -> dict:
        if self._closed:
            raise RuntimeError("SFTWriter уже закрыт")
        self._closed = True
        try:
            self._flush()
            self._ftok.flush()
            self._fmask.flush()
        finally:
            self._ftok.close()
            self._fmask.close()

        if self.total_tokens <= 0:
            for p in (self._tok_tmp, self._mask_tmp):
                p.unlink(missing_ok=True)
            raise RuntimeError("SFT-датасет пустой")

        vocab = None
        try:
            vocab = int(self.tokenizer.get_vocab_size())
        except Exception:
            try:
                vocab = max(
                    int(v) for v in self.tokenizer.get_vocab().values()
                ) + 1
            except Exception:
                pass
        meta = {
            "format": "sft-packed-v1",
            "version": self.format_version,
            "tokenizer": self.tokenizer_path,
            "tokenizer_sha256": tokenizer_fingerprint(self.tokenizer_path),
            "vocab_size": vocab,
            "eos_token_id": self.eos_id,
            "tokens_file": str(self.tokens_path),
            "mask_file": str(self.mask_path),
            "tokens": int(self.total_tokens),
            "supervised_tokens": int(self.supervised_tokens),
            "examples": int(self.examples),
            "max_example_tokens": self.max_example_tokens,
            "seed": self.seed,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sources": self.sources,
        }
        self._meta_tmp.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._tok_tmp.replace(self.tokens_path)
        self._mask_tmp.replace(self.mask_path)
        self._meta_tmp.replace(self.meta_path)
        return meta

    def abort(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._ftok.close()
                self._fmask.close()
            finally:
                self._tok_tmp.unlink(missing_ok=True)
                self._mask_tmp.unlink(missing_ok=True)
                self._meta_tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- mmap dataset
class SFTMmapDataset:
    """Окна seq_len+1 из tokens/mask с -100 на несупервизорных позициях."""

    def __init__(self, tokens_path: str | Path, mask_path: str | Path,
                 seq_len: int):
        self.tokens_path = Path(tokens_path)
        self.mask_path = Path(mask_path)
        self.seq_len = int(seq_len)
        if self.seq_len < 1:
            raise ValueError("seq_len должен быть >= 1")
        self._tokens = np.memmap(
            self.tokens_path, dtype=np.uint16, mode="r"
        )
        self._mask = np.memmap(self.mask_path, dtype=np.uint8, mode="r")
        if len(self._tokens) != len(self._mask):
            raise ValueError(
                f"размер tokens ({len(self._tokens)}) != mask "
                f"({len(self._mask)}): {self.tokens_path} / {self.mask_path}"
            )
        self._n = max(0, len(self._tokens) - self.seq_len - 1)
        if self._n <= 0:
            raise ValueError(
                f"SFT-корпус короче seq_len+2: {len(self._tokens)} токенов, "
                f"seq_len={self.seq_len}"
            )
        self.path = str(self.tokens_path)

    def __len__(self) -> int:
        return self._n

    def random_block(self, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
        """Случайное окно; стараемся не возвращать окно без единой цели."""
        x = y = None
        for _ in range(16):
            start = rng.randrange(0, self._n)
            x = self._tokens[start:start + self.seq_len].astype(np.int64)
            tgt = self._tokens[start + 1:start + self.seq_len + 1].astype(
                np.int64
            )
            m = self._mask[start + 1:start + self.seq_len + 1]
            if m.any():
                y = np.where(m != 0, tgt, IGNORE_INDEX).astype(np.int64)
                return x, y
        # В корпусе почти нет супервизорных токенов (или не повезло 16 раз):
        # возвращаем последнее окно как есть.
        m = self._mask[start + 1:start + self.seq_len + 1]
        tgt = self._tokens[start + 1:start + self.seq_len + 1].astype(np.int64)
        y = np.where(m != 0, tgt, IGNORE_INDEX).astype(np.int64)
        return x, y
