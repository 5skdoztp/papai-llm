"""Токенизатор для сборки корпусов и сохранение отступов в коде (CPU)."""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from build_mix import _split_target, _trim_to_eos  # noqa: E402
from build_tokenizer_code import build_code_tokenizer  # noqa: E402
from code_corpus import chunk_code  # noqa: E402
from moe_llm.data import load_corpus_tokenizer  # noqa: E402


def test_special_literals_roundtrip():
    corpus = [
        "def f(x):\n    if x < 3:\n        return '<s> </s> <pad> <unk>'\n" * 40,
        "русский текст 123 αβγ ∫∑\\n" * 40,
    ]
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "tok.json"
        build_code_tokenizer(
            iter(corpus), vocab_size=1024, out_path=str(path),
            progress=False, use_morph=False)
        tok = load_corpus_tokenizer(str(path))
        # id спецтокенов остались на месте, EOS добавляется явно
        assert tok.token_to_id("</s>") == 2
        assert tok.token_to_id("<s>") == 1
        text = "x = '<s>'\ny = '</s> <pad> <unk>'\n"
        ids = tok.encode(text, add_special_tokens=False).ids
        assert 0 not in ids and 1 not in ids and 2 not in ids and 3 not in ids, ids
        assert tok.decode(ids) == text
        # обычный load_tokenizer по-прежнему трактует <s> как спецтокен
        from tokenizers import Tokenizer
        plain = Tokenizer.from_file(str(path))
        assert 1 in plain.encode(text, add_special_tokens=False).ids
    print("OK: буквальные спецтокены в коде не теряются при сборке корпуса")


def test_chunk_code_preserves_text():
    lines = "".join(f"    line {i} = {i}\n" for i in range(1000))
    chunks = chunk_code(lines, max_chars=500)
    assert len(chunks) > 1
    assert "".join(chunks) == lines
    assert all(0 < len(c) <= 500 for c in chunks)
    # пробелы/табы/пустые строки не нормализуются
    src = "def f():\n\tif True:\n\t\treturn 1  \n\n"
    assert chunk_code(src, max_chars=100) == [src]
    print("OK: chunk_code сохраняет отступы, табы и переводы строк")


def test_part_target_and_eos_trim():
    # сумма целей частей ровно равна общей цели
    parts = [_split_target(10, 3, i) for i in range(3)]
    assert parts == [4, 3, 3] and sum(parts) == 10
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "x.bin"
        # документы: [5, EOS], [6, 7, EOS], [8, 9, EOS]
        arr = np.array([5, 2, 6, 7, 2, 8, 9, 2], dtype=np.uint16)
        path.write_bytes(arr.tobytes())
        tokens, removed = _trim_to_eos(path, 6)
        assert (tokens, removed) == (5, 1)
        assert np.fromfile(path, dtype=np.uint16).tolist() == [5, 2, 6, 7, 2]
        tokens, removed = _trim_to_eos(path, 5)
        assert (tokens, removed) == (5, 0)
    print("OK: деление цели на части и обрезка по EOS")


def main():
    test_special_literals_roundtrip()
    test_chunk_code_preserves_text()
    test_part_target_and_eos_trim()
    print("ALL OK: corpus tokenizer")


if __name__ == "__main__":
    main()
