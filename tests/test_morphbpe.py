"""MorphBPE: сегментация, запрет merge через границы морфем, формат JSON.

Только CPU и крошечный синтетический корпус; реальный токенизатор не обучается.
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tokenizers import (  # noqa: E402
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    trainers,
)

from build_tokenizer_code import (  # noqa: E402
    build_code_tokenizer,
    check_token_lists,
)
from morphbpe import (  # noqa: E402
    MORPH_BOUNDARY,
    MorphBPE,
    RussianMorphSegmenter,
    load_surface_lexicon,
)


def test_segmenter():
    seg = RussianMorphSegmenter()
    words = [
        "привет", "структура", "переписывать", "нейросетевых",
        "пользователь", "токенизатор", "арестовывавшую", "ёжик",
    ]
    for word in words:
        parts = seg.segments(word)
        assert len(parts) >= 1 and all(parts), (word, parts)
        assert "".join(parts) == word, (word, parts)

    # регистр сохраняется
    upper = "ПЕРЕПИСЫВАТЬ"
    assert "".join(seg.segments(upper)) == upper
    assert seg.mark_word(upper).replace(MORPH_BOUNDARY, "") == upper

    # проверенные границы: не режем корень «привет» и отделяем окончание
    assert seg.segments("привет") == ["привет"]
    assert seg.segments("структура") == ["структур", "а"]

    text = "Привет, mir 123! структура\n"
    marked = seg.mark_text(text)
    assert MORPH_BOUNDARY in marked
    assert marked.replace(MORPH_BOUNDARY, "") == text
    print("OK: эвристическая сегментация русских слов")


def test_lexicon_projection():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "morph.tsv"
        path.write_text(
            "привет\tпри+вет\n"
            "арестовывавшую\tарест @@овать @@ывать @@вший @@ую\n"
            "битая\tбитая+лишнее\n",
            encoding="utf-8",
        )
        lex, kept, skipped = load_surface_lexicon(path)
        assert kept == 2 and skipped == 1, (kept, skipped)
        assert lex["привет"] == ["при", "вет"]
        parts = lex["арестовывавшую"]
        assert len(parts) >= 2 and all(parts)
        assert "".join(parts) == "арестовывавшую", parts
    print("OK: словарь сегментации + проекция SIGMORPHON-морфов")


def _standard_bpe(corpus, vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
        min_frequency=2,
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    return tok


def test_no_cross_morpheme_merge():
    corpus = ["абв " * 50]
    vocab_size = 320
    # граница между «аб» и «в»: обычный BPE склеит всё слово,
    # MorphBPE обязан остановиться на границе морфем
    seg = RussianMorphSegmenter(lexicon={"абв": ["аб", "в"]},
                                use_heuristic=False)
    base = _standard_bpe(corpus, vocab_size)
    base_ids = base.encode("абв", add_special_tokens=False).ids
    assert len(base_ids) == 1, base_ids

    morph = MorphBPE(
        vocab_size=vocab_size,
        specials=["<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        segmenter=seg,
        min_frequency=2,
        show_progress=False,
    )
    tok = morph.train(corpus)
    ids = tok.encode("абв", add_special_tokens=False).ids
    assert len(ids) >= 2, ids
    assert tok.decode(ids) == "абв"

    # в финальном JSON нет морфемного Split и служебного маркера
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "morph.json"
        tok.save(str(path))
        data = json.loads(path.read_text(encoding="utf-8"))
        pretoks = data["pre_tokenizer"]["pretokenizers"]
        assert [p["type"] for p in pretoks] == ["Digits", "ByteLevel"], pretoks
        raw = path.read_text(encoding="utf-8")
        assert MORPH_BOUNDARY not in raw
        loaded = Tokenizer.from_file(str(path))
        assert loaded.decode(
            loaded.encode("абв и ещё", add_special_tokens=False).ids
        ) == "абв и ещё"
    print("OK: MorphBPE не склеивает морфемы, JSON совместим с BPE")


def test_default_plain_code_tokenizer():
    """По умолчанию build_code_tokenizer — обычный BPE без MorphBPE."""
    corpus = [
        "def foo(x):\n    return x + 1\n" * 40,
        "абв абв абв 0123 αβγ ∫∑\n" * 40,
    ]
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "plain-code.json"
        tok = build_code_tokenizer(
            iter(corpus), vocab_size=1024, out_path=str(path),
            progress=False, use_morph=False)
        ids = tok.encode("абв", add_special_tokens=False).ids
        assert len(ids) == 1, ids  # обычный BPE склеивает морфемы
        assert tok.decode(ids) == "абв"
        for s in ["    ", "\n    ", "struct", "α", "∫"]:
            got = tok.encode(s, add_special_tokens=False).ids
            assert len(got) == 1 and tok.decode(got) == s, (s, got)
        data = json.loads(path.read_text(encoding="utf-8"))
        types = [p["type"] for p in data["pre_tokenizer"]["pretokenizers"]]
        assert types == ["Digits", "ByteLevel"], types
        assert MORPH_BOUNDARY not in path.read_text(encoding="utf-8")
    print("OK: code tokenizer по умолчанию — plain BPE (без MorphBPE)")


def main():
    check_token_lists()
    test_segmenter()
    test_lexicon_projection()
    test_no_cross_morpheme_merge()
    test_default_plain_code_tokenizer()
    print("ALL OK: MorphBPE")


if __name__ == "__main__":
    main()
