#!/usr/bin/env python3
"""Собрать BPE-токенизатор для trainmix: только одиночные цифры + мат. символы.

Отличия от старого `tools/build_tokenizer.py` (data/ru/bpe-64k.json):
  * обучающая выборка берётся из всех 6 источников trainmix в тех же долях
    (fw2 / librusec / taiga_books / taiga_news / wiki / habr), а не из старых
    3 источников;
  * pre-tokenizer `Digits(individual_digits=True)` перед ByteLevel — в словаре
    нет токенов, склеивающих несколько цифр; каждая цифра 0..9 — отдельный
    pretoken/token;
  * после BPE добавляются математические символы (интегралы, корни, логика,
    множества, отношения, стрелки и т.п.): большинство как AddedToken, а
    Latin-1 символы, совпадающие с byte-char из ByteLevel (¬ ° ± · × ÷),
    через родной BPE-токен из байтов UTF-8, чтобы декодирование было
    без потерь. Все они кодируются одним токеном.

Идентификаторы спецтокенов сохраняются прежними:
    <unk>=0, <s>=1, </s>=2, <pad>=3.
Итоговый vocab <= --vocab (65536), поэтому корпус остаётся uint16 LE,

    .venv/bin/python tools/build_tokenizer_math.py \
        --tokens 300000000 --out data/ru/bpe-64k-math.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_mix as bm  # noqa: E402
from tokenizers import AddedToken, Tokenizer, decoders, models, trainers  # noqa: E402
from tokenizers.pre_tokenizers import ByteLevel, Digits, Sequence  # noqa: E402

from moe_llm.data import SPECIALS  # noqa: E402


# Математические символы/операции, которые должны быть одиночными токенами.
# База — таблица математических символов (ru.wikipedia / руни.рф) +
# обычные дополнения для интегралов/корней/логики/множеств/стрелок/операций.
MATH_SYMBOLS = [
    # --- ASCII-операции и пунктуация (из таблицы; односимвольные уже есть
    #     в ByteLevel-алфавите, multi-char добавляются как отдельные токены) ---
    "!", '"', "'", "(", ")", "*", "+", ",", "-", ".", "/", ":",
    "<", "=", ">", "[", "\\", "]", "{", "|", "}", "^", "~",
    "%", "_", "&", "?",
    # составные операции/сравнения из языков формул и программ
    "<=", ">=", "==", "!=", "===", "!==", "~=", ":=", "::",
    "=>", "<=>", "->", "<-", "<->", "-->", "<--", "|->",
    "**", "//", "+=", "-=", "*=", "/=", "%=", "++", "--",
    "<<", ">>", "&&", "||",
    # --- арифметика / операторы ---
    "−", "±", "∓", "×", "÷", "·", "∙", "∗", "∕", "⁄", "∖",
    "∘", "∔", "∸", "∷", "‰",
    # --- корни, степени, суммы/произведения, анализ ---
    "√", "∛", "∜", "∑", "∏", "∐", "∂", "∇", "∆", "Δ", "∞", "∝",
    "∫", "∬", "∭", "∮", "∯", "∰", "ℏ", "ℓ", "℘", "ℑ", "ℜ", "ℵ",
    "′", "″", "‴", "°", "∠", "∟", "⊿", "△", "□", "○", "●", "∎",
    # --- логика / булевы операции ---
    "∧", "∨", "¬", "⊕", "⊻", "⊼", "⊽", "⊤", "⊥",
    "∀", "∃", "∄", "∴", "∵", "⋀", "⋁",
    # --- множества ---
    "∈", "∉", "∊", "∋", "∌", "∍", "∅", "⌀", "∖",
    "∪", "∩", "⋃", "⋂", "⊎", "⊂", "⊃", "⊆", "⊇",
    "⊄", "⊅", "⊈", "⊉", "⊊", "⊋", "⊏", "⊐", "⋐", "⋑",
    "⊲", "⊳",
    "∁", "℘",
    # --- отношения / сравнения ---
    "≠", "≡", "≢", "≤", "≥", "⩽", "⩾", "≦", "≧", "≈", "≉",
    "≃", "≅", "≍", "∼", "≪", "≫", "≺", "≻", "≼", "≽",
    "≝", "≔", "≜", "∣", "∤", "∥", "∦", "≀",
    # --- стрелки ---
    "←", "↑", "→", "↓", "↔", "↕", "↖", "↗", "↘", "↙",
    "↚", "↛", "↜", "↝", "↞", "↟", "↠", "↡", "↢", "↣",
    "↤", "↥", "↦", "↧", "↨", "↩", "↪", "↫", "↬", "↭",
    "↮", "↯", "↰", "↱", "↲", "↳", "↴", "↵", "↶", "↷",
    "↺", "↻",
    "⇐", "⇑", "⇒", "⇓", "⇔", "⇕", "⇄", "⇅", "⇆", "⇇",
    "⇈", "⇉", "⇊", "⇋", "⇌", "⇍", "⇎", "⇏", "⇖", "⇗",
    "⇘", "⇙", "⇚", "⇛", "⇜", "⇝", "⇞", "⇟", "⇠", "⇡",
    "⇢", "⇣", "⇤", "⇥", "⇦", "⇧", "⇨", "⇩", "⇪",
    "⟶", "⟷", "⟸", "⟹", "⟺", "⟻", "⟼", "⟽", "⟾", "⟿",
    # --- алгебраические операторы / скобки / числовые множества ---
    "⊖", "⊗", "⊘", "⊙", "⊞", "⊟", "⊠", "⊡", "⊛",
    "⟨", "⟩", "‖", "⌊", "⌋", "⌈", "⌉", "⌜", "⌝", "⌞", "⌟",
    "…", "⋯", "⋮", "⋱",
    "ℕ", "ℤ", "ℚ", "ℝ", "ℂ", "ℍ", "ℙ",
    # знак < > и т.д. уже добавлены выше; спецтокены не трогаем
]


def _dedup(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in seq:
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


MATH_SYMBOLS = _dedup(MATH_SYMBOLS)
for _s in MATH_SYMBOLS:
    assert _s not in SPECIALS, _s
    assert not any(ch.isspace() for ch in _s), repr(_s)
    assert not any(ch.isdigit() for ch in _s), repr(_s)
    # обычные буквы не добавляем (математические ℕ/ℓ/℘ и т.п. — можно)
    assert not any(
        "a" <= ch.lower() <= "z" or "а" <= ch.lower() <= "я" or ch.lower() == "ё"
        for ch in _s
    ), repr(_s)


# Фактические доли trainmix.bin (из data/corpus/trainmix.bin.meta.json,
# блок written): fw2 45.2%, librusec 22.8%, taiga_books 12.4%,
# taiga_news 3.4%, wiki 11.7%, habr 4.4%.
TRAINMIX_WRITTEN = {
    "fw2": 5_000_407_142,
    "librusec": 2_530_032_120,
    "taiga_books": 1_370_837_351,
    "taiga_news": 380_740_278,
    "wiki": 1_300_026_064,
    "habr": 490_703_800,
}


def mix_weights() -> dict[str, float]:
    """Доли источников как в trainmix.bin."""
    total = sum(TRAINMIX_WRITTEN.values())
    return {k: v / total for k, v in TRAINMIX_WRITTEN.items()}


def _iter_prepared(files, iterator, max_chars: int, seed: int):
    files = list(files)
    random.Random(seed).shuffle(files)
    for fp in files:
        for raw in iterator(fp):
            for doc in bm.prepare(raw, max_chars):
                yield doc


def make_source_generators(qmin: float, seed: int) -> dict[str, object]:
    lib_seen: set[int] = set()

    def taiga_books():
        yield from _iter_prepared(
            bm.taiga_proza_files(), bm.iter_taiga, 60_000, seed + 3)

    def taiga_news():
        yield from _iter_prepared(
            bm.taiga_news_files(), bm.iter_taiga, 60_000, seed + 4)

    return {
        "fw2": lambda: _iter_prepared(
            bm.fw2_files(), lambda p: bm.iter_fw2(p, qmin), 120_000, seed + 1),
        "librusec": lambda: _iter_prepared(
            bm.librusec_files(),
            lambda p: bm.iter_librusec(p, lib_seen), 60_000, seed + 2),
        "taiga_books": taiga_books,
        "taiga_news": taiga_news,
        "wiki": lambda: _iter_prepared(
            bm.wiki_files(), lambda p: bm.iter_arrow_text(p, "text"),
            120_000, seed + 5),
        "habr": lambda: _iter_prepared(
            bm.habr_files(), lambda p: bm.iter_arrow_text(p, "text_markdown"),
            120_000, seed + 6),
    }


def interleaved_corpus(budget_chars: int, qmin: float = 0.5, seed: int = 0,
                       stats: dict | None = None):
    """Генератор документов с точными долями источников по символам.

    Каждый источник ограничен квотой budget_chars * weight; выборка идёт
    случайным интерливингом по весам, пока квоты не выбраны.
    """
    weights = mix_weights()
    gens = make_source_generators(qmin, seed)
    quotas = {name: int(budget_chars * w) for name, w in weights.items()}
    used = {name: 0 for name in weights}
    active = {name: gen() for name, gen in gens.items()}
    rng = random.Random(seed + 17)
    while active:
        name = rng.choices(list(active), [weights[n] for n in active])[0]
        try:
            doc = next(active[name])
        except StopIteration:
            del active[name]
            continue
        used[name] += len(doc)
        if stats is not None:
            stats[name] = stats.get(name, 0) + len(doc)
        yield doc
        if used[name] >= quotas[name]:
            del active[name]
    if stats is not None:
        stats["_quotas"] = quotas
        stats["_weights"] = weights


def _finalize_colliding_symbols(path: Path, vocab_size: int,
                                colliding: list[str]) -> Tokenizer:
    """Починить символы, чей unicode-char совпал с byte-char из ByteLevel.

    В GPT-2 byte-level алфавите часть Latin-1 символов (¬ ° ± · × ÷)
    одновременно является однобайтовым токеном ByteLevel. AddedToken с
    таким content переиспользует существующий byte-id, и ByteLevel-декодер
    превращает его в битый байт. Поэтому такие символы НЕ добавляем как
    AddedToken, а гарантируем для них родной BPE-токен из их UTF-8
    byte-level написания (например, ± -> "Â±") с высшим приоритетом merge.
    """
    from tokenizers.pre_tokenizers import ByteLevel as _ByteLevel

    d = json.loads(path.read_text(encoding="utf-8"))
    coll_set = set(colliding)
    # на случай старого прогона, где colliding успели попасть в added_tokens
    d["added_tokens"] = [
        a for a in d["added_tokens"] if a["content"] not in coll_set
    ]
    vocab = d["model"]["vocab"]
    merges = d["model"]["merges"]
    bl = _ByteLevel(add_prefix_space=False)
    old_max = max(vocab.values())

    missing: list[tuple[str, str]] = []
    for sym in colliding:
        pieces = bl.pre_tokenize_str(sym)
        if len(pieces) != 1:
            raise SystemExit(f"символ {sym!r} разбит ByteLevel на {pieces!r}")
        spell = pieces[0][0]
        if len(spell) != 2:
            raise SystemExit(f"неожиданное byte-level написание {sym!r}: {spell!r}")
        if spell in vocab:
            # родной BPE-токен уже выучен на корпусе (обычно с вариантом
            # с ведущим пробелом) — его merge-порядок не трогаем
            continue
        missing.append((sym, spell))

    if missing:
        # вставляем новые родные токены сразу после старого model-vocab
        # и сдвигаем id добавленных токенов, чтобы id остались непрерывными
        for i, (_sym, spell) in enumerate(missing):
            vocab[spell] = old_max + 1 + i
            merges.insert(0, [spell[0], spell[1]])
        shift = len(missing)
        for a in d["added_tokens"]:
            if a["id"] > old_max:
                a["id"] += shift

    used = set(vocab.values()) | {a["id"] for a in d["added_tokens"]}
    max_id = max(used)
    if used != set(range(max_id + 1)):
        raise SystemExit("id токенов не непрерывны после патча")
    if max_id + 1 > vocab_size:
        raise SystemExit(
            f"vocab {max_id + 1} > {vocab_size}: не хватило свободных слотов "
            f"под символы {[s for s, _ in missing]}")
    path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tok = Tokenizer.from_file(str(path))
    tok.decoder = decoders.ByteLevel()
    return tok


def build_math_tokenizer(corpus, vocab_size: int, out_path: str,
                         progress: bool = True) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tok.pre_tokenizer = Sequence([
        Digits(individual_digits=True),
        ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()

    alphabet = ByteLevel.alphabet()
    alpha_set = set(alphabet)
    # Символы из ByteLevel-алфавита (ASCII + часть Latin-1) уже есть как
    # байтовые токены; Latin-1 коллизии обрабатываем отдельно ниже.
    colliding = [s for s in MATH_SYMBOLS if s in alpha_set and not s.isascii()]
    added_symbols = [s for s in MATH_SYMBOLS if s not in alpha_set]

    # Спецтокены добавляет тренер (ids 0..3). Резервируем слоты под
    # добавляемые мат. символы, чтобы после add_tokens() итоговый размер
    # не превысил vocab_size.
    reserve = len(added_symbols)
    train_vocab = vocab_size - len(SPECIALS) - reserve
    if train_vocab <= len(SPECIALS) + len(alphabet):
        raise SystemExit("vocab_size слишком мал")

    trainer = trainers.BpeTrainer(
        vocab_size=train_vocab + len(SPECIALS),
        special_tokens=SPECIALS,
        initial_alphabet=alphabet,
        show_progress=progress,
        min_frequency=2,
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.add_tokens([
        AddedToken(s, special=False, normalized=False) for s in added_symbols
    ])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    tok = _finalize_colliding_symbols(out, vocab_size, colliding)

    size = tok.get_vocab_size()
    if size > vocab_size:
        raise SystemExit(f"vocab {size} > {vocab_size}")
    for sp, want in zip(SPECIALS, range(len(SPECIALS))):
        got = tok.token_to_id(sp)
        if got != want:
            raise SystemExit(f"спецтокен {sp}: id {got} != {want}")

    # Проверки инвариантов перед сохранением.
    # Важно: проверяем именно ASCII-цифры (ByteLevel-алфавит содержит
    # символы вроде ²/³ для байтов 0x80+ — они не цифры чисел).
    ascii_digits = set("0123456789")
    vocab = tok.get_vocab()
    if max(vocab.values()) >= 65536:
        raise SystemExit(f"id токена >= 65536: {max(vocab.values())}")
    bad_digits = [
        t for t in vocab
        if sum(ch in ascii_digits for ch in t) >= 2
        or (any(ch in ascii_digits for ch in t) and t not in ascii_digits)
    ]
    if bad_digits:
        raise SystemExit(f"в словаре есть multi-digit/смешанные токены: {bad_digits[:10]}")
    bad_math = []
    for s in MATH_SYMBOLS:
        ids = tok.encode(s, add_special_tokens=False).ids
        if len(ids) != 1 or tok.decode(ids) != s:
            bad_math.append((s, ids, tok.decode(ids)))
    if bad_math:
        raise SystemExit(f"мат. символы не одиночные/не декодируются: {bad_math[:10]}")

    return tok


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Собрать math-aware BPE-токенизатор на trainmix.")
    ap.add_argument("--tokens", type=int, default=300_000_000,
                    help="примерный объём выборки в токенах (символов/4)")
    ap.add_argument("--vocab", type=int, default=65536)
    ap.add_argument("--out", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--quality-threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    budget_chars = args.tokens * 4
    stats: dict = {}
    gen = interleaved_corpus(
        budget_chars, qmin=args.quality_threshold, seed=args.seed, stats=stats)
    tok = build_math_tokenizer(
        gen, args.vocab, args.out, progress=not args.no_progress)

    print(f"токенизатор сохранён: {args.out}")
    print(f"vocab={tok.get_vocab_size()} (<= {args.vocab}), "
          f"math-символов в списке {len(MATH_SYMBOLS)}")
    total = sum(stats[n] for n in mix_weights()) or 1
    for name in mix_weights():
        chars = stats.get(name, 0)
        print(f"  {name:12s} {chars/1e6:8.1f}M симв. "
              f"({chars/total*100:5.1f}% факт / "
              f"{mix_weights()[name]*100:5.1f}% цель)")
    print(f"всего обучено на ~{total/1e6:.0f}M символов "
          f"(~{total/4e6:.0f}M токенов)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
