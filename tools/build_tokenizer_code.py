#!/usr/bin/env python3
"""Собрать code-aware BPE-токенизатор с расширенным набором символов.

По умолчанию обучение идёт обычным byte-level BPE (MorphBPE отключён).
Для воспроизводимости старых экспериментов можно явно включить MorphBPE
флагом `--morph`: тогда merge-пары не пересекают границы русских морфем
(`tools/morphbpe.py`), а инференс всё равно остаётся обычным BPE.

Отличия от `tools/build_tokenizer_math.py`:
  * морфемные границы по умолчанию не используются (обычный BPE);
  * сохранены все математические символы `MATH_SYMBOLS`;
  * добавлены недостающие составные операторы популярных языков
    (`CODE_SYMBOLS`);
  * добавлены ключевые слова (`CODE_KEYWORDS`) как AddedToken с
    `single_word=True`, чтобы `struct` не резал `my_struct`/`struct_ptr`;
  * добавлены все буквы греческого алфавита (`GREEK_LETTERS`);
  * добавлены токены отступов (`INDENT_TOKENS`).

Токенизатор ещё не обучен и никуда не подключён. Проверить только списки:

    .venv/bin/python tools/build_tokenizer_code.py --check

Собрать позже (для кодового корпуса отступы нельзя схлопывать
`normalize`-ом из `moe_llm.data` — нужен отдельный prepare):

    .venv/bin/python tools/build_tokenizer_code.py \
        --tokens 300000000 --out data/ru/bpe-64k-code.json

Для MorphBPE-режима: `--morph [--morph-lexicon path/to/morph.tsv]`.
Если передан `--morph-lexicon`, морфемная сегментация берётся из TSV
(`слово<TAB>морф1+морф2+...` или SIGMORPHON TSV); иначе используется
встроенная эвристика по русским аффиксам.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS))

from tokenizers import AddedToken, Tokenizer, decoders, models, trainers  # noqa: E402
from tokenizers.pre_tokenizers import ByteLevel, Digits, Sequence  # noqa: E402

from moe_llm.data import SPECIALS  # noqa: E402
from build_tokenizer_math import (  # noqa: E402
    MATH_SYMBOLS,
    _dedup,
    _finalize_colliding_symbols,
    interleaved_corpus,
    mix_weights,
)
from code_corpus import (  # noqa: E402
    TARGET_CODE_TOKENS,
    TARGET_ENWIKI_TOKENS,
    TARGET_RU_TOKENS,
    iter_enwiki_budget,
    iter_weighted_code,
    lang_weights,
)
from morphbpe import MorphBPE, RussianMorphSegmenter  # noqa: E402


# ---------------------------------------------------------------------------
# Дополнительные составные операторы (то, чего не было как одиночного токена)
# ---------------------------------------------------------------------------
CODE_SYMBOLS_MISSING = [
    # compound assignments
    "&=", "|=", "^=", "<<=", ">>=", "@=", "**=", "??=", "&&=", "||=", "..=",
    "&^", "&^=",
    # shifts / Java / JS / C++
    ">>>", ">>>=", "->*",
    # comments / quotes / Rust attributes / C preprocessor
    "/*", "*/", "?:", "<!--", '"""', "'''", "#[", "#!",
    "#include", "#define", "#ifdef", "#ifndef", "#else", "#elif", "#endif",
    "#pragma", "#error",
    # SQL
    "<>",
    # Shell
    "$(", "<<<", ";;&", "&>", ">&", "|&", "2>&1", "$?", "$@", "$#", "$*",
    # Haskell
    ">>=", "<=<", "<$>", "<*>", "|>", "<|",
]

# Операторы, которые в bpe-64k-math сейчас одиночные за счёт BPE-мерджей,
# а не AddedToken. Для нового токенизатора гарантируем их явно.
CODE_SYMBOLS_GUARANTEED = [
    "...", "..", "?.", "??", "##", "###", '""', "''", ".*", "${", ";;", "!!",
]

CODE_SYMBOLS = _dedup(CODE_SYMBOLS_MISSING + CODE_SYMBOLS_GUARANTEED)


# ---------------------------------------------------------------------------
# Ключевые слова, которые в bpe-64k-math были из 2-3 subword-токенов
# ---------------------------------------------------------------------------
CODE_KEYWORDS = [
    "struct", "impl", "fn", "void",
    "None", "True", "False",
    "async", "await", "yield", "lambda", "range",
    "printf", "console", "cout",
    "package", "func",
    "SELECT", "FROM", "WHERE",
    # варианты SQL в нижнем регистре
    "select", "from", "where",
]


# ---------------------------------------------------------------------------
# Греческий алфавит: 24 заглавные + 24 строчные + конечная сигма + варианты
# ---------------------------------------------------------------------------
GREEK_UPPER = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
GREEK_LOWER = "αβγδεζηθικλμνξοπρστυφχψω"
GREEK_FINAL_SIGMA = "ς"
GREEK_MATH_VARIANTS = "ϑϒϖϕϰϱϵ"
GREEK_LETTERS = _dedup(
    list(GREEK_UPPER + GREEK_LOWER)
    + [GREEK_FINAL_SIGMA]
    + list(GREEK_MATH_VARIANTS)
)


# ---------------------------------------------------------------------------
# Отступы: пробельные серии и перевод строки + частые отступы
# ---------------------------------------------------------------------------
INDENT_SPACES = [
    "  ",          # 2
    "    ",        # 4
    "      ",      # 6
    "        ",    # 8
    "            ",  # 12
    "                ",  # 16
    "                        ",  # 24
    "                                ",  # 32
]
INDENT_NEWLINE = [
    "\n  ", "\n    ", "\n        ", "\n            ", "\n                ",
]
INDENT_TABS = ["\t\t", "\t\t\t\t", "\n\t", "\n\t\t"]
INDENT_TOKENS = _dedup(INDENT_SPACES + INDENT_NEWLINE + INDENT_TABS)


def _added_specs() -> list[tuple[str, bool]]:
    """Пары (токен, single_word) для AddedToken без дублей."""
    symbol_tokens = _dedup(
        list(MATH_SYMBOLS) + CODE_SYMBOLS + GREEK_LETTERS + INDENT_TOKENS
    )
    alpha_set = set(ByteLevel.alphabet())
    specs: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for s in symbol_tokens:
        # Latin-1 символы из ByteLevel-алфавита (¬ ° ± · × ÷) добавляются
        # не как AddedToken, а как родные BPE-токены в _finalize_colliding_symbols.
        if s in alpha_set and not s.isascii():
            continue
        if s not in seen:
            seen.add(s)
            specs.append((s, False))
    for kw in CODE_KEYWORDS:
        if kw not in seen:
            seen.add(kw)
            specs.append((kw, True))
    return specs


def check_token_lists() -> None:
    """Проверки списков без обучения и без изменения файлов."""
    assert len(GREEK_UPPER) == 24, len(GREEK_UPPER)
    assert len(GREEK_LOWER) == 24, len(GREEK_LOWER)
    assert len(set(GREEK_LETTERS)) == len(GREEK_LETTERS)

    specs = _added_specs()
    contents = [c for c, _ in specs]
    assert len(contents) == len(set(contents)), "дубли в AddedToken"
    for s in contents:
        assert s, "пустой токен"
        assert s not in SPECIALS, s
    for kw in CODE_KEYWORDS:
        assert kw.isidentifier(), repr(kw)
        assert not any(ch.isspace() for ch in kw), repr(kw)

    for op in [
        "&=", "|=", "^=", "<<=", ">>=", "@=", "/*", "*/", ">>>", ">>>=",
        "??=", "&&=", "||=", "**=", "..=", "&^", "#[", "#!", "<>", "?:",
        "#include", "$(", "<<<", "2>&1", "<!--", '"""', "'''", "<$>",
    ]:
        assert op in CODE_SYMBOLS, op
    for kw in ["struct", "impl", "fn", "void", "None", "True", "False",
               "async", "await", "yield", "lambda", "range", "printf",
               "console", "cout", "package", "func", "SELECT", "FROM", "WHERE"]:
        assert kw in CODE_KEYWORDS, kw
    for s in ["  ", "    ", "        ", "\n    ", "\n        ", "\t\t"]:
        assert s in INDENT_TOKENS, repr(s)

    print(f"ok: added_tokens={len(specs)}, "
          f"math_symbols={len(MATH_SYMBOLS)}, code_symbols={len(CODE_SYMBOLS)}, "
          f"keywords={len(CODE_KEYWORDS)}, greek={len(GREEK_LETTERS)}, "
          f"indent={len(INDENT_TOKENS)}")


def build_code_tokenizer(corpus, vocab_size: int, out_path: str,
                         progress: bool = True,
                         segmenter: RussianMorphSegmenter | None = None,
                         use_morph: bool = False,
                         ) -> Tokenizer:
    """Обучить code-aware BPE (по умолчанию без MorphBPE) и проверить его."""
    check_token_lists()

    alphabet = ByteLevel.alphabet()
    alpha_set = set(alphabet)

    symbol_tokens = _dedup(
        list(MATH_SYMBOLS) + CODE_SYMBOLS + GREEK_LETTERS + INDENT_TOKENS
    )
    colliding = [s for s in symbol_tokens if s in alpha_set and not s.isascii()]
    added_specs = _added_specs()

    # Резервируем слоты и под AddedToken, и под коллидирующие Latin-1 символы.
    reserve = len(added_specs) + len(colliding)
    train_vocab = vocab_size - len(SPECIALS) - reserve
    if train_vocab <= len(SPECIALS) + len(alphabet):
        raise SystemExit("vocab_size слишком мал")

    if use_morph:
        if segmenter is None:
            segmenter = RussianMorphSegmenter()
        morph = MorphBPE(
            vocab_size=train_vocab + len(SPECIALS),
            specials=SPECIALS,
            initial_alphabet=alphabet,
            segmenter=segmenter,
            min_frequency=2,
            show_progress=progress,
        )
        tok = morph.train(corpus)
    else:
        tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
        tok.pre_tokenizer = Sequence([
            Digits(individual_digits=True),
            ByteLevel(add_prefix_space=False),
        ])
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=train_vocab + len(SPECIALS),
            special_tokens=SPECIALS,
            initial_alphabet=alphabet,
            min_frequency=2,
            show_progress=progress,
        )
        tok.train_from_iterator(corpus, trainer=trainer)

    tok.add_tokens([
        AddedToken(s, special=False, normalized=False, single_word=is_kw)
        for s, is_kw in added_specs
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

    bad = []
    for s in _dedup(symbol_tokens + CODE_KEYWORDS + colliding):
        ids = tok.encode(s, add_special_tokens=False).ids
        if len(ids) != 1 or tok.decode(ids) != s:
            bad.append((s, ids, tok.decode(ids)))
    if bad:
        raise SystemExit(f"токены не одиночные/не декодируются: {bad[:10]}")

    vocab = tok.get_vocab()
    if max(vocab.values()) >= 65536:
        raise SystemExit(f"id токена >= 65536: {max(vocab.values())}")

    return tok




# Группы обучающей смеси токенизатора: те же доли, что и в итоговом корпусе
# (RU ~11B, code ~5B, en-wiki ~1B). Байт/токен нужен только для пересчёта
# бюджета символов при сэмплировании.
MIX_GROUPS = ("ru", "code", "enwiki")
MIX_TOKENS = {
    "ru": TARGET_RU_TOKENS,
    "code": TARGET_CODE_TOKENS,
    "enwiki": TARGET_ENWIKI_TOKENS,
}
# Замерено на held-out сэмплах новой code-aware токенизацией (символов/токен):
# RU 4.23, code (по нормированным долям языков) 2.73, en-wiki 3.28.
CHARS_PER_TOKEN = {"ru": 4.23, "code": 2.73, "enwiki": 3.28}


def mixed_tokenizer_corpus(budget_tokens: int, qmin: float = 0.5,
                           seed: int = 1234,
                           stats: dict | None = None):
    """Интерливинг RU (trainmix) + code (по языкам) + en-wiki по долям."""
    total_w = sum(MIX_TOKENS.values())
    tok_targets = {
        name: budget_tokens * MIX_TOKENS[name] / total_w
        for name in MIX_GROUPS
    }
    char_budgets = {
        name: int(tok_targets[name] * CHARS_PER_TOKEN[name])
        for name in MIX_GROUPS
    }
    ru_stats: dict = {}
    code_stats: dict = {}
    wiki_stats: dict = {}
    gen_map = {
        "ru": interleaved_corpus(
            char_budgets["ru"], qmin=qmin, seed=seed, stats=ru_stats),
        "code": iter_weighted_code(
            char_budgets["code"], split="train", seed=seed + 100,
            stats=code_stats),
        "enwiki": iter_enwiki_budget(
            char_budgets["enwiki"], split="train", seed=seed + 200,
            stats=wiki_stats),
    }
    active = dict(gen_map)
    rng = random.Random(seed + 17)
    weights = {name: MIX_TOKENS[name] / total_w for name in MIX_GROUPS}
    while active:
        name = rng.choices(list(active), [weights[n] for n in active])[0]
        try:
            doc = next(active[name])
        except StopIteration:
            del active[name]
            continue
        if stats is not None:
            stats[name] = stats.get(name, 0) + len(doc)
        yield doc
    if stats is not None:
        stats["ru_sources"] = ru_stats
        stats["code_langs"] = code_stats
        stats["enwiki_chars"] = wiki_stats.get("enwiki_chars", 0)
        stats["_char_targets"] = char_budgets
        stats["_token_targets"] = tok_targets


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Собрать code-aware BPE-токенизатор (math+code символы).")
    ap.add_argument("--check", action="store_true",
                    help="только проверить списки токенов, не обучать")
    ap.add_argument("--tokens", type=int, default=500_000_000,
                    help="примерный объём выборки в токенах (RU+code+enwiki)")
    ap.add_argument("--vocab", type=int, default=65536)
    ap.add_argument("--out", default="data/ru/bpe-64k-code.json")
    ap.add_argument("--quality-threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--morph", action="store_true",
                    help="включить MorphBPE (по умолчанию обычный BPE без морфов)")
    ap.add_argument("--morph-lexicon", default=None,
                    help="TSV со словарной сегментацией (только с --morph)")
    ap.add_argument("--no-morph-heuristic", action="store_true",
                    help="не использовать эвристику для слов вне словаря (--morph)")
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    if args.check:
        check_token_lists()
        return 0

    segmenter = None
    if args.morph:
        if args.morph_lexicon is None and args.no_morph_heuristic:
            print("warning: без --morph-lexicon и без эвристики морфемной "
                  "сегментации не будет; обучение выродится в обычный BPE",
                  file=sys.stderr)
        segmenter = RussianMorphSegmenter.from_file(
            args.morph_lexicon, use_heuristic=not args.no_morph_heuristic)
    else:
        if args.morph_lexicon is not None or args.no_morph_heuristic:
            print("warning: --morph-lexicon/--no-morph-heuristic игнорируются "
                  "без --morph", file=sys.stderr)

    stats: dict = {}
    gen = mixed_tokenizer_corpus(
        args.tokens, qmin=args.quality_threshold, seed=args.seed, stats=stats)
    tok = build_code_tokenizer(
        gen, args.vocab, args.out, progress=not args.no_progress,
        segmenter=segmenter, use_morph=args.morph)

    print(f"токенизатор сохранён: {args.out}")
    print(f"vocab={tok.get_vocab_size()} (<= {args.vocab}), "
          f"morph={'on' if args.morph else 'off'}")
    tg = stats.get("_token_targets", {})
    total_chars = sum(stats.get(n, 0) for n in MIX_GROUPS) or 1
    total_tokens = sum(MIX_TOKENS.values()) or 1
    est_tokens = {name: stats.get(name, 0) / CHARS_PER_TOKEN[name]
                  for name in MIX_GROUPS}
    est_total = sum(est_tokens.values()) or 1
    for name in MIX_GROUPS:
        chars = stats.get(name, 0)
        print(f"  {name:8s} {chars/1e6:8.1f}M симв. "
              f"({chars/total_chars*100:5.1f}% факт / "
              f"{MIX_TOKENS[name]/total_tokens*100:5.1f}% цель, "
              f"~{est_tokens[name]/est_total*100:5.1f}% ток. ~"
              f"{est_tokens[name]/1e6:.1f}M)")
    ru_stats = stats.get("ru_sources", {})
    ru_total = sum(ru_stats.get(n, 0) for n in mix_weights()) or 1
    for name, w in mix_weights().items():
        chars = ru_stats.get(name, 0)
        print(f"    ru/{name:11s} {chars/1e6:8.1f}M симв. "
              f"({chars/ru_total*100:5.1f}% / {w*100:5.1f}%)")
    code_stats = stats.get("code_langs", {})
    code_total = sum(code_stats.get(n, 0) for n in lang_weights()) or 1
    for name, w in lang_weights().items():
        chars = code_stats.get(name, 0)
        print(f"    code/{name:10s} {chars/1e6:8.1f}M симв. "
              f"({chars/code_total*100:5.1f}% / {w*100:5.1f}%)")
    print(f"  enwiki   {stats.get('enwiki_chars', 0)/1e6:8.1f}M симв.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
