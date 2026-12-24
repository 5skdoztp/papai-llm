#!/usr/bin/env python3
"""MorphBPE (morphology-aware BPE) для нового токенизатора.

Алгоритм из статьи "MorphBPE: A Morpho-Aware Tokenizer Bridging Linguistic
Complexity for Efficient LLM Training Across Morphologies" (arXiv:2502.00894):
обычный BPE, но при обучении запрещены merge-пары, пересекающие границы
морфем. Инференс остаётся стандартным BPE (как в статье).

Реализация на базе `tokenizers`: между морфемами при обучении вставляется
служебный маркер MORPH_BOUNDARY, а временный pre-tokenizer разрезает по нему
на отдельные pretoken-ы. Поэтому BPE не может склеить символы по разные
стороны границы. Перед сохранением маркерный Split убирается — итоговый JSON
совместим с обычным byte-level BPE из `moe_llm.data.load_tokenizer`.

Морфемная сегментация русских слов:
  * словарь поверхностной сегментации (TSV: `слово<TAB>морф1+морф2+...`,
    либо `слово<TAB>морф1 морф2 ...`, в том числе SIGMORPHON-формат с
    `@@`-префиксами; канонические морфы с чередованиями проецируются на
    поверхность слова);
  * если слова нет в словаре — эвристический разбор по русским приставкам,
    суффиксам, окончаниям и постфиксам (`-ся`, `-сь`).
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# Приватный символ-маркер границы морфемы. В обучающем корпусе не встречается;
# в финальный токенизатор/словарь не попадает (Split behavior="removed").
MORPH_BOUNDARY = "\ue000"

_CYR_WORD_RE = re.compile(r"[А-Яа-яЁё]+")


# ---------------------------------------------------------------------------
# Морфемная сегментация русского слова
# ---------------------------------------------------------------------------

# Частые приставки; длинные проверяются раньше коротких.
_RU_PREFIXES = sorted({
    "авиа", "авто", "агро", "анти", "архи", "без", "бес", "био", "вз", "взо",
    "вс", "всо", "вне", "внутри", "воз", "возо", "вос", "восо", "вы", "гипер",
    "де", "дез", "до", "за", "из", "изо", "ис", "квази", "кино", "контр",
    "космо", "лже", "меж", "между", "мета", "микро", "мини", "много", "моно",
    "на", "над", "надо", "нано", "не", "недо", "нейро", "ни", "низ", "низо",
    "нис", "об", "обез", "обес", "обо", "около", "от", "ото", "пере", "по",
    "под", "подо", "поли", "полу", "пост", "пра", "пред", "предо", "пре",
    "при", "про", "прото", "псевдо", "раз", "разо", "рас", "ре", "ретро",
    "роз", "рос", "со", "суб", "супер", "супра", "теле", "транс", "ультра",
    "экс", "электро", "этно", "видео", "аудио", "фото",
}, key=len, reverse=True)

# Частые окончания (флексии), от длинных к коротким.
_RU_ENDINGS = sorted({
    "иями", "ями", "ами", "ией", "ого", "его", "ому", "ему", "ыми", "ими",
    "ей", "ий", "ый", "ой", "ая", "яя", "ое", "ее", "ие", "ые", "ую", "юю",
    "ов", "ев", "ёв", "ам", "ям", "ах", "ях", "ом", "ем", "ым", "им", "ью",
    "ию", "ия", "ья", "ье", "ии", "ть", "и", "ы", "а", "я", "о", "е", "у",
    "ю",
}, key=len, reverse=True)

# Частые словообразовательные суффиксы/форманты, от длинных к коротким.
_RU_SUFFIXES = sorted({
    "ировать", "изовать", "изировать", "овать", "евать", "ывать", "ивать",
    "ать", "ять", "ить", "еть", "уть", "оть", "нуть", "ться",
    "вш", "вши", "енн", "онн", "нн", "ск", "лив", "чив", "овит", "еват",
    "ость", "есть", "изм", "ист", "ник", "щик", "чик", "ение", "ание",
    "яние", "тие", "ство", "тель", "итель", "ок", "ек", "ик", "ец", "иц",
    "ин", "ан", "ян", "ов", "ев", "н", "л", "ш",
}, key=len, reverse=True)

_RU_POSTFIXES = ("ся", "сь")


def _rule_segment(word: str) -> list[str]:
    """Эвристическая сегментация русской словоформы (lowercase).

    Возвращает части, конкатенация которых равна word. Если надёжно
    выделить аффиксы не удалось — возвращает [word].
    """
    n = len(word)
    if n < 4:
        return [word]

    start, end = 0, n

    prefixes: list[str] = []
    # Максимум одна приставка: цепочки коротких «приставок» часто
    # разрывают корень (например, не+по+нятн).
    for pref in _RU_PREFIXES:
        if not word.startswith(pref, start, end):
            continue
        rem = end - start - len(pref)
        if rem < 4:
            continue
        # Морфема в русском слове не может начинаться с ь/ъ.
        if word[start + len(pref)] in "ьъ":
            continue
        prefixes.append(pref)
        start += len(pref)
        break

    postfix = ""
    for pf in _RU_POSTFIXES:
        if end - start - len(pf) >= 3 and word.endswith(pf, start, end):
            postfix = pf
            end -= len(pf)
            break

    ending = ""
    if end - start >= 6:
        for endg in _RU_ENDINGS:
            if end - start - len(endg) >= 4 and word.endswith(endg, start, end):
                ending = endg
                end -= len(endg)
                break

    suffixes_rev: list[str] = []
    while end - start >= 6 and len(suffixes_rev) < 2:
        for suf in _RU_SUFFIXES:
            if end - start - len(suf) >= 4 and word.endswith(suf, start, end):
                suffixes_rev.append(suf)
                end -= len(suf)
                break
        else:
            break

    stem = word[start:end]
    parts = prefixes + ([stem] if stem else []) + list(reversed(suffixes_rev))
    if ending:
        parts.append(ending)
    if postfix:
        parts.append(postfix)
    if len(parts) < 2 or "".join(parts) != word or any(not p for p in parts):
        return [word]
    return parts


def _project_parts_to_surface(word: str, parts: list[str]) -> list[str]:
    """Спроецировать канонические морфы (SIGMORPHON) на поверхность слова.

    В SIGMORPHON морфы могут быть в словарной форме с чередованиями, поэтому
    их конкатенация не всегда совпадает со словоформой. Выравниваем
    каноническую строку с поверхностной и переносим границы морфем.
    """
    canon = "".join(parts)
    if canon == word:
        return parts

    sm = difflib.SequenceMatcher(None, canon, word, autojunk=False)
    # c2s[k] — позиция в слове, соответствующая границе k в canon.
    c2s: dict[int, int] = {0: 0, len(canon): len(word)}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        a, b = i2 - i1, j2 - j1
        if tag == "equal":
            for k in range(a + 1):
                c2s[i1 + k] = j1 + k
        elif tag == "replace":
            for k in range(a + 1):
                c2s[i1 + k] = j1 + ((k * b) // a if a else 0)
        elif tag == "delete":
            for k in range(a + 1):
                c2s[i1 + k] = j1
        elif tag == "insert":
            c2s[i1] = j2

    bounds: list[int] = []
    cpos = 0
    prev = 0
    for part in parts[:-1]:
        cpos += len(part)
        pos = c2s.get(cpos, prev)
        if pos >= len(word):
            break
        if pos > prev:
            bounds.append(pos)
            prev = pos

    pieces: list[str] = []
    prev = 0
    for pos in bounds + [len(word)]:
        pieces.append(word[prev:pos])
        prev = pos
    return pieces


def load_surface_lexicon(path: str | Path) -> tuple[dict[str, list[str]], int, int]:
    """Загрузить словарь поверхностной сегментации.

    Формат строки: `слово<TAB>морф1+морф2+...` или
    `слово<TAB>морф1 морф2 ...` (части могут иметь префикс `@@`, как в
    SIGMORPHON 2022). Если канонические морфы с чередованиями не
    склеиваются в слово, границы проецируются на поверхность слова.
    Неудачные строки пропускаются.

    Возвращает (lexicon, kept, skipped).
    """
    lexicon: dict[str, list[str]] = {}
    kept = skipped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                skipped += 1
                continue
            word = cols[0].strip().lower()
            raw = cols[1].strip()
            if "+" in raw and not any(ch.isspace() for ch in raw):
                parts = raw.split("+")
            else:
                parts = [p.lstrip("@") for p in raw.split()]
            parts = [p for p in parts if p]
            if len(parts) < 2 or not word:
                skipped += 1
                continue
            if "".join(parts) != word:
                parts = _project_parts_to_surface(word, parts)
            if len(parts) < 2 or any(not p for p in parts):
                skipped += 1
                continue
            lexicon[word] = parts
            kept += 1
    return lexicon, kept, skipped


class RussianMorphSegmenter:
    """Сегментатор русских слов: словарь + (опционально) эвристика."""

    def __init__(self, lexicon: dict[str, list[str]] | None = None,
                 use_heuristic: bool = True):
        self.lexicon = lexicon or {}
        self.use_heuristic = use_heuristic
        # lower(word) -> tuple длин морфем; лёгкий кэш для корпуса
        self._lens_cache: dict[str, tuple[int, ...]] = {}

    @classmethod
    def from_file(cls, path: str | Path | None = None,
                  use_heuristic: bool = True) -> "RussianMorphSegmenter":
        lexicon: dict[str, list[str]] = {}
        if path:
            lexicon, kept, skipped = load_surface_lexicon(path)
            print(f"morph-словарь: {path}: {kept} слов, пропущено {skipped}")
        return cls(lexicon=lexicon, use_heuristic=use_heuristic)

    def _lens(self, word: str) -> tuple[int, ...]:
        key = word.lower()
        lens = self._lens_cache.get(key)
        if lens is None:
            segs = self.lexicon.get(key)
            if segs is None or "".join(segs) != key:
                segs = _rule_segment(key) if self.use_heuristic else [key]
            lens = tuple(len(s) for s in segs)
            if not lens or sum(lens) != len(key) or any(ln <= 0 for ln in lens):
                lens = (len(key),)
            # Ограничиваем кэш, чтобы длинный корпус не раздувал память.
            if len(self._lens_cache) >= 500_000:
                self._lens_cache.clear()
            self._lens_cache[key] = lens
        return lens

    def segments(self, word: str) -> list[str]:
        # вернуть части в исходном регистре слова
        out: list[str] = []
        pos = 0
        for ln in self._lens(word):
            out.append(word[pos:pos + ln])
            pos += ln
        return out

    def mark_word(self, word: str) -> str:
        lens = self._lens(word)
        if len(lens) == 1:
            return word
        out: list[str] = []
        pos = 0
        for ln in lens:
            out.append(word[pos:pos + ln])
            pos += ln
        return MORPH_BOUNDARY.join(out)

    def mark_text(self, text: str) -> str:
        """Вставить MORPH_BOUNDARY между морфемами во всех русских словах."""
        if MORPH_BOUNDARY in text:
            raise ValueError(
                f"в корпусе встретился служебный символ {MORPH_BOUNDARY!r}")
        return _CYR_WORD_RE.sub(
            lambda m: self.mark_word(m.group(0)), text)


# ---------------------------------------------------------------------------
# MorphBPE-обучение поверх tokenizers BpeTrainer
# ---------------------------------------------------------------------------

class MorphBPE:
    """Обучение byte-level BPE с запретом merge через границы морфем."""

    def __init__(
        self,
        vocab_size: int,
        specials: list[str] | tuple[str, ...],
        initial_alphabet: list[str] | tuple[str, ...],
        segmenter: RussianMorphSegmenter,
        min_frequency: int = 2,
        show_progress: bool = True,
    ):
        self.vocab_size = vocab_size
        self.specials = list(specials)
        self.initial_alphabet = list(initial_alphabet)
        self.segmenter = segmenter
        self.min_frequency = min_frequency
        self.show_progress = show_progress
        self.tokenizer: Tokenizer | None = None

    @staticmethod
    def _make_pretokenizer(with_boundary: bool):
        parts = [pre_tokenizers.Digits(individual_digits=True)]
        if with_boundary:
            parts.append(pre_tokenizers.Split(
                pattern=MORPH_BOUNDARY, behavior="removed"))
        parts.append(pre_tokenizers.ByteLevel(add_prefix_space=False))
        return pre_tokenizers.Sequence(parts)

    def train(self, corpus) -> Tokenizer:
        tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
        # Временно режем слова по морфемным границам: это разные pretoken-ы,
        # поэтому BPE-мерджи не могут перейти границу морфемы.
        tok.pre_tokenizer = self._make_pretokenizer(with_boundary=True)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.specials,
            initial_alphabet=self.initial_alphabet,
            show_progress=self.show_progress,
            min_frequency=self.min_frequency,
        )
        marked = (self.segmenter.mark_text(text) for text in corpus)
        tok.train_from_iterator(marked, trainer=trainer)

        # Инференс — обычный BPE без морфемного Split (требование MorphBPE).
        tok.pre_tokenizer = self._make_pretokenizer(with_boundary=False)
        self.tokenizer = tok
        return tok
