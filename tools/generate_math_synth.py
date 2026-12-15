#!/usr/bin/env python3
"""Генерация русскоязычных учебных примеров по математике через llama.cpp.

Скрипт обращается к OpenAI-совместимому серверу llama.cpp
(/v1/chat/completions), генерирует разнообразные связные учебные материалы
(разобранные задачи, объяснения понятий, доказательства, серии примеров) и
дописывает их в JSONL. Формат JSONL:

    {"id": 0, "topic": "...", "level": "...", "format": "...",
     "seed": 123, "content": "...", "completion_tokens": 321, ...}

Генерация возобновляемая: уже записанные документы читаются при старте,
дубликаты по тексту пропускаются.

Пример:

    .venv/bin/python tools/generate_math_synth.py --max-docs 600
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_llm.data import normalize  # noqa: E402

RAW_DEFAULT = Path("data/raw/math_synth/math_synth.jsonl")
BASE_URL_DEFAULT = "http://127.0.0.1:9931/v1"

SYSTEM_PROMPT = (
    "Ты — опытный русскоязычный преподаватель математики и автор учебных "
    "пособий. Ты пишешь понятные, математически корректные учебные материалы "
    "на русском языке. Все вычисления и выводы должны быть верными, "
    "условия — самодостаточными. Пиши обычным текстом без Markdown "
    "(не используй #, **, *, ``` и LaTeX-команды вроде \\frac или \\sqrt). "
    "Для математических выражений используй обычные символы и Unicode: "
    "+ − × ÷ = ≠ ≈ < > ≤ ≥ ± ∓ · / ² ³ √ ∫ ∂ ∑ ∏ lim ∞ π e sin cos tg log ln "
    "∈ ∉ ⊆ ⊂ ∪ ∩ ∅ ∀ ∃ ⇒ ⇔ → ↔ ∧ ∨ ¬ ⊕ ≡ mod |. "
    "Ответ должен быть законченным: не обрывай решение на полуслове."
)

# Темы покрывают школьную программу, олимпиадные сюжеты и начала высшей
# математики; это даёт модели разнообразный набор понятий и символов.
TOPICS = [
    "арифметика натуральных и целых чисел, порядок действий",
    "обыкновенные дроби: сложение, вычитание, умножение, деление",
    "десятичные дроби и действия с ними",
    "проценты, доли и задачи на проценты",
    "отношения, пропорции и масштаб",
    "среднее арифметическое и задачи на среднее",
    "простые и составные числа, разложение на множители",
    "НОД и НОК, делимость, признаки делимости",
    "степени с натуральным и целым показателем, свойства степеней",
    "одночлены и многочлены, формулы сокращённого умножения",
    "квадратные уравнения, теорема Виета, дискриминант",
    "биквадратные, дробно-рациональные и иррациональные уравнения",
    "линейные уравнения с параметром",
    "системы линейных уравнений: подстановка и сложение",
    "системы нелинейных уравнений",
    "неравенства и метод интервалов",
    "линейные и квадратичные неравенства, системы неравенств",
    "неравенства с модулем",
    "координатная прямая, абсолютная величина, расстояние",
    "декартова плоскость, уравнения прямой и окружности",
    "функции, графики, преобразования графиков",
    "линейная и квадратичная функции, вершина параболы",
    "степень, корни, дробно-рациональные функции",
    "показательные уравнения и неравенства",
    "логарифмы и логарифмические уравнения и неравенства",
    "тригонометрические тождества и преобразования выражений",
    "тригонометрические уравнения и отбор корней",
    "тригонометрические функции, графики, свойства",
    "прямоугольный треугольник, теорема Пифагора",
    "произвольный треугольник: синусы, косинусы, площади",
    "четырёхугольники: параллелограмм, трапеция, ромб",
    "окружность, вписанные и центральные углы, касательные",
    "вписанные и описанные многоугольники",
    "подобие фигур и отношение площадей",
    "объёмы и площади поверхностей многогранников",
    "тела вращения: цилиндр, конус, шар",
    "координаты и векторы на плоскости",
    "векторы и скалярное произведение в пространстве",
    "арифметическая прогрессия",
    "геометрическая прогрессия, бесконечная убывающая прогрессия",
    "текстовые задачи на движение, скорость и время",
    "задачи на совместную работу и производительность",
    "задачи на смеси, сплавы и концентрации",
    "задачи на возраст, покупки и бытовую экономику",
    "комбинаторика: перестановки, размещения, сочетания",
    "классическая вероятность и независимые события",
    "элементы статистики, дисперсия, таблицы данных",
    "элементы математической логики и высказывания",
    "теория множеств: объединения, пересечения, дополнения",
    "булева алгебра: конъюнкция, дизъюнкция, отрицание, импликация",
    "математическая индукция",
    "пределы последовательностей и функций",
    "непрерывность и исследование функций",
    "производная, правила дифференцирования, касательная",
    "применение производной: экстремумы и наибольшие значения",
    "неопределённый интеграл и таблица первообразных",
    "определённый интеграл и площадь криволинейной трапеции",
    "числовые ряды и признаки сходимости",
    "дифференциальные уравнения с разделяющимися переменными",
    "матрицы, определители, действия с матрицами",
    "системы линейных уравнений методом Гаусса и Крамера",
    "линейные пространства, базис, ранг матрицы",
    "собственные векторы и собственные значения",
    "комплексные числа, алгебраическая и тригонометрическая форма",
    "аналитическая геометрия: прямая, плоскость, расстояние",
    "кривые второго порядка: эллипс, гипербола, парабола",
    "пределы, эквивалентности и правило Лопиталя",
    "частные производные и экстремумы функций двух переменных",
    "кратные интегралы и замена переменных",
    "численные методы: приближённые вычисления и погрешности",
    "олимпиадная задача на инвариант или раскраску",
    "олимпиадная задача на чётность и делимость",
    "олимпиадная задача по геометрии с нестандартной конструкцией",
    "доказательство неравенства алгебраическими преобразованиями",
    "задача на оценку и пример (наибольшее/наименьшее значение)",
    "диофантовы уравнения и целочисленные решения",
    "функциональные уравнения и свойства симметрии",
    "теория графов: степени вершин, связность, пути",
    "элементы теории чисел: сравнения по модулю",
]

LEVELS = [
    "5–6 класс",
    "7–8 класс",
    "9 класс",
    "10–11 класс",
    "1–2 курс вуза",
    "олимпиадный уровень",
]

FORMATS = [
    "Разобранная задача с полным пошаговым решением, проверкой и ответом",
    "Объяснение нового понятия с определением, свойствами и двумя примерами",
    "Доказательство или вывод формулы с пояснением каждого шага",
    "Серия из трёх коротких однотипных примеров с решениями и общим правилом",
    "Прикладная задача из реальной жизни с моделью, решением и интерпретацией ответа",
    "Задача, в которой сначала приведено решение с типичной ошибкой, затем найди ошибку, исправь её и получи верный ответ",
    "Сравнение двух способов решения одной задачи и вывод, какой способ удобнее",
    "Задача повышенной трудности с идеей, подробным решением и проверкой",
]

USER_TEMPLATE = (
    "Составь один самостоятельный русскоязычный учебный материал по математике.\n"
    "Тема: {topic}.\n"
    "Уровень: {level}.\n"
    "Формат: {fmt}.\n"
    "Ориентир по объёму: 170–280 слов (примерно 1000–1800 знаков).\n"
    "Вариант №{variant}, случайное зерно {seed}: придумай новые конкретные "
    "числа, условия и примеры, не повторяй шаблонные формулировки.\n"
    "Требования: текст только на русском языке; из латиницы допустимы только "
    "математические переменные и стандартные обозначения (sin, cos, tg, log, "
    "ln, lim, max, min, mod). Условие должно быть полностью понятным без "
    "внешних ссылок; все вычисления проверены; в конце явно дан ответ или "
    "вывод. Не используй Markdown и LaTeX. Если это разобранная задача, "
    "отдели шаги решения абзацами или нумерацией. Начни сразу с "
    "содержательного заголовка или условия, без фраз вроде «Конечно, вот». "
    "Проверь соответствие материала указанной теме, уровню и формату."
)

CYR_RE = re.compile(r"[А-Яа-яЁё]")
LAT_RE = re.compile(r"[A-Za-z]")
LAT_WORD_RE = re.compile(r"(?<![A-Za-z])[a-z]{4,}(?![A-Za-z])")
ALLOWED_LAT = {
    "sin", "cos", "tg", "ctg", "log", "ln", "lim", "max", "min", "mod",
    "exp", "det", "arcsin", "arccos", "arctg", "sqrt", "gcd", "lcm", "rank",
}
BAD_RE = re.compile(
    r"(?:\*\*|```|\\frac|\\sqrt|\\text|\\begin\{|\\end\{|https?://|"
    r"извините|не могу|как языковая модель)",
    re.IGNORECASE,
)
MD_HEAD_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")


class HTTPError(RuntimeError):
    pass


def post_json(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        raise HTTPError(f"HTTP {e.code}: {body}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise HTTPError(f"{type(e).__name__}: {e}") from e


def get_model(base_url: str, timeout: float) -> str:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models",
                                    timeout=timeout) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        models = d.get("data") or []
        if models:
            return models[0]["id"]
    except Exception:
        pass
    return "local"


def make_prompt(rng: random.Random, index: int) -> tuple[str, dict]:
    topic = TOPICS[(index * 13 + rng.randrange(len(TOPICS))) % len(TOPICS)]
    level = rng.choice(LEVELS)
    fmt = rng.choice(FORMATS)
    variant = index + 1
    seed = rng.randrange(1, 2**31 - 1)
    prompt = USER_TEMPLATE.format(
        topic=topic, level=level, fmt=fmt, variant=variant, seed=seed,
    )
    meta = {"topic": topic, "level": level, "format": fmt, "seed": seed}
    return prompt, meta


def clean_content(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = MD_HEAD_RE.sub("", text)
    text = text.replace("**", "").replace("__", "")
    text = normalize(text)
    return text.strip()


def validate_content(text: str) -> str | None:
    """Вернуть причину отказа или None, если документ подходит."""
    if len(text) < 350:
        return "too short"
    if len(text) > 16_000:
        return "too long"
    if BAD_RE.search(text):
        return "bad pattern (markdown/latex/refusal)"
    latin_words = [w for w in LAT_WORD_RE.findall(text)
                   if w.lower() not in ALLOWED_LAT]
    if latin_words:
        return "foreign latin words"
    cyr = len(CYR_RE.findall(text))
    lat = len(LAT_RE.findall(text))
    if cyr < 120 or cyr < 0.35 * max(1, cyr + lat):
        return "not enough Russian"
    dig = sum(ch.isdigit() for ch in text)
    if dig < 4 and not any(s in text for s in "∫∑√∈∪∩∀∃"):
        return "not enough math content"
    return None


def text_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_existing(path: Path) -> tuple[list[dict], set[str], int]:
    records: list[dict] = []
    hashes: set[str] = set()
    total_tokens = 0
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                content = rec.get("content")
                if not isinstance(content, str) or not content:
                    continue
                records.append(rec)
                hashes.add(text_hash(content))
                total_tokens += int(rec.get("completion_tokens", 0))
    return records, hashes, total_tokens


def generate_one(base_url: str, model: str, prompt: str, rng: random.Random,
                 max_tokens: int, timeout: float) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": rng.uniform(0.65, 0.95),
        "top_p": 0.92,
        "repeat_penalty": 1.03,
        "max_tokens": max_tokens,
        "stream": False,
    }
    data = post_json(base_url.rstrip("/") + "/chat/completions", payload, timeout)
    if "choices" not in data:
        raise HTTPError(f"unexpected response: {str(data)[:300]}")
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    return content, {
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "finish_reason": choice.get("finish_reason"),
    }


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Генерация русскоязычных математических примеров.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--base-url", default=BASE_URL_DEFAULT)
    ap.add_argument("--model", default="", help="имя модели (по умолчанию из /models)")
    ap.add_argument("--out", type=Path, default=RAW_DEFAULT)
    ap.add_argument("--max-docs", type=int, default=500)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="остановиться после N сгенерированных токенов (0 — без лимита)")
    ap.add_argument("--max-seconds", type=float, default=0,
                    help="остановиться через N секунд (0 — без лимита)")
    ap.add_argument("--request-max-tokens", type=int, default=900)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--stop-file", type=Path, default=None,
                    help="мягко остановиться, если файл появится")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    records, hashes, total_tokens = load_existing(args.out)
    model = args.model or get_model(args.base_url, args.timeout)
    if args.max_docs and len(records) >= args.max_docs:
        print(f"уже готово {len(records)} документов (цель {args.max_docs})",
              flush=True)
        return 0

    rng = random.Random(args.seed + len(records) * 1000003)
    print(f"llama.cpp: {args.base_url}, модель: {model}", flush=True)
    print(f"старт: документов {len(records)}, токенов {total_tokens}, "
          f"цель {args.max_docs} док. / {args.max_tokens or '∞'} ток.", flush=True)

    t0 = time.time()
    start_docs = len(records)
    start_tokens = total_tokens
    attempts = 0
    failures = 0
    rej_reasons: dict[str, int] = {}

    with args.out.open("a", encoding="utf-8") as out_f:
        while True:
            if args.max_docs and len(records) >= args.max_docs:
                break
            if args.max_tokens and total_tokens >= args.max_tokens:
                break
            if args.max_seconds and time.time() - t0 >= args.max_seconds:
                break
            if args.stop_file and args.stop_file.exists():
                print("найден stop-file — останавливаюсь", flush=True)
                break

            attempts += 1
            index = len(records)
            prompt, meta = make_prompt(rng, index)
            try:
                raw, info = generate_one(
                    args.base_url, model, prompt, rng,
                    args.request_max_tokens, args.timeout,
                )
            except HTTPError as e:
                failures += 1
                print(f"[retry] {e}", flush=True)
                if failures > 20:
                    print("слишком много ошибок сервера — выхожу", flush=True)
                    return 1
                time.sleep(min(60.0, 2.0 * failures))
                continue
            failures = 0

            if info.get("finish_reason") == "length":
                rej_reasons["length"] = rej_reasons.get("length", 0) + 1
                time.sleep(0.2)
                continue
            content = clean_content(raw)
            reason = validate_content(content)
            if reason:
                rej_reasons[reason] = rej_reasons.get(reason, 0) + 1
                time.sleep(0.2)
                continue
            h = text_hash(content)
            if h in hashes:
                rej_reasons["duplicate"] = rej_reasons.get("duplicate", 0) + 1
                continue
            hashes.add(h)

            rec = {
                "id": index,
                "topic": meta["topic"],
                "level": meta["level"],
                "format": meta["format"],
                "seed": meta["seed"],
                "content": content,
                "chars": len(content),
                "completion_tokens": info["completion_tokens"],
                "prompt_tokens": info["prompt_tokens"],
                "created": int(time.time()),
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())
            records.append(rec)
            total_tokens += rec["completion_tokens"]

            done = len(records) - start_docs
            if done % args.log_every == 0 or done <= 3:
                dt = max(1e-6, time.time() - t0)
                gen_tokens = total_tokens - start_tokens
                rate = gen_tokens / dt
                left_docs = max(0, args.max_docs - len(records))
                eta = left_docs * dt / max(1, done) / 60
                print(
                    f"[{len(records)}/{args.max_docs}] {done} новых, "
                    f"{gen_tokens} ток., {rate:.1f} ток/с, "
                    f"ETA {eta:.1f} мин, отказов {sum(rej_reasons.values())}, "
                    f"попыток {attempts}",
                    flush=True,
                )

    dt = max(1e-6, time.time() - t0)
    stats = {
        "docs": len(records),
        "new_docs": len(records) - start_docs,
        "completion_tokens": total_tokens,
        "new_completion_tokens": total_tokens - start_tokens,
        "attempts": attempts,
        "rejections": rej_reasons,
        "seconds": round(dt, 1),
        "tokens_per_second": round((total_tokens - start_tokens) / dt, 2),
        "out": str(args.out),
        "model": model,
    }
    atomic_json(args.out.with_suffix(".stats.json"), stats)
    print("готово:", json.dumps(stats, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
