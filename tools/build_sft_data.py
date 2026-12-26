#!/usr/bin/env python3
"""Собрать SFT-датасет (prompt/response + loss-mask) под math-токенизатор.

Датасет пишется в упакованном виде для ``SFTMmapDataset``:

  * ``sft.tokens.bin`` — uint16 id токенов (примеры разделены ``</s>``);
  * ``sft.mask.bin``   — uint8: 1 — response/EOS (loss), 0 — prompt;
  * ``sft.meta.json``  — статистика, sha256 токенизатора, объёмы по источникам;
  * ``sft.examples.jsonl`` — человекочитаемый аудит принятых примеров.

Источники подобраны так, чтобы не использовать eval-сплиты бенчмарка
(``tools/reasoning_bench.py``):

  * MERA: train-сплиты только rwsd/parus/rcb (у остальных бенчмарк берёт
    именно train/public_test);
  * MMLU EN: auxiliary_train + validation, с фильтром пересечений с test;
  * MMLU-RU: tar ``NLPCoreTeam/mmlu_ru`` -> data/ru/val_yandextranslated
    (dev/test не трогаем, dev используется в few-shot бенчмарка);
  * ARC-Challenge train (без пересечений с test), HellaSwag train,
    WinoGrande train (без пересечений с validation);
  * GSM8K EN/RU train (без test);
  * MBPP full train/validation с исключением task_id из MBPP+ test;
  * CodeAlpaca-20k и Magicoder-OSS-Instruct-75K (с фильтром точных
    совпадений решений/условий с HumanEval+/MBPP+);
  * локальный math_synth (raw-LM документы, все токены с loss).

Формат prompt/response совпадает с шаблонами бенчмарка, включая ведущий
пробел в continuation для MC/GSM8K — так токенизация и скоринг совпадают с
инференсом.

Примеры:

    # полная сборка
    .venv/bin/python tools/build_sft_data.py

    # быстрый смоук по 20 примеров на источник
    .venv/bin/python tools/build_sft_data.py --limit 20 \
        --out-dir /tmp/opencode/sft-smoke
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_llm.data import load_corpus_tokenizer  # noqa: E402
from moe_llm.sft import SFTWriter, sft_paths  # noqa: E402

MATH_SYNTH = Path("data/raw/math_synth/math_synth.jsonl")
DEFAULT_TOKENIZER = "data/ru/bpe-64k-math.json"
DEFAULT_OUT_DIR = "data/corpus/sft-math"
DEFAULT_OUT_PREFIX = "sft"

ALL_SOURCES = [
    "mera_rwsd", "mera_parus", "mera_rcb",
    "mmlu_en", "mmlu_ru",
    "arc", "hellaswag", "winogrande",
    "gsm8k_en", "gsm8k_ru", "math_synth",
    "mbpp", "codealpaca", "magicoder",
]

_CODE_FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)


def norm_text(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def norm_code(s: str) -> str:
    return " ".join(str(s).replace("\r\n", "\n").replace("\r", "\n").split())


def extract_code(text: str) -> str:
    """Достать содержимое первого markdown-блока кода (или весь текст)."""
    return extract_code_lang(text)[0]


def extract_code_lang(text: str, default_lang: str = "") -> tuple[str, str]:
    """Вернуть (код, язык из fence или default_lang)."""
    s = str(text or "").strip()
    m = _CODE_FENCE_RE.search(s)
    if m:
        lang = m.group(1).strip().lower() or default_lang
        return m.group(2).strip("\n"), lang
    return s, default_lang


def compose_mmlu_ru(subject: str, question: str,
                    choices: list[str]) -> str:
    header = (
        f"Ниже приведены вопросы по теме «{subject.replace('_', ' ')}». "
        "Выберите правильный вариант ответа A, B, C или D."
    )
    parts = [header, "", f"Вопрос: {question}"]
    for letter, c in zip("ABCD", choices):
        parts.append(f"{letter}. {c}")
    parts.append("Ответ:")
    return "\n".join(parts)


def compose_mmlu_en(subject: str, question: str,
                    choices: list[str]) -> str:
    header = (
        "The following are multiple choice questions (with answers) about "
        f"{subject.replace('_', ' ')}."
    )
    parts = [header, "", question]
    for letter, c in zip("ABCD", choices):
        parts.append(f"{letter}. {c}")
    parts.append("Answer:")
    return "\n".join(parts)


def compose_gsm8k(question: str, ru: bool) -> str:
    if ru:
        return f"Вопрос: {question}\nОтвет:"
    return f"Question: {question}\nAnswer:"


def compose_mera(row: dict) -> tuple[str, str, str] | None:
    """Вернуть (prompt, gold_choice, response) как в reasoning_bench."""
    inputs = row["inputs"]
    instructions = row["instruction"]
    if isinstance(inputs, dict):
        prompt = instructions.format_map(defaultdict(str, inputs))
    else:
        prompt = instructions.format(inputs=inputs)
    gold = str(row["outputs"]).strip()
    return prompt, gold, " " + gold


def iter_mera(argv, cfg: str, choices: list[str]):
    from datasets import load_dataset

    ds = load_dataset("ai-forever/MERA", cfg, split="train")
    n = len(ds)
    if argv.limit and argv.limit > 0:
        n = min(n, argv.limit)
    for i in range(n):
        row = ds[i]
        gold = str(row["outputs"]).strip()
        if gold not in choices:
            continue
        res = compose_mera(row)
        if res is None:
            continue
        prompt, _, response = res
        yield prompt, response, False


def iter_mmlu_en(argv, mmlu_test_q: set[str]):
    from datasets import load_dataset

    aux = load_dataset("cais/mmlu", "all", split="auxiliary_train")
    seen: set[str] = set()
    n = len(aux)
    if argv.limit and argv.limit > 0:
        n = min(n, argv.limit)
    for i in range(n):
        row = aux[i]
        q = str(row["question"])
        if norm_text(q) in mmlu_test_q:
            continue
        key = norm_text(q)
        if key in seen:
            continue
        seen.add(key)
        choices = list(row["choices"])
        if len(choices) != 4:
            continue
        # Длинные кейсы auxiliary_train (до 6.6k символов) дают 500+
        # prompt-токенов на один ответный токен и раздувают корпус; короткие
        # и средние вопросы ближе к формату бенчмарка и дешевле в обучении.
        if argv.mmlu_max_chars > 0 and (
            len(q) + sum(len(str(c)) for c in choices) > argv.mmlu_max_chars
        ):
            continue
        ans = int(row["answer"])
        if not 0 <= ans < 4:
            continue
        subject = str(row.get("subject") or "general knowledge")
        prompt = compose_mmlu_en(subject, q, choices)
        yield prompt, " " + "ABCD"[ans], False

    val = load_dataset("cais/mmlu", "all", split="validation")
    n = len(val)
    if argv.limit and argv.limit > 0:
        n = min(n, argv.limit)
    for i in range(n):
        row = val[i]
        q = str(row["question"])
        if norm_text(q) in mmlu_test_q:
            continue
        choices = list(row["choices"])
        if len(choices) != 4:
            continue
        ans = int(row["answer"])
        if not 0 <= ans < 4:
            continue
        subject = str(row["subject"])
        prompt = compose_mmlu_en(subject, q, choices)
        yield prompt, " " + "ABCD"[ans], False


def iter_mmlu_ru(argv, mmlu_test_q: set[str]):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    val = load_dataset("cais/mmlu", "all", split="validation")
    val_by_subj: dict[str, list[dict]] = defaultdict(list)
    for row in val:
        val_by_subj[str(row["subject"])].append(row)

    tar_path = hf_hub_download(
        "NLPCoreTeam/mmlu_ru", "data.tar.gz", repo_type="dataset"
    )
    emitted = 0
    with tarfile.open(tar_path) as tf:
        names = sorted(
            n for n in tf.getnames()
            if n.startswith("data/ru/val_yandextranslated/")
            and n.endswith(".csv")
        )
        for name in names:
            if argv.limit and argv.limit > 0 and emitted >= argv.limit:
                break
            subject = Path(name).name.split("_val_yandextranslated")[0]
            raw = tf.extractfile(name).read().decode("utf-8")
            rows = [r for r in csv.reader(io.StringIO(raw)) if len(r) >= 6]
            en_rows = val_by_subj.get(subject, [])
            aligned = len(en_rows) == len(rows)
            for idx, r in enumerate(rows):
                if argv.limit and argv.limit > 0 and emitted >= argv.limit:
                    break
                if aligned and norm_text(en_rows[idx]["question"]) in mmlu_test_q:
                    continue
                q, c0, c1, c2, c3, ans = r[:6]
                ans = ans.strip().upper()
                if ans not in "ABCD":
                    continue
                prompt = compose_mmlu_ru(subject, q, [c0, c1, c2, c3])
                yield prompt, " " + ans, False
                emitted += 1


def iter_arc(argv, leak_q: set[str]):
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    n = len(ds)
    if argv.limit and argv.limit > 0:
        n = min(n, argv.limit)
    for i in range(n):
        row = ds[i]
        if norm_text(row["question"]) in leak_q:
            continue
        texts = list(row["choices"]["text"])
        labels = [str(x) for x in row["choices"]["label"]]
        key = str(row["answerKey"])
        if key not in labels:
            continue
        gold = labels.index(key)
        prompt = f"Question: {row['question']}\nAnswer:"
        yield prompt, " " + str(texts[gold]), False


def iter_hellaswag(argv, leak_ctx: set[str]):
    from datasets import load_dataset

    ds = load_dataset("Rowan/hellaswag", split="train")
    n = len(ds)
    if argv.limit and argv.limit > 0:
        n = min(n, argv.limit)
    for i in range(n):
        row = ds[i]
        ctx = str(row["ctx"])
        if norm_text(ctx) in leak_ctx:
            continue
        endings = list(row["endings"])
        gold = int(row["label"])
        if not 0 <= gold < len(endings):
            continue
        yield ctx, " " + str(endings[gold]), False


def iter_winogrande(argv, leak_sent: set[str]):
    from datasets import load_dataset

    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="train")
    n = len(ds)
    if argv.limit and argv.limit > 0:
        n = min(n, argv.limit)
    for i in range(n):
        row = ds[i]
        sentence = str(row["sentence"])
        if norm_text(sentence) in leak_sent:
            continue
        if "_" in sentence:
            prefix, suffix = sentence.split("_", 1)
        else:
            prefix, suffix = sentence, ""
        opts = [str(row["option1"]) + suffix, str(row["option2"]) + suffix]
        gold = int(row["answer"]) - 1
        if gold not in (0, 1):
            continue
        yield prefix, opts[gold], False


def iter_gsm8k(argv, ru: bool):
    from datasets import load_dataset

    if ru:
        ds = load_dataset("d0rj/gsm8k-ru", split="train")
    else:
        ds = load_dataset("openai/gsm8k", "main", split="train")
    n = len(ds)
    if argv.limit and argv.limit > 0:
        n = min(n, argv.limit)
    for i in range(n):
        row = ds[i]
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        if not q or not a:
            continue
        yield compose_gsm8k(q, ru), " " + a, False


def iter_math_synth(argv):
    if not MATH_SYNTH.is_file():
        print(f"  предупреждение: нет {MATH_SYNTH} — пропускаю math_synth")
        return
    n = 0
    with MATH_SYNTH.open(encoding="utf-8") as f:
        for line in f:
            if argv.limit and argv.limit > 0 and n >= argv.limit:
                break
            row = json.loads(line)
            content = str(row.get("content", "")).strip()
            if not content:
                continue
            yield content, "", True
            n += 1


def iter_mbpp(argv):
    from datasets import load_dataset

    test_ids = {
        str(r["task_id"])
        for r in load_dataset("evalplus/mbppplus", split="test")
    }
    rows: dict[str, dict] = {}
    for split in ("train", "validation"):
        ds = load_dataset("google-research-datasets/mbpp", "full", split=split)
        for r in ds:
            tid = str(r["task_id"])
            if tid in test_ids:
                continue
            rows[tid] = r
    n = 0
    for tid in sorted(rows, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x)):
        if argv.limit and argv.limit > 0 and n >= argv.limit:
            break
        row = rows[tid]
        text = str(row["text"]).strip()
        code = str(row["code"]).replace("\r\n", "\n").replace("\r", "\n")
        code = code.strip("\n")
        if not text or not code:
            continue
        yield text + "\n\n", code, False
        n += 1


def iter_codealpaca(argv, leak_codes: set[str]):
    from datasets import load_dataset

    ds = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    n = len(ds)
    if argv.limit and argv.limit > 0:
        n = min(n, argv.limit)
    for i in range(n):
        row = ds[i]
        instruction = str(row["instruction"]).strip()
        inp = str(row.get("input") or "").strip()
        out = extract_code(str(row["output"]))
        if not instruction or not out:
            continue
        if norm_code(out) in leak_codes:
            continue
        prompt = instruction + ("\n" + inp if inp else "") + "\n\n"
        yield prompt, out, False


def iter_magicoder(argv, leak_codes: set[str], leak_prompts: set[str]):
    from datasets import load_dataset

    ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
    n = len(ds)
    if argv.limit and argv.limit > 0:
        n = min(n, argv.limit)
    for i in range(n):
        row = ds[i]
        problem = str(row["problem"]).strip()
        row_lang = str(row.get("lang") or "python").strip().lower()
        code, lang = extract_code_lang(str(row["solution"]), row_lang)
        if not problem or not code:
            continue
        if norm_prompt_key(problem) in leak_prompts:
            continue
        if norm_code(code) in leak_codes:
            continue
        if lang == "python":
            prompt = problem + "\n\n"
        else:
            prompt = f"Write a {lang} solution.\n\n{problem}\n\n"
        yield prompt, code, False


def norm_prompt_key(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def build_leak_sets() -> tuple[set[str], set[str], set[str]]:
    """(коды HumanEval+/MBPP+, промпты MBPP+, вопросы MMLU test)."""
    from datasets import load_dataset

    leak_codes: set[str] = set()
    leak_prompts: set[str] = set()
    try:
        he = load_dataset("evalplus/humanevalplus", split="test")
        for r in he:
            for key in ("canonical_solution", "prompt"):
                v = str(r.get(key) or "")
                if v:
                    leak_codes.add(norm_code(v))
                    if key == "canonical_solution":
                        leak_codes.add(norm_code(extract_code(v)))
        mbpp = load_dataset("evalplus/mbppplus", split="test")
        for r in mbpp:
            code = str(r.get("code") or "")
            prompt = str(r.get("prompt") or "")
            if code:
                leak_codes.add(norm_code(code))
                leak_codes.add(norm_code(extract_code(code)))
            if prompt:
                leak_prompts.add(norm_prompt_key(prompt))
    except Exception as exc:  # noqa: BLE001
        print(f"  предупреждение: не удалось собрать leak-фильтр кода: {exc}")

    mmlu_test_q = set()
    try:
        test = load_dataset("cais/mmlu", "all", split="test")
        for r in test:
            mmlu_test_q.add(norm_text(r["question"]))
    except Exception as exc:  # noqa: BLE001
        print(f"  предупреждение: не удалось загрузить MMLU test: {exc}")
    return leak_codes, leak_prompts, mmlu_test_q


def build_leak_arc() -> set[str]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    return {norm_text(r["question"]) for r in ds}


def build_leak_hellaswag() -> set[str]:
    from datasets import load_dataset

    ds = load_dataset("Rowan/hellaswag", split="validation")
    return {norm_text(r["ctx"]) for r in ds}


def build_leak_wino() -> set[str]:
    from datasets import load_dataset

    ds = load_dataset("allenai/winogrande", "winogrande_xl",
                      split="validation")
    return {norm_text(r["sentence"]) for r in ds}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX)
    ap.add_argument("--max-example-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0,
                    help="лимит примеров на источник (0 — все; для smoke)")
    ap.add_argument("--mmlu-max-chars", type=int, default=1200,
                    help="фильтр длины вопроса+вариантов MMLU EN (0 — без фильтра)")
    ap.add_argument("--only", default="",
                    help="через запятую подмножество источников")
    ap.add_argument("--no-jsonl", action="store_true")
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args(argv)

    wanted = set(ALL_SOURCES) if not args.only else {
        x.strip() for x in args.only.split(",") if x.strip()
    }
    unknown = wanted - set(ALL_SOURCES)
    if unknown:
        raise SystemExit(f"неизвестные источники: {sorted(unknown)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = out_dir / args.out_prefix
    tok = load_corpus_tokenizer(args.tokenizer)
    eos = tok.token_to_id("</s>")
    if eos is None or eos != 2:
        raise SystemExit(f"ожидался </s>=2, получено {eos}")
    if tok.get_vocab_size() > 65536:
        raise SystemExit("словарь больше 65536 — uint16 не вместит id")

    writer = SFTWriter(
        out_prefix, tok, tokenizer_path=args.tokenizer,
        eos_id=eos, max_example_tokens=args.max_example_tokens,
        seed=args.seed,
    )
    jsonl_path = Path(str(out_prefix) + ".examples.jsonl")
    jsonl_tmp = jsonl_path.with_suffix(jsonl_path.suffix + ".tmp")
    fjson = None if args.no_jsonl else jsonl_tmp.open("w", encoding="utf-8")
    t0 = time.time()

    def run_source(name: str, it):
        if name not in wanted:
            return
        ts = time.time()
        kept = 0
        for prompt, response, raw_lm in it:
            if args.limit and args.limit > 0 and kept >= args.limit:
                break
            ok = writer.add_example(prompt, response, name, raw_lm=raw_lm)
            if ok:
                kept += 1
                if fjson is not None:
                    fjson.write(json.dumps({
                        "source": name,
                        "prompt": prompt,
                        "response": response,
                        "raw_lm": raw_lm,
                    }, ensure_ascii=False) + "\n")
        dt = time.time() - ts
        st = writer.sources.get(name, {})
        print(
            f"  {name:>12}: +{kept} (всего {st.get('examples', 0)}, "
            f"tok {st.get('tokens', 0)/1e6:.1f}M, "
            f"loss {st.get('supervised_tokens', 0)/1e6:.1f}M, "
            f"skip_long {st.get('skipped_too_long', 0)}, {dt:.1f}s)",
            flush=True,
        )

    try:
        if wanted & {"mera_rwsd", "mera_parus", "mera_rcb"}:
            print("MERA train (rwsd/parus/rcb)...", flush=True)
            if "mera_rwsd" in wanted:
                run_source("mera_rwsd", iter_mera(args, "rwsd", ["Да", "Нет"]))
            if "mera_parus" in wanted:
                run_source("mera_parus", iter_mera(args, "parus", ["1", "2"]))
            if "mera_rcb" in wanted:
                run_source("mera_rcb", iter_mera(args, "rcb", ["1", "2", "3"]))

        if wanted & {"mmlu_en", "mmlu_ru", "arc", "hellaswag", "winogrande",
                     "mbpp", "codealpaca", "magicoder"}:
            print("загрузка фильтров/leak-множеств...", flush=True)
            leak_codes, leak_prompts, mmlu_test_q = build_leak_sets()
            print(f"  leak_codes={len(leak_codes)} leak_prompts={len(leak_prompts)} "
                  f"mmlu_test_q={len(mmlu_test_q)}", flush=True)
        else:
            leak_codes = leak_prompts = mmlu_test_q = set()

        if "mmlu_en" in wanted:
            print("MMLU EN...", flush=True)
            run_source("mmlu_en", iter_mmlu_en(args, mmlu_test_q))
        if "mmlu_ru" in wanted:
            print("MMLU-RU val...", flush=True)
            run_source("mmlu_ru", iter_mmlu_ru(args, mmlu_test_q))

        if wanted & {"arc", "hellaswag", "winogrande"}:
            print("EN MC train...", flush=True)
        if "arc" in wanted:
            run_source("arc", iter_arc(args, build_leak_arc()))
        if "hellaswag" in wanted:
            run_source("hellaswag", iter_hellaswag(args, build_leak_hellaswag()))
        if "winogrande" in wanted:
            run_source("winogrande", iter_winogrande(args, build_leak_wino()))

        if wanted & {"gsm8k_en", "gsm8k_ru"}:
            print("GSM8K train...", flush=True)
            if "gsm8k_en" in wanted:
                run_source("gsm8k_en", iter_gsm8k(args, ru=False))
            if "gsm8k_ru" in wanted:
                run_source("gsm8k_ru", iter_gsm8k(args, ru=True))
        if "math_synth" in wanted:
            run_source("math_synth", iter_math_synth(args))
        if "mbpp" in wanted:
            run_source("mbpp", iter_mbpp(args))
        if "codealpaca" in wanted:
            run_source("codealpaca", iter_codealpaca(args, leak_codes))
        if "magicoder" in wanted:
            run_source("magicoder",
                       iter_magicoder(args, leak_codes, leak_prompts))

        if fjson is not None:
            fjson.flush()
            fjson.close()
            fjson = None
            jsonl_tmp.replace(jsonl_path)
        meta = writer.close()
    except BaseException:
        if fjson is not None:
            fjson.close()
            jsonl_tmp.unlink(missing_ok=True)
        writer.abort()
        raise

    print(
        f"готово: examples={meta['examples']}, tokens={meta['tokens']/1e6:.2f}M, "
        f"supervised={meta['supervised_tokens']/1e6:.2f}M "
        f"({100 * meta['supervised_tokens'] / max(1, meta['tokens']):.1f}%), "
        f"{time.time() - t0:.1f}s",
        flush=True,
    )
    tokens_path, mask_path, meta_path = sft_paths(out_prefix)
    print(f"  {tokens_path}\n  {mask_path}\n  {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
