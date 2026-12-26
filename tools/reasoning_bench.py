#!/usr/bin/env python3
"""Минимальный стартовый набор бенчмарков рассуждений для MoE-модели.

Задачи (можно выбирать по одной или группами):

  ru_mc  — MERA ( rummlu, mathlogicqa, simplear, rwsd, parus, rutie, lcs,
                 rcb, ruopenbookqa, ruworldtree ), MMLU-RU;
  en_mc  — ARC-Challenge, HellaSwag, WinoGrande, PIQA, MMLU (English);
  math   — GSM8K (EN), GSM8K-RU (d0rj/gsm8k-ru);
  code   — HumanEval+ (evalplus), MBPP+ (evalplus), MultiPL-E (JS, Go,
           Rust, Java, C++), CRUXEval-O и CRUXEval-I.

Протоколы:
  * Множественный выбор — log P(вариант | промпт), greedy argmax. Для
    однотокенных вариантов считается один forward с last_logits_only=True,
    для текстовых вариантов — батчевый скоринг с правым padding. Для
    текстовых вариантов сохраняются acc (сумма logprob) и acc_norm (средняя
    logprob на токен).
  * MERA: в HF-репозитории ai-forever/MERA у split `test` ответы скрыты
    (outputs пустые). Используются размеченные public_test/validation/train
    (см. MERA_SPECS) — это важно для честного локального замера.
  * MMLU / MMLU-RU: few-shot по умолчанию 5 примеров на предмет из
    dev-сплита (val_yandextranslated для RU), шаблон через "Ответ:".
  * GSM8K: few-shot 4 примера из train, greedy, exact_match после извлечения
    числа после #### (fallback — последнее число).
  * Код: greedy-генерация, исполнение официальных тестов в подпроцессах с
    таймаутом/лимитом памяти; репортуется pass@1 (один greedy sample).
  * CRUXEval: greedy-генерация значения, точное совпадение после strip.

Примеры:

    # список задач
    .venv/bin/python tools/reasoning_bench.py --list-tasks

    # быстрый дымовой прогон (по 5 примеров на задачу)
    .venv/bin/python tools/reasoning_bench.py --ckpt runs/papai03-moe-2b \
        --groups ru_mc --limit 5 --device cpu

    # полный минимальный набор (обычно после остановки обучения)
    .venv/bin/python tools/reasoning_bench.py \
        --config configs/reasoning_bench_min.json \
        --ckpt runs/papai03-moe-2b \
        --tokenizer data/ru/bpe-64k-math.json \
        --output-dir runs/reasoning-bench-papai03-moe-2b --resume

Для нового корпуса с код-токенизатором укажите
`--tokenizer data/ru/bpe-64k-code.json` ( id-пространство несовместимо со
старым math-чекпоинтом, поэтому токенизатор надо менять вместе с моделью ).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import shutil
import sys
import tarfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from moe_llm.benchmark import (  # noqa: E402
    ChoiceScore,
    decode_ids,
    encode_text,
    ensure_javatuples,
    generate_text,
    grade_cruxeval,
    grade_gsm8k,
    grade_numeric,
    humaneval_script,
    mbpp_script,
    run_multipl_e,
    run_python_solution,
    score_choices,
    strip_code_fences,
)
from moe_llm.data import load_corpus_tokenizer  # noqa: E402
from moe_llm.inference import load_model  # noqa: E402

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16,
          "float32": torch.float32}

# ------------------------------------------------------------------ MERA
# config -> (split с ответами, kind, choices)
# В HF `test` у большинства задач outputs пустые; берём размеченные сплиты.
MERA_SPECS = {
    "rummlu": ("public_test", "mc", ["A", "B", "C", "D"]),
    "mathlogicqa": ("train", "mc", ["A", "B", "C", "D"]),
    "simplear": ("train", "numeric", None),
    "rwsd": ("validation", "mc", ["Да", "Нет"]),
    "parus": ("validation", "mc", ["1", "2"]),
    "rutie": ("train", "mc", ["1", "2"]),
    "lcs": ("public_test", "numeric", None),
    "rcb": ("validation", "mc", ["1", "2", "3"]),
    "ruopenbookqa": ("train", "mc", ["A", "B", "C", "D"]),
    "ruworldtree": ("train", "mc", ["A", "B", "C", "D"]),
}

MERA_TASKS = [f"mera_{k}" for k in MERA_SPECS]

MULTIPL_E_SPECS = {
    "multipl_e_js": ("humaneval-js", "js"),
    "multipl_e_go": ("humaneval-go", "go"),
    "multipl_e_rust": ("humaneval-rs", "rs"),
    "multipl_e_java": ("humaneval-java", "java"),
    "multipl_e_cpp": ("humaneval-cpp", "cpp"),
}

TASK_GROUPS = {
    "ru_mc": MERA_TASKS + ["mmlu_ru"],
    "en_mc": ["arc_challenge", "hellaswag", "winogrande", "piqa", "mmlu_en"],
    "math": ["gsm8k", "gsm8k_ru"],
    "code": [
        "humaneval_plus", "mbpp_plus",
        "multipl_e_js", "multipl_e_go", "multipl_e_rust",
        "multipl_e_java", "multipl_e_cpp",
        "cruxeval_o", "cruxeval_i",
    ],
}
ALL_TASKS = (
    TASK_GROUPS["ru_mc"] + TASK_GROUPS["en_mc"]
    + TASK_GROUPS["math"] + TASK_GROUPS["code"]
)
TASK_GROUPS["all"] = ALL_TASKS

DEFAULT_CONFIG = {
    "tokenizer": "data/ru/bpe-64k-math.json",
    "tasks": list(ALL_TASKS),
    "fewshot": {
        "default": 0,
        "mmlu_ru": 5,
        "mmlu_en": 5,
        "gsm8k": 4,
        "gsm8k_ru": 4,
    },
    "max_new_tokens": {
        "default": 256,
        "mera_simplear": 24,
        "mera_lcs": 24,
        "gsm8k": 256,
        "gsm8k_ru": 256,
        "cruxeval_o": 64,
        "cruxeval_i": 64,
        "humaneval_plus": 512,
        "mbpp_plus": 512,
        "multipl_e_js": 512,
        "multipl_e_go": 512,
        "multipl_e_rust": 512,
        "multipl_e_java": 512,
        "multipl_e_cpp": 512,
    },
}


def load_cfg(path: str | None) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        p = Path(path)
        if not p.is_file():
            if path == "configs/reasoning_bench_min.json":
                return cfg
            raise SystemExit(f"нет конфига: {path}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        for key, val in raw.items():
            if key in ("fewshot", "max_new_tokens") and isinstance(val, dict):
                cfg.setdefault(key, {}).update(val)
            else:
                cfg[key] = val
    return cfg


def resolve_tasks(tasks_arg: str | None, groups_arg: str | None,
                  cfg: dict) -> list[str]:
    if tasks_arg:
        raw = [x.strip() for x in tasks_arg.split(",") if x.strip()]
    elif groups_arg:
        raw = []
        for g in groups_arg.split(","):
            g = g.strip()
            if not g:
                continue
            if g not in TASK_GROUPS:
                raise SystemExit(
                    f"неизвестная группа {g!r}; доступны: "
                    f"{', '.join(sorted(TASK_GROUPS))}"
                )
            raw.extend(TASK_GROUPS[g])
    else:
        raw = list(cfg.get("tasks") or ALL_TASKS)
    out: list[str] = []
    seen = set()
    for t in raw:
        names = TASK_GROUPS.get(t, [t])
        for name in names:
            if name not in ALL_TASKS:
                raise SystemExit(
                    f"неизвестная задача {name!r}; список: "
                    f".venv/bin/python tools/reasoning_bench.py --list-tasks"
                )
            if name not in seen:
                seen.add(name)
                out.append(name)
    return out


def fewshot_for(task: str, args, cfg: dict) -> int:
    if args.fewshot is not None:
        return max(0, args.fewshot)
    fs = cfg.get("fewshot", {})
    return int(fs.get(task, fs.get("default", 0)))


def max_new_for(task: str, args, cfg: dict) -> int:
    if args.max_new_tokens is not None:
        return int(args.max_new_tokens)
    mt = cfg.get("max_new_tokens", {})
    return int(mt.get(task, mt.get("default", 256)))


def _with_cache(kwargs: dict, args) -> dict:
    if args.cache_dir:
        kwargs["cache_dir"] = args.cache_dir
    return kwargs


def _hf_load_dataset(rid, cfg, split, args):
    from datasets import load_dataset
    kwargs = {}
    if split is not None:
        kwargs["split"] = split
    if args.cache_dir:
        kwargs["cache_dir"] = args.cache_dir
    if cfg is not None:
        return load_dataset(rid, cfg, **kwargs)
    return load_dataset(rid, **kwargs)


# --------------------------------------------------------- загрузчики MC
def load_mera_examples(task: str, args):
    from datasets import load_dataset
    config = task[len("mera_"):]
    split, kind, choices = MERA_SPECS[config]
    ds = _hf_load_dataset("ai-forever/MERA", config, split, args)
    n = len(ds)
    if args.limit and args.limit > 0:
        n = min(n, args.limit)
    out = []
    for i in range(n):
        row = ds[i]
        inputs = row["inputs"]
        instructions = row["instruction"]
        if isinstance(inputs, dict):
            # В некоторых задачах (например, rutie без контекста) в шаблоне
            # есть placeholder, которого нет в inputs — подставляем пустую строку.
            from collections import defaultdict
            prompt = instructions.format_map(defaultdict(str, inputs))
        else:
            prompt = instructions.format(inputs=inputs)
        gold = str(row["outputs"]).strip()
        out.append({
            "id": f"{config}/{i}",
            "prompt": prompt,
            "choices": [f" {c}" for c in choices] if choices else None,
            "gold": gold,
            "gold_idx": (choices.index(gold) if choices and gold in choices else -1),
        })
    return out, kind, split


def _format_mmlu_ru(subject: str, q: str, choices: list[str], shots: list):
    header = (
        f"Ниже приведены вопросы по теме «{subject.replace('_', ' ')}». "
        "Выберите правильный вариант ответа A, B, C или D."
    )
    parts = [header, ""]
    for sq, sc, sa in shots:
        parts.append(f"Вопрос: {sq}")
        for letter, c in zip("ABCD", sc):
            parts.append(f"{letter}. {c}")
        parts.append(f"Ответ: {sa}")
        parts.append("")
    parts.append(f"Вопрос: {q}")
    for letter, c in zip("ABCD", choices):
        parts.append(f"{letter}. {c}")
    parts.append("Ответ:")
    return "\n".join(parts)


def load_mmlu_ru_examples(args, cfg):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        "NLPCoreTeam/mmlu_ru", "data.tar.gz", repo_type="dataset",
        **({"cache_dir": args.cache_dir} if args.cache_dir else {}),
    )
    nshot = fewshot_for("mmlu_ru", args, cfg)
    dev_by_subject: dict[str, list] = {}
    test_rows = []
    with tarfile.open(path) as tf:
        names = tf.getnames()
        if nshot > 0:
            for name in sorted(
                n for n in names
                if n.startswith("data/ru/dev_yandextranslated/")
                and n.endswith(".csv")
            ):
                subject = (
                    Path(name).name.split("_dev_yandextranslated")[0]
                )
                raw = tf.extractfile(name).read().decode("utf-8")
                for r in csv.reader(io.StringIO(raw)):
                    if len(r) >= 6:
                        dev_by_subject.setdefault(subject, []).append(
                            (r[0], [r[1], r[2], r[3], r[4]], r[5].strip())
                        )
        for name in sorted(
            n for n in names
            if n.startswith("data/ru/test_yandextranslated/")
            and n.endswith(".csv")
        ):
            subject = Path(name).name.split("_test_yandextranslated")[0]
            raw = tf.extractfile(name).read().decode("utf-8")
            for r in csv.reader(io.StringIO(raw)):
                if len(r) >= 6:
                    test_rows.append((
                        name, subject, r[0],
                        [r[1], r[2], r[3], r[4]], r[5].strip(),
                    ))
    if args.limit and args.limit > 0:
        test_rows = test_rows[: args.limit]
    out = []
    for idx, (fname, subject, q, choices, ans) in enumerate(test_rows):
        shots = dev_by_subject.get(subject, [])[:nshot]
        prompt = _format_mmlu_ru(subject, q, choices, shots)
        out.append({
            "id": f"{subject}/{idx}",
            "prompt": prompt,
            "choices": [f" {c}" for c in ("A", "B", "C", "D")],
            "gold": ans,
            "gold_idx": "ABCD".find(ans),
        })
    return out


def _format_mmlu_en(subject: str, q: str, choices: list[str], shots: list):
    header = (
        "The following are multiple choice questions (with answers) about "
        f"{subject.replace('_', ' ')}."
    )
    parts = [header, ""]
    for sq, sc, sa in shots:
        parts.append(sq)
        for letter, c in zip("ABCD", sc):
            parts.append(f"{letter}. {c}")
        parts.append(f"Answer: {sa}")
        parts.append("")
    parts.append(q)
    for letter, c in zip("ABCD", choices):
        parts.append(f"{letter}. {c}")
    parts.append("Answer:")
    return "\n".join(parts)


def load_mmlu_en_examples(args, cfg):
    nshot = fewshot_for("mmlu_en", args, cfg)
    test = _hf_load_dataset("cais/mmlu", "all", "test", args)
    dev_by_subject: dict[str, list] = {}
    if nshot > 0:
        dev = _hf_load_dataset("cais/mmlu", "all", "dev", args)
        for row in dev:
            dev_by_subject.setdefault(row["subject"], []).append(
                (row["question"], list(row["choices"]),
                 "ABCD"[int(row["answer"])])
            )
    n = len(test)
    if args.limit and args.limit > 0:
        n = min(n, args.limit)
    out = []
    for i in range(n):
        row = test[i]
        subject = row["subject"]
        choices = list(row["choices"])
        gold = int(row["answer"])
        shots = dev_by_subject.get(subject, [])[:nshot]
        prompt = _format_mmlu_en(subject, row["question"], choices, shots)
        out.append({
            "id": f"{subject}/{i}",
            "prompt": prompt,
            "choices": [f" {c}" for c in ("A", "B", "C", "D")],
            "gold": "ABCD"[gold],
            "gold_idx": gold,
        })
    return out


def load_arc_challenge(args):
    ds = _hf_load_dataset("allenai/ai2_arc", "ARC-Challenge", "test", args)
    n = len(ds)
    if args.limit and args.limit > 0:
        n = min(n, args.limit)
    out = []
    for i in range(n):
        row = ds[i]
        texts = list(row["choices"]["text"])
        labels = [str(x) for x in row["choices"]["label"]]
        key = str(row["answerKey"])
        gold = labels.index(key) if key in labels else -1
        prompt = f"Question: {row['question']}\nAnswer:"
        out.append({
            "id": str(row["id"]),
            "prompt": prompt,
            "choices": [" " + t for t in texts],
            "gold": texts[gold] if gold >= 0 else key,
            "gold_idx": gold,
        })
    return out


def load_hellaswag(args):
    ds = _hf_load_dataset("Rowan/hellaswag", None, "validation", args)
    n = len(ds)
    if args.limit and args.limit > 0:
        n = min(n, args.limit)
    out = []
    for i in range(n):
        row = ds[i]
        endings = list(row["endings"])
        gold = int(row["label"])
        conts = [" " + e for e in endings]
        out.append({
            "id": f"hellaswag/{i}",
            "prompt": row["ctx"],
            "choices": conts,
            "gold": conts[gold].strip(),
            "gold_idx": gold,
        })
    return out


def load_winogrande(args):
    ds = _hf_load_dataset("allenai/winogrande", "winogrande_xl",
                          "validation", args)
    n = len(ds)
    if args.limit and args.limit > 0:
        n = min(n, args.limit)
    out = []
    for i in range(n):
        row = ds[i]
        sentence = row["sentence"]
        if "_" in sentence:
            prefix, suffix = sentence.split("_", 1)
        else:
            prefix, suffix = sentence, ""
        opts = [row["option1"] + suffix, row["option2"] + suffix]
        gold = int(row["answer"]) - 1
        out.append({
            "id": f"winogrande/{i}",
            "prompt": prefix,
            "choices": opts,
            "gold": opts[gold],
            "gold_idx": gold,
        })
    return out


def load_piqa(args):
    # ybisk/piqa — только скрипт (datasets 5 его не запускает), поэтому
    # используем публичный parquet-срез gimmaru/piqa (validation, 1000).
    ds = _hf_load_dataset("gimmaru/piqa", None, "validation", args)
    n = len(ds)
    if args.limit and args.limit > 0:
        n = min(n, args.limit)
    out = []
    for i in range(n):
        row = ds[i]
        opts = [" " + row["sol1"], " " + row["sol2"]]
        gold = int(row["label"])
        out.append({
            "id": f"piqa/{i}",
            "prompt": f"Question: {row['goal']}\nAnswer:",
            "choices": opts,
            "gold": opts[gold].strip(),
            "gold_idx": gold,
        })
    return out


def load_mc_examples(task: str, args, cfg: dict):
    if task.startswith("mera_"):
        ex, kind, split = load_mera_examples(task, args)
        return ex, kind, split
    if task == "mmlu_ru":
        return load_mmlu_ru_examples(args, cfg), "mc", "test_yandextranslated"
    if task == "mmlu_en":
        return load_mmlu_en_examples(args, cfg), "mc", "test"
    if task == "arc_challenge":
        return load_arc_challenge(args), "mc", "test"
    if task == "hellaswag":
        return load_hellaswag(args), "mc", "validation"
    if task == "winogrande":
        return load_winogrande(args), "mc", "validation"
    if task == "piqa":
        return load_piqa(args), "mc", "validation(1000/1838)"
    raise KeyError(task)


# ----------------------------------------------------- загрузчики генерации
def _gsm8k_prompt(shots: list, question: str, ru: bool) -> str:
    if ru:
        q_label, a_label = "Вопрос", "Ответ"
    else:
        q_label, a_label = "Question", "Answer"
    parts = []
    for q, a in shots:
        parts.append(f"{q_label}: {q}\n{a_label}: {a}\n")
    parts.append(f"{q_label}: {question}\n{a_label}:")
    return "\n".join(parts)


def load_gsm8k_examples(task: str, args, cfg):
    ru = task == "gsm8k_ru"
    nshot = fewshot_for(task, args, cfg)
    if ru:
        test = _hf_load_dataset("d0rj/gsm8k-ru", None, "test", args)
        train = _hf_load_dataset("d0rj/gsm8k-ru", None, "train", args) \
            if nshot > 0 else []
    else:
        test = _hf_load_dataset("openai/gsm8k", "main", "test", args)
        train = _hf_load_dataset("openai/gsm8k", "main", "train", args) \
            if nshot > 0 else []
    shots = [(train[i]["question"], train[i]["answer"]) for i in range(min(nshot, len(train)))]
    n = len(test)
    if args.limit and args.limit > 0:
        n = min(n, args.limit)
    out = []
    for i in range(n):
        row = test[i]
        out.append({
            "id": f"{task}/{i}",
            "prompt": _gsm8k_prompt(shots, row["question"], ru),
            "gold": row["answer"],
        })
    return out


def load_cruxeval_examples(task: str, args):
    ds = _hf_load_dataset("cruxeval-org/cruxeval", None, "test", args)
    n = len(ds)
    if args.limit and args.limit > 0:
        n = min(n, args.limit)
    out = []
    for i in range(n):
        row = ds[i]
        code = row["code"]
        if task == "cruxeval_o":
            prompt = (
                "What is the output of the following Python code for the "
                "given input?\n\n"
                f"```python\n{code}\n```\n\n"
                f"Input: {row['input']}\nOutput:"
            )
            gold = row["output"]
        else:
            prompt = (
                "What input to the following Python function produces the "
                "given output?\n\n"
                f"```python\n{code}\n```\n\n"
                f"Output: {row['output']}\nInput:"
            )
            gold = row["input"]
        out.append({
            "id": str(row["id"]),
            "prompt": prompt,
            "gold": gold,
        })
    return out


# ------------------------------------------------------------- исполнение
def _preflight_lang(lang: str, args) -> str | None:
    if lang in ("js", "javascript"):
        return None if shutil.which("node") else "runtime missing: node"
    if lang == "go":
        return None if shutil.which("go") else "runtime missing: go"
    if lang in ("rs", "rust"):
        return None if shutil.which("rustc") else "runtime missing: rustc"
    if lang in ("cpp", "c++"):
        return None if shutil.which("g++") else "runtime missing: g++"
    if lang == "java":
        if not shutil.which("javac") or not shutil.which("java"):
            return "runtime missing: javac/java"
        try:
            ensure_javatuples(args.code_cache_dir)
        except Exception as exc:
            return f"javatuples download failed: {exc}"
        return None
    return f"unknown language: {lang}"


# --------------------------------------------------------------- задачки
def run_mc_task(name: str, model, tokenizer, args, cfg, out_dir: Path):
    examples, kind, split = load_mc_examples(name, args, cfg)
    n = len(examples)
    if n == 0:
        raise RuntimeError("пустой список примеров")
    primary = "acc"
    # Для English MC варианты — полные тексты, где имеет смысл acc_norm
    # (средний logprob на токен); для MERA/MMLU варианты короткие.
    if name in ("arc_challenge", "hellaswag", "piqa"):
        primary = "acc_norm"

    pred_path = out_dir / f"predictions_{name}.jsonl"
    correct_raw = 0
    correct_norm = 0
    done = 0
    t0 = time.perf_counter()
    prog_every = max(1, min(100, n // 10))
    with open(pred_path, "w", encoding="utf-8") as pf:
        for i, ex in enumerate(examples):
            choices = ex["choices"]
            if kind == "mc":
                scores = score_choices(
                    model, tokenizer, ex["prompt"], choices,
                    batch_size=args.batch_size,
                )
                pred_idx = max(range(len(scores)),
                               key=lambda j: scores[j].logprob)
                pred_norm_idx = max(range(len(scores)),
                                    key=lambda j: scores[j].mean_logprob)
                ok_raw = int(pred_idx == ex["gold_idx"])
                ok_norm = int(pred_norm_idx == ex["gold_idx"])
                rec = {
                    "id": ex["id"], "gold": ex["gold"],
                    "pred": choices[pred_idx].strip(),
                    "pred_norm": choices[pred_norm_idx].strip(),
                    "correct": bool(ok_raw),
                    "correct_norm": bool(ok_norm),
                    "scores": [
                        {"logprob": round(s.logprob, 6),
                         "mean_logprob": round(s.mean_logprob, 6),
                         "n_tokens": s.n_tokens}
                        for s in scores
                    ],
                }
            else:
                # numeric generation (MERA simplear/lcs)
                gen = generate_text(
                    model, tokenizer, ex["prompt"],
                    max_new_tokens=max_new_for(name, args, cfg),
                    stop_strings=("\n", "\n\n"),
                    seed=args.seed,
                )
                ok, pred = grade_numeric(gen["text"], ex["gold"])
                ok_raw = int(ok)
                ok_norm = ok_raw
                pred_idx = pred_norm_idx = 0
                rec = {
                    "id": ex["id"], "gold": ex["gold"],
                    "pred": pred, "output": gen["text"],
                    "correct": bool(ok), "correct_norm": bool(ok),
                }
            correct_raw += ok_raw
            correct_norm += ok_norm
            done += 1
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if args.log_every and (done % args.log_every == 0
                                   or done == n):
                acc = correct_raw / done
                print(f"  [{name}] {done}/{n} "
                      f"acc={acc:.3f} ({time.perf_counter()-t0:.1f}s)",
                      flush=True)
            elif done % prog_every == 0 and done != n:
                print(f"  [{name}] {done}/{n} "
                      f"acc={correct_raw/done:.3f} "
                      f"({time.perf_counter()-t0:.1f}s)", flush=True)
    metrics = {"acc": correct_raw / n, "acc_norm": correct_norm / n}
    res = {
        "task": name, "status": "ok", "n": n,
        "split": split,
        "metrics": metrics,
        "primary_metric": primary,
        "score": metrics[primary],
        "elapsed_sec": time.perf_counter() - t0,
        "details": {
            "protocol": "loglikelihood",
            "choices": "single-token fast path / continuation scoring",
            "fewshot": fewshot_for(name, args, cfg),
        },
    }
    return res


def run_generation_task(name: str, model, tokenizer, args, cfg, out_dir: Path):
    if name in ("gsm8k", "gsm8k_ru"):
        examples = load_gsm8k_examples(name, args, cfg)
        task_kind = "gsm8k"
    elif name in ("cruxeval_o", "cruxeval_i"):
        examples = load_cruxeval_examples(name, args)
        task_kind = "cruxeval"
    elif name in MERA_TASKS:
        examples, kind, split = load_mera_examples(name, args)
        if kind != "numeric":
            raise ValueError(f"{name} не generation-задача")
        task_kind = "numeric"
    else:
        raise KeyError(name)
    n = len(examples)
    if n == 0:
        raise RuntimeError("пустой список примеров")

    max_new = max_new_for(name, args, cfg)
    if task_kind == "gsm8k":
        stops = ("\nQuestion:", "\nВопрос:", "\n\nQuestion:", "\n\nВопрос:")
    elif task_kind == "cruxeval":
        stops = ("\n", "\n\n")
    else:
        stops = ("\n", "\n\n")

    pred_path = out_dir / f"predictions_{name}.jsonl"
    correct = 0
    done = 0
    t0 = time.perf_counter()
    with open(pred_path, "w", encoding="utf-8") as pf:
        for i, ex in enumerate(examples):
            gen = generate_text(
                model, tokenizer, ex["prompt"],
                max_new_tokens=max_new,
                stop_strings=stops,
                seed=args.seed,
            )
            if task_kind == "gsm8k":
                ok, pred = grade_gsm8k(gen["text"], ex["gold"])
            elif task_kind == "cruxeval":
                ok, pred = grade_cruxeval(gen["text"], ex["gold"])
            else:
                ok, pred = grade_numeric(gen["text"], ex["gold"])
            correct += int(ok)
            done += 1
            rec = {
                "id": ex["id"], "gold": ex["gold"],
                "pred": pred, "output": gen["text"],
                "correct": bool(ok),
            }
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if args.log_every and (done % args.log_every == 0 or done == n):
                print(f"  [{name}] {done}/{n} "
                      f"acc={correct/done:.3f} "
                      f"({time.perf_counter()-t0:.1f}s)", flush=True)
            elif (done % max(1, min(25, n // 10)) == 0 and done != n):
                print(f"  [{name}] {done}/{n} "
                      f"acc={correct/done:.3f} "
                      f"({time.perf_counter()-t0:.1f}s)", flush=True)
    metric_name = "exact_match" if task_kind in ("gsm8k", "cruxeval") else "acc"
    metrics = {metric_name: correct / n}
    return {
        "task": name, "status": "ok", "n": n,
        "metrics": metrics,
        "primary_metric": metric_name,
        "score": metrics[metric_name],
        "elapsed_sec": time.perf_counter() - t0,
        "details": {
            "max_new_tokens": max_new,
            "fewshot": fewshot_for(name, args, cfg),
            "greedy": True,
        },
    }


def run_code_task(name: str, model, tokenizer, args, cfg, out_dir: Path):
    t0 = time.perf_counter()
    pred_path = out_dir / f"predictions_{name}.jsonl"
    max_new = max_new_for(name, args, cfg)

    if name in ("humaneval_plus", "mbpp_plus"):
        rid = "evalplus/humanevalplus" if name == "humaneval_plus" else "evalplus/mbppplus"
        ds = _hf_load_dataset(rid, None, "test", args)
        n = len(ds)
        if args.limit and args.limit > 0:
            n = min(n, args.limit)
        passed = 0
        done = 0
        timeouts = 0
        with open(pred_path, "w", encoding="utf-8") as pf:
            for i in range(n):
                row = ds[i]
                if name == "humaneval_plus":
                    prompt = row["prompt"]
                    stops = ("\nclass ", "\ndef ", "\n# ", "\nif __name__",
                             "\nprint(")
                    gen = generate_text(
                        model, tokenizer, prompt,
                        max_new_tokens=max_new, stop_strings=stops,
                        seed=args.seed,
                    )
                    completion = gen["text"]
                    if completion.lstrip().startswith("```"):
                        completion = strip_code_fences(completion)
                    script = humaneval_script(
                        prompt, completion, row["test"], row["entry_point"]
                    )
                    run = run_python_solution(script, timeout=args.code_timeout)
                    task_id = str(row["task_id"])
                    completion_for_save = completion
                else:
                    prompt = row["prompt"] + "\n\n"
                    stops = ("\n\ndef ", "\n\nclass ", "\n\n# ", "\n\nif __name__")
                    gen = generate_text(
                        model, tokenizer, prompt,
                        max_new_tokens=max_new, stop_strings=stops,
                        seed=args.seed,
                    )
                    code = strip_code_fences(gen["text"])
                    script = mbpp_script(
                        code, row["test"], row.get("test_imports") or []
                    )
                    run = run_python_solution(script, timeout=args.code_timeout)
                    task_id = str(row["task_id"])
                    completion_for_save = code
                ok = bool(run.passed)
                passed += int(ok)
                timeouts += int(run.timed_out)
                done += 1
                rec = {
                    "id": task_id,
                    "completion": completion_for_save,
                    "passed": ok,
                    "error": (run.error or "")[:500],
                    "timed_out": bool(run.timed_out),
                }
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if args.log_every and (done % args.log_every == 0 or done == n):
                    print(f"  [{name}] {done}/{n} "
                          f"pass@1={passed/done:.3f} "
                          f"({time.perf_counter()-t0:.1f}s)", flush=True)
                elif done % max(1, min(25, n // 10)) == 0 and done != n:
                    print(f"  [{name}] {done}/{n} "
                          f"pass@1={passed/done:.3f} "
                          f"({time.perf_counter()-t0:.1f}s)", flush=True)
        metrics = {"pass@1": passed / n}
        return {
            "task": name, "status": "ok", "n": n,
            "metrics": metrics,
            "primary_metric": "pass@1",
            "score": metrics["pass@1"],
            "elapsed_sec": time.perf_counter() - t0,
            "details": {
                "protocol": "greedy completion + official tests",
                "passed": passed,
                "timeouts": timeouts,
                "max_new_tokens": max_new,
            },
        }

    if name in MULTIPL_E_SPECS:
        config, language = MULTIPL_E_SPECS[name]
        missing = _preflight_lang(language, args)
        if missing:
            print(f"[{name}] SKIP: {missing}", flush=True)
            return {
                "task": name, "status": "skipped", "n": 0,
                "metrics": {}, "primary_metric": "pass@1", "score": None,
                "elapsed_sec": 0.0,
                "details": {"reason": missing, "language": language},
            }
        ds = _hf_load_dataset("nuprl/MultiPL-E", config, "test", args)
        n = len(ds)
        if args.limit and args.limit > 0:
            n = min(n, args.limit)
        passed = 0
        done = 0
        timeouts = 0
        with open(pred_path, "w", encoding="utf-8") as pf:
            for i in range(n):
                row = ds[i]
                prompt = row["prompt"]
                stops = tuple(row["stop_tokens"] or ())
                gen = generate_text(
                    model, tokenizer, prompt,
                    max_new_tokens=max_new, stop_strings=stops,
                    seed=args.seed,
                )
                completion = gen["text"]
                run = run_multipl_e(
                    language, prompt, completion, row["tests"],
                    timeout=args.code_timeout,
                    compile_timeout=args.code_compile_timeout,
                    cache_dir=args.code_cache_dir,
                )
                ok = bool(run.passed)
                passed += int(ok)
                timeouts += int(run.timed_out)
                done += 1
                rec = {
                    "id": row["name"], "completion": completion,
                    "passed": ok, "error": (run.error or "")[:500],
                    "timed_out": bool(run.timed_out),
                }
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if args.log_every and (done % args.log_every == 0 or done == n):
                    print(f"  [{name}] {done}/{n} "
                          f"pass@1={passed/done:.3f} "
                          f"({time.perf_counter()-t0:.1f}s)", flush=True)
                elif done % max(1, min(25, n // 10)) == 0 and done != n:
                    print(f"  [{name}] {done}/{n} "
                          f"pass@1={passed/done:.3f} "
                          f"({time.perf_counter()-t0:.1f}s)", flush=True)
        metrics = {"pass@1": passed / n}
        return {
            "task": name, "status": "ok", "n": n,
            "metrics": metrics,
            "primary_metric": "pass@1",
            "score": metrics["pass@1"],
            "elapsed_sec": time.perf_counter() - t0,
            "details": {
                "protocol": "greedy completion + MultiPL-E tests",
                "language": language,
                "passed": passed,
                "timeouts": timeouts,
                "max_new_tokens": max_new,
            },
        }

    if name in ("cruxeval_o", "cruxeval_i"):
        raise RuntimeError("CRUXEval запускается через run_generation_task")
    raise KeyError(name)


def run_task(name: str, model, tokenizer, args, cfg, out_dir: Path):
    if name in TASK_GROUPS["ru_mc"] or name in TASK_GROUPS["en_mc"]:
        if name in ("mera_simplear", "mera_lcs"):
            return run_generation_task(name, model, tokenizer, args, cfg, out_dir)
        return run_mc_task(name, model, tokenizer, args, cfg, out_dir)
    if name in ("gsm8k", "gsm8k_ru", "cruxeval_o", "cruxeval_i"):
        return run_generation_task(name, model, tokenizer, args, cfg, out_dir)
    if name in TASK_GROUPS["code"]:
        return run_code_task(name, model, tokenizer, args, cfg, out_dir)
    raise KeyError(name)


def write_summary(out_dir: Path, meta: dict, results: dict,
                  order: list[str], quiet: bool = False):
    summary = {"meta": meta, "results": results}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = []
    lines.append(f"checkpoint: {meta['ckpt']}")
    lines.append(f"tokenizer:  {meta['tokenizer']}")
    lines.append(f"step:       {meta.get('step')}  ema: {meta.get('ema')}")
    lines.append(f"device:     {meta.get('device')}/{meta.get('dtype')}")
    lines.append("")
    for name in order:
        res = results.get(name)
        if not res:
            continue
        if res.get("status") != "ok":
            lines.append(f"{name:22s} {res.get('status'):8s} "
                         f"{res.get('details', {}).get('reason', res.get('error', ''))}")
            continue
        metrics = " ".join(f"{k}={v:.4f}" for k, v in res["metrics"].items())
        lines.append(
            f"{name:22s} n={res['n']:<6d} {metrics} "
            f"({res['elapsed_sec']:.1f}s)"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")
    if not quiet:
        print("\n" + text, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Минимальный набор бенчмарков рассуждений"
    )
    ap.add_argument("--ckpt", default="runs/papai03-moe-2b",
                    help="каталог runs, папка step-* или model.pt")
    ap.add_argument("--tokenizer", default=None,
                    help="путь к tokenizer.json (по умолчанию из конфига)")
    ap.add_argument("--config", default="configs/reasoning_bench_min.json")
    ap.add_argument("--tasks", default=None,
                    help="список задач через запятую")
    ap.add_argument("--groups", default=None,
                    help="группы: ru_mc, en_mc, math, code, all")
    ap.add_argument("--limit", type=int, default=0,
                    help="сколько примеров на задачу (0 — все)")
    ap.add_argument("--fewshot", type=int, default=None,
                    help="переопределить число few-shot примеров")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="переопределить лимит генерации")
    ap.add_argument("--output-dir", default="runs/reasoning-bench")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPES))
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4,
                    help="батч для скоринга продолжений (не однотокенных)")
    ap.add_argument("--code-timeout", type=float, default=15.0)
    ap.add_argument("--code-compile-timeout", type=float, default=30.0)
    ap.add_argument("--code-cache-dir", default=None)
    ap.add_argument("--cache-dir", default=None,
                    help="кэш HF datasets/hub")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--list-tasks", action="store_true")
    args = ap.parse_args(argv)

    if args.list_tasks:
        for grp, names in TASK_GROUPS.items():
            print(f"{grp}: {', '.join(names)}")
        return 0

    cfg = load_cfg(args.config)
    tasks = resolve_tasks(args.tasks, args.groups, cfg)
    tok_path = args.tokenizer or cfg.get("tokenizer") or \
        "data/ru/bpe-64k-math.json"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"задачи: {', '.join(tasks)}", flush=True)
    print(f"чекпоинт: {args.ckpt}, токенизатор: {tok_path}, "
          f"устройство: {args.device}/{args.dtype}", flush=True)
    t_load = time.perf_counter()
    model, model_cfg, model_meta = load_model(
        args.ckpt, device=args.device, dtype=args.dtype, use_ema=args.ema
    )
    model.eval()
    tokenizer = load_corpus_tokenizer(tok_path)
    vocab = tokenizer.get_vocab()
    if vocab:
        max_id = max(int(v) for v in vocab.values())
        if max_id >= model_cfg.vocab_size:
            raise SystemExit(
                f"токенизатор {tok_path}: max id {max_id} >= "
                f"vocab_size модели {model_cfg.vocab_size} — несовместимы"
            )
    used_device = str(model_meta.get("device", args.device))
    used_dtype = str(model_meta.get("dtype", args.dtype))
    print(f"модель загружена за {time.perf_counter()-t_load:.1f}s "
          f"(step={model_meta.get('step')}, ema={model_meta.get('ema')}, "
          f"device={used_device}/{used_dtype})",
          flush=True)

    meta = {
        "ckpt": str(args.ckpt),
        "tokenizer": str(tok_path),
        "step": model_meta.get("step"),
        "ema": bool(model_meta.get("ema")),
        "device": used_device,
        "dtype": used_dtype,
        "limit": args.limit,
        "fewshot_override": args.fewshot,
        "max_new_override": args.max_new_tokens,
        "seed": args.seed,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    results: dict[str, dict] = {}
    order: list[str] = []
    for name in tasks:
        order.append(name)
        task_file = out_dir / f"task_{name}.json"
        if args.resume and task_file.is_file():
            old = json.loads(task_file.read_text(encoding="utf-8"))
            if old.get("status") == "ok":
                print(f"\n[{name}] пропуск (resume): "
                      f"score={old.get('score')}", flush=True)
                results[name] = old
                continue
        print(f"\n=== {name} ===", flush=True)
        try:
            res = run_task(name, model, tokenizer, args, cfg, out_dir)
        except Exception as exc:
            traceback.print_exc()
            res = {
                "task": name, "status": "error", "n": 0,
                "metrics": {}, "primary_metric": None, "score": None,
                "elapsed_sec": 0.0, "error": f"{type(exc).__name__}: {exc}",
            }
            if args.fail_fast:
                results[name] = res
                task_file.write_text(
                    json.dumps(res, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                write_summary(out_dir, meta, results, order, quiet=True)
                return 1
        results[name] = res
        task_file.write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if res.get("status") == "ok":
            print(f"[{name}] {res['primary_metric']}={res['score']:.4f} "
                  f"n={res['n']} ({res['elapsed_sec']:.1f}s)", flush=True)
        else:
            print(f"[{name}] {res.get('status')}: "
                  f"{res.get('error') or res.get('details', {}).get('reason')}",
                  flush=True)
        write_summary(out_dir, meta, results, order, quiet=True)
        if args.device == "cuda":
            torch.cuda.empty_cache()

    write_summary(out_dir, meta, results, order)
    return 0 if all(
        results.get(n, {}).get("status") != "error" for n in order
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
