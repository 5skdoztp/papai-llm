"""Ядро для бенчмарков рассуждений: скоринг, генерация, запуск кода.

Модуль сознательно не зависит от конкретных датасетов: загрузчики и CLI
живут в ``tools/reasoning_bench.py``. Здесь только переиспользуемые
операции, которые легко тестировать на крошечной модели:

* ``score_choices`` — log-likelihood вариантов ответа (быстрый путь для
  однотокенных вариантов через ``last_logits_only=True`` и батчевый путь
  для произвольных продолжений);
* ``generate_text`` — жадная/семплированная генерация с остановкой по
  строкам (для кода и math-задач);
* нормализация ответов GSM8K / MERA / CRUXEval;
* запуск Python- и MultiPL-E-решений в подпроцессах с таймаутом.

Важно про батчевый скоринг: модель не принимает attention mask, но
padding стоит *справа* после целевого продолжения. Причинное внимание не
смотрит вправо, поэтому padding не влияет на логиты нужных позиций. Это
проверяется тестом на равенство с поколоночным forward.
"""

from __future__ import annotations

import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
import torch.nn.functional as F


@dataclass
class ChoiceScore:
    logprob: float
    n_tokens: int
    mean_logprob: float


@dataclass
class RunResult:
    passed: bool
    error: str = ""
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


# --------------------------------------------------------------- токенизация
def encode_text(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


def decode_ids(tokenizer, ids: list[int], skip_special_tokens: bool = False) -> str:
    if not ids:
        return ""
    return tokenizer.decode([int(i) for i in ids],
                            skip_special_tokens=skip_special_tokens)


def _split_continuation(tokenizer, context: str, continuation: str):
    """Возвращает (ctx_ids, cont_ids, full_ids) с корректной границей BPE.

    В идеале контекст — префикс полной токенизации. Если на стыке произошло
    слияние (редкий случай для BPE), откатываемся к отдельной токенизации
    продолжения, чтобы не потерять целевые токены.
    """
    ctx_ids = encode_text(tokenizer, context)
    full_ids = encode_text(tokenizer, context + continuation)
    if (
        len(full_ids) > len(ctx_ids)
        and full_ids[: len(ctx_ids)] == ctx_ids
    ):
        return ctx_ids, full_ids[len(ctx_ids):], full_ids
    cont_ids = encode_text(tokenizer, continuation)
    return ctx_ids, cont_ids, ctx_ids + cont_ids


# ------------------------------------------------------------------- скоринг
def _log_probs_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits.float(), dim=-1)


@torch.no_grad()
def score_continuations(
    model,
    tokenizer,
    pairs: list[tuple[str, str]],
    batch_size: int = 4,
    progress_cb=None,
) -> list[ChoiceScore]:
    """Суммарный log P(continuation | context) для списка пар.

    Батчи сортируются по длине (меньше padding), но результаты возвращаются
    в исходном порядке. При OOM батч автоматически дробится.
    """
    device = next(model.parameters()).device
    pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 0

    items = []
    for idx, (context, continuation) in enumerate(pairs):
        ctx_ids, cont_ids, full_ids = _split_continuation(
            tokenizer, context, continuation
        )
        if not ctx_ids:
            raise ValueError("пустой контекст для скоринга")
        if not cont_ids:
            raise ValueError("пустое продолжение для скоринга")
        items.append((len(full_ids), idx, full_ids, len(ctx_ids), ctx_ids, cont_ids))
    # Длинные пары обрабатываем с меньшим effective batch; сортировка по
    # длине уменьшает объём padding и разброс памяти.
    items.sort(key=lambda x: x[0])
    results: list[ChoiceScore | None] = [None] * len(pairs)

    def run_bucket(bucket):
        if not bucket:
            return
        B = len(bucket)
        max_len = max(x[0] for x in bucket)
        x = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        for b, (total_len, _idx, full_ids, _ctx_len, _ctx, _cont) in enumerate(bucket):
            x[b, :total_len] = torch.tensor(full_ids, dtype=torch.long, device=device)
        try:
            out = model(x, use_mtp=False)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            is_oom = (
                isinstance(exc, torch.cuda.OutOfMemoryError)
                or "out of memory" in str(exc).lower()
            )
            if not is_oom:
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if B == 1:
                raise
            mid = B // 2
            del x
            run_bucket(bucket[:mid])
            run_bucket(bucket[mid:])
            return
        logits = out["logits"]
        for b, (total_len, idx, full_ids, ctx_len, _ctx, cont_ids) in enumerate(bucket):
            # Продолжение занимает full_ids[ctx_len:total_len]; его предсказывают
            # логиты позиций ctx_len-1 .. total_len-2.
            start = ctx_len
            end = total_len
            if end <= start:
                raise ValueError("пустое продолжение после токенизации")
            lp = _log_probs_from_logits(logits[b, start - 1:end - 1])
            targets = torch.tensor(
                full_ids[start:end], dtype=torch.long, device=lp.device
            )
            sum_lp = float(
                lp.gather(1, targets.unsqueeze(1)).sum().item()
            )
            n_tok = end - start
            results[idx] = ChoiceScore(
                logprob=sum_lp,
                n_tokens=n_tok,
                mean_logprob=sum_lp / max(1, n_tok),
            )
        del out, logits, x
        if progress_cb is not None:
            progress_cb(B)

    # Разбиваем на батчи; для очень длинных последовательностей уменьшаем
    # размер батча, чтобы не упираться в VRAM на 16 ГиБ.
    pos = 0
    while pos < len(items):
        longest = items[min(pos + batch_size - 1, len(items) - 1)][0]
        eff = batch_size
        if longest > 2048:
            eff = min(eff, 2)
        if longest > 4096:
            eff = min(eff, 1)
        run_bucket(items[pos:pos + eff])
        pos += eff
    return [r for r in results if r is not None]


@torch.no_grad()
def score_choices(
    model,
    tokenizer,
    context: str,
    continuations: list[str],
    batch_size: int = 4,
) -> list[ChoiceScore]:
    """Log P(continuation | context) для вариантов ответа.

    Быстрый путь: если все продолжения — ровно один токен после общего
    контекста, считается один forward с ``last_logits_only=True`` (без
    материализации логитов по всем позициям). Иначе используется общий
    батчевый ``score_continuations``.
    """
    if not continuations:
        return []
    device = next(model.parameters()).device
    ctx_ids = encode_text(tokenizer, context)
    if not ctx_ids:
        raise ValueError("пустой контекст для скоринга")
    cont_tokens: list[int] = []
    fast = True
    for cont in continuations:
        full_ids = encode_text(tokenizer, context + cont)
        if not (len(full_ids) == len(ctx_ids) + 1 and full_ids[:len(ctx_ids)] == ctx_ids):
            fast = False
            break
        cont_tokens.append(full_ids[-1])
    if fast:
        x = torch.tensor([ctx_ids], dtype=torch.long, device=device)
        out = model(x, use_mtp=False, last_logits_only=True)
        lp = _log_probs_from_logits(out["logits"][0, -1])
        scores = []
        for tok in cont_tokens:
            v = float(lp[tok].item())
            scores.append(ChoiceScore(logprob=v, n_tokens=1, mean_logprob=v))
        return scores
    pairs = [(context, cont) for cont in continuations]
    return score_continuations(model, tokenizer, pairs, batch_size=batch_size)


# ------------------------------------------------------------------ генерация
class _StopGeneration(Exception):
    pass


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    stop_strings: tuple[str, ...] | list[str] = (),
    temperature: float = 0.0,
    seed: int = 0,
    max_context: int | None = None,
    device=None,
) -> dict:
    """Генерация с остановкой по EOS или любой из строк ``stop_strings``.

    Возвращает dict(text, ids, elapsed, stopped). Остановка по строке
    проверяется инкрементально по декодированному тексту; в результат строка
    и всё после неё не попадают.
    """
    from .inference import generate

    prompt_ids = encode_text(tokenizer, prompt)
    if not prompt_ids:
        prompt_ids = [int(tokenizer.token_to_id("</s>") or 2)]
    eos_id = tokenizer.token_to_id("</s>")
    stops = tuple(s for s in stop_strings if s)
    generated: list[int] = []
    stopped = False

    def decode_new() -> str:
        return decode_ids(tokenizer, generated, skip_special_tokens=False)

    def on_token(tok_id: int) -> None:
        nonlocal stopped
        if eos_id is not None and int(tok_id) == int(eos_id):
            # EOS не включаем в текст; generate сам завершит цикл после callback.
            return
        generated.append(int(tok_id))
        text = decode_new()
        for s in stops:
            if s in text:
                stopped = True
                raise _StopGeneration()

    t0 = time.perf_counter()
    try:
        ret, _elapsed = generate(
            model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=0 if temperature <= 0 else 50,
            top_p=1.0,
            max_context=max_context,
            eos_id=eos_id,
            seed=seed,
            device=device,
            on_token=on_token,
        )
        # Штатное завершение: в ret может быть EOS, его отбрасываем.
        generated = [int(t) for t in ret if eos_id is None or int(t) != int(eos_id)]
    except _StopGeneration:
        pass
    elapsed = time.perf_counter() - t0
    text = decode_ids(tokenizer, generated, skip_special_tokens=False)
    # Отрезаем остановившуюся строку (callback мог сработать на токене,
    # который содержит стоп-строку вместе с лишним суффиксом).
    cut = len(text)
    for s in stops:
        pos = text.find(s)
        if pos != -1:
            cut = min(cut, pos)
    text = text[:cut]
    return {"text": text, "ids": generated, "elapsed": elapsed, "stopped": stopped}


# ------------------------------------------------------- разбор ответов/метрик
_GSM_FINAL_RE = re.compile(r"####\s*([^\n]+)")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_INT_RE = re.compile(r"-?\d+")


def _to_decimal(s: str) -> Decimal | None:
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    if not s:
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def extract_gsm8k_answer(text: str) -> str | None:
    """Извлекает финальное число как в GSM8K (после ####, иначе последнее)."""
    m = _GSM_FINAL_RE.search(text)
    if m:
        nums = _NUM_RE.findall(m.group(1))
        if nums:
            return nums[-1]
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def grade_gsm8k(pred_text: str, gold_answer: str) -> tuple[bool, str | None]:
    gold = extract_gsm8k_answer(gold_answer)
    pred = extract_gsm8k_answer(pred_text)
    if gold is None or pred is None:
        return False, pred
    g, p = _to_decimal(gold), _to_decimal(pred)
    if g is not None and p is not None:
        return g == p, pred
    return gold.strip() == pred.strip(), pred


def extract_first_number(text: str) -> str | None:
    m = _INT_RE.search(text)
    return m.group(0) if m else None


def grade_numeric(pred_text: str, gold: str) -> tuple[bool, str | None]:
    pred = extract_first_number(pred_text)
    if pred is None:
        return False, None
    g, p = _to_decimal(gold), _to_decimal(pred)
    if g is None or p is None:
        return False, pred
    return g == p, pred


def normalize_crux_answer(text: str) -> str:
    s = text.strip()
    # Если модель обернула ответ в markdown-блок, берём содержимое.
    if "```" in s:
        parts = s.split("```")
        if len(parts) >= 3:
            inner = parts[1]
            if "\n" in inner:
                inner = inner.split("\n", 1)[1]
            s = inner.strip()
    # Убираем частые ведущие метки вида "Output: ..." / "Input: ...".
    for prefix in ("Output:", "Input:", "Ответ:", "Output", "Input"):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
            break
    return s.strip()


def grade_cruxeval(pred_text: str, gold: str) -> tuple[bool, str]:
    pred = normalize_crux_answer(pred_text)
    return pred == gold.strip(), pred


# ------------------------------------------------------------ запуск программ
def _minimal_env(cwd: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    tmp = cwd / ".tmp"
    tmp.mkdir(exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(cwd),
        "TMPDIR": str(tmp),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",
    }
    # rustc из /snap/bin — это rustup-shim: ему нужен реальный RUSTUP_HOME,
    # иначе он не находит установленный toolchain при подменённом HOME.
    for key in ("RUSTUP_HOME", "CARGO_HOME"):
        val = os.environ.get(key)
        if not val:
            default = Path.home() / (".rustup" if key == "RUSTUP_HOME" else ".cargo")
            if default.is_dir():
                val = str(default)
        if val:
            env[key] = val
    if extra:
        env.update(extra)
    return env


def _apply_limits(cpu_sec: int, mem_mb: int | None):
    def _fn():
        try:
            resource.setrlimit(
                resource.RLIMIT_CPU, (cpu_sec, cpu_sec + 1)
            )
        except (ValueError, OSError):
            pass
        if mem_mb:
            try:
                n = int(mem_mb) * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (n, n))
            except (ValueError, OSError):
                pass
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024,) * 2)
        except (ValueError, OSError):
            pass
    return _fn


def run_subprocess(
    cmd: list[str],
    cwd: str | Path,
    timeout: float = 15.0,
    mem_mb: int | None = 4096,
    stdin_text: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> RunResult:
    cwd = Path(cwd)
    env = _minimal_env(cwd, extra_env)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            preexec_fn=_apply_limits(max(1, int(timeout)), mem_mb),
        )
    except OSError as exc:
        return RunResult(False, error=f"spawn: {exc}")
    try:
        out, err = proc.communicate(input=stdin_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            out, err = proc.communicate(timeout=2)
        except Exception:
            out, err = "", ""
        return RunResult(False, error="timeout", stdout=out, stderr=err,
                         timed_out=True)
    if proc.returncode == 0:
        return RunResult(True, stdout=out, stderr=err)
    err_tail = (err or out or f"exit {proc.returncode}")[-500:]
    return RunResult(False, error=f"exit {proc.returncode}: {err_tail}",
                     stdout=out, stderr=err)


def strip_code_fences(text: str) -> str:
    s = text
    if "```" in s:
        blocks = s.split("```")
        # Берём самый длинный блок — обычно это код, а не пояснение.
        candidates = []
        for i, block in enumerate(blocks):
            if i % 2 == 1:
                body = block
                if "\n" in body:
                    first, rest = body.split("\n", 1)
                    if first.strip().lower() in (
                        "python", "py", "javascript", "js", "go", "rust",
                        "java", "cpp", "c++", "c",
                    ):
                        body = rest
                candidates.append(body)
        if candidates:
            return max(candidates, key=len).strip("\n")
    return s.strip("\n")


def run_python_solution(script: str, timeout: float = 15.0) -> RunResult:
    with tempfile.TemporaryDirectory(prefix="bench_py_") as td:
        path = Path(td) / "main.py"
        path.write_text(script, encoding="utf-8")
        return run_subprocess(
            [sys.executable, "-I", str(path)],
            cwd=td,
            timeout=timeout,
            mem_mb=4096,
        )


def humaneval_script(prompt: str, completion: str, test: str,
                     entry_point: str) -> str:
    return (
        prompt + completion + "\n" + test
        + f"\n\ncheck({entry_point})\n"
    )


def mbpp_script(code: str, test: str, test_imports=None) -> str:
    imports = "\n".join(test_imports or [])
    return (imports + "\n" if imports else "") + code + "\n" + test


def ensure_javatuples(cache_dir: str | Path | None = None) -> Path:
    cache = Path(cache_dir) if cache_dir else (
        Path.home() / ".cache" / "moe-llm-eval"
    )
    cache.mkdir(parents=True, exist_ok=True)
    jar = cache / "javatuples-1.2.jar"
    if jar.is_file() and jar.stat().st_size > 1000:
        return jar
    url = (
        "https://repo1.maven.org/maven2/org/javatuples/javatuples/1.2/"
        "javatuples-1.2.jar"
    )
    tmp = jar.with_suffix(".jar.tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(jar)
    return jar


def run_multipl_e(
    language: str,
    prompt: str,
    completion: str,
    tests: str,
    timeout: float = 15.0,
    compile_timeout: float = 30.0,
    cache_dir: str | Path | None = None,
) -> RunResult:
    """Собирает и запускает решение MultiPL-E в его тестовой обвязке.

    Для Go/Java/Rust/C++ тесты сами закрывают функцию/класс, поэтому
    ``prompt + completion + tests`` — полная программа (как в MultiPL-E).
    """
    language = language.lower()
    with tempfile.TemporaryDirectory(prefix=f"bench_{language}_") as td:
        tdir = Path(td)
        if language in ("js", "javascript"):
            src = prompt + completion + "\n" + tests
            path = tdir / "solution.js"
            path.write_text(src, encoding="utf-8")
            node = shutil.which("node")
            if not node:
                return RunResult(False, error="runtime missing: node")
            return run_subprocess([node, str(path)], cwd=td, timeout=timeout,
                                  mem_mb=2048)
        if language == "go":
            src = prompt + completion + "\n" + tests
            # Пакет вида *_test в единственном файле не всегда запускается
            # go test как внешний тест; заменяем имя на обычный solution и
            # передаём файл явно, чтобы не зависеть от go.mod/TMPDIR.
            src = re.sub(r"^package\s+\S+", "package solution", src, count=1,
                         flags=re.M)
            (tdir / "solution_test.go").write_text(src, encoding="utf-8")
            go = shutil.which("go")
            if not go:
                return RunResult(False, error="runtime missing: go")
            cache = Path(cache_dir) if cache_dir else (
                Path.home() / ".cache" / "moe-llm-eval"
            )
            gocache = cache / "go-build"
            gocache.mkdir(parents=True, exist_ok=True)
            return run_subprocess(
                [go, "test", "-count=1", "solution_test.go"],
                cwd=td,
                timeout=compile_timeout,
                mem_mb=4096,
                extra_env={"GOCACHE": str(gocache), "GOFLAGS": "-mod=mod"},
            )
        if language in ("rs", "rust"):
            src = prompt + completion + "\n" + tests
            (tdir / "main.rs").write_text(src, encoding="utf-8")
            rustc = shutil.which("rustc")
            if not rustc:
                return RunResult(False, error="runtime missing: rustc")
            comp = run_subprocess(
                [rustc, "-O", "main.rs", "-o", "main"],
                cwd=td,
                timeout=compile_timeout,
                mem_mb=4096,
            )
            if not comp.passed:
                return RunResult(False, error="compile: " + comp.error,
                                 stdout=comp.stdout, stderr=comp.stderr)
            return run_subprocess([str(tdir / "main")], cwd=td, timeout=timeout,
                                  mem_mb=2048)
        if language in ("cpp", "c++"):
            src = prompt + completion + "\n" + tests
            (tdir / "main.cpp").write_text(src, encoding="utf-8")
            gpp = shutil.which("g++")
            if not gpp:
                return RunResult(False, error="runtime missing: g++")
            comp = run_subprocess(
                [gpp, "-std=c++17", "-O2", "main.cpp", "-o", "main"],
                cwd=td,
                timeout=compile_timeout,
                mem_mb=4096,
            )
            if not comp.passed:
                return RunResult(False, error="compile: " + comp.error,
                                 stdout=comp.stdout, stderr=comp.stderr)
            return run_subprocess([str(tdir / "main")], cwd=td, timeout=timeout,
                                  mem_mb=2048)
        if language == "java":
            src = prompt + completion + "\n" + tests
            m = re.search(r"\bclass\s+(\w+)", prompt)
            cls = m.group(1) if m else "Problem"
            (tdir / f"{cls}.java").write_text(src, encoding="utf-8")
            javac = shutil.which("javac")
            java = shutil.which("java")
            if not javac or not java:
                return RunResult(False, error="runtime missing: javac/java")
            try:
                jar = ensure_javatuples(cache_dir)
            except Exception as exc:
                return RunResult(False, error=f"javatuples download: {exc}")
            comp = run_subprocess(
                [javac, "-encoding", "UTF-8", "-cp", str(jar),
                 f"{cls}.java"],
                cwd=td,
                timeout=compile_timeout,
                mem_mb=None,
            )
            if not comp.passed:
                return RunResult(False, error="compile: " + comp.error,
                                 stdout=comp.stdout, stderr=comp.stderr)
            return run_subprocess(
                [java, "-ea", "-cp", f".:{jar}", cls],
                cwd=td,
                timeout=timeout,
                mem_mb=None,
            )
        return RunResult(False, error=f"unknown language: {language}")
