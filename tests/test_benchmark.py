"""Проверки ядра бенчмарков на крошечной модели и CPU (без сети).

Покрывает:
* батчевый скоринг продолжений с right-padding == поколоночный forward;
* быстрый путь score_choices (однотокенные варианты) == ручной log_softmax;
* извлечение/нормализацию ответов GSM8K, numeric, CRUXEval, strip fences;
* runner-ы кода: Python, HumanEval+/MBPP+ обвязки, MultiPL-E JS/Go/Rust/
  Java/C++ (если рантаймы установлены) — успех и провал;
* run_mc_task/run_generation_task с подменёнными загрузчиками (без HF).
"""

import sys
import tempfile
import types
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from moe_llm import benchmark as bm
from moe_llm.config import ModelConfig
from moe_llm.model import QwenMoE


# ------------------------------------------------------------- fake tokenizer
class _Enc:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    """Посимвольный токенизатор (каждый символ — отдельный токен)."""

    def __init__(self):
        self.char_to_id = {}
        self.id_to_char = {}
        self.specials = {"<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3}

    def _id(self, ch: str) -> int:
        if ch not in self.char_to_id:
            idx = 4 + len(self.char_to_id)
            self.char_to_id[ch] = idx
            self.id_to_char[idx] = ch
        return self.char_to_id[ch]

    def encode(self, text: str, add_special_tokens: bool = False):
        return _Enc([self._id(ch) for ch in text])

    def decode(self, ids, skip_special_tokens: bool = False):
        out = []
        for i in ids:
            i = int(i)
            if i in self.id_to_char:
                out.append(self.id_to_char[i])
            elif not skip_special_tokens and i < 4:
                out.append("")
        return "".join(out)

    def token_to_id(self, token: str):
        return self.specials.get(token)

    def get_vocab_size(self):
        return 4 + len(self.char_to_id)

    def get_vocab(self):
        vocab = dict(self.specials)
        vocab.update({ch: idx for ch, idx in self.char_to_id.items()})
        return vocab


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=1024,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_linear_value_heads=4,
        linear_value_head_dim=32,
        linear_layers_ratio=2,
        num_experts=4,
        num_experts_per_tok=2,
        router_top_k=2,
        num_shared_experts=1,
        moe_intermediate_size=64,
        shared_intermediate_size=128,
        num_mtp_layers=0,
        max_position_embeddings=512,
    )


def test_scoring():
    torch.manual_seed(0)
    cfg = tiny_config()
    cfg.validate()
    model = QwenMoE(cfg).eval()
    tok = FakeTokenizer()

    # Быстрый путь: однотокенные продолжения "A" и "B" после контекста.
    ctx = "Choose one:"
    scores = bm.score_choices(model, tok, ctx, ["A", "B"])
    assert len(scores) == 2
    ctx_ids = tok.encode(ctx).ids
    with torch.no_grad():
        logits = model(
            torch.tensor([ctx_ids]), use_mtp=False, last_logits_only=True
        )["logits"][0, -1]
        lp = F.log_softmax(logits.float(), dim=-1)
    for s, ch in zip(scores, ["A", "B"]):
        expected = float(lp[tok.encode(ch).ids[0]].item())
        assert abs(s.logprob - expected) < 1e-5, (s, expected)
        assert s.n_tokens == 1 and abs(s.mean_logprob - s.logprob) < 1e-9
    print("OK: score_choices fast path (single-token)")

    # Медленный путь: многотокенные продолжения разной длины, батч с
    # right-padding должен давать те же суммы, что и поколоночный forward.
    pairs = [
        ("Question: 2+2?\nAnswer:", "four"),
        ("Question: capital of France?\nAnswer:", "Paris"),
        ("Short:", "a much longer continuation"),
        ("Another context:", "xy"),
    ]
    batched = bm.score_continuations(model, tok, pairs, batch_size=4)
    assert len(batched) == len(pairs)
    with torch.no_grad():
        for (ctx, cont), got in zip(pairs, batched):
            ctx_ids, cont_ids, full_ids = bm._split_continuation(tok, ctx, cont)
            assert full_ids == ctx_ids + cont_ids
            logits = model(
                torch.tensor([full_ids]), use_mtp=False
            )["logits"][0]
            lp = F.log_softmax(logits.float(), dim=-1)
            expected = 0.0
            for j, target in enumerate(cont_ids):
                expected += float(lp[len(ctx_ids) - 1 + j, target].item())
            assert abs(got.logprob - expected) < 1e-5, (got, expected, ctx)
            assert got.n_tokens == len(cont_ids)
            assert abs(got.mean_logprob - expected / len(cont_ids)) < 1e-6
    # Батч size=1 (без padding) должен совпасть с батчем size=4.
    single = bm.score_continuations(model, tok, pairs, batch_size=1)
    for a, b in zip(batched, single):
        assert abs(a.logprob - b.logprob) < 1e-6
    print("OK: score_continuations batched right-padding")

    # Генерация и остановка по строке.
    gen = bm.generate_text(
        model, tok, "Hello", max_new_tokens=4, temperature=0.0, seed=0
    )
    assert isinstance(gen["text"], str)
    assert isinstance(gen["ids"], list)
    if gen["text"]:
        stopped = bm.generate_text(
            model, tok, "Hello", max_new_tokens=4, temperature=0.0,
            seed=0, stop_strings=(gen["text"][0],),
        )
        assert stopped["stopped"] is True
        assert stopped["text"] == ""
    print("OK: generate_text (greedy + stop string)")


def test_graders():
    assert bm.grade_gsm8k("blah #### 42", "#### 42.0") == (True, "42")
    assert bm.grade_gsm8k("answer is 1,000", "1000")[0]
    assert not bm.grade_gsm8k("#### 7", "#### 8")[0]
    assert bm.grade_numeric("37\n", "37")[0]
    assert bm.grade_numeric("Ответ: 37", "37")[0]
    assert not bm.grade_numeric("нет числа", "37")[0]
    assert bm.grade_cruxeval("Output: [1, 2]", "[1, 2]")[0]
    assert bm.grade_cruxeval('```\n42\n```', "42")[0]
    assert not bm.grade_cruxeval("42", "43")[0]
    assert bm.strip_code_fences("```python\nprint(1)\n```") == "print(1)"
    assert bm.strip_code_fences("```js\nlet x=1;\n```") == "let x=1;"
    print("OK: graders + strip_code_fences")


def test_python_runner():
    ok = bm.run_python_solution(
        "def f(x):\n    return x * 2\nassert f(3) == 6\n", timeout=10
    )
    assert ok.passed, ok.error
    bad = bm.run_python_solution(
        "def f(x):\n    return x\nassert f(3) == 6\n", timeout=10
    )
    assert not bad.passed
    # HumanEval+ обвязка добавляет check(entry_point)
    script = bm.humaneval_script(
        "def f(x):\n", "    return x * 2\n",
        "\ndef check(candidate):\n    assert candidate(3) == 6\n",
        "f",
    )
    assert bm.run_python_solution(script, timeout=10).passed
    # MBPP+ обвязка: код + тесты с assertion
    script = bm.mbpp_script(
        "def f(x):\n    return x * 2\n",
        "def assertion(got, exp, _):\n    assert got == exp\n"
        "assertion(f(3), 6, 0)\n",
        [],
    )
    assert bm.run_python_solution(script, timeout=10).passed
    # таймаут
    t = bm.run_python_solution("import time\ntime.sleep(5)\n", timeout=0.5)
    assert not t.passed and t.timed_out
    print("OK: python runner + HumanEval+/MBPP+ scripts + timeout")


def test_multipl_e_runners():
    import shutil

    cases = {
        "js": (
            "function add(a,b){\n", "return a+b;\n}",
            "const assert=require('node:assert');\n"
            "assert.deepEqual(add(1,2),3);\n",
            "function add(a,b){\n", "return a-b;\n}",
            "assert.deepEqual(add(1,2),3);\n",
        ),
        "go": (
            'package add_test\n\nimport "testing"\n\n'
            "func add(a int, b int) int {\n", "return a + b\n}\n",
            "func TestAdd(t *testing.T) {\n"
            "    if add(1,2) != 3 { t.Errorf(\"bad\") }\n}\n",
            'package add_test\n\nimport "testing"\n\n'
            "func add(a int, b int) int {\n", "return a - b\n}\n",
            "func TestAdd(t *testing.T) {\n"
            "    if add(1,2) != 3 { t.Errorf(\"bad\") }\n}\n",
        ),
        "rs": (
            "fn add(a: i32, b: i32) -> i32 {\n", "a + b\n",
            "}\nfn main() { assert_eq!(add(1,2), 3); }\n",
            "fn add(a: i32, b: i32) -> i32 {\n", "a - b\n",
            "}\nfn main() { assert_eq!(add(1,2), 3); }\n",
        ),
        "cpp": (
            "#include<assert.h>\nint add(int a, int b) {\n", "return a+b;\n",
            "}\nint main(){ assert(add(1,2)==3); }\n",
            "#include<assert.h>\nint add(int a, int b) {\n", "return a-b;\n",
            "}\nint main(){ assert(add(1,2)==3); }\n",
        ),
        "java": (
            "import java.util.*;\nclass Problem {\n"
            "    public static int add(int a, int b) {\n", "return a + b;\n",
            "    }\n    public static void main(String[] args) {\n"
            "        assert(add(1,2) == 3);\n    }\n}\n",
            "import java.util.*;\nclass Problem {\n"
            "    public static int add(int a, int b) {\n", "return a - b;\n",
            "    }\n    public static void main(String[] args) {\n"
            "        assert(add(1,2) == 3);\n    }\n}\n",
        ),
    }
    bins = {
        "js": "node", "go": "go", "rs": "rustc", "cpp": "g++",
        "java": "javac",
    }
    cache = Path(tempfile.mkdtemp(prefix="bench_cache_"))
    tested = []
    for lang, (p, c, t, bp, bc, bt) in cases.items():
        if not shutil.which(bins[lang]):
            print(f"SKIP MultiPL-E {lang}: нет {bins[lang]}")
            continue
        if lang == "java" and not shutil.which("java"):
            print("SKIP MultiPL-E java: нет java")
            continue
        r = bm.run_multipl_e(
            lang, p, c, t, timeout=10, compile_timeout=60, cache_dir=cache
        )
        assert r.passed, f"{lang}: {r.error}"
        bad = bm.run_multipl_e(
            lang, bp, bc, bt, timeout=10, compile_timeout=60, cache_dir=cache
        )
        assert not bad.passed, f"{lang}: неверное решение прошло"
        tested.append(lang)
    print(f"OK: MultiPL-E runners ({', '.join(tested) or 'нет рантаймов'})")


def test_task_runner_monkeypatched():
    import tools.reasoning_bench as rb

    torch.manual_seed(1)
    cfg_model = tiny_config()
    model = QwenMoE(cfg_model).eval()
    tok = FakeTokenizer()
    args = types.SimpleNamespace(
        batch_size=2, limit=0, fewshot=None, max_new_tokens=4,
        log_every=0, seed=0, code_timeout=5, code_compile_timeout=10,
        code_cache_dir=None, cache_dir=None,
    )
    cfg = rb.load_cfg(None)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        old_mc, old_gen = rb.load_mc_examples, rb.load_gsm8k_examples
        try:
            rb.load_mc_examples = lambda name, a, c: (
                [
                    {"id": "0", "prompt": "Q:", "choices": [" A", " B"],
                     "gold": "A", "gold_idx": 0},
                    {"id": "1", "prompt": "Q2:", "choices": [" A", " B"],
                     "gold": "B", "gold_idx": 1},
                ],
                "mc",
                "fake",
            )
            res = rb.run_mc_task("mera_parus", model, tok, args, cfg, td)
            assert res["status"] == "ok" and res["n"] == 2
            assert 0.0 <= res["score"] <= 1.0
            assert (td / "predictions_mera_parus.jsonl").is_file()

            rb.load_gsm8k_examples = lambda name, a, c: [
                {"id": "g0", "prompt": "Question: 2+2?\nAnswer:",
                 "gold": "#### 4"}
            ]
            res = rb.run_generation_task("gsm8k", model, tok, args, cfg, td)
            assert res["status"] == "ok" and res["n"] == 1
            assert res["primary_metric"] == "exact_match"
            assert (td / "predictions_gsm8k.jsonl").is_file()
        finally:
            rb.load_mc_examples, rb.load_gsm8k_examples = old_mc, old_gen

        meta = {"ckpt": "x", "tokenizer": "y", "step": 1, "ema": False,
                "device": "cpu", "dtype": "float32"}
        rb.write_summary(td, meta, {"mera_parus": res}, ["mera_parus"])
        assert (td / "summary.json").is_file()
        assert (td / "summary.txt").is_file()
    print("OK: run_mc_task / run_generation_task / summary")


def main():
    test_scoring()
    test_graders()
    test_python_runner()
    test_multipl_e_runners()
    test_task_runner_monkeypatched()
    print("ALL OK: benchmark")


if __name__ == "__main__":
    main()
