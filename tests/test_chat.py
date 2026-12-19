"""Чат-сессия и CLI: формат промпта, стриминг, обрезка окна, команды.

Всё на крошечной модели и маленьком ByteLevel BPE-токенизаторе, без GPU.
"""

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from tokenizers import (  # noqa: E402
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    trainers,
)

from moe_llm.chat import (  # noqa: E402
    ChatSession,
    StreamDecoder,
    format_chat_prompt,
)
from moe_llm.config import ModelConfig  # noqa: E402
from moe_llm.data import load_tokenizer  # noqa: E402
from moe_llm.inference import generate, load_model  # noqa: E402
from moe_llm.model import QwenMoE  # noqa: E402

EOS = 2


def build_tokenizer(path: Path) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    corpus = [
        "Привет, мир! Как дела? Ёжик 🦔 Москва — столица России.",
        "Пользователь: вопрос\nАссистент: ответ\nСистема: правило\n",
        "2 + 2 = 4; x^2 + y^2 = z^2. Нейросети учатся на текстах.",
        "Пока, до встречи! Спасибо за разговор.",
    ] * 10
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.save(str(path))
    return tok


def tiny_config(vocab_size: int, use_engram: bool = True) -> ModelConfig:
    kw = dict(
        vocab_size=vocab_size,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_linear_value_heads=2,
        linear_value_head_dim=32,
        linear_layers_ratio=2,
        num_experts=4,
        num_experts_per_tok=2,
        router_top_k=2,
        num_shared_experts=1,
        moe_intermediate_size=32,
        shared_intermediate_size=64,
        num_mtp_layers=0,
        max_position_embeddings=128,
    )
    if use_engram:
        kw.update(
            use_engram=True,
            engram_orders=(2, 3),
            engram_heads_per_order=8,
            engram_head_bucket=32,
            engram_conv_kernel=4,
            engram_ple_layer=1,
            engram_eos_token_id=EOS,
        )
    cfg = ModelConfig(**kw)
    cfg.validate()
    return cfg


def test_format_prompt():
    text = format_chat_prompt(
        [("привет", "здорово"), ("как дела", "норм")],
        "а ты?",
        system="будь краток",
    )
    assert text == (
        "будь краток\n"
        "привет\nздорово\n</s>\n"
        "как дела\nнорм\n</s>\n"
        "а ты?\n"
    ), repr(text)
    assert text.count("</s>") == 2
    assert "Пользователь:" not in text and "Ассистент:" not in text
    # без системы и истории
    assert format_chat_prompt([], "hi") == "hi\n"
    # turn_eos=False — старый режим: весь диалог одним документом
    assert format_chat_prompt(
        [("привет", "здорово")], "а ты?", turn_eos=False
    ) == "привет\nздорово\nа ты?\n"
    print("OK: формат чат-промпта (с EOS между репликами)")


def test_stream_decoder(tok_path: Path):
    tok = load_tokenizer(str(tok_path))
    text = "Привет, ёжик 🦔! Как дела? 2+2=4."
    ids = tok.encode(text, add_special_tokens=False).ids
    assert len(ids) > 4
    dec = StreamDecoder(tok)
    chunks = []
    for tid in ids:
        delta = dec.feed(tid)
        assert "\ufffd" not in delta, f"битый UTF-8 в потоке: {delta!r}"
        chunks.append(delta)
    chunks.append(dec.finish())
    assert "".join(chunks) == text, ("".join(chunks), text)
    assert dec.text == text

    # EOS не печатается, но корректно завершает поток
    dec2 = StreamDecoder(tok)
    out = []
    for tid in ids + [EOS]:
        out.append(dec2.feed(tid))
    out.append(dec2.finish())
    assert "".join(out) == text
    # пустой поток
    empty = StreamDecoder(tok)
    assert empty.finish() == ""
    print("OK: потоковое декодирование (включая разрезанный UTF-8 и EOS)")


def test_session_streaming_matches_generate():
    torch.manual_seed(0)
    tok = build_tokenizer(Path(tempfile.mkdtemp()) / "tok.json")
    cfg = tiny_config(tok.get_vocab_size(), use_engram=True)
    model = QwenMoE(cfg).eval()
    session = ChatSession(
        model, tok, max_context=128, max_new_tokens=10,
        temperature=0.8, top_k=20, top_p=0.9, seed=11, device="cpu",
    )

    streamed: list[int] = []
    reply, stats = session.ask("Привет", on_token=streamed.append)
    prompt_ids = tok.encode(
        format_chat_prompt([], "Привет"), add_special_tokens=False
    ).ids
    expected, _ = generate(
        model, prompt_ids, max_new_tokens=10, temperature=0.8, top_k=20,
        top_p=0.9, max_context=128, eos_id=EOS, seed=11, device="cpu",
    )
    assert streamed == expected, (streamed, expected)
    assert reply == tok.decode(expected, skip_special_tokens=True)
    assert stats["prompt_tokens"] == len(prompt_ids)
    assert stats["trimmed_pairs"] == 0
    assert stats["truncated_tokens"] == 0
    assert stats["seed"] == 11
    assert stats["new_tokens"] == len(expected) - (
        1 if expected and expected[-1] == EOS else 0
    )
    assert stats["ended_eos"] == bool(expected and expected[-1] == EOS)
    assert not stats["interrupted"]
    assert session.history == [("Привет", reply)]
    assert session.turn == 1

    # второй ход: в промпт попадает первая пара, seed сдвигается
    streamed2: list[int] = []
    reply2, stats2 = session.ask("Как дела?", on_token=streamed2.append)
    prompt2 = tok.encode(
        format_chat_prompt([("Привет", reply)], "Как дела?"),
        add_special_tokens=False,
    ).ids
    assert prompt2.count(EOS) == 1, prompt2
    expected2, _ = generate(
        model, prompt2, max_new_tokens=10, temperature=0.8, top_k=20,
        top_p=0.9, max_context=128, eos_id=EOS, seed=12, device="cpu",
    )
    assert streamed2 == expected2
    assert reply2 == tok.decode(expected2, skip_special_tokens=True)
    assert stats2["prompt_tokens"] == len(prompt2)
    assert stats2["seed"] == 12
    assert session.history == [("Привет", reply), ("Как дела?", reply2)]

    # /reset-эквивалент: история и счётчик ходов сброшены, ответ совпадает
    session.reset()
    assert session.history == [] and session.turn == 0
    reply3, stats3 = session.ask("Привет")
    assert reply3 == reply and stats3["seed"] == 11
    print("OK: ChatSession стриминг == generate, история и seed по ходам")


def test_context_trimming():
    torch.manual_seed(1)
    tok = build_tokenizer(Path(tempfile.mkdtemp()) / "tok.json")
    cfg = tiny_config(tok.get_vocab_size(), use_engram=True)
    model = QwenMoE(cfg).eval()
    session = ChatSession(
        model, tok, max_context=96, max_new_tokens=16,
        temperature=0, seed=3, system="да", device="cpu",
    )
    assert session.prompt_budget == 80
    saw_trim = False
    for i in range(8):
        message = f"вопрос {i}"
        reply, stats = session.ask(message)
        assert stats["prompt_tokens"] <= 80
        if stats["trimmed_pairs"] > 0:
            saw_trim = True
            # старые пары выкинуты из самой истории
            assert len(session.history) <= i + 1
            assert stats["truncated_tokens"] == 0
        assert len(session.history) <= 8
        assert len(session.history) >= 1
    assert saw_trim, "история не обрезалась при тесном окне"
    # системная реплика остаётся в начале промпта (пока влезает)
    assert session.format_prompt("x").startswith("да\n")

    # одна огромная реплика режется по токенам до бюджета
    long_msg = "Привет " * 100
    reply, stats = session.ask(long_msg)
    assert stats["prompt_tokens"] == 80
    assert stats["truncated_tokens"] > 0
    assert session.history[-1][0] == long_msg

    # пустое сообщение отклоняется
    for bad in ("", "   \n"):
        try:
            session.ask(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("пустое сообщение не отклонено")
    print("OK: обрезка истории и промпта под окно контекста")


def test_interrupt():
    torch.manual_seed(2)
    tok = build_tokenizer(Path(tempfile.mkdtemp()) / "tok.json")
    cfg = tiny_config(tok.get_vocab_size(), use_engram=False)
    model = QwenMoE(cfg).eval()
    session = ChatSession(
        model, tok, max_context=64, max_new_tokens=12,
        temperature=0, seed=1, device="cpu",
    )

    seen: list[int] = []

    def on_token(tid: int) -> None:
        seen.append(tid)
        if len(seen) == 1:
            raise KeyboardInterrupt

    reply, stats = session.ask("Привет", on_token=on_token)
    assert stats["interrupted"] is True
    assert len(seen) == 1
    assert reply == tok.decode(seen, skip_special_tokens=True)
    assert stats["new_tokens"] == len(seen) - (1 if seen[-1] == EOS else 0)
    assert session.history and session.history[-1][0] == "Привет"
    print("OK: прерывание генерации сохраняет частичный ответ")


def test_cli_e2e():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tok_path = td / "tok.json"
        tok = build_tokenizer(tok_path)
        torch.manual_seed(5)
        cfg = tiny_config(tok.get_vocab_size(), use_engram=False)
        model = QwenMoE(cfg).eval()
        ckpt = td / "step-3"
        ckpt.mkdir()
        payload = {
            "step": 3,
            "model": {k: v.detach().clone()
                      for k, v in model.state_dict().items()},
            "has_ema": False,
        }
        torch.save(payload, ckpt / "model.pt")
        torch.save(payload, ckpt / "weights.pt")
        (ckpt / "config.json").write_text(
            json.dumps({"model": asdict(cfg)}, ensure_ascii=False),
            encoding="utf-8",
        )
        loaded, _, _ = load_model(ckpt, device="cpu", dtype="float32")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        base = [
            sys.executable, str(ROOT / "tools" / "chat.py"),
            "--ckpt", str(ckpt), "--tokenizer", str(tok_path),
            "--device", "cpu", "--dtype", "float32",
            "--max-context", "64", "--max-new-tokens", "4",
            "--temperature", "0", "--seed", "7", "--no-stats",
        ]

        # многоходовой stdin: /reset сбрасывает историю, затем выход
        proc = subprocess.run(
            base, input="Привет\n/reset\nПока\n/exit\n",
            text=True, capture_output=True, cwd=ROOT, env=env, timeout=180,
        )
        assert proc.returncode == 0, proc.stderr
        ref = ChatSession(
            loaded, tok, max_context=64, max_new_tokens=4,
            temperature=0, seed=7, device="cpu",
        )
        r1, _ = ref.ask("Привет")
        ref.reset()
        r2, _ = ref.ask("Пока")
        assert proc.stdout == r1 + "\n" + r2 + "\n", (
            repr(proc.stdout), repr(r1 + "\n" + r2 + "\n")
        )
        assert "история очищена" in proc.stderr

        # one-shot через --prompt
        proc2 = subprocess.run(
            base + ["--prompt", "Привет"],
            text=True, capture_output=True, cwd=ROOT, env=env, timeout=180,
        )
        assert proc2.returncode == 0, proc2.stderr
        assert proc2.stdout == r1 + "\n", (repr(proc2.stdout), repr(r1))

        # цвет текста ответа (--color always) и отсутствие меток ролей
        proc3 = subprocess.run(
            base + ["--prompt", "Привет", "--color", "always"],
            text=True, capture_output=True, cwd=ROOT, env=env, timeout=180,
        )
        assert proc3.returncode == 0, proc3.stderr
        assert "\x1b[32m" in proc3.stdout and "\x1b[0m" in proc3.stdout
        assert r1 in proc3.stdout
        for stream in (proc.stdout, proc.stderr, proc3.stdout, proc3.stderr):
            assert "Ассистент:" not in stream and "Вы:" not in stream
    print("OK: CLI-чат (stdin-диалог, /reset, /exit, --prompt, цвета)")


def main():
    with tempfile.TemporaryDirectory() as td:
        tok_path = Path(td) / "tok.json"
        build_tokenizer(tok_path)
        test_format_prompt()
        test_stream_decoder(tok_path)
    test_session_streaming_matches_generate()
    test_context_trimming()
    test_interrupt()
    test_cli_e2e()
    print("ALL OK: чат")


if __name__ == "__main__":
    main()
