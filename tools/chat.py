#!/usr/bin/env python3
"""Интерактивный CLI-чат обученным чекпоинтом.

    # последний чекпоинт из runs/papai0.2-moe-2b (дефолт в inference.py)
    .venv/bin/python tools/chat.py --ckpt runs/papai03-moe-2b/step-21000

    # один вопрос и выход (ответ — в stdout, статистика — в stderr)
    .venv/bin/python tools/chat.py --ckpt runs/papai03-moe-2b/step-21000 \
        --prompt "Москва — столица" --max-new-tokens 64 --temperature 0

    # системная реплика, параметры сэмплирования и окно контекста
    .venv/bin/python tools/chat.py --ckpt runs/papai03-moe-2b/step-21000 \
        --system "Ты — математик." --temperature 0.7 --top-p 0.9 \
        --max-context 8192

В интерактивном режиме: ``/clear`` — очистить экран и историю, ``/reset`` —
очистить только историю, ``/help`` — справка, ``/exit`` (или ``/quit``,
Ctrl+D) — выход, Ctrl+C — прервать ответ.
"""

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from moe_llm.chat import (  # noqa: E402
    ChatSession,
    StreamDecoder,
    DEFAULT_ASSISTANT_TAG,
    DEFAULT_SYSTEM_TAG,
    DEFAULT_USER_TAG,
)
from moe_llm.data import load_tokenizer  # noqa: E402
from moe_llm.inference import load_model  # noqa: E402

HELP = """Команды:
  /clear — очистить экран и сбросить историю диалога
  /reset — сбросить историю диалога (без очистки экрана)
  /help  — эта справка
  /exit, /quit — выйти (также Ctrl+D)
Ctrl+C во время ответа прерывает генерацию (частичный ответ остаётся в истории)."""


def _print_stats(stats: dict) -> None:
    parts = [
        f"{stats['new_tokens']} ток",
        f"{stats['tok_per_s']:.1f} ток/с",
    ]
    if stats["trimmed_pairs"]:
        parts.append(f"история −{stats['trimmed_pairs']} реплик")
    if stats["truncated_tokens"]:
        parts.append(f"промпт обрезан на {stats['truncated_tokens']} ток")
    if stats["ended_eos"]:
        parts.append("EOS")
    if stats["interrupted"]:
        parts.append("прервано")
    print("[" + " · ".join(parts) + "]", file=sys.stderr, flush=True)


def run_turn(session: ChatSession, user_text: str, *, show_role: bool,
             show_stats: bool) -> None:
    """Одна реплика с потоковым выводом ответа."""
    decoder = StreamDecoder(session.tokenizer)
    if show_role:
        print(f"{session.assistant_tag}: ", end="", flush=True)

    def on_token(token_id: int) -> None:
        delta = decoder.feed(token_id)
        if delta:
            print(delta, end="", flush=True)

    reply, stats = session.ask(user_text, on_token=on_token)
    tail = decoder.finish()
    if tail:
        print(tail, end="", flush=True)
    print(flush=True)
    if show_stats:
        _print_stats(stats)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CLI-чат с обученной моделью")
    ap.add_argument("--ckpt", default=None,
                    help="model.pt, папка step-* или корень runs "
                         "(по умолчанию — дефолтный чекпоинт из inference.py)")
    ap.add_argument("--tokenizer", default="data/ru/bpe-64k-math.json")
    ap.add_argument("--prompt", default=None,
                    help="один вопрос и выход; '-' — прочитать из stdin")
    ap.add_argument("--system", default="",
                    help="системная реплика (в начало диалога)")
    ap.add_argument("--max-context", type=int, default=None,
                    help="окно контекста (по умолчанию min(max_position_embeddings, 8192))")
    ap.add_argument("--max-new-tokens", type=int, default=256,
                    help="максимум токенов ответа на реплику")
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="0 — жадная генерация")
    ap.add_argument("--top-k", type=int, default=50, help="0 — без ограничения")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--user-tag", default=DEFAULT_USER_TAG)
    ap.add_argument("--assistant-tag", default=DEFAULT_ASSISTANT_TAG)
    ap.add_argument("--system-tag", default=DEFAULT_SYSTEM_TAG)
    ap.add_argument("--no-stats", action="store_true",
                    help="не печатать строку статистики после ответа")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16" if torch.cuda.is_available() else "float32",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--ema", action="store_true", help="взять EMA-веса из чекпоинта")
    ap.add_argument("--no-fla", action="store_true",
                    help="torch-путь GatedDeltaNet вместо Triton-ядра")
    args = ap.parse_args(argv)

    if args.no_fla:
        import moe_llm.gated_delta as gd

        gd._USE_FLA = False

    tok = load_tokenizer(args.tokenizer)
    model, cfg, meta = load_model(
        args.ckpt, device=args.device, dtype=args.dtype, use_ema=args.ema
    )

    max_context = args.max_context
    if max_context is None:
        max_context = min(cfg.max_position_embeddings, 8192)
    elif max_context > cfg.max_position_embeddings:
        print(
            f"max_context {max_context} > max_position_embeddings "
            f"{cfg.max_position_embeddings}: ограничиваю",
            file=sys.stderr,
        )
        max_context = cfg.max_position_embeddings
    if max_context < 2:
        ap.error("max_context должен быть >= 2")

    try:
        session = ChatSession(
            model, tok,
            max_context=max_context,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            system=args.system,
            user_tag=args.user_tag,
            assistant_tag=args.assistant_tag,
            system_tag=args.system_tag,
        )
    except ValueError as e:
        ap.error(str(e))

    header = [
        f"чекпоинт: {meta['path']} (шаг {meta['step']}, "
        f"EMA={'да' if meta['ema'] else 'нет'}, {meta['dtype']}/{meta['device']})"
    ]
    if meta["missing_keys"]:
        header.append(f"внимание: нет ключей: {meta['missing_keys'][:5]}")
    if meta["unexpected_keys"]:
        header.append(f"внимание: лишние ключи: {meta['unexpected_keys'][:5]}")
    header.append(
        f"контекст {max_context} ток (промпт ≤ {session.prompt_budget}, "
        f"ответ ≤ {args.max_new_tokens}); t={args.temperature}, "
        f"top-k={args.top_k}, top-p={args.top_p}"
    )
    for line in header:
        print(line, file=sys.stderr)
    show_stats = not args.no_stats

    if args.prompt is not None:
        prompt_text = sys.stdin.read() if args.prompt == "-" else args.prompt
        prompt_text = prompt_text.rstrip("\n")
        if not prompt_text.strip():
            ap.error("пустой промпт")
        try:
            run_turn(session, prompt_text, show_role=False,
                     show_stats=show_stats)
        except KeyboardInterrupt:
            print(file=sys.stderr)
        return 0

    interactive = sys.stdin.isatty()
    hint = "чат: /clear, /reset, /help, /exit; Ctrl+C — прервать ответ"
    if interactive:
        print(hint, file=sys.stderr)
    while True:
        try:
            if interactive:
                line = input("Вы: ")
            else:
                line = sys.stdin.readline()
                if line == "":
                    break
                line = line.rstrip("\n")
        except EOFError:
            break
        except KeyboardInterrupt:
            print(file=sys.stderr)
            break

        text = line.strip()
        if not text:
            continue
        if text in ("/exit", "/quit"):
            break
        if text == "/clear":
            session.reset()
            if sys.stdout.isatty() and interactive:
                sys.stdout.write("\033[2J\033[H")
                sys.stdout.flush()
                for line in header:
                    print(line, file=sys.stderr)
                print(hint, file=sys.stderr)
            print("история очищена", file=sys.stderr)
            continue
        if text == "/reset":
            session.reset()
            print("история очищена", file=sys.stderr)
            continue
        if text == "/help":
            print(HELP, file=sys.stderr)
            continue
        if text.startswith("/"):
            print(f"неизвестная команда {text}; /help — справка",
                  file=sys.stderr)
            continue
        try:
            run_turn(session, text, show_role=interactive,
                     show_stats=show_stats)
        except KeyboardInterrupt:
            print(file=sys.stderr)
            continue
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
