#!/usr/bin/env python3
"""Быстрый smoke-набор для проверки всего пайплайна на GPU.

1. маленький BPE-токенизатор (8k) на ~10MB текста — минуты;
2. корпус ~30M токенов из 200k документов;
3. прогон 30 шагов.

    python3 tools/smoke.py
"""

import os

# снижает фрагментацию и пик VRAM при int8-состояниях (важно на 16 ГБ)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_llm.config import ModelConfig, TrainConfig  # noqa: E402
from moe_llm.data import (  # noqa: E402
    DEFAULT_SOURCES,
    SOURCE_ITERS,
    build_bpe,
    load_tokenizer,
    normalize,
    passes_filter,
)
from moe_llm.model import estimate_counts  # noqa: E402

OUT = Path("data/smoke")


def sample_text(limit_docs: int):
    """По кругу из источников, пока не наберём limit_docs отфильтрованных."""
    active = {s.name: SOURCE_ITERS[s.name]() for s in DEFAULT_SOURCES if s.enabled}
    got = 0
    while active and got < limit_docs:
        for name in list(active):
            try:
                raw = next(active[name])
            except StopIteration:
                del active[name]
                continue
            t = normalize(raw)
            if passes_filter(t):
                yield t
                got += 1
                if got >= limit_docs:
                    break


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true",
                    help="крошечная модель (проверка цикла обучения на CPU)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--mb", type=int, default=1, help="micro-batch (последовательностей в батче)")
    ap.add_argument("--no-fla", action="store_true", help="отключить Triton-ядро fla")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    tok_path = OUT / "bpe-8k.json"
    t0 = time.time()
    if not tok_path.exists():
        print("токенизация smoke-выборки для BPE...")
        build_bpe(sample_text(15_000), 8192, str(tok_path), progress=False)
    tok = load_tokenizer(str(tok_path))

    corpus = OUT / "train"
    if not corpus.with_suffix(".bin").exists():
        from moe_llm.data import SourceSpec, tokenize_corpus

        print("сборка smoke-корпуса (~30M токенов)...")
        tokenize_corpus(tok, DEFAULT_SOURCES, str(corpus), 25_000_000, seed=0)
        tokenize_corpus(tok, DEFAULT_SOURCES, str(corpus) + "_eval", 3_000_000, seed=1)

    if args.no_fla:
        import moe_llm.gated_delta as _gd

        _gd._USE_FLA = False

    if args.tiny:
        mc = ModelConfig(
            vocab_size=8192, hidden_size=256, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=64,
            num_linear_value_heads=4, linear_value_head_dim=64,
            num_experts=8, num_experts_per_tok=2, router_top_k=2,
            num_shared_experts=1, moe_intermediate_size=128,
            shared_intermediate_size=256,
        )
    else:
        mc = ModelConfig(vocab_size=8192)
    mc.validate()
    c = estimate_counts(mc)
    print(f"smoke-модель: {c['total']/1e9:.2f}B полных / {c['active']/1e6:.0f}M активных")

    tc = TrainConfig(
        train_manifest=str(corpus.with_suffix(".bin")),
        eval_manifest=str(OUT / "train_eval.bin"),
        seq_len=args.seq_len,
        micro_batch_seqs=args.mb,
        gradient_accumulation_steps=args.accum,
        max_steps=args.steps,
        # короткий прогон — быстрый разгон; длинный (тест сходимости) — плавный
        warmup_steps=min(50, max(1, args.steps // 5)),
        log_interval=1,
        eval_interval=15,
        eval_batches=5,
        save_interval=args.steps,
        output_dir="runs/smoke-tiny" if args.tiny else "runs/smoke",
    )
    from moe_llm.trainer import Trainer

    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    tr = Trainer(mc, tc, device=device)
    tr.fit()
    if device == "cuda":
        import torch

        print(
            f"VRAM peak: alloc {torch.cuda.max_memory_allocated()/2**30:.1f} GiB"
            f" / reserved {torch.cuda.max_memory_reserved()/2**30:.1f} GiB"
        )
    print(f"smoke готов за {time.time()-t0:.0f} c")


if __name__ == "__main__":
    main()
