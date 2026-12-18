"""Последние слои без activation checkpointing не меняют математику."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from moe_llm.config import ModelConfig, TrainConfig
from moe_llm.trainer import Trainer


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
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


def make_trainer(td: Path, tail: int) -> Trainer:
    cfg = tiny_cfg()
    cfg.validate()
    tc = TrainConfig(
        train_manifest=str(td / "train.bin"),
        eval_manifest="",
        output_dir=str(td / f"run-{tail}"),
        seq_len=16,
        micro_batch_seqs=1,
        gradient_accumulation_steps=2,
        max_steps=1,
        warmup_steps=1,
        eval_seq_len=16,
        save_interval=0,
        eval_interval=0,
        use_ema=False,
        dtype="float32",
        gradient_checkpointing=True,
        torch_compile=False,
        decheckpoint_tail_layers=tail,
    )
    return Trainer(cfg, tc, device="cpu")


def main():
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        rng = np.random.default_rng(0)
        rng.integers(4, 256, size=8000, dtype=np.uint16).tofile(td / "train.bin")
        tr_all = make_trainer(td, 0)
        tr_tail = make_trainer(td, 2)
        try:
            names_all = [getattr(l.forward, "__name__", "") for l in tr_all.model.layers]
            names_tail = [getattr(l.forward, "__name__", "") for l in tr_tail.model.layers]
            assert names_all == ["wrapped"] * 4, names_all
            assert names_tail == ["wrapped", "wrapped", "forward", "forward"], names_tail
            st_all = tr_all.train_step()
            st_tail = tr_tail.train_step()
            for k in ("loss", "ce", "aux", "grad_norm", "drop"):
                assert abs(float(st_all[k]) - float(st_tail[k])) < 1e-6, (
                    k, st_all[k], st_tail[k]
                )
            for (na, pa), (nb, pb) in zip(
                tr_all.model.named_parameters(),
                tr_tail.model.named_parameters(),
            ):
                assert na == nb
                assert torch.allclose(pa, pb, rtol=1e-5, atol=1e-6), na
        finally:
            tr_all.close()
            tr_tail.close()
    print("OK: decheckpoint хвостовых слоёв эквивалентен полному checkpointing")


if __name__ == "__main__":
    main()
