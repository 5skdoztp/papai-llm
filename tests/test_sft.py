"""SFT: маскирование prompt, упаковка tokens/mask, fine-tune runner (CPU)."""

import json
import os
import random
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from moe_llm.config import ModelConfig, TrainConfig
from moe_llm.data import load_corpus_tokenizer
from moe_llm.model import QwenMoE
from moe_llm.optimizer import EMA, Int8AdamW
from moe_llm.sft import (
    IGNORE_INDEX,
    SFTMmapDataset,
    SFTWriter,
    encode_sft_example,
    sft_paths,
)
from moe_llm.trainer import load_pretrained_weights, save_ckpt

TOK_PATH = str(ROOT / "data/ru/bpe-64k-math.json")


def tiny_model_dict() -> dict:
    return asdict(ModelConfig(
        vocab_size=65536,
        hidden_size=64,
        num_hidden_layers=2,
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
        use_engram=True,
        engram_orders=(2, 3),
        engram_heads_per_order=8,
        engram_head_bucket=32,
        engram_conv_kernel=4,
        engram_ple_layer=1,
        engram_eos_token_id=2,
    ))


def test_encode_masking():
    tok = load_corpus_tokenizer(TOK_PATH)
    prompt, response = "Ответ:", " A"
    ids, mask = encode_sft_example(tok, prompt, response, eos_id=2)
    ctx = tok.encode(prompt, add_special_tokens=False).ids
    full = tok.encode(prompt + response, add_special_tokens=False).ids
    assert ids[-1] == 2, "EOS должен быть в конце"
    assert mask[:len(ctx)] == [0] * len(ctx), "prompt должен быть замаскирован"
    assert all(m == 1 for m in mask[len(ctx):]), "response+EOS должны иметь loss"
    assert len(ids) == len(mask)
    assert ids[:len(ctx)] == ctx
    assert ids[len(ctx):-1] == full[len(ctx):]
    raw_ids, raw_mask = encode_sft_example(
        tok, "Просто документ.", "", eos_id=2, raw_lm=True
    )
    assert raw_ids[-1] == 2 and raw_mask == [1] * len(raw_ids)
    print("OK: encode_sft_example маскирует prompt и включает response+EOS")


def test_writer_and_dataset():
    tok = load_corpus_tokenizer(TOK_PATH)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        prefix = td / "sft"
        w = SFTWriter(prefix, tok, tokenizer_path=TOK_PATH,
                      eos_id=2, max_example_tokens=2048)
        assert w.add_example("Вопрос: 2+2?\nОтвет:", " 4", "toy")
        assert w.add_example("Question: cat?\nAnswer:", " yes", "toy")
        assert w.add_example("ctx ответ", "", "toy", raw_lm=True)
        meta = w.close()
        tokens_p, mask_p, meta_p = sft_paths(prefix)
        assert tokens_p.is_file() and mask_p.is_file() and meta_p.is_file()
        assert meta["examples"] == 3 and meta["tokens"] > 0
        assert meta["supervised_tokens"] < meta["tokens"]
        # seq_len = total - 2 -> ровно одно окно, начинающееся с 0
        total = meta["tokens"]
        seq_len = total - 2
        ds = SFTMmapDataset(tokens_p, mask_p, seq_len)
        arr_t = np.memmap(tokens_p, dtype=np.uint16, mode="r")
        arr_m = np.memmap(mask_p, dtype=np.uint8, mode="r")
        x, y = ds.random_block(random.Random(0))
        assert x.shape == y.shape == (seq_len,)
        assert np.array_equal(x, arr_t[:seq_len])
        expect = np.where(arr_m[1:seq_len + 1] != 0,
                          arr_t[1:seq_len + 1].astype(np.int64),
                          IGNORE_INDEX)
        assert np.array_equal(y, expect)
        assert int((y != IGNORE_INDEX).sum()) == int(arr_m[1:seq_len + 1].sum())
        # все метки ответов неотрицательны
        assert y[y != IGNORE_INDEX].min() >= 0
    print("OK: SFTWriter + SFTMmapDataset (mask -> labels=-100)")


def _run(cmd: list[str]) -> str:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    print(p.stdout)
    if p.returncode != 0:
        print(p.stderr)
        raise SystemExit(f"команда упала ({p.returncode}): {' '.join(cmd)}")
    return p.stdout


def test_finetune_e2e_cpu():
    tok = load_corpus_tokenizer(TOK_PATH)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # --- базовый чекпоинт с PLE-таблицей ---
        mc = ModelConfig(**tiny_model_dict())
        mc.validate()
        torch.manual_seed(0)
        model = QwenMoE(mc)
        opt = Int8AdamW(model.trainable_groups(0.1), lr=1e-3)
        eopt = Int8AdamW(model.engram_parameters(), lr=5e-4,
                         weight_decay=0.0, exact=True)
        base_dir = td / "base"
        p = save_ckpt(
            model, opt, None,
            TrainConfig(output_dir=str(base_dir), use_ema=False, keep_last=2),
            3, random.Random(0), [3.0], eopt,
        )
        assert (p / "engram.pt").is_file()
        base_weights = {k: v.clone() for k, v in model.state_dict().items()}

        # --- SFT-корпус и replay/eval бинарники ---
        sft_dir = td / "sft"
        w = SFTWriter(sft_dir / "sft", tok, tokenizer_path=TOK_PATH,
                      eos_id=2, max_example_tokens=2048)
        for i in range(120):
            assert w.add_example(
                f"Вопрос: сколько будет {i}+{i}?\nОтвет:",
                f" {2 * i}\n#### {2 * i}", "toy",
            )
        meta = w.close()
        assert meta["tokens"] > 2000
        replay = td / "replay.bin"
        rng = np.random.default_rng(0)
        rng.integers(4, 512, size=8000, dtype=np.uint16).tofile(replay)
        eval_bin = td / "eval.bin"
        rng.integers(4, 512, size=4000, dtype=np.uint16).tofile(eval_bin)

        out_run = td / "run"
        out_run.mkdir()
        (out_run / "STOP").touch()
        train_cfg = {
            "output_dir": str(out_run),
            "sft_tokens_manifest": str(sft_dir / "sft.tokens.bin"),
            "sft_mask_manifest": str(sft_dir / "sft.mask.bin"),
            "sft_replay_manifest": str(replay),
            "sft_replay_prob": 0.2,
            "eval_manifest": str(eval_bin),
            "seq_len": 32,
            "micro_batch_seqs": 1,
            "gradient_accumulation_steps": 1,
            "lr": 1e-3,
            "min_lr": 1e-4,
            "warmup_steps": 1,
            "engram_lr": 1e-4,
            "engram_warmup_steps": 1,
            "max_steps": 10,
            "log_interval": 1,
            "eval_interval": 1,
            "eval_seq_len": 32,
            "eval_batches": 1,
            "save_interval": 1,
            "keep_last": 2,
            "use_ema": True,
            "ema_update_every": 1,
            "dtype": "float32",
            "gradient_checkpointing": False,
            "torch_compile": False,
            "seed": 7,
        }
        cfg_path = td / "sft.json"
        cfg = {
            "init_from": str(p),
            "tokenizer": "data/ru/bpe-64k-math.json",
            "train": train_cfg,
        }
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

        out1 = _run([sys.executable, "-u", "tools/finetune.py",
                     "--config", str(cfg_path), "--device", "cpu",
                     "--no-compile"])
        assert "init from" in out1 and "STOP-файл найден" in out1
        assert "eval loss" in out1
        ck1 = out_run / "step-1" / "model.pt"
        assert ck1.is_file() and (ck1.parent / "engram.pt").is_file()
        assert (ck1.parent / "weights.pt").is_file()
        assert (ck1.parent / "config.json").is_file()
        saved_cfg = json.loads((ck1.parent / "config.json").read_text())
        assert saved_cfg["train"]["sft_tokens_manifest"]
        assert not list(out_run.glob("step-*/*.tmp"))
        # базовые веса не должны быть перезаписаны
        assert (p / "model.pt").is_file()
        assert torch.equal(
            base_weights["embed_tokens.weight"],
            torch.load(p / "model.pt", map_location="cpu",
                       weights_only=False)["model"]["embed_tokens.weight"],
        )
        print("OK: STOP + init_from сохранили fine-tune чекпоинт")

        (out_run / "STOP").unlink()
        train_cfg2 = dict(train_cfg, max_steps=3)
        cfg["train"] = train_cfg2
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        out2 = _run([sys.executable, "-u", "tools/finetune.py",
                     "--config", str(cfg_path), "--device", "cpu",
                     "--no-compile", "--resume"])
        assert "resumed from" in out2, "resume не сработал"
        assert "step       2/" in out2, "fine-tune не продолжился с шага 2"
        assert (out_run / "step-3" / "model.pt").is_file()
        assert not (out_run / "step-1").exists(), "ротация не сработала"
        print("OK: --resume продолжил fine-tune")

        # совместимость с инференсом: веса + engram читаются load_model
        from moe_llm.inference import load_model

        m_inf, cfg_inf, meta_inf = load_model(
            out_run / "step-3", device="cpu", dtype="float32"
        )
        assert meta_inf["step"] == 3 and cfg_inf.use_engram
        assert m_inf.engram.table.shape == model.engram.table.shape
        print("OK: fine-tune чекпоинт читается load_model")


def main():
    test_encode_masking()
    test_writer_and_dataset()
    test_finetune_e2e_cpu()
    print("ALL OK: SFT")


if __name__ == "__main__":
    main()
