"""End-to-end: STOP, сохранение и --resume на крошечной модели (CPU).

Проверяет, что после мягкой остановки чекпоинт читается, шаг продолжается,
а eval (чистый CE, dropless) работает на обоих запусках.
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

import numpy as np

from moe_llm.config import ModelConfig


def tiny_model_dict() -> dict:
    return asdict(ModelConfig(
        vocab_size=512,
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
        num_mtp_layers=1,
        max_position_embeddings=128,
    ))


def write_cfg(path: Path, model: dict, td: Path, steps: int,
              eval_manifests: dict | None = None) -> None:
    train = {
            "output_dir": str(td / "run"),
            "train_manifest": str(td / "train.bin"),
            "seq_len": 32,
            "eval_seq_len": 32,
            "micro_batch_seqs": 1,
            "gradient_accumulation_steps": 1,
            "max_steps": steps,
            "warmup_steps": 1,
            "log_interval": 1,
            "eval_interval": 1,
            "eval_batches": 2,
            "save_interval": 1,
            "keep_last": 3,
            "use_ema": True,
            "ema_update_every": 1,
            "dtype": "float32",
            "gradient_checkpointing": False,
            "torch_compile": False,
    }
    if eval_manifests:
        train["eval_manifests"] = eval_manifests
    else:
        train["eval_manifest"] = str(td / "eval.bin")
    cfg = {"model": model, "train": train}
    path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")


def run(cfg: Path) -> str:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run(
        [sys.executable, "-u", "train.py", "--config", str(cfg), "--resume"],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    print(p.stdout)
    if p.returncode != 0:
        print(p.stderr)
        raise SystemExit(f"train.py завершился с кодом {p.returncode}")
    return p.stdout


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        rng.integers(4, 512, size=20_000, dtype=np.uint16).tofile(td / "train.bin")
        rng.integers(4, 512, size=4_000, dtype=np.uint16).tofile(td / "eval.bin")
        rng.integers(4, 512, size=4_000, dtype=np.uint16).tofile(td / "eval_code.bin")

        # 1) запуск с готовым STOP: сохраняет step-1 и выходит
        (td / "run").mkdir()
        (td / "run" / "STOP").touch()
        write_cfg(td / "cfg1.json", tiny_model_dict(), td, steps=10)
        out1 = run(td / "cfg1.json")
        assert "STOP-файл найден" in out1, "STOP не сработал"
        assert "eval loss" in out1, "eval не выполнился"
        ck1 = td / "run" / "step-1" / "model.pt"
        assert ck1.is_file(), "STOP не сохранил чекпоинт"
        assert (ck1.parent / "config.json").is_file()
        assert not list((td / "run").glob("step-*/*.tmp"))
        print("OK: STOP сохранил чекпоинт и вышел")

        # 2) resume: должен продолжить с шага 2, а не с нуля
        (td / "run" / "STOP").unlink()
        write_cfg(td / "cfg2.json", tiny_model_dict(), td, steps=4,
                  eval_manifests={
                      "ru": str(td / "eval.bin"),
                      "code": str(td / "eval_code.bin"),
                  })
        out2 = run(td / "cfg2.json")
        assert "resumed from" in out2, "resume не сработал"
        assert "step       2/" in out2, "обучение не продолжилось с шага 2"
        assert "eval loss" in out2 and "[ru " in out2 and "code " in out2, \
            "multi-eval не вывел per-corpus CE"
        assert (td / "run" / "step-4" / "model.pt").is_file()
        assert not (td / "run" / "step-1").exists(), "ротация не сработала"
        print("OK: --resume продолжил с сохранённого шага")
        print("OK: multi-eval (ru + code) выводит per-corpus CE")

    print("ALL OK: resume/STOP end-to-end")


if __name__ == "__main__":
    main()
