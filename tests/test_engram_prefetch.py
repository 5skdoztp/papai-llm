"""PLE: CPU-префетч из _batch, prepared-путь и эквивалентность обучению."""

import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from moe_llm.config import ModelConfig, TrainConfig
from moe_llm.engram import EngramTable, PLEPrefetcher
from moe_llm.model import QwenMoE
from moe_llm.trainer import Trainer


def tiny_ple_config() -> ModelConfig:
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
        use_engram=True,
        engram_orders=(2, 3),
        engram_heads_per_order=8,
        engram_head_bucket=32,
        engram_conv_kernel=4,
        engram_ple_layer=1,
        engram_eos_token_id=2,
    )


def test_prepare_and_prefetch_equivalence_cpu():
    cfg = tiny_ple_config()
    cfg.validate()
    torch.manual_seed(0)
    model = QwenMoE(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))

    ref = model(x, labels=y, use_mtp=False)
    ref["loss"].backward()
    ref_grad = model.engram._grad.clone()
    ref_idx = model.engram._pending[0].clone()
    ref_loss = float(ref["loss"].item())

    # Обычный prepare_cpu: те же строки и индексы, что и синхронный gather.
    model.zero_grad(set_to_none=True)
    model.engram.zero_grad()
    prepared = model.engram.prepare_cpu(x)
    assert tuple(prepared.batch_shape) == (2, 32)
    assert torch.equal(prepared.flat,
                       model.engram._gather(x).reshape(-1, model.engram.width))
    assert torch.equal(model.engram(x).detach(),
                       model.engram(x, prepared=prepared).detach())
    out = model(x, labels=y, use_mtp=False, ple_prepared=prepared)
    out["loss"].backward()
    assert abs(float(out["loss"].item()) - ref_loss) < 1e-6
    assert torch.equal(model.engram._pending[0], ref_idx)
    assert torch.equal(model.engram._grad, ref_grad)

    # PLEPrefetcher: submit возвращает управление сразу, gather идёт в
    # отдельном потоке; результат и градиенты идентичны синхронному пути.
    model.zero_grad(set_to_none=True)
    model.engram.zero_grad()
    orig_prepare = model.engram.prepare_cpu
    started = threading.Event()
    release = threading.Event()
    tids = []

    def slow_prepare(ids, pin_memory=False):
        tids.append(threading.get_ident())
        started.set()
        assert release.wait(5.0), "тестовый воркер не дождался release"
        return orig_prepare(ids, pin_memory)

    model.engram.prepare_cpu = slow_prepare
    pf = PLEPrefetcher(model.engram, "cpu")
    try:
        pf.submit(x)
        assert started.wait(2.0), "фоновый поток не стартовал"
        assert tids and tids[0] != threading.get_ident(), \
            "prepare_cpu выполнился в главном потоке"
        # главный поток свободен, пока воркер заблокирован
        release.set()
        prepared2 = pf.take()
    finally:
        release.set()
        pf.close()
        del model.engram.prepare_cpu
    assert prepared2.flat.is_pinned() is False
    assert torch.equal(prepared2.idx, prepared.idx)
    assert torch.equal(prepared2.flat, prepared.flat)

    out2 = model(x, labels=y, use_mtp=False, ple_prepared=prepared2)
    out2["loss"].backward()
    assert abs(float(out2["loss"].item()) - ref_loss) < 1e-6
    assert torch.equal(model.engram._pending[0], ref_idx)
    assert torch.equal(model.engram._grad, ref_grad)

    # форма prepared обязана совпадать с input_ids
    try:
        model.engram(x[:, :8], prepared=prepared2)
    except ValueError as e:
        assert "prepared" in str(e)
    else:
        raise AssertionError("несовпадение формы prepared должно отклоняться")

    # prepare_cpu не должен молча принимать GPU/не-CPU токены
    try:
        model.engram.prepare_cpu(torch.empty(2, 8, device="meta"))
    except ValueError as e:
        assert "CPU" in str(e)
    else:
        raise AssertionError("GPU/meta input_ids в prepare_cpu должны отклоняться")
    print("OK: prepare_cpu/prefetcher эквивалентны синхронному PLE")


def test_trainer_prefetch_matches_sync_step():
    cfg = tiny_ple_config()
    cfg.validate()
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        rng = np.random.default_rng(0)
        rng.integers(4, cfg.vocab_size, size=8000, dtype=np.uint16).tofile(
            td / "train.bin"
        )
        tc = TrainConfig(
            train_manifest=str(td / "train.bin"),
            eval_manifest="",
            output_dir=str(td / "run"),
            seq_len=16,
            micro_batch_seqs=1,
            gradient_accumulation_steps=3,
            max_steps=2,
            warmup_steps=1,
            eval_seq_len=16,
            save_interval=0,
            eval_interval=0,
            use_ema=False,
            dtype="float32",
            gradient_checkpointing=False,
            torch_compile=False,
            seed=1234,
        )
        tr_new = Trainer(cfg, tc, device="cpu")
        tr_sync = Trainer(cfg, tc, device="cpu")
        try:
            assert tr_sync._ple_prefetcher is not None
            tr_sync._ple_prefetcher.close()
            tr_sync._ple_prefetcher = None
            tr_new._engram_lr = 5e-4
            tr_sync._engram_lr = 5e-4
            s_new = tr_new.train_step()
            s_sync = tr_sync.train_step()
            for k in ("loss", "ce", "aux", "mtp", "grad_norm", "drop"):
                assert abs(float(s_new[k]) - float(s_sync[k])) < 1e-6, (
                    k, s_new[k], s_sync[k]
                )
            for a, b in zip(s_new["loads"], s_sync["loads"]):
                assert torch.equal(a, b)
            assert torch.equal(tr_new.model.engram.table,
                               tr_sync.model.engram.table)
            for (na, pa), (nb, pb) in zip(tr_new.model.named_parameters(),
                                          tr_sync.model.named_parameters()):
                assert na == nb
                assert torch.equal(pa, pb), na
        finally:
            tr_new.close()
            tr_sync.close()
    print("OK: train_step с PLE-префетчем == синхронный шаг")


def test_cuda_prepared_pinned_and_stream():
    if not torch.cuda.is_available():
        print("SKIP: CUDA PLE prefetch (нет GPU)")
        return
    cfg = tiny_ple_config()
    cfg.validate()
    device = "cuda"
    torch.manual_seed(0)
    model = QwenMoE(cfg).to(device, torch.bfloat16)
    x_cpu = torch.randint(0, cfg.vocab_size, (2, 32))
    y_cpu = torch.randint(0, cfg.vocab_size, (2, 32))
    x = x_cpu.to(device)
    y = y_cpu.to(device)

    # Синхронный путь (с D2H) как эталон.
    out_ref = model(x, labels=y, use_mtp=False)
    out_ref["loss"].backward()
    ref_grad = model.engram._grad.clone()
    ref_idx = model.engram._pending[0].clone()
    ref_loss = float(out_ref["loss"].item())

    model.zero_grad(set_to_none=True)
    model.engram.zero_grad()
    pf = PLEPrefetcher(model.engram, device, pin_memory=True)
    try:
        pf.submit(x_cpu)
        prepared = pf.take()
        assert prepared.flat.is_pinned(), "prepared.flat должен быть pinned"
        assert tuple(prepared.batch_shape) == tuple(x_cpu.shape)
        out = model(x, labels=y, use_mtp=False, ple_prepared=prepared)
        out["loss"].backward()
        torch.cuda.synchronize()
    finally:
        pf.close()
    assert abs(float(out["loss"].item()) - ref_loss) < 2e-2
    model.engram.flush_accumulate()
    assert torch.equal(model.engram._pending[0], ref_idx)
    assert torch.equal(model.engram._grad, ref_grad)
    print("OK: CUDA prepared pinned/copy-stream PLE == синхронный путь")


def main():
    test_prepare_and_prefetch_equivalence_cpu()
    test_trainer_prefetch_matches_sync_step()
    test_cuda_prepared_pinned_and_stream()
    print("ALL OK: PLE prefetch")


if __name__ == "__main__":
    main()
