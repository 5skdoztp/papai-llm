"""Engram / PLE: таблица n-грамм в CPU RAM.

Покрывает: детерминированность хэша, разреженный градиент и обновление
только затронутых строк, отдельный чекпоинт ``engram.pt``, загрузку старого
чекпоинта без таблицы, независимость от ``.to()``/``parameters()``/EMA.
"""

import math
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig, TrainConfig
from moe_llm.clipping import adaptive_clip_grad_
from moe_llm.engram import (
    EngramTable, ngram_ids, ngram_ids_ple, ple_head_vocab_sizes,
)
from moe_llm.model import QwenMoE, estimate_counts
from moe_llm.optimizer import EMA, Int8AdamW
from moe_llm.trainer import load_ckpt, save_ckpt, main_named_parameters


def tiny_config(use_engram: bool = True) -> ModelConfig:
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
        use_engram=use_engram,
        engram_orders=(2, 3),
        engram_buckets=64,
        engram_dim=8,
    )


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
        engram_arch="ple",
        engram_orders=(2, 3),
        engram_heads_per_order=8,   # 16 голов x 4 = hidden 64
        engram_head_bucket=32,
        engram_conv_kernel=4,
        engram_ple_layer=1,
        engram_eos_token_id=2,
    )


def test_hash():
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (2, 40))
    a = ngram_ids(ids, 2, 2 ** 10, salt=123)
    b = ngram_ids(ids, 2, 2 ** 10, salt=123)
    assert torch.equal(a, b), "хэш должен быть детерминированным"
    assert a.shape == ids.shape
    assert int(a.min()) >= 0 and int(a.max()) < 2 ** 10
    # разные порядки/соли не должны совпадать побуквенно
    c = ngram_ids(ids, 3, 2 ** 10, salt=123)
    assert not torch.equal(a, c)
    # причинность: изменение последнего токена не должно менять хэши раньше
    x = torch.randint(0, 256, (1, 40))
    y = x.clone()
    y[0, -1] = (int(y[0, -1]) + 1) % 256
    hx = ngram_ids(x, 2, 64, 1)
    hy = ngram_ids(y, 2, 64, 1)
    assert torch.equal(hx[:, :-1], hy[:, :-1]), "n-грамма смотрит в будущее"
    assert int(hx[0, -1]) != int(hy[0, -1])
    print("OK: хэш n-грамм детерминирован и в диапазоне")


def test_forward_backward_step():
    cfg = tiny_config()
    cfg.validate()
    torch.manual_seed(0)
    model = QwenMoE(cfg)
    assert sum(p.numel() for p in model.parameters()) == estimate_counts(cfg)["total"]
    # таблица не Parameter и не должна попадать в parameters()/state_dict
    assert not any(n.endswith(".table") for n, _ in model.named_parameters())
    assert "engram.table" not in model.state_dict()
    assert model.engram.table.device.type == "cpu"
    assert model.engram.table.dtype == torch.bfloat16

    x = torch.randint(0, 256, (1, 48))
    y = torch.randint(0, 256, (1, 48))
    before = model.engram.table.clone()
    out = model(x, labels=y)
    out["loss"].backward()
    assert model.engram._grad is not None
    assert torch.equal(model.engram.table, before), "forward не должен менять таблицу"
    touched = model.engram.step(1e-3)
    changed = int((before != model.engram.table).any(dim=1).sum())
    assert touched > 0 and changed == touched, (touched, changed)
    assert model.engram._p32 is not None and model.engram._m is not None

    # второй шаг: моменты и per-row bias correction
    out = model(x, labels=y)
    out["loss"].backward()
    touched2 = model.engram.step(1e-3)
    assert touched2 == touched, (touched2, touched)

    # .to() не должен утащить таблицу на другое устройство/dtype
    model.to("cpu", torch.float32)
    assert model.engram.table.device.type == "cpu"
    assert model.engram.table.dtype == torch.bfloat16

    sd = model.engram.state_dict()
    t = model.engram.table.clone()
    model.engram.load_state_dict(sd)
    assert torch.equal(model.engram.table, t)

    # основной оптимизатор не должен видеть engram-проекции
    groups = model.trainable_groups(0.1)
    assert all("engram_proj" not in _name_of(model, p)
               for g in groups for p in g["params"])
    print("OK: forward/backward/step, только затронутые строки, .to() не трогает")


def _name_of(model, param) -> str:
    for n, p in model.named_parameters():
        if p is param:
            return n
    return ""


def test_ema_ignores_table():
    cfg = tiny_config()
    torch.manual_seed(0)
    model = QwenMoE(cfg)
    ema = EMA(model, 0.99)
    assert all("engram" not in k or "engram_proj" in k for k in ema.shadow), \
        "EMA не должна хранить таблицу"
    print("OK: EMA не тащит таблицу")


def test_checkpoint_roundtrip_and_legacy():
    cfg = tiny_config()
    cfg.validate()
    torch.manual_seed(0)
    model = QwenMoE(cfg)
    opt = Int8AdamW(model.trainable_groups(0.1), lr=1e-3)
    proj = model.engram_proj_parameters()
    eopt = Int8AdamW(proj, lr=5e-4, weight_decay=0.0, exact=True)
    ema = EMA(model, 0.99)
    rng = random.Random(1)

    x = torch.randint(0, 256, (1, 32))
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        eopt.zero_grad(set_to_none=True)
        out = model(x, labels=x)
        out["loss"].backward()
        opt.step()
        model.engram.step(1e-3)
        eopt.step()

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tc = TrainConfig(output_dir=str(td), keep_last=2, use_ema=True)
        p = save_ckpt(model, opt, ema, tc, 7, rng, [3.0], eopt)
        assert (p / "engram.pt").is_file(), "engram.pt не сохранён"
        assert not list(td.glob("step-*/*.tmp")), "остались .tmp"

        # загрузка в свежую модель
        torch.manual_seed(99)
        m2 = QwenMoE(cfg)
        o2 = Int8AdamW(m2.trainable_groups(0.1), lr=1e-3)
        e2 = Int8AdamW(m2.engram_proj_parameters(), lr=5e-4, weight_decay=0.0,
                       exact=True)
        step = load_ckpt(str(p / "model.pt"), m2, o2, None, random.Random(0), e2)
        assert step == 7
        assert torch.equal(m2.engram.table, model.engram.table)
        assert m2.engram.opt_steps == model.engram.opt_steps
        # p32 в чекпоинт не пишется (восстанавливается из bf16), а m/v — да,
        # в int8 с масштабом на строку (поэтому сравниваем с округлением)
        assert m2.engram._p32 is not None
        assert torch.equal(m2.engram._row_step, model.engram._row_step)
        assert torch.allclose(m2.engram._m.float(), model.engram._m.float(),
                              rtol=0.02, atol=1e-3)
        assert torch.allclose(m2.engram._v.float(), model.engram._v.float(),
                              rtol=0.35, atol=1e-6)

        # инференс (generate/perplexity идут через load_model): таблица
        # должна загрузиться, но без распаковки состояний Adam — они в
        # инференсе не нужны и стоили бы ~16 ГБ RAM на 1.6B-таблице
        from moe_llm.inference import load_model, perplexity

        m_inf, cfg_inf, _ = load_model(p, device="cpu", dtype="float32")
        assert cfg_inf.use_engram
        assert torch.equal(m_inf.engram.table, model.engram.table)
        assert m_inf.engram._p32 is None and m_inf.engram._m is None
        assert m_inf.engram._v is None
        pr = perplexity(m_inf, list(range(16)), seq_len=8)
        assert pr["windows"] > 0 and math.isfinite(pr["loss"]), pr

        # старый чекпоинт без engram.pt: таблица начинается с нуля,
        # а EMA без теней engram-проекций не должна падать (они новые)
        cfg_off = tiny_config(use_engram=False)
        torch.manual_seed(5)
        m_off = QwenMoE(cfg_off)
        o_off = Int8AdamW(m_off.trainable_groups(0.1), lr=1e-3)
        ema_off = EMA(m_off, 0.99)
        p_off = save_ckpt(m_off, o_off, ema_off,
                          TrainConfig(output_dir=str(td), keep_last=2), 8,
                          random.Random(0), [3.0])
        assert not (p_off / "engram.pt").exists()
        m3 = QwenMoE(cfg)
        o3 = Int8AdamW(m3.trainable_groups(0.1), lr=1e-3)
        ema3 = EMA(m3, 0.99)
        step = load_ckpt(str(p_off / "model.pt"), m3, o3, ema3,
                         random.Random(0), None)
        assert step == 8
        assert m3.engram.attach_step == 8
        assert m3.engram.table.abs().max() < 0.2
    print("OK: чекпоинт engram.pt и загрузка старого чекпоинта без таблицы")


def test_ple_hash():
    cfg = tiny_ple_config()
    cfg.validate()
    sizes = ple_head_vocab_sizes(cfg)
    assert len(sizes) == cfg.engram_ngram_heads
    offsets = []
    total = 0
    for s in sizes:
        offsets.append(total)
        total += s
    primes = torch.tensor(sizes)
    offs = torch.tensor(offsets)
    mult = [1234567890123 + i for i in range(max(cfg.engram_orders))]

    torch.manual_seed(0)
    ids = torch.randint(0, 256, (2, 40))
    a = ngram_ids_ple(ids, 2, primes[:8], offs[:8], mult, cfg.engram_eos_token_id)
    b = ngram_ids_ple(ids, 2, primes[:8], offs[:8], mult, cfg.engram_eos_token_id)
    assert torch.equal(a, b), "PLE-хэш должен быть детерминированным"
    assert a.shape == (2, 40, 8)
    for h in range(8):
        assert int(a[..., h].min()) >= int(offs[h])
        assert int(a[..., h].max()) < int(offs[h] + primes[h])

    # причинность: изменение последнего токена не меняет прошлые позиции
    x = torch.randint(0, 256, (1, 40))
    y = x.clone()
    y[0, -1] = (int(y[0, -1]) + 1) % 256
    hx = ngram_ids_ple(x, 3, primes[:8], offs[:8], mult, 2)
    hy = ngram_ids_ple(y, 3, primes[:8], offs[:8], mult, 2)
    assert torch.equal(hx[:, :-1], hy[:, :-1]), "PLE-хэш смотрит в будущее"

    # EOS-сброс: после </s> контекст не склеивает документы
    e = torch.tensor([[10, 11, 2, 12, 13]])
    a = ngram_ids_ple(e, 2, primes[:8], offs[:8], mult, 2)
    e2 = e.clone()
    e2[0, :2] = torch.tensor([99, 98])
    b = ngram_ids_ple(e2, 2, primes[:8], offs[:8], mult, 2)
    assert torch.equal(a[:, 3:], b[:, 3:]), "n-грамма перешла через EOS"
    assert not torch.equal(a[:, 1:2], b[:, 1:2]), "проверка EOS-сброса вырождена"
    print("OK: PLE-хэш детерминирован, в диапазоне, причинен и сбрасывается на EOS")


def test_ple_forward_backward_step():
    cfg = tiny_ple_config()
    cfg.validate()
    torch.manual_seed(0)
    model = QwenMoE(cfg)
    assert sum(p.numel() for p in model.parameters()) == estimate_counts(cfg)["total"]
    eng = model.engram
    assert eng.arch == "ple"
    assert eng.table.shape == (eng.rows, cfg.engram_ple_head_dim)
    assert eng.output_dim == cfg.hidden_size
    assert torch.count_nonzero(model.layers[1].ple.conv1d.weight) == 0, \
        "PLE conv должен инициализироваться нулями"
    assert not any(".table" in n for n, _ in model.named_parameters())

    x = torch.randint(0, 256, (1, 48))
    y = torch.randint(0, 256, (1, 48))
    before = eng.table.clone()
    out = model(x, labels=y)
    out["loss"].backward()
    assert eng._grad is not None
    assert torch.equal(eng.table, before), "forward не должен менять таблицу"
    touched = eng.step(1e-3)
    changed = int((before != eng.table).any(dim=1).sum())
    assert touched > 0 and 0 < changed <= touched, (touched, changed)
    assert eng._p32 is not None and eng._m is not None

    # PLE не должен поднимать residual-поток в fp32: выход в dtype входа
    ple = model.layers[cfg.engram_ple_layer].ple
    ple_bf16 = ple.to(torch.bfloat16)
    xb = torch.randn(1, 16, cfg.hidden_size, dtype=torch.bfloat16)
    eb = torch.randn(1, 16, cfg.hidden_size, dtype=torch.bfloat16)
    yb = ple_bf16(xb, eb)
    assert yb.dtype == torch.bfloat16, f"PLE вернул {yb.dtype}, ожидался bf16"
    ple.to(torch.float32)

    # вклад PLE виден и конечен
    contrib = model.pop_ple_contribution()
    assert contrib is not None and math.isfinite(contrib) and contrib > 0
    assert model.pop_ple_contribution() is None  # сбросился

    # PLE-параметры не в основном оптимизаторе, а в engram_opt
    groups = model.trainable_groups(0.1)
    assert all(".ple." not in _name_of(model, p)
               for g in groups for p in g["params"])
    ple_params = model.engram_proj_parameters()
    assert any(".ple." in _name_of(model, p) for p in ple_params)
    print("OK: PLE forward/backward/step, вклад и отдельная группа параметров")


def test_ple_agc_keeps_conv_grad():
    """AGC не должен морозить PLE conv1d (нулевая инициализация).

    Регрессия: train_step раньше клипал ВСЕ параметры, включая engram/PLE.
    У ``ple.conv1d`` ||p||=0, поэтому AGC умножал его градиент на ноль каждый
    шаг, и конв навсегда оставался нулевым (проверено на step-86500..87500).
    """
    cfg = tiny_ple_config()
    cfg.validate()
    torch.manual_seed(0)
    model = QwenMoE(cfg)
    ple = model.layers[cfg.engram_ple_layer].ple
    assert not ple.conv1d.weight.any(), "старт: conv должен быть нулевым"
    x = torch.randint(0, 256, (1, 48))
    y = torch.randint(0, 256, (1, 48))

    # Старое поведение (AGC по всем параметрам) обнуляло градиент — фиксируем.
    model(x, labels=y)["loss"].backward()
    assert ple.conv1d.weight.grad is not None
    assert ple.conv1d.weight.grad.norm() > 0
    adaptive_clip_grad_(model.named_parameters(), clip_factor=0.01, eps=1e-3)
    assert ple.conv1d.weight.grad.norm() == 0, \
        "ожидалось: AGC по всем параметрам зануляет conv (||p||=0)"

    # Как в trainer.train_step: AGC только по основным параметрам.
    model.zero_grad(set_to_none=True)
    model(x, labels=y)["loss"].backward()
    g_before = float(ple.conv1d.weight.grad.norm())
    assert g_before > 0
    adaptive_clip_grad_(main_named_parameters(model), clip_factor=0.01, eps=1e-3)
    assert ple.conv1d.weight.grad.norm() > 0.9 * g_before, \
        "AGC не должен клипать PLE-параметры (у них свой оптимизатор)"

    # engram_opt реально выводит конв из нуля.
    opt = Int8AdamW(model.engram_proj_parameters(), lr=1e-2, exact=True)
    before = ple.conv1d.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, ple.conv1d.weight), "conv не обновился"
    assert torch.count_nonzero(ple.conv1d.weight) > 0, "conv остался нулевым"
    print("OK: AGC не морозит PLE conv, engram_opt его обучает")


def test_ple_checkpoint_roundtrip():
    cfg = tiny_ple_config()
    cfg.validate()
    torch.manual_seed(0)
    model = QwenMoE(cfg)
    opt = Int8AdamW(model.trainable_groups(0.1), lr=1e-3)
    eopt = Int8AdamW(model.engram_proj_parameters(), lr=5e-4,
                     weight_decay=0.0, exact=True)
    ema = EMA(model, 0.99)
    rng = random.Random(1)
    x = torch.randint(0, 256, (1, 32))
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        eopt.zero_grad(set_to_none=True)
        out = model(x, labels=x)
        out["loss"].backward()
        opt.step()
        model.engram.step(1e-3)
        eopt.step()

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tc = TrainConfig(output_dir=str(td), keep_last=2, use_ema=True)
        p = save_ckpt(model, opt, ema, tc, 7, rng, [3.0], eopt)
        import json
        saved = json.loads((p / "config.json").read_text())["model"]
        assert saved["engram_arch"] == "ple"

        torch.manual_seed(99)
        m2 = QwenMoE(cfg)
        o2 = Int8AdamW(m2.trainable_groups(0.1), lr=1e-3)
        e2 = Int8AdamW(m2.engram_proj_parameters(), lr=5e-4,
                       weight_decay=0.0, exact=True)
        step = load_ckpt(str(p / "model.pt"), m2, o2, None, random.Random(0), e2)
        assert step == 7
        assert torch.equal(m2.engram.table, model.engram.table)
        assert m2.engram.opt_steps == model.engram.opt_steps

        from moe_llm.inference import load_model, perplexity
        m_inf, cfg_inf, _ = load_model(p, device="cpu", dtype="float32")
        assert cfg_inf.engram_arch == "ple"
        assert torch.equal(m_inf.engram.table, model.engram.table)
        assert m_inf.engram._p32 is None
        pr = perplexity(m_inf, list(range(16)), seq_len=8)
        assert pr["windows"] > 0 and math.isfinite(pr["loss"]), pr

        # attach PLE к add-чекпоинту: форма не та -> таблица с нуля,
        # но веса остова грузятся
        add = tiny_config()
        torch.manual_seed(3)
        m_add = QwenMoE(add)
        o_add = Int8AdamW(m_add.trainable_groups(0.1), lr=1e-3)
        p_add = save_ckpt(m_add, o_add, None,
                          TrainConfig(output_dir=str(td), keep_last=2), 9,
                          random.Random(0), [3.0])
        m_att = QwenMoE(cfg)
        o_att = Int8AdamW(m_att.trainable_groups(0.1), lr=1e-3)
        e_att = Int8AdamW(m_att.engram_proj_parameters(), lr=5e-4,
                          weight_decay=0.0, exact=True)
        step = load_ckpt(str(p_add / "model.pt"), m_att, o_att, None,
                         random.Random(0), e_att)
        assert step == 9 and m_att.engram.attach_step == 9
    print("OK: PLE-чекпоинт, инференс и attach к add-чекпоинту")


def main():
    test_hash()
    test_forward_backward_step()
    test_ema_ignores_table()
    test_checkpoint_roundtrip_and_legacy()
    test_ple_hash()
    test_ple_forward_backward_step()
    test_ple_agc_keeps_conv_grad()
    test_ple_checkpoint_roundtrip()
    print("ALL OK: engram")


if __name__ == "__main__":
    main()
