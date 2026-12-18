"""Чекпоинты: атомарная запись, численная ротация, фолбэк latest, resume."""

import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig, TrainConfig
from moe_llm.model import QwenMoE
from moe_llm.optimizer import EMA, Int8AdamW
from moe_llm.trainer import (
    _combine_gate_up_opt_state,
    _opt_param_name_groups,
    latest_ckpt,
    load_ckpt,
    save_ckpt,
)


def tiny_config() -> ModelConfig:
    return ModelConfig(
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
    )


def make_objs(mc):
    torch.manual_seed(0)
    model = QwenMoE(mc)
    opt = Int8AdamW(model.trainable_groups(0.1), lr=1e-3, betas=(0.9, 0.95))
    ema = EMA(model, 0.99)
    rng = random.Random(1234)
    return model, opt, ema, rng



def split_legacy_state(state: dict) -> dict:
    """Обратное преобразование новых весов к старому формату gate/up."""
    out = {}
    for k, v in state.items():
        if k.endswith(".experts.gate_up"):
            half = v.shape[1] // 2
            prefix = k[: -len("gate_up")]
            out[prefix + "gate"] = v[:, :half].clone()
            out[prefix + "up"] = v[:, half:].clone()
        else:
            out[k] = v.clone()
    return out


def split_legacy_opt_state(opt_state: dict, model: QwenMoE) -> dict:
    """Обратное преобразование состояний Int8AdamW под старые gate/up."""
    from moe_llm.optimizer import BLOCK

    old_groups = _opt_param_name_groups(model, legacy_gate_up=True)
    new_groups = _opt_param_name_groups(model, legacy_gate_up=False)
    old_flat = [n for g in old_groups for n in g]
    new_flat = [n for g in new_groups for n in g]
    new_index = {n: i for i, n in enumerate(new_flat)}
    new_state = {int(k): v for k, v in opt_state["state"].items()}
    state: dict[int, dict] = {}
    for oi, name in enumerate(old_flat):
        is_gate = name.endswith(".experts.gate")
        is_up = name.endswith(".experts.up")
        if not (is_gate or is_up):
            state[oi] = new_state[new_index[name]]
            continue
        prefix, suffix = name.rsplit(".", 1)
        combined = prefix + ".gate_up"
        st = new_state[new_index[combined]]
        p = dict(model.named_parameters())[combined]
        E = p.shape[0]
        per_exp = (p.shape[1] // 2) * p.shape[2]
        assert per_exp % BLOCK == 0  # tiny_config выровнен под блок
        gpe = per_exp // BLOCK
        old = {
            "numel": E * per_exp,
            "n_blocks": E * gpe,
            "step": st["step"],
        }
        for q in ("m_q", "l_q"):
            full = st[q].view(E, 2 * gpe, BLOCK)
            part = full[:, :gpe] if suffix == "gate" else full[:, gpe:]
            old[q] = part.reshape(-1).clone()
        for k in ("m_s", "l_s"):
            full = st[k].view(E, 2 * gpe)
            part = full[:, :gpe] if suffix == "gate" else full[:, gpe:]
            old[k] = part.reshape(-1).clone()
        state[oi] = old
    groups = []
    start = 0
    for pg, names in zip(opt_state["param_groups"], old_groups):
        npg = dict(pg)
        npg["params"] = list(range(start, start + len(names)))
        start += len(names)
        groups.append(npg)
    return {"state": state, "param_groups": groups}


def test_legacy_gate_up_checkpoint():
    """Старый чекпоинт (gate/up + состояния Adam/EMA) грузится без потерь."""
    mc = tiny_config()
    mc.validate()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tc = TrainConfig(output_dir=str(td), keep_last=2, use_ema=True)
        model, opt, ema, rng = make_objs(mc)
        torch.manual_seed(7)
        ids = torch.randint(0, mc.vocab_size, (2, 32))
        out = model(ids, labels=ids)
        loss = out["loss"] + 0.1 * sum(out["mtp_losses"].values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)
        new_dir = save_ckpt(model, opt, ema, tc, 5, rng, [loss.item()])
        payload = torch.load(new_dir / "model.pt", map_location="cpu",
                             weights_only=False)
        legacy = dict(payload)
        legacy["model"] = split_legacy_state(payload["model"])
        legacy["ema"] = split_legacy_state(payload["ema"])
        legacy["optimizer"] = split_legacy_opt_state(payload["optimizer"], model)
        assert any(k.endswith(".experts.gate") for k in legacy["model"])
        assert not any(k.endswith(".experts.gate_up") for k in legacy["model"])
        old_dir = td / "legacy"
        old_dir.mkdir()
        torch.save(legacy, old_dir / "model.pt")

        def load_from(path):
            m, o, e, r = make_objs(mc)
            step = load_ckpt(str(path), m, o, e, r)
            return step, m, o, e, r

        step_a, m_a, o_a, e_a, r_a = load_from(new_dir / "model.pt")
        step_b, m_b, o_b, e_b, r_b = load_from(old_dir / "model.pt")
        assert step_a == step_b == 5
        assert r_a.getstate() == r_b.getstate()
        sd_a, sd_b = m_a.state_dict(), m_b.state_dict()
        assert set(sd_a) == set(sd_b)
        for k in sd_a:
            assert torch.equal(sd_a[k], sd_b[k]), f"вес не совпал: {k}"
        for k in e_a.shadow:
            assert torch.equal(e_a.shadow[k], e_b.shadow[k]), f"EMA не совпала: {k}"
        new_groups = _opt_param_name_groups(m_a, legacy_gate_up=False)
        names = [n for g in new_groups for n in g]
        params_a = dict(m_a.named_parameters())
        params_b = dict(m_b.named_parameters())
        for name in names:
            sa = o_a.state.get(params_a[name])
            sb = o_b.state.get(params_b[name])
            assert sa is not None and sb is not None, name
            assert set(sa) == set(sb), (name, sa.keys(), sb.keys())
            for k in sa:
                if torch.is_tensor(sa[k]):
                    assert torch.equal(sa[k], sb[k]), f"оптимизатор: {name}.{k}"
                else:
                    assert sa[k] == sb[k], f"оптимизатор: {name}.{k}"
        # один шаг из восстановленного состояния должен совпасть точно
        for m, o in ((m_a, o_a), (m_b, o_b)):
            o.zero_grad(set_to_none=True)
            loss = m(ids, labels=ids)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()
        for k in sd_a:
            assert torch.equal(m_a.state_dict()[k], m_b.state_dict()[k]), k
        print("OK: legacy gate/up checkpoint (веса, optimizer, EMA) == новый")


def test_legacy_opt_unaligned_blocks():
    """Блоки квантования Int8AdamW не выровнены на per-expert размер."""
    from moe_llm.optimizer import BLOCK, QMAX

    torch.manual_seed(0)
    E, ffn, H = 3, 8, 16
    n = E * ffn * H
    nb = (n + BLOCK - 1) // BLOCK

    def make_state():
        return {
            "numel": n, "n_blocks": nb, "step": 7,
            "m_q": torch.randint(-127, 128, (nb * BLOCK,), dtype=torch.int8),
            "m_s": torch.rand(nb, dtype=torch.float32) + 0.1,
            "l_q": torch.randint(-127, 128, (nb * BLOCK,), dtype=torch.int8),
            "l_s": torch.rand(nb, dtype=torch.float32) + 0.1,
        }

    sg, su = make_state(), make_state()
    p = torch.empty(E, 2 * ffn, H)
    out = _combine_gate_up_opt_state(sg, su, p)
    out_nb = (2 * n + BLOCK - 1) // BLOCK
    assert out["numel"] == 2 * n
    assert out["n_blocks"] == out_nb, (out["n_blocks"], out_nb)
    assert out["m_q"].numel() == out_nb * BLOCK
    assert out["l_q"].numel() == out_nb * BLOCK

    def dequant(q, s, total):
        return (q.view(-1, BLOCK).float() * (s.float() / QMAX)[:, None]).reshape(-1)[:total]

    gm = dequant(sg["m_q"], sg["m_s"], n).view(E, ffn, H)
    um = dequant(su["m_q"], su["m_s"], n).view(E, ffn, H)
    expected = torch.cat((gm, um), dim=1).reshape(-1)
    got = dequant(out["m_q"], out["m_s"], 2 * n)
    assert torch.allclose(got, expected, rtol=2e-2, atol=2e-2), (
        (got - expected).abs().max().item()
    )


def main():
    mc = tiny_config()
    mc.validate()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tc = TrainConfig(output_dir=str(td), keep_last=2, use_ema=True)
        model, opt, ema, rng = make_objs(mc)

        p1 = save_ckpt(model, opt, ema, tc, 1, rng, [1.0])
        p2 = save_ckpt(model, opt, ema, tc, 2, rng, [1.0, 0.9])
        assert (p1 / "model.pt").is_file() and (p2 / "model.pt").is_file()
        assert (p1 / "weights.pt").is_file() and (p2 / "weights.pt").is_file()
        ws = torch.load(p2 / "weights.pt", map_location="cpu",
                        weights_only=True)
        assert set(ws) == {"step", "model", "has_ema"}, ws.keys()
        assert ws["step"] == 2 and ws["has_ema"] is True
        # сайдкар не должен тащить оптимизатор и EMA
        assert "optimizer" not in ws and "ema" not in ws
        assert not list(td.glob("step-*/*.tmp")), "остались .tmp после save"
        assert latest_ckpt(td) == str(p2 / "model.pt")
        print("OK: атомарное сохранение (без .tmp, weights.pt sidecar)")

        # численная ротация: шаг 10 не должен удаляться раньше шага 2
        save_ckpt(model, opt, ema, tc, 10, rng, [])
        assert not (td / "step-1").exists(), "ротация не удалила самый старый"
        assert (td / "step-10" / "model.pt").is_file()
        print("OK: ротация по числу шага")

        # «прерван на сохранении»: папка есть, model.pt нет
        (td / "step-11").mkdir()
        (td / "step-11" / "model.pt.tmp").write_text("partial")
        assert latest_ckpt(td) == str(td / "step-10" / "model.pt"), \
            "latest_ckpt выбрал битый чекпоинт"
        print("OK: latest_ckpt фолбэк на целый чекпоинт")

        # resume: веса, step и RNG восстанавливаются
        model2, opt2, ema2, rng2 = make_objs(mc)
        step = load_ckpt(str(td / "step-10" / "model.pt"),
                         model2, opt2, ema2, rng2)
        assert step == 10
        for (n1, p1_), (n2, p2_) in zip(model.named_parameters(),
                                       model2.named_parameters()):
            assert n1 == n2 and torch.equal(p1_, p2_), f"веса не совпали: {n1}"
        assert rng2.getstate() == rng.getstate(), "RNG не восстановлен"
        print("OK: load_ckpt (веса, step, RNG)")

        # несовпадение конфигурации не должно «тихо» оставить случайные веса
        bad = torch.load(td / "step-10" / "model.pt", map_location="cpu",
                         weights_only=False)
        victim = next(k for k in bad["model"] if not k.endswith("router_bias"))
        del bad["model"][victim]
        torch.save(bad, td / "bad.pt")
        try:
            load_ckpt(str(td / "bad.pt"), model2, opt2, ema2, rng2)
        except RuntimeError as e:
            assert "не совпадает" in str(e), e
        else:
            raise AssertionError("load_ckpt не заметил отсутствующий ключ")
        print("OK: load_ckpt падает при несовпадении конфигурации")

        # отсутствие router_bias допустимо (чекпоинты до его появления)
        old = torch.load(td / "step-10" / "model.pt", map_location="cpu",
                         weights_only=False)
        rb_keys = [k for k in old["model"] if k.endswith("router_bias")]
        assert rb_keys
        for k in rb_keys:
            del old["model"][k]
        torch.save(old, td / "old.pt")
        load_ckpt(str(td / "old.pt"), model2, opt2, ema2, rng2)
        print("OK: чекпоинт без router_bias грузится")

        # ротация: внеплановые (шаг не кратен save_interval) удаляются первыми
        with tempfile.TemporaryDirectory() as td2:
            td2 = Path(td2)
            tc2 = TrainConfig(output_dir=str(td2), keep_last=3,
                              save_interval=10, use_ema=True)
            m2, o2, e2, r2 = make_objs(mc)
            for st in (20, 30, 35, 40):  # 35 — внеплановый (как STOP)
                save_ckpt(m2, o2, e2, tc2, st, r2, [])
            assert not (td2 / "step-35").exists(), \
                "внеплановый не удалён первым"
            assert (td2 / "step-20").exists(), \
                "удалили старый плановый раньше внепланового"
            assert sorted(p.name for p in td2.glob("step-*")) == \
                ["step-20", "step-30", "step-40"]
            print("OK: ротация удаляет внеплановые чекпоинты первыми")

            # только что сохранённый внеплановый (STOP) не стирает сам себя
            save_ckpt(m2, o2, e2, tc2, 55, r2, [])
            assert (td2 / "step-55" / "model.pt").is_file(), \
                "ротация удалила только что сохранённый STOP-чекпоинт"
            assert not (td2 / "step-20").exists(), \
                "не удалила самый старый плановый вместо свежего внепланового"
            assert sorted(p.name for p in td2.glob("step-*")) == \
                ["step-30", "step-40", "step-55"]
            print("OK: ротация защищает только что сохранённый внеплановый")

    test_legacy_gate_up_checkpoint()
    test_legacy_opt_unaligned_blocks()
    print("ALL OK: чекпоинты")


if __name__ == "__main__":
    main()
