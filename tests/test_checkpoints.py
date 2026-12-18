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
from moe_llm.trainer import latest_ckpt, load_ckpt, save_ckpt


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

    print("ALL OK: чекпоинты")


if __name__ == "__main__":
    main()
