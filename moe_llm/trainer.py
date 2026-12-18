"""Цикл предобучения: bf16 + int8-AdamW без fp32 master, grad-accum, cosine, EMA, чекпоинты."""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from .clipping import adaptive_clip_grad_
from .config import ModelConfig, TrainConfig
from .data import MmapDataset
from .engram import PLEPrefetcher
from .model import QwenMoE
from .optimizer import EMA, Int8AdamW


# ---------- расписание ----------
def cosine_lr(step: int, total: int, warmup: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    t = min(1.0, t)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t))


# ---------- чекпоинты ----------
def _ckpt_step(p: Path) -> int | None:
    """Число шага из имени step-<N> или step-<N>-<суффикс>; None если не разобрать."""
    try:
        return int(p.name.split("-")[1])
    except (IndexError, ValueError):
        return None


def _is_engram_key(name: str) -> bool:
    """Ключи engram/PLE, которые могут отсутствовать/лишними при смене arch."""
    return (
        "engram_proj" in name
        or ".ple." in name
        or name.startswith("ple.")
    )


def main_named_parameters(model):
    """Параметры основной модели для AGC: без engram/PLE.

    У engram/PLE свой оптимизатор (``engram_opt``), а у PLE ``conv1d``
    инициализируется нулями: ``||p||=0``, поэтому AGC с ``||g||<=lambda*||p||``
    умножал бы его градиент на ноль навсегда и конв бы не обучался.
    """
    return ((n, p) for n, p in model.named_parameters()
            if not _is_engram_key(n))


def _ckpt_key(p: Path) -> tuple[int, str]:
    """Численный порядок; при равном шаге — по имени (детерминированно).

    Так step-73435 и step-73435-nomtp больше не «сортируются одинаково»:
    пара разрешается по имени, а не по порядку iterdir().
    """
    step = _ckpt_step(p)
    return (step if step is not None else -1, p.name)


def save_ckpt(model: QwenMoE, opt: Int8AdamW, ema: EMA | None, tc: TrainConfig,
              step: int, rng: random.Random, losses_hist: list[float],
              engram_opt: torch.optim.Optimizer | None = None) -> Path:
    d = Path(tc.output_dir) / f"step-{step}"
    d.mkdir(parents=True, exist_ok=True)
    # атомарная запись: при kill во время save не должно остаться битого
    # model.pt — сначала .tmp, затем os.replace.
    # model_state снимаем один раз в CPU RAM: он же идёт в weights.pt —
    # лёгкий сайдкар только с весами для load_model/инференса (без
    # оптимизатора и EMA, чтобы не читать лишние ~7-10 ГБ).
    model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    weights_tmp = d / "weights.pt.tmp"
    torch.save(
        {
            "step": step,
            "model": model_state,
            "has_ema": ema is not None,
        },
        weights_tmp,
    )
    tmp = d / "model.pt.tmp"
    torch.save(
        {
            "step": step,
            "model": model_state,
            "optimizer": opt.state_dict(),
            "ema": ema.state_dict() if ema else None,
            "rng_python": rng.getstate(),
            "losses": losses_hist[-2000:],
        },
        tmp,
    )
    # engram-таблица — отдельным файлом (она живёт в RAM и не входит в
    # state_dict модели). Пишем до model.pt: он маркер завершённого чекпоинта.
    if model.engram is not None:
        eng_tmp = d / "engram.pt.tmp"
        torch.save(
            {
                "engram": model.engram.state_dict(),
                "proj_opt": engram_opt.state_dict() if engram_opt else None,
            },
            eng_tmp,
        )
    # config пишем ДО model.pt: model.pt — маркер завершённого чекпоинта,
    # и если процесс убьют между replace'ами, конфиг уже будет на месте
    cfg_tmp = d / "config.json.tmp"
    cfg_tmp.write_text(
        json.dumps({"model": asdict(model.cfg), "train": asdict(tc)},
                   ensure_ascii=False, indent=2)
    )
    os.replace(cfg_tmp, d / "config.json")
    if model.engram is not None:
        os.replace(d / "engram.pt.tmp", d / "engram.pt")
    os.replace(weights_tmp, d / "weights.pt")
    os.replace(tmp, d / "model.pt")
    # ротация. Правила:
    #  * сортируем ЧИСЛЕННО (лексикографический порядок ломается на шагах
    #    >= 10000: "step-12000" < "step-4000" и удалил бы свежий чекпоинт);
    #  * только что записанный чекпоинт d не удаляем никогда: STOP сохраняет
    #    шаг, не кратный save_interval, и не должен стирать сам себя;
    #  * сначала удаляем «не по плану» — шаги, не кратные save_interval
    #    (внеплановые/STOP-сохранения), затем плановые от старых к новым.
    #    Внутри одного шага — по имени, чтобы step-73435 и step-73435-nomtp
    #    удалялись детерминированно.
    all_ckpts = [p for p in Path(tc.output_dir).iterdir()
                 if p.is_dir() and p.name.startswith("step-")]

    def _del_key(p: Path) -> tuple[int, int, str]:
        step = _ckpt_step(p)
        off_plan = (step is None or tc.save_interval <= 0
                    or step % tc.save_interval != 0)
        return (0 if off_plan else 1, step if step is not None else -1, p.name)

    others = sorted((p for p in all_ckpts if p != d), key=_del_key)
    n_delete = max(0, len(all_ckpts) - tc.keep_last)
    for old in others[:n_delete]:
        shutil_rmtree(old)
    return d


def shutil_rmtree(path: Path) -> None:
    import shutil

    shutil.rmtree(path, ignore_errors=True)


def load_ckpt(path: str, model: QwenMoE, opt: Int8AdamW | None, ema: EMA | None,
              rng: random.Random,
              engram_opt: torch.optim.Optimizer | None = None) -> int:
    state = torch.load(path, map_location="cpu", weights_only=False)
    res = model.load_state_dict(state["model"], strict=False)
    model.router_bias_fp32()
    # router_bias — persistent-буфер, появившийся позже; его отсутствие в
    # старом чекпоинте допустимо (начнём с нулей). engram-проекции тоже новые:
    # при подключении таблицы к готовому чекпоинту их можно инициализировать
    # случайно. Всё остальное — признак несовпадения конфигурации модели.
    missing = [k for k in res.missing_keys
               if not k.endswith("router_bias") and not _is_engram_key(k)]
    unexpected = [k for k in res.unexpected_keys if not _is_engram_key(k)]
    if missing or unexpected:
        raise RuntimeError(
            f"чекпоинт {path} не совпадает с моделью: "
            f"нет ключей {missing[:5]}, лишние {unexpected[:5]}"
        )
    if opt is not None and state.get("optimizer"):
        try:
            opt.load_state_dict(state["optimizer"])
        except Exception as e:  # noqa: BLE001
            print(f"предупреждение: состояния оптимизатора не восстановлены: {e}")
    if ema is not None and state.get("ema"):
        ema.load_state_dict(state["ema"])
    try:
        rng.setstate(state["rng_python"])
    except Exception:  # noqa: BLE001
        pass
    step = int(state["step"])
    # engram-таблица: отдельный файл рядом с model.pt
    if model.engram is not None:
        ep = Path(path).parent / "engram.pt"
        if ep.exists():
            es = torch.load(ep, map_location="cpu", weights_only=False)
            sd_arch = str(es["engram"].get("arch", "ple")).lower()
            if sd_arch != "ple":
                # старый add-вариант удалён из кода: его таблицу загрузить
                # нельзя, но веса остова грузятся — продолжаем с новой PLE.
                model.engram.attach_step = step
                print(f"engram: таблица {sd_arch!r} больше не поддерживается — "
                      f"начинаю новую PLE с нуля")
            else:
                model.engram.load_state_dict(es["engram"])
                if engram_opt is not None and es.get("proj_opt"):
                    try:
                        engram_opt.load_state_dict(es["proj_opt"])
                    except Exception as e:  # noqa: BLE001
                        print(f"предупреждение: состояние engram-проекций не "
                              f"восстановлено: {e}")
                print(f"engram: таблица загружена из {ep} "
                      f"({model.engram.n_params/1e9:.2f}B строк)")
        else:
            model.engram.attach_step = step
            print("engram: таблицы в чекпоинте нет — начинаю с новой")
    return step


def latest_ckpt(output_dir: str) -> str | None:
    d = Path(output_dir)
    if not d.exists():
        return None
    ckpts = sorted((p for p in d.iterdir()
                    if p.is_dir() and p.name.startswith("step-")),
                   key=_ckpt_key)
    if not ckpts:
        return None
    # новый чекпоинт мог быть прерван на этапе сохранения (папка есть,
    # model.pt нет) — берём ближайший целый, а не возвращаем None
    for d in reversed(ckpts):
        f = d / "model.pt"
        if f.exists():
            return str(f)
    return None


# ---------- обучение ----------
class Trainer:
    def __init__(self, mc: ModelConfig, tc: TrainConfig, device: str = "cuda"):
        self.mc, self.tc = mc, tc
        self.device = torch.device(device)
        torch.manual_seed(tc.seed)
        _dtypes = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if tc.dtype not in _dtypes:
            raise ValueError(f"dtype должен быть одним из {sorted(_dtypes)}")
        if tc.grad_clip_mode not in ("global", "agc"):
            raise ValueError(
                f"grad_clip_mode должен быть 'global' или 'agc', "
                f"получено {tc.grad_clip_mode!r}"
            )
        if tc.use_ema:
            if not (0.0 < tc.ema_decay < 1.0):
                raise ValueError(f"ema_decay должен быть в (0, 1), получено {tc.ema_decay}")
            if tc.ema_update_every < 1:
                raise ValueError(
                    f"ema_update_every должен быть >= 1, получено {tc.ema_update_every}"
                )
        if tc.seq_len > mc.max_position_embeddings:
            raise ValueError(
                f"seq_len ({tc.seq_len}) больше max_position_embeddings "
                f"({mc.max_position_embeddings}); поднимите max_position_embeddings"
            )
        if tc.eval_seq_len > mc.max_position_embeddings:
            raise ValueError(
                f"eval_seq_len ({tc.eval_seq_len}) больше max_position_embeddings "
                f"({mc.max_position_embeddings})"
            )
        self.dtype = _dtypes[tc.dtype]

        self.model = QwenMoE(mc).to(self.device, self.dtype)
        self.model.router_bias_fp32()
        if tc.gradient_checkpointing:
            self._enable_checkpointing()

        groups = self.model.trainable_groups(tc.weight_decay)
        self.opt = Int8AdamW(groups, lr=tc.lr, betas=tc.betas, eps=tc.eps,
                             weight_decay=tc.weight_decay)
        # PLE: отдельный оптимизатор для key/value/норм/conv; сама таблица
        # обновляется внутри EngramTable.step. exact=True — состояния во fp32:
        # у проекций значения ~0.02, bf16-состояния Adam их «морозят».
        proj = self.model.engram_parameters()
        self.engram_opt = (
            Int8AdamW(proj, lr=tc.engram_lr, betas=tc.betas, eps=tc.eps,
                      weight_decay=0.0, exact=True)
            if proj else None
        )
        self._engram_lr = 0.0
        self.engram_touched = 0
        self.ema = (
            EMA(self.model, tc.ema_decay, offload=tc.ema_offload)
            if tc.use_ema else None
        )

        self.train_ds = MmapDataset(tc.train_manifest, tc.seq_len)
        self.rng = random.Random(tc.seed)
        self.eval_ds = (
            MmapDataset(tc.eval_manifest, tc.eval_seq_len)
            if tc.eval_manifest and Path(tc.eval_manifest).exists() else None
        )
        # PLE: hash+gather на CPU в отдельном потоке, пока GPU считает
        # предыдущий микробатч. pin_memory включается только для CUDA.
        self._ple_prefetcher = (
            PLEPrefetcher(self.model.engram, self.device)
            if self.model.engram is not None else None
        )
        self.step = 0
        self.losses_hist: list[float] = []

    def _enable_checkpointing(self):
        from torch.utils.checkpoint import checkpoint

        for layer in self.model.layers:
            layer.forward = _wrap_ckpt(layer.forward, checkpoint)
        for head in self.model.mtp:
            head.layer.forward = _wrap_ckpt(head.layer.forward, checkpoint)

    # ---- шаг ----
    def _batch_cpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        """micro_batch_seqs окон в одном батче на CPU (ещё до H2D)."""
        mb = max(1, self.tc.micro_batch_seqs)
        xs, ys = [], []
        for _ in range(mb):
            x, y = self.train_ds.random_block(self.rng)
            xs.append(torch.from_numpy(x))
            ys.append(torch.from_numpy(y))
        return torch.stack(xs), torch.stack(ys)

    def _upload_batch(self, x_cpu: torch.Tensor,
                      y_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            x_cpu.to(self.device, non_blocking=True),
            y_cpu.to(self.device, non_blocking=True),
        )

    def _batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Батч на устройстве + CPU-копия токенов для PLE-префетча."""
        x_cpu, y_cpu = self._batch_cpu()
        x, y = self._upload_batch(x_cpu, y_cpu)
        return x, y, x_cpu

    def train_step(self) -> dict:
        tc = self.tc
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        ga = tc.gradient_accumulation_steps
        # Статистики шага копим тензорами на устройстве и переносим на CPU
        # один раз после цикла накопления (раньше было ~4 .item() на микробатч).
        total_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        total_ce = torch.zeros((), device=self.device, dtype=torch.float32)
        total_aux = torch.zeros((), device=self.device, dtype=torch.float32)
        total_mtp = torch.zeros((), device=self.device, dtype=torch.float32)
        total_drop = torch.zeros((), device=self.device, dtype=torch.float32)
        loads = None
        prefetch = self._ple_prefetcher
        x, y, x_cpu = self._batch()
        if prefetch is not None:
            prefetch.submit(x_cpu)
        for i in range(ga):
            ple_prepared = (
                prefetch.take() if prefetch is not None else None
            )
            # Следующий батч и его PLE-выборку готовим заранее, в фоновом
            # CPU-потоке: hash+gather следующего микробатча скрывается за
            # текущими GPU forward/backward. H2D x/y откладываем до конца
            # итерации, чтобы не вклинивать копию перед forward.
            next_batch_cpu = None
            if i + 1 < ga:
                next_batch_cpu = self._batch_cpu()
                if prefetch is not None:
                    prefetch.submit(next_batch_cpu[0])
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
                # _saved_activations_on_cpu переносит сохранённые для backward
                # входы checkpoint-сегментов в CPU RAM (неблокирующе). Внутри
                # чекпоинт-сегментов тензоры не сохраняются, поэтому на GPU
                # остаются только границы слоёв (~0.6 ГиБ на seq 16384).
                if tc.offload_activations and tc.gradient_checkpointing:
                    with _saved_activations_on_cpu(pin_memory=True):
                        out = self.model(x, labels=y,
                                         ple_prepared=ple_prepared)
                else:
                    out = self.model(x, labels=y,
                                     ple_prepared=ple_prepared)
            loss = out["loss"]
            # компоненты для диагностики спайков: чистый CE, вклад aux
            # (out["loss"] = CE + coef*mean(aux_losses)) и вклад MTP
            ce_t = out["ce"].detach().float()
            aux_t = out["loss"].detach().float() - ce_t
            mtp_t = None
            for _, l in out.get("mtp_losses", {}).items():
                wl = self.mc.mtp_loss_weight * l
                wl_d = wl.detach().float()
                mtp_t = wl_d if mtp_t is None else mtp_t + wl_d
                loss = loss + wl
            loss_d = loss.detach().float()
            loss = loss / ga
            loss.backward()
            total_loss = total_loss + loss_d
            total_ce = total_ce + ce_t
            total_aux = total_aux + aux_t
            if mtp_t is not None:
                total_mtp = total_mtp + mtp_t
            total_drop = total_drop + out["aux"]["drop"].detach().float()
            # усредняем загрузку экспертов по шагам накопления (по каждому слою)
            step_loads = torch.stack(out["aux"]["loads"]).detach()  # (L, E)
            loads = step_loads if loads is None else loads + step_loads
            if next_batch_cpu is not None:
                x, y = self._upload_batch(*next_batch_cpu)
        loads = loads / ga
        # один D2H-перенос всех скалярных статистик шага
        loss_stat, ce_stat, aux_stat, mtp_stat, drop_stat = torch.stack((
            total_loss / ga,
            total_ce / ga,
            total_aux / ga,
            total_mtp / ga,
            total_drop / ga,
        )).tolist()
        # Клип. "global" — прежний clip_grad_norm_. "agc" — каждый тензор
        # (для MoE — каждый эксперт) ограничивается относительно ||p||, чтобы
        # выброс одного эксперта не масштабировал градиенты всей модели.
        if tc.grad_clip_mode == "agc":
            # engram/PLE-параметры клипует не AGC, а их собственный оптимизатор:
            # у PLE conv1d нулевая инициализация, ||p||=0, и AGC (||g|| <= 0.01*||p||)
            # умножал градиент на ноль НАВСЕГДА — конв не обучался. Это
            # отдельная группа engram_opt, поэтому AGC её не видит.
            clip = adaptive_clip_grad_(
                main_named_parameters(self.model),
                clip_factor=tc.agc_clip_factor,
                eps=tc.agc_eps,
                expert_dim0=self.mc.num_experts if tc.agc_per_expert else None,
                backstop=tc.agc_backstop,
            )
            grad_norm = float(clip["global_norm"])
        else:
            clip = None
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
            )
        self.opt.step()
        if self.model.engram is not None:
            touched = self.model.engram.step(self._engram_lr, eps=tc.engram_eps)
            self.engram_touched = touched
        if self.engram_opt is not None:
            self.engram_opt.step()
        if self.ema is not None and self.step % tc.ema_update_every == 0:
            self.ema.update(self.model)
        # освобождаем ~4 ГиБ градиентов сразу после шага, а не на следующем:
        # иначе они висят во время eval и могут привести к OOM на 16 ГБ
        self.opt.zero_grad(set_to_none=True)
        if self.engram_opt is not None:
            self.engram_opt.zero_grad(set_to_none=True)
        return {
            "loss": loss_stat,
            "ce": ce_stat,
            "aux": aux_stat,
            "mtp": mtp_stat,
            "grad_norm": float(grad_norm),
            "clip": clip,
            "loads": [loads[i] for i in range(loads.shape[0])],
            "drop": drop_stat,
        }

    # ---- eval ----
    @torch.no_grad()
    def evaluate(self) -> float:
        if self.eval_ds is None:
            return float("nan")
        self.model.eval()
        losses = []
        ev_rng = random.Random(42)
        for _ in range(self.tc.eval_batches):
            x, y = self.eval_ds.random_block(ev_rng)
            x = torch.from_numpy(x).unsqueeze(0).to(self.device)
            y = torch.from_numpy(y).unsqueeze(0).to(self.device)
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
                out = self.model(x, labels=y, use_mtp=False)
            # чистый CE без aux/MTP: eval не должен зависеть от router_aux_loss_coef
            losses.append(out["ce"].item())
        return sum(losses) / len(losses)

    def balance_update(self, loads: list[torch.Tensor]) -> None:
        if self.step % self.mc.balance_update_interval == 0:
            self.model.update_moe_balance(loads)

    # ---- главный цикл ----
    def fit(self) -> None:
        tc = self.tc
        t0 = time.time()
        self.run_steps = 0  # для честного tok/s после resume
        stop_path = Path(tc.output_dir) / "STOP"
        tok_per_step = (
            tc.seq_len * tc.micro_batch_seqs * tc.gradient_accumulation_steps
        )
        for self.step in range(self.step + 1, tc.max_steps + 1):
            for group in self.opt.param_groups:
                group["lr"] = cosine_lr(
                    self.step - 1, tc.max_steps, tc.warmup_steps, tc.lr, tc.min_lr
                )
            if self.model.engram is not None:
                base = cosine_lr(self.step - 1, tc.max_steps, tc.warmup_steps,
                                 tc.lr, tc.min_lr)
                ratio = base / tc.lr if tc.lr > 0 else 0.0
                seen = max(1, self.step - self.model.engram.attach_step + 1)
                warm = min(1.0, seen / max(1, tc.engram_warmup_steps))
                self._engram_lr = tc.engram_lr * ratio * warm
                if self.engram_opt is not None:
                    for group in self.engram_opt.param_groups:
                        group["lr"] = self._engram_lr
            stats = self.train_step()
            self.run_steps += 1
            self.losses_hist.append(stats["loss"])
            self.balance_update(stats["loads"])

            if self.step % tc.log_interval == 0:
                dt = time.time() - t0
                tps = self.run_steps * tok_per_step / dt if dt > 0 else 0
                ent = sum(_load_entropy(l) for l in stats["loads"]) / len(stats["loads"])
                lr = self.opt.param_groups[0]["lr"]
                mem = ""
                if self.device.type == "cuda":
                    mem = (
                        f"  mem {torch.cuda.memory_allocated() / 2**30:.1f}/"
                        f"{torch.cuda.memory_reserved() / 2**30:.1f}G"
                    )
                cl = stats.get("clip")
                agc = ""
                if cl is not None:
                    agc = f"  agc {cl['clipped']}  mx {cl['max_ratio']:.4f}"
                eng_stats = self.model.pop_ple_stats()
                eng_s = ""
                if eng_stats is not None:
                    # ratio — rms(PLE out)/rms(x); абсолютные нормы показывают,
                    # что именно изменилось: сам PLE или residual под ним.
                    eng_s = (
                        f"  eng {eng_stats['ratio']*100:.2f}%"
                        f"  eng_o {eng_stats['out_rms']:.3f}"
                        f"  eng_x {eng_stats['in_rms']:.3f}"
                    )
                if self.model.engram is not None:
                    eng_s += (
                        f"  eng_lr {self._engram_lr:.2e}"
                        f"  eng_rows {self.engram_touched}"
                    )
                print(
                    f"step {self.step:>7}/{tc.max_steps}  loss {stats['loss']:.4f}  "
                    f"lr {lr:.2e}  tok/s {tps/1000:.1f}k  load_ent {ent:.3f}  "
                    f"drop {stats['drop']*100:.1f}%  "
                    f"ce {stats['ce']:.4f}  aux {stats['aux']:.4f}  "
                    f"mtp {stats['mtp']:.4f}  gn {stats['grad_norm']:.2f}{agc}"
                    f"{eng_s}{mem}",
                    flush=True,
                )
                if (cl is not None and tc.agc_log_spike > 0
                        and cl["global_norm"] >= tc.agc_log_spike):
                    top = " ".join(f"{n}[{r:.2f}]" for n, r, _ in cl["top"])
                    print(
                        f"  grad spike step {self.step}: "
                        f"gn {cl['global_norm']:.2f} -> "
                        f"{cl['clipped_norm']:.2f}  {top}",
                        flush=True,
                    )
            if self.eval_ds is not None and self.step % tc.eval_interval == 0:
                ev = self.evaluate()
                print(f"  eval loss {ev:.4f}", flush=True)
                if self.device.type == "cuda":
                    print(
                        f"  mem@eval {torch.cuda.memory_allocated() / 2**30:.2f}/"
                        f"{torch.cuda.memory_reserved() / 2**30:.2f}G "
                        f"max_res {torch.cuda.max_memory_reserved() / 2**30:.2f}G",
                        flush=True,
                    )
            # graceful stop: `touch runs/.../STOP` — сохраняемся и выходим
            need_stop = stop_path.exists()
            if self.step % tc.save_interval == 0 or need_stop:
                p = save_ckpt(self.model, self.opt, self.ema, self.tc,
                              self.step, self.rng, self.losses_hist,
                              self.engram_opt)
                print(f"  чекпоинт -> {p}", flush=True)
            if need_stop:
                print("STOP-файл найден: сохранился и выхожу", flush=True)
                break

    def close(self):
        if getattr(self, "_ple_prefetcher", None) is not None:
            self._ple_prefetcher.close()
            self._ple_prefetcher = None
        del self.train_ds
        if self.eval_ds:
            del self.eval_ds


def _wrap_ckpt(fn, checkpoint):
    def wrapped(*args, **kwargs):
        return checkpoint(fn, *args, use_reentrant=False, **kwargs)

    return wrapped


class _PinnedBufferPool:
    """Переиспользуемый пул pinned-буферов для offload активаций.

    ``torch.empty(pin_memory=True)`` на каждом сохранённом тензоре (12 слоёв
    x 8 микробатчей за шаг) синхронизирует устройство и съедает десятки
    процентов скорости. Формы в прогоне повторяются, поэтому буферы можно
    держать и переиспользовать: за шаг их выделяется ~число одновременно
    живых границ (12 слоёв + PLE), дальше идут только копии.
    """

    def __init__(self) -> None:
        self._free: dict[tuple, list[Tensor]] = {}

    def acquire(self, tensor: Tensor) -> tuple[tuple, Tensor]:
        key = (tuple(tensor.shape), tensor.dtype)
        stack = self._free.get(key)
        if stack:
            return key, stack.pop()
        buf = torch.empty(tensor.size(), dtype=tensor.dtype, pin_memory=True)
        return key, buf

    def release(self, key: tuple, buf: Tensor) -> None:
        self._free.setdefault(key, []).append(buf)


# пул общий на процесс: переиспользуется между микробатчами и шагами
_PINNED_POOL = _PinnedBufferPool()


@contextlib.contextmanager
def _saved_activations_on_cpu(pin_memory: bool = True):
    """Аналог torch.autograd.graph.save_on_cpu, но с неблокирующей D2H-копией.

    Копия в пинованную память с non_blocking=True идёт в том же потоке, а
    распаковка (H2D, тоже non_blocking) заказана после неё — порядок соблюдён.
    Pinned-буферы берутся из общего пула, иначе само выделение (cudaHostAlloc)
    синхронизирует GPU на каждом тензоре и режет скорость.
    """
    dev_mod = torch.cuda
    pool = _PINNED_POOL

    def pack(tensor: torch.Tensor):
        if tensor.device.type != "cuda":
            return None, tensor
        if pin_memory and dev_mod.is_available():
            key, buf = pool.acquire(tensor)
            buf.copy_(tensor, non_blocking=True)
            return ("gpu", key, tensor.device), buf
        return None, tensor.cpu()

    def unpack(packed):
        meta, tensor = packed
        if meta is None:
            return tensor
        _, key, device = meta
        out = tensor.to(device, non_blocking=True)
        # буфер можно вернуть сразу: H2D-чтение и следующая D2H-запись идут
        # в одном потоке, поэтому порядок гарантирован
        pool.release(key, tensor)
        return out

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield


def _load_entropy(load: torch.Tensor) -> float:
    p = load / load.sum().clamp_min(1e-9)
    return float(-(p * (p + 1e-12).log()).sum() / math.log(load.numel()))
