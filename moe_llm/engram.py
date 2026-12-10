"""Engram / PLE: большая таблица n-граммных эмбеддингов вне GPU.

Идея из Qwen3.8-Flash-Next / Qwen4 (и Gemma): кроме обычных весов у модели
есть таблица, которая по хэшу n-граммы выдаёт маленький вектор на каждый
слой. Таблица огромная, но на каждом шаге из неё читается только горстка
строк, поэтому её держат в RAM (или на SSD через mmap), а не в VRAM.
В llama.cpp такая таблица грузится отдельным GGUF через ``--ple``.

Здесь таблица — обычный (НЕ ``nn.Parameter``) тензор bf16 на CPU::

    table: (len(orders)*buckets, layers*dim)  bf16
    p32:   то же самое в fp32 (мастер, чтобы bf16 не «замораживал» шаг)
    m, v:  состояния Adam в int8 + масштаб на строку (как в Int8AdamW)

Так таблица не попадает ни в ``state_dict`` модели, ни в ``parameters()``,
а значит её не трогают AGC, EMA и основной оптимизатор; чекпоинтится она
отдельным файлом ``engram.pt``. Градиент не материализуется целиком:
gather-функция копит строки в плотный fp32-буфер, а шаг оптимизатора
трогает только задействованные строки.

Стоимость шага пропорциональна числу *затронутых токенами* строк, а не
размеру таблицы, поэтому увеличение таблицы почти не замедляет обучение.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .optimizer import QMAX, V_TINY, _quantize_absmax

_MASK63 = (1 << 63) - 1
_HASH_PRIME = 1_000_003
_HASH_SALT = 0x5DEECE66D


def ngram_ids(input_ids: Tensor, order: int, buckets: int, salt: int) -> Tensor:
    """Хэш n-грамм: ``(B, T)`` int64 -> ``(B, T)`` индексов в ``[0, buckets)``.

    Окно для позиции t — токены ``t-order+1 .. t``; недостающие слева
    заменяются нулём (позиций единицы на 16k, влиянием пренебрегаем).
    ``buckets`` обязан быть степенью двойки (маска вместо деления).
    """
    h = torch.full_like(input_ids, salt & _MASK63)
    T = input_ids.shape[1]
    for j in range(order):
        # токен из позиции t-(order-1-j); слева недостающее — нули
        shifted = F.pad(input_ids, (order - 1 - j, 0))[..., :T]
        h = (h * _HASH_PRIME + shifted) & _MASK63
        h = h ^ (h >> 29)
    return h & (buckets - 1)


class _GatherRows(torch.autograd.Function):
    """index_select с ручным накоплением разреженного градиента.

    ``seed`` — листовой тензор с ``requires_grad=True`` (не Parameter):
    нужен только чтобы выход попал в граф. Сам градиент в ``seed`` не идёт;
    вместо этого ``owner.accumulate`` складывает строки в fp32-буфер.
    """

    @staticmethod
    def forward(ctx, seed: Tensor, owner: "EngramTable", idx: Tensor) -> Tensor:
        ctx.owner = owner
        ctx.save_for_backward(idx)
        return owner.table.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (idx,) = ctx.saved_tensors
        ctx.owner.accumulate(idx, grad_out)
        return None, None, None


class EngramTable:
    """Таблица n-граммных эмбеддингов на CPU + её разреженный Adam."""

    def __init__(self, cfg) -> None:
        self.orders = tuple(int(o) for o in cfg.engram_orders)
        if not self.orders or min(self.orders) < 2 or max(self.orders) > 8:
            raise ValueError(
                f"engram_orders должны быть в диапазоне 2..8, получено {self.orders}"
            )
        self.buckets = int(cfg.engram_buckets)
        if self.buckets <= 0 or self.buckets & (self.buckets - 1):
            raise ValueError("engram_buckets должна быть степенью двойки")
        self.dim = int(cfg.engram_dim)
        self.layers = int(cfg.num_hidden_layers)
        self.width = self.layers * self.dim
        self.rows = len(self.orders) * self.buckets

        self.table = torch.empty(self.rows, self.width, dtype=torch.bfloat16)
        torch.nn.init.normal_(self.table, std=0.02)
        # лист для автограда, не Parameter -> не попадает в state_dict/opt
        self.seed = torch.zeros((), requires_grad=True)

        self._grad: Tensor | None = None
        self._p32: Tensor | None = None
        self._m: Tensor | None = None
        self._v: Tensor | None = None
        self._row_step: Tensor | None = None
        self._pending: list[Tensor] = []
        self.opt_steps = 0
        self.attach_step = 0

    # ---- свойства ----
    @property
    def n_params(self) -> int:
        return self.rows * self.width

    def ram_bytes(self, with_optim: bool = True) -> int:
        """Сколько занимает таблица (+ состояния Adam) в RAM.

        Состояния Adam держим в bf16 (точность выше, чем у int8, и не надо
        каждый шаг квантовать); int8 — только формат чекпоинта.
        """
        b = self.n_params * 2  # bf16
        if with_optim:
            b += self.n_params * 4      # p32-мастер
            b += self.n_params * 2 * 2  # m, v bf16
            b += self.n_params * 2      # bf16-градиент (плотный, touched)
        return b

    # ---- forward ----
    def _gather(self, input_ids: Tensor) -> Tensor:
        """``(B, T)`` -> ``(B*T, layers*dim)`` на CPU (bf16, с автографом)."""
        B, T = input_ids.shape
        n = B * T
        idx = torch.cat([
            ngram_ids(input_ids, o, self.buckets, _HASH_SALT + i * 7919).reshape(-1)
            + i * self.buckets
            for i, o in enumerate(self.orders)
        ]).to("cpu")
        flat = _GatherRows.apply(self.seed, self, idx)      # (orders*n, width) CPU
        # порядки суммируются: у них общий выход, градиент уходит в оба блока
        return flat.view(len(self.orders), n, self.width).sum(0)

    def __call__(self, input_ids: Tensor) -> Tensor:
        """``(B, T)`` -> ``(B, T, layers, dim)`` на устройстве входа.

        Тянет весь срез сразу (96 МиБ на seq 16384 при dim 256). Модель
        использует ``layer_slices``: там на GPU едет по 8 МиБ на слой и не
        остаётся «родительского» тензора и его плотного градиента.
        """
        B, T = input_ids.shape
        return self._gather(input_ids).view(
            B, T, self.layers, self.dim).to(input_ids.device)

    def layer_slices(self, input_ids: Tensor) -> list[Tensor]:
        """По тензору ``(B, T, dim)`` на слой, уже на устройстве входа.

        Так на GPU живёт только то, что нужно проекциям (по ``B*T*dim``
        bf16 на слой), а не общий ``(B, T, layers, dim)`` плюс его градиент.
        На пике это экономит ~2 * B*T*layers*dim*2 байт (192 МиБ при dim 256).
        """
        B, T = input_ids.shape
        x = self._gather(input_ids).view(B, T, self.layers, self.dim)
        dev = input_ids.device
        return [x[:, :, i].to(dev) for i in range(self.layers)]

    # ---- backward-накопление ----
    def accumulate(self, idx: Tensor, grad_out: Tensor) -> None:
        """Сложить строки градиента в плотный буфер (bf16: градиент и так
        приходит из модели в bf16, точнее не станет; зато буфер вдвое меньше
        и не нужен fp32-cast на каждый микробатч)."""
        if self._grad is None:
            self._grad = torch.zeros(self.rows, self.width, dtype=torch.bfloat16)
        g = grad_out.detach().to("cpu", torch.bfloat16).reshape(idx.numel(), self.width)
        self._grad.index_add_(0, idx, g)
        self._pending.append(idx)

    def zero_grad(self) -> None:
        """Сбросить весь накопленный градиент (в обучении не нужно: step
        обнуляет только затронутые строки)."""
        if self._grad is not None:
            self._grad.zero_()
        self._pending.clear()

    # ---- шаг оптимизатора ----
    @torch.no_grad()
    def step(self, lr: float, eps: float = 1e-8) -> int:
        """AdamW-подобный шаг только по затронутым строкам. Возвращает их число.

        Стоимость ∝ числу затронутых строк, а не размеру таблицы. Все операции
        — gather в компактный буфер -> арифметика -> scatter обратно, поэтому
        случайных обращений к 6-гигабайтным тензорам всего 5 проходов
        (p32 чтение/запись, bf16-таблица, m, v), а не по одному на элемент.
        """
        if self._grad is None or not self._pending:
            return 0
        idx = torch.unique(torch.cat(self._pending))
        self._pending.clear()

        if self._m is None:
            self._p32 = self.table.float()
            self._m = torch.zeros(self.rows, self.width, dtype=torch.bfloat16)
            self._v = torch.zeros(self.rows, self.width, dtype=torch.bfloat16)
            self._row_step = torch.zeros(self.rows, dtype=torch.int32)

        self.opt_steps += 1
        b1, b2 = 0.9, 0.95
        # чанк по строкам: ~16M элементов fp32 временных буферов (~64 МиБ)
        chunk = max(1, (16 << 20) // self.width)
        for s in range(0, idx.numel(), chunk):
            r = idx[s:s + chunk]
            t = (self._row_step.index_select(0, r) + 1).float()
            bc1 = (1 - b1 ** t).unsqueeze(1)
            bc2 = (1 - b2 ** t).unsqueeze(1)

            g = self._grad.index_select(0, r)
            m = self._m.index_select(0, r).float()
            v = self._v.index_select(0, r).float()

            # сырые моменты сначала пишем в таблицу состояний (bf16),
            # а дальше портим их bias-коррекцией уже in-place.
            # v стартует с нуля, поэтому первый шаг сам даёт (1-b2)g^2/bc2 = g^2.
            m.mul_(b1).add_(g, alpha=1 - b1)
            self._m.index_copy_(0, r, m.to(torch.bfloat16))
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            self._v.index_copy_(0, r, v.to(torch.bfloat16))

            # шаг Adam: m_hat / (sqrt(v_hat) + eps)
            m.div_(bc1)
            v.div_(bc2).sqrt_().add_(eps)
            m.div_(v).mul_(lr)

            p = self._p32.index_select(0, r).sub_(m)
            self._p32.index_copy_(0, r, p)
            self.table.index_copy_(0, r, p.to(torch.bfloat16))
            self._row_step.index_copy_(0, r, t.to(torch.int32))
            self._grad.index_fill_(0, r, 0.0)
        return int(idx.numel())

    # ---- чекпоинт ----
    def state_dict(self) -> dict:
        """В файл m/v кладём в int8 (по строке на масштаб) — 6.4 ГБ на 1.6B
        вместо 9.6 ГБ в bf16; в RAM они живут в bf16, точнее int8-лог-шкалы.
        Квантование делается только при сохранении (раз в 500 шагов)."""
        sd = {
            "orders": list(self.orders),
            "buckets": self.buckets,
            "dim": self.dim,
            "layers": self.layers,
            "table": self.table,
            "row_step": self._row_step,
            "opt_steps": self.opt_steps,
            "attach_step": self.attach_step,
        }
        if self._m is not None:
            sd["m_q"], sd["m_s"] = _quantize_absmax(self._m.float())
            sd["l_q"], sd["l_s"] = _quantize_absmax(
                self._v.float().clamp_min(V_TINY).log()
            )
        return sd

    def load_state_dict(self, sd: dict, with_optim: bool = True) -> None:
        """``with_optim=False`` — только таблица (инференсу состояния Adam
        не нужны: распаковка 1.6B int8 в m/v/p32 стоила бы ~16 ГБ RAM и
        десятки секунд на каждый запуск generate/perplexity)."""
        if (tuple(sd["orders"]) != self.orders
                or int(sd["buckets"]) != self.buckets
                or int(sd["dim"]) != self.dim
                or int(sd["layers"]) != self.layers):
            raise RuntimeError(
                "engram-таблица не совпадает по форме: "
                f"чекпоинт {sd['orders']}/{sd['buckets']}/{sd['dim']}/"
                f"{sd['layers']}, модель {self.orders}/{self.buckets}/"
                f"{self.dim}/{self.layers}"
            )
        if tuple(sd["table"].shape) != (self.rows, self.width):
            raise RuntimeError(
                f"engram-таблица не совпадает по размеру: "
                f"{tuple(sd['table'].shape)} vs {(self.rows, self.width)}"
            )
        self.table.copy_(sd["table"].to(self.table.dtype))
        if with_optim and sd.get("m_q") is not None:
            # p32 в чекпоинт не пишем (слишком большой): восстанавливаем из bf16
            self._p32 = self.table.float()
            self._m = (
                sd["m_q"].float()
                * (sd["m_s"].float().unsqueeze(1) / QMAX)
            ).to(torch.bfloat16)
            logv = (
                sd["l_q"].float()
                * (sd["l_s"].float().unsqueeze(1) / QMAX)
            )
            self._v = torch.exp(logv).to(torch.bfloat16)
            self._row_step = sd["row_step"].to(torch.int32).clone()
        self.opt_steps = int(sd.get("opt_steps", 0))
        self.attach_step = int(sd.get("attach_step", 0))
