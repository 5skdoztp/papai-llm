"""PLE: большая таблица n-граммных эмбеддингов вне GPU (Qwen4-style).

Идея из Qwen3.8-Flash-Next / Qwen4: кроме обычных весов у модели есть
таблица, которая по хэшу n-граммы выдаёт маленький вектор. Таблица огромная,
но на каждом шаге из неё читается только горстка строк, поэтому её держат в
RAM (или на SSD через mmap), а не в VRAM. В llama.cpp такая таблица грузится
отдельным GGUF через ``--ple``.

Здесь таблица — обычный (НЕ ``nn.Parameter``) тензор bf16 на CPU::

    table: (sum(primes), head_dim)  bf16

``primes`` — простые модули голов (8 голов на порядок n-граммы), поэтому
строки разных голов/порядков не пересекаются и коллизии хэшей не
складываются. Как и в Qwen4, у таблицы один слой-потребитель (PLE-слой).

Так таблица не попадает ни в ``state_dict`` модели, ни в ``parameters()``,
а значит её не трогают AGC, EMA и основной оптимизатор; чекпоинтится она
отдельным файлом ``engram.pt``. Градиент не материализуется целиком:
gather-функция копит строки в плотный fp32-буфер, а шаг оптимизатора
трогает только задействованные строки.

Стоимость шага пропорциональна числу *затронутых токенами* строк, а не
размеру таблицы, поэтому увеличение таблицы почти не замедляет обучение.
"""

from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import Tensor

from .optimizer import QMAX, V_TINY, _quantize_absmax

# ~1M элементов на чанк шага (~2–6 МиБ временных fp32-буферов). Строки
# случайны в многогигабайтной таблице, поэтому чанк больше L3 только гоняет
# кэш: замер на живой форме (1.5M строк, width 96) дал 0.78с при старых 16M
# элементов против 0.19с при 1M.
_STEP_CHUNK_ELEMS = 1 << 20

# ---- Qwen4 PLE: splitmix64-хэш с простыми модулями ----
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def build_ple_multipliers(vocab_size: int, ngram_size: int,
                          ple_layer_index: int, seed: int) -> list[int]:
    """Нечётные splitmix64-множители на каждую позицию n-граммы (Qwen4)."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def ple_head_vocab_sizes(cfg, ple_layer_index: int = 0) -> list[int]:
    """Простые размеры словаря каждой головы (Qwen4: nth prime after base-1)."""
    nheads = cfg.engram_ngram_heads
    base = int(cfg.engram_head_bucket)
    return [
        _find_nth_prime_after(base - 1, ple_layer_index * nheads + h + 1)
        for h in range(nheads)
    ]


def _shift_right_ignore_eos(token_ids: Tensor, shift: int, eos_id: int) -> Tensor:
    """Сдвиг вправо, не переходящий через EOS (Qwen4 ``_shift_right_ignore_eos``).

    Внутри документа позиция ``t`` видит токен ``t-shift``; на границе
    документа (после ``</s>``) вместо контекста подставляется EOS, поэтому
    n-граммы не склеивают конец одного документа с началом следующего.
    """
    if shift == 0:
        return token_ids
    B, T = token_ids.shape
    positions = torch.arange(T, dtype=torch.long).expand(B, -1)
    eos_positions = torch.where(
        token_ids == eos_id,
        positions,
        torch.full_like(positions, -1),
    )
    previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat(
        [torch.full((B, 1), -1, dtype=torch.long), previous_eos_inclusive[:, :-1]],
        dim=1,
    )
    segment_start = previous_eos + 1
    position_in_segment = positions - segment_start
    source_positions = positions - shift
    gather_positions = source_positions.clamp_min(0)
    shifted = token_ids.gather(1, gather_positions)
    valid = (position_in_segment >= shift) & (source_positions >= 0)
    return torch.where(valid, shifted, torch.full_like(token_ids, eos_id))


def ngram_ids_ple(input_ids: Tensor, order: int, primes: Tensor,
                  offsets: Tensor, multipliers: list[int],
                  eos_id: int) -> Tensor:
    """``(B, T)`` -> ``(B, T, heads)`` индексов строк PLE для одного порядка.

    ``primes``/``offsets`` — по одной голове; ``multipliers`` — общие для всех
    порядков множители позиций (Qwen4 использует первые ``order`` штук).
    """
    shifted = [
        _shift_right_ignore_eos(input_ids, s, eos_id) for s in range(order)
    ]
    mixed = shifted[0] * multipliers[0]
    for j in range(1, order):
        mixed = torch.bitwise_xor(mixed, shifted[j] * multipliers[j])
    idx = torch.remainder(mixed.unsqueeze(-1), primes) + offsets
    return idx


class PreparedPLE:
    """Результат CPU-части PLE для одного микробатча.

    ``idx`` — плоские индексы строк таблицы (для разреженного backward),
    ``flat`` — уже собранные на CPU строки (``(B*T*heads, head_dim)``).
    Обычно ``flat`` лежит в pinned-памяти, чтобы H2D шёл ``non_blocking``.
    """

    __slots__ = ("idx", "flat", "batch_shape")

    def __init__(self, idx: Tensor, flat: Tensor, batch_shape: tuple[int, ...]):
        self.idx = idx
        self.flat = flat
        self.batch_shape = batch_shape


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


class _GatherRowsPrepared(torch.autograd.Function):
    """Готовая CPU-выборка PLE -> устройство входа, с тем же backward.

    Forward не делает hash/gather и D2H: ``flat`` уже посчитан в отдельном
    CPU-потоке, остаётся только H2D (pin_memory + non_blocking на отдельном
    CUDA stream). Backward, как и раньше, копит разреженный градиент в
    ``owner.accumulate``.
    """

    @staticmethod
    def forward(ctx, seed: Tensor, owner: "EngramTable", idx: Tensor,
                flat: Tensor, device) -> Tensor:
        ctx.owner = owner
        ctx.save_for_backward(idx)
        # Держим pinned-источник до backward: H2D на copy-stream не должен
        # лишиться буфера, пока копирование ещё в полёте.
        ctx.keepalive = flat
        return owner._upload_prepared(flat, device)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (idx,) = ctx.saved_tensors
        ctx.owner.accumulate(idx, grad_out)
        return None, None, None, None, None


class EngramTable:
    """PLE-таблица n-граммных эмбеддингов на CPU + её разреженный Adam."""

    def __init__(self, cfg) -> None:
        self.orders = tuple(int(o) for o in cfg.engram_orders)
        if not self.orders or min(self.orders) < 2 or max(self.orders) > 8:
            raise ValueError(
                f"engram_orders должны быть в диапазоне 2..8, получено {self.orders}"
            )
        # Qwen4 PLE: heads_per_order голов на каждый порядок, у каждой
        # головы свой простой модуль; вектор голов = hidden_size, поэтому
        # таблица имеет ширину head_dim, а не layers*dim.
        self.heads_per_order = int(cfg.engram_heads_per_order)
        self.ngram_heads = len(self.orders) * self.heads_per_order
        if cfg.hidden_size % self.ngram_heads:
            raise ValueError(
                f"hidden_size ({cfg.hidden_size}) не делится на число "
                f"голов PLE ({self.ngram_heads})"
            )
        self.head_dim = cfg.hidden_size // self.ngram_heads
        self.ngram_size = max(self.orders)
        self.eos_id = int(cfg.engram_eos_token_id)
        self.head_bucket = int(cfg.engram_head_bucket)
        # Один PLE-слой -> его индекс в списке ple_layer_ids всегда 0
        # (Qwen4 завязывает на него seed множителей и сдвиг простых).
        self.ple_layer_index = 0
        sizes = ple_head_vocab_sizes(cfg, self.ple_layer_index)
        offsets = []
        total = 0
        for size in sizes:
            offsets.append(total)
            total += size
        self.rows = total
        self.width = self.head_dim
        self.output_dim = self.ngram_heads * self.head_dim
        self._primes = torch.tensor(sizes, dtype=torch.long)
        self._offsets = torch.tensor(offsets, dtype=torch.long)
        self._multipliers = build_ple_multipliers(
            cfg.vocab_size, self.ngram_size, self.ple_layer_index,
            int(cfg.engram_seed),
        )
        self._order_slices = {
            o: slice(i * self.heads_per_order, (i + 1) * self.heads_per_order)
            for i, o in enumerate(self.orders)
        }
        # метка для engram.pt: старые add-таблицы несовместимы по форме
        self.arch = "ple"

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
        # отдельный CUDA stream для асинхронного H2D готовых PLE-строк
        self._copy_streams: dict[int, torch.cuda.Stream] = {}
        # асинхронное накопление backward-градиента PLE на CPU (CUDA D2H)
        self._acc_executor: ThreadPoolExecutor | None = None
        self._acc_futures: list = []
        self._acc_error: BaseException | None = None
        self._acc_copy_streams: dict[int, torch.cuda.Stream] = {}
        self._acc_pool: list[Tensor] = []
        self._acc_alloc: dict[tuple, int] = {}
        self._acc_cond = threading.Condition()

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
    def _indices_cpu(self, ids: Tensor) -> Tensor:
        """CPU ``(B, T)`` long -> плоские индексы строк PLE (CPU, long)."""
        n = ids.shape[0] * ids.shape[1]
        parts = []
        for order in self.orders:
            sl = self._order_slices[order]
            parts.append(ngram_ids_ple(
                ids, order, self._primes[sl], self._offsets[sl],
                self._multipliers, self.eos_id,
            ).reshape(n, self.heads_per_order))
        # token-major: (n, heads) -> (n*heads,), строки таблицы уже со
        # смещениями голов; flat.view(n, heads*head_dim) даёт конкатенацию
        return torch.cat(parts, dim=1).reshape(-1)

    def prepare_cpu(self, input_ids_cpu: Tensor,
                    pin_memory: bool = False) -> PreparedPLE:
        """Hash + gather PLE на CPU для уже имеющейся CPU-копии токенов.

        Не делает D2H и не трогает GPU; можно вызывать из фонового потока,
        пока GPU считает текущий микробатч. Вызывающий должен гарантировать,
        что таблица не обновляется (``step``) до завершения prefetch-чтения.
        """
        if input_ids_cpu.device.type != "cpu":
            raise ValueError(
                "prepare_cpu ожидает CPU-копию input_ids, получено "
                f"{input_ids_cpu.device}"
            )
        ids = input_ids_cpu.detach()
        if ids.dtype != torch.long:
            ids = ids.to(torch.long)
        idx = self._indices_cpu(ids)
        if pin_memory:
            flat = torch.empty(
                (idx.numel(), self.width),
                dtype=self.table.dtype,
                pin_memory=True,
            )
            torch.index_select(self.table, 0, idx, out=flat)
        else:
            flat = self.table.index_select(0, idx)
        return PreparedPLE(idx, flat, tuple(ids.shape))

    def _gather(self, input_ids: Tensor) -> Tensor:
        """``(B, T)`` -> ``(B*T, heads*head_dim)`` на CPU (bf16, с автографом)."""
        # fallback без prefetch: hash считаем на CPU; в обучении этот путь не
        # используется — trainer передаёт готовый CPU-результат из потока
        ids = input_ids.detach().to("cpu", torch.long)
        n = ids.shape[0] * ids.shape[1]
        idx = self._indices_cpu(ids)
        flat = _GatherRows.apply(self.seed, self, idx)
        return flat.view(n, self.output_dim)

    def _upload_prepared(self, flat: Tensor, device) -> Tensor:
        """Поднять готовые CPU-строки PLE на устройство без host-синхронизации.

        Для CUDA + pinned-буфера копия идёт на отдельном потоке (copy stream):
        она может перекрываться с ещё выполняющимся предыдущим forward/backward,
        а текущий поток лишь ждёт событие окончания копии перед использованием
        результата.
        """
        device = torch.device(device)
        if device.type != "cuda":
            return flat.to(device)
        if not flat.is_pinned():
            return flat.to(device, non_blocking=False)
        key = (torch.cuda.current_device() if device.index is None
               else int(device.index))
        dev = torch.device("cuda", key)
        stream = self._copy_streams.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=dev)
            self._copy_streams[key] = stream
        cur = torch.cuda.current_stream(dev)
        with torch.cuda.stream(stream):
            out = flat.to(device=dev, non_blocking=True)
            done = torch.cuda.Event()
            done.record(stream)
        # out выделен на copy-stream, но используется на текущем -> сообщаем
        # аллокатору о втором потоке, иначе блок может быть переиспользован
        # до завершения работы текущего потока.
        out.record_stream(cur)
        cur.wait_event(done)
        return out

    def __call__(self, input_ids: Tensor,
                 prepared: PreparedPLE | None = None) -> Tensor:
        """Выход таблицы на устройстве входа: ``(B, T, hidden)``.

        ``prepared`` — заранее посчитанный (возможно, в фоновом потоке)
        ``prepare_cpu`` для тех же токенов. Без него — прежний синхронный
        fallback (inference/eval/утилиты).
        """
        B, T = input_ids.shape
        if prepared is None:
            return self._gather(input_ids).view(B, T, self.output_dim).to(
                input_ids.device)
        if tuple(prepared.batch_shape) != (B, T):
            raise ValueError(
                f"prepared PLE для формы {prepared.batch_shape}, "
                f"а input_ids имеет {(B, T)}"
            )
        flat = _GatherRowsPrepared.apply(
            self.seed, self, prepared.idx, prepared.flat, input_ids.device
        )
        return flat.view(B, T, self.output_dim)

    # ---- backward-накопление ----
    def _acc_acquire_buf(self, shape: tuple) -> Tensor:
        with self._acc_cond:
            while True:
                for i, b in enumerate(self._acc_pool):
                    if tuple(b.shape) == shape:
                        return self._acc_pool.pop(i)
                if self._acc_alloc.get(shape, 0) < 2:
                    self._acc_alloc[shape] = self._acc_alloc.get(shape, 0) + 1
                    break
                self._acc_cond.wait()
        return torch.empty(shape, dtype=torch.bfloat16, pin_memory=True)

    def _acc_release_buf(self, buf: Tensor) -> None:
        with self._acc_cond:
            self._acc_pool.append(buf)
            self._acc_cond.notify()

    def _acc_worker(self, idx: Tensor, buf: Tensor, done) -> None:
        try:
            done.synchronize()
            self._grad.index_add_(0, idx, buf)
        except BaseException as e:  # noqa: BLE001
            self._acc_error = e
        finally:
            self._acc_release_buf(buf)

    def _accumulate_cuda_async(self, idx: Tensor, grad_out: Tensor) -> None:
        g = grad_out.detach().reshape(idx.numel(), self.width)
        buf = self._acc_acquire_buf(tuple(g.shape))
        device = g.device
        key = (torch.cuda.current_device() if device.index is None
               else int(device.index))
        stream = self._acc_copy_streams.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._acc_copy_streams[key] = stream
        cur = torch.cuda.current_stream(device)
        start = torch.cuda.Event()
        start.record(cur)
        with torch.cuda.stream(stream):
            stream.wait_event(start)
            buf.copy_(g, non_blocking=True)
            done = torch.cuda.Event()
            done.record(stream)
        # g (градиент) читается на copy-stream; не даём аллокатору
        # переиспользовать его память до завершения D2H-копии.
        g.record_stream(stream)
        if self._acc_executor is None:
            self._acc_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="ple-grad"
            )
        self._acc_futures.append(
            self._acc_executor.submit(self._acc_worker, idx, buf, done)
        )

    def flush_accumulate(self) -> None:
        """Дождаться фонового CPU index_add_ всех накопленных градиентов."""
        futs = self._acc_futures
        self._acc_futures = []
        for fut in futs:
            fut.result()
        if self._acc_error is not None:
            err, self._acc_error = self._acc_error, None
            raise err

    def accumulate(self, idx: Tensor, grad_out: Tensor) -> None:
        """Сложить строки градиента в плотный буфер (bf16: градиент и так
        приходит из модели в bf16, точнее не станет; зато буфер вдвое меньше
        и не нужен fp32-cast на каждый микробатч).

        На CUDA D2H-копия идёт на copy-stream, а CPU ``index_add_`` — в
        отдельном потоке, перекрываясь с GPU следующего микробатча. Порядок
        накопления и арифметика те же: один воркер обрабатывает микробатчи
        строго по очереди; перед ``step``/``zero_grad`` вызывается
        ``flush_accumulate``.
        """
        if self._grad is None:
            self._grad = torch.zeros(self.rows, self.width, dtype=torch.bfloat16)
        if grad_out.device.type == "cuda":
            self._accumulate_cuda_async(idx, grad_out)
            self._pending.append(idx)
            return
        g = grad_out.detach().to("cpu", torch.bfloat16).reshape(idx.numel(), self.width)
        self._grad.index_add_(0, idx, g)
        self._pending.append(idx)

    def zero_grad(self) -> None:
        """Сбросить весь накопленный градиент (в обучении не нужно: step
        обнуляет только затронутые строки)."""
        self.flush_accumulate()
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
        self.flush_accumulate()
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
        chunk = max(1, _STEP_CHUNK_ELEMS // self.width)
        for s in range(0, idx.numel(), chunk):
            r = idx[s:s + chunk]
            t_int = self._row_step.index_select(0, r) + 1
            t = t_int.float()
            bc1 = (1 - b1 ** t).unsqueeze(1)
            bc2 = (1 - b2 ** t).unsqueeze(1)
            # bias-коррекцию сворачиваем в скаляры на строку:
            # lr * (m/bc1) / (sqrt(v/bc2)+eps)
            #   = (lr*sqrt(bc2)/bc1) * m / (sqrt(v)+eps*sqrt(bc2)).
            # Это убирает два поэлементных деления по всему (rows, width).
            sqrt_bc2 = bc2.sqrt()
            step_scale = sqrt_bc2 * (lr / bc1)
            denom_add = sqrt_bc2 * eps

            g = self._grad.index_select(0, r).float()
            m = self._m.index_select(0, r).float()
            v = self._v.index_select(0, r).float()

            # сырые моменты сначала пишем в таблицу состояний (bf16),
            # а дальше портим их шагом уже in-place.
            # v стартует с нуля, поэтому первый шаг сам даёт v_hat = g^2.
            m.lerp_(g, 1 - b1)
            self._m.index_copy_(0, r, m.to(torch.bfloat16))
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            self._v.index_copy_(0, r, v.to(torch.bfloat16))

            m.mul_(step_scale)
            v.sqrt_().add_(denom_add)
            m.div_(v)

            p = self._p32.index_select(0, r).sub_(m)
            self._p32.index_copy_(0, r, p)
            self.table.index_copy_(0, r, p.to(torch.bfloat16))
            self._row_step.index_copy_(0, r, t_int)
            self._grad.index_fill_(0, r, 0.0)
        return int(idx.numel())

    # ---- чекпоинт ----
    def state_dict(self) -> dict:
        """В файл m/v кладём в int8 (по строке на масштаб) — 6.4 ГБ на 1.6B
        вместо 9.6 ГБ в bf16; в RAM они живут в bf16, точнее int8-лог-шкалы.
        Квантование делается только при сохранении (раз в 500 шагов)."""
        sd = {
            "arch": self.arch,
            "orders": list(self.orders),
            "head_dim": self.head_dim,
            "heads_per_order": self.heads_per_order,
            "head_bucket": self.head_bucket,
            "ple_layer_index": self.ple_layer_index,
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
        sd_arch = str(sd.get("arch", "ple")).lower()
        if sd_arch != "ple":
            raise RuntimeError(
                f"engram-таблица архитектуры {sd_arch!r}: поддерживается "
                f"только PLE (старый add-вариант удалён из кода)"
            )
        if (tuple(sd["orders"]) != self.orders
                or int(sd.get("heads_per_order", -1)) != self.heads_per_order
                or int(sd.get("head_dim", -1)) != self.head_dim
                or int(sd.get("head_bucket", -1)) != self.head_bucket):
            raise RuntimeError(
                "PLE-таблица не совпадает по форме: "
                f"чекпоинт {sd.get('orders')}/"
                f"{sd.get('heads_per_order')}/{sd.get('head_dim')}, "
                f"модель {self.orders}/{self.heads_per_order}/"
                f"{self.head_dim}"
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


class PLEPrefetcher:
    """Асинхронный CPU-префетч PLE на один поток с очередью из одного слота.

    Типичный цикл обучения:
        prefetch.submit(x_cpu_0)
        для каждого микробатча:
            prepared = prefetch.take()          # результат уже готов
            prefetch.submit(next_x_cpu)         # пока GPU делает forward/backward
            out = model(x, labels=y, ple_prepared=prepared)
        prefetch.close()

    ``take()`` ждёт только если CPU-поток ещё не закончил (например, первый
    микробатч); на остальных gather полностью скрыт за GPU.
    """

    def __init__(self, table: "EngramTable", device,
                 pin_memory: bool | None = None) -> None:
        self.table = table
        self.device = torch.device(device)
        self.pin_memory = (
            self.device.type == "cuda" if pin_memory is None
            else bool(pin_memory)
        )
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ple-prefetch"
        )
        self._future = None
        self._closed = False

    def submit(self, input_ids_cpu: Tensor) -> None:
        if self._closed:
            raise RuntimeError("PLEPrefetcher уже закрыт")
        if self._future is not None:
            raise RuntimeError("предыдущий PLE-префетч ещё не забран через take()")
        ids = input_ids_cpu.detach()
        self._future = self._executor.submit(
            self.table.prepare_cpu, ids, self.pin_memory
        )

    def take(self) -> PreparedPLE:
        if self._future is None:
            raise RuntimeError("PLE-префетч не запущен")
        fut = self._future
        self._future = None
        return fut.result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._future = None
        self._executor.shutdown(wait=True, cancel_futures=True)
