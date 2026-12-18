"""AdamW с int8-состояниями и bf16-весами без fp32 master-копии.

Состояния хранятся поблоково (block=2048) в int8 + fp32 absmax-масштаб на блок:

  * m — симметричное absmax-квантование (как 8-bit Adam у Dettmers и др.);
  * v — квантование в ЛОГАРИФМИЧЕСКОЙ шкале: v = exp(l), l ∈ [-~40, 0].
    Разброс v внутри слоя достигает 10 порядков, и обычное absmax-квантование
    зануляет до трети значений, из-за чего шаг Adam систематически завышается и
    обучение расходится. В log-шкале v>0 всегда, ошибка ~8% относительных.

Память: 1 байт/элемент на состояние + масштабы; всего ~2 байта/параметр
против 8 у AdamW. Обновление считается во fp32 чанками и сразу кванзуется
обратно; веса остаются в тренировочном dtype (bf16) — fp32 master не нужен:
разрешающая способность bf16 (≈0.4% от величины веса) много меньше lr-шага.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    triton = None
    tl = None
    libdevice = None
    _HAS_TRITON = False

BLOCK = 2048          # размер блока квантования (как в bitsandbytes)
# 16M элементов (~64 МиБ на fp32-буфер): меньше 219 чанков на 1.85B параметров
# вместо 546 при 4M. Градиент тоже читается/кастится чанками, без полной
# fp32-копии (для embedding это была лишняя ~400 МиБ на шаг).
CHUNK = 1 << 24
QMAX = 127.0
V_TINY = 1e-30        # пол v перед log()

if _HAS_TRITON:
    @triton.jit
    def _adam_int8_kernel(p_ptr, g_ptr, mq_ptr, ms_ptr, lq_ptr, ls_ptr,
                          b1, b2, step_scale, denom_add, decay,
                          FIRST: tl.constexpr, BLOCK: tl.constexpr):
        """Fused int8-AdamW для одного блока из BLOCK элементов.

        Повторяет математику _adam_int8 (включая log-шкалу v и absmax
        квантование), но без промежуточных fp32-тензоров в глобальной памяти.
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(g_ptr + offs).to(tl.float32)
        p = tl.load(p_ptr + offs).to(tl.float32)
        ms = tl.load(ms_ptr + pid)
        ls = tl.load(ls_ptr + pid)
        mq = tl.load(mq_ptr + offs).to(tl.float32)
        lq = tl.load(lq_ptr + offs).to(tl.float32)
        qmax = 127.0
        m = mq * (ms / qmax)
        m = m * b1 + g * (1.0 - b1)
        if FIRST:
            v = g * g * (1.0 - b2)
        else:
            l = tl.maximum(lq * (ls / qmax), -60.0)
            v = libdevice.exp(l) * b2 + g * g * (1.0 - b2)
        am = tl.max(tl.abs(m), axis=0)
        sm = tl.maximum(am, 1e-12)
        mq_new = libdevice.rint(m * (qmax / sm)).to(tl.int32)
        mq_new = tl.minimum(tl.maximum(mq_new, -127), 127).to(tl.int8)
        l_new = libdevice.log(tl.maximum(v, 1e-30))
        al = tl.max(tl.abs(l_new), axis=0)
        sl = tl.maximum(al, 1e-12)
        lq_new = libdevice.rint(l_new * (qmax / sl)).to(tl.int32)
        lq_new = tl.minimum(tl.maximum(lq_new, -127), 127).to(tl.int8)
        upd = (m * step_scale) / (libdevice.sqrt(v) + denom_add)
        p_new = p * decay - upd
        tl.store(p_ptr + offs, p_new.to(p_ptr.dtype.element_ty))
        tl.store(mq_ptr + offs, mq_new)
        tl.store(lq_ptr + offs, lq_new)
        tl.store(ms_ptr + pid, sm)
        tl.store(ls_ptr + pid, sl)


def _quantize_absmax(x: Tensor) -> tuple[Tensor, Tensor]:
    """x: (nb, BLOCK) fp32 -> int8 + absmax-масштаб (nb,)."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    q = (x * (QMAX / scale)).round_().clamp_(-QMAX, QMAX).to(torch.int8)
    return q, scale.squeeze(-1)


class Int8AdamW(Optimizer):
    """AdamW; opt-in режим exact=True хранит состояния во fp32 (для сверки)."""

    def __init__(self, params, lr: float, betas=(0.9, 0.95), eps: float = 1e-8,
                 weight_decay: float = 0.1, exact: bool = False):
        if lr <= 0:
            raise ValueError("lr должен быть > 0")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.exact = exact  # fp32-состояния (отладка/сверка), без экономии памяти

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                # dim<=1 (gains норм, биасы): |p|~1, а один ULP bf16 (~0.008)
                # много больше шага lr. Без fp32-мастера обновление каждый шаг
                # округляется обратно к тому же bf16-значению, и параметр
                # «замерзает» (наблюдали: все RMSNorm-гейны стояли на 1.0 весь
                # прогон). Держим fp32-мастер, в bf16-параметр копируем для forward.
                if p.dim() <= 1:
                    self._adam_master(p, self.state[p], beta1, beta2,
                                      lr, eps, wd)
                    continue
                st = self.state[p]
                if not st:
                    n = p.numel()
                    nb = (n + BLOCK - 1) // BLOCK
                    # step живёт в state: Optimizer.state_dict его сохраняет,
                    # поэтому bias-коррекция корректна после --resume
                    st.update(numel=n, n_blocks=nb, step=0)
                    if self.exact:
                        st["m_f"] = torch.zeros(n, dtype=torch.float32, device=p.device)
                        st["v_f"] = torch.zeros(n, dtype=torch.float32, device=p.device)
                    else:
                        st["m_q"] = torch.zeros(nb * BLOCK, dtype=torch.int8, device=p.device)
                        st["m_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                        # log-шкала v: начальное l соответствует v=0 -> берём 0,
                        # первое обновление перезапишет его корректно
                        st["l_q"] = torch.zeros(nb * BLOCK, dtype=torch.int8, device=p.device)
                        st["l_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                st["step"] += 1
                t = st["step"]
                bc1 = 1 - beta1**t
                bc2 = 1 - beta2**t
                if self.exact:
                    self._adam_exact(p, st, beta1, beta2, lr, eps, wd, bc1, bc2)
                elif (
                    _HAS_TRITON
                    and p.is_cuda
                    and st["numel"] % BLOCK == 0
                    and p.is_contiguous()
                    and p.grad.is_contiguous()
                ):
                    self._adam_int8_cuda(
                        p, st, beta1, beta2, lr, eps, wd, bc1, bc2, t
                    )
                else:
                    self._adam_int8(p, st, beta1, beta2, lr, eps, wd, bc1, bc2, t)
        return loss

    # ------------------------------------------------------------------
    @torch.no_grad()
    def load_state_dict(self, state_dict):
        """Восстанавливает int8/fp32-состояния без приведения к dtype параметра.

        Штатный Optimizer.load_state_dict приводит тензоры состояния к dtype
        параметра: m_q/l_q (int8) -> float32, m_s/l_s (fp32) -> bf16. Это
        раздувает память вчетверо и теряет точность масштабов. Поэтому после
        штатной загрузки возвращаем исходные тензоры из state_dict.
        """
        super().load_state_dict(state_dict)
        params = [p for group in self.param_groups for p in group["params"]]
        for idx, saved in state_dict.get("state", {}).items():
            p = params[int(idx)]
            st = self.state[p]
            for k, v in saved.items():
                st[k] = v.to(p.device) if torch.is_tensor(v) else v

    # ------------------------------------------------------------------
    @staticmethod
    def _adam_exact(p, st, b1, b2, lr, eps, wd, bc1, bc2) -> None:
        """Сверочный режим: fp32-состояния (ссылочная реализация)."""
        g = p.grad.detach().reshape(-1).float()
        st["m_f"].mul_(b1).add_(g, alpha=1 - b1)
        st["v_f"].mul_(b2).addcmul_(g, g, value=1 - b2)
        step = lr * (st["m_f"] / bc1) / ((st["v_f"] / bc2).sqrt() + eps)
        with torch.no_grad():
            p.mul_(1 - lr * wd)  # развязанный weight decay, как в AdamW
            p.add_((-step).view_as(p).to(p.dtype))

    @staticmethod
    def _adam_master(p, st, b1, b2, lr, eps, wd) -> None:
        """fp32-мастер для dim<=1: копит шаг в fp32, чтобы bf16 не округлял его в 0."""
        n = p.numel()
        if "p32" not in st:
            # старые чекпоинты хранили тут int8-состояние — без мастера оно
            # бесполезно, поэтому начинаем мастер с текущих весов.
            for k in ("m_q", "m_s", "l_q", "l_s"):
                st.pop(k, None)
            st["p32"] = p.detach().float().clone()
            st["m_f"] = torch.zeros(n, dtype=torch.float32, device=p.device)
            st["v_f"] = torch.zeros(n, dtype=torch.float32, device=p.device)
            st["numel"] = n
            st["step"] = 0
        st["step"] += 1
        t = st["step"]
        bc1 = 1 - b1**t
        bc2 = 1 - b2**t
        g = p.grad.detach().reshape(-1).float()
        m, v, mp = st["m_f"], st["v_f"], st["p32"]
        m.mul_(b1).add_(g, alpha=1 - b1)
        v.mul_(b2).addcmul_(g, g, value=1 - b2)
        step = lr * (m / bc1) / ((v / bc2).sqrt() + eps)
        if wd:
            mp.mul_(1 - lr * wd)
        mp.sub_(step)
        p.copy_(mp)  # bf16-копия для forward; fp32-мастер хранит разрешение

    @staticmethod
    def _adam_int8_cuda(p, st, b1, b2, lr, eps, wd, bc1, bc2, t) -> None:
        """Fused Triton-путь для CUDA-параметров, кратных BLOCK."""
        sqrt_bc2 = math.sqrt(bc2)
        step_scale = lr * sqrt_bc2 / bc1
        denom_add = eps * sqrt_bc2
        decay = 1 - lr * wd if wd else 1.0
        p_flat = p.detach().reshape(-1)
        g_flat = p.grad.detach().reshape(-1)
        _adam_int8_kernel[(st["n_blocks"],)](
            p_flat, g_flat, st["m_q"], st["m_s"], st["l_q"], st["l_s"],
            float(b1), float(b2), float(step_scale), float(denom_add),
            float(decay), FIRST=(t == 1), BLOCK=BLOCK, num_warps=8,
        )

    @staticmethod
    def _adam_int8(p, st, b1, b2, lr, eps, wd, bc1, bc2, t) -> None:
        n, nb = st["numel"], st["n_blocks"]
        p_flat = p.detach().reshape(-1)
        g_flat = p.grad.detach().reshape(-1)
        decay = 1 - lr * wd if wd else 1.0
        m_q, m_s, l_q, l_s = st["m_q"], st["m_s"], st["l_q"], st["l_s"]
        # bias-коррекция: lr * (m/bc1) / (sqrt(v/bc2)+eps)
        #               = (lr*sqrt(bc2)/bc1) * m / (sqrt(v)+eps*sqrt(bc2))
        sqrt_bc2 = math.sqrt(bc2)
        step_scale = lr * sqrt_bc2 / bc1
        denom_add = eps * sqrt_bc2
        rows = max(1, CHUNK // BLOCK)
        for s0 in range(0, nb, rows):
            s, e = s0, min(s0 + rows, nb)
            sl = slice(s * BLOCK, e * BLOCK)
            lo = s * BLOCK
            hi = min(e * BLOCK, n)
            cnt = hi - lo
            pad = (e - s) * BLOCK - cnt

            # fp32-градиент только на текущий чанк; последний добиваем нулями
            # до целых BLOCK-строк, как раньше делали для всего тензора
            g = g_flat[lo:hi].float()
            if pad:
                g = torch.cat((g, g.new_zeros(pad)))
            g = g.view(e - s, BLOCK)

            m = m_q[sl].float().view(e - s, BLOCK)
            m.mul_(m_s[s:e, None] / QMAX)
            m.mul_(b1).add_(g, alpha=1 - b1)
            if t == 1:
                # v начинается с 0; лог-кодирование не хранит нули,
                # поэтому первый шаг инициализируем v прямо из градиента
                v = g.square()
                v.mul_(1 - b2)
            else:
                v = l_q[sl].float().view(e - s, BLOCK)
                v.mul_(l_s[s:e, None] / QMAX).clamp_min_(-60.0).exp_()
                v.mul_(b2).addcmul_(g, g, value=1 - b2)

            # состояния квантуем из сырых m/v до того, как испортим их шагом
            mq_new, ms_new = _quantize_absmax(m)
            l_new = v.clamp_min(V_TINY).log()
            lq_new, ls_new = _quantize_absmax(l_new)

            m.mul_(step_scale)
            v.sqrt_().add_(denom_add)
            m.div_(v)

            # обновляем параметр сразу по чанку: без fp32-копии всего тензора
            chunk = p_flat[lo:hi].float().mul_(decay).sub_(
                m.reshape(-1)[:cnt]
            )
            p_flat[lo:hi] = chunk.to(p.dtype)

            m_q[sl] = mq_new.reshape(-1)
            m_s[s:e] = ms_new
            l_q[sl] = lq_new.reshape(-1)
            l_s[s:e] = ls_new


class EMA:
    """Экспоненциальное сглаживание весов. Держится в CPU RAM, dtype bf16."""

    def __init__(self, model: torch.nn.Module, decay: float, dtype=torch.bfloat16,
                 offload: bool = True):
        self.decay = decay
        self.dtype = dtype
        self.offload = offload
        self.shadow: dict[str, Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                t = p.detach().to(dtype)
                t = t.cpu() if offload else t
                # clone обязателен: .to(dtype).cpu() может вернуть сам тензор
                # (если он уже на CPU в нужном dtype), иначе тень алиасит веса.
                self.shadow[name] = t.clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            s = self.shadow[name]
            if self.offload:
                s.mul_(d).add_(p.detach().to(self.dtype).cpu(), alpha=1 - d)
            else:
                s.mul_(d).add_(p.detach().to(self.dtype), alpha=1 - d)

    def state_dict(self) -> dict:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict) -> None:
        # engram-проекции появились позже старых чекпоинтов: их теней в файле
        # может не быть. Оставляем свежую инициализацию и предупреждаем.
        missing = [k for k in self.shadow if k not in state]
        for k in self.shadow:
            if k in state:
                self.shadow[k].copy_(state[k].to(self.shadow[k].device, self.dtype))
        if missing:
            print(f"предупреждение: в EMA нет {len(missing)} теней "
                  f"({missing[:2]}...) — беру текущие веса модели")
