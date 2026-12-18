"""Адаптивный покомпонентный клип градиентов (AGC).

Глобальный ``clip_grad_norm_`` масштабирует ВСЕ градиенты по одному выбросу:
если один тензор/эксперт дал норму 600, остальные градиенты делятся на 600.
Здесь каждый тензор (а для MoE — каждый эксперт) ограничивается отдельно:

    ||g_i|| <= clip_factor * ||p_i||

как в NFNets (Brock et al., 2021). 1D-параметры (нормы, bias, A_log) не
трогаем: у них норма весов неинформативна. Для 3D-тензоров экспертов
``(E, ffn, hidden)`` клип считается по каждому эксперту отдельно, чтобы
выброс одного эксперта не давил градиенты остальных 111.

Нормы считаются в fp32 чанками: без полной fp32-копии тензора (на 16 ГБ
это важно — веса bf16, а лишняя fp32-копия embedding съела бы ~400 МиБ).
"""

from __future__ import annotations

import torch
from torch import Tensor

_NORM_CHUNK = 1 << 22   # 4M элементов на fp32-чанк (~16 МиБ)
_EXPERT_CHUNK = 8       # экспертов за раз (~12 МиБ fp32 на чанк)


def _fp32_work(x: Tensor) -> Tensor:
    """Новый fp32-буфер под in-place арифметику (не алиасит fp32-вход)."""
    chunk = x.float()
    # Для fp32-входа .float() возвращает view: без clone square_() испортил
    # бы сам градиент/вес.
    return chunk.clone() if chunk.dtype == x.dtype else chunk


def _sum_sq(x: Tensor) -> Tensor:
    """Сумма квадратов в fp32 чанками (без лишнего fp32-буфера под pow)."""
    v = x.detach().reshape(-1)
    acc = torch.zeros((), device=v.device, dtype=torch.float32)
    n = v.numel()
    for i in range(0, n, _NORM_CHUNK):
        chunk = _fp32_work(v[i:i + _NORM_CHUNK])
        acc = acc + chunk.square_().sum()
    return acc


def _sum_sq_rows(x: Tensor, rows: int) -> Tensor:
    """(rows, ...) -> (rows,) сумм квадратов, чанками по строкам."""
    v = x.detach().reshape(rows, -1)
    out = torch.empty(rows, device=v.device, dtype=torch.float32)
    for i in range(0, rows, _EXPERT_CHUNK):
        chunk = _fp32_work(v[i:i + _EXPERT_CHUNK])
        out[i:i + _EXPERT_CHUNK] = chunk.square_().sum(dim=1)
    return out


def _sum_sq_gate_up_rows(x: Tensor, rows: int) -> Tensor:
    """(rows, 2*ffn, hidden) -> (rows, 2): квадраты для gate/up по эксперту.

    gate_up объединяет два бывших параметра; чтобы AGC клипал их раздельно
    (как до объединения), нормы считаются для половин dim=1 независимо.
    """
    v = x.detach().reshape(rows, 2, -1)
    out = torch.empty((rows, 2), device=v.device, dtype=torch.float32)
    for i in range(0, rows, _EXPERT_CHUNK):
        chunk = v[i:i + _EXPERT_CHUNK]
        for h in range(2):
            part = _fp32_work(chunk[:, h, :])
            out[i:i + _EXPERT_CHUNK, h] = part.square_().sum(dim=1)
    return out


@torch.no_grad()
def adaptive_clip_grad_(named_parameters, clip_factor: float = 0.01,
                        eps: float = 1e-3, expert_dim0: int | None = None,
                        backstop: float = 0.0, top_k: int = 3) -> dict:
    """Клип по каждому тензору/эксперту. Возвращает статистику для лога.

    Args:
        named_parameters: итератор ``(name, Parameter)``.
        clip_factor: lambda из AGC; клип срабатывает при ``||g|| > lambda*||p||``.
        eps: защита от деления на ноль для тензоров с нулевой нормой.
        expert_dim0: размер измерения экспертов; если задан, 3D-градиенты с
            ``shape[0] == expert_dim0`` клипаются по каждому эксперту отдельно.
        backstop: если > 0, после AGC дополнительно глобально клипает суммарную
            норму до этого значения (страховка). 0 — выключено.
        top_k: сколько тензоров вернуть в ``top`` для диагностики спайков.

    Returns:
        dict с ``global_norm`` (до клипа), ``clipped_norm`` (после клипа, если
        что-то зажато), ``clipped`` (сколько тензоров/экспертов зажато),
        ``total``, ``max_ratio``, ``max_name``, ``top`` и ``backstop``.
    """
    params = list(named_parameters)
    total_sq: Tensor | None = None
    post_sq: Tensor | None = None
    clipped_t: Tensor | None = None
    total = 0
    # name, max ratio, grad_norm при max ratio, индекс эксперта (None для 2D)
    entries: list[tuple[str, Tensor, Tensor, Tensor | None]] = []

    for name, p in params:
        g = p.grad
        if g is None:
            continue
        total += 1

        # AGC не применяем к 1D (bias/norm/A_log): ||p|| там не показательна.
        if p.dim() < 2:
            gsq = _sum_sq(g)
            total_sq = gsq if total_sq is None else total_sq + gsq
            post_sq = gsq if post_sq is None else post_sq + gsq
            continue

        is_expert = (
            expert_dim0 is not None
            and g.dim() == 3
            and g.shape[0] == expert_dim0
        )
        is_gate_up = (
            name.endswith(".experts.gate_up")
            and g.dim() == 3
            and g.shape[1] % 2 == 0
        )
        if is_expert and is_gate_up:
            n_exp = g.shape[0]
            half = g.shape[1] // 2
            base = name[:-len("gate_up")]
            pn = _sum_sq_gate_up_rows(p, n_exp).sqrt()
            gn_sq = _sum_sq_gate_up_rows(g, n_exp)
            gn = gn_sq.sqrt()
            gsq = gn_sq.sum()
            ratio = gn / (pn + eps)
            scale = (clip_factor * pn / (gn + eps)).clamp(max=1.0)
            # Раздельные множители для gate и up, как у старых двух параметров.
            g.mul_(scale.repeat_interleave(half, dim=1).unsqueeze(-1))
            c = (scale < 1).sum()
            post_gsq = (gn * scale).square().sum()
            for h, suffix in ((0, "gate"), (1, "up")):
                r_h = ratio[:, h]
                idx_t = r_h.argmax(dim=0)
                g_max = gn[:, h].gather(
                    0, idx_t.unsqueeze(0)
                ).squeeze(0)
                entries.append((base + suffix, r_h[idx_t], g_max, idx_t))
        elif is_expert:
            n_exp = g.shape[0]
            pn = _sum_sq_rows(p, n_exp).sqrt()
            # один проход по градиенту: те же суммы по экспертам дают и
            # глобальную норму (раньше эксперты читались дважды)
            gn_sq = _sum_sq_rows(g, n_exp)
            gn = gn_sq.sqrt()
            gsq = gn_sq.sum()
            ratio = gn / (pn + eps)
            scale = (clip_factor * pn / (gn + eps)).clamp(max=1.0)
            g.mul_(scale.reshape(n_exp, *([1] * (g.dim() - 1))))
            c = (scale < 1).sum()
            # Норма после AGC аналитически: каждый эксперт умножен на свой
            # скаляр, поэтому повторный проход по всем градиентам не нужен.
            post_gsq = (gn * scale).square().sum()
            # Без .item() на каждом эксперте: индексы/максимумы остаются на
            # GPU, а на CPU переносим один раз в конце шага.
            r_max, idx_t = ratio.max(dim=0)
            g_max = gn.gather(0, idx_t.unsqueeze(0)).squeeze(0)
            entries.append((name, r_max, g_max, idx_t))
        elif is_gate_up:
            # agc_per_expert=False: два бывших тензора gate/up целиком.
            n_exp = g.shape[0]
            half = g.shape[1] // 2
            base = name[:-len("gate_up")]
            pn_sq = _sum_sq_gate_up_rows(p, n_exp).sum(dim=0)
            gn_sq = _sum_sq_gate_up_rows(g, n_exp).sum(dim=0)
            pn, gn = pn_sq.sqrt(), gn_sq.sqrt()
            gsq = gn_sq.sum()
            ratio = gn / (pn + eps)
            scale = (clip_factor * pn / (gn + eps)).clamp(max=1.0)
            g.mul_(scale.repeat_interleave(half).view(1, -1, 1))
            c = (scale < 1).sum()
            post_gsq = (gn * scale).square().sum()
            for h, suffix in ((0, "gate"), (1, "up")):
                entries.append((base + suffix, ratio[h], gn[h], None))
        else:
            gsq = _sum_sq(g)
            pn = _sum_sq(p).sqrt()
            gn = gsq.sqrt()
            ratio = gn / (pn + eps)
            scale = (clip_factor * pn / (gn + eps)).clamp(max=1.0)
            g.mul_(scale)
            c = (scale < 1).to(torch.int64)
            post_gsq = gsq * scale * scale
            entries.append((name, ratio, gn, None))

        total_sq = gsq if total_sq is None else total_sq + gsq
        post_sq = post_gsq if post_sq is None else post_sq + post_gsq
        clipped_t = c if clipped_t is None else clipped_t + c

    # Один D2H на все скаляры шага (gnorm, clipped, post_norm).
    if total_sq is None:
        gnorm, clipped, post_norm = 0.0, 0, 0.0
    else:
        clipped_f = (
            clipped_t.to(torch.float32) if clipped_t is not None
            else total_sq.new_zeros(())
        )
        post_sq = post_sq if post_sq is not None else total_sq.new_zeros(())
        vals = torch.stack((total_sq.sqrt(), clipped_f,
                            post_sq.sqrt())).cpu().tolist()
        gnorm, clipped_f, post_norm = vals[0], vals[1], vals[2]
        clipped = int(clipped_f)

    top: list[tuple[str, float, float]] = []
    max_ratio = 0.0
    max_name = ""
    if entries:
        r = torch.stack([e[1].float() for e in entries])
        gn_s = torch.stack([e[2].float() for e in entries])
        idx_s = torch.stack([
            e[3] if e[3] is not None
            else torch.zeros((), dtype=torch.int64, device=r.device)
            for e in entries
        ])
        # Один перенос статистики на CPU (было по .item() на эксперта/тензор).
        r_cpu, gn_cpu, idx_cpu = r.cpu(), gn_s.cpu(), idx_s.cpu()
        max_i = int(r_cpu.argmax())
        max_ratio = float(r_cpu[max_i])
        max_name = entries[max_i][0]
        if entries[max_i][3] is not None:
            max_name = f"{max_name}[{int(idx_cpu[max_i])}]"
        k = min(top_k, len(entries))
        top_vals, top_idxs = torch.topk(r_cpu, k)
        for j in range(k):
            i = int(top_idxs[j])
            nm = entries[i][0]
            if entries[i][3] is not None:
                nm = f"{nm}[{int(idx_cpu[i])}]"
            top.append((nm, float(top_vals[j]), float(gn_cpu[i])))

    backstop_scale = 0.0
    clipped_norm = 0.0
    # Норма после AGC уже посчитана в основном проходе.
    if clipped or (backstop and backstop > 0):
        # Страховка: AGC ограничивает каждый тензор относительно ||p||, но
        # при выбросе в одном слое суммарная норма может остаться огромной
        # (наблюдали 115 против обычных 0.5). Абсолютный предел на суммарную
        # норму не даёт такому шагу уронить модель.
        if backstop and backstop > 0 and post_norm > backstop:
            backstop_scale = backstop / (post_norm + 1e-12)
            for _, p in params:
                if p.grad is not None:
                    p.grad.mul_(backstop_scale)
            post_norm = backstop
        clipped_norm = post_norm

    return {
        "global_norm": gnorm,
        "clipped_norm": clipped_norm,
        "clipped": clipped,
        "total": total,
        "max_ratio": max_ratio,
        "max_name": max_name,
        "top": top,
        "backstop": backstop_scale,
    }
