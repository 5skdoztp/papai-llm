"""Модель: гибридная Qwen3-Next-подобная архитектура с ultra-sparse MoE.

Слои чередуются: Gated DeltaNet (линейное внимание) + раз в linear_layers_ratio —
полноценное GQA-внимание с гейтом выхода. После внимания — MoE-блок.
Сверху — опциональный MTP-слой (multi-token prediction), используется только
на тренировке; по умолчанию выключен (`num_mtp_layers=0`). `attention_scaling`
задаёт множитель к стандартному масштабу `1/sqrt(head_dim)`, а при
`mask_documents=True` внимание, Gated DeltaNet и свёртки PLE не смешивают
токены разных документов через `</s>`.

Все размеры задаются ModelConfig; точное число параметров сверяется
тестом tests/test_param_count.py (сборка на meta-устройстве).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .engram import EngramTable, ple_head_vocab_sizes
from .fused_ce import fused_linear_cross_entropy
from .fused_conv import fused_causal_conv_silu
from .gated_delta import chunk_gated_delta


class InferenceCache:
    """Состояние инкрементального форварда (KV + DeltaNet + PLE-свёртки).

    Кэш рассчитан на генерацию/инференс (batch-строки обрабатываются
    независимо). ``capacity`` — максимальная длина окна (обычно max_context):
    KV-буферы преаллоцируются, чтобы не перевыделять и не копировать весь
    префикс на каждый токен. При ``mask_documents=True`` KV хранит только
    текущий документ каждого элемента батча; на границе документа он
    перезаписывается с нуля.
    """

    def __init__(self, cfg: ModelConfig, capacity: int,
                 batch_size: int = 1):
        self.cfg = cfg
        self.capacity = max(1, int(capacity))
        self.batch_size = int(batch_size)
        self.window_length = 0      # токенов в текущем окне (позиции 0..L-1)
        self.has_tokens = False
        # doc_id последнего обработанного токена и число EOS до него;
        # храним Python-списками (B) — это нужно только для границ документов.
        self.last_doc_id = [0] * self.batch_size
        self.eos_counts = [0] * self.batch_size
        self.step_continues = [False] * self.batch_size
        self.ple_ctx: Tensor | None = None
        # по одному слоту на слой модели (индексация layer_id)
        self.kv: list[dict | None] = [None] * cfg.num_hidden_layers
        self.delta: list[dict | None] = [None] * cfg.num_hidden_layers
        self.ple_conv: list[dict | None] = [None] * cfg.num_hidden_layers

    def _ensure_kv_slot(self, layer_id: int, batch: int, nkv: int, hd: int,
                        device: torch.device, dtype: torch.dtype,
                        need_len: int) -> dict:
        slot = self.kv[layer_id]
        need_cap = max(need_len, self.capacity)
        ok = (
            slot is not None
            and slot["k"].shape[0] == batch
            and slot["k"].shape[1] == nkv
            and slot["k"].shape[3] == hd
            and slot["k"].dtype == dtype
            and slot["k"].device == device
            and slot["k"].shape[2] >= need_cap
        )
        if ok:
            return slot
        old = slot
        old_cap = 0 if old is None else old["k"].shape[2]
        new_cap = max(need_cap, old_cap * 2 if old_cap else need_cap)
        k_buf = torch.empty(batch, nkv, new_cap, hd,
                            device=device, dtype=dtype)
        v_buf = torch.empty(batch, nkv, new_cap, hd,
                            device=device, dtype=dtype)
        lengths = [0] * batch
        if (old is not None and old["k"].shape[0] == batch
                and old["k"].shape[1] == nkv
                and old["k"].shape[3] == hd
                and old["k"].dtype == dtype
                and old["k"].device == device):
            lengths = list(old["lengths"])
            for b in range(batch):
                n = min(lengths[b], new_cap)
                if n > 0:
                    k_buf[b, :, :n] = old["k"][b, :, :n]
                    v_buf[b, :, :n] = old["v"][b, :, :n]
                lengths[b] = n
        slot = {"k": k_buf, "v": v_buf, "lengths": lengths}
        self.kv[layer_id] = slot
        return slot


def _cached_conv_doc_ids(doc_ids: Tensor, cache: InferenceCache,
                         batch: int, pad: int) -> Tensor:
    """doc_id для префикса истории свёртки (длина pad) + doc_ids чанка."""
    if cache.has_tokens:
        hist = torch.tensor(cache.last_doc_id, device=doc_ids.device,
                            dtype=doc_ids.dtype).unsqueeze(1)
    else:
        hist = doc_ids[:, :1]
    return torch.cat((hist.expand(batch, pad), doc_ids), dim=1)


def _is_engram_param(name: str) -> bool:
    """Параметры PLE: их тренирует engram_opt, а не основной Adam.

    ``engram_proj`` — ключи старого add-варианта: их игнорируем, чтобы
    можно было загрузить старый чекпоинт и продолжить уже с PLE.
    """
    return (
        "engram_proj" in name
        or ".ple." in name
        or name.startswith("ple.")
    )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # F.rms_norm считает во fp32 внутри ядра и не материализует fp32-копию
        # входа (старый x.float() сохранял в графе ~2 fp32-тензора на норму:
        # при seq 16384 это ~100 МиБ каждый, и MoE-рекомпиляция упиралась в 16 ГиБ).
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class Rotary(nn.Module):
    def __init__(self, head_dim: int, theta: float, max_pos: int):
        super().__init__()
        inv = theta ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        self.register_buffer("inv_freq", inv, persistent=False)
        self.max_pos = max_pos
        self._cache: tuple[Tensor, Tensor] | None = None

    def _build_cache(self, n: int, device: torch.device) -> None:
        t = torch.arange(n, device=device).float()
        f = t[:, None] * self.inv_freq.to(device)[None]
        emb = torch.cat((f, f), dim=-1)
        self._cache = (emb.cos(), emb.sin())
        # запоминаем фактический размер: конфиг может отставать от seq_len
        self.max_pos = n

    def forward(self, positions: Tensor,
                position_limit: int | None = None) -> tuple[Tensor, Tensor]:
        # Кэш растёт по требованию: если позиции вышли за max_pos (например,
        # seq_len подняли выше max_position_embeddings), достраиваем его,
        # иначе cos[positions] даёт out-of-bounds и CUDA device-side assert.
        # Если вызывающий знает верхнюю границу (позиции 0..T-1), передаёт
        # position_limit=T и мы не делаем синхронизирующий positions.max().
        if position_limit is not None:
            need = max(1, int(position_limit))
        else:
            need = int(positions.max()) + 1 if positions.numel() else 1
        if (
            self._cache is None
            or self._cache[0].device != positions.device
            or need > self.max_pos
        ):
            self._build_cache(max(need, self.max_pos), positions.device)
        cos, sin = self._cache
        return cos[positions], sin[positions]


def rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: (B,H,T,D), cos/sin: (B,T,D)
    # cos/sin кэшируются в fp32; без приведения к dtype x результат становится
    # fp32, и SDPA падает на несовпадении dtype q/k и v вне autocast
    cos = cos.unsqueeze(1).to(x.dtype)
    sin = sin.unsqueeze(1).to(x.dtype)
    return x * cos + rotate_half(x) * sin


def doc_segments_from_ids(doc_ids: Tensor) -> list[list[tuple[int, int]]]:
    """Непрерывные отрезки [start, end) одного документа для каждой строки.

    ``doc_ids[b, t]`` — номер документа токена t (не убывает). </s> относится
    к заканчивающемуся документу, следующий за ним токен открывает новый.
    """
    B, T = doc_ids.shape
    changes = doc_ids[:, 1:] != doc_ids[:, :-1]
    out: list[list[tuple[int, int]]] = []
    for b in range(B):
        starts = [0] + (changes[b].nonzero(as_tuple=False).flatten() + 1).tolist()
        ends = starts[1:] + [T]
        out.append(list(zip(starts, ends)))
    return out


def doc_conv1d(x: Tensor, weight: Tensor, doc_ids: Tensor,
               dilation: int = 1, segments=None) -> Tensor:
    """Causal depthwise conv1d без смешивания документов.

    x: (B, C, T), weight: (C, 1, K) (как nn.Conv1d с groups=C, без bias),
    doc_ids: (B, T). Эквивалентно обычной causal-свёртке, но на границе
    документа «прошлое» обнуляется вместо чтения предыдущего документа.

    Быстрый путь: полная свёртка одним вызовом F.conv1d, затем пересчёт
    только первых (K-1)*dilation позиций каждого документа, кроме первого
    в строке (там нулевой pad уже корректен). Таких позиций мало
    (~pad на документ), поэтому коррекция почти бесплатна.
    """
    B, C, T = x.shape
    K = weight.shape[-1]
    pad = (K - 1) * dilation
    out = F.conv1d(F.pad(x, (pad, 0)), weight, None,
                   dilation=dilation, groups=C)
    if pad == 0 or T == 0:
        return out
    if segments is None:
        segments = doc_segments_from_ids(doc_ids)
    w = weight[:, 0, :].to(x.dtype)  # (C, K)
    for b, segs in enumerate(segments):
        idx_list: list[int] = []
        starts_list: list[int] = []
        for s, e in segs:
            if s == 0:
                continue
            end = min(s + pad, e)
            if end > s:
                idx_list.extend(range(s, end))
                starts_list.extend([s] * (end - s))
        if not idx_list:
            continue
        idx = torch.tensor(idx_list, device=x.device)
        doc_start = torch.tensor(starts_list, device=x.device)
        corr = None
        for k in range(K):
            # лаг (K-1-k)*dilation назад, как в F.conv1d с left-pad
            d = (K - 1 - k) * dilation
            src = idx - d
            ok = src >= doc_start
            src = src.clamp_min(0)
            term = x[b, :, src] * ok.to(x.dtype)[None, :]
            contrib = w[:, k][:, None] * term
            corr = contrib if corr is None else corr + contrib
        out[b, :, idx] = corr
    return out


class GatedAttention(nn.Module):
    """GQA с QK-нормированием и гейтом выхода (как в Qwen3-Next)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.nh = cfg.num_attention_heads
        self.nkv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.q_dim = cfg.q_dim
        self.kv_dim = cfg.kv_dim
        gate = 2 if cfg.use_attention_output_gate else 1
        self.q_proj = nn.Linear(cfg.hidden_size, gate * self.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.hd, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.hd, cfg.rms_norm_eps)
        self.rope = Rotary(self.hd, cfg.rope_theta, cfg.max_position_embeddings)
        self.repeats = self.nh // self.nkv
        # attention_scaling — множитель к стандартному 1/sqrt(head_dim).
        # Передавать его в SDPA напрямую нельзя: scale=1.0 отключает
        # нормировку и делает логиты внимания в sqrt(head_dim) раз больше.
        self.attn_scale = cfg.attention_scaling * self.hd ** -0.5

    def forward(self, x: Tensor, positions: Tensor, doc_ctx=None,
                position_limit: int | None = None, cache=None,
                layer_id: int | None = None) -> Tensor:
        B, T, _ = x.shape
        gate = 2 if self.cfg.use_attention_output_gate else 1
        qkv = self.q_proj(x)
        q = qkv[..., : self.q_dim].view(B, T, self.nh, self.hd).transpose(1, 2)
        gate_g = None
        if gate == 2:
            gate_g = qkv[..., self.q_dim :].view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        cos, sin = self.rope(positions, position_limit)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is None:
            # GQA без repeat_interleave: SDPA с enable_gqa читает K/V с nkv
            # головами напрямую, не материализуя repeats копий на 12 голов.
            # На CPU оставляем прежний путь (repeat_interleave): выигрыш
            # актуален для CUDA, а CPU-ветка SDPA иначе меняет округления.
            use_gqa = self.repeats > 1 and x.is_cuda
            if self.repeats > 1 and not use_gqa:
                k = k.repeat_interleave(self.repeats, dim=1)
                v = v.repeat_interleave(self.repeats, dim=1)
            enable_gqa = use_gqa
            if doc_ctx is None:
                o = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, scale=self.attn_scale,
                    enable_gqa=enable_gqa,
                )
            else:
                # Внимание по каждому документу отдельно: упакованное окно
                # содержит несколько документов через </s>, и без границ
                # softmax размазывался бы на чужие документы (а при коротких
                # документах — большей частью на них). Нарезка на отрезки
                # документов также убирает лишние вычисления по квадрату окна.
                segments = doc_ctx[1]
                rows = []
                for b, segs in enumerate(segments):
                    rows.append(torch.cat([
                        F.scaled_dot_product_attention(
                            q[b:b + 1, :, s:e], k[b:b + 1, :, s:e],
                            v[b:b + 1, :, s:e],
                            is_causal=True, scale=self.attn_scale,
                            enable_gqa=enable_gqa,
                        )
                        for (s, e) in segs
                    ], dim=2))
                o = rows[0] if B == 1 else torch.cat(rows, dim=0)
        else:
            if layer_id is None:
                raise ValueError("layer_id обязателен при cache")
            # Преаллоцированные KV-буферы: дописываем только новые K/V
            # (без пересборки/копирования всего префикса). При повторном
            # документе внутри чанка слот с offset=0 перезаписывается, поэтому
            # в кэше остаётся только текущий документ.
            old = cache.kv[layer_id]
            prev_lens = (
                old["lengths"] if old is not None
                and old["k"].shape[0] == B
                and old["k"].shape[1] == self.nkv
                else [0] * B
            )
            slot = cache._ensure_kv_slot(
                layer_id, B, self.nkv, self.hd, x.device, k.dtype,
                max(prev_lens) + T,
            )
            segments = doc_ctx[1] if doc_ctx is not None else [[(0, T)]] * B
            enable_gqa = self.repeats > 1
            o_rows: list[Tensor] = []
            for b in range(B):
                rows_b: list[Tensor] = []
                cur_len = 0
                for si, (s, e) in enumerate(segments[b]):
                    L = e - s
                    if si == 0 and cache.step_continues[b]:
                        hist_len = slot["lengths"][b]
                        end = hist_len + L
                        slot["k"][b, :, hist_len:end, :] = k[b, :, s:e, :].detach()
                        slot["v"][b, :, hist_len:end, :] = v[b, :, s:e, :].detach()
                    else:
                        hist_len = 0
                        end = L
                        slot["k"][b, :, :L, :] = k[b, :, s:e, :].detach()
                        slot["v"][b, :, :L, :] = v[b, :, s:e, :].detach()
                    cur_len = end
                    q_seg = q[b:b + 1, :, s:e, :]
                    k_all = slot["k"][b:b + 1, :, :end, :]
                    v_all = slot["v"][b:b + 1, :, :end, :]
                    if L == 1:
                        # Единственный query в конце окна видит все ключи.
                        o_seg = F.scaled_dot_product_attention(
                            q_seg, k_all, v_all, is_causal=False,
                            scale=self.attn_scale, enable_gqa=enable_gqa,
                        )
                    elif hist_len == 0:
                        o_seg = F.scaled_dot_product_attention(
                            q_seg, k_all, v_all, is_causal=True,
                            scale=self.attn_scale, enable_gqa=enable_gqa,
                        )
                    else:
                        qpos = torch.arange(hist_len, hist_len + L,
                                            device=x.device)
                        kpos = torch.arange(end, device=x.device)
                        mask = kpos.unsqueeze(0) <= qpos.unsqueeze(1)
                        o_seg = F.scaled_dot_product_attention(
                            q_seg, k_all, v_all, attn_mask=mask,
                            scale=self.attn_scale, enable_gqa=enable_gqa,
                        )
                    rows_b.append(o_seg)
                o_rows.append(rows_b[0] if len(rows_b) == 1
                              else torch.cat(rows_b, dim=2))
                slot["lengths"][b] = cur_len
            o = o_rows[0] if B == 1 else torch.cat(o_rows, dim=0)

        o = o.transpose(1, 2).reshape(B, T, self.q_dim)
        if gate_g is not None:
            o = o * torch.sigmoid(gate_g.transpose(1, 2).reshape(B, T, self.q_dim))
        return self.o_proj(o)


class GatedDeltaNet(nn.Module):
    """Линейное внимание: Gated DeltaNet (delta-правило + экспоненциальный decay)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.nh = cfg.num_attention_heads      # число q/k-голов
        self.nv = cfg.num_linear_value_heads   # число v-голов
        self.hd = cfg.head_dim
        self.vd = cfg.linear_value_head_dim
        self.q_dim, self.v_dim = cfg.q_dim, cfg.v_dim
        q, v = self.q_dim, self.v_dim
        self.in_proj = nn.Linear(cfg.hidden_size, 2 * q + 2 * v, bias=False)
        self.dt_proj = nn.Linear(cfg.hidden_size, self.nv, bias=True)
        self.b_proj = nn.Linear(cfg.hidden_size, self.nv, bias=True)
        self.conv = nn.Conv1d(
            2 * q + v, 2 * q + v,
            kernel_size=cfg.linear_conv_kernel,
            groups=2 * q + v, bias=False,
        )
        self.A_log = nn.Parameter(torch.zeros(self.nv))
        self.g_norm = RMSNorm(self.vd, cfg.rms_norm_eps)  # общая норма по v-головам
        self.o_proj = nn.Linear(v, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor, doc_ctx=None, cache=None,
                layer_id: int | None = None) -> Tensor:
        B, T, _ = x.shape
        proj = self.in_proj(x)
        q, k, v, z = (
            proj[..., : self.q_dim],
            proj[..., self.q_dim : 2 * self.q_dim],
            proj[..., 2 * self.q_dim : 2 * self.q_dim + self.v_dim],
            proj[..., 2 * self.q_dim + self.v_dim :],
        )
        # depthwise causal conv1d по q,k,v (без смешивания документов)
        raw_btc = torch.cat((q, k, v), dim=-1)  # (B, T, C)
        if cache is None:
            doc_ids = None if doc_ctx is None else doc_ctx[0]
            seq = fused_causal_conv_silu(
                raw_btc, self.conv.weight, doc_ids=doc_ids, dilation=1
            )
        else:
            raw_seq = raw_btc.transpose(1, 2)  # (B, C, T)
            if layer_id is None:
                raise ValueError("layer_id обязателен при cache")
            slot = cache.delta[layer_id]
            if slot is None:
                slot = {"state": None, "conv_hist": None}
                cache.delta[layer_id] = slot
            pad = self.cfg.linear_conv_kernel - 1
            if pad == 0:
                if doc_ctx is None:
                    seq = F.silu(self.conv(raw_seq))
                else:
                    seq = F.silu(doc_conv1d(
                        raw_seq, self.conv.weight, doc_ctx[0],
                        dilation=1, segments=doc_ctx[1]))
            else:
                hist = slot["conv_hist"]
                if (hist is None or hist.shape[0] != B
                        or hist.shape[1] != raw_seq.shape[1]
                        or hist.device != raw_seq.device
                        or hist.dtype != raw_seq.dtype):
                    hist = torch.zeros(B, raw_seq.shape[1], pad,
                                       device=raw_seq.device, dtype=raw_seq.dtype)
                combined = torch.cat((hist, raw_seq), dim=2)
                if doc_ctx is None:
                    conv_out = F.conv1d(combined, self.conv.weight, None,
                                        groups=raw_seq.shape[1])
                    new_hist = combined[:, :, -pad:].detach()
                else:
                    doc_ids = doc_ctx[0]
                    cdoc = _cached_conv_doc_ids(doc_ids, cache, B, pad)
                    conv_out = doc_conv1d(combined, self.conv.weight, cdoc,
                                          dilation=1)[:, :, pad:]
                    last_doc = doc_ids[:, -1:]
                    mask = (cdoc == last_doc).to(combined.dtype)
                    new_hist = (
                        combined[:, :, -pad:]
                        * mask[:, -pad:].unsqueeze(1)
                    ).detach()
                seq = F.silu(conv_out)
                slot["conv_hist"] = new_hist
            seq = seq.transpose(1, 2)
        q, k, v = seq.split((self.q_dim, self.q_dim, self.v_dim), dim=-1)

        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nv, self.vd).transpose(1, 2)
        dt = F.softplus(self.dt_proj(x))                          # (B,T,nv)
        a = -self.A_log.float().exp()                             # (nv,)
        alpha_log = (dt.float() * a[None, None]).transpose(1, 2)  # (B,nv,T)
        beta = torch.sigmoid(self.b_proj(x).float()).transpose(1, 2)  # (B,nv,T)

        if doc_ctx is not None:
            # Сброс рекуррентного состояния на границе документа: на первом
            # токене нового документа alpha = exp(-60) ~ 1e-26 (в fp32 это
            # ноль), состояние предыдущего документа не переносится. Именно
            # конечное большое отрицательное значение, а не -inf: cumsum в
            # log-пространстве ядра с -inf дал бы NaN в градиентах.
            doc_ids = doc_ctx[0]
            starts = torch.ones_like(doc_ids, dtype=torch.bool)
            starts[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
            if cache is not None:
                # t=0 нового чанка продолжает документ, если предыдущий
                # токен не был EOS (иначе это начало нового документа).
                cont = torch.tensor(cache.step_continues, device=doc_ids.device,
                                    dtype=torch.bool)
                starts[:, 0] = ~cont
            alpha_log = torch.where(
                starts.unsqueeze(1), torch.full_like(alpha_log, -60.0),
                alpha_log,
            )
        if cache is None:
            o = chunk_gated_delta(
                q, k, v, alpha_log, beta,
                chunk=self.cfg.linear_chunk_size,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            o, final_state = chunk_gated_delta(
                q, k, v, alpha_log, beta,
                chunk=self.cfg.linear_chunk_size,
                initial_state=slot["state"],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            slot["state"] = (
                None if final_state is None else final_state.detach()
            )
        o = o.transpose(1, 2).reshape(B, T, self.nv, self.vd)
        o = self.g_norm(o) * torch.sigmoid(z.reshape(B, T, self.nv, self.vd))
        return self.o_proj(o.reshape(B, T, self.v_dim))


class Expert(nn.Module):
    def __init__(self, hidden: int, ffn: int):
        super().__init__()
        self.gate = nn.Linear(hidden, ffn, bias=False)
        self.up = nn.Linear(hidden, ffn, bias=False)
        self.down = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Experts(nn.Module):
    """Все маршрутизируемые эксперты как один набор 3D-тензоров.

    gate и up хранятся одним параметром (E, 2*ffn, hidden): так их можно
    посчитать одним grouped_mm, который читает x_sorted один раз вместо двух.
    Колонки 0..ffn-1 — gate, ffn..2*ffn-1 — up.
    """

    def __init__(self, n: int, hidden: int, ffn: int):
        super().__init__()
        d = 1.0 / math.sqrt(hidden)
        self.gate_up = nn.Parameter(torch.empty(n, 2 * ffn, hidden))
        self.down = nn.Parameter(torch.empty(n, hidden, ffn))
        # Инициализируем в прежнем порядке (сначала все gate, потом все up):
        # так свежая модель совпадает со старой до бита, включая RNG-поток.
        half = torch.empty(n, ffn, hidden, device=self.gate_up.device,
                           dtype=self.gate_up.dtype)
        with torch.no_grad():
            for sl in (slice(0, ffn), slice(ffn, 2 * ffn)):
                nn.init.normal_(half, std=d)
                self.gate_up[:, sl].copy_(half)
            nn.init.normal_(self.down, std=d)

    def forward(self, x: Tensor) -> Tensor:  # x: (E, C, H) -> (E, C, H)
        gu = x @ self.gate_up.transpose(1, 2)
        gate, up = gu.chunk(2, dim=-1)
        h = F.silu(gate) * up
        return h @ self.down.transpose(1, 2)


def upgrade_legacy_gate_up_state_dict(state_dict):
    """Совместимость чекпоинтов: старые отдельные experts.gate/up -> gate_up.

    Возвращает (state_dict, changed). Новые чекпоинты уже содержат gate_up и
    проходят без копирования. Старые ключи объединяются по dim=1 точно так же,
    как их видит новый Experts (сначала gate, потом up на каждого эксперта).
    """
    if not any(k.endswith(".experts.gate") for k in state_dict):
        return state_dict, False
    out = dict(state_dict)
    changed = False
    for key in list(state_dict.keys()):
        if not key.endswith(".experts.gate"):
            continue
        prefix = key[: -len("gate")]
        up_key = prefix + "up"
        new_key = prefix + "gate_up"
        if up_key in state_dict and new_key not in state_dict:
            out[new_key] = torch.cat(
                (state_dict[key], state_dict[up_key]), dim=1
            )
            del out[key]
            del out[up_key]
            changed = True
    return out, changed


def _valid_grouped_mm_stride(mat: Tensor) -> bool:
    """Строки/матрицы выровнены под 16-байтовые TMA-требования _grouped_mm."""
    end = mat.dim() - 1
    align = 16 // mat.element_size()
    s, sz = mat.stride(), mat.shape
    if s[end - 1] == 1 and s[end] >= max(1, sz[end - 1]):
        return s[end] % align == 0
    if s[end] == 1 and s[end - 1] >= max(1, sz[end]):
        return s[end - 1] % align == 0
    return False


def _can_use_grouped_mm(x: Tensor, weight: Tensor, offs: Tensor) -> bool:
    """Можно ли позвать torch._grouped_mm на (M,K) x (E,K,N) с offs int32."""
    if not hasattr(torch, "_grouped_mm"):
        return False
    if x.dim() != 2 or weight.dim() != 3 or offs.dim() != 1:
        return False
    if offs.dtype != torch.int32 or not offs.is_contiguous():
        return False
    if x.device != weight.device or x.device != offs.device:
        return False
    if x.device.type not in ("cpu", "cuda"):
        return False
    if x.dtype != weight.dtype or x.size(1) != weight.size(1):
        return False
    if offs.size(0) != weight.size(0) or x.numel() == 0:
        return False
    if x.device.type == "cuda":
        # CUDA-кернел _grouped_mm в torch 2.9 рассчитан на bf16 и SM80+.
        if x.dtype != torch.bfloat16:
            return False
        if torch.cuda.get_device_capability(x.device)[0] < 8:
            return False
    elif x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if x.data_ptr() % 16 != 0 or weight.data_ptr() % 16 != 0:
        return False
    return _valid_grouped_mm_stride(x) and _valid_grouped_mm_stride(weight)


def _grouped_mm_fallback(x: Tensor, weight: Tensor, offs: Tensor) -> Tensor:
    """Запасной путь без padding: матмул по каждому непустому эксперту."""
    M, N = x.shape[0], weight.shape[2]
    if M == 0:
        return x.new_empty((0, N))
    outs: list[Tensor] = []
    start = 0
    # Единственная синхронизация с GPU в fallback (в горячем пути её нет).
    for e, end in enumerate(offs.tolist()):
        if end > start:
            outs.append(x[start:end] @ weight[e])
        start = end
    if not outs:
        return x.new_empty((0, N))
    if len(outs) == 1:
        return outs[0]
    return torch.cat(outs, dim=0)


def _grouped_mm(x: Tensor, weight: Tensor, offs: Tensor) -> Tensor:
    """(M,K) x (E,K,N) по группам из offs (кумулятивные концы, int32)."""
    if x.dtype != weight.dtype:
        x = x.to(weight.dtype)
    if _can_use_grouped_mm(x, weight, offs):
        return torch._grouped_mm(x, weight, offs=offs)
    return _grouped_mm_fallback(x, weight, offs)


class MoEBlock(nn.Module):
    """Sigmoid-роутер с loss-free балансировкой (bias-коррекция) + общий эксперт.

    Топ-k экспертов считаются одним torch._grouped_mm по отсортированным
    токенам (offs — кумулятивные счётчики экспертов): без padded-буферов и
    переплаты по памяти/вычислениям; при неподдерживаемом dtype/устройстве
    используется цикл по непустым экспертам.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.router = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(cfg.num_experts), persistent=True)
        self.experts = Experts(
            cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        )
        self.shared = nn.ModuleList(
            Expert(cfg.hidden_size, cfg.shared_intermediate_size)
            for _ in range(cfg.num_shared_experts)
        )

    @torch.no_grad()
    def update_balance(self, load: Tensor) -> None:
        """Контроллер разгрузки DeepSeek-V3: сдвиг bias к недозагруженным экспертам."""
        r = self.cfg.balance_update_rate
        # bias живёт в пространстве логитов (см. forward): зазор между 8-м и
        # 9-м экспертом ~0.1..1, поэтому шаг 0.05 переранжирует за десятки
        # шагов, но не «дребезжит». Считаем в fp32: 0.05 в bf16 при |b|~1
        # частично теряется.
        # 0.05 (а не 0.001, как у DeepSeek): их оценки sigmoid ~O(1), у нас
        # логиты с зазорами O(1); на реальном чекпоинте r=0.05 снижает
        # средний drop с ~30% до ~1-3%, r=0.001 не успевал.
        b = self.router_bias.float()
        mean = load.float().mean()
        delta = torch.where(load > mean, -torch.ones_like(load), torch.ones_like(load))
        b = b + r * delta
        # центрируем: абсолютный сдвиг не влияет на top-k, но без этого bias
        # копит дрейф и теряет разрешение (а в пределе фиксирует top-k).
        b = b - b.mean()
        self.router_bias = b  # буфер остаётся fp32 до первого обновления

    def forward(self, x: Tensor, need_aux: bool = True) -> tuple[Tensor, dict]:
        cfg = self.cfg
        B, T, H = x.shape
        n = B * T
        k = cfg.router_top_k
        x2d = x.reshape(n, H)

        logits = self.router(x2d).float()
        # Сравнение экспертов — в пространстве логитов. Раньше было
        # sigmoid(logits) + bias, и это ломалось при дрейфе логитов: их
        # абсолютный уровень ничем не закреплён (веса-комбинации считаются
        # softmax'ом по выбранным логитам и инвариантны к общему сдвигу),
        # поэтому к 79k средний логит уехал к -15..-35. Тогда sigmoid ~ 0,
        # и добавка bias (0.001) полностью перекрывала сигнал: все токены
        # слоя выбирали один и тот же набор «универсальных» экспертов,
        # получался drop 30% и потолок по ёмкости. В логитах на порядок
        # важна только разность, а bias становится соизмерим с зазором
        # между 8-м и 9-м экспертом и реально перераспределяет нагрузку.
        scores = logits + self.router_bias.float()
        topk = scores.topk(k, dim=-1)  # (n,k)
        ids = topk.indices
        w = torch.softmax(logits.gather(-1, ids), dim=-1)
        w = w / w.sum(-1, keepdim=True)

        # загрузка экспертов для балансировки
        load = torch.zeros(cfg.num_experts, device=x.device, dtype=torch.float32)
        load.scatter_add_(0, ids.reshape(-1), w.new_ones(ids.numel()))
        load = load / n

        # Switch-style aux-loss (градиент только по вероятностям роутера).
        # f_i — доля токенов, выбравших эксперта (hard, без градиента),
        # P_i — средняя вероятность эксперта. Минимум достигается при f_i*P_i = const.
        # При router_aux_loss_coef=0 (или в инференсе без labels) aux не нужен:
        # не считаем sigmoid/softmax-часть.
        aux_loss = None
        if need_aux and cfg.router_aux_loss_coef > 0:
            f = load / k
            probs = torch.sigmoid(logits)
            aux_loss = (f * probs.mean(0)).sum() * cfg.num_experts

        flat_ids = ids.reshape(-1)
        order = torch.argsort(flat_ids, stable=True)
        sorted_ids = flat_ids[order]
        counts = torch.bincount(sorted_ids, minlength=cfg.num_experts)
        # capacity factor: жёсткий предел слотов на эксперта. Без него при
        # перекосе роутера maxc растёт и паддинг (E*maxc, H) съедает всю VRAM
        # (ровно это случилось на smoke: load_ent 0.5 -> OOM).
        #
        # Только на тренировке: дроп части токенов — регуляризация/защита от
        # OOM, но в eval и генерации он искажает ответ (токен теряет вклад
        # экспертов, а результат зависит от длины контекста и соседних окон).
        # Поэтому при model.eval() capacity не применяется — dropless-инференс.
        if self.training and cfg.moe_capacity_factor > 0:
            # cap известен из конфига: не тянем counts.max() с GPU ради
            # лишнего device sync на каждый MoE-блок (их 13 x 8 за шаг).
            maxc = max(1, int(cfg.moe_capacity_factor * n * k / cfg.num_experts))
            cap = maxc
        else:
            # dropless-инференс, но с защитой от OOM: при коллапсе роутера
            # maxc может дойти до n*k, и паддинг (E*maxc, H) выест VRAM.
            # Ограничиваем буфер ~512 МиБ; в норме maxc сильно ниже предела,
            # поэтому дропа нет и ответ не зависит от длины контекста.
            # Верхнюю границу берём из бюджета памяти, а не counts.max().item():
            # в eval/инференсе каждый слой иначе делал бы синхронизацию с GPU.
            budget = 512 * 2**20
            cap = max(1, budget // (cfg.num_experts * H * x.element_size()))

        starts0 = counts.cumsum(0) - counts
        pos0 = torch.arange(flat_ids.numel(), device=x.device) - starts0.repeat_interleave(counts)
        keep = pos0 < cap
        dropped = 1.0 - keep.float().mean()
        order, sorted_ids = order[keep], sorted_ids[keep]
        counts = counts.clamp_max(cap)

        # Кумулятивные границы экспертов для _grouped_mm (int32, без .tolist()).
        offs = counts.cumsum(0).to(torch.int32)
        src = order.div(k, rounding_mode="floor")
        w_sorted = w.reshape(-1)[order]              # (n_kept,) веса в порядке сортировки

        acc = torch.zeros_like(x2d)
        if sorted_ids.numel() > 0:
            # Строки уже сгруппированы по экспертам; grouped_mm считает только
            # реальные токены (никаких padded-буферов E*maxc).
            x_sorted = x2d[src].contiguous()
            # gate и up одним grouped_mm: x_sorted читается один раз, меньше
            # вызовов и пиковая память ниже, чем у двух отдельных матмулов.
            gu = _grouped_mm(
                x_sorted, self.experts.gate_up.transpose(1, 2), offs
            )
            gate, up = gu.chunk(2, dim=-1)
            h = F.silu(gate) * up
            o = _grouped_mm(h, self.experts.down.transpose(1, 2), offs)
            o = o * w_sorted.unsqueeze(-1)
            acc.index_add_(0, src, o.to(acc.dtype))

        for e in self.shared:
            acc = acc + e(x2d)
        return acc.view(B, T, H), {
            "load": load, "dropped": dropped, "aux_loss": aux_loss,
        }


class PLELayer(nn.Module):
    """Qwen4 PLE: n-граммная таблица -> гейт по residual -> dilated conv.

    Таблица (в CPU RAM) даёт вектор ``emb`` размера ``hidden_size``
    (``ngram_heads`` голов по ``head_dim``). Дальше ровно как в Qwen4:
    нормированный key из emb и query из residual дают скалярный гейт на
    голову, ``sigmoid`` гейта умножает общий ``value``, а dilated depthwise
    conv добавляет локальный лексический контекст. Conv инициализирован
    нулями, поэтому в начале обучения слой не ломает residual-поток.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        # ple_embed_dim = ngram_heads * head_dim == hidden_size (см. validate)
        self.ple_embed_dim = cfg.engram_ngram_heads * cfg.engram_ple_head_dim
        self.conv_kernel = int(cfg.engram_conv_kernel)
        self.conv_dilation = max(cfg.engram_orders)
        self.key_proj = nn.Linear(self.ple_embed_dim, self.hidden_size, bias=False)
        self.value_proj = nn.Linear(self.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = RMSNorm(self.hidden_size, cfg.rms_norm_eps)
        self.norm_query = RMSNorm(self.hidden_size, cfg.rms_norm_eps)
        self.norm_conv = RMSNorm(self.hidden_size, cfg.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            self.hidden_size, self.hidden_size,
            kernel_size=self.conv_kernel, groups=self.hidden_size,
            dilation=self.conv_dilation, bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)
        # диагностика вклада: накапливаем rms(out), rms(x) и их отношение
        # без .item() в шаге (иначе лишняя синхронизация с GPU)
        self._contrib_acc: Tensor | None = None
        self._contrib_out: Tensor | None = None
        self._contrib_in: Tensor | None = None
        self._contrib_n = 0

    def forward(self, x: Tensor, emb: Tensor, doc_ctx=None, cache=None,
                layer_id: int | None = None) -> Tensor:
        emb = emb.to(x.dtype)
        key = self.norm_key(self.key_proj(emb))
        query = self.norm_query(x)
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        # signed sqrt + sigmoid, как в Qwen4. Гейт считаем во fp32 (стабильность),
        # но перед conv возвращаем в dtype модели: иначе PLE-выход fp32 поднимает
        # весь residual-поток в fp32 и удваивает активации всех следующих слоёв.
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        value = self.value_proj(emb)
        gated = (torch.sigmoid(gate) * value).to(x.dtype)

        # causal depthwise conv (dilation = размер n-граммы) с silu;
        # на границах документов "прошлое" обнуляется
        conv_btc = self.norm_conv(gated)
        if cache is None:
            doc_ids = None if doc_ctx is None else doc_ctx[0]
            conv_out = fused_causal_conv_silu(
                conv_btc, self.conv1d.weight, doc_ids=doc_ids,
                dilation=self.conv_dilation,
            )
        else:
            conv_in = conv_btc.transpose(1, 2)
            if layer_id is None:
                raise ValueError("layer_id обязателен при cache")
            B = x.shape[0]
            slot = cache.ple_conv[layer_id]
            if slot is None:
                slot = {"hist": None}
                cache.ple_conv[layer_id] = slot
            pad = (self.conv_kernel - 1) * self.conv_dilation
            if pad == 0:
                if doc_ctx is None:
                    conv_out = F.conv1d(
                        conv_in, self.conv1d.weight, None,
                        dilation=self.conv_dilation, groups=self.hidden_size,
                    )
                else:
                    conv_out = doc_conv1d(
                        conv_in, self.conv1d.weight, doc_ctx[0],
                        dilation=self.conv_dilation, segments=doc_ctx[1])
                h = F.silu(conv_out).transpose(1, 2)
            else:
                hist = slot["hist"]
                if (hist is None or hist.shape[0] != B
                        or hist.shape[1] != self.hidden_size
                        or hist.device != conv_in.device
                        or hist.dtype != conv_in.dtype):
                    hist = torch.zeros(B, self.hidden_size, pad,
                                       device=conv_in.device,
                                       dtype=conv_in.dtype)
                combined = torch.cat((hist, conv_in), dim=2)
                if doc_ctx is None:
                    conv_out = F.conv1d(
                        combined, self.conv1d.weight, None,
                        dilation=self.conv_dilation, groups=self.hidden_size,
                    )
                    new_hist = combined[:, :, -pad:].detach()
                else:
                    doc_ids = doc_ctx[0]
                    cdoc = _cached_conv_doc_ids(doc_ids, cache, B, pad)
                    conv_out = doc_conv1d(
                        combined, self.conv1d.weight, cdoc,
                        dilation=self.conv_dilation,
                    )[:, :, pad:]
                    last_doc = doc_ids[:, -1:]
                    mask = (cdoc == last_doc).to(combined.dtype)
                    new_hist = (
                        combined[:, :, -pad:]
                        * mask[:, -pad:].unsqueeze(1)
                    ).detach()
                slot["hist"] = new_hist
                h = F.silu(conv_out).transpose(1, 2)
            conv_out = h
        out = gated + conv_out
        self._record_contribution(x, out)
        return out.to(x.dtype)

    @torch.no_grad()
    def _record_contribution(self, x: Tensor, out: Tensor) -> None:
        """rms(delta)/rms(x) на подвыборке: дешёвая метрика реального вклада."""
        if not self.training:
            return
        n = min(2048, x.shape[0] * x.shape[1])
        xs = x.detach().reshape(-1, self.hidden_size)[:n].float()
        os_ = out.detach().reshape(-1, self.hidden_size)[:n].float()
        rx = xs.pow(2).mean().sqrt().clamp_min(1e-8)
        ro = os_.pow(2).mean().sqrt()
        ratio = (ro / rx).detach()
        self._contrib_acc = (
            ratio if self._contrib_acc is None else self._contrib_acc + ratio
        )
        self._contrib_out = (
            ro if self._contrib_out is None else self._contrib_out + ro
        )
        self._contrib_in = (
            rx if self._contrib_in is None else self._contrib_in + rx
        )
        self._contrib_n += 1

    @torch.no_grad()
    def pop_stats(self) -> dict | None:
        """Средние rms(out), rms(x) и их отношение с прошлого вызова.

        ``ratio`` — то же число, что раньше отдавал ``pop_contribution``,
        но в лог удобнее писать ещё и абсолютные нормы: по ним видно,
        растёт ли сам выход PLE или просто residual.
        """
        if self._contrib_n == 0:
            return None
        n = self._contrib_n
        stats = {
            "ratio": float(self._contrib_acc.item()) / n,
            "out_rms": float(self._contrib_out.item()) / n,
            "in_rms": float(self._contrib_in.item()) / n,
            "n": n,
        }
        self._contrib_acc = None
        self._contrib_out = None
        self._contrib_in = None
        self._contrib_n = 0
        return stats

    @torch.no_grad()
    def pop_contribution(self) -> float | None:
        """Средний ``rms(out)/rms(x)`` с прошлого вызова (совместимость)."""
        stats = self.pop_stats()
        return None if stats is None else stats["ratio"]


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.is_linear = cfg.is_linear_layer(layer_id)
        attn_cls = GatedDeltaNet if self.is_linear else GatedAttention
        self.attn = attn_cls(cfg)
        self.moe = MoEBlock(cfg)
        self.input_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        # PLE (Qwen4-style) живёт в self.ple и входит в residual до блока;
        # сам слой читает таблицу через QwenMoE.forward, а не здесь.
        self.ple = (
            PLELayer(cfg)
            if cfg.use_engram and layer_id == cfg.engram_ple_layer else None
        )

    def forward(self, x, positions, doc_ctx=None, position_limit=None,
                cache=None, need_aux=True):
        # PLE добавляет QwenMoE.forward до вызова блока (у него свой вход —
        # n-граммная таблица), сам блок — обычные attention + MoE.
        h = self.input_norm(x)
        if not self.is_linear:
            h = self.attn(h, positions, doc_ctx, position_limit,
                          cache=cache, layer_id=self.layer_id)
        else:
            h = self.attn(h, doc_ctx, cache=cache, layer_id=self.layer_id)
        x = x + h
        h, aux = self.moe(self.post_attn_norm(x), need_aux=need_aux)
        return x + h, aux


class MTPHead(nn.Module):
    """MTP-слой: предсказывает следующий токен по [h_t ; emb(x_{t+1})]."""

    def __init__(self, cfg: ModelConfig, embed: nn.Embedding):
        super().__init__()
        self.cfg = cfg
        self.embed = embed  # веса завязаны на основные эмбеддинги
        self.fuse = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.e_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.h_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.layer = DecoderLayer(cfg, cfg.num_hidden_layers)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, shifted_emb, positions, doc_ctx=None,
                position_limit=None, need_aux=True):
        fused = self.fuse(
            torch.cat((self.h_norm(x), self.e_norm(shifted_emb)), dim=-1)
        )
        out, aux = self.layer(fused, positions, doc_ctx, position_limit,
                              need_aux=need_aux)
        return self.norm(out), aux


# Чанк CE: логиты (chunk, vocab) в bf16; Triton-эпилог считает online-softmax,
# loss и dlogits. 512 при vocab 65536 — ~64 МиБ на чанк; пик CE ~560 МиБ против
# ~820 МиБ у checkpoint-пути. addmm_ для grad_weight без временного (V,H).
_CE_CHUNK = 512


def chunked_cross_entropy(hidden: Tensor, weight: Tensor, labels: Tensor,
                          ignore_index: int = -100,
                          chunk: int = _CE_CHUNK) -> Tensor:
    """Средний CE по словарю без материализации полного (T, vocab).

    CUDA-путь — fused Triton-эпилог (см. fused_ce.py); CPU/неподдерживаемый
    dtype — прежний чанковый torch-путь с checkpoint. Оба варианта дают тот же
    средний CE и те же градиенты (с точностью до dtype).
    """
    return fused_linear_cross_entropy(
        hidden, weight, labels, ignore_index=ignore_index, chunk=chunk
    )


class QwenMoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        # engram/PLE: таблица в CPU RAM, на GPU уходят только собранные строки
        self.engram = EngramTable(cfg) if cfg.use_engram else None
        self.layers = nn.ModuleList(
            DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)
        )
        self.mtp = nn.ModuleList(
            MTPHead(cfg, self.embed_tokens) for _ in range(cfg.num_mtp_layers)
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = (
            None if cfg.tie_word_embeddings
            else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        )
        self.apply(self._init)
        std = 0.02 / math.sqrt(2 * cfg.num_hidden_layers)
        for name, p in self.named_parameters():
            if p.dim() < 2:
                continue
            if name.endswith(".experts.gate_up"):
                # Прежняя модель имела отдельные gate и up: сохраняем тот же
                # порядок случайных чисел (все gate, затем все up), чтобы
                # свежая инициализация не менялась после объединения.
                e, two_f, h = p.shape
                half = torch.empty(e, two_f // 2, h, device=p.device,
                                   dtype=p.dtype)
                with torch.no_grad():
                    for sl in (slice(0, two_f // 2), slice(two_f // 2, two_f)):
                        nn.init.normal_(half, mean=0.0, std=std)
                        p[:, sl].copy_(half)
            else:
                nn.init.normal_(p, mean=0.0, std=std)
        # PLE conv должен стартовать нулевым (Qwen4): общий re-init выше
        # трогает все dim>=2, поэтому возвращаем нули точечно.
        for layer in self.layers:
            if getattr(layer, "ple", None) is not None:
                nn.init.zeros_(layer.ple.conv1d.weight)

    def _init(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # Старые чекпоинты хранили experts.gate и experts.up раздельно;
        # собираем их в один gate_up без изменения математики.
        state_dict, _ = upgrade_legacy_gate_up_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def router_bias_fp32(self) -> None:
        """Оставить router_bias в fp32 после .to(bf16)/resume.

        Шаг контроллера балансировки 0.001, а bf16 при значениях ~0.5 имеет
        разрешение ~0.002 — при загрузке чекпоинта шаг бы терялся.
        """
        for m in self.modules():
            if hasattr(m, "router_bias"):
                m.router_bias = m.router_bias.float()

    # ---------- выходы ----------
    def new_cache(self, capacity: int | None = None, batch_size: int = 1,
                  device=None) -> InferenceCache:
        """Новый кэш для инкрементального форварда (device — для совместимости;
        буферы создаются лениво на устройстве/типе входов слоёв)."""
        cap = self.cfg.max_position_embeddings if capacity is None else int(capacity)
        return InferenceCache(self.cfg, cap, batch_size=batch_size)

    def lm_logits(self, hidden: Tensor) -> Tensor:
        head = self.embed_tokens if self.cfg.tie_word_embeddings else self.lm_head
        return hidden @ head.weight.t()

    def forward(self, input_ids, positions=None, labels=None, use_mtp=True,
                last_logits_only=False, cache: InferenceCache | None = None,
                ple_prepared=None):
        cfg = self.cfg
        B, T = input_ids.shape
        if cache is not None and cache.batch_size != B:
            raise ValueError(
                f"cache рассчитан на batch {cache.batch_size}, получено {B}"
            )
        # Позиции по умолчанию — 0..T-1 (или window_length..+T-1 при
        # продолжении кэша): верхняя граница известна без синхронизирующего
        # positions.max() в каждом полном attention-слое.
        if cache is None:
            position_limit = None if positions is not None else T
            if positions is None:
                positions = torch.arange(T, device=input_ids.device).expand(B, -1)
        else:
            base = cache.window_length
            if positions is None:
                positions = torch.arange(
                    base, base + T, device=input_ids.device).expand(B, -1)
                position_limit = base + T
            else:
                position_limit = None
        # Границы документов внутри упакованного окна: </s> завершает
        # документ, следующий токен открывает новый. doc_ctx — общий для всех
        # слоёв (внимание/DeltaNet/свёртки PLE не смешивают документы).
        doc_ctx = None
        cache_meta = None
        if cfg.mask_documents:
            is_eos = input_ids == cfg.eos_token_id
            is_eos_l = is_eos.to(torch.long)
            if cache is None:
                doc_ids = torch.cumsum(is_eos_l, dim=1) - is_eos_l
            else:
                # Продолжаем doc_id с прошлого чанка: doc_id токена — число
                # EOS строго до него в текущем окне.
                offs = torch.tensor(
                    cache.eos_counts, device=input_ids.device, dtype=torch.long
                ).unsqueeze(1)
                doc_ids = offs + torch.cumsum(is_eos_l, dim=1) - is_eos_l
                meta = torch.stack(
                    (doc_ids[:, 0], doc_ids[:, -1], is_eos_l.sum(dim=1)), dim=1
                ).tolist()
                cache.step_continues = [
                    bool(cache.has_tokens
                         and cache.last_doc_id[b] == int(meta[b][0]))
                    for b in range(B)
                ]
                cache_meta = (
                    [int(row[1]) for row in meta],
                    [int(row[2]) for row in meta],
                )
            segments = doc_segments_from_ids(doc_ids)
            doc_ctx = (doc_ids, segments)
        elif cache is not None:
            # Без маски документов границ нет — префикс всегда продолжается.
            cache.step_continues = [cache.has_tokens] * B
        x = self.embed_tokens(input_ids)
        # выход PLE-таблицы: (B, T, hidden), уже на устройстве входа.
        # При кэше n-граммы на стыке чанков считаем по контексту последних
        # (max_order-1) токенов; _shift_right_ignore_eos сам режет по EOS.
        if self.engram is None:
            ple_emb = None
        elif cache is None:
            # ple_prepared — CPU-результат, заранее собранный в отдельном
            # потоке из CPU-копии токенов; иначе обычный синхронный путь.
            ple_emb = self.engram(input_ids, prepared=ple_prepared)
        elif self.engram.ngram_size <= 1:
            if ple_prepared is not None:
                raise ValueError("ple_prepared нельзя передавать вместе с cache")
            ple_emb = self.engram(input_ids)
        else:
            if ple_prepared is not None:
                raise ValueError("ple_prepared нельзя передавать вместе с cache")
            ctx_len = self.engram.ngram_size - 1
            if (cache.ple_ctx is None or cache.ple_ctx.shape[0] != B
                    or cache.ple_ctx.device != input_ids.device):
                cache.ple_ctx = torch.full(
                    (B, ctx_len), self.engram.eos_id,
                    dtype=torch.long, device=input_ids.device,
                )
            ext = torch.cat((cache.ple_ctx, input_ids), dim=1)
            ple_emb = self.engram(ext)[:, -T:]
            cache.ple_ctx = ext[:, -ctx_len:].detach()
        losses: dict[str, Tensor] = {}
        loads: list[Tensor] = []
        drops: list[Tensor] = []
        aux_losses: list[Tensor] = []
        # aux-loss нужен только при обучении/eval с labels и coef>0; в инференсе
        # (labels=None) не считаем sigmoid/softmax-часть в MoE-блоках.
        need_aux = labels is not None and cfg.router_aux_loss_coef > 0
        for i, layer in enumerate(self.layers):
            # PLE считаем вне checkpoint-сегмента слоя и чекпоинтим отдельно:
            # иначе его активации живут весь recompute слоя и добавляются к
            # пику MoE (на seq 16384 это ~0.3 ГиБ и OOM на 16 ГиБ).
            if layer.ple is not None and ple_emb is not None:
                if self.training and torch.is_grad_enabled():
                    ple_delta = checkpoint(layer.ple, x, ple_emb, doc_ctx,
                                           use_reentrant=False)
                else:
                    ple_delta = layer.ple(x, ple_emb, doc_ctx,
                                          cache=cache, layer_id=i)
                x = x + ple_delta
            x, aux = layer(x, positions, doc_ctx, position_limit, cache=cache,
                           need_aux=need_aux)
            loads.append(aux["load"])
            drops.append(aux["dropped"])
            if aux["aux_loss"] is not None:
                aux_losses.append(aux["aux_loss"])
        hidden_main = self.norm(x)
        head_weight = (
            self.embed_tokens if cfg.tie_word_embeddings else self.lm_head
        ).weight
        if labels is not None:
            # тренировка/eval: CE чанками, полный (T, V) не материализуем
            main_logits = None
            loss = chunked_cross_entropy(hidden_main, head_weight, labels)
        else:
            # инференс: при last_logits_only считаем только последний токен
            if last_logits_only:
                main_logits = self.lm_logits(hidden_main[:, -1:])
            else:
                main_logits = self.lm_logits(hidden_main)
            loss = None
        out = {
            # при инференсе (labels is None) отдаём логиты; на тренировке
            # ссылку не держим — тензор и так участвует в CE
            "logits": main_logits if labels is None else None,
            "loss": loss,
            # чистый CE без aux/MTP — для perplexity и честного eval
            "ce": loss,
            "aux": {"load": loads[-1], "loads": loads, "drops": drops,
                    "drop": torch.stack(drops).mean()},
        }

        if use_mtp and cfg.num_mtp_layers and labels is not None:
            # MTP-слой i: вход [h_t ; emb(x_{t+1})], цель — x_{t+2+i}
            shifted = torch.roll(input_ids, shifts=-1, dims=1)
            for i, mtp in enumerate(self.mtp):
                h, m_aux = mtp(x, self.embed_tokens(shifted), positions,
                               doc_ctx, position_limit, need_aux=need_aux)
                loads.append(m_aux["load"])
                drops.append(m_aux["dropped"])
                if m_aux["aux_loss"] is not None:
                    aux_losses.append(m_aux["aux_loss"])
                shift2 = torch.roll(labels, shifts=-(i + 1), dims=1)
                shift2[:, -(i + 1):] = -100
                losses[f"mtp{i}"] = chunked_cross_entropy(h, head_weight, shift2)
        # aux-loss балансировки добавляем к основному лоссу: градиент получает
        # только роутер, и он сразу противодействует «схлопыванию» экспертов
        if loss is not None and aux_losses and cfg.router_aux_loss_coef > 0:
            loss = loss + cfg.router_aux_loss_coef * torch.stack(aux_losses).mean()
            out["loss"] = loss
        out["mtp_losses"] = losses
        if cache is not None:
            if cache_meta is not None:
                last_docs, n_eos = cache_meta
                cache.last_doc_id = last_docs
                cache.eos_counts = [
                    cache.eos_counts[b] + n_eos[b] for b in range(B)
                ]
            cache.window_length += T
            cache.has_tokens = True
        return out

    # ---------- сервис ----------
    @torch.no_grad()
    def update_moe_balance(self, loads: list[Tensor]) -> None:
        """loads: по одному тензору загрузки на каждый MoE-блок (слои, затем MTP)."""
        n = len(self.layers)
        for layer, load in zip(self.layers, loads[:n]):
            layer.moe.update_balance(load)
        for head, load in zip(self.mtp, loads[n:]):
            head.layer.moe.update_balance(load)

    def trainable_groups(self, weight_decay: float):
        """No-decay: norm/conv-весы, A_log, bias'ы; остальное — с decay.

        Параметры engram/PLE исключены: у них свой оптимизатор (таблица
        стартует с нуля посреди прогона), а состав основной группы должен
        совпадать со старыми чекпоинтами, иначе не загрузится состояние Adam.
        """
        decay, nodecay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad or _is_engram_param(name):
                continue
            if p.dim() <= 1 or "A_log" in name or "bias" in name or "router" in name:
                nodecay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": nodecay, "weight_decay": 0.0},
        ]

    def engram_parameters(self) -> list[nn.Parameter]:
        """Параметры PLE-слоя для отдельного оптимизатора ``engram_opt``.

        Это key/value-проекции, три нормы и depthwise conv; таблица сюда не
        входит — её обновляет ``EngramTable.step``. В основной оптимизатор и
        AGC эти параметры не попадают (у conv нулевая инициализация).
        """
        if self.engram is None:
            return []
        return [
            p
            for layer in self.layers
            if getattr(layer, "ple", None) is not None
            for p in layer.ple.parameters()
        ]

    def pop_ple_stats(self) -> dict | None:
        """Диагностика PLE-слоя: ratio, абсолютные rms(out)/rms(x), n.

        У PLE нет отдельного loss-терма: он входит в общий CE через residual.
        Поэтому в лог пишем вклад и нормы, а не фиктивный «engram loss».
        """
        for layer in self.layers:
            if getattr(layer, "ple", None) is not None:
                return layer.ple.pop_stats()
        return None

    def pop_ple_contribution(self) -> float | None:
        """rms(PLE-выход)/rms(residual) на PLE-слое (None без PLE)."""
        stats = self.pop_ple_stats()
        return None if stats is None else stats["ratio"]


# ------------------------------------------------------------------
# Аналитический подсчёт параметров: сверяется с реальным nn.Module
# (tests/test_param_count.py собирает модель на meta и сравнивает).
# ------------------------------------------------------------------
def estimate_counts(cfg: ModelConfig) -> dict:
    H, q, kv, v = cfg.hidden_size, cfg.q_dim, cfg.kv_dim, cfg.v_dim

    def attn(active=True):
        gate = 2 if cfg.use_attention_output_gate else 1
        # q/k-нормы — по head_dim
        return H * gate * q + 2 * H * kv + q * H + 2 * cfg.head_dim

    def delta():
        proj = H * cfg.num_linear_value_heads + cfg.num_linear_value_heads
        return (
            H * (2 * q + 2 * v)              # in_proj q,k,v,z
            + proj                           # dt_proj (+bias)
            + proj                           # b_proj (+bias)
            + cfg.linear_conv_kernel * (2 * q + v)
            + cfg.num_linear_value_heads     # A_log
            + cfg.linear_value_head_dim      # g_norm (по head_dim v-голов)
            + v * H                          # o_proj
        )

    def expert(ffn):
        return 3 * H * ffn

    def moe(active: bool):
        n_routed = cfg.num_experts_per_tok if active else cfg.num_experts
        return (
            H * cfg.num_experts
            + n_routed * expert(cfg.moe_intermediate_size)
            + cfg.num_shared_experts * expert(cfg.shared_intermediate_size)
        )

    def mtp(active: bool):
        # fuse([h;e]->H) + e_norm + h_norm + нормы внутреннего слоя + финальная норма слоя MTP
        return cfg.num_mtp_layers * (
            2 * H * H + 5 * H + attn() + moe(active)
        )

    norms_per_layer = 2 * H
    final_norm = H
    if not cfg.use_engram:
        engram_proj = 0
        engram_table = 0
    else:
        head_dim = cfg.engram_ple_head_dim
        # key_proj + value_proj (heads*head_dim == H) + 3 нормы + depthwise conv
        engram_proj = 2 * H * H + 3 * H + H * cfg.engram_conv_kernel
        engram_table = sum(ple_head_vocab_sizes(cfg)) * head_dim
    total = (
        cfg.vocab_size * H
        + cfg.n_attn_layers * attn(False)
        + cfg.n_linear_layers * delta()
        + cfg.num_hidden_layers * (moe(False) + norms_per_layer)
        + mtp(False)
        + final_norm
        + engram_proj
        + (0 if cfg.tie_word_embeddings else cfg.vocab_size * H)
    )
    active = (
        cfg.vocab_size * H
        + cfg.n_attn_layers * attn(True)
        + cfg.n_linear_layers * delta()
        + cfg.num_hidden_layers * (moe(True) + norms_per_layer)
        + mtp(True)
        + final_norm
        + engram_proj
        + (0 if cfg.tie_word_embeddings else cfg.vocab_size * H)
    )
    return {
        "total": total,
        "active": active,
        "ratio": total / active,
        "embeddings": cfg.vocab_size * H,
        # таблица engram — не Parameter, в total/active не входит
        "engram_table": engram_table,
        "experts": cfg.num_hidden_layers * cfg.num_experts * expert(cfg.moe_intermediate_size)
        + cfg.num_hidden_layers * cfg.num_shared_experts * expert(cfg.shared_intermediate_size),
    }
