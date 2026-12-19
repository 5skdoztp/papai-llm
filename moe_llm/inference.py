"""Инференс: загрузка чекпоинта, сэмплирование, генерация, perplexity.

Скрипты — тонкие обёртки:
    tools/chat.py         — интерактивный чат с историей и потоковым выводом;
    tools/generate.py     — генерация текста;
    tools/perplexity.py   — loss/perplexity на тексте или eval-бинарнике;
    tools/infer_check.py  — автоматические проверки инференса.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import fields
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig
from .model import QwenMoE, upgrade_legacy_gate_up_state_dict

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _is_engram_key(name: str) -> bool:
    """Ключи engram/PLE: могут отсутствовать/быть лишними при смене arch."""
    return (
        "engram_proj" in name
        or ".ple." in name
        or name.startswith("ple.")
    )


# ---------------------------------------------------------------- чекпоинты
def resolve_ckpt(path: str | Path | None,
                 default_dir: str | Path = "runs/papai0.2-moe-2b") -> Path:
    """Принимает model.pt, папку step-*/ или корень runs — возвращает model.pt."""
    p = Path(path) if path else Path(default_dir)
    if p.is_file():
        return p
    if (p / "model.pt").is_file():
        return p / "model.pt"
    if p.is_dir():
        ckpts = sorted(
            (d for d in p.iterdir()
             if d.is_dir() and d.name.startswith("step-")),
            key=lambda d: int(d.name.split("-")[1]),
        )
        for d in reversed(ckpts):
            if (d / "model.pt").is_file():
                return d / "model.pt"
    raise FileNotFoundError(f"чекпоинт не найден: {p}")


def _torch_load_lazy(path: Path):
    """Читает чекпоинт лениво (mmap), не материализуя чужие тензоры.

    Для инференса нужны только веса модели: оптимизатор/EMA в полном
    model.pt не должны попадать в RAM. ``mmap=True`` оставляет тензоры
    отображёнными из файла, и страницы читаются только при обращении
    (load_state_dict копирует лишь нужный state_dict). ``weights_only=True``
    дополнительно запрещает произвольную распаковку pickle.
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        # старые/нестандартные метаданные: mmap всё ещё не читает лишние
        # тензоры; последний фолбэк — обычная загрузка.
        try:
            return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            return torch.load(path, map_location="cpu", weights_only=False)


def load_model(ckpt: str | Path | None = None, device: str = "cuda",
               dtype: str = "bfloat16", use_ema: bool = False,
               default_dir: str | Path = "runs/papai0.2-moe-2b"):
    """Загружает QwenMoE из чекпоинта. Возвращает (model, cfg, meta).

    Обычный инференс читает только веса: новый ``weights.pt``-сайдкар (если
    сохранён тренером) или ленивый mmap полного ``model.pt`` для старых
    чекпоинтов. Полный optimizer/EMA в RAM не поднимаются.
    """
    path = resolve_ckpt(ckpt, default_dir)
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна — переключаюсь на CPU")
        device = "cpu"
    if dtype == "bfloat16" and device == "cpu":
        # bf16 на CPU работает, но медленно; float32 предсказуемее
        dtype = "float32"
    if dtype not in _DTYPES:
        raise ValueError(f"dtype должен быть одним из {sorted(_DTYPES)}")

    sidecar = path.parent / "weights.pt"
    loaded_path = path
    if not use_ema and sidecar.is_file():
        loaded_path = sidecar
    state = _torch_load_lazy(loaded_path)
    step = state.get("step")
    has_ema = bool(state.get("has_ema")) if loaded_path == sidecar \
        else bool(state.get("ema"))

    cfg_path = path.parent / "config.json"
    if cfg_path.is_file():
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(ModelConfig)}
        cfg = ModelConfig(**{k: v for k, v in raw.get("model", {}).items()
                             if k in known})
    else:
        cfg = ModelConfig()

    model = QwenMoE(cfg)
    # Сразу в целевой dtype/device: load_state_dict копирует веса из mmap
    # без промежуточной fp32-копии всей модели.
    model.to(device=device, dtype=_DTYPES[dtype])
    res = model.load_state_dict(state["model"], strict=False)
    # отсутствие router_bias допустимо (старые чекпоинты), всё остальное —
    # несовпадение конфигурации: молча работать со случайными весами нельзя
    missing = [k for k in res.missing_keys
               if not k.endswith("router_bias") and not _is_engram_key(k)]
    unexpected = [k for k in res.unexpected_keys if not _is_engram_key(k)]
    if missing or unexpected:
        raise RuntimeError(
            f"чекпоинт {path} не совпадает с моделью: "
            f"нет ключей {missing[:5]}, лишние {unexpected[:5]}"
        )

    used_ema = False
    if use_ema and state.get("ema"):
        own = model.state_dict()
        merged = dict(own)
        # EMA хранит только обучаемые параметры; буферы (router_bias) — из raw.
        # Старые чекпоинты хранят experts.gate/up раздельно — объединяем.
        ema_state, _ = upgrade_legacy_gate_up_state_dict(state["ema"])
        merged.update({k: v for k, v in ema_state.items() if k in own})
        model.load_state_dict(merged, strict=False)
        used_ema = True
    del state

    # engram-таблица лежит рядом с model.pt отдельным файлом.
    # with_optim=False: для генерации/perplexity p32/m/v не нужны, а их
    # распаковка из int8 стоила бы ~16 ГБ RAM и десятков секунд. Ленивая
    # загрузка не читает optimizer-тензоры engram.pt вовсе.
    if getattr(model, "engram", None) is not None:
        ep = path.parent / "engram.pt"
        if not ep.is_file():
            raise RuntimeError(
                f"конфиг требует engram-таблицу, но {ep} отсутствует"
            )
        es = _torch_load_lazy(ep)
        model.engram.load_state_dict(es["engram"], with_optim=False)
        del es

    model.router_bias_fp32()
    model.eval()

    meta = {
        "path": str(path),
        "source": str(loaded_path),
        "step": step,
        "ema": used_ema,
        "has_ema": has_ema,
        "dtype": dtype,
        "device": device,
        "missing_keys": list(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
    }
    return model, cfg, meta


# ---------------------------------------------------------------- сэмплирование
def sample_next_token(logits: Tensor, temperature: float = 0.8, top_k: int = 0,
                      top_p: float = 1.0, generator: torch.Generator | None = None) -> int:
    """Один токен из логитов (V,). temperature<=0 — greedy."""
    logits = logits.float()
    if temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / temperature
    if top_k > 0:
        k = min(top_k, logits.numel())
        kth = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits = torch.sort(logits, descending=True).values
        probs = F.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        # первый индекс, где накопленная вероятность >= top_p (минимум 1 токен)
        n = int(torch.searchsorted(
            cum, torch.tensor(top_p, device=cum.device, dtype=cum.dtype)
        ).item()) + 1
        n = min(n, logits.numel())
        cutoff = sorted_logits[n - 1]
        logits = torch.where(logits < cutoff, float("-inf"), logits)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


def apply_repetition_penalty(logits: Tensor, seen_ids, penalty: float) -> Tensor:
    """Штраф за уже встречавшиеся токены (>1 — сильнее штрафуем)."""
    if penalty == 1.0 or not seen_ids:
        return logits
    ids = torch.tensor(sorted(set(int(i) for i in seen_ids)),
                       device=logits.device, dtype=torch.long)
    vals = logits[ids]
    logits[ids] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


@torch.no_grad()
def generate(model: QwenMoE, prompt_ids, max_new_tokens: int = 128,
             temperature: float = 0.8, top_k: int = 50, top_p: float = 0.95,
             repetition_penalty: float = 1.0, max_context: int | None = None,
             eos_id: int | None = None, seed: int | None = None,
             device: str | torch.device | None = None,
             on_token: Callable[[int], None] | None = None):
    """Авторегрессионная генерация с KV/state-кэшем.

    Префикс считается один раз (prefill), затем каждый следующий токен идёт
    через декодер по одному шагу с кэшами GQA/DeltaNet/PLE. При выходе за
    ``max_context`` окно скользит (старые токены отбрасываются), поэтому кэш
    перестраивается на последних ``max_context`` токенах — это эквивалентно
    полному пересчёту видимого контекста. Возвращает (new_ids, elapsed_sec).

    ``on_token(token_id)``, если задан, вызывается для каждого нового токена
    (включая завершающий EOS) сразу после сэмплирования — для потокового
    вывода. Исключение из callback прерывает генерацию.
    """
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    cfg = model.cfg
    if max_context is None:
        max_context = cfg.max_position_embeddings
    max_context = max(1, min(max_context, cfg.max_position_embeddings))

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    ids = [int(i) for i in prompt_ids]
    if not ids:
        raise ValueError("пустой промпт")
    if max_new_tokens <= 0:
        return [], 0.0
    new_ids: list[int] = []
    t0 = time.perf_counter()

    def prefill(tokens: list[int]):
        cache = model.new_cache(capacity=max_context, batch_size=1,
                                device=device)
        x = torch.tensor([tokens], dtype=torch.long, device=device)
        out = model(x, use_mtp=False, last_logits_only=True, cache=cache)
        return cache, out["logits"][0, -1]

    ctx_len = min(len(ids), max_context)
    cache, logits = prefill(ids[-ctx_len:])
    cache_len = ctx_len

    while len(new_ids) < max_new_tokens:
        if repetition_penalty != 1.0:
            logits = apply_repetition_penalty(
                logits.clone(), ids[-max_context:], repetition_penalty
            )
        nxt = sample_next_token(logits, temperature, top_k, top_p, gen)
        ids.append(nxt)
        new_ids.append(nxt)
        if on_token is not None:
            on_token(nxt)
        if eos_id is not None and nxt == eos_id:
            break
        if len(new_ids) >= max_new_tokens:
            break
        desired_len = min(len(ids), max_context)
        if desired_len == cache_len + 1:
            # Продолжаем текущее окно одним токеном (позиция cache_len).
            x = torch.tensor([[nxt]], dtype=torch.long, device=device)
            out = model(x, use_mtp=False, last_logits_only=True, cache=cache)
            logits = out["logits"][0, -1]
            cache_len += 1
        else:
            # Окно сдвинулось (или промпт длиннее max_context): пересобираем
            # кэш на последних max_context токенах с позиций 0.
            cache, logits = prefill(ids[-desired_len:])
            cache_len = desired_len
    return new_ids, time.perf_counter() - t0


# ---------------------------------------------------------------- perplexity
@torch.no_grad()
def perplexity(model: QwenMoE, tokens, seq_len: int = 2048,
               limit_tokens: int | None = None,
               device: str | torch.device | None = None) -> dict:
    """Loss/perplexity по потоку токенов (непересекающиеся окна seq_len+1).

    Использует чистый CE (model.forward(..., use_mtp=False)["ce"]), без aux/MTP.
    """
    tokens = np.asarray(tokens, dtype=np.int64)
    if limit_tokens is not None:
        tokens = tokens[:limit_tokens]
    if tokens.size < 2:
        raise ValueError("нужно хотя бы 2 токена")
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)

    total_nll = 0.0
    total_tok = 0
    windows = 0
    for start in range(0, tokens.size - 1, seq_len):
        chunk = tokens[start:start + seq_len + 1]
        if chunk.size < 2:
            break
        x = torch.tensor(chunk[:-1], dtype=torch.long,
                         device=device).unsqueeze(0)
        y = torch.tensor(chunk[1:], dtype=torch.long,
                         device=device).unsqueeze(0)
        out = model(x, labels=y, use_mtp=False)
        n = int(y.numel())
        total_nll += float(out["ce"].item()) * n
        total_tok += n
        windows += 1

    avg = total_nll / total_tok
    return {
        "loss": avg,
        # логарифмическая перплексия = ln(ppl) = средний CE в натах
        "log_ppl": avg,
        "ppl": math.exp(avg) if avg < 700 else float("inf"),
        "bits_per_token": avg / math.log(2),
        "tokens": total_tok,
        "windows": windows,
    }
