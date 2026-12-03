# moe-llm — препреобучение MoE 2B (архитектура в духе Qwen3-Next)

Одна RTX 4070 (16 ГБ), bf16 + int8 AdamW без fp32 master, Gated DeltaNet +
GQA, ultra-sparse MoE (112 экспертов, 8 активных + 1 общий), MTP-слой.

**Конфигурация:** 1.994B полных параметров / 0.399B активных (sparse ratio 5.0x).
Проверка формул против реальных весов — `tests/test_param_count.py`.

## Тестовый прогон

```bash
cd ~/repo/moe-llm

# 0. освободить GPU (llama-server занимает ~15 ГБ)
systemctl --user stop llama-server   # или kill <pid>

# 1. smoke: маленький BPE (8k) + корпус ~30M токенов + 30 шагов на GPU
.venv/bin/python -u tools/smoke.py

# 2. полная модель на GPU — бенчмарк вариантов (30 шагов каждый, ~5 мин):
.venv/bin/python -u tools/smoke.py --seq-len 2048 --accum 8 --steps 20            # fla-ядро (дефолт)
.venv/bin/python -u tools/smoke.py --seq-len 2048 --accum 8 --steps 20 --no-fla   # torch-цикл (было 2.2k tok/s)
.venv/bin/python -u tools/smoke.py --seq-len 2048 --accum 4 --mb 2 --steps 20     # micro-batch 2

# 3. OOM?  уменьшить: --seq-len 1024 --accum 8
```

## Полный прогон

```bash
# 1. BPE 64k на ~1.2B символов (один раз, ~20 мин)
.venv/bin/python -u tools/build_tokenizer.py --tokens 300000000 --out data/ru/bpe-64k.json

# 2. корпус: 30B токенов train + 300M eval (~8 ч, ~66 ГБ на диске)
.venv/bin/python -u tools/build_corpus.py --tokens 30000000000 \
    --tokenizer data/ru/bpe-64k.json --out-prefix data/ru/train

# 3. обучение (610k шагов × 16k токенов ≈ 10B токенов, ~2.5–3.5 недели на 4070)
.venv/bin/python -u train.py

# продолжить после обрыва
.venv/bin/python -u train.py --resume
```

Оценка времени: 30B токенов ≈ 80–100k шагов; при ~4.5–6k tok/s это 2–3 месяца —
для 4070 реалистичный полный ран **10B токенов** (~2.5–3.5 недели). Корпус
больше корпуса не вредит, но дообучить всегда успеем.

## Тесты

```bash
.venv/bin/python tests/test_gated_delta.py    # чанковый delta == наивная рекурсия
.venv/bin/python tests/test_param_count.py    # формулы == реальные веса (meta)
.venv/bin/python tests/test_model_forward.py  # fwd/bwd, сходимость int8 vs fp32
```

## Структура

```
moe_llm/
  config.py    — ModelConfig/TrainConfig (размеры, гиперки)
  model.py     — QwenMoE: GatedDeltaNet + GQA + MoE + MTP; estimate_counts()
  gated_delta.py — чанковый Gated DeltaNet (WY-представление, log-stable)
  optimizer.py — Int8AdamW (m absmax, v в log-шкале), EMA на CPU
  data.py      —FineWeb2-HQ rus / Habr / ruWiki, интерливинг, BPE, mmap
  trainer.py   — цикл: bf16-автокаст, grad accum, cosine, балансировка MoE
tools/         — count_params.py (поиск конфигураций), build_tokenizer/corpus, smoke
train.py       — точка входа
```

## Память на 16 ГБ (оценка, проверить фактическим прогоном!)

| Компонент | ГБ |
|---|---|
| веса bf16 | 4.0 |
| градиенты bf16 | 4.0 |
| AdamW int8 (m+v+масштабы) | ~4.0 |
| активации (seq 2048, checkpointing) | ~1.5–2.5 |
| CUDA context + CUDA-ядра | ~0.7 |
| **итого** | **~14–15** |

EMA живёт в CPU RAM (~4 ГБ). Чекпоинт ~10 ГБ (веса+оптимизатор+EMA), держим 3 последних.

## Замерено и оптимизировано

* Первый прогон полной модели на 4070: **2.2k tok/s** (seq 2048 × accum 8).
  Узкое горлышко — Python-цикл по чанкам в torch-реализации Gated DeltaNet
  (~3000 мелких последовательных ядер на фазу). Меры:
  - Triton-ядро `fla` (`flash-linear-attention`) — диспетчер включает его
    автоматически на CUDA; torch-путь остаётся эталоном для теста;
  - micro-batch (`--mb 2`): крупнее ядра, меньше оверхед на запуск;
  - балансировка MoE теперь каждые 20 шагов (было 100 — на коротких прогонах
    контроллер не успевал включиться, `load_ent` падал к 0.5).
* **Важно (исправлено):** чанковая и наивная реализации delta-правила вычитали
  старое значение из состояния *до* затухания; по статье (и в fla) — из
  *затухшего* (`S_t = αS(I − βkkᵀ) + βvkᵀ`). Численно это разные модели.
  Тест `test_gated_delta.py` сверяет torch-путь, fla и наивную рекурсию.
* Оценка: с fla ожидается ~2× ускорение (уточнить замером выше). При 4.5k tok/s
  10B токенов ≈ 26 суток; при 2.2k — ~55 суток.
