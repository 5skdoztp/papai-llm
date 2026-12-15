# moe-llm — препреобучение MoE 2B (архитектура в духе Qwen3-Next)

Одна RTX 4070 (16 ГБ), bf16 + int8 AdamW без fp32 master, Gated DeltaNet +
GQA, ultra-sparse MoE (112 экспертов, 8 активных + 1 общий), MTP-слой.

**Конфигурация:** 1.994B полных параметров / 0.399B активных (sparse ratio 5.0x).
Проверка формул против реальных весов — `tests/test_param_count.py`.

## Установка

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# либо через uv:
uv venv .venv && uv pip install -r requirements.txt
```

Нужен CUDA-билд `torch` (проверено на 2.9.1+cu128). Детали — в комментариях
`requirements.txt`. `fla` нужен только для GPU; на CPU обучение идёт через
torch-реализацию Gated DeltaNet.

## Тестовый прогон

```bash
cd ~/repo/moe-llm

# 0. освободить GPU (llama-server занимает ~15 ГБ)
systemctl --user stop llama-server   # или kill <pid>

# 1. smoke: маленький BPE (8k) + корпус ~30M токенов + 30 шагов на GPU
.venv/bin/python -u tools/smoke.py

# 2. бенчмарк smoke-модели (vocab 8192! не реальной 64k) — 25 шагов, ~1.5 мин:
.venv/bin/python -u tools/smoke.py --seq-len 2048 --accum 8 --steps 25            # fla: 6.3k tok/s
.venv/bin/python -u tools/smoke.py --seq-len 2048 --accum 4 --mb 2 --steps 25     # micro-batch 2: 6.6k tok/s
.venv/bin/python -u tools/smoke.py --seq-len 2048 --accum 8 --steps 25 --no-fla   # torch-цикл: 4.9k tok/s

# 3. OOM?  уменьшить: --seq-len 1024 --accum 16  (4.9k tok/s, 11.3 GiB)
#    У реальной 64k-модели те же настройки дают ~5.2k tok/s и ~15.5 ГиБ.
```

**Важно про короткие прогоны.** В первых ~50–100 шагах `load_ent` падает
(0.99 → ~0.47), а `drop` доходит до ~83%: скрытые состояния временно
схлопываются к общему направлению, и роутер перестаёт зависеть от входа.
Это **транзиентная фаза**, а не деградация. Полная модель, 250 шагов
(12 минут на 4070):

| шаг | load_ent | drop | eval loss |
|---|---|---|---|
| 25 | 0.47 | 84% | 7.80 |
| 50 | 0.67 | 57% | 7.50 |
| 100 | 0.76 | 41% | 6.90 |
| 200 | 0.88 | 23% | 5.88 |
| 250 | 0.85 | 28% | **5.77** |

Модель учится (eval loss падает далеко ниже униграммы), баланс восстанавливается.
Поэтому судить о балансировке по 25 шагам нельзя — для проверки:
`--steps 250` (≈12 мин). `eval loss` — чистый cross-entropy без aux/MTP и
**без capacity-дропа** (дроп работает только в `model.train()`), поэтому он
сопоставим с `tools/perplexity.py`. Числа из старых прогонов, где eval
считался вместе с aux-loss, могут отличаться на ~0.01–0.05.

`train_eval.bin` создаётся сборщиком корпуса **после** train-части, так что
до завершения сборки `eval loss` в логе не появится — это нормально.

## Полный прогон

```bash
# 1. BPE 64k на ~1.2B символов из trainmix (одиночные цифры + мат. символы)
.venv/bin/python -u tools/build_tokenizer_math.py --tokens 300000000 \
    --out data/ru/bpe-64k-math.json

# 2. корпус: цель 30B токенов (фактически ~17–20B: Habr/Wiki кончаются
#    раньше бюджета) — ~3–4 ч, ~35–40 ГБ на диске
.venv/bin/python -u tools/build_corpus.py --tokens 30000000000 \
    --tokenizer data/ru/bpe-64k-math.json --out-prefix data/ru/train

# 3. тест на реальном корпусе: 250 шагов (~12 мин), отдельная папка
.venv/bin/python -u train.py --steps 250 --output-dir runs/test-250

# 4. полный прогон (610k шагов × 16k токенов ≈ 10B токенов, ~2.5–3.5 недели)
.venv/bin/python -u train.py

# продолжить после обрыва
.venv/bin/python -u train.py --resume

# мягкая остановка: сохраняет чекпоинт на текущем шаге и выходит
touch runs/papai0.2-moe-2b/STOP
rm runs/papai0.2-moe-2b/STOP      # обязательно убрать перед --resume
```

Чекпоинты пишутся атомарно (`model.pt.tmp` → `os.replace`), поэтому kill
во время сохранения не оставляет битый `model.pt`; `latest_ckpt` при этом
берёт ближайший целый чекпоинт.

Оценка времени: 30B токенов ≈ 1.9M шагов; при ~5–6k tok/s это ~2 месяца —
для 4070 реалистичный полный ран **10B токенов** (~2.5–3.5 недели). Корпус
больше корпуса не вредит, но дообучить всегда успеем.

## Тесты

```bash
.venv/bin/python tests/test_gated_delta.py    # чанковый delta == наивная рекурсия
.venv/bin/python tests/test_param_count.py    # формулы == реальные веса (meta)
.venv/bin/python tests/test_model_forward.py  # fwd/bwd, сходимость int8 vs fp32
.venv/bin/python tests/test_inference.py      # логиты, причинность, генерация, EMA
.venv/bin/python tests/test_checkpoints.py   # атомарное сохранение, ротация, resume
.venv/bin/python tests/test_resume_e2e.py    # STOP + --resume + eval на крошечной модели
```

## Проверка инференса

```bash
# быстрые автопроверки: токенизатор, конечность логитов, причинность,
# детерминизм greedy, скорость, загрузка EMA
.venv/bin/python tools/infer_check.py --ckpt runs/papai0.2-moe-2b/step-4000
.venv/bin/python tools/infer_check.py --random   # без чекпоинта, крошечная модель

# генерация (по умолчанию — последний чекпоинт из runs/papai0.2-moe-2b)
.venv/bin/python tools/generate.py --prompt "Москва — столица"
.venv/bin/python tools/generate.py --ckpt runs/papai0.2-moe-2b/step-4000 \
    --prompt "Нейросети — это" --temperature 0 --max-new-tokens 64

# perplexity/loss на eval-корпусе или своём тексте
.venv/bin/python tools/perplexity.py --eval-bin data/ru/train_eval.bin
.venv/bin/python tools/perplexity.py --text-file README.md --limit-tokens 200000
.venv/bin/python tools/perplexity.py --eval-bin data/ru/train_eval.bin --ema
```

`perplexity.py` считает чистый cross-entropy (без aux/MTP-лоссов), поэтому
числа сопоставимы между запусками. Генерация идёт без KV-кэша (пересчёт
префикса) — для проверок этого достаточно; скорость на 2B модели ~10–20 ток/с.

## Структура

```
moe_llm/
  config.py    — ModelConfig/TrainConfig (размеры, гиперки)
  model.py     — QwenMoE: GatedDeltaNet + GQA + MoE + MTP; estimate_counts()
  gated_delta.py — чанковый Gated DeltaNet (WY-представление, log-stable)
  optimizer.py — Int8AdamW (m absmax, v в log-шкале), EMA на CPU
  data.py      —FineWeb2-HQ rus / Habr / ruWiki, интерливинг, BPE, mmap
  trainer.py   — цикл: bf16-автокаст, grad accum, cosine, балансировка MoE
  inference.py — загрузка чекпоинта, сэмплирование, генерация, perplexity
tools/         — count_params.py (поиск конфигураций), build_tokenizer/corpus,
                 smoke, generate, perplexity, infer_check
train.py       — точка входа
```

## Память на 16 ГБ (фактический замер)

Важно: цифры 11.6 ГиБ ниже — для **smoke-модели** (`tools/smoke.py`,
`vocab_size=8192`). Реальный словарь 65536 добавляет ~0.5 ГиБ
весов/градиентов/int8-состояний и ~1.5–2 ГиБ на fp32-логиты и CE
(главный + MTP head). Реальный прогон 64k по `nvidia-smi` занимает
**~15.5 ГиБ, свободно ~0.5 ГиБ**.

| Компонент | smoke 8k, ГиБ |
|---|---|
| веса bf16 (1.906B) | 3.55 |
| градиенты bf16 | 3.55 |
| AdamW int8 (m+v+масштабы, без fp32 master) | 3.6 |
| активации (seq 2048, checkpointing) | ~0.4 |
| CUDA context + ядра | ~0.2 |
| **итого (замерено)** | **11.6 alloc / 11.7 reserved** |

Замер при `seq 2048 × accum 8`, fla-ядро. Для smoke-модели был запас ~4 ГиБ
и влезал `micro_batch_seqs=2`; у реальной 64k запаса почти нет, `mb=2` не
влезает. EMA живёт в CPU RAM (~3.7 ГиБ). Чекпоинт ~11.5 ГиБ (веса +
int8-оптимизатор + EMA), держим 3 последних.

## Замерено и оптимизировано

Пропускная способность на RTX 4070 (16k токенов/шаг). Если не указано иное —
**smoke-модель, vocab 8192**; это не те же цифры, что у реальной 64k-модели:

| Вариант | tok/s | VRAM peak (alloc/reserved) |
|---|---|---|
| torch-цикл delta, smoke 8k (`--no-fla`) | 4.9k | 11.7 / 11.9 ГиБ |
| **fla, seq 2048 × accum 8, smoke 8k** | **6.0–6.3k** | **11.6 / 11.7 ГиБ** |
| fla, seq 2048 × accum 4, mb=2, smoke 8k | 6.1–6.6k | 12.5 / 12.8 ГиБ |
| fla, seq 1024 × accum 16, smoke 8k | 4.8–4.9k | 11.2 / 11.3 ГиБ |
| **реальная 64k, fla, seq 2048 × accum 8** | **5.1–5.2k** | **~15.5 ГиБ (nvidia-smi)** |

При 5.2k tok/s 10B токенов ≈ **22 суток**. Разница с 6.3k — не CPU и не
сборка корпуса: у реальной модели словарь 65536 вместо 8192, и output-head
(главный + MTP) делает на ~17 TFLOP/шаг больше (~0.55 c/шаг при ~31
TFLOP/s). GPU при этом занят на 95–98%, так что одно ядро CPU — не узкое
место. Узкое место torch-пути — Python-цикл по чанкам в Gated DeltaNet
(~3000 мелких последовательных ядер на фазу); Triton-ядро `fla`
(`flash-linear-attention`) включается автоматически на CUDA, torch-путь
остаётся эталоном для теста.

* **Балансировка MoE.** Сделано: (1) loss-free bias-контроллер DeepSeek-V3
  каждый шаг, (2) top-k по логитам (`logits + bias`, а не `sigmoid(logits) +
  bias`: sigmoid насыщается при дрейфе уровня логитов, и тогда выбор
  определяет только bias — все токены слоя берут одни и те же эксперты),
  (3) `balance_update_rate=0.05` в логитах (на чекпоинте 79k снижает drop
  с ~25% до ~3%), (4) capacity factor 2.0 — жёсткий предел слотов на
  эксперта, чтобы паддинг не рос при перекосе, (5) центрирование
  `router_bias`. Switch-style aux-loss на sigmoid-вероятностях при больших
  логитах практически мёртв (в логе `aux 0.0000`), балансировку тянет bias.
* **RMSNorm-гейны.** Для параметров с `dim<=1` (gains норм, bias'ы) держится
  fp32-master в оптимизаторе: в bf16 при |p|≈1 ULP (~0.008) больше шага lr,
  и без мастера такой параметр «замерзает» на инициализации.
* **int8-AdamW сверен с точным AdamW** (маленькая модель, 400 шагов): кривые
  loss совпадают в пределах <0.05, т.е. квантование m/v не мешает сходимости.
* **Важно (исправлено):** чанковая и наивная реализации delta-правила вычитали
  старое значение из состояния *до* затухания; по статье (и в fla) — из
  *затухшего* (`S_t = αS(I − βkkᵀ) + βvkᵀ`). Численно это разные модели.
  Тест `test_gated_delta.py` сверяет torch-путь, fla и наивную рекурсию.
* Шаг Adam хранится в `Optimizer.state`, поэтому bias-коррекция корректна после
  `--resume`; weight decay развязан (AdamW-стиль).
