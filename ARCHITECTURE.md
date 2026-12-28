# Архитектура модели (Mermaid)

Текущий прогон — **`papai04-moe-2b`** (`configs/papai04-moe-2b.json`,
`runs/papai04-moe-2b`, 80B-корпус `trainmix-80b.bin`, code-токенизатор
`data/ru/bpe-64k-code.json`). Это конфигурация по умолчанию; старые чекпоинты
`runs/papai03-moe-2b` сохраняют прежний порядок слоёв `0,4,8` и 112 экспертов.
`QwenMoE`, 12 слоёв, `hidden_size=1536`, `vocab_size=65536`, связанные
эмбеддинги (`tie_word_embeddings=true`), `max_position_embeddings=16384`,
`mask_documents=true` (граница документа — `</s>`, EOS=2).

## Текущий прогон `papai04-moe-2b`

| Параметр | Значение |
|---|---|
| Корпус | `data/corpus/trainmix-80b.bin`, 79 999 985 697 токенов (~80.0B; RU 57.54% / EN 38.38% / code 4.08%) |
| Токенизатор | `data/ru/bpe-64k-code.json` (несовместим с `bpe-64k-math.json`) |
| Батч | `seq_len=8192` × `accum=16` = 131 072 ток./шаг |
| Шаги | `max_steps=610352` (~80B токенов), eval и save каждые 1000 шагов, `keep_last=3` |
| Оптимизация | Int8AdamW, `lr 1.3e-3 → 1e-4`, warmup 700, EMA 0.99 на CPU, AGC |
| Память/скорость | `max_res 15.27G` reserved (по `nvidia-smi` ~15.8 ГиБ), 12.1–12.6k ток./с |
| Eval | held-out `ru` / `code` / `enwiki`, макро-среднее CE: шаг 1000 — 3.2815 (`4.3510 / 2.1029 / 3.3905`), шаг 2000 — 2.8852 (`3.9120 / 1.7434 / 3.0000`), шаг 3000 — 2.7267 (`3.7161 / 1.6185 / 2.8455`) |
| Resume/чекпоинты | `runs/papai04-moe-2b/step-*` (~22 ГБ каждый), `decheckpoint_tail_layers=3`, `offload_activations=false` |

| Блок | Параметры |
|---|---|
| Полные параметры | **2.078B** (`2,078,302,404`) |
| Активные параметры на токен | **0.380B** (`379,609,284`) |
| Sparse ratio | 5.47× |
| Эмбеддинги (tied) | 100.7M |
| Роутируемые + общий эксперты | 1.840B |
| PLE-таблица (вне `total/active`, CPU RAM) | 1.611B (16.78M строк × 96) |
| Полное внимание (GQA) | 3 слоя: `3, 7, 11` (последний слой полный) |
| Линейное внимание (Gated DeltaNet) | 9 слоёв: `0, 1, 2, 4, 5, 6, 8, 9, 10` |
| PLE | входит в слой `1` (0-based), перед его блоком |
| MTP | в коде есть, в текущем прогоне выключен (`num_mtp_layers=0`) |

## Общий поток

```mermaid
flowchart TD
    TOK["Входные токены<br/>input_ids: B × T"] --> EMB["Token Embedding<br/>65536 × 1536<br/>(tied с lm_head)"]
    TOK --> DOC["Маска документов<br/>doc_ids по EOS=2<br/>mask_documents=true"]
    TOK --> ENG["EngramTable (CPU RAM)<br/>n-граммы order=2,3<br/>16 голов × 96<br/>таблица 1.611B"]
    ENG --> PLEEMB["ple_emb: B × T × 1536"]

    subgraph STACK["12 × DecoderLayer"]
        direction TB
        L0["Layer 0: GatedDeltaNet<br/>+ MoE"]
        L1["Layer 1: PLE-инъекция<br/>+ GatedDeltaNet + MoE"]
        L2["Layer 2: GatedDeltaNet<br/>+ MoE"]
        L3["Layer 3: GatedAttention (GQA)<br/>+ MoE"]
        L46["Layers 4–6: GatedDeltaNet<br/>+ MoE"]
        L7["Layer 7: GatedAttention (GQA)<br/>+ MoE"]
        L810["Layers 8–10: GatedDeltaNet<br/>+ MoE"]
        L11["Layer 11: GatedAttention (GQA)<br/>+ MoE"]
        L0 --> L1 --> L2 --> L3 --> L46 --> L7 --> L810 --> L11
    end

    EMB --> XIN["x: B × T × 1536"]
    DOC -->|"doc_ctx во все слои"| XIN
    PLEEMB --> L1
    XIN --> L0
    L11 --> NORM["Final RMSNorm"]
    NORM --> HEAD["LM head = token embeddingᵀ<br/>logits: B × T × 65536<br/>(CE считается чанками, fused на CUDA)"]
```

Правило выбора блока при `full_attention_last=true`:
`is_linear_layer(i) = ((i + 1) % linear_layers_ratio != 0)`, где
`linear_layers_ratio = 4`. Поэтому полное внимание стоит в конце каждого
блока на слоях `3, 7, 11` (последний слой — полный, как в Qwen4), остальные
слои — Gated DeltaNet. При `full_attention_last=false` (старые чекпоинты)
полное внимание на `0, 4, 8`.

## Структура DecoderLayer

```mermaid
flowchart LR
    X["x: B × T × H"] --> PLE{"layer_id == engram_ple_layer<br/>(1)?"}
    PLE -->|"да"| PLEADD["x = x + PLELayer(x, ple_emb, doc_ctx)"]
    PLE -->|"нет"| N1["RMSNorm (input_norm)"]
    PLEADD --> N1

    N1 --> KIND{"is_linear_layer?"}
    KIND -->|"i = 3, 7, 11"| ATTN["GatedAttention<br/>GQA + QK-norm + RoPE + output gate"]
    KIND -->|"i = 0,1,2,4,5,6,8,9,10"| DELTA["GatedDeltaNet<br/>delta-rule + decay"]

    ATTN --> R1["x = x + attn_out"]
    DELTA --> R1
    R1 --> N2["RMSNorm (post_attn_norm)"]
    N2 --> MOE["MoEBlock<br/>128 роутируемых, top-8<br/>+ 1 общий эксперт"]
    MOE --> R2["x = x + moe_out"]
    R2 --> OUT["выход слоя"]
```

`PLELayer` не является отдельным слоем стека: его выход добавляется к
residual-потоку перед `input_norm` слоя 1 (0-based индексация).

## GatedAttention (слои 3, 7, 11)

```mermaid
flowchart TD
    X["x: B × T × 1536"] --> QP["q_proj<br/>1536 → 3072<br/>(query + gate)"]
    X --> KP["k_proj<br/>1536 → 256"]
    X --> VP["v_proj<br/>1536 → 256"]

    QP --> SPLIT["split по последней размерности"]
    SPLIT --> Q["q: 12 голов × 128"]
    SPLIT --> G["gate_g: 12 × 128"]
    KP --> K["k: 2 KV-головы × 128"]
    VP --> V["v: 2 KV-головы × 128"]

    Q --> QN["RMSNorm по head_dim"]
    K --> KN["RMSNorm по head_dim"]
    QN --> ROPE["RoPE<br/>θ = 1e6"]
    KN --> ROPE

    ROPE --> SDPA["Causal SDPA<br/>GQA: 12 Q / 2 KV<br/>scale = 1 · 1/√128<br/>по сегментам документа"]
    V --> SDPA
    SDPA --> GATE["o = o · σ(gate_g)"]
    G --> GATE
    GATE --> OP["o_proj<br/>1536 → 1536"]
```

- `num_attention_heads=12`, `num_key_value_heads=2`, `head_dim=128`,
  `q_dim=1536`, `kv_dim=256`.
- На CUDA используется `enable_gqa=True` в SDPA (без материализации
  `repeat_interleave`), на CPU — обычное повторение KV-голов.
- `attention_scaling=1.0` — множитель к стандартному `1/√head_dim`.
- При `mask_documents=true` внимание считается отдельно по каждому
  документу из упакованного окна.
- В инференсе на этих слоях кэшируются K/V (`InferenceCache.kv`).

## GatedDeltaNet (остальные 9 слоёв)

```mermaid
flowchart TD
    X["x: B × T × 1536"] --> INP["in_proj<br/>1536 → 6144<br/>(q, k, v, z)"]
    INP --> QKV["q: 12 × 128<br/>k: 12 × 128<br/>v: 12 × 128"]
    INP --> Z["z: 12 × 128"]

    QKV --> CONV["Causal depthwise Conv1d<br/>kernel=4, groups=4608<br/>+ SiLU, без смешивания документов"]
    CONV --> Q2["q̂, k̂, v̂"]

    X --> DTP["dt_proj: 1536 → 12 (+bias)"]
    X --> BP["b_proj: 1536 → 12 (+bias)"]
    DTP --> DT["dt = softplus(·)"]
    DT --> ALPHA["α_log = dt · (−exp(A_log))<br/>на старте документа α_log = −60"]
    BP --> BETA["β = sigmoid(·)"]

    Q2 --> KERNEL["chunk_gated_delta<br/>fla Triton (CUDA) / torch-эталон (CPU)<br/>chunk=256, L2-norm q/k внутри ядра"]
    ALPHA --> KERNEL
    BETA --> KERNEL
    KERNEL --> O["o: B × T × 12 × 128"]
    O --> GN["g_norm RMSNorm по head_dim<br/>× σ(z)"]
    Z --> GN
    GN --> OP["o_proj<br/>1536 → 1536"]
```

- `num_linear_value_heads=12`, `linear_value_head_dim=128`, `v_dim=1536`.
- delta-правило: `S_t = α_t S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`
  (затухание применяется к старому состоянию до вычитания).
- Границы документов сбрасывают рекуррентное состояние через
  `α_log = −60` на первом токене нового документа; свёртка также не читает
  «прошлое» из предыдущего документа.
- В инференсе кэшируются рекуррентное состояние и история conv (`conv_hist`).

## MoEBlock (во всех 12 слоях)

```mermaid
flowchart TD
    X["x: B × T × 1536"] --> ROUTER["router: Linear 1536 → 128<br/>logits в fp32"]
    ROUTER --> SCORES["scores = logits + router_bias<br/>(bias в fp32, центрирован)"]
    SCORES --> TOPK["top-8 из 128 экспертов"]
    ROUTER --> WEIGHTS["w = softmax(logits выбранных)<br/>нормировка суммы w = 1"]

    TOPK --> CAP{"training и<br/>moe_capacity_factor=2.0?"}
    CAP -->|"да"| DROP["cap = 2 · N · 8 / 128<br/>лишние слоты дропаются"]
    CAP -->|"нет (eval/инференс)"| NODROP["dropless-путь<br/>(только защитный лимит памяти)"]

    DROP --> SORT["Сортировка по expert_id<br/>сгруппированные токены"]
    NODROP --> SORT
    WEIGHTS --> SORT

    SORT --> GU["grouped_mm: experts.gate_up<br/>128 × 512 × 1536<br/>(gate и up одним матмулом)"]
    GU --> SILU["split → SiLU(gate) · up"]
    SILU --> DOWN["grouped_mm: experts.down<br/>128 × 1536 × 256"]
    DOWN --> SCALE["× w, scatter_add по токенам"]

    X --> SHARED["Общий эксперт: 1 × FFN 1536 → 512 → 1536<br/>(всегда активен)"]
    SHARED --> SUM["acc = routed + shared"]
    SCALE --> SUM
    SUM --> OUT["moe_out: B × T × 1536"]

    TOPK --> LOAD["load: доля токенов на эксперта"]
    LOAD --> BIAS["update_balance каждый шаг:<br/>b += 0.05 · sign(mean − load)<br/>затем b −= mean(b)"]
    BIAS -.-> SCORES
```

- `num_experts=128`, `num_experts_per_tok=8`, `num_shared_experts=1`,
  `moe_intermediate_size=256`, `shared_intermediate_size=512`.
- Роутинг: top-k по `logits + router_bias` (в пространстве логитов), веса —
  softmax по исходным логитам выбранных экспертов.
- Балансировка: loss-free bias-контроллер DeepSeek-V3 (`balance_update_rate=0.05`,
  интервал 1 шаг); Switch-style aux-loss по умолчанию отключён (`router_aux_loss_coef=0.0`).
- `gate_up` хранится одним параметром `(E, 2·ffn, H)`; на GPU считаются
  через `torch._grouped_mm` без padded-буферов, на CPU — fallback по экспертам.
- В `model.train()` действует capacity drop; в `eval()`/инференсе дропа нет,
  чтобы ответ не зависел от длины контекста.

## PLE / Engram (таблица n-грамм в CPU RAM)

```mermaid
flowchart TD
    TOK["input_ids: B × T"] --> SHIFT["shift_right_ignore_eos<br/>для order=2 и order=3<br/>(не переходит через </s>)"]
    SHIFT --> HASH["splitmix64-множители<br/>XOR-смешивание токенов n-граммы"]
    HASH --> IDX["idx = mixed mod prime_h + offset_h<br/>16 голов: 2 порядка × 8 голов<br/>у каждой головы свой простой модуль"]
    IDX --> GATHER["Сбор строк таблицы на CPU<br/>EngramTable: 16.78M × 96 bf16<br/>pinned + non_blocking H2D"]
    GATHER --> EMB["ple_emb: B × T × 1536<br/>(16 голов × 96)"]

    EMB --> KP["key_proj: 1536 → 1536<br/>+ RMSNorm"]
    X["x: B × T × 1536"] --> QN["query = RMSNorm(x)"]
    KP --> DOT["gate = sign · sqrt(abs(gate))<br/>gate = dot(key, query) / √1536<br/>→ σ(gate)"]
    QN --> DOT
    EMB --> VP["value_proj: 1536 → 1536"]
    DOT --> GATED["gated = σ(gate) · value"]
    VP --> GATED

    GATED --> NORM["RMSNorm"]
    NORM --> CONV["Causal depthwise Conv1d<br/>groups=1536, kernel=4, dilation=3<br/>+ SiLU (стартует с нулевых весов)"]
    CONV --> OUT["PLE-выход = gated + conv_out"]
    GATED --> OUT
```

- `use_engram=true`, `engram_orders=(2,3)`, `engram_heads_per_order=8`
  (итого 16 голов), `engram_ple_head_dim=96`, `engram_head_bucket=2²⁰`.
- Таблица — не `nn.Parameter`, а отдельный CPU-тензор; она не входит в
  `total/active`, не обновляется основным AdamW/AGC/EMA, а тренируется
  отдельным разреженным Adam только по затронутым строкам и сохраняется в
  отдельный `engram.pt`.
- PLE добавляется к residual-потоку перед слоем `1` (0-based).

## Особенности инференса

```mermaid
flowchart TD
    CHAT["ChatSession:<br/>между репликами ставится EOS"] --> ISOLATED["Каждый ход — отдельный документ<br/>после </s>"]
    ISOLATED --> RESETDOC["document masking разделяет реплики<br/>маска, DeltaNet state и PLE conv<br/>сбрасываются на границе"]
    ISOLATED --> NOHIST["предыдущие реплики до EOS<br/>не видны attention"]
    ISOLATED --> PREFILL["Каждый ход заново префиллит<br/>промпт с историей и EOS"]

    PREFILL --> CACHE["InferenceCache на один ход"]
    CACHE --> KV["GQA-слои: KV-буферы"]
    CACHE --> DST["DeltaNet-слои: state + conv_hist"]
    CACHE --> PLC["PLE-слой: история dilated conv"]

    MODEL_EOS["EOS, сгенерированный моделью"] --> STOP["конец ответа<br/>в историю не попадает"]
    STOP --> NEXT["следующий ход:<br/>EOS добавляется format_chat_prompt"]
    NEXT -.-> CHAT

    OPT["--no-turn-eos / turn_eos=False"] --> OLDDOC["весь диалог — один документ<br/>история видна attention,<br/>но state тянется через все реплики"]
```

- По умолчанию `format_chat_prompt` ставит `</s>` после каждой завершённой
  пары «пользователь / ассистент». Поэтому каждый следующий ход — новый
  документ: document masking разделяет реплики, а состояние DeltaNet и
  PLE-свёртка сбрасывается на границе. Предыдущие реплики после `</s>`
  вниманию недоступны.
- Кэш между ходами не переиспользуется: каждый ход заново префиллит промпт
  (история остаётся в промпте, но отделена EOS).
- Режим `turn_eos=False` (CLI: `--no-turn-eos`) возвращает прежнее поведение,
  когда весь диалог — один документ и история видна модели.
