# Архитектура модели (Mermaid)

Текущая конфигурация прогона `runs/papai03-moe-2b` (из `config.json` чекпоинта):
`QwenMoE`, 12 слоёв, `hidden_size=1536`, `vocab_size=65536`, связанные
эмбеддинги (`tie_word_embeddings=true`), `max_position_embeddings=16384`,
`mask_documents=true` (граница документа — `</s>`, EOS=2).

| Блок | Параметры |
|---|---|
| Полные параметры | **1.852B** (`1,851,515,076`) |
| Активные параметры на токен | **0.379B** (`379,314,372`) |
| Sparse ratio | 4.88× |
| Эмбеддинги (tied) | 100.7M |
| Роутируемые + общий эксперты | 1.614B |
| PLE-таблица (вне `total/active`, CPU RAM) | 1.611B (16.78M строк × 96) |
| Полное внимание (GQA) | 3 слоя: `0, 4, 8` |
| Линейное внимание (Gated DeltaNet) | 9 слоёв: `1, 2, 3, 5, 6, 7, 9, 10, 11` |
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
        L0["Layer 0: GatedAttention (GQA)<br/>+ MoE"]
        L1["Layer 1: PLE-инъекция<br/>+ GatedDeltaNet + MoE"]
        L23["Layers 2–3: GatedDeltaNet<br/>+ MoE"]
        L4["Layer 4: GatedAttention (GQA)<br/>+ MoE"]
        L57["Layers 5–7: GatedDeltaNet<br/>+ MoE"]
        L8["Layer 8: GatedAttention (GQA)<br/>+ MoE"]
        L911["Layers 9–11: GatedDeltaNet<br/>+ MoE"]
        L0 --> L1 --> L23 --> L4 --> L57 --> L8 --> L911
    end

    EMB --> XIN["x: B × T × 1536"]
    DOC -->|"doc_ctx во все слои"| XIN
    PLEEMB --> L1
    XIN --> L0
    L911 --> NORM["Final RMSNorm"]
    NORM --> HEAD["LM head = token embeddingᵀ<br/>logits: B × T × 65536<br/>(CE считается чанками, fused на CUDA)"]
```

Правило выбора блока: `is_linear_layer(i) = (i % linear_layers_ratio != 0)`,
где `linear_layers_ratio = 4`. Поэтому полное внимание стоит на слоях,
кратных 4 (`0, 4, 8`), остальные слои — Gated DeltaNet.

## Структура DecoderLayer

```mermaid
flowchart LR
    X["x: B × T × H"] --> PLE{"layer_id == engram_ple_layer<br/>(1)?"}
    PLE -->|"да"| PLEADD["x = x + PLELayer(x, ple_emb, doc_ctx)"]
    PLE -->|"нет"| N1["RMSNorm (input_norm)"]
    PLEADD --> N1

    N1 --> KIND{"is_linear_layer?"}
    KIND -->|"i = 0, 4, 8"| ATTN["GatedAttention<br/>GQA + QK-norm + RoPE + output gate"]
    KIND -->|"i = 1,2,3,5,6,7,9,10,11"| DELTA["GatedDeltaNet<br/>delta-rule + decay"]

    ATTN --> R1["x = x + attn_out"]
    DELTA --> R1
    R1 --> N2["RMSNorm (post_attn_norm)"]
    N2 --> MOE["MoEBlock<br/>112 роутируемых, top-8<br/>+ 1 общий эксперт"]
    MOE --> R2["x = x + moe_out"]
    R2 --> OUT["выход слоя"]
```

`PLELayer` не является отдельным слоем стека: его выход добавляется к
residual-потоку перед `input_norm` слоя 1 (0-based индексация).

## GatedAttention (слои 0, 4, 8)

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

    QKV --> CONV["Causal depthwise Conv1d<br/>kernel=4, groups=3072<br/>+ SiLU, без смешивания документов"]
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
    X["x: B × T × 1536"] --> ROUTER["router: Linear 1536 → 112<br/>logits в fp32"]
    ROUTER --> SCORES["scores = logits + router_bias<br/>(bias в fp32, центрирован)"]
    SCORES --> TOPK["top-8 из 112 экспертов"]
    ROUTER --> WEIGHTS["w = softmax(logits выбранных)<br/>нормировка суммы w = 1"]

    TOPK --> CAP{"training и<br/>moe_capacity_factor=2.0?"}
    CAP -->|"да"| DROP["cap = 2 · N · 8 / 112<br/>лишние слоты дропаются"]
    CAP -->|"нет (eval/инференс)"| NODROP["dropless-путь<br/>(только защитный лимит памяти)"]

    DROP --> SORT["Сортировка по expert_id<br/>сгруппированные токены"]
    NODROP --> SORT
    WEIGHTS --> SORT

    SORT --> GU["grouped_mm: experts.gate_up<br/>112 × 512 × 1536<br/>(gate и up одним матмулом)"]
    GU --> SILU["split → SiLU(gate) · up"]
    SILU --> DOWN["grouped_mm: experts.down<br/>112 × 1536 × 256"]
    DOWN --> SCALE["× w, scatter_add по токенам"]

    X --> SHARED["Общий эксперт: 1 × FFN 1536 → 512 → 1536<br/>(всегда активен)"]
    SHARED --> SUM["acc = routed + shared"]
    SCALE --> SUM
    SUM --> OUT["moe_out: B × T × 1536"]

    TOPK --> LOAD["load: доля токенов на эксперта"]
    LOAD --> BIAS["update_balance каждый шаг:<br/>b += 0.05 · sign(mean − load)<br/>затем b −= mean(b)"]
    BIAS -.-> SCORES
```

- `num_experts=112`, `num_experts_per_tok=8`, `num_shared_experts=1`,
  `moe_intermediate_size=256`, `shared_intermediate_size=512`.
- Роутинг: top-k по `logits + router_bias` (в пространстве логитов), веса —
  softmax по исходным логитам выбранных экспертов.
- Балансировка: loss-free bias-контроллер DeepSeek-V3 (`balance_update_rate=0.05`,
  интервал 1 шаг) плюс Switch-style aux-loss с коэффициентом 0.01.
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
    CHAT["ChatSession:<br/>EOS между репликами НЕ ставится"] --> ONEDOC["Весь диалог — один документ<br/>doc_ctx: один сегмент"]
    ONEDOC --> ATT["document masking не делит реплики<br/>внимание видит всю историю"]
    ONEDOC --> STATE["DeltaNet state и PLE conv<br/>тянутся через все реплики"]
    ONEDOC --> PREFILL["Каждый ход заново префиллит<br/>всю видимую историю"]

    PREFILL --> CACHE["InferenceCache на один ход"]
    CACHE --> KV["GQA-слои: KV-буферы"]
    CACHE --> DST["DeltaNet-слои: state + conv_hist"]
    CACHE --> PLC["PLE-слой: история dilated conv"]

    MODEL_EOS["EOS, сгенерированный моделью"] --> STOP["конец ответа<br/>в историю не попадает"]
    STOP --> NEXT["следующий ход:<br/>снова один документ без EOS"]
    NEXT -.-> ONEDOC
    DOC_EOS["EOS-токен в промпте или корпусе"] --> RESET["сброс маски, DeltaNet state<br/>и PLE conv на границе документа"]
```

- `mask_documents=true` разделяет **документы** по `</s>`, но не реплики
  чата: `ChatSession` намеренно не вставляет EOS между ходами.
- Поэтому весь диалог в пределах одного префилла — один документ:
  `doc_ctx` содержит один сегмент, document masking не разделяет реплики,
  внимание видит всю историю, а состояние DeltaNet и PLE-свёртка проходят
  через все реплики.
- Кэш между ходами не переиспользуется: каждый ход заново префиллит всю
  видимую историю. Поэтому состояние не тянется из предыдущей генерации,
  но внутри нового префилла оно единое для всех реплик.
- Если вставить `</s>` между репликами, сбросятся маска внимания, состояние
  DeltaNet и PLE-свёртка, но предыдущие реплики станут невидимы модели.
  Для чата с историей это неприемлемо, поэтому EOS не ставится.
- EOS, сгенерированный моделью как конец ответа, останавливает генерацию и
  в историю не попадает — на следующем ходу границы документа снова нет.
