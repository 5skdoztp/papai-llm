"""Конфигурация модели — единый источник истины по размерам.

Экземпляр сериализуется в JSON рядом с чекпоинтом, чтобы воспроизводимость
не зависела от кода в git.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields


@dataclass
class ModelConfig:
    # -------- словари --------
    vocab_size: int = 65536
    tie_word_embeddings: bool = True

    # -------- остов --------
    hidden_size: int = 1536
    num_hidden_layers: int = 12
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 16384
    # Множитель к стандартному масштабу SDPA 1/sqrt(head_dim).
    # 1.0 — обычное внимание; значение не заменяет стандартный масштаб.
    attention_scaling: float = 1.0
    # Границы документов в упакованных окнах корпуса: </s> в конце
    # документа. При True полное внимание, Gated DeltaNet и свёртки PLE
    # не смешивают токены из разных документов.
    mask_documents: bool = True
    eos_token_id: int = 2

    # -------- полносвязное внимание (GQA + гейт выхода) --------
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: int = 128
    use_attention_output_gate: bool = True

    # -------- Gated DeltaNet (линейное внимание) --------
    num_linear_value_heads: int = 12
    linear_value_head_dim: int = 128
    linear_conv_kernel: int = 4
    # чанк для torch-пути; на GPU используется Triton-ядро fla (со своим чанком).
    # 256 вместо 64: в 4 раза меньше последовательных итераций Python-цикла —
    # на GPU это последовательная цепочка запусков, она и была узким горлышком
    linear_chunk_size: int = 256
    # 1 слой полноценного внимания на каждые `linear_layers_ratio` трансформер-слоёв.
    # full_attention_last=True: полные слои идут в конце каждого блока
    # (для 12 слоёв и ratio=4 — 3,7,11; последний слой полный, как в Qwen4).
    # False — старый порядок (0,4,8,...) для совместимости старых чекпоинтов.
    linear_layers_ratio: int = 4
    full_attention_last: bool = True

    # -------- MoE --------
    # При use_engram=True: 2.078B полных / 0.380B активных (sparse ratio ~5.5x);
    # без PLE-проекций — 2.074B / 0.375B. PLE-таблица (~1.61B) в RAM в total/active
    # не входит.
    num_experts: int = 128
    num_experts_per_tok: int = 8  # активных маршрутизируемых эксперта
    num_shared_experts: int = 1
    moe_intermediate_size: int = 256
    shared_intermediate_size: int = 512
    router_top_k: int = 8  # всегда == num_experts_per_tok
    # Switch-style aux-loss на sigmoid-вероятностях отключён (0): при дрейфе
    # логитов сигмоида насыщается, и его градиент фактически нулевой; балансировку
    # тянет bias-контроллер. При >0 aux считается и добавляется к loss (старый режим).
    router_aux_loss_coef: float = 0.0
    balance_update_rate: float = 0.05   # шаг контроллера разгрузки (bias, в логитах)
    balance_update_interval: int = 1    # DeepSeek-V3 обновляет bias каждый шаг;
                                        # при 20+ роутер успевал «схлопнуться»
    # предел слотов на эксперта = factor * (n*k/E). Защита памяти от перекоса:
    # без него maxc растёт и паддинг (E*maxc, H) съедает VRAM. 0 — без предела.
    # 2.0: меньше дропа = больше токенов реально считается экспертами (а не
    # выбрасывается), т.е. БОЛЬШЕ памяти и вычислений. На 16 ГиБ запаса нет:
    # 3.0 и 4.0 дают OOM уже на шаге 0 (свежий роутер ~равномерный -> drop 0,
    # худший случай по памяти). Поэтому снижать drop через capacity нельзя;
    # остаётся балансировка роутера (см. balance_update_rate).
    moe_capacity_factor: float = 2.0
    # Исторические поля padded/bmm-пути: сейчас MoE считает экспертов одним
    # torch._grouped_mm по реальным токенам (без padded-буферов), поэтому
    # значения не влияют на forward. Оставлены для совместимости старых
    # config.json/чекпоинтов и CLI-флагов.
    moe_expert_chunk: int = 28
    moe_down_chunk: int = 8
    router_dtype_str: str = "float32"

    # -------- MTP (multi-token prediction) --------
    # Выключен: на seq 16384 MTP-слой (~147M параметров + второй проход по
    # словарю) не влезал в 16 ГиБ. Включать обратно — только с seq <= 8192.
    num_mtp_layers: int = 0
    mtp_loss_weight: float = 0.1

    # -------- PLE (таблица n-грамм вне GPU) --------
    # Qwen4-style PLE: по хэшу последних `order` токенов из большой таблицы
    # в RAM берётся вектор, гейтится residual'ом и добавляется к нему через
    # dilated depthwise conv. Таблица — не Parameter, поэтому её не трогают
    # AGC/EMA/основной оптимизатор; обновляется отдельным разреженным Adam'ом.
    #
    # use_engram по умолчанию False: старые чекпоинты не содержат таблицы,
    # включается флагом `train.py --engram` (или полем в config.json).
    use_engram: bool = False
    # порядки n-грамм (2 = биграммы, 3 = триграммы); каждый — свой блок строк
    engram_orders: tuple[int, ...] = (2, 3)
    # 0-based индекс слоя, в который входит PLE (Qwen4: ple_layer_ids=[2] —
    # их второй слой, у нас слой 1). Один слой: абляция Qwen4 показала, что
    # больше слоёв не даёт выигрыша.
    engram_ple_layer: int = 1
    # голов на каждый порядок n-граммы. У каждой головы свой простой модуль
    # (prime) и свой блок строк таблицы — так коллизии хэшей не складываются.
    engram_heads_per_order: int = 8
    # база для простых модулей: голова h получает (h+1)-е простое после
    # 2^20-1. 16 голов x ~2^20 строк x 96 dim = ~1.6B параметров.
    engram_head_bucket: int = 1 << 20
    # dilated depthwise conv: kernel 4, dilation = max(engram_orders) (=3).
    engram_conv_kernel: int = 4
    # EOS: n-граммы не переходят через границу документа (как в Qwen4
    # `_shift_right_ignore_eos`); для нашего корпуса </s> = 2.
    engram_eos_token_id: int = 2
    # seed для splitmix64-множителей хэша (не путать с TrainConfig.seed).
    engram_seed: int = 42

    # -------- dropout (препринт: держим нулевым) --------
    hidden_dropout: float = 0.0

    # ---------------- хелперы ----------------
    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def v_dim(self) -> int:
        return self.num_linear_value_heads * self.linear_value_head_dim

    @property
    def n_attn_layers(self) -> int:
        return self.num_hidden_layers // self.linear_layers_ratio

    @property
    def n_linear_layers(self) -> int:
        return self.num_hidden_layers - self.n_attn_layers

    @property
    def engram_ngram_heads(self) -> int:
        """Число голов PLE: heads_per_order на каждый порядок n-граммы."""
        return len(self.engram_orders) * self.engram_heads_per_order

    @property
    def engram_ple_head_dim(self) -> int:
        """Размер вектора одной головы PLE (hidden / число голов)."""
        return self.hidden_size // self.engram_ngram_heads

    def is_linear_layer(self, i: int) -> bool:
        """Слой i — линейное внимание (Gated DeltaNet), иначе полное GQA."""
        if self.full_attention_last:
            return (i + 1) % self.linear_layers_ratio != 0
        return i % self.linear_layers_ratio != 0

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelConfig":
        """Собрать конфиг из словаря с совместимостью старых чекпоинтов.

        В старых config.json нет поля full_attention_last: там полное
        внимание стояло на слоях 0,4,8,..., поэтому для них сохраняем
        старый порядок (False). Новые конфиги всегда сохраняют поле явно.
        """
        raw = dict(raw)
        if "full_attention_last" not in raw:
            raw["full_attention_last"] = False
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw)

    def __post_init__(self) -> None:
        # из config.json кортеж приходит списком
        self.engram_orders = tuple(int(o) for o in self.engram_orders)

    def validate(self) -> None:
        if self.router_top_k != self.num_experts_per_tok:
            raise ValueError("router_top_k должен совпадать с num_experts_per_tok")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size должен делиться на num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads должен делиться на num_key_value_heads")
        if self.num_linear_value_heads % self.num_attention_heads:
            raise ValueError(
                "num_linear_value_heads должен делиться на num_attention_heads "
                "(GQA в линейном внимании)"
            )
        if self.num_experts_per_tok > self.num_experts:
            raise ValueError("num_experts_per_tok > num_experts")
        if not 0 <= self.eos_token_id < self.vocab_size:
            raise ValueError("eos_token_id вне словаря")
        if self.use_engram:
            if not self.engram_orders or min(self.engram_orders) < 2:
                raise ValueError("engram_orders должны быть >= 2")
            if max(self.engram_orders) > 8:
                raise ValueError("engram_orders: слишком длинные n-граммы (> 8)")
            if tuple(self.engram_orders) != tuple(sorted(set(self.engram_orders))):
                raise ValueError("engram_orders должны быть отсортированы без повторов")
            if self.engram_heads_per_order < 1:
                raise ValueError("engram_heads_per_order должен быть >= 1")
            if self.engram_head_bucket < 16:
                raise ValueError("engram_head_bucket должен быть >= 16")
            if not 0 <= self.engram_ple_layer < self.num_hidden_layers:
                raise ValueError(
                    f"engram_ple_layer={self.engram_ple_layer} вне "
                    f"диапазона 0..{self.num_hidden_layers - 1}"
                )
            if self.hidden_size % self.engram_ngram_heads:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) должен делиться на "
                    f"число голов PLE ({self.engram_ngram_heads} = "
                    f"{len(self.engram_orders)} порядков x "
                    f"{self.engram_heads_per_order} голов)"
                )
            if self.engram_conv_kernel < 1:
                raise ValueError("engram_conv_kernel должен быть >= 1")
            if not 0 <= self.engram_eos_token_id < self.vocab_size:
                raise ValueError("engram_eos_token_id вне словаря")

    def assert_consistent(self) -> None:  # обратная совместимость старых вызовов
        self.validate()


@dataclass
class TrainConfig:
    # данные
    # данные: готовые uint16-бинарники из tools/build_mix.py (или build_corpus.py)
    # (имя "manifest" историческое — это не JSON, а путь к .bin)
    # trainmix-math.bin — сбалансированный микс на ~11B токенов, перетокенизирован
    # bpe-64k-math.json (только одиночные цифры 0-9 + мат. символы):
    # FineWeb2-HQ (quality_score >= 0.5) 45.2%, Librusec 22.8%,
    # Taiga (проза + новости) 15.8%, Wikipedia 11.7%, Habr 4.4% (+ math_synth).
    train_manifest: str = "data/ru/trainmix-math.bin"
    # train_eval.bin собран из того же начала потоков, что и train.bin,
    # поэтому он НЕ held-out. heldout_fw2-math.bin — файлы FineWeb2 после
    # отсечки train (та же выборка файлов), перетокенизированные math-токенизатором.
    eval_manifest: str = "data/ru/heldout_fw2-math.bin"
    # Несколько held-out корпусов: {"ru": path, "code": path, "enwiki": path}.
    # Если задано, Trainer оценивает каждый и пишет per-corpus CE; иначе
    # используется одиночный eval_manifest (обратная совместимость).
    eval_manifests: dict[str, str] = field(default_factory=dict)

    # SFT (опционально): упакованный поток *.tokens.bin + *.mask.bin из
    # tools/build_sft_data.py. Если заданы, Trainer обучается на нём с
    # маскированием prompt-токенов (labels=-100), а train_manifest не
    # используется как основной поток. Для борьбы с забыванием можно
    # подмешивать сырой LM-корпус: sft_replay_manifest + sft_replay_prob.
    sft_tokens_manifest: str = ""
    sft_mask_manifest: str = ""
    sft_replay_manifest: str = ""
    sft_replay_prob: float = 0.0

    # размеры батча (в токенах): seq_len * accum = токенов на шаг оптимизатора
    # 131072 токена/шаг: seq 8192 x accum 16 (эффективный батч сохранён;
    # ранее seq 16384 x accum 8). Короче seq — меньше пик активаций на 16 ГиБ,
    # а grouped_mm убирает padded-переплату экспертов.
    # MTP выключен (num_mtp_layers=0) — он освобождает ~0.8 ГиБ и ~25% compute.
    seq_len: int = 8192
    micro_batch_seqs: int = 1
    gradient_accumulation_steps: int = 16

    # оптимизация
    optimizer: str = "int8_adamw"
    lr: float = 1.3e-3
    min_lr: float = 1.0e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    # Клип градиентов:
    #   "global" — прежний clip_grad_norm_ (масштабирует все градиенты разом);
    #   "agc"    — покомпонентный адаптивный клип: ||g_i|| <= agc_clip_factor*||p_i||,
    #              для MoE-экспертов — по каждому эксперту отдельно.
    grad_clip_mode: str = "agc"
    grad_clip: float = 1.0        # используется в режиме "global"
    agc_clip_factor: float = 0.01  # lambda: клип при ||g||/||p|| > lambda
    agc_eps: float = 1e-3          # защита от деления на ноль
    agc_per_expert: bool = True    # клипать 3D-тензоры экспертов по экспертам
    agc_backstop: float = 3.0      # >0 — глобальный клип после AGC (страховка):
                                    # обычная норма ~0.5, поэтому 3.0 не мешает,
                                    # но выброс 100+ (шаг 83.4k уронил модель)
                                    # срезается до безопасного шага
    agc_log_spike: float = 5.0     # печатать top-3 тензоров при gn выше порога
    warmup_steps: int = 700

    # engram / PLE: свой LR у таблицы (она стартует с нуля, даже если остов
    # уже обучен) и мягкий прогрев, чтобы первые шаги не дёрнули таблицу.
    # lr таблицы масштабируется тем же косинусом, что и основной.
    engram_lr: float = 5.0e-4
    engram_warmup_steps: int = 1000
    engram_eps: float = 1e-8
    max_steps: int = 76_000    # 76000 × 131072 ≈ 9.96B токенов
    seed: int = 1234

    # смешанная точность / память
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    # Держать сохранённые для backward входы чекпоинт-сегментов в CPU RAM.
    # На seq 16384 освобождало ~0.6 ГиБ, но стоило ~13% tok/s (D2H/H2D).
    # После seq 8192 + grouped_mm пик помещается в 16 ГиБ без offload,
    # поэтому по умолчанию выключено.
    offload_activations: bool = False
    # Селективный torch.compile только MoE-блоков (dynamic=True): горячий
    # блок быстрее ~25%, пик активаций существенно ниже; на CPU пропускается.
    torch_compile: bool = True
    # Не оборачивать в activation checkpointing последние N слоёв: их
    # активации освобождаются раньше и (с torch.compile MoE) не поднимают пик
    # памяти, а recompute-проход для них исчезает: ~+8% скорости шага.
    # 0 — чекпоинтить все слои, как раньше.
    decheckpoint_tail_layers: int = 4

    # EMA весов (держим в CPU RAM: без fp32 master-весов он реально спасает сходимость)
    use_ema: bool = True
    # decay применяется на каждое обновление (раз в ema_update_every шагов),
    # поэтому горизонт в шагах ≈ ema_update_every / (1 - decay).
    # 0.99 при обновлении раз в 20 шагов -> ~2000 шагов (~262M токенов
    # при 131072 токена/шаг): достаточно гладко, чтобы гасить осцилляцию
    # raw-весов, и не тянет за собой случайную инициализацию.
    ema_decay: float = 0.99
    ema_offload: bool = True
    ema_update_every: int = 20  # перенос весов на CPU дорогой, каждый шаг не нужен

    # журналирование и чекпоинты
    log_interval: int = 10
    eval_interval: int = 1000
    # Eval намеренно считаем на 4096: те же окна, что и во всей истории
    # (Random(42) + seq_len), поэтому цифры сравнимы, и вдвое меньше
    # памяти, чем при обучении на seq 8192.
    eval_seq_len: int = 4096
    eval_batches: int = 100
    save_interval: int = 1000     # ~4.2 ч при 131k токенов/шаг и ~4.4k tok/s
    # С PLE один чекпоинт ~17 ГБ (model.pt + engram.pt): 5 последних ≈ 85 ГБ.
    keep_last: int = 3
    output_dir: str = "runs/papai03-moe-2b"
    block_size_cache_mb: int = 8192

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


def load_config(path: str) -> tuple[ModelConfig, TrainConfig]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    mc = ModelConfig.from_dict(raw.get("model", {}))
    tc = TrainConfig(**raw.get("train", {}))
    mc.validate()
    return mc, tc
