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
    attention_scaling: float = 1.0

    # -------- полносвязное внимание (GQA + гейт выхода) --------
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: int = 128
    use_attention_bias: bool = True
    use_attention_output_gate: bool = True

    # -------- Gated DeltaNet (линейное внимание) --------
    num_linear_value_heads: int = 12
    linear_value_head_dim: int = 128
    linear_conv_kernel: int = 4
    # чанк для torch-пути; на GPU используется Triton-ядро fla (со своим чанком).
    # 256 вместо 64: в 4 раза меньше последовательных итераций Python-цикла —
    # на GPU это последовательная цепочка запусков, она и была узким горлышком
    linear_chunk_size: int = 256
    # 1 слой полноценного внимания на каждые `linear_layers_ratio` трансформер-слоёв
    linear_layers_ratio: int = 4

    # -------- MoE --------
    # 1.994B полных / 0.399B активных (sparse ratio 5.0x)
    num_experts: int = 112
    num_experts_per_tok: int = 8  # активных маршрутизируемых эксперта
    num_shared_experts: int = 1
    moe_intermediate_size: int = 256
    shared_intermediate_size: int = 512
    router_top_k: int = 8  # всегда == num_experts_per_tok
    use_aux_loss_free_balance: bool = True
    # Switch-style aux-loss на sigmoid-вероятностях: при дрейфе логитов в
    # -15..-35 сигмоида насыщается, и его градиент фактически нулевой (в логе
    # aux 0.0000). Оставляем как есть (совместимость/лог), балансировка
    # нагрузки идёт bias-контроллером в пространстве логитов.
    router_aux_loss_coef: float = 0.01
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
    # Эксперты считаем группами, чтобы пик (E, C, H) не съедал VRAM на длинном
    # seq. На seq 16384 группа 28 и 56 дают одинаковые ~7.0k tok/s (bmm уже
    # насыщен), но 28 оставляет на ~0.13 ГиБ меньше пика. 0 — без чанкования.
    moe_expert_chunk: int = 28
    # down-проекция экспертов считается подгруппами уже выбранной группы:
    # (group*maxc, H) целиком при seq 16384 — ~0.4 ГиБ, плюс столько же на
    # gather. Подгруппы режут пик рекомпиляции, не меняя математику.
    # 0 — считать всю группу разом.
    moe_down_chunk: int = 8
    router_dtype_str: str = "float32"

    # -------- MTP (multi-token prediction) --------
    # Выключен: на seq 16384 MTP-слой (~147M параметров + второй проход по
    # словарю) не влезал в 16 ГиБ. Включать обратно — только с seq <= 8192.
    num_mtp_layers: int = 0
    mtp_loss_weight: float = 0.1

    # -------- engram / PLE (таблица n-грамм вне GPU) --------
    # Как в Qwen3.8-Flash-Next: на каждый слой берётся маленький вектор из
    # большой таблицы по хэшу последних `order` токенов. Таблица живёт в RAM,
    # на GPU уходят только собранные строки; в llama.cpp её грузят через --ple.
    #
    # use_engram по умолчанию False: старые чекпоинты не содержат таблицы,
    # включается флагом `train.py --engram` (или полем в config.json).
    use_engram: bool = False
    # Архитектура таблицы:
    #   "add" — старый engram: на каждый слой свой вектор, прибавляется к
    #           residual через engram_proj (совместимость с текущими прогонами);
    #   "ple" — Qwen4 PLE: один слой, 8 голов на порядок n-граммы, общий
    #           key/value-гейт и dilated depthwise conv (см. engram.py).
    engram_arch: str = "add"
    # порядки n-грамм (2 = биграммы, 3 = триграммы); каждый — свой блок строк
    engram_orders: tuple[int, ...] = (2, 3)
    # --- старый engram ("add") ---
    # строк на порядок (степень двойки). 2^19 x 2 порядка x 12 слоёв x 128 =
    # ~1.6B параметров. Дальше увеличивать смысла мало: на шаг и так трогается
    # почти весь батч n-грамм (~232k строк), т.е. скорость уже не падает, но
    # растут RAM (~10 байт/параметр) и чекпоинт (4 байта/параметр на файл).
    engram_buckets: int = 1 << 19
    # размер эмбеддинга на слой. 128 при seq 16384 — это 48 МиБ на GPU за
    # микробатч (12 слоёв x B*T*128 bf16); 256 стоил бы +130 МиБ пика и не
    # влезал в 16 ГиБ вместе с моделью. Ёмкость добираем числом строк.
    engram_dim: int = 128
    # --- PLE ("ple") ---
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
        """Слой i — линейное внимание (кроме нулевого, как в Qwen3-Next)."""
        return i % self.linear_layers_ratio != 0

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def __post_init__(self) -> None:
        # из config.json кортеж приходит списком
        self.engram_orders = tuple(int(o) for o in self.engram_orders)
        self.engram_arch = str(self.engram_arch).lower()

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
        if self.engram_arch not in ("add", "ple"):
            raise ValueError(
                f"engram_arch должен быть 'add' или 'ple', получено "
                f"{self.engram_arch!r}"
            )
        if self.use_engram:
            if not self.engram_orders or min(self.engram_orders) < 2:
                raise ValueError("engram_orders должны быть >= 2")
            if max(self.engram_orders) > 8:
                raise ValueError("engram_orders: слишком длинные n-граммы (> 8)")
            if tuple(self.engram_orders) != tuple(sorted(set(self.engram_orders))):
                raise ValueError("engram_orders должны быть отсортированы без повторов")
            if self.engram_arch == "add":
                b = int(self.engram_buckets)
                if b <= 0 or b & (b - 1):
                    raise ValueError("engram_buckets должна быть степенью двойки")
                if self.engram_dim <= 0:
                    raise ValueError("engram_dim должен быть > 0")
            else:  # ple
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
    # данные: готовые uint16-бинарники из tools/build_corpus.py
    # (имя "manifest" историческое — это не JSON, а путь к .bin)
    train_manifest: str = "data/ru/train.bin"
    # train_eval.bin собран из того же начала потоков, что и train.bin,
    # поэтому он НЕ held-out. heldout_fw2.bin — файлы FineWeb2 после отсечки train.
    eval_manifest: str = "data/ru/heldout_fw2.bin"

    # размеры батча (в токенах): seq_len * accum = токенов на шаг оптимизатора
    # Держим 64k токенов/шаг: seq 16384 x accum 4 (было 8192 x 8).
    # MTP выключен (num_mtp_layers=0) — он освобождает ~0.8 ГиБ, которых
    # хватает на seq 16384, и ~25% compute на токен.
    seq_len: int = 16384
    micro_batch_seqs: int = 1
    gradient_accumulation_steps: int = 8

    # оптимизация
    optimizer: str = "int8_adamw"
    lr: float = 1.0e-3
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
    warmup_steps: int = 2000      # 131M токенов при 64k/шаг

    # engram / PLE: свой LR у таблицы (она стартует с нуля, даже если остов
    # уже обучен) и мягкий прогрев, чтобы первые шаги не дёрнули таблицу.
    # lr таблицы масштабируется тем же косинусом, что и основной.
    engram_lr: float = 5.0e-4
    engram_warmup_steps: int = 1000
    engram_eps: float = 1e-8    # 64k токенов/шаг (8192 x 8). До 54.5k шли по 32k, дальше по 64k:
    # 54.5k*32k + (125k-54.5k)*64k ≈ 6.3B токенов суммарно.
    max_steps: int = 160_000
    seed: int = 1234

    # смешанная точность / память
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    # Держать сохранённые для backward входы чекпоинт-сегментов в CPU RAM.
    # На seq 16384 освобождает ~0.6 ГиБ. Раньше копии шли через
    # torch.empty(pin_memory=True) на каждый тензор и резали скорость
    # 7.0k -> 4.8k tok/s; сейчас буферы переиспользуются из пула
    # (_PinnedBufferPool), поэтому опция снова дешёвая и по умолчанию
    # включена для PLE в start_train.sh.
    offload_activations: bool = False
    torch_compile: bool = False

    # EMA весов (держим в CPU RAM: без fp32 master-весов он реально спасает сходимость)
    use_ema: bool = True
    # decay применяется на каждое обновление (раз в ema_update_every шагов),
    # поэтому горизонт в шагах ≈ ema_update_every / (1 - decay).
    # 0.99 при обновлении раз в 20 шагов -> ~2000 шагов (~131M токенов):
    # достаточно гладко, чтобы гасить осцилляцию raw-весов, и не тянет
    # за собой случайную инициализацию.
    ema_decay: float = 0.99
    ema_offload: bool = True
    ema_update_every: int = 20  # перенос весов на CPU дорогой, каждый шаг не нужен

    # журналирование и чекпоинты
    log_interval: int = 20
    eval_interval: int = 500
    # Eval намеренно считаем на 4096: те же окна, что и во всей истории
    # (Random(42) + seq_len), поэтому цифры сравнимы, и вдвое меньше памяти.
    eval_seq_len: int = 4096
    eval_batches: int = 100
    save_interval: int = 500     # ~3 ч при 64k/шаг и 6k tok/s
    keep_last: int = 5
    output_dir: str = "runs/qwen38-moe-2b"
    block_size_cache_mb: int = 8192

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


def load_config(path: str) -> tuple[ModelConfig, TrainConfig]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    mc = ModelConfig(**raw.get("model", {}))
    tc = TrainConfig(**raw.get("train", {}))
    mc.validate()
    return mc, tc
