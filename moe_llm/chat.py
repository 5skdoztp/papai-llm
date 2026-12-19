"""Чат-сессия поверх инференса: история реплик, обрезка контекста, стриминг.

Модель — базовая (обученного chat-template нет), поэтому формат диалога
простой текстовый: реплики с метками ролей::

    Система: ...
    Пользователь: ...
    Ассистент: ...
    Пользователь: ...
    Ассистент:

Служебные токены (``</s>`` и т.п.) между репликами не ставятся: EOS в этой
модели — граница документа, и на ней обнуляются маска внимания, состояние
DeltaNet и PLE-свёртка. Без EOS весь диалог остаётся одним документом, и
модель видит предыдущие реплики. EOS, сгенерированный как конец ответа,
останавливает генерацию и в историю не попадает.

Кэш инференса между репликами не переиспользуется: каждая реплика заново
префиллит видимую историю (проще и корректно при скользящем окне).
"""

from __future__ import annotations

import time
from typing import Callable

from .inference import generate

DEFAULT_USER_TAG = "Пользователь"
DEFAULT_ASSISTANT_TAG = "Ассистент"
DEFAULT_SYSTEM_TAG = "Система"


def format_chat_prompt(
    history: list[tuple[str, str]],
    user_text: str,
    *,
    system: str = "",
    user_tag: str = DEFAULT_USER_TAG,
    assistant_tag: str = DEFAULT_ASSISTANT_TAG,
    system_tag: str = DEFAULT_SYSTEM_TAG,
) -> str:
    """Текст промпта: система, история пар (пользователь, ассистент),
    новая реплика пользователя и открытый префикс ответа ассистента."""
    parts: list[str] = []
    if system:
        parts.append(f"{system_tag}: {system}\n")
    for user, assistant in history:
        parts.append(f"{user_tag}: {user}\n{assistant_tag}: {assistant}\n")
    parts.append(f"{user_tag}: {user_text}\n{assistant_tag}: ")
    return "".join(parts)


class StreamDecoder:
    """Потоковое декодирование токенов ByteLevel BPE.

    Токен ByteLevel может содержать часть многобайтового UTF-8 символа
    (кириллица, эмодзи). Неполный хвост ``decode`` отдаёт как U+FFFD,
    поэтому такие символы придерживаются до прихода следующих токенов.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self._shown = ""

    def feed(self, token_id: int) -> str:
        self.ids.append(int(token_id))
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        stable = text.rstrip("\ufffd")
        return self._advance(stable)

    def finish(self) -> str:
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        return self._advance(text)

    @property
    def text(self) -> str:
        return self._shown

    def _advance(self, text: str) -> str:
        if text.startswith(self._shown):
            delta = text[len(self._shown):]
        else:
            # Хвост мог перестроиться (U+FFFD в середине): печатаем только
            # новый суффикс от общего префикса, уже показанное не дублируем.
            n = 0
            limit = min(len(text), len(self._shown))
            while n < limit and text[n] == self._shown[n]:
                n += 1
            delta = text[n:]
        self._shown = text
        return delta


class ChatSession:
    """Диалог с моделью: хранит историю, режет её под окно, стримит ответ."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        max_context: int,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        seed: int | None = 1234,
        system: str = "",
        user_tag: str = DEFAULT_USER_TAG,
        assistant_tag: str = DEFAULT_ASSISTANT_TAG,
        system_tag: str = DEFAULT_SYSTEM_TAG,
        device: str | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_context = int(max_context)
        self.max_new_tokens = int(max_new_tokens)
        if self.max_context < 2:
            raise ValueError("max_context должен быть >= 2")
        if not 1 <= self.max_new_tokens < self.max_context:
            raise ValueError(
                "max_new_tokens должен быть в диапазоне "
                f"[1, {self.max_context - 1}], получено {self.max_new_tokens}"
            )
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)
        self.seed = seed
        self.system = system
        self.user_tag = user_tag
        self.assistant_tag = assistant_tag
        self.system_tag = system_tag
        self.device = device
        self.eos_id = tokenizer.token_to_id("</s>")
        self.history: list[tuple[str, str]] = []
        self.turn = 0

    @property
    def prompt_budget(self) -> int:
        """Максимум токенов промпта: окно минус место под ответ."""
        return self.max_context - self.max_new_tokens

    def reset(self) -> None:
        self.history.clear()
        self.turn = 0

    def format_prompt(self, user_text: str) -> str:
        return format_chat_prompt(
            self.history,
            user_text,
            system=self.system,
            user_tag=self.user_tag,
            assistant_tag=self.assistant_tag,
            system_tag=self.system_tag,
        )

    def _encode_prompt(self, user_text: str):
        """Кодирует промпт, выкидывая старые реплики, пока не влезет в окно.

        При необходимости (одна огромная реплика/системный промпт) режет
        начало токенов. Возвращает (ids, сколько пар выкинуто, сколько
        токенов отрезано).
        """
        trimmed = 0
        while True:
            text = self.format_prompt(user_text)
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) <= self.prompt_budget or not self.history:
                break
            self.history.pop(0)
            trimmed += 1
        truncated = 0
        if len(ids) > self.prompt_budget:
            truncated = len(ids) - self.prompt_budget
            ids = ids[-self.prompt_budget:]
        return ids, trimmed, truncated

    def ask(
        self,
        user_text: str,
        on_token: Callable[[int], None] | None = None,
    ) -> tuple[str, dict]:
        """Отправить реплику и получить (текст ответа, статистика).

        ``on_token(token_id)`` получает каждый сгенерированный токен сразу
        после сэмплирования (включая EOS) — для потокового вывода. Если
        callback бросает ``KeyboardInterrupt``, генерация прерывается,
        частичный ответ сохраняется в истории, а в статистике будет
        ``interrupted=True``.
        """
        if not user_text.strip():
            raise ValueError("пустое сообщение")
        prompt_ids, trimmed, truncated = self._encode_prompt(user_text)
        gen_seed = None if self.seed is None else self.seed + self.turn
        new_ids: list[int] = []

        def _on_token(token_id: int) -> None:
            new_ids.append(int(token_id))
            if on_token is not None:
                on_token(int(token_id))

        t0 = time.perf_counter()
        interrupted = False
        try:
            gen_ids, dt = generate(
                self.model,
                prompt_ids,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                repetition_penalty=self.repetition_penalty,
                max_context=self.max_context,
                eos_id=self.eos_id,
                seed=gen_seed,
                device=self.device,
                on_token=_on_token,
            )
            new_ids = [int(x) for x in gen_ids]
        except KeyboardInterrupt:
            interrupted = True
            dt = time.perf_counter() - t0

        ended_eos = bool(
            self.eos_id is not None and new_ids and new_ids[-1] == self.eos_id
        )
        reply = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        self.history.append((user_text, reply))
        self.turn += 1

        n_text = len(new_ids) - (1 if ended_eos else 0)
        stats = {
            "prompt_tokens": len(prompt_ids),
            "new_tokens": n_text,
            "elapsed": dt,
            "tok_per_s": (n_text / dt) if dt > 0 else 0.0,
            "trimmed_pairs": trimmed,
            "truncated_tokens": truncated,
            "interrupted": interrupted,
            "ended_eos": ended_eos,
            "seed": gen_seed,
        }
        return reply, stats
