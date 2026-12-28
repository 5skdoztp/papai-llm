# moe-llm — препреобучение MoE 2B (архитектура в духе Qwen3-Next)

Одна RTX 4070 Ti SUPER (16 ГБ), bf16 + int8 AdamW без fp32 master, Gated DeltaNet +
GQA, ultra-sparse MoE (128 экспертов, 8 активных + 1 общий), полное внимание в
конце каждого блока (слои `3, 7, 11`, последний слой полный) и PLE-таблица n-грамм
в CPU RAM. MTP-слой есть в коде, но по умолчанию выключен (`num_mtp_layers=0`).

**Конфигурация:** 2.078B полных / 0.380B активных параметров на GPU (sparse ratio
~5.5x, с PLE-проекциями) + PLE-таблица ~1.61B параметров в CPU RAM (в `total/active`
не входит). Проверка формул против реальных весов — `tests/test_param_count.py`.

## Текущий прогон: `papai04-moe-2b` (80B)

Сейчас обучается новая RU-dominant модель на 80B-корпусе. Старые чекпоинты
`runs/papai03-moe-2b` (112 экспертов, math-токенизатор) остаются совместимыми,
но требуют своё id-пространство токенов.

* Конфиг: `configs/papai04-moe-2b.json`; чекпоинты и лог —
  `runs/papai04-moe-2b/` (`train.log`, `step-*`).
* Корпус: `data/corpus/trainmix-80b.bin` — **79 999 985 697**
  токенов (~80.0B, 39 473 607 документов; RU 57.54% / EN 38.38% /
  code 4.08%).
* Токенизатор: `data/ru/bpe-64k-code.json`. Он **несовместим** с
  `data/ru/bpe-64k-math.json`, поэтому `papai04` грузится только с code-токенизатором,
  а `papai03` — только с math-токенизатором.
* Батч и гиперпараметры: `seq_len=8192` × `accum=16` = 131 072 ток./шаг,
  `max_steps=610352` (ровно ~80B токенов), `lr 1.3e-3 → 1e-4`, warmup 700,
  EMA 0.99 на CPU, `decheckpoint_tail_layers=3`, `offload_activations=false`,
  PLE включён (`use_engram=true`), MTP выключен.
* Eval каждые 1000 шагов на трёх held-out: `ru` (`data/ru/heldout_ru-code.bin`),
  `code` (`data/ru/heldout_code-code.bin`), `enwiki`
  (`data/ru/heldout_enwiki-code.bin`); в логе печатаются per-corpus CE и
  макро-среднее по трём корпусам.
* Замеренная скорость: **12.1–12.6k ток./с**; пик VRAM —
  `mem@eval 7.84/15.27G max_res 15.27G` (reserved), по `nvidia-smi` ~15.8 ГиБ
  из 16 ГиБ. Чекпоинт ~22 ГБ (`model.pt` 12G + `engram.pt` 6.3G +
  `weights.pt` 3.9G), сохранение каждые 1000 шагов (~3 ч), `keep_last=3`
  (~66 ГБ на диске).
* Результаты eval: шаг 1000 — макро **3.2815** (`ru 4.3510`, `code 2.1029`,
  `enwiki 3.3905`); шаг 2000 — **2.8852** (`ru 3.9120`, `code 1.7434`,
  `enwiki 3.0000`); шаг 3000 — **2.7267** (`ru 3.7161`, `code 1.6185`,
  `enwiki 2.8455`).
* С `papai03` напрямую сравнивать нельзя: другой токенизатор, другой состав
  eval (`heldout_fw2-math.bin` vs три корпуса с макро-усреднением) и другая
  архитектура. По per-byte нормализации улучшение на RU есть, но остальная
  разница — эффект гранулярности токенизатора и состава eval.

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
#    Исторический PLE-прогон 112 экспертов давал ~4.4–4.5k tok/s и ~15.6 ГиБ;
#    текущий `papai04-moe-2b` (128 экспертов) — ~12.2–12.6k tok/s и ~15.27 ГиБ
#    reserved (см. «Память на 16 ГБ»).
```

**Важно про короткие прогоны.** В первых ~50–100 шагах `load_ent` падает
(0.99 → ~0.47), а `drop` доходит до ~83%: скрытые состояния временно
схлопываются к общему направлению, и роутер перестаёт зависеть от входа.
Это **транзиентная фаза**, а не деградация. Таблица ниже — **исторический замер
старой конфигурации** (≈16k токенов/шаг, до исправлений `attention_scaling` и
маски документов); на текущем шаге 131072 токена 250 шагов занимают ~2 часа:

| шаг | load_ent | drop | eval loss |
|---|---|---|---|
| 25 | 0.47 | 84% | 7.80 |
| 50 | 0.67 | 57% | 7.50 |
| 100 | 0.76 | 41% | 6.90 |
| 200 | 0.88 | 23% | 5.88 |
| 250 | 0.85 | 28% | **5.77** |

Модель учится (eval loss падает далеко ниже униграммы), баланс восстанавливается.
Поэтому судить о балансировке по 25 шагам нельзя — для проверки нужен прогон
хотя бы на несколько сотен шагов. `eval loss` — чистый cross-entropy без aux/MTP и
**без capacity-дропа** (дроп работает только в `model.train()`), поэтому он
сопоставим с `tools/perplexity.py`. Числа из старых прогонов, где eval
считался вместе с aux-loss, могут отличаться на ~0.01–0.05.

`train_eval.bin` старого сборщика `build_corpus.py` создаётся **после** train-части,
поэтому до завершения сборки `eval loss` в логе не появится. Текущий eval для
`papai04-moe-2b` — три held-out manifests (`ru`, `code`, `enwiki`, см. выше);
исторический eval `papai03` — `data/ru/heldout_fw2-math.bin` (RU-only FineWeb2
после отсечки train).

## Полный прогон

### Текущий 80B-прогон `papai04-moe-2b`

```bash
# запуск с нуля или продолжение с последнего чекпоинта в runs/papai04-moe-2b
# (перед --resume файл STOP должен отсутствовать)
taskset -c 0-13 nice -n 10 .venv/bin/python -u train.py \
    --config configs/papai04-moe-2b.json 2>&1 | tee -a runs/papai04-moe-2b/train.log

# продолжить после обрыва
rm -f runs/papai04-moe-2b/STOP
taskset -c 0-13 nice -n 10 .venv/bin/python -u train.py \
    --config configs/papai04-moe-2b.json --resume \
    2>&1 | tee -a runs/papai04-moe-2b/train.log

# мягкая остановка: сохраняет чекпоинт на текущем шаге и выходит
touch runs/papai04-moe-2b/STOP
rm runs/papai04-moe-2b/STOP      # обязательно убрать перед --resume
```

`max_steps=610352` при 131 072 ток./шаг — это ~80B токенов; при 12.3k tok/s
полный прогон ≈ **75 суток**. Eval и чекпоинт каждые 1000 шагов (~3 ч),
`keep_last=3`. `--engram` при resume не нужен: `use_engram=true` уже в
конфиге.

### Исторический math-прогон `papai03-moe-2b`

Старые шаги для math-токенизатора (`data/ru/bpe-64k-math.json`, корпус
`trainmix-math.bin`, 112 экспертов, 76 000 шагов ≈ 9.96B токенов):

```bash
# 1. BPE 64k из trainmix (одиночные цифры + мат. символы)
.venv/bin/python -u tools/build_tokenizer_math.py --tokens 300000000 \
    --out data/ru/bpe-64k-math.json

# 2. сбалансированный корпус ~11B токенов (FineWeb2-HQ, Librusec, Taiga,
#    Wikipedia, Habr + math_synth) -> trainmix-math.bin
.venv/bin/python -u tools/build_mix.py

# 3. тест на реальном корпусе: 250 шагов (~1.2 ч), отдельная папка
.venv/bin/python -u train.py --steps 250 --output-dir runs/test-250 \
    --engram

# 4. старый полный прогон через start_train.sh (жёстко пишет в
#    runs/papai03-moe-2b и при resume восстанавливает PLE-геометрию)
tools/start_train.sh
tools/start_train.sh

# мягкая остановка старого прогона
touch runs/papai03-moe-2b/STOP
rm runs/papai03-moe-2b/STOP
```

Чекпоинты пишутся атомарно (`model.pt.tmp` → `os.replace`), поэтому kill
во время сохранения не оставляет битый `model.pt`; `latest_ckpt` при этом
берёт ближайший целый чекпоинт.

Старый math-прогон: 10B токенов при ~4.4k tok/s — около **26 суток**; каждые
500 шагов (~4.2 ч) сохранялся чекпоинт ~17 ГБ (`model.pt` + `engram.pt`),
`keep_last=5` — ~85 ГБ. Следите за свободным местом на диске (новый чекпоинт
пишется до удаления старых).

## Кодовый корпус, plain BPE и multi-corpus eval

Исторический этап расширения корпуса: к русской смеси (~11B токенов)
добавлены код (~5B) и английская Wikipedia (~1B) — итого ~17B токенов
(`trainmix-code.bin`). Текущий рабочий корпус — 80B `trainmix-80b.bin`
(см. выше); `bpe-64k-code.json`, held-out manifests и multi-corpus eval
перешли из этого этапа. Источники:

* `ruediste/codeparrot-github-code-10G` — Python, TypeScript, JavaScript, Go,
  Rust, Java, C++, C#, SQL, Shell, C (конфиг на язык, поле `code`);
* `hasankursun/github-code-2025-language-split` — Kotlin (поле `content`);
* `wikimedia/wikipedia` `20231101.en` — en-wiki.

Доли языков кода из ТЗ (Python 10, TypeScript 10, JavaScript 5, Go 10,
Rust 10, Java 10, C++ 10, C# 6, Kotlin 4, SQL 3, Shell 2, C 2; сумма 82)
нормируются до 100% в `tools/code_corpus.py`. Для каждого языка последние
скачанные шарды зарезервированы под held-out (train- и eval-шарды не
пересекаются); для en-wiki train — шарды 0–6, eval — 7–8.

```bash
# 0. скачать выбранные шарды (идемпотентно; последние шарды = eval)
.venv/bin/python -u tools/download_code_data.py --workers 6

# 1. переобучить code-aware токенизатор: обычный BPE, MorphBPE выключен
#    (смесь 500M токенов в долях RU 11/17, code 5/17, enwiki 1/17)
.venv/bin/python -u tools/build_tokenizer_code.py \
    --tokens 500000000 --out data/ru/bpe-64k-code.json
#    старый MorphBPE-вариант для воспроизводимости: добавить --morph

# 2. собрать code + enwiki и склеить новый корпус (~17B токенов)
#    RU-шарды собираются build_mix.py в mix-code/ru с новым токенизатором.
#    Быстрый параллельный вариант — источник частями (--part-index/--part-count),
#    например fw2 на 10 частей, librusec на 7 (--part-full: файлы целиком),
#    taiga_books/wiki на 2, taiga_news/habr на 1; все процессы на CPU 0-13:
# .venv/bin/python -u tools/build_mix.py --tokenizer data/ru/bpe-64k-code.json \
#     --out-dir data/corpus/mix-code/ru --no-final --no-meta \
#     --only fw2 --part-index 0 --part-count 10   # для индексов 0..9
# .venv/bin/python -u tools/build_mix.py --tokenizer data/ru/bpe-64k-code.json \
#     --out-dir data/corpus/mix-code/ru --no-final --no-meta \
#     --only fw2 --part-count 10 --merge-parts    # склейка частей и обрезка по EOS
#    (так же для остальных источников; последовательный запуск без --part-* тоже работает)
.venv/bin/python -u tools/build_code_dataset.py \
    --tokenizer data/ru/bpe-64k-code.json --only python --no-combine
.venv/bin/python -u tools/build_code_dataset.py --only enwiki --no-combine
.venv/bin/python -u tools/build_code_dataset.py \
    --tokenizer data/ru/bpe-64k-code.json --combine-only
.venv/bin/python -u tools/add_math_source.py \
    --tokenizer data/ru/bpe-64k-code.json \
    --out-dir data/corpus/mix-code \
    --final data/corpus/trainmix-code.bin

# 3. held-out eval по всем корпусам (RU — те же 25 файлов FineWeb2 после
#    отсечки train, code — eval-шарды языков, enwiki — eval-шарды 7–8)
.venv/bin/python -u tools/build_eval_splits.py \
    --tokenizer data/ru/bpe-64k-code.json --tokens-ru 50000000 \
    --tokens-code 20000000 --tokens-enwiki 20000000

# 4. короткий тест на 17B-корпусе с per-corpus CE (через запятую name=path)
#    (текущий 80B-прогон запускается из configs/papai04-moe-2b.json, см. выше)
.venv/bin/python -u train.py --train-manifest \
    data/corpus/trainmix-code.bin \
    --eval-manifests ru=data/ru/heldout_ru-code.bin,code=data/ru/heldout_code-code.bin,enwiki=data/ru/heldout_enwiki-code.bin \
    --output-dir runs/papai-code17b-smoke --engram
.venv/bin/python tools/eval_compare.py runs/papai-code17b-smoke/step-1000 \
    --eval-manifests ru=data/ru/heldout_ru-code.bin,code=data/ru/heldout_code-code.bin,enwiki=data/ru/heldout_enwiki-code.bin
```

Особенности реализации:

* `load_corpus_tokenizer()` в `moe_llm/data.py` при сборке корпусов убирает
  `special=True`-записи из `added_tokens` (оставляя id `<unk>/<s>/</s>/<pad>`
  в vocab). Иначе буквальные строки `<s>`, `</s>`, `<pad>`, `<unk>` в коде
  матчились как спецтокены даже при `add_special_tokens=False`, теряли байты
  и могли вставлять лишний EOS. Декодер и обычные added-токены (операторы,
  ключевые слова, отступы) сохраняются; EOS дописывается явно. Проверка
  round-trip — `tests/test_corpus_tokenizer.py`.
* Код не проходит `normalize()`/Cyrillic-фильтр: отступы, табы и переводы
  строк сохраняются; длинные файлы режутся по строкам без потерь
  (`chunk_code`). Поля языков: `code` у ruediste, `content` у Kotlin.
* Plain BPE по умолчанию (`--morph` опционален); добавленные токены
  сохранены: math-символы, операторы/ключевые слова кода, греческий алфавит
  и токены отступов.
* В `TrainConfig` добавлено поле `eval_manifests` (dict name→path) и
  `--eval-manifests` в `train.py`; при одном старом `eval_manifest` вывод
  `eval loss` прежний, при нескольких печатается среднее и per-corpus CE.
* Первая версия смеси токенизатора считала бюджет в символах по грубым
  оценкам 4.0/2.0/3.0 симв./токен; фактически получилось ~69/25/6% токенов
  вместо 65/29/6%. Оценки заменены на замеренные 4.23/2.73/3.28, после чего
  доли выборки совпали с целевыми. Это не влияет на токенизатор старого
  math-прогона (`data/ru/bpe-64k-math.json` не менялся).
* Сборка RU одним процессом упиралась в ~0.21M ток./с на fw2 (только fw2 —
  ~6.6 ч) при 14 доступных ядрах. `tools/build_mix.py` получил
  `--part-index/--part-count/--part-full/--merge-parts`: части обрабатывают
  свои доли перемешанного списка файлов теми же токенизатором/чанкованием,
  затем склеиваются по порядку индексов и обрезаются по границе EOS до цели
  источника. Токенизация и формат потока эквивалентны обычному прогону;
  единственное отличие — для Librusec при разбиении по файлам `seen_hash`
  дедуплицирует в пределах своей части, а не глобально (дубликаты книг между
  архивными шардами крайне редки). Все процессы запускались через
  `taskset -c 0-13 nice -n 10`, суммарно не более 14 ядер.
* Фактический итог сборки (`data/corpus/trainmix-code.bin`,
  симлинк `data/ru/trainmix-code.bin`): **17,043,878,090 токенов**
  (~34.09 ГБ, uint16). Группы: RU 11,040,133,289 (fw2 5.000B, librusec
  2.500B, taiga_books 1.370B, taiga_news 0.380B, wiki 1.300B, habr 0.490B),
  code 5,001,828,784, enwiki 1,000,017,940, math_synth 1,898,077 (3,049 док.,
  0.011%). По коду Java недобрала 0.06% цели (609.36M из-за объёма 5 train-
  шардов) — это меньше 0.013 п.п. от нормированной доли; суммарный code
  даже немного выше 5B. Остальные языки в пределах +0.01 п.п.
* Held-out eval: RU 49.90M ток. (25 файлов FineWeb2 после отсечки train,
  пересечение с train = 0), code 19.87M (eval-шарды всех 12 языков),
  enwiki 20.00M (шарды 7–8); max id 65440, последний токен EOS=2.
* Активное обучение на старом math-токенизаторе не останавливалось: новые
  id токенов несовместимы со старым чекпоинтом, новый корпус и eval лежат в
  отдельных путях (`trainmix-code.bin`, `mix-code/`, `heldout_*-code.bin`).

### Аудит качества `trainmix-code.bin`

`tools/eval_document_quality.py` сканирует EOS-границы всех шардов
(подтверждено: 17 043 878 090 токенов, 10 898 709 документов), считает
эвристики на выборке 200 `uniform` + 100 `token-weighted` документов на
источник и просит llama.cpp (`/v1/chat/completions`, `temperature=0`,
`enable_thinking=false`, Qwen4-35B-A3B Q8_0) оценить 20+20 документов на
источник по шкале 1–5. `uniform` — средний документ, `token` — средний
токен обучения (длинные документы весят больше).

Итог (`runs/quality-trainmix-code/summary_v2.txt`, `report.md`):
token-weighted оценка корпуса **3.53/5**, bad (1–2) **15.8%**,
good (4–5) **60.8%**; для равновероятного документа — около **3.07/5**
(27.9% bad). Сильные источники: librusec 4.30, taiga_news 4.10,
enwiki 4.10, cpp 3.85, wiki 3.75, go 3.70, python 3.65. Главные
проблемы: **sql** (1.55; 85% bad — дампы `INSERT`/schema), **typescript**
(2.80; 50% bad — generated XML/barrel, 63% подозрительных, 53% токенов в
документах >32k), **javascript** (2.95; минифицированные бандлы/JSONP),
**fw2** (3.15; 30% bad, 5 млрд токенов = 29% корпуса — короткие стабы,
форумный шум, машинный перевод) и **taiga_books** (3.25; 15% bad).
Приоритет очистки: sql → typescript/javascript → fw2 → taiga_books →
shell/generated-хвосты в C#/C/Go/Rust/Java/Python. Длинные документы
librusec/wiki/fw2, наоборот, в среднем качественнее коротких — грубые
фильтры по длине для RU не нужны.

```bash
# аудит корпуса (новый код-токенизатор; судья опционален — --judge-docs 0)
nice -n 10 .venv/bin/python -u tools/eval_document_quality.py \
    --bin data/ru/trainmix-code.bin \
    --tokenizer data/ru/bpe-64k-code.json \
    --out-dir runs/quality-trainmix-code \
    --judge-docs 20 --uniform-heuristic-docs 200 \
    --token-heuristic-docs 100 --judge-workers 3
```

### Новый 80B-корпус `trainmix-80b.bin`

`tools/build_80b.py` собирает исправленную смесь (~80B токенов, RU-dominant)
под тот же code-токенизатор `data/ru/bpe-64k-code.json`. Итог:
**`data/corpus/trainmix-80b.bin`** (uint16 LE, EOS=2),
**79 999 985 697 токенов** (~160.0 ГБ, 39 473 607 документов, EOS совпадает
с числом документов; недобор 14 303 токена — 0.000018% — из-за остановки
источников по границе документа). Метаданные: `trainmix-80b.bin.meta.json`,
состояние сборки — `data/corpus/state_80b`.

Группы: **RU 46.035B (57.54%)**, **EN 30.700B (38.38%)**,
**code 3.265B (4.08%)**. `fw2` снижен с 29.3% до 26.9% старого корпуса;
`sql` (85% bad в аудите) исключён; у code-языков и `fw2`/`taiga_books`
добавлены фильтры от generated/hex/дублей/меню/бойлерплейта/URL-спама,
у `fw2` — порог `quality_score >= 0.15` и уникальность лексики, у
FinePDFs/HPLT — языковые/качественные метафильтры. Длинные качественные
RU-документы (`librusec`, `taiga_proza`, `wiki`, `finepdfs_ru`) не режутся
грубыми фильтрами длины; большие тексты делятся на чанки по абзацам.

| Источник | Токенов | Доля | Док. |
|---|---:|---:|---:|
| fw2 | 21.500B | 26.88% | 15 637 471 |
| taiga_proza | 3.500B | 4.37% | 992 008 |
| librusec | 2.988B | 3.74% | 261 146 |
| taiga_news | 0.360B | 0.45% | 492 492 |
| wiki | 1.200B | 1.50% | 1 400 858 |
| habr | 0.450B | 0.56% | 243 058 |
| ru_news | 1.200B | 1.50% | 3 151 776 |
| wikisource | 0.650B | 0.81% | 222 592 |
| edutexts | 0.135B | 0.17% | 62 249 |
| finepdfs_ru | 8.612B | 10.77% | 1 119 914 |
| hplt_ru | 5.440B | 6.80% | 4 715 999 |
| finepdfs_en | 25.800B | 32.25% | 4 539 351 |
| wiki_en (train-шарды, без held-out 7–8) | 4.900B | 6.13% | 5 216 483 |
| code (11 языков) | 3.265B | 4.08% | 1 418 210 |

Особенности сборки:

* Квоты заданы в `TARGETS`/`PARTS`; каждый source/part пишет в свой
  непересекающийся диапазон сразу в итоговом файле (sparse preallocation),
  затем `finalize_corpus` in-place сдвигает части влево, убирая зазоры
  от остановки на границе EOS, и проверяет `EOS == docs`.
* Удалённые файлы (FinePDFs RU/EN, HPLT) качаются в
  `data/raw/tmp80b_fetch` с ограничением слотов и свободного
  места; задачи с удалёнными файлами запускаются первыми, временные
  parquet удаляются после обработки.
* Первичная сборка дала 79.187B: `librusec` физически выдал 2.988B вместо
  целевых 3.8B. Недобор 812.5M добран `tools/topup_80b.py` из четырёх
  неиспользованных файлов FinePDFs RU (`000_00022/23/24/27.parquet`) с
  атомарным дописыванием в конец и обновлением meta/групп. В `TARGETS`
  исправленная рецептура (librusec 2.97B, finepdfs_ru 8.63B) уже суммирует
  ровно 80B.
* Старые `trainmix-code.bin`, `trainmix-math.bin`, оба токенизатора и
  чекпоинты не изменялись; id-пространство нового корпуса соответствует
  `data/ru/bpe-64k-code.json` (vocab 65 441, sha256 `9e45b706…cad966`).

```bash
# полная сборка (CPU 0-13, nice 10; state/meta в отдельных путях)
taskset -c 0-13 nice -n 10 .venv/bin/python tools/build_80b.py

# прогресс / финализация только из готовых частей
.venv/bin/python tools/build_80b.py --progress
.venv/bin/python tools/build_80b.py --finalize-only

# добор недобора первичной сборки (если librusec не дотянул до квоты)
taskset -c 0-3 nice -n 10 .venv/bin/python tools/topup_80b.py
```

## Минимальный набор бенчмарков рассуждений

Самодостаточный harness на `moe_llm.inference` + HF `datasets` (без установки
`lm_eval`/`evalplus`): `moe_llm/benchmark.py` (скоринг, генерация, грейдеры,
запуск кода в подпроцессах) и CLI `tools/reasoning_bench.py` с конфигом
`configs/reasoning_bench_min.json`. Обёртка `tools/run_reasoning_bench.sh`
дополнительно считает held-out CE и **не стартует, пока жив `train.py`**
(на 16 ГБ VRAM обучение и бенчмарк одновременно не помещаются; `--wait`
дожидается завершения).

Набор задач (27):

* **RU MC** — MERA (`rummlu`, `mathlogicqa`, `simplear`, `rwsd`, `parus`,
  `rutie`, `lcs`, `rcb`, `ruopenbookqa`, `ruworldtree`) и `mmlu_ru`
  (`NLPCoreTeam/mmlu_ru`, 14 042 тестовых вопроса, 57 предметов).
* **EN MC** — ARC-Challenge (test 1172), HellaSwag (validation 10 042),
  WinoGrande (validation 1267), PIQA (validation 1000 из `gimmaru/piqa`),
  MMLU English (test 14 042, 5-shot по dev).
* **Математика** — GSM8K EN (test 1319) и `d0rj/gsm8k-ru` (test), 4-shot,
  greedy, exact match после `####`/последнего числа.
* **Код** — EvalPlus HumanEval+ (164) и MBPP+ (378), MultiPL-E
  (`humaneval-js/go/rs/java/cpp`), CRUXEval-O и CRUXEval-I (800).
  Greedy-генерация, официальные тесты в подпроцессах (timeout 15 с,
  компиляция 30 с); для Java скачивается `javatuples-1.2.jar` в
  `~/.cache/moe-llm-eval`, нужны `node`, `go`, `rustc`, `g++`, `javac/java`.

Протокол и важные оговорки:

* Множественный выбор — log P(вариант | промпт), greedy argmax. Для
  однотокенных вариантов один forward с `last_logits_only=True`; для
  длинных — батчевый скоринг с right-padding (эквивалентность поколоночному
  forward проверяется тестом). Для EN MC считаются `acc` и `acc_norm`
  (средний logprob на токен); основная метрика для ARC/HellaSwag/PIQA —
  `acc_norm`, для WinoGrande/MERA/MMLU — `acc`.
* **MERA:** в HF-репозитории `ai-forever/MERA` сплит `test` отдаёт пустые
  `outputs`. Используются размеченные сплиты: `rummlu`/`lcs` — `public_test`,
  `rwsd`/`parus`/`rcb` — `validation`, `mathlogicqa`/`simplear`/`rutie`/
  `ruopenbookqa`/`ruworldtree` — `train`. Поэтому это локальный
  воспроизводимый замер, а не официальный hidden-test.
* **MMLU/MMLU-RU:** 5-shot на предмет из dev-сплита, ответ извлекается
  скором буквы A/B/C/D (`mmlu_ru` — `dev_yandextranslated`/`test_yandextranslated`
  из `data.tar.gz`).
* **Код:** `pass@1` — один greedy-ответ на задачу; HumanEval+ обвязка
  добавляет `check(entry_point)`, MBPP+ использует `test`/`test_imports`.
  MultiPL-E запускает `prompt + completion + tests` в соответствующем
  рантайме. Отсутствующий рантайм даёт `status=skipped`, а не падение.
* **Held-out CE** считается отдельно `tools/eval_compare.py` (метрика
  cross-entropy/бит-на-токен по корпусам). Для старого math-чекпоинта
  совместим только `data/ru/heldout_fw2-math.bin`; для новой модели с
  `data/ru/bpe-64k-code.json` — `heldout_ru-code.bin`, `heldout_code-code.bin`,
  `heldout_enwiki-code.bin` (id-пространства math/code токенизаторов
  несовместимы).
* Зависимости: `datasets==5.2.0`, `huggingface_hub==2.5.0` (добавлены в
  `requirements.txt`); первая загрузка датасетов идёт с HF Hub, дальше
  работает кэш. Результаты и предсказания сохраняются в
  `--output-dir`: `summary.json`, `summary.txt`, `task_*.json`,
  `predictions_*.jsonl`; `--resume` пропускает успешные задачи.

```bash
# список задач/групп
.venv/bin/python tools/reasoning_bench.py --list-tasks

# дымовой прогон без GPU (крошечная модель / CPU)
CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/reasoning_bench.py \
    --ckpt /tmp/opencode/tiny-bench-ckpt \
    --tokenizer data/ru/bpe-64k-math.json \
    --tasks mera_parus,gsm8k,humaneval_plus --limit 2 --max-new-tokens 16 \
    --device cpu --output-dir /tmp/opencode/bench-smoke

# полный минимальный набор для текущей papai04-модели (обёртка сама
# откажется стартовать, пока train.py жив; --wait дождётся и затем запустит).
# Во время обучения бенчмарк одновременно не запускать: не хватит VRAM.
TOKENIZER=data/ru/bpe-64k-code.json \
CE_MANIFESTS=ru=data/ru/heldout_ru-code.bin,code=data/ru/heldout_code-code.bin,enwiki=data/ru/heldout_enwiki-code.bin \
    bash tools/run_reasoning_bench.sh \
    --ckpt runs/papai04-moe-2b/step-1000 \
    --out-dir runs/reasoning-bench-papai04-moe-2b --wait

# исторический math-чекпоинт papai03 (только math-токенизатор)
bash tools/run_reasoning_bench.sh \
    --ckpt runs/papai03-moe-2b --tokenizer data/ru/bpe-64k-math.json \
    --out-dir runs/reasoning-bench-papai03-moe-2b --wait
```

## Fine-tuning (SFT) старого math-чекпоинта

Раздел описывает **исторический** пайплайн SFT для `runs/papai03-moe-2b/step-76000`
(только math-токенизатор `data/ru/bpe-64k-math.json`; code-токенизатор с ним
несовместим). Для текущей `papai04-moe-2b` понадобится отдельный SFT-корпус и
конфиг под `data/ru/bpe-64k-code.json`.

* `tools/build_sft_data.py` собирает prompt/response-примеры в упакованный
  поток `*.tokens.bin` (uint16), `*.mask.bin` (uint8: 1 = response + EOS,
  0 = prompt), `*.meta.json` и аудит `*.examples.jsonl`. Форматы промптов и
  continuation совпадают с `tools/reasoning_bench.py` (включая ведущий пробел
  в ответах MC/MMLU/MERA и его отсутствие в WinoGrande), поэтому токенизация и
  маскирование на границе prompt/response совпадают с бенчмарком. Prompt-токены
  не участвуют в loss (`labels=-100`), loss считается на response и
  закрывающем `</s>`.
* `SFTMmapDataset` (`moe_llm/sft.py`) отдаёт случайные окна `seq_len+1` с
  маскированными метками; `Trainer` при заданных `sft_tokens_manifest` /
  `sft_mask_manifest` обучается на них и может подмешивать сырой LM-корпус
  (`sft_replay_manifest`, доля блоков `sft_replay_prob`).
* `tools/finetune.py` загружает **только веса и PLE-таблицу** базового
  чекпоинта (без optimizer/EMA/шага), сбрасывает шаг PLE/EMA, проверяет
  sha256 токенизатора и vocab/EOS, пишет чекпоинты в отдельный `output_dir`
  (базовый `runs/papai03-moe-2b` не изменяется). Сохранённые шаги совместимы с
  `load_model`, `eval_compare.py` и `reasoning_bench.py`.

Источники SFT (`--only` позволяет собрать подмножество, `--limit` — smoke):

* MERA train-сплиты только `rwsd` (606), `parus` (400), `rcb` (438);
* MMLU EN `auxiliary_train` + `validation` (27 591 после фильтра пересечений
  с test и `--mmlu-max-chars 1200`) и MMLU-RU `val_yandextranslated` (1 493);
* ARC-Challenge train (1 113, без 6 пересечений с test), HellaSwag train
  (39 880, без 23 пересечений с validation), WinoGrande train (40 398);
* GSM8K EN/RU train (по 7 473, test не используется), локальный
  `math_synth` (3 049 документов как raw-LM), MBPP train/validation без
  task_id из MBPP+ test (317);
* CodeAlpaca-20k (20 015) и Magicoder-OSS-Instruct-75K (75 195, из markdown
  извлекается первый блок кода), с фильтром точных совпадений кода/условий с
  HumanEval+ и MBPP+.

Итог полной сборки (`data/corpus/sft-math`, токенизатор math):
**225 441 пример, 74.54M токенов, 31.80M supervised (42.7%)**; основной объём
supervised — Magicoder (74.8%), HellaSwag/CodeAlpaca/math_synth/GSM8K (~3–6%
каждый). Eval-сплиты бенчмарка (MERA test-задачи, MMLU test/dev, ARC test,
HellaSwag validation, WinoGrande validation, GSM8K test, HumanEval+/MBPP+ test,
CRUXEval test) в SFT не входят; CRUXEval имеет только test-сплит, поэтому
кодовые задачи закрываются общей Python/code-SFT, а не обучением на test.

```bash
# 1. собрать SFT-корпус под math-токенизатор (идемпотентно, ~1–2 мин; HF-кэш)
nice -n 10 .venv/bin/python -u tools/build_sft_data.py

# 2. короткий смоук на CPU (крошечная модель) и GPU-проверка 5 шагов
CUDA_VISIBLE_DEVICES="" .venv/bin/python tests/test_sft.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u tools/finetune.py \
    --config configs/sft_papai03.json --steps 5 --log-interval 1 \
    --save-interval 1000 --output-dir /tmp/opencode/sft-gpu-smoke

# 3. полный fine-tune: seq 4096 x accum 8 = 32768 токенов/шаг, 1200 шагов,
#    lr 2e-4 -> 2e-5 (warmup 100), engram_lr 1e-4, replay trainmix-math p=0.15,
#    eval на data/ru/heldout_fw2-math.bin каждые 100 шагов
.venv/bin/python -u tools/finetune.py --config configs/sft_papai03.json \
    2>&1 | tee runs/papai03-moe-2b-sft/train.log

# продолжить после обрыва/STOP (новые шаги с последнего чекпоинта output_dir)
rm -f runs/papai03-moe-2b-sft/STOP
.venv/bin/python -u tools/finetune.py --config configs/sft_papai03.json --resume

# мягкая остановка: сохранит текущий шаг и выйдет
touch runs/papai03-moe-2b-sft/STOP

# 4. оценка результата на том же протоколе, что и базовая модель
bash tools/run_reasoning_bench.sh \
    --ckpt runs/papai03-moe-2b-sft/step-1200 \
    --out-dir runs/reasoning-bench-papai03-moe-2b-sft
```

GPU-смоук 5 шагов: ~12.5k ток/с, пик `mem 7.0/12.9G` (seq 4096 × accum 8,
`max_steps=1200` ≈ 39.3M токенов, ~50–60 мин). Для длинных прогонов
`save_interval=200`, `keep_last=2` — ~42 ГБ на диске (чекпоинт ~21 ГБ).

Результат прогона `step-1200` (сравнение с базой `step-76000` на том же
протоколе, полная таблица — `runs/reasoning-bench-papai03-moe-2b-sft/compare.txt`):

* SFT-формат освоен: ответы GSM8K стали вида `Question/Answer` с
  `<<...>>`/`####` вместо повторов (при этом арифметика в основном неверна),
  CRUXEval-O `0.0600 → 0.0762`, CRUXEval-I `0.0375 → 0.0500`, MBPP+ `0 → 0.0026`.
* MC/MMLU: MMLU EN `0.2617 → 0.2917`, MMLU-RU `0.2545 → 0.2810`,
  PIQA `0.5460 → 0.5740`, WinoGrande `0.4870 → 0.5067`, HellaSwag `0.2827 →
  0.2913`, ARC `0.1903 → 0.1826`; MERA `rummlu` `0.2389 → 0.2677`,
  `ruopenbookqa` `0.2511 → 0.2840`, но tiny binary `rwsd`/`parus` шумно
  просели (`0.5000 → 0.4706`, `0.5500 → 0.4800`).
* Held-out CE (RU FineWeb2): `2.9653 → 3.0428` (+2.8% CE), т.е. забывание
  умеренное; смоук-прогон занял ~1 ч, полный бенчмарк — ~3 ч.
* Кодовые задачи (HumanEval+/MultiPL-E) остались около нуля: у старой
  math-модели нет базовой кодовой компетенции, SFT на 0.45 эпохи это не
  исправляет; для кода нужен отдельный прогон новой модели на
  `trainmix-code.bin` с code-токенизатором.

## Тесты

```bash
.venv/bin/python tests/test_gated_delta.py    # чанковый delta == наивная рекурсия
.venv/bin/python tests/test_attention_scale.py # attention_scaling — множитель к 1/sqrt(d)
.venv/bin/python tests/test_document_mask.py  # изоляция документов через </s>
.venv/bin/python tests/test_param_count.py    # формулы == реальные веса (meta)
.venv/bin/python tests/test_model_forward.py  # fwd/bwd, сходимость int8 vs fp32
.venv/bin/python tests/test_inference.py      # логиты, причинность, генерация, EMA
.venv/bin/python tests/test_checkpoints.py   # атомарное сохранение, ротация, resume
.venv/bin/python tests/test_resume_e2e.py    # STOP + --resume + multi-eval (ru+code) на крошечной модели
.venv/bin/python tests/test_morphbpe.py      # MorphBPE + plain-BPE по умолчанию для code-токенизатора
.venv/bin/python tests/test_corpus_tokenizer.py  # буквальные спецтокены и отступы в коде
.venv/bin/python tests/test_benchmark.py      # скоринг/генерация/грейдеры/runner-ы кода (CPU, без сети)
.venv/bin/python tests/test_sft.py            # маскирование prompt, упаковка SFT, finetune resume/STOP (CPU)
```

## Проверка инференса

```bash
# быстрые автопроверки: токенизатор, конечность логитов, причинность,
# детерминизм greedy, скорость, загрузка EMA
.venv/bin/python tools/infer_check.py --ckpt runs/papai04-moe-2b/step-1000 \
    --tokenizer data/ru/bpe-64k-code.json
.venv/bin/python tools/infer_check.py --random   # без чекпоинта, крошечная модель

# генерация (укажите актуальный чекпоинт; для papai04 нужен code-токенизатор)
.venv/bin/python tools/generate.py --ckpt runs/papai04-moe-2b/step-1000 \
    --tokenizer data/ru/bpe-64k-code.json --prompt "Москва — столица"
.venv/bin/python tools/generate.py --ckpt runs/papai04-moe-2b/step-1000 \
    --tokenizer data/ru/bpe-64k-code.json \
    --prompt "Нейросети — это" --temperature 0 --max-new-tokens 64

# интерактивный чат: история реплик, потоковый вывод, /reset, /help, /exit
.venv/bin/python tools/chat.py --ckpt runs/papai04-moe-2b/step-1000 \
    --tokenizer data/ru/bpe-64k-code.json
# один вопрос и выход (ответ — в stdout, статистика — в stderr)
.venv/bin/python tools/chat.py --ckpt runs/papai04-moe-2b/step-1000 \
    --tokenizer data/ru/bpe-64k-code.json \
    --prompt "Москва — столица" --max-new-tokens 64 --temperature 0
# в чате приглашение «>», ввод голубой, ответ зелёный; метки ролей в промпт
# модели не передаются; между репликами ставится </s> (каждый ход — отдельный
# документ); --no-turn-eos оставляет диалог одним документом; --color always/never

# perplexity/loss на held-out текущей code-модели или своём тексте
.venv/bin/python tools/perplexity.py --ckpt runs/papai04-moe-2b/step-1000 \
    --tokenizer data/ru/bpe-64k-code.json --eval-bin data/ru/heldout_ru-code.bin
.venv/bin/python tools/perplexity.py --ckpt runs/papai04-moe-2b/step-1000 \
    --tokenizer data/ru/bpe-64k-code.json \
    --text-file README.md --limit-tokens 200000
.venv/bin/python tools/perplexity.py --ckpt runs/papai04-moe-2b/step-1000 \
    --tokenizer data/ru/bpe-64k-code.json \
    --eval-bin data/ru/heldout_ru-code.bin --ema

# исторический papai03 — только с math-токенизатором и math held-out:
# --ckpt runs/papai03-moe-2b/step-76000 --tokenizer data/ru/bpe-64k-math.json \
# --eval-bin data/ru/heldout_fw2-math.bin
```

`perplexity.py` считает чистый cross-entropy (без aux/MTP-лоссов), поэтому
числа сопоставимы между запусками. Генерация идёт без KV-кэша (пересчёт
префикса) — для проверок этого достаточно; скорость на 2B модели ~10–20 ток/с.

## Структура

```
moe_llm/
  config.py    — ModelConfig/TrainConfig (размеры, гиперки)
  model.py     — QwenMoE: GatedDeltaNet + GQA + MoE + PLE, опциональный MTP;
                 маска документов и estimate_counts()
  gated_delta.py — чанковый Gated DeltaNet (WY-представление, log-stable)
  optimizer.py — Int8AdamW (m absmax, v в log-шкале), EMA на CPU
  engram.py    — PLE-таблица n-грамм в RAM и её разреженный Adam
  data.py      —FineWeb2-HQ rus / Habr / ruWiki, интерливинг, BPE, mmap
  sft.py       — SFT: prompt-маскирование, упаковка tokens/mask, mmap-датасет
  trainer.py   — цикл: bf16-автокаст, grad accum, cosine, балансировка MoE
  inference.py — загрузка чекпоинта, сэмплирование, генерация, perplexity
  benchmark.py — ядро бенчмарков: скоринг, генерация, грейдеры, запуск кода
  chat.py      — чат-сессия: история реплик, обрезка окна, стриминг
tools/         — count_params.py (поиск конфигураций), build_tokenizer_math,
                 build_tokenizer_code (code-aware plain BPE, --morph опционален),
                 morphbpe.py, code_corpus.py, download_code_data.py,
                 build_mix/build_code_dataset/build_eval_splits,
                 eval_tokenizer_corpora.py, eval_compare.py, build_corpus,
                 eval_document_quality.py (аудит документов корпуса),
                 build_80b.py + topup_80b.py (сборка trainmix-80b),
                 download_80b_sources.py + fetch_fast.py (докачка источников),
                 build_sft_data.py, finetune.py,
                 reasoning_bench.py + run_reasoning_bench.sh (минимальный
                 набор бенчмарков рассуждений), smoke, generate, chat,
                 perplexity, infer_check
train.py       — точка входа
configs/papai04-moe-2b.json — текущий конфиг предобучения 80B (12L/128E, code-токенизатор)
configs/sft_papai03.json — конфиг SFT старого math-чекпоинта
ARCHITECTURE.md — схема текущей архитектуры модели (Mermaid)
```

## Память на 16 ГБ

Текущий прогон `papai04-moe-2b`: 12 слоёв, 128 экспертов, `seq_len=8192`,
`accum=16`, PLE в RAM, MoE на `torch._grouped_mm` (без padded-буферов),
CE-чанк 1024, `decheckpoint_tail_layers=3`, `offload_activations=false`.
Веса bf16 + градиенты bf16 + int8-состояния Adam занимают ~11.61 ГиБ
(у прежней 112-экспертной конфигурации было 10.35 ГиБ). Фактический пик
замерен в живом прогоне: **`mem@eval 7.84/15.27G max_res 15.27G`** (в логе
`mem` — allocated/reserved после шага), по `nvidia-smi` ~15.8 ГиБ из 16 ГиБ;
запас минимальный. Хвост `decheckpoint_tail_layers=4` на 128 экспертах дал
OOM, поэтому в текущем конфиге `tail=3`. Скорость — **12.1–12.6k ток/с**.

Для сравнения, прежняя 112-экспертная конфигурация (`papai03`, 2B math-корпус):
по `nvidia-smi` реальный прогон занимал **~14 ГиБ из 16 ГиБ**; пик в бенче шага
**13.2 / 13.9 ГиБ (alloc/reserved)**; скорость — **~7.4–7.6k ток/с**.
PLE-таблица (~1.61B параметров) живёт в CPU RAM: ~19.3 ГБ вместе с состояниями
Adam и не входит в VRAM. В логе `mem 7.8/15.2G` — это `allocated/reserved`
**после шага** (веса + оптимизатор); пик приходится на forward/backward,
ориентируйтесь на `max_res` и `nvidia-smi`.

Исторический замер **smoke-модели** (`tools/smoke.py`, `vocab_size=8192`, старый
конфиг с MTP; после отключения MTP текущая smoke-модель ~1.76B):

| Компонент | smoke 8k, ГиБ |
|---|---|
| веса bf16 (1.906B) | 3.55 |
| градиенты bf16 | 3.55 |
| AdamW int8 (m+v+масштабы, без fp32 master) | 3.6 |
| активации (seq 2048, checkpointing) | ~0.4 |
| CUDA context + ядра | ~0.2 |
| **итого (замерено)** | **11.6 alloc / 11.7 reserved** |

Замер при `seq 2048 × accum 8`, fla-ядро. Для smoke-модели был запас ~4 ГиБ
и влезал `micro_batch_seqs=2`; у реальной 64k с PLE запаса почти нет, `mb=2` не
влезает. EMA живёт в CPU RAM (~3.7 ГиБ). Текущий чекпоинт `papai04` с PLE —
**~22 ГБ** (`model.pt` 12G + `engram.pt` 6.3G + `weights.pt` 3.9G; веса +
int8-оптимизатор + EMA в `model.pt`, таблица + её int8-состояния в
`engram.pt`), `keep_last=3` — это ~66 ГБ на диске. У старого `papai03` чекпоинт
был ~17 ГБ и `keep_last=5` — ~85 ГБ.

## Замерено и оптимизировано

Пропускная способность на RTX 4070 Ti SUPER. Если не указано иное —
**smoke-модель, vocab 8192**; это не те же цифры, что у реальной 64k-модели.
Часть замеров сделана до исправлений `attention_scaling` и маски документов:

| Вариант | tok/s | VRAM peak (alloc/reserved) |
|---|---|---|
| torch-цикл delta, smoke 8k (`--no-fla`) | 4.9k | 11.7 / 11.9 ГиБ |
| **fla, seq 2048 × accum 8, smoke 8k** | **6.0–6.3k** | **11.6 / 11.7 ГиБ** |
| fla, seq 2048 × accum 4, mb=2, smoke 8k | 6.1–6.6k | 12.5 / 12.8 ГиБ |
| fla, seq 1024 × accum 16, smoke 8k | 4.8–4.9k | 11.2 / 11.3 ГиБ |
| реальная 64k, fla, seq 2048 × accum 8 (старый конфиг) | 5.1–5.2k | ~15.5 ГиБ (nvidia-smi) |
| реальная 64k + PLE, fla, seq 16384 × accum 8 (до grouped_mm) | 4.4–4.5k | ~15.6 ГиБ (nvidia-smi) |
| реальная 64k + PLE, 112 экспертов, seq 8192 × accum 16, grouped_mm + CE 1024 | 7.4–7.6k | 13.2 / 13.9 ГиБ (alloc/reserved) |
| **реальная 64k + PLE, 128 экспертов (`papai04`), seq 8192 × accum 16** | **12.1–12.6k** | **15.27 ГиБ reserved (`max_res`), ~15.8 ГиБ (nvidia-smi)** |

При 12.3k tok/s 80B токенов ≈ **75 суток**, 10B — ~9.4 суток. На текущем
PLE-прогоне GPU занят на ~100%, так что одно ядро CPU — не узкое место. Узкое место torch-пути —
Python-цикл по чанкам в Gated DeltaNet (~3000 мелких последовательных ядер на
фазу); Triton-ядро `fla` (`flash-linear-attention`) включается автоматически на
CUDA, torch-путь остаётся эталоном для теста.

* **CPU-сторона шага.** `EngramTable.step` идёт чанками ~1M элементов (влезают
  в L3; на живой форме 1.5M строк × 96 синтетический замер 0.78 → ~0.22 с/шаг)
  и со свёрнутой bias-коррекцией. AGC читает градиенты экспертов один раз
  (глобальная норма из сумм по экспертам) и считает post-норму аналитически:
  5.3B → 1.85B прочитанных элементов градиента за шаг. `Int8AdamW` — чанк 16M
  (546 → 219 чанков) и каст градиента по чанкам без полной fp32-копии
  (для embedding это ~400 МиБ пикового буфера меньше). RoPE на позициях по
  умолчанию (0..T-1) не делает `positions.max()` — без GPU-sync в каждом
  полном attention-слое.

* **Attention и границы документов.** `attention_scaling` — множитель к
  стандартному `1/sqrt(head_dim)`, а не замена scale SDPA (иначе логиты внимания
  в `sqrt(head_dim)` раз больше). При `mask_documents=True` (по умолчанию)
  полное внимание, Gated DeltaNet и свёртки PLE не смешивают токены из разных
  документов через `</s>` (EOS=2); тесты — `test_attention_scale.py` и
  `test_document_mask.py`.
* **PLE-таблица.** 1.61B n-граммных эмбеддингов в CPU RAM; на GPU уходят только
  выбранные строки, разреженный Adam обновляет лишь затронутые строки. В
  `estimate_counts()` и `total/active` таблица не входит.
* **Балансировка MoE.** Сделано: (1) loss-free bias-контроллер DeepSeek-V3
  каждый шаг, (2) top-k по логитам (`logits + bias`, а не `sigmoid(logits) +
  bias`: sigmoid насыщается при дрейфе уровня логитов, и тогда выбор
  определяет только bias — все токены слоя берут одни и те же эксперты),
  (3) `balance_update_rate=0.05` в логитах (на чекпоинте 79k снижает drop
  с ~25% до ~3%), (4) capacity factor 2.0 — жёсткий предел слотов на
  эксперта, чтобы паддинг не рос при перекосе, (5) центрирование
  `router_bias`. Switch-style aux-loss на sigmoid-вероятностях при больших
  логитах практически мёртв (aux был ~0), поэтому по умолчанию отключён
  (`router_aux_loss_coef=0.0`); код aux обёрнут условиями (`coef > 0` и
  наличие labels), чтобы не делать лишних вычислений, балансировку тянет
  bias-контроллер. В логе шага `loss` — уже итоговый (при `coef=0` и
  выключенном MTP он равен чистому CE), отдельные `ce/aux/mtp` не печатаются.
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

## Проверено и отклонено

Замеры на RTX 4070 Ti SUPER (`torch 2.9.1+cu128`, `triton 3.5.1`, `fla 0.6.1`).
Сюда записаны варианты, которые проверялись, но не были включены — чтобы не
перепроверять их без изменения условий.

* **`fla`: beta-sigmoid внутри ядра Gated DeltaNet.** Численная эквивалентность
  подтверждена, но полный слой fwd+bwd: `4.550 → 4.570 мс` — ускорения нет.
  Оставлен внешний `sigmoid` (как в `moe_llm/model.py`).
* **`fla`: `chunk=256` из конфига.** Ядро fla поддерживает только 16/32/64;
  значение из конфига игнорируется, 64 — быстрейший дефолт. Менять нечего.
* **Предрасчёт расписания `doc_conv1d` для DeltaNet/PLE.** Отдельная
  предвычисленная маска/индексы не нужны: её перекрыл fused Triton
  conv+SiLU с границами документов (`a3b2b63`, `moe_llm/fused_conv.py`).
* **MoE `gate/up` через `torch.cat` на каждом forward.** Один `grouped_mm` с
  временным `torch.cat([gate, up])` дал `14.70 мс / 980 МиБ` против
  `14.64 мс / 970 МиБ` у двух отдельных `grouped_mm`: `cat` + разрез градиента
  на backward стоят ~2.6 мс. Вместо этого оставлен постоянный параметр
  `experts.gate_up` (`5393def`): `12.10 мс / 812 МиБ`.
* **Полное или глубокое отключение activation checkpointing.** Отключение всех
  12 слоёв не влезает в 15.6 ГиБ (OOM). Хвост из 6 слоёв: `562 мс/микробатч`,
  но пик `12.88 ГиБ` (+1.66 ГиБ к полному checkpointing). Хвост из 5 слоёв:
  `575 мс`, пик `11.99 ГиБ` (+0.77 ГиБ). На старой 112-экспертной конфигурации
  был оставлен хвост из 4 слоёв (`587 мс`, пик `11.22 ГиБ` с `torch.compile`).
  В текущей 128-экспертной конфигурации `tail=4` дал OOM, поэтому в
  `configs/papai04-moe-2b.json` стоит `decheckpoint_tail_layers=3`.
* **Границы документов (`doc_segments_from_ids`) на CPU вместо GPU.** Идея
  убрать D2H-синхронизацию `.nonzero().tolist()` из каждого микробатча: на
  CPU-копии токенов сегменты считаются за 0.03 мс. Замер на 4 микробатчах
  подряд: `2371.3 → 2370.2 мс` (выигрыш ~0.05%, в пределах шума) — GPU всё
  равно занят предыдущим backward, а очередь CPU успевает освободиться за
  доли миллисекунды. Не оставляли, чтобы не усложнять API модели и Trainer.
* **`torch.compile` всего `GatedAttention.forward`.** Компилируется, но
  внимание по документам — Python-цикл по списку сегментов, поэтому Dynamo
  перекомпилирует граф на каждую новую раскладку документов (1→2→6→4→3→8
  документов дали 7 графов и ~3–8 с компиляции на каждый). Непригодно для
  обучения с меняющимися окнами.
* **`torch.compile` только pre/post частей attention.** Вынос проекций/RoPE и
  выходного гейта в отдельные методы: `14.00 → 12.23 мс/слой` (−10%), но
  скомпилированный pre-метод ломает activation checkpointing
  (`CheckpointError: Recomputed values ... have different metadata`), а
  post-only даёт `14.00 → 13.50 мс/слой` (~0.5 мс × 3 слоя ≈ 0.25% шага) —
  ниже порога, за который стоит платить усложнением. Отклонено.
* **`torch.compile` PLE-слоя.** `6.385 → 6.408 мс/слой` — ускорения нет;
  плюс перекомпиляции из-за счётчика `_record_contribution` (`self._contrib_n`)
  как статического атрибута модуля. Отклонено.
* **Fused `RMSNormGated` из fla в конце `GatedDeltaNet`.** Замена
  `g_norm(o) * sigmoid(z)` на `fla.modules.FusedRMSNormGated` даёт
  `17.12 → 16.64 мс` в eager, но в реальном обучении DeltaNet уже
  `torch.compile` (`14.604 → 14.554 мс`, ~0.05 мс на слой): Inductor сам
  фьюзит norm+gate. Отклонено.
