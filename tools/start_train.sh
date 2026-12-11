#!/bin/bash
# Перезапуск предобучения (seq 16384, accum 4, MTP off) в фоне.
#
#   tools/start_train.sh                                   # продолжить с последнего
#   tools/start_train.sh runs/qwen38-moe-2b/step-73435-nomtp/model.pt
#
# Явный путь можно указать после миграции чекпоинта без MTP. Раньше это было
# обязательно: latest_ckpt() не различал step-73435 и step-73435-nomtp. Теперь
# ничья разрешается детерминированно по имени (суффиксный вариант — последним),
# но явный путь всё равно безопаснее.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/qwen38-moe-2b
INIT=${1:-}

if ps -eo args | grep -E "train\.py" | grep -v grep >/dev/null; then
  echo "train.py уже запущен — выхожу"
  exit 1
fi
rm -f "$OUT/STOP"

if [ -n "$INIT" ]; then
  EXTRA=(--resume-from "$INIT")
else
  EXTRA=(--resume)
fi
# engram/PLE-таблица (n-граммы в RAM). Нужен при каждом resume: train.py
# собирает конфиг из кода, а не из config.json чекпоинта.
# PLE по умолчанию — Qwen4-style; старый add-прогон можно продолжить через
# ENGRAM_ARCH=add tools/start_train.sh ...
ARCH=${ENGRAM_ARCH:-ple}
EXTRA+=(--engram --engram-arch "$ARCH")
# PLE добавляет ~0.3 ГиБ активаций в recompute-пик; на seq 16384 запас
# 16 ГиБ нулевой, поэтому для ple режем группу экспертов 28 -> 24 и
# offload'им сохранённые активации в RAM (пул pinned-буферов — быстро).
if [ "$ARCH" = "ple" ]; then
  EXTRA+=(--moe-expert-chunk 24 --offload-activations)
fi

# Лог только дописываем: история прогонов должна сохраняться.
echo "# restart: engram arch=$ARCH (1.6B lookup в RAM; ple = 16 голов x 2^20 x 96, conv k4/d3), с ближайшего чекпоинта + новая таблица; seq 16384, accum 8, MTP off, agc_backstop 3.0" \
  >> "$OUT/train.log"

env -u PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  setsid nohup .venv/bin/python -u train.py "${EXTRA[@]}" \
  >> "$OUT/train.log" 2>&1 < /dev/null &
sleep 10

N=$(ps -eo pid,comm,args | awk '$2 ~ /^python/ && /train\.py/ {c++} END{print c+0}')
echo "train.py процессов: $N"
[ "$N" -eq 1 ] || echo "WARNING: ожидался ровно один train.py"
