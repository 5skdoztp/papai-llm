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

# Лог только дописываем: история прогонов должна сохраняться.
echo "# restart: откат 83931->83000 (всплеск gn 1408 на 83360 сломал модель), agc_backstop 3.0; seq 16384, accum 8, MTP off, router top-k по логитам + bias r=0.05" \
  >> "$OUT/train.log"

env -u PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  setsid nohup .venv/bin/python -u train.py "${EXTRA[@]}" \
  >> "$OUT/train.log" 2>&1 < /dev/null &
sleep 10

N=$(ps -eo pid,comm,args | awk '$2 ~ /^python/ && /train\.py/ {c++} END{print c+0}')
echo "train.py процессов: $N"
[ "$N" -eq 1 ] || echo "WARNING: ожидался ровно один train.py"
