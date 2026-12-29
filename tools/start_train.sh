#!/bin/bash
# Запуск/перезапуск предобучения papai04-moe-2b (80B, 12L/128E) в фоне.
#
#   tools/start_train.sh                                   # продолжить с последнего
#   tools/start_train.sh runs/papai04-moe-2b/step-17203/model.pt
#
# По умолчанию используется configs/papai04-moe-2b.json и вывод в
# runs/papai04-moe-2b. Явный путь к чекпоинту включает --resume-from.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=configs/papai04-moe-2b.json
OUT=runs/papai04-moe-2b
INIT=${1:-}

if ps -eo args | grep -E "train\.py" | grep -v grep >/dev/null; then
  echo "train.py уже запущен — выхожу"
  exit 1
fi

mkdir -p "$OUT"
rm -f "$OUT/STOP"

if [ -n "$INIT" ]; then
  EXTRA=(--resume-from "$INIT")
else
  EXTRA=(--resume)
fi

# Конфиг уже задаёт output_dir, eval_manifests, PLE и все гиперпараметры;
# лог только дописываем, история прогонов сохраняется.
echo "# start_train.sh $(date -Is): $CONFIG ${EXTRA[*]}" >> "$OUT/train.log"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  setsid nohup .venv/bin/python -u train.py --config "$CONFIG" "${EXTRA[@]}" \
  >> "$OUT/train.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$OUT/train.pid"
sleep 10

N=$(ps -eo pid,comm,args | awk '$2 ~ /^python/ && /train\.py/ {c++} END{print c+0}')
echo "train.py процессов: $N (PID $PID)"
[ "$N" -eq 1 ] || echo "WARNING: ожидался ровно один train.py"
