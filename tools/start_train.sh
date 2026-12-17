#!/bin/bash
# Перезапуск предобучения (seq 8192, accum 16, MTP off) в фоне.
#
#   tools/start_train.sh                                   # продолжить с последнего
#   tools/start_train.sh runs/papai03-moe-2b/step-73435-nomtp/model.pt
#
# Явный путь можно указать после миграции чекпоинта без MTP. Раньше это было
# обязательно: latest_ckpt() не различал step-73435 и step-73435-nomtp. Теперь
# ничья разрешается детерминированно по имени (суффиксный вариант — последним),
# но явный путь всё равно безопаснее.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/papai03-moe-2b
INIT=${1:-}

mkdir -p "$OUT"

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
EXTRA+=(--output-dir "$OUT")
# PLE-таблица (n-граммы в RAM). Нужен при каждом resume: train.py собирает
# конфиг из кода, а не из config.json чекпоинта. Вариант один — Qwen4 PLE.
EXTRA+=(--engram)
# seq 8192 x accum 16 сохраняет effective batch 131072 ток/шаг. После
# перехода MoE на grouped_mm (без padded-буферов) и CE-чанка 1024 пик
# 13.2/13.9 ГиБ, поэтому offload активаций и padded-чанки не нужны
# (offload стоил ~2.5 с/шаг, ~13% скорости).
# Лог только дописываем: история прогонов должна сохраняться.
echo "# restart: MoE grouped_mm (без padding) + CE 1024 + меньше sync; CPU: PLE step чанк 1M, AGC один проход + аналитическая post-норма, Int8AdamW чанк 16M без полной fp32-копии градиента, RoPE без max(); PLE (1.6B lookup в RAM; 16 голов x 2^20 x 96, conv k4/d3), с ближайшего чекпоинта; seq 8192, accum 16, MTP off, agc_backstop 3.0" \
  >> "$OUT/train.log"

env -u PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  setsid nohup .venv/bin/python -u train.py "${EXTRA[@]}" \
  >> "$OUT/train.log" 2>&1 < /dev/null &
sleep 10

N=$(ps -eo pid,comm,args | awk '$2 ~ /^python/ && /train\.py/ {c++} END{print c+0}')
echo "train.py процессов: $N"
[ "$N" -eq 1 ] || echo "WARNING: ожидался ровно один train.py"
