#!/usr/bin/env bash
# Обёртка для запуска минимального набора бенчмарков после обучения.
#
# По умолчанию берёт последний чекпоинт из runs/papai03-moe-2b, старый
# math-токенизатор (он совместим с активным прогоном) и делает:
#   1) reasoning_bench.py по configs/reasoning_bench_min.json (--resume);
#   2) eval_compare.py по held-out CE (data/ru/heldout_fw2-math.bin).
#
# Пока идёт train.py, скрипт откажется стартовать (чтобы не уронить обучение
# по VRAM); с --wait он дождётся его завершения. Для нового чекпоинта с
# код-токенизатором переопределите TOKENIZER/CE_BIN, например:
#   TOKENIZER=data/ru/bpe-64k-code.json \
#   CE_MANIFESTS=ru=data/ru/heldout_ru-code.bin,code=data/ru/heldout_code-code.bin,enwiki=data/ru/heldout_enwiki-code.bin \
#   tools/run_reasoning_bench.sh --out-dir runs/reasoning-bench-code

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CKPT="${CKPT:-runs/papai03-moe-2b}"
TOKENIZER="${TOKENIZER:-data/ru/bpe-64k-math.json}"
OUT_DIR="${OUT_DIR:-runs/reasoning-bench-papai03-moe-2b}"
CONFIG="${CONFIG:-configs/reasoning_bench_min.json}"
CE_BIN="${CE_BIN:-data/ru/heldout_fw2-math.bin}"
CE_MANIFESTS="${CE_MANIFESTS:-}"
CE_TOKENS="${CE_TOKENS:-410000}"
WAIT=0
SKIP_CE=0
RESUME=1
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wait) WAIT=1; shift ;;
    --skip-ce) SKIP_CE=1; shift ;;
    --no-resume) RESUME=0; shift ;;
    --ckpt) CKPT="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --ce-bin) CE_BIN="$2"; shift 2 ;;
    --ce-manifests) CE_MANIFESTS="$2"; shift 2 ;;
    --ce-tokens) CE_TOKENS="$2"; shift 2 ;;
    --smoke) EXTRA+=(--limit 20); shift ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

# Не запускаемся, пока живёт train.py или tools/finetune.py: на 16 ГиБ VRAM
# бенчмарк и обучение одновременно не поместятся.
TRAIN_RE='[t]rain.py|[f]inetune.py'
if pgrep -f "$TRAIN_RE" >/dev/null 2>&1; then
  if [[ "$WAIT" -eq 1 ]]; then
    echo "[bench] идёт обучение — ждём завершения (--wait)..." >&2
    while pgrep -f "$TRAIN_RE" >/dev/null 2>&1; do
      sleep 30
    done
    echo "[bench] обучение завершено, стартуем" >&2
  else
    echo "[bench] идёт обучение; дождитесь завершения или передайте --wait" >&2
    pgrep -af "$TRAIN_RE" >&2 || true
    exit 1
  fi
fi

mkdir -p "$OUT_DIR"

PY=".venv/bin/python"
BENCH_ARGS=(
  -u tools/reasoning_bench.py
  --config "$CONFIG"
  --ckpt "$CKPT"
  --tokenizer "$TOKENIZER"
  --output-dir "$OUT_DIR"
)
if [[ "$RESUME" -eq 1 ]]; then
  BENCH_ARGS+=(--resume)
fi
BENCH_ARGS+=("${EXTRA[@]}")

echo "[bench] $PY ${BENCH_ARGS[*]}" | tee "$OUT_DIR/run.log"
"$PY" "${BENCH_ARGS[@]}" 2>&1 | tee -a "$OUT_DIR/run.log" \
  || echo "[bench] reasoning_bench завершился с ошибкой" >&2

if [[ "$SKIP_CE" -eq 0 ]]; then
  CE_ARGS=(--tokens "$CE_TOKENS")
  if [[ -n "$CE_MANIFESTS" ]]; then
    CE_ARGS+=(--eval-manifests "$CE_MANIFESTS")
  else
    CE_ARGS+=(--eval-bin "$CE_BIN")
  fi
  echo "[bench] held-out CE: $PY tools/eval_compare.py $CKPT ${CE_ARGS[*]}" \
    | tee -a "$OUT_DIR/run.log"
  "$PY" -u tools/eval_compare.py "$CKPT" "${CE_ARGS[@]}" \
    2>&1 | tee "$OUT_DIR/heldout_ce.txt" | tee -a "$OUT_DIR/run.log"
fi
