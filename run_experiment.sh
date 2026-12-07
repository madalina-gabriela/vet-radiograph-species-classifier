#!/usr/bin/env bash
# One experiment (M0–M10): both learning rates, then the validation macro-F1 selection.
#
# Usage:
#   ./run_experiment.sh M0
#   DATA_ROOT=/path/to/dicom ./run_experiment.sh M1 42
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
DATA_ROOT="${DATA_ROOT:-$ROOT/vet_dataset}"
CACHE_DIR="${CACHE_DIR:-$ROOT/cache_dicom_uint8}"

EXP="${1:?Usage: run_experiment.sh M0 [seed]}"
SEED="${2:-42}"
OUT="${COMPARISON_DIR:-$ROOT/test_comparison}/$EXP"

if [[ "$EXP" == "M6" ]]; then
  if ! "$PY" -c "import cv2" 2>/dev/null; then
    echo "M6 needs OpenCV: $PY -m pip install opencv-python-headless"
    exit 1
  fi
fi

mkdir -p "$OUT"
"$PY" -c "from experiment_registry import get_experiment; import json; print(json.dumps(get_experiment('$EXP'), indent=2))" \
  > "$OUT/experiment_config.json"

echo "=== $EXP (seed=$SEED) — LR grid 1e-4 and 3e-4 ==="
for LR in 1e-4 3e-4; do
  RUN="$OUT/lr_${LR}_seed_${SEED}"
  echo "--- lr=$LR -> $RUN ---"
  "$PY" train_vet_classifier.py \
    --experiment "$EXP" \
    --lr "$LR" \
    --seed "$SEED" \
    --data_root "$DATA_ROOT" \
    --cache_dir "$CACHE_DIR" \
    --output_dir "$RUN"
done

echo "=== Select best LR on validation macro-F1 ==="
"$PY" select_best_lr.py --dir "$OUT" --experiment "$EXP"

echo "=== Training curves (best run) ==="
BEST_METRICS="$OUT/best/metrics.json"
if [[ -f "$BEST_METRICS" ]]; then
  "$PY" plot_figure3_accuracy.py --metrics "$BEST_METRICS" \
    --output "$OUT/best/figure_validation_accuracy.png" 2>/dev/null || true
fi

echo ""
echo "Done. Primary metrics: $OUT/best/metrics.json"
echo "When you finish more experiments, plot all: $PY plot_comparison_models.py --comparison_dir ${COMPARISON_DIR:-$ROOT/test_comparison}"
