#!/bin/bash
# Step 4 - Strict outlier removal using GLOBAL thresholds.
set -e

SCRIPT_DIR="$( cd "$(dirname "$0")" && pwd )"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [ -n "$1" ]; then NUM_CORES=$1; else NUM_CORES=$(nproc); fi
FPS=${FPS:-28}
TURN_THRESH=${TURN_THRESH:-45.0}

INPUT_DIR="$BASE_DIR/results/260518_post_process_v2/01_merged"
THRESHOLDS="$BASE_DIR/results/260518_post_process_v2/02_stats/global_thresholds.json"
OUT_DIR="$BASE_DIR/results/260518_post_process_v2/04_filtered"
SCRIPT="$SCRIPT_DIR/04_filter_strict.py"

echo "=================================================="
echo " STEP 4 - STRICT FILTER (global p98 thresholds)"
echo " Cores : $NUM_CORES   FPS: $FPS   Turn thresh: $TURN_THRESH deg"
echo " Input : $INPUT_DIR"
echo " Output: $OUT_DIR"
echo "=================================================="

eval "$(conda shell.bash hook)"
conda activate tf_env

mkdir -p "$OUT_DIR"
python "$SCRIPT" \
    --input_dir       "$INPUT_DIR" \
    --thresholds_json "$THRESHOLDS" \
    --out_dir         "$OUT_DIR" \
    --fps             "$FPS" \
    --turn_thresh     "$TURN_THRESH" \
    --workers         "$NUM_CORES"

echo "Step 4 complete."
