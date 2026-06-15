#!/bin/bash
# Step 2 - Statistical summary and GLOBAL p98 thresholds.
set -e

SCRIPT_DIR="$( cd "$(dirname "$0")" && pwd )"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [ -n "$1" ]; then NUM_CORES=$1; else NUM_CORES=$(nproc); fi
FPS=${FPS:-28}
TURN_THRESH=${TURN_THRESH:-45.0}

INPUT_DIR="$BASE_DIR/results/260518_post_process_v2/01_merged"
OUT_DIR="$BASE_DIR/results/260518_post_process_v2/02_stats"
SCRIPT="$SCRIPT_DIR/02_stats_summary.py"

echo "=================================================="
echo " STEP 2 - STATISTICAL SUMMARY (global p98)"
echo " Cores : $NUM_CORES   FPS: $FPS   Turn thresh: $TURN_THRESH deg"
echo " Input : $INPUT_DIR"
echo " Output: $OUT_DIR"
echo "=================================================="

eval "$(conda shell.bash hook)"
conda activate tf_env

mkdir -p "$OUT_DIR"
python "$SCRIPT" \
    --input_dir   "$INPUT_DIR" \
    --out_dir     "$OUT_DIR" \
    --fps         "$FPS" \
    --turn_thresh "$TURN_THRESH" \
    --workers     "$NUM_CORES"

echo "Step 2 complete."
