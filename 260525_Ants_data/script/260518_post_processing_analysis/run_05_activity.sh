#!/bin/bash
# Step 5 - Activity feature extraction with user-configurable bin width.
# Usage:  ./run_05_activity.sh [NUM_CORES] [BIN_SEC]
#   BIN_SEC defaults to 1.0 (typical: 0.5 or 1.0)
set -e

SCRIPT_DIR="$( cd "$(dirname "$0")" && pwd )"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [ -n "$1" ]; then NUM_CORES=$1; else NUM_CORES=$(nproc); fi
BIN_SEC=${2:-${BIN_SEC:-1.0}}
FPS=${FPS:-28}

INPUT_DIR="$BASE_DIR/results/260518_post_process_v2/04_filtered"
OUT_DIR="$BASE_DIR/results/260518_post_process_v2/05_activity"
SCRIPT="$SCRIPT_DIR/05_calc_activity.py"

echo "=================================================="
echo " STEP 5 - ACTIVITY FEATURES"
echo " Cores : $NUM_CORES   FPS: $FPS   Bin: ${BIN_SEC}s"
echo " Input : $INPUT_DIR"
echo " Output: $OUT_DIR"
echo "=================================================="

eval "$(conda shell.bash hook)"
conda activate tf_env

mkdir -p "$OUT_DIR"
python "$SCRIPT" \
    --input_dir "$INPUT_DIR" \
    --out_dir   "$OUT_DIR" \
    --bin_sec   "$BIN_SEC" \
    --fps       "$FPS" \
    --workers   "$NUM_CORES"

echo "Step 5 complete."
