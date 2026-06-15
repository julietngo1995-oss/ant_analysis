#!/bin/bash
# Step 1 - Merge left/right tracking parquets per chunk, dedup by (Frame, TrackID).
set -e

SCRIPT_DIR="$( cd "$(dirname "$0")" && pwd )"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [ -n "$1" ]; then NUM_CORES=$1; else NUM_CORES=$(nproc); fi

INPUT_DIR="$BASE_DIR/data"
OUT_DIR="$BASE_DIR/results/260518_post_process_v2/01_merged"
SCRIPT="$SCRIPT_DIR/01_merge_frame.py"

echo "=================================================="
echo " STEP 1 - LEFT/RIGHT FRAME MERGE"
echo " Cores : $NUM_CORES"
echo " Input : $INPUT_DIR"
echo " Output: $OUT_DIR"
echo "=================================================="

eval "$(conda shell.bash hook)"
conda activate tf_env

mkdir -p "$OUT_DIR"
python "$SCRIPT" \
    --input_dir "$INPUT_DIR" \
    --out_dir   "$OUT_DIR" \
    --workers   "$NUM_CORES"

echo "Step 1 complete."
