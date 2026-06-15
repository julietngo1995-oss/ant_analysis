#!/bin/bash
# Step 3 - Plot the statistics summary.
set -e

SCRIPT_DIR="$( cd "$(dirname "$0")" && pwd )"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [ -n "$1" ]; then NUM_CORES=$1; else NUM_CORES=$(nproc); fi

STATS_DIR="$BASE_DIR/results/260518_post_process_v2/02_stats"
OUT_DIR="$BASE_DIR/results/260518_post_process_v2/03_stats_plots"
SCRIPT="$SCRIPT_DIR/03_visualize_stats.py"

echo "=================================================="
echo " STEP 3 - STATISTICS VISUALIZATION"
echo " Cores : $NUM_CORES"
echo " Input : $STATS_DIR"
echo " Output: $OUT_DIR"
echo "=================================================="

eval "$(conda shell.bash hook)"
conda activate tf_env

mkdir -p "$OUT_DIR"
python "$SCRIPT" \
    --stats_dir "$STATS_DIR" \
    --out_dir   "$OUT_DIR" \
    --workers   "$NUM_CORES"

echo "Step 3 complete."
