#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# ==============================================================================
# LEFT & RIGHT CAMERA MERGING PIPELINE (PARALLEL)
# ==============================================================================

# --- CORE ALLOCATION ---
# If a user provides an argument (e.g., bash run_merge.sh 16), use that.
# Otherwise, automatically determine total available CPU cores using 'nproc'.
if [ -n "$1" ]; then
    NUM_CORES=$1
    echo "User specified core count. Using $NUM_CORES cores."
else
    NUM_CORES=$(nproc)
    echo "No core count provided. Auto-detected maximum available cores: $NUM_CORES"
fi

echo "=================================================="
echo " Starting Left/Right Frame Merge"
echo " Allocated CPU Cores for Processing: $NUM_CORES"
echo "=================================================="

# 1. Define Paths
BASE_DIR="/home/juliet/JULIET_3/260126_Ants_24hrs"
INPUT_DIR="$BASE_DIR/data" 
OUT_DIR="$BASE_DIR/results/post_process/frame_merge"
SCRIPT="$BASE_DIR/script/posture_filter/merge_frame.py"

# 2. Activate Conda Environment
echo "Activating conda environment 'tf_env'..."
eval "$(conda shell.bash hook)"
conda activate tf_env

# 3. Execute the Python Script
echo "Merging tracking files using $NUM_CORES CPU cores..."
python "$SCRIPT" \
    --input_dir "$INPUT_DIR" \
    --out_dir "$OUT_DIR" \
    --workers "$NUM_CORES"

# 4. Finish
echo "=================================================="
echo " Pipeline Complete!"
echo " Check $OUT_DIR for the merged .pkl files."
echo "=================================================="