#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

if [ -n "$1" ]; then
    NUM_CORES=$1
    echo "User specified core count. Using $NUM_CORES cores."
else
    NUM_CORES=$(nproc)
    echo "No core count provided. Auto-detected maximum available cores: $NUM_CORES"
fi

echo "=================================================="
echo " Starting Strict Data Cleaning Pipeline"
echo " (Filtering biological outliers & tracking jitter)"
echo " Allocated CPU Cores: $NUM_CORES"
echo "=================================================="

# 1. Define Paths
BASE_DIR="/home/juliet/JULIET_3/260126_Ants_24hrs"
SCRIPT="$BASE_DIR/script/posture_filter/filter_strict.py"
INPUT_DIR="$BASE_DIR/results/post_process/frame_merge"
OUT_DIR="$BASE_DIR/results/post_process/filter"

# 2. Activate Conda Environment
echo "Activating conda environment 'tf_env'..."
eval "$(conda shell.bash hook)"
conda activate tf_env

# 3. Execute the Python Script
echo "Running strict frame filtration..."
python "$SCRIPT" \
    --input_dir "$INPUT_DIR" \
    --out_dir "$OUT_DIR" \
    --workers "$NUM_CORES"

echo "=================================================="
echo " Strict Filtration Complete!"
echo " Check $OUT_DIR for the cleaned .pkl files."
echo "=================================================="