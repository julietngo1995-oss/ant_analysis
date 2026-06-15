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
echo " Starting Data Flagging Pipeline"
echo " (Finding 98th Percentile Outliers & Jitter)"
echo " Allocated CPU Cores: $NUM_CORES"
echo "=================================================="

# 1. Define Paths
BASE_DIR="/home/juliet/JULIET_3/260126_Ants_24hrs"
SCRIPT="$BASE_DIR/script/posture_filter/flag_outliers.py"
INPUT_DIR="$BASE_DIR/results/post_process/frame_merge"
OUT_DIR="$BASE_DIR/results/post_process/flagged_merge"

# 2. Activate Conda Environment
echo "Activating conda environment 'tf_env'..."
eval "$(conda shell.bash hook)"
conda activate tf_env

# 3. Execute the Python Script
echo "Extracting features and flagging anomalous tracking frames..."
python "$SCRIPT" \
    --input_dir "$INPUT_DIR" \
    --out_dir "$OUT_DIR" \
    --workers "$NUM_CORES"

echo "=================================================="
echo " Flagging Complete!"
echo " Check $OUT_DIR for the clean feature .pkl files."
echo "=================================================="