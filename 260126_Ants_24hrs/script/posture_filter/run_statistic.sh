#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "=================================================="
echo " Starting Post-Processing Statistical Analysis"
echo "=================================================="

# 1. Define Paths
BASE_DIR="/home/juliet/JULIET_3/260126_Ants_24hrs"
SCRIPT="$BASE_DIR/script/posture_filter/post_process_stats.py"
INPUT_DIR="$BASE_DIR/results/post_process/frame_merge"
OUT_DIR="$BASE_DIR/results/post_process/stats"

# 2. Activate Conda Environment
echo "Activating conda environment 'tf_env'..."
eval "$(conda shell.bash hook)"
conda activate tf_env

# 3. Execute the Python Script
echo "Extracting distances, missing data, and orientation changes..."
python "$SCRIPT" \
    --input_dir "$INPUT_DIR" \
    --out_dir "$OUT_DIR" \
    --turn_thresh 45.0

echo "=================================================="
echo " Pipeline Complete!"
echo "=================================================="