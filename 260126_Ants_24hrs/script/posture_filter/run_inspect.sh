#!/bin/bash

echo "=================================================="
echo " Inspecting Merged Tracking Data"
echo "=================================================="

BASE_DIR="/home/juliet/JULIET_3/260126_Ants_24hrs"
SCRIPT="$BASE_DIR/script/posture_filter/inspect_merged_data.py"
INPUT_DIR="$BASE_DIR/results/post_process/frame_merge"

eval "$(conda shell.bash hook)"
conda activate tf_env

# Pass the absolute path so it works regardless of the current working directory
python "$SCRIPT" --input_dir "$INPUT_DIR"

echo "=================================================="