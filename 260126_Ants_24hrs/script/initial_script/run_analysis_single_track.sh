#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# ==============================================================================
# INTERACTIVE TICKLING ANALYSIS PIPELINE
# ==============================================================================

# --- CORE ALLOCATION ---
# Allow user to pass the number of cores as an argument.
# Default to 32 if no argument is provided. 
# Usage example: nohup bash ./run_analysis_single_track.sh > output.log 2>&1 &
NUM_CORES=20  # Default value

echo "=================================================="
echo " Starting Interactive Tickling Analysis Pipeline"
echo " Allocated CPU Cores for Processing: $NUM_CORES"
echo "=================================================="

# 1. Define Paths
BASE_DIR="/home/juliet/JULIET_3/260126_Ants_24hrs"

# Make sure this points to the wide-format CSV you generated!
INPUT_CSV="$BASE_DIR/results/target_trajectory_wide_128.csv" 
OUT_DIR="$BASE_DIR/results/tickling_analysis_robust_128"

# The name of your python script
SCRIPT="$BASE_DIR/script/260427_Robust_activity.py"

# 2. Create Output Directory if it doesn't exist
mkdir -p "$OUT_DIR"

# 3. Run the Tickling Analysis Script
echo "--------------------------------------------------"
echo "Running Interactive Tickling Analysis using $NUM_CORES cores..."
python "$SCRIPT" \
    --input_csv "$INPUT_CSV" \
    --out_dir "$OUT_DIR" \
    --workers "$NUM_CORES" \
    --start_time 1800 \
    --end_time 3600

# 4. Finish
echo "=================================================="
echo " Pipeline Complete!"
echo " Results saved in: $OUT_DIR"
echo "=================================================="