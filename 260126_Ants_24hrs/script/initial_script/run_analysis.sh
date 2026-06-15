#!/bin/bash

# ==============================================================================
# SLEEP & ACTIVITY ANALYSIS PIPELINE EXECUTION SCRIPT
# ==============================================================================

# 1. Define Paths for Sleep Analysis
BASE_DIR="/home/juliet/JULIET_3/260126_Ants_24hrs/"
INPUT_DIR="$BASE_DIR/data/" 
OUT_DIR="$BASE_DIR/results/find_top_track/"
SCRIPT="$BASE_DIR/script/find_top_track.py" # Adjusted to match the filename
NUM_CORES=30  # Number of CPU cores to use for processing

echo "=================================================="
echo " Starting Sleep & Activity Feature Analysis Pipeline"
echo "=================================================="

# 3. Activate Conda Environment
# Sourcing the conda profile allows 'conda activate' to work inside a bash script
echo "Activating conda environment 'tf_env'..."
eval "$(conda shell.bash hook)"
conda activate tf_env

# 4. Execute the Python Script using 20 Cores
echo "Scanning parquet files for top tracks using $NUM_CORES CPU cores..."
python "$SCRIPT" --input_dir "$INPUT_DIR" --workers "$NUM_CORES"

# 8. Finish
echo "=================================================="
echo " Pipeline Complete!"
echo " Sleep Results: $OUT_DIR/sleep_analysis_results"
echo " Activity Results: $ACTIVITY_OUT_DIR"
echo "=================================================="