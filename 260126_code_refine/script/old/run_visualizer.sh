#!/bin/bash
# Exit immediately if any command fails
set -e

echo "=================================================="
echo "Running Antenna Angle Visualizer"
echo "Date: $(date)"
echo "=================================================="

# --- CONFIGURATION ---
INPUT_DIR="/home/juliet/JULIET/260126_code_refine/data/transfer_32215_files_a0b5b085/new_pkl/processed_npy"
BASE_RESULTS_DIR="/home/juliet/JULIET/260126_code_refine/results"
OUT_DIR="${BASE_RESULTS_DIR}/antenna_visualization_$(date +%Y%m%d_%H%M%S)"
PYTHON_SCRIPT="visualize_antenna_angles.py"

# Optional: Set a specific track ID here, or leave empty to auto-select
# Example: TRACK_ID="15"
TRACK_ID="" 

# Create the output directory
mkdir -p "$OUT_DIR"

LOG_FILE="${OUT_DIR}/output.log"

echo "Input Directory: $INPUT_DIR"
echo "Output Directory: $OUT_DIR"
echo "Standard output and errors will be saved to $LOG_FILE"
echo "--------------------------------------------------"

# Build the execution command
CMD="python3 -u $PYTHON_SCRIPT --input_dir \"$INPUT_DIR\" --out_dir \"$OUT_DIR\""

if [ -n "$TRACK_ID" ]; then
    CMD="$CMD --track_id $TRACK_ID"
    echo "-> Targeting specific TrackID: $TRACK_ID"
else
    echo "-> Auto-selecting a valid TrackID with full antenna visibility."
fi

# Run the python script and log output
eval $CMD 2>&1 | tee "$LOG_FILE"

echo "--------------------------------------------------"
echo "Execution finished at: $(date)"
echo "Check $OUT_DIR for your plotted image."
echo "=================================================="