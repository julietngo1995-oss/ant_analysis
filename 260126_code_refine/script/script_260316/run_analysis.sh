#!/bin/bash

# ==============================================================================
# SLEEP & ACTIVITY ANALYSIS PIPELINE EXECUTION SCRIPT
# ==============================================================================

# 1. Define Paths for Sleep Analysis
BASE_DIR="/home/juliet/JULIET/260126_code_refine"
SLEEP_CSV="$BASE_DIR/results/pipeline_run_20260319_132739/sleep_analysis/Sleep_Phase_Raw_Data.csv" 
STIM_CSV="$BASE_DIR/data/transfer_32261_files_1d22b632/Stim_timetable_extracted.csv"
OUT_DIR="$BASE_DIR/results/pipeline_run_20260319_132739/sleep_analysis/"
SUMMARY_CSV="$BASE_DIR/results/pipeline_run_20260319_132739/sleep_analysis/Sleep_Sec_Per_Hour_Summary.csv"
SLEEP_SCRIPT="sleep_features_analysis.py"

# 2. Define Paths for Activity Analysis
ACTIVITY_CSV="/home/juliet/JULIET/260126_code_refine/results/pipeline_run_20260319_132739/activity_calculation/Behavioral_Features_1Sec_Bins_All.csv"
ACTIVITY_STIM_CSV="$BASE_DIR/data/transfer_32261_files_1d22b632/Stim_timetable_extracted.csv"
ACTIVITY_OUT_DIR="/home/juliet/JULIET/260126_code_refine/results/pipeline_run_20260319_132739/activity_calculation/"
ACTIVITY_SCRIPT="activity_features_analysis.py"

echo "=================================================="
echo " Starting Sleep & Activity Feature Analysis Pipeline"
echo "=================================================="

# 3. Activate Conda Environment
# Sourcing the conda profile allows 'conda activate' to work inside a bash script
echo "Activating conda environment 'tf_env'..."
source /home/juliet/miniconda3/etc/profile.d/conda.sh
conda activate tf_env

# 4. Verify Sleep Files Exist
if [ ! -f "$SLEEP_CSV" ]; then
    echo "ERROR: Sleep CSV not found at $SLEEP_CSV"
    exit 1
fi

if [ ! -f "$STIM_CSV" ]; then
    echo "ERROR: Sleep Stim CSV not found at $STIM_CSV"
    exit 1
fi

if [ ! -f "$SLEEP_SCRIPT" ]; then
    echo "ERROR: Sleep Python script not found in current directory: $SLEEP_SCRIPT"
    exit 1
fi

if [ ! -f "$SUMMARY_CSV" ]; then
    echo "WARNING: Summary CSV not found at $SUMMARY_CSV"
fi

# 5. Verify Activity Files Exist
if [ ! -f "$ACTIVITY_SCRIPT" ]; then
    echo "WARNING: Activity Python script not found: $ACTIVITY_SCRIPT"
fi

if [ ! -f "$ACTIVITY_CSV" ]; then
    echo "WARNING: Activity CSV not found at $ACTIVITY_CSV"
fi

# 6. Execute the Sleep Python Script
echo "Running Sleep analysis script..."
python3 "$SLEEP_SCRIPT" \
    --sleep_csv "$SLEEP_CSV" \
    --stim_csv "$STIM_CSV" \
    --out_dir "$OUT_DIR" \
    --summary_csv "$SUMMARY_CSV"

# 7. Execute the Activity Python Script
if [ -f "$ACTIVITY_SCRIPT" ] && [ -f "$ACTIVITY_CSV" ]; then
    echo "Running Activity analysis script..."
    python3 "$ACTIVITY_SCRIPT" \
        --activity_csv "$ACTIVITY_CSV" \
        --stim_csv "$ACTIVITY_STIM_CSV" \
        --out_dir "$ACTIVITY_OUT_DIR"
else
    echo "Skipping Activity analysis due to missing script or input files."
fi

# 8. Finish
echo "=================================================="
echo " Pipeline Complete!"
echo " Sleep Results: $OUT_DIR/sleep_analysis_results"
echo " Activity Results: $ACTIVITY_OUT_DIR"
echo "=================================================="