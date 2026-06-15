#!/bin/bash
# Exit immediately if any command fails
set -e

# ==============================================================================
# run_script_all.sh
# ------------------------------------------------------------------------------
# DESCRIPTION: Automates the tracking analysis pipeline.
#              Stores ALL results in ONE single master folder in /results.
# ==============================================================================

# --- CONFIGURATION ---
INPUT_DIR="/home/juliet/JULIET/260126_code_refine/data/transfer_32215_files_a0b5b085/new_pkl/processed_npy"
BASE_RESULTS_DIR="/home/juliet/JULIET/260126_code_refine/results"
STIM_CSV="/home/juliet/JULIET/260126_code_refine/data/transfer_32215_files_a0b5b085/Stim_timetable_extracted.csv"
WORKERS=12  

# List of ALL Python scripts to run in order
PYTHON_SCRIPTS=(
    "activity_calculation.py"
    "activity_feature_extraction.py"
    "antenna_stats.py"
    "antenna_sleep.py"
    "pulse_activity_script.py"
    "pulse_antenna.py"
    "sleep_analysis.py"
)

# Scripts that require the --stim_csv argument
NEEDS_STIM=(
    "antenna_sleep.py"
    "pulse_activity_script.py"
    "pulse_antenna.py"
    "sleep_analysis.py"
)

# ==============================================================================
# CREATE MASTER FOLDER
# ==============================================================================
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MASTER_DIR="$BASE_RESULTS_DIR/pipeline_run_$TIMESTAMP"
mkdir -p "$MASTER_DIR"

GLOBAL_LOG="$MASTER_DIR/pipeline_execution.log"

echo "==================================================================" | tee -a "$GLOBAL_LOG"
echo "Starting Analysis Pipeline" | tee -a "$GLOBAL_LOG"
echo "Time: $(date)" | tee -a "$GLOBAL_LOG"
echo "Master Result Folder: $MASTER_DIR" | tee -a "$GLOBAL_LOG"
echo "==================================================================" | tee -a "$GLOBAL_LOG"

for SCRIPT in "${PYTHON_SCRIPTS[@]}"; do
    if [[ ! -f "$SCRIPT" ]]; then
        echo "[SKIP] $SCRIPT not found." | tee -a "$GLOBAL_LOG"
        continue
    fi

    SCRIPT_NAME="${SCRIPT%.*}"
    OUT_DIR="$MASTER_DIR/$SCRIPT_NAME"
    mkdir -p "$OUT_DIR"

    echo "" | tee -a "$GLOBAL_LOG"
    echo "------------------------------------------------------------------" | tee -a "$GLOBAL_LOG"
    echo "RUNNING: $SCRIPT" | tee -a "$GLOBAL_LOG"
    echo "------------------------------------------------------------------" | tee -a "$GLOBAL_LOG"

    REQUIRES_STIM=false
    for STIM_SCRIPT in "${NEEDS_STIM[@]}"; do
        if [[ "$SCRIPT" == "$STIM_SCRIPT" ]]; then
            REQUIRES_STIM=true
            break
        fi
    done

    if [ "$REQUIRES_STIM" = true ]; then
        python3 "$SCRIPT" --input_dir "$INPUT_DIR" --out_dir "$OUT_DIR" --stim_csv "$STIM_CSV" --workers "$WORKERS" 2>&1 | tee -a "$GLOBAL_LOG"
    else
        python3 "$SCRIPT" --input_dir "$INPUT_DIR" --out_dir "$OUT_DIR" --workers "$WORKERS" 2>&1 | tee -a "$GLOBAL_LOG"
    fi

    if [ ${PIPESTATUS[0]} -eq 0 ]; then
        echo "[SUCCESS] $SCRIPT completed." | tee -a "$GLOBAL_LOG"
    else
        echo "[ERROR] $SCRIPT failed. Pipeline halted." | tee -a "$GLOBAL_LOG"
        exit 1
    fi
done

echo "" | tee -a "$GLOBAL_LOG"
echo "==================================================================" | tee -a "$GLOBAL_LOG"
echo "Pipeline Finished Successfully at: $(date)" | tee -a "$GLOBAL_LOG"
echo "==================================================================" | tee -a "$GLOBAL_LOG"