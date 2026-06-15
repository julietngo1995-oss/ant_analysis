#!/bin/bash
# Exit immediately if any command fails
set -e

# ==============================================================================
# DESCRIPTION: Automates the tracking analysis pipeline.
#              Stores ALL results in ONE single master folder in /results.
# ==============================================================================

# --- CONFIGURATION ---
INPUT_DIR="/home/juliet/JULIET/260126_code_refine/data/transfer_32261_files_1d22b632/npy_260319/processed_npy"
BASE_RESULTS_DIR="/home/juliet/JULIET/260126_code_refine/results"
STIM_CSV="/home/juliet/JULIET/260126_code_refine/data/transfer_32261_files_1d22b632/Stim_timetable_extracted.csv"
WORKERS=22  

# List of ALL Python scripts to run in order
PYTHON_SCRIPTS=(
    "activity_calculation.py"
    "pulse_activity_script.py"
    "antenna_calculation.py"
    "antenna_stats.py"
    "pulse_antenna.py"
    "sleep_analysis.py"
)

# Scripts that require the --stim_csv argument
NEEDS_STIM=(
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

# ==============================================================================
# EXECUTE SCRIPTS
# ==============================================================================
for SCRIPT in "${PYTHON_SCRIPTS[@]}"; do
    if [[ ! -f "$SCRIPT" ]]; then
        echo "[SKIP] $SCRIPT not found in current directory." | tee -a "$GLOBAL_LOG"
        continue
    fi

    SCRIPT_NAME="${SCRIPT%.*}"
    OUT_DIR="$MASTER_DIR/$SCRIPT_NAME"
    mkdir -p "$OUT_DIR"

    echo "" | tee -a "$GLOBAL_LOG"
    echo "------------------------------------------------------------------" | tee -a "$GLOBAL_LOG"
    echo "RUNNING: $SCRIPT" | tee -a "$GLOBAL_LOG"
    echo "OUTPUT:  $OUT_DIR" | tee -a "$GLOBAL_LOG"
    echo "------------------------------------------------------------------" | tee -a "$GLOBAL_LOG"

    # Check if the script requires the stimulation CSV
    REQUIRES_STIM=false
    for STIM_SCRIPT in "${NEEDS_STIM[@]}"; do
        if [[ "$SCRIPT" == "$STIM_SCRIPT" ]]; then
            REQUIRES_STIM=true
            break
        fi
    done

    # Record start time for the individual script
    SCRIPT_START=$(date +%s)

    # Execute with correct arguments
    if [ "$REQUIRES_STIM" = true ]; then
        echo "-> Passing Stim CSV argument..." | tee -a "$GLOBAL_LOG"
        python3 "$SCRIPT" --input_dir "$INPUT_DIR" --out_dir "$OUT_DIR" --stim_csv "$STIM_CSV" --workers "$WORKERS" 2>&1 | tee -a "$GLOBAL_LOG"
    else
        echo "-> Running standard analysis (No Stim CSV)..." | tee -a "$GLOBAL_LOG"
        python3 "$SCRIPT" --input_dir "$INPUT_DIR" --out_dir "$OUT_DIR" --workers "$WORKERS" 2>&1 | tee -a "$GLOBAL_LOG"
    fi

    # Check execution status
    if [ ${PIPESTATUS[0]} -eq 0 ]; then
        SCRIPT_END=$(date +%s)
        DURATION=$((SCRIPT_END - SCRIPT_START))
        echo "[SUCCESS] $SCRIPT completed in ${DURATION} seconds." | tee -a "$GLOBAL_LOG"
    else
        echo "[ERROR] $SCRIPT failed. Stopping pipeline to prevent cascading errors." | tee -a "$GLOBAL_LOG"
        exit 1
    fi
done

echo "" | tee -a "$GLOBAL_LOG"
echo "==================================================================" | tee -a "$GLOBAL_LOG"
echo "Pipeline Finished Successfully at: $(date)" | tee -a "$GLOBAL_LOG"
echo "==================================================================" | tee -a "$GLOBAL_LOG"