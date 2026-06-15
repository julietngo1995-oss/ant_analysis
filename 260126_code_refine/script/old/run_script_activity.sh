#!/bin/bash

# ==============================================================================
# Slurm Scheduler Options
# ==============================================================================
#SBATCH --job-name=stim_response           # Job name
#SBATCH --output=stim_response_%j.log      # Standard output log (%j = job ID)
#SBATCH --error=stim_response_%j.err       # Standard error log
#SBATCH --ntasks=1                         # Run a single task
#SBATCH --cpus-per-task=8                  # Request 8 CPU cores
#SBATCH --mem=64G                          # Request 64GB RAM to prevent OOM kills
#SBATCH --time=02:00:00                    # Time limit (hh:mm:ss)

# Exit immediately if any command fails
set -e

echo "=============================================================================="
echo " Starting Stimulation Response Analysis Job"
echo " Date: $(date)"
echo " Host: $(hostname)"
echo "=============================================================================="

# ---------------------------------------------------------
# 1. Environment Setup
# ---------------------------------------------------------
echo "-> Activating conda environment 'tf_env'..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tf_env

# ---------------------------------------------------------
# 2. Define File Paths & Variables
# ---------------------------------------------------------
PYTHON_SCRIPT="pulse_activity_script.py"

INPUT_DIR="/home/juliet/JULIET/260126_code_refine/results/transfer_32261_files_1d22b632/processed_npy"
STIM_CSV="/home/juliet/JULIET/260126_code_refine/data/transfer_32261_files_1d22b632/processed/Stim_timetable_extracted.csv"
OUTPUT_DIR="/home/juliet/JULIET/260126_code_refine/results/stim_activity_stats_260312_1047"

# Automatically use SLURM's core count, or fallback to 8 if run locally
CORES=${SLURM_CPUS_PER_TASK:-8}

# Ensure the output directory exists before running
mkdir -p "$OUTPUT_DIR"

# ---------------------------------------------------------
# 3. Execute the Python Pipeline
# ---------------------------------------------------------
echo "-> Executing: $PYTHON_SCRIPT"
echo "-> Allocated Workers: $CORES"

# The -u flag forces python to use unbuffered output (logs update immediately)
python -u "$PYTHON_SCRIPT" \
    --input_dir "$INPUT_DIR" \
    --stim_csv "$STIM_CSV" \
    --out_dir "$OUTPUT_DIR" \
    --workers "$CORES"


echo "=============================================================================="
echo " Job completed successfully at $(date)"
echo "=============================================================================="