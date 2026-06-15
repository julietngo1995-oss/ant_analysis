#!/bin/bash

# --- Slurm Scheduler Options (ignored if running locally) ---
#SBATCH --job-name=ant_annotation      # Job name
#SBATCH --output=annotation_%j.log     # Standard output log (%j = job ID)
#SBATCH --error=annotation_%j.err      # Standard error log
#SBATCH --ntasks=1                     # Run a single task
#SBATCH --cpus-per-task=30             # Request 30 CPU cores
#SBATCH --mem=32G                      # Request 32GB RAM (Adjust as needed)
#SBATCH --time=01:00:00                # Time limit (hh:mm:ss)

# --- Environment Setup ---
echo "Starting job on $(hostname) at $(date)"


# --- Execution ---
# The -u flag forces python to use unbuffered output, so logs appear immediately
python -u light_dark_analysis_v1.py

echo "Job finished at $(date)"