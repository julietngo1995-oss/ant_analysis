#!/bin/bash

# --- SLURM JOB CONFIGURATION ---
#SBATCH --job-name=ant_sleep_analysis     # Job name
#SBATCH --output=logs/%x_%j.out           # Standard output log (logs/jobname_jobid.out)
#SBATCH --error=logs/%x_%j.err            # Standard error log (logs/jobname_jobid.err)
#SBATCH --nodes=1                         # Run on a single node
#SBATCH --ntasks=1                        # Run a single task
#SBATCH --cpus-per-task=16                # Request 16 CPUs for parallel processing
#SBATCH --mem=32G                         # Request 32GB RAM (Adjust if dataset is huge)
#SBATCH --time=12:00:00                   # Time limit hrs:min:sec

# --- SETUP ---

# 1. Create a logs directory if it doesn't exist
mkdir -p logs

# 2. Print job info for debugging
echo "Job started on $(date)"
echo "Running on node: $(hostname)"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"

# 3. Environment Setup (Uncomment the method you use)

# OPTION A: If you use Conda/Mamba
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate ants_env

# OPTION B: If you use virtualenv
# source /workspace/venv/bin/activate

# OPTION C: If you use modules (common on HPC)
# module load python/3.9
# module load opencv

# --- EXECUTION ---

# Run the python script
# We pass the python buffer flag (-u) to see print statements immediately in the log
python3 -u dat_analyze4.py

# --- CLEANUP ---
echo "Job finished on $(date)"