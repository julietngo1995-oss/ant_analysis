#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

if [ -n "$1" ]; then
    NUM_CORES=$1
    echo "User specified core count. Using $NUM_CORES cores."
else
    NUM_CORES=$(nproc)
    echo "No core count provided. Auto-detected maximum available cores: $NUM_CORES"
fi

echo "=================================================="
echo " Starting Post-Filter Activity & Clustering Pipeline"
echo " (24-Hour Continuous Baseline - No Stimulation)"
echo " Allocated CPU Cores: $NUM_CORES"
echo "=================================================="

# 1. Define Paths
BASE_DIR="/home/juliet/JULIET_3/260126_Ants_24hrs"
SCRIPT_CALC="$BASE_DIR/script/posture_filter/calc_activity.py"
SCRIPT_CLUSTER="$BASE_DIR/script/posture_filter/cluster_activity.py"

# 2. Activate Conda Environment
echo "Activating conda environment 'tf_env'..."
eval "$(conda shell.bash hook)"
conda activate tf_env

# 3. Phase 1: Calculate Activity from Filtered .pkl files
echo ""
echo "--- Phase 1: Calculating 1-Sec Binned Behavioral Features ---"
python "$SCRIPT_CALC" --workers "$NUM_CORES"

# 4. Phase 2: Run UMAP/DBSCAN Clustering
echo ""
echo "--- Phase 2: Generating 24-Hour UMAP Embeddings & Clustering ---"
python "$SCRIPT_CLUSTER"

echo "=================================================="
echo " Pipeline Complete!"
echo " Check results/post_process/activity/ for CSVs and plots."
echo "=================================================="