#!/bin/bash
# Step 6 - Clustering, z-score heatmap, activity heatmap, timeline plots.
set -e

SCRIPT_DIR="$( cd "$(dirname "$0")" && pwd )"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

ACTIVITY_DIR="$BASE_DIR/results/260518_post_process_v2/05_activity"
OUT_DIR="$BASE_DIR/results/260518_post_process_v2/06_clustering"
SCRIPT="$SCRIPT_DIR/06_cluster_activity.py"

UMAP_NEIGHBORS=${UMAP_NEIGHBORS:-15}
DBSCAN_EPS=${DBSCAN_EPS:-0.6}
DBSCAN_MINSAMP=${DBSCAN_MINSAMP:-4}
HEATMAP_MAX_TRACKS=${HEATMAP_MAX_TRACKS:-200}

echo "=================================================="
echo " STEP 6 - CLUSTERING & ACTIVITY VISUALIZATIONS"
echo " UMAP n_neighbors=$UMAP_NEIGHBORS  DBSCAN eps=$DBSCAN_EPS  min_samples=$DBSCAN_MINSAMP"
echo " Heatmap max tracks: $HEATMAP_MAX_TRACKS"
echo " Input : $ACTIVITY_DIR"
echo " Output: $OUT_DIR"
echo "=================================================="

eval "$(conda shell.bash hook)"
conda activate tf_env

mkdir -p "$OUT_DIR"
python "$SCRIPT" \
    --activity_dir       "$ACTIVITY_DIR" \
    --out_dir            "$OUT_DIR" \
    --umap_neighbors     "$UMAP_NEIGHBORS" \
    --dbscan_eps         "$DBSCAN_EPS" \
    --dbscan_min_samples "$DBSCAN_MINSAMP" \
    --heatmap_max_tracks "$HEATMAP_MAX_TRACKS"

echo "Step 6 complete."
