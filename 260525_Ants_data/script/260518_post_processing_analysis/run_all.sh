#!/bin/bash
# Run the full 6-step pipeline end-to-end.
#
# Usage:
#   ./run_all.sh                  # auto-detect cores, bin_sec = 1.0
#   ./run_all.sh 32               # 32 cores, bin_sec = 1.0
#   ./run_all.sh 32 0.5           # 32 cores, bin_sec = 0.5
#
# Environment overrides:
#   FPS=28  TURN_THRESH=45.0  UMAP_NEIGHBORS=15  DBSCAN_EPS=0.6
#   DBSCAN_MINSAMP=4  HEATMAP_MAX_TRACKS=200
set -e

SCRIPT_DIR="$( cd "$(dirname "$0")" && pwd )"

if [ -n "$1" ]; then NUM_CORES=$1; else NUM_CORES=$(nproc); fi
BIN_SEC=${2:-1.0}

echo "##################################################"
echo " 260518 Ant 24h Post-Processing Pipeline"
echo " Cores : $NUM_CORES        Bin: ${BIN_SEC}s"
echo "##################################################"

bash "$SCRIPT_DIR/run_01_merge.sh"      "$NUM_CORES"
bash "$SCRIPT_DIR/run_02_stats.sh"      "$NUM_CORES"
bash "$SCRIPT_DIR/run_03_visualize.sh"  "$NUM_CORES"
bash "$SCRIPT_DIR/run_04_filter.sh"     "$NUM_CORES"
bash "$SCRIPT_DIR/run_05_activity.sh"   "$NUM_CORES" "$BIN_SEC"
bash "$SCRIPT_DIR/run_06_cluster.sh"

echo "##################################################"
echo " Pipeline complete."
echo " Results: results/260518_post_process_v2/"
echo "##################################################"
