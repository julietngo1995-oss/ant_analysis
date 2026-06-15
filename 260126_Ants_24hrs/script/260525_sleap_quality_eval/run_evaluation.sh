#!/bin/bash
# ============================================================================
# run_evaluation.sh -- CPU-only wrapper for evaluate_sleap_quality.py
#
# Reads the per-camera parquet pairs in data/ (no merged pkl required), builds
# a global frame index from each parquet's num_frames metadata, restricts the
# analysis to the [START_HOUR, END_HOUR) time window, and writes:
#       <OUT_DIR>/h{START}-h{END}/
#           sleap_quality_report.json
#           Missingness_heatmap.png
#           Velocity_histogram.png
#           Trajectory_overlay.png
#           overlay_frames{S}-{E}_stickfigure.mp4
#           jump_clips/*.mp4
# ============================================================================
# Usage:
#   # Simplest:  full 24 h, 1 worker
#   bash run_evaluation.sh
#
#   # Restrict to hours 0..3, 8 workers, custom velocity threshold:
#   START_HOUR=0  END_HOUR=3  WORKERS=8  VEL_THRESH=120 bash run_evaluation.sh
#
#   # Background:
#   nohup bash run_evaluation.sh \
#     > "$BASE_DIR/results/sleap_eval_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
# ============================================================================
set -euo pipefail

# --- locate this script + the project root --------------------------------
SCRIPT_DIR="$( cd "$(dirname "$0")" && pwd )"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# --- INPUT / OUTPUT (override via env vars) --------------------------------
INPUT_DIR="${INPUT_DIR:-$BASE_DIR/data}"
OUT_DIR="${OUT_DIR:-$BASE_DIR/results/260525_sleap_quality_eval}"

# --- ANALYSIS TIME WINDOW (hours since recording start) -------------------
# Examples:  START=0 END=3  -> first 3 hours
#            START=0 END=24 -> entire recording
START_HOUR="${START_HOUR:-0}"
END_HOUR="${END_HOUR:-24}"

# --- ANALYSIS PARAMETERS --------------------------------------------------
FPS="${FPS:-28}"
VEL_THRESH="${VEL_THRESH:-100.0}"          # px / frame  (bio-impossible above this)
CLIP_FRAMES="${CLIP_FRAMES:-8400}"         # exactly 5 min @ 28 fps
VIDEO_DPI="${VIDEO_DPI:-100}"              # MP4 raster DPI (80=fast, 150=sharp)
SEED="${SEED:-0}"

# --- IMPOSSIBLE-JUMP CLIPS -------------------------------------------------
JUMP_CLIPS_PER_CHUNK="${JUMP_CLIPS_PER_CHUNK:-5}"   # 0 disables
JUMP_WINDOW="${JUMP_WINDOW:-60}"                     # half-window (frames)

# --- PARALLELISM (CPU workers) --------------------------------------------
# Each worker = one chunk in memory at a time; peak RAM ~= WORKERS * chunk_size.
# Pick a value that fits your server's RAM (a 28 fps / 24h chunk = ~83k rows
# * 22 cols * 8 bytes ~= 15 MB pre-pivot, so even 16 workers stays under 1 GB).
WORKERS="${WORKERS:-4}"

# --- SANITY CHECKS ---------------------------------------------------------
if [ ! -d "${INPUT_DIR}" ]; then
    echo "ERROR: input dir not found: ${INPUT_DIR}"
    exit 1
fi
if [ -z "$(ls -1 "${INPUT_DIR}"/*_left.parquet 2>/dev/null || true)" ]; then
    echo "ERROR: no *_left.parquet files in ${INPUT_DIR}"
    exit 1
fi

# --- PRINT RESOLVED CONFIG ------------------------------------------------
echo "=================================================================="
echo " SLEAP TRACKING-QUALITY EVALUATION  (CPU-only, parquet-driven)"
echo "  Input dir       : ${INPUT_DIR}"
echo "  Output dir      : ${OUT_DIR}"
echo "  Time window     : h${START_HOUR} -> h${END_HOUR}"
echo "  FPS             : ${FPS}"
echo "  Vel threshold   : ${VEL_THRESH} (px/frame)"
echo "  Clip frames     : ${CLIP_FRAMES} (5 min @ 28 fps)"
echo "  Video DPI       : ${VIDEO_DPI}"
echo "  Jump clips/chk  : ${JUMP_CLIPS_PER_CHUNK}"
echo "  Jump half-win   : ${JUMP_WINDOW} frames"
echo "  Workers (CPU)   : ${WORKERS}"
echo "  Seed            : ${SEED}"
echo "=================================================================="

# --- ACTIVATE THE PROJECT'S CONDA ENV -------------------------------------
eval "$(conda shell.bash hook)"
conda activate tf_env

# --- STRICT CPU-ONLY ------------------------------------------------------
# Hide GPUs from everything in this process tree.  Even if a downstream lib
# tries to import CUDA, it will see "no devices" and fall back to CPU.
export CUDA_VISIBLE_DEVICES=""
export TF_CPP_MIN_LOG_LEVEL=3
export TF_FORCE_GPU_ALLOW_GROWTH=true

# Cap BLAS / OpenMP threads PER PROCESS so the worker count we asked for is
# the actual CPU concurrency (otherwise numpy/pandas can spawn one BLAS
# thread per CPU per worker and oversubscribe the box).
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

# Make the stick-figure progress log appear in real time under nohup.
export PYTHONUNBUFFERED=1

mkdir -p "${OUT_DIR}"

# --- LAUNCH ---------------------------------------------------------------
python -u "${SCRIPT_DIR}/evaluate_sleap_quality.py" \
    --input_dir             "${INPUT_DIR}"          \
    --out_dir               "${OUT_DIR}"            \
    --start_hour            "${START_HOUR}"         \
    --end_hour              "${END_HOUR}"           \
    --fps                   "${FPS}"                \
    --vel_thresh            "${VEL_THRESH}"         \
    --clip_frames           "${CLIP_FRAMES}"        \
    --video_dpi             "${VIDEO_DPI}"          \
    --jump_clips_per_chunk  "${JUMP_CLIPS_PER_CHUNK}" \
    --jump_window           "${JUMP_WINDOW}"        \
    --workers               "${WORKERS}"            \
    --seed                  "${SEED}"

echo "Done.  Results in ${OUT_DIR}/h${START_HOUR}-h${END_HOUR}/"
