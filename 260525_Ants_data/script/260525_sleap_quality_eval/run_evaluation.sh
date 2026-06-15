#!/bin/bash
# ============================================================================
# run_evaluation.sh -- CPU-only wrapper for evaluate_sleap_quality.py
# Computes SLEAP tracking-quality metrics + plots + a stick-figure MP4
# reconstruction from the merged WIDE-format pickles.  NO raw video required
# on input; the output MP4 is rendered from matplotlib frames via
# cv2.VideoWriter (mp4v, CPU-only).
# ============================================================================
# Usage:
#     # Simplest invocation (uses env-var defaults below):
#     bash run_evaluation.sh
#
#     # Override anything you need at the command line:
#     TARGET_CHUNK=1 VEL_THRESH=120 CLIP_FRAMES=8400 \
#     VIDEO_DPI=80 SEED=42 \
#         bash run_evaluation.sh
#
#     # Background run with a timestamped log file:
#     nohup bash run_evaluation.sh \
#         > /mnt/shared3/JULIET/260525_Ants_data/results/sleap_eval_$(date +%Y%m%d_%H%M%S).log 2>&1 &
# ============================================================================
set -euo pipefail

# --- locate this script and the project root ------------------------------
SCRIPT_DIR="$( cd "$(dirname "$0")" && pwd )"
BASE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# --- inputs / outputs (override via environment variables) ----------------
MERGED_DIR="${MERGED_DIR:-$BASE_DIR/results/260518_post_process_v2/01_merged}"
OUT_DIR="${OUT_DIR:-$BASE_DIR/results/260525_sleap_quality_eval}"

# Which merged chunk to use for the stick-figure snapshots & trajectory.
TARGET_CHUNK="${TARGET_CHUNK:-0}"

# --- analysis parameters --------------------------------------------------
FPS="${FPS:-28}"
VEL_THRESH="${VEL_THRESH:-100.0}"          # px / frame
CLIP_FRAMES="${CLIP_FRAMES:-8400}"         # 5 min @ 28 fps
VIDEO_DPI="${VIDEO_DPI:-100}"              # MP4 rasterization DPI (80=fast,150=sharp)
SEED="${SEED:-0}"

# --- impossible-jump clip parameters --------------------------------------
# Top-K events per chunk by displacement are exported as short MP4s with
# the offending body point ringed in red on the event frame.
JUMP_CLIPS_PER_CHUNK="${JUMP_CLIPS_PER_CHUNK:-5}"  # 0 disables jump clips
JUMP_WINDOW="${JUMP_WINDOW:-60}"                   # half-window (frames)

# --- sanity checks --------------------------------------------------------
if [ ! -d "${MERGED_DIR}" ]; then
    echo "ERROR: merged-pickle dir not found: ${MERGED_DIR}"
    echo "       Run the 260518 pipeline step 01 first (run_01_merge.sh)"
    echo "       OR set MERGED_DIR to the directory holding merged_chunk*.pkl."
    exit 1
fi
if [ -z "$(ls -1 "${MERGED_DIR}"/merged_chunk*.pkl 2>/dev/null || true)" ]; then
    echo "ERROR: no merged_chunk*.pkl files in ${MERGED_DIR}"
    exit 1
fi

# --- print the resolved configuration -------------------------------------
echo "=================================================================="
echo " SLEAP TRACKING-QUALITY EVALUATION (CPU, NO RAW VIDEO)"
echo "  Merged dir     : ${MERGED_DIR}"
echo "  Output dir     : ${OUT_DIR}"
echo "  Target chunk   : ${TARGET_CHUNK}"
echo "  FPS            : ${FPS}"
echo "  Vel threshold  : ${VEL_THRESH}  (px/frame)"
echo "  Clip frames    : ${CLIP_FRAMES}  (5 min @ 28 fps)"
echo "  Video DPI      : ${VIDEO_DPI}"
echo "  Jump clips/chk : ${JUMP_CLIPS_PER_CHUNK}"
echo "  Jump window    : ${JUMP_WINDOW}  (frames each side of event)"
echo "  Seed           : ${SEED}"
echo "=================================================================="

# --- activate the same conda env the rest of the project uses -------------
eval "$(conda shell.bash hook)"
conda activate tf_env

mkdir -p "${OUT_DIR}"

# Force line-buffered stdout/stderr so that `tail -f` on the nohup log file
# shows real-time progress instead of waiting for the OS buffer to fill.
export PYTHONUNBUFFERED=1

# --- launch the Python evaluator ------------------------------------------
python -u "${SCRIPT_DIR}/evaluate_sleap_quality.py" \
    --merged_dir            "${MERGED_DIR}" \
    --out_dir               "${OUT_DIR}" \
    --target_chunk          "${TARGET_CHUNK}" \
    --fps                   "${FPS}" \
    --vel_thresh            "${VEL_THRESH}" \
    --clip_frames           "${CLIP_FRAMES}" \
    --video_dpi             "${VIDEO_DPI}" \
    --jump_clips_per_chunk  "${JUMP_CLIPS_PER_CHUNK}" \
    --jump_window           "${JUMP_WINDOW}" \
    --seed                  "${SEED}"

echo "Done.  Results in ${OUT_DIR}"
