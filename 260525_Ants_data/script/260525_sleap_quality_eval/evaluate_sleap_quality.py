"""
============================================================================
SLEAP Tracking-Quality Evaluation Pipeline  (CPU-ONLY, NO VIDEO REQUIRED)
============================================================================

Reads the WIDE-format merged pickles produced by step 01 of the 260518
post-processing pipeline (one row per (Frame, TrackID), with columns
X0..X9 / Y0..Y9; NaN means the body point was not detected for that pair).

Inputs
------
    <merged_dir>/merged_chunk000.pkl
    <merged_dir>/merged_chunk001.pkl
    <merged_dir>/merged_chunk002.pkl
    <merged_dir>/merge_metadata.json   (optional; only used for per-chunk
                                        num_frames if present)

Outputs
-------
    1. sleap_quality_report.json
         - % empty frames per chunk + overall
         - % missing per body part (BP0..BP9)
         - average per-track missing-frame rate
         - velocity / jitter flag counts per body part

    2. Missingness_heatmap.png   - body part x time-bin grid of % missing
    3. Velocity_histogram.png    - per-frame displacement distribution with
                                   the biologically-impossible threshold

    4. overlay_chunk{NNN}_stickfigure.mp4 - reconstructed stick-figure
                                            ANIMATION on a blank white
                                            canvas, one matplotlib frame per
                                            video frame across a random
                                            continuous 5-minute (8400-frame)
                                            window.  Encoded with the mp4v
                                            CPU codec via cv2.VideoWriter
                                            (no ffmpeg dependency, no GPU).
    5. Trajectory_overlay.png    - all head (BP0) trajectories from that
                                   same 5-minute window, overlaid on one
                                   canvas (one line per TrackID).

    6. jump_clips/jump_chunk{NNN}_evt{II}_frame{FFFFFFFF}_track{TTT}_
        bp{B}_disp{DDDD}px.mp4
                                 - one short stick-figure MP4 per flagged
                                   impossible-jump event (top-K events per
                                   chunk by displacement).  The offending
                                   body point is ringed in red on the
                                   event frame, and a red banner shows
                                   track / BP / displacement / frame.

NO INPUT VIDEO FILE IS REQUIRED.  All visualization is reconstructed purely
from the tracked body-point coordinates.

Memory policy
-------------
We never hold more than one chunk's pickle in memory at a time.  Within a
chunk, the per-frame stick-figure renderer pulls only the rows for the
sampled 5-minute window and reuses one Figure object across all 8400
frames (clears the axes between frames instead of allocating new figures).

Dependencies (all CPU-only):
    numpy, pandas, matplotlib (Agg backend), opencv-python (cv2.VideoWriter)
"""
import os
import re
import glob
import json
import argparse
import random
from collections import defaultdict

import numpy as np
import pandas as pd

# Force a headless matplotlib backend so the script runs on any CPU server
# without DISPLAY / GPU.  'Agg' is pure-CPU rasterization.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

NUM_BODYPOINTS         = 10
WIDE_X_COLS            = [f'X{i}' for i in range(NUM_BODYPOINTS)]
WIDE_Y_COLS            = [f'Y{i}' for i in range(NUM_BODYPOINTS)]

DEFAULT_CLIP_FRAMES    = 8400              # exactly 5 min at 28 fps
DEFAULT_VIDEO_DPI      = 100               # render DPI for each video frame
DEFAULT_FIG_W_INCH     = 10.0              # video frame width (inches)
DEFAULT_FIG_H_INCH     = 7.5               # video frame height (inches)
TIME_BIN_SEC           = 60                # 1-min bins for the heatmap
VELOCITY_SAMPLE_CAP    = 2_000_000         # cap on velocity samples in RAM
DEFAULT_VEL_THRESH_PX  = 100.0             # bio-impossible at 28 fps

CHUNK_RE = re.compile(r'chunk(\d+)')        # filename -> chunk id

# Skeleton: pairs of body-point indices connected by a line.
# Matches the joint topology used in 02_stats_summary.py.
SKELETON_EDGES = [
    (3, 1),                       # body axis     (rear -> thorax)
    (1, 0),                       # thorax -> head
    (1, 2),                       # antenna / head detail
    (1, 4), (4, 5), (5, 6),       # left limb chain
    (1, 7), (7, 8), (8, 9),       # right limb chain
]


# ---------------------------------------------------------------------------
# ARG PARSING
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)

    # --- INPUTS ---
    p.add_argument('--merged_dir', required=True,
                   help='Directory holding the merged WIDE-format pickles '
                        '(merged_chunk*.pkl produced by step 01).')
    p.add_argument('--target_chunk', type=int, default=0,
                   help='Chunk id to draw the stick-figure window from.')

    # --- OUTPUTS ---
    p.add_argument('--out_dir', required=True,
                   help='Destination for JSON, PNGs, snapshot directory.')

    # --- ANALYSIS PARAMETERS ---
    p.add_argument('--fps',         type=int,   default=28)
    p.add_argument('--vel_thresh',  type=float, default=DEFAULT_VEL_THRESH_PX,
                   help='Per-frame px displacement above which a point is '
                        'flagged as a biologically-impossible jump.')
    p.add_argument('--clip_frames', type=int,   default=DEFAULT_CLIP_FRAMES,
                   help='Length of the random continuous window used for '
                        'visual verification (8400 = 5 min at 28 fps).')
    p.add_argument('--video_dpi', type=int, default=DEFAULT_VIDEO_DPI,
                   help='DPI used when rasterizing matplotlib frames into '
                        'the MP4 (lower = faster + smaller, higher = sharper).')
    p.add_argument('--seed', type=int, default=None,
                   help='Random seed for reproducible window start selection.')

    # --- impossible-jump clip parameters ---
    p.add_argument('--jump_clips_per_chunk', type=int, default=5,
                   help='How many of the largest impossible-jump events to '
                        'export as short MP4 clips PER CHUNK (0 disables).')
    p.add_argument('--jump_window', type=int, default=60,
                   help='Half-window in frames around each jump event '
                        '(total clip length = 2*W + 1; 60 -> ~4.3 s @ 28 fps).')

    return p.parse_args()


# ---------------------------------------------------------------------------
# FILE DISCOVERY
# ---------------------------------------------------------------------------

def list_pickles(merged_dir):
    """Return sorted merged_chunk*.pkl paths in `merged_dir`."""
    return sorted(
        f for f in glob.glob(os.path.join(merged_dir, '*.pkl'))
        if CHUNK_RE.search(os.path.basename(f))
    )


def chunk_id_from_path(path):
    """Extract numeric chunk id from a filename like 'merged_chunk002.pkl'."""
    m = CHUNK_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else -1


def load_chunk_num_frames(merged_dir):
    """
    Read num_frames per chunk from merge_metadata.json (if present).  We use
    this only as a denominator for the "empty frames" computation.  Falls
    back gracefully to (max(Frame) - min(Frame) + 1) inside the chunk.
    """
    meta_path = os.path.join(merged_dir, 'merge_metadata.json')
    if not os.path.exists(meta_path):
        return {}
    try:
        with open(meta_path) as fh:
            meta = json.load(fh)
        offsets = {int(k): int(v) for k, v in (meta.get('frame_offsets') or {}).items()}
        # Reconstruct each chunk's num_frames as the distance between
        # successive offsets, plus a final fallback for the last chunk.
        chunks = sorted(offsets.keys())
        result = {}
        for i, cid in enumerate(chunks):
            if i < len(chunks) - 1:
                result[cid] = offsets[chunks[i + 1]] - offsets[cid]
            else:
                result[cid] = None  # will be filled from the data
        return result
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# PER-PICKLE METRIC COMPUTATION
# ---------------------------------------------------------------------------

def process_pickle(pkl_path, fps, vel_thresh, time_bin_sec,
                   max_samples_remaining, chunk_num_frames_hint=None,
                   top_jump_events_per_chunk=5):
    """
    Aggregate quality metrics for ONE merged pickle file.

    The wide format makes most counts a direct column-wise sum: a missing
    body point i in row r is simply df['Xi'][r] == NaN.  Velocity is
    computed via pandas groupby('TrackID').diff() which is fully vectorized.
    """
    df = pd.read_pickle(pkl_path)
    if df is None or df.empty:
        return _empty_summary()

    # ---- Frame extent of this chunk ----
    f_min = int(df['Frame'].min())
    f_max = int(df['Frame'].max())
    if chunk_num_frames_hint and chunk_num_frames_hint > 0:
        num_frames = int(chunk_num_frames_hint)
    else:
        num_frames = f_max - f_min + 1

    # ---- Per-BP presence counts (denominator = total rows) ----
    # X and Y for the same bp are written together by step 01, so checking
    # X alone is sufficient to identify a missing bp.
    bp_present = np.array(
        [int(df[f'X{i}'].notna().sum()) for i in range(NUM_BODYPOINTS)],
        dtype=np.int64)
    expected_FT = int(len(df))

    # ---- Time-bin geometry (relative to chunk's first frame) ----
    bin_frames = max(1, int(fps * time_bin_sec))
    n_bins     = max(1, int(np.ceil(num_frames / bin_frames)))
    rel        = (df['Frame'].to_numpy() - f_min).astype(np.int64)
    bin_idx    = np.clip(rel // bin_frames, 0, n_bins - 1)

    bin_expected = np.bincount(bin_idx, minlength=n_bins)[:n_bins].astype(np.int64)
    bin_present  = np.zeros((n_bins, NUM_BODYPOINTS), dtype=np.int64)
    for i in range(NUM_BODYPOINTS):
        m = df[f'X{i}'].notna().to_numpy()
        if m.any():
            bin_present[:, i] = np.bincount(bin_idx[m], minlength=n_bins)[:n_bins]

    # ---- Frame coverage ----
    frames_with_data = int(df['Frame'].nunique())

    # ---- Per-track frame counts (for the "avg per-track missing" metric) ----
    track_frames = df.groupby('TrackID').size().to_dict()
    track_frames = {int(k): int(v) for k, v in track_frames.items()}

    # ---- Velocity / jitter check (per (TrackID, Bodypoint), consecutive frames) ----
    df_sorted = df.sort_values(['TrackID', 'Frame'])
    g         = df_sorted.groupby('TrackID', sort=False)
    dF        = g['Frame'].diff().to_numpy()
    valid_F   = (dF == 1)

    total_disp = np.zeros(NUM_BODYPOINTS, dtype=np.int64)
    impossible = np.zeros(NUM_BODYPOINTS, dtype=np.int64)
    vel_samples = []
    # Accumulate impossible-jump events across all body points, then keep only
    # the top-K by displacement at the end.  Each entry is the row index in
    # `df_sorted` so we can recover Frame + TrackID without paying an O(N)
    # iloc / iterrows pass per event.
    jump_records = []   # list of (displacement, row_idx_in_sorted, bp)
    sorted_frames  = df_sorted['Frame'].to_numpy()
    sorted_tracks  = df_sorted['TrackID'].to_numpy()

    for i in range(NUM_BODYPOINTS):
        dx = g[f'X{i}'].diff().to_numpy()
        dy = g[f'Y{i}'].diff().to_numpy()
        with np.errstate(invalid='ignore'):
            d   = np.sqrt(dx * dx + dy * dy)
            ok  = valid_F & np.isfinite(d)
        if ok.any():
            d_v = d[ok]
            total_disp[i] = int(d_v.size)
            impossible[i] = int((d_v > vel_thresh).sum())
            # Reservoir-style cap so we never blow up RAM.
            remaining = max_samples_remaining - len(vel_samples)
            if remaining > 0:
                take = int(min(remaining, d_v.size))
                if take == d_v.size:
                    vel_samples.extend(d_v.tolist())
                else:
                    idx = np.random.choice(d_v.size, size=take, replace=False)
                    vel_samples.extend(d_v[idx].tolist())

            # Capture the indices of impossible jumps for this BP.  We only
            # keep the K largest per BP up-front so the running list stays
            # bounded even when there are millions of flagged jumps.
            if top_jump_events_per_chunk > 0:
                imp_mask = ok & (d > vel_thresh)
                if imp_mask.any():
                    imp_idx = np.where(imp_mask)[0]
                    if imp_idx.size > top_jump_events_per_chunk:
                        # Partial-sort: keep the K largest displacements only.
                        top_k = np.argpartition(
                            -d[imp_idx], top_jump_events_per_chunk - 1
                        )[:top_jump_events_per_chunk]
                        imp_idx = imp_idx[top_k]
                    for ri in imp_idx:
                        jump_records.append((float(d[ri]), int(ri), int(i)))

    # Reduce to the top-K events for the whole chunk (across all body points).
    jump_records.sort(key=lambda t: -t[0])
    jump_records = jump_records[:top_jump_events_per_chunk]
    top_jump_events = [
        {
            'frame':        int(sorted_frames[ri]),
            'track_id':     int(sorted_tracks[ri]),
            'bodypoint':    int(bp),
            'displacement': float(disp),
        }
        for disp, ri, bp in jump_records
    ]

    return {
        'num_frames':       int(num_frames),
        'f_min':            int(f_min),
        'f_max':            int(f_max),
        'expected_FT':      int(expected_FT),
        'bp_present':       bp_present.tolist(),
        'bin_expected':     bin_expected.tolist(),
        'bin_present':      bin_present.tolist(),
        'frames_with_data': int(frames_with_data),
        'track_frames':     track_frames,
        'total_disp':       total_disp.tolist(),
        'impossible':       impossible.tolist(),
        'vel_samples':      vel_samples,
        'top_jump_events':  top_jump_events,
        'n_bins':           int(n_bins),
        'bin_frames':       int(bin_frames),
    }


def _empty_summary():
    return {
        'num_frames': 0, 'f_min': 0, 'f_max': -1,
        'expected_FT': 0, 'bp_present': [0] * NUM_BODYPOINTS,
        'bin_expected': [], 'bin_present': [],
        'frames_with_data': 0, 'track_frames': {},
        'total_disp': [0] * NUM_BODYPOINTS,
        'impossible': [0] * NUM_BODYPOINTS,
        'vel_samples': [], 'top_jump_events': [],
        'n_bins': 0, 'bin_frames': 0,
    }


# ---------------------------------------------------------------------------
# PLOTS  (quantitative)
# ---------------------------------------------------------------------------

def plot_missingness_heatmap(summaries, out_path, time_bin_sec):
    """
    Heatmap: rows = body parts (BP0..BP9), cols = time bins (concatenated
    across chunks in chunk-id order).  Value = fraction of (Frame, TrackID)
    rows in that bin where the body part is MISSING.
    """
    exp_lst = [np.asarray(s['bin_expected'], dtype=np.int64) for s in summaries if s['n_bins'] > 0]
    pre_lst = [np.asarray(s['bin_present'],  dtype=np.int64) for s in summaries if s['n_bins'] > 0]
    if not exp_lst:
        print('  (no data for missingness heatmap)')
        return

    bin_expected = np.concatenate(exp_lst, axis=0)         # (T,)
    bin_present  = np.concatenate(pre_lst, axis=0)         # (T, BP)
    safe         = np.maximum(bin_expected, 1)
    miss         = 1.0 - (bin_present / safe[:, None])     # (T, BP)
    miss[bin_expected == 0] = np.nan

    fig_w   = float(min(22.0, max(8.0, miss.shape[0] / 4.0)))
    fig, ax = plt.subplots(figsize=(fig_w, 4.0))
    im = ax.imshow(miss.T, aspect='auto', cmap='magma',
                   vmin=0.0, vmax=1.0,
                   interpolation='nearest', origin='upper')
    cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label('Fraction missing')
    ax.set_yticks(range(NUM_BODYPOINTS))
    ax.set_yticklabels([f'BP{i}' for i in range(NUM_BODYPOINTS)])
    ax.set_xlabel(f'Time bin ({time_bin_sec}s each)')
    ax.set_ylabel('Body part')
    ax.set_title('SLEAP body-part missingness across time')
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_velocity_histogram(vel_samples, vel_thresh, out_path):
    """Pooled per-frame displacement histogram (log-y), with threshold line."""
    if not vel_samples:
        print('  (no velocity samples)')
        return
    arr = np.asarray(vel_samples, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return

    p99   = float(np.nanpercentile(arr, 99.0))
    upper = float(max(p99, vel_thresh * 1.5))

    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    ax.hist(np.clip(arr, 0.0, upper), bins=120,
            color='steelblue', edgecolor='black', linewidth=0.3)
    ax.axvline(vel_thresh, color='red', linestyle='--', linewidth=1.4,
               label=f'Bio-impossible threshold = {vel_thresh:g} px/frame')
    ax.set_yscale('log')
    ax.set_xlabel('Per-frame body-point displacement (pixels)')
    ax.set_ylabel('Count (log scale)')
    ax.set_title(f'Per-frame velocity distribution  '
                 f'(N={arr.size:,} samples, clipped at {upper:.1f}px)')
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# STICK-FIGURE VISUALIZATIONS  (NO VIDEO REQUIRED)
# ---------------------------------------------------------------------------

def _row_to_arrays(row):
    """Pull XY arrays for the 10 body points out of one wide-format row."""
    xs = np.asarray([row[c] for c in WIDE_X_COLS], dtype=np.float64)
    ys = np.asarray([row[c] for c in WIDE_Y_COLS], dtype=np.float64)
    return xs, ys


def _compute_canvas_extent(sub):
    """Auto-fit canvas to all finite coordinates in the window, with padding."""
    xs = sub[WIDE_X_COLS].to_numpy()
    ys = sub[WIDE_Y_COLS].to_numpy()
    if np.all(~np.isfinite(xs)) or np.all(~np.isfinite(ys)):
        return (0.0, 1.0), (1.0, 0.0)
    x_min, x_max = float(np.nanmin(xs)), float(np.nanmax(xs))
    y_min, y_max = float(np.nanmin(ys)), float(np.nanmax(ys))
    pad_x = (x_max - x_min) * 0.05 if x_max > x_min else 100.0
    pad_y = (y_max - y_min) * 0.05 if y_max > y_min else 100.0
    # Invert Y so the canvas mimics image coordinates (origin top-left).
    return (x_min - pad_x, x_max + pad_x), (y_max + pad_y, y_min - pad_y)


def _draw_frame_into_axes(ax, fdf, frame_idx, xlim, ylim, cmap):
    """
    Draw one stick-figure frame into a pre-existing matplotlib Axes.  Used
    inside the MP4 rendering loop where we reuse one Figure across all
    8400 frames (allocating a new Figure per frame would be ~5x slower).
    """
    ax.set_facecolor('white')
    if fdf is not None and not fdf.empty:
        for tid, tdf in fdf.groupby('TrackID'):
            tid_int = int(tid)
            color   = cmap(tid_int % 20)
            row     = tdf.iloc[0]                # (Frame, TrackID) is unique
            xs, ys  = _row_to_arrays(row)

            # Skeleton edges between detected pairs.
            for a, b in SKELETON_EDGES:
                if (np.isfinite(xs[a]) and np.isfinite(xs[b])
                    and np.isfinite(ys[a]) and np.isfinite(ys[b])):
                    ax.plot([xs[a], xs[b]], [ys[a], ys[b]],
                            color=color, linewidth=1.4, alpha=0.9)

            # Body-point dots.
            ax.scatter(xs, ys, color=color, s=18, zorder=5,
                       edgecolors='black', linewidths=0.3)

            # ID tag next to the head (BP0).
            if np.isfinite(xs[0]) and np.isfinite(ys[0]):
                ax.text(xs[0] + 10, ys[0] - 10, f'#{tid_int}',
                        color=color, fontsize=7, fontweight='bold')

    n_tracks = int(fdf['TrackID'].nunique()) if fdf is not None and not fdf.empty else 0
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)                            # already inverted in caller
    ax.set_aspect('equal', adjustable='box')
    ax.set_title(f'Frame {frame_idx}   |   N tracks = {n_tracks}')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    ax.grid(alpha=0.2)


def render_stick_figure_video(sub, mp4_path, start, stop, xlim, ylim,
                              fps, cmap, dpi=DEFAULT_VIDEO_DPI,
                              fig_w_inch=DEFAULT_FIG_W_INCH,
                              fig_h_inch=DEFAULT_FIG_H_INCH,
                              event_info=None):
    """
    Render one stick-figure frame per (start..stop-1) using matplotlib, then
    encode the whole sequence into an MP4 via cv2.VideoWriter (mp4v codec).

    The cv2 import is local to this function so the rest of the pipeline
    runs even if OpenCV is missing.  No GPU calls, no ffmpeg.
    """
    try:
        import cv2
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError as e:
        print(f'  ERROR: cannot import cv2 / matplotlib Agg canvas ({e}); '
              f'skipping MP4.')
        return None

    # Pre-index the window by Frame so each iteration is an O(1) dict lookup.
    sub_g = {int(f): grp for f, grp in sub.groupby('Frame', sort=False)}

    # Fixed pixel dimensions for the whole clip.  matplotlib's Agg canvas
    # buffer will match (fig_w_inch * dpi, fig_h_inch * dpi).
    px_w = int(round(fig_w_inch * dpi))
    px_h = int(round(fig_h_inch * dpi))

    fig    = plt.figure(figsize=(fig_w_inch, fig_h_inch), facecolor='white',
                        dpi=dpi)
    canvas = FigureCanvasAgg(fig)

    # 'mp4v' is a CPU-only codec built into OpenCV; no ffmpeg dependency.
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(mp4_path, fourcc, float(fps), (px_w, px_h))
    if not writer.isOpened():
        plt.close(fig)
        raise RuntimeError(f'cv2.VideoWriter failed to open: {mp4_path}')

    n_written = 0
    try:
        total = stop - start
        # Progress tick every ~5% of the clip so the log is not too noisy.
        tick  = max(1, total // 20)
        for i in range(total):
            f = start + i
            # Reuse the same Figure by clearing it; this avoids the cost of
            # creating and tearing down a new Figure object per frame.
            fig.clf()
            ax = fig.add_subplot(111)
            _draw_frame_into_axes(ax, sub_g.get(int(f)), int(f),
                                  xlim, ylim, cmap)

            # Optional: this is a jump-event clip - draw a red ring around
            # the offending body point on the event frame, and a persistent
            # banner across all frames so the viewer keeps the context.
            if event_info is not None:
                fdf_here = sub_g.get(int(f))
                if (f == event_info['frame']
                    and fdf_here is not None and not fdf_here.empty):
                    bp = int(event_info['bodypoint'])
                    row = fdf_here[fdf_here['TrackID'] ==
                                   int(event_info['track_id'])]
                    if not row.empty:
                        ex = float(row.iloc[0][f'X{bp}'])
                        ey = float(row.iloc[0][f'Y{bp}'])
                        if np.isfinite(ex) and np.isfinite(ey):
                            ax.scatter([ex], [ey], s=240, marker='o',
                                       facecolors='none', edgecolors='red',
                                       linewidths=2.5, zorder=10)
                fig.suptitle(
                    f'IMPOSSIBLE JUMP   track #{int(event_info["track_id"])}   '
                    f'BP{int(event_info["bodypoint"])}   '
                    f'disp={float(event_info["displacement"]):.1f} px   '
                    f'@ frame {int(event_info["frame"])}',
                    fontsize=10, color='red', y=0.995)
            fig.tight_layout()

            # Render matplotlib -> RGBA numpy buffer (no disk I/O).
            canvas.draw()
            buf = np.asarray(canvas.buffer_rgba())     # (H, W, 4) uint8 RGBA
            rgb = buf[:, :, :3]                        # drop alpha

            # matplotlib RGB -> OpenCV BGR.
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # Guard against any DPI / tight_layout rounding mismatch.
            if bgr.shape[1] != px_w or bgr.shape[0] != px_h:
                bgr = cv2.resize(bgr, (px_w, px_h),
                                 interpolation=cv2.INTER_AREA)

            writer.write(bgr)
            n_written += 1
            if (i + 1) % tick == 0 or i == total - 1:
                print(f'    encoded {i+1:>6,}/{total:,} frames '
                      f'({100.0*(i+1)/total:5.1f}%)')
    finally:
        writer.release()
        plt.close(fig)

    return {
        'mp4_path':       mp4_path,
        'frames_written': int(n_written),
        'fps':            float(fps),
        'width_px':       int(px_w),
        'height_px':      int(px_h),
        'dpi':            int(dpi),
    }


def draw_trajectory_overlay(sub, out_path, xlim, ylim, cmap, start, stop):
    """Overlay every track's head (BP0) trajectory across the window."""
    fig, ax = plt.subplots(figsize=(14, 10), facecolor='white')
    ax.set_facecolor('white')

    n_tracks_drawn = 0
    for tid, tdf in sub.groupby('TrackID'):
        tid_int = int(tid)
        color   = cmap(tid_int % 20)
        tdf_s   = tdf.sort_values('Frame')
        x = tdf_s['X0'].to_numpy(dtype=np.float64)
        y = tdf_s['Y0'].to_numpy(dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 2:
            continue
        ax.plot(x[ok], y[ok], color=color, linewidth=0.7, alpha=0.7)
        # Start marker (small filled dot)
        ax.scatter([x[ok][0]], [y[ok][0]], color=color, s=10,
                   edgecolors='black', linewidths=0.3, zorder=5)
        n_tracks_drawn += 1

    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect('equal', adjustable='box')
    ax.set_title(f'Head (BP0) trajectories  '
                 f'frames {start}-{stop-1}   |   {n_tracks_drawn} tracks')
    ax.set_xlabel('X (pixels)'); ax.set_ylabel('Y (pixels)')
    ax.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_stick_figure_outputs(pkl_path, out_dir, target_chunk_id,
                                clip_frames, fps, seed, video_dpi):
    """
    From one chunk pickle, pick a reproducible random continuous window of
    `clip_frames` frames, then save:
        - overlay_chunk{NNN}_stickfigure.mp4  (full stick-figure animation)
        - Trajectory_overlay_chunk{NNN}.png   (head trails across the window)
    All on a blank white matplotlib canvas; no input video is touched.
    """
    df = pd.read_pickle(pkl_path)
    if df is None or df.empty:
        print(f'  WARNING: {pkl_path} is empty; skipping stick-figure outputs.')
        return None

    f_min = int(df['Frame'].min())
    f_max = int(df['Frame'].max())
    available = f_max - f_min + 1

    if available < clip_frames:
        # Use whatever is available, clamped to the chunk's range.
        start = f_min
        clip_frames = available
        print(f'  NOTE: chunk has only {available} frames; clipping window.')
    else:
        rng   = random.Random(seed)
        start = rng.randint(f_min, f_max - clip_frames + 1)
    stop = start + clip_frames

    # Pull the per-window slice once - much smaller than the full chunk.
    sub = df[(df['Frame'] >= start) & (df['Frame'] < stop)].copy()
    if sub.empty:
        print('  WARNING: window contains no rows; skipping stick-figure outputs.')
        return None
    # Free the rest of the chunk DataFrame.
    del df

    xlim, ylim = _compute_canvas_extent(sub)
    cmap       = plt.get_cmap('tab20')

    # ---- trajectory overlay (cheap; do this first) ----
    traj_path = os.path.join(out_dir, f'Trajectory_overlay_chunk'
                                       f'{target_chunk_id:03d}.png')
    draw_trajectory_overlay(sub, traj_path, xlim, ylim, cmap, start, stop)

    # ---- stick-figure MP4 (expensive: 8400 matplotlib frames) ----
    mp4_path = os.path.join(out_dir, f'overlay_chunk{target_chunk_id:03d}_'
                                      f'stickfigure.mp4')
    print(f'  rendering {clip_frames:,}-frame stick-figure MP4 -> {mp4_path}')
    print(f'  (this is the slow step; expect ~50-150 ms per frame on CPU)')
    video_info = render_stick_figure_video(
        sub, mp4_path, start, stop, xlim, ylim,
        fps=fps, cmap=cmap, dpi=video_dpi,
    )

    return {
        'pkl_path':            pkl_path,
        'chunk_id':            int(target_chunk_id),
        'start_frame':         int(start),
        'stop_frame':          int(stop),
        'clip_frames':         int(clip_frames),
        'trajectory_overlay':  traj_path,
        'video':               video_info,
        'canvas_xlim':         [float(xlim[0]), float(xlim[1])],
        'canvas_ylim':         [float(ylim[0]), float(ylim[1])],
    }


# ---------------------------------------------------------------------------
# IMPOSSIBLE-JUMP CLIPS
# ---------------------------------------------------------------------------

def render_jump_clips(merged_dir, summaries, out_dir, jump_window, fps,
                      video_dpi):
    """
    For every chunk's top impossible-jump events, render a short stick-figure
    MP4 centered on the offending frame.  Each clip:
        - spans [event_frame - jump_window, event_frame + jump_window]
          (clipped to the chunk's frame range),
        - highlights the offending body point with a red ring at the event
          frame,
        - shows a persistent red banner with track / BP / displacement.

    Each chunk's pkl is loaded AT MOST ONCE (all of its events are rendered
    in a row before moving on), so we never hold more than one chunk in RAM.
    Returns the list of rendered-clip info dicts (also written into the JSON
    report by the caller).
    """
    clips_dir = os.path.join(out_dir, 'jump_clips')
    os.makedirs(clips_dir, exist_ok=True)

    # Collect events grouped by chunk_id, sorted descending by displacement.
    by_chunk = defaultdict(list)
    for s in summaries:
        for ev in s.get('top_jump_events', []):
            by_chunk[int(s['chunk_id'])].append(ev)

    if not any(by_chunk.values()):
        print('  no impossible-jump events found; nothing to render.')
        return []

    rendered = []
    cmap = plt.get_cmap('tab20')

    for cid in sorted(by_chunk.keys()):
        events = sorted(by_chunk[cid], key=lambda e: -e['displacement'])
        if not events:
            continue
        # Find the matching pkl for this chunk.
        candidates = [p for p in glob.glob(os.path.join(merged_dir, '*.pkl'))
                      if chunk_id_from_path(p) == cid]
        if not candidates:
            print(f'  warning: pkl missing for chunk {cid:03d}; '
                  f'skipping {len(events)} event(s).')
            continue
        pkl_path = candidates[0]
        print(f'  chunk {cid:03d}: loading pkl for {len(events)} jump clip(s)...')
        df = pd.read_pickle(pkl_path)
        if df is None or df.empty:
            del df
            continue
        chunk_f_min = int(df['Frame'].min())
        chunk_f_max = int(df['Frame'].max())

        for ev_idx, ev in enumerate(events):
            f_ev  = int(ev['frame'])
            start = max(chunk_f_min, f_ev - int(jump_window))
            stop  = min(chunk_f_max + 1, f_ev + int(jump_window) + 1)
            sub   = df[(df['Frame'] >= start) & (df['Frame'] < stop)].copy()
            if sub.empty:
                continue
            xlim, ylim = _compute_canvas_extent(sub)

            # File name encodes everything you'd want at a glance.
            disp_int = int(round(float(ev['displacement'])))
            name = (f'jump_chunk{cid:03d}_evt{ev_idx:02d}_'
                    f'frame{f_ev:08d}_track{int(ev["track_id"]):03d}_'
                    f'bp{int(ev["bodypoint"])}_disp{disp_int}px.mp4')
            mp4_path = os.path.join(clips_dir, name)
            print(f'    [{ev_idx+1}/{len(events)}] disp={ev["displacement"]:.1f}px '
                  f'frame={f_ev} track={int(ev["track_id"])} '
                  f'bp={int(ev["bodypoint"])} -> {name}')

            info = render_stick_figure_video(
                sub, mp4_path, start, stop, xlim, ylim,
                fps=fps, cmap=cmap, dpi=video_dpi,
                event_info=ev,
            )
            if info is not None:
                info['event']      = ev
                info['chunk_id']   = int(cid)
                info['start_frame']= int(start)
                info['stop_frame'] = int(stop)
                rendered.append(info)
        # Free this chunk before moving to the next one.
        del df

    return rendered


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.seed is not None:
        np.random.seed(args.seed)

    pkls = list_pickles(args.merged_dir)
    if not pkls:
        raise RuntimeError(f'No merged_chunk*.pkl found in {args.merged_dir}')

    chunk_nf_hints = load_chunk_num_frames(args.merged_dir)

    # -------------------------------------------------------------------
    # Stream every pickle (one at a time) and accumulate metrics.
    # -------------------------------------------------------------------
    print(f'== Step 1/4 ==  Processing {len(pkls)} merged pickle(s)...')
    summaries = []
    sample_budget = VELOCITY_SAMPLE_CAP
    for p in pkls:
        cid = chunk_id_from_path(p)
        print(f'  chunk {cid:03d}: {os.path.basename(p)}')
        s = process_pickle(
            p, args.fps, args.vel_thresh, TIME_BIN_SEC,
            max_samples_remaining=max(0, sample_budget),
            chunk_num_frames_hint=chunk_nf_hints.get(cid),
            top_jump_events_per_chunk=int(args.jump_clips_per_chunk),
        )
        s['file']     = os.path.basename(p)
        s['chunk_id'] = cid
        summaries.append(s)
        sample_budget -= len(s['vel_samples'])

    # -------------------------------------------------------------------
    # Aggregate quantitative metrics.
    # -------------------------------------------------------------------
    total_FT          = sum(s['expected_FT'] for s in summaries)
    bp_present_total  = np.sum([s['bp_present'] for s in summaries], axis=0)
    bp_missing_pct    = (1.0 - bp_present_total / max(total_FT, 1)) * 100.0

    total_frames_all  = sum(s['num_frames'] for s in summaries)
    frames_with_data  = sum(s['frames_with_data'] for s in summaries)
    overall_empty_pct = (1.0 - frames_with_data / max(total_frames_all, 1)) * 100.0

    # Per-chunk average of (1 - present_frames / chunk_num_frames) over tracks.
    # TrackIDs are NOT globally unique across chunks, so we average within
    # chunks first and then take the cross-chunk mean.
    per_chunk_track_miss = []
    for s in summaries:
        if s['num_frames'] == 0 or not s['track_frames']:
            continue
        nf = s['num_frames']
        per_chunk_track_miss.append(
            float(np.mean([1.0 - c / nf for c in s['track_frames'].values()]) * 100.0)
        )
    avg_track_miss_pct = (float(np.mean(per_chunk_track_miss))
                          if per_chunk_track_miss else 0.0)

    total_disp = np.sum([s['total_disp'] for s in summaries], axis=0)
    impossible = np.sum([s['impossible'] for s in summaries], axis=0)
    impossible_pct = np.where(total_disp > 0,
                              100.0 * impossible / np.maximum(total_disp, 1),
                              0.0)

    # -------------------------------------------------------------------
    # JSON report.
    # -------------------------------------------------------------------
    report = {
        'inputs': {
            'merged_dir':             args.merged_dir,
            'target_chunk':           int(args.target_chunk),
            'fps':                    int(args.fps),
            'vel_thresh_px_frame':    float(args.vel_thresh),
            'clip_frames':            int(args.clip_frames),
            'video_dpi':              int(args.video_dpi),
            'jump_clips_per_chunk':   int(args.jump_clips_per_chunk),
            'jump_window':            int(args.jump_window),
            'time_bin_sec':           int(TIME_BIN_SEC),
        },
        'totals': {
            'n_chunks':             len(summaries),
            'total_frames':         int(total_frames_all),
            'frames_with_data':     int(frames_with_data),
            'pct_empty_frames':     float(overall_empty_pct),
            'total_FT_pairs':       int(total_FT),
        },
        'pct_missing_per_bodypoint': {
            f'BP{i}': float(bp_missing_pct[i]) for i in range(NUM_BODYPOINTS)
        },
        'avg_pct_missing_frames_per_track': float(avg_track_miss_pct),
        'velocity_flags': {
            f'BP{i}': {
                'n_displacements': int(total_disp[i]),
                'n_impossible':    int(impossible[i]),
                'pct_impossible':  float(impossible_pct[i]),
            } for i in range(NUM_BODYPOINTS)
        },
        'per_chunk': [{
            'file':             s['file'],
            'chunk_id':         s['chunk_id'],
            'num_frames':       s['num_frames'],
            'FT_pairs':         s['expected_FT'],
            'frames_with_data': s['frames_with_data'],
        } for s in summaries],
    }

    report_path = os.path.join(args.out_dir, 'sleap_quality_report.json')
    with open(report_path, 'w') as fh:
        json.dump(report, fh, indent=2)
    print(f'  report -> {report_path}')

    # -------------------------------------------------------------------
    # Quantitative plots.
    # -------------------------------------------------------------------
    print('== Step 2/4 ==  Rendering quantitative plots...')
    heatmap_path = os.path.join(args.out_dir, 'Missingness_heatmap.png')
    plot_missingness_heatmap(summaries, heatmap_path, TIME_BIN_SEC)
    print(f'  heatmap -> {heatmap_path}')

    pooled_vels = []
    for s in summaries:
        pooled_vels.extend(s['vel_samples'])
    if len(pooled_vels) > VELOCITY_SAMPLE_CAP:
        idx = np.random.choice(len(pooled_vels), VELOCITY_SAMPLE_CAP, replace=False)
        pooled_vels = [pooled_vels[i] for i in idx]
    hist_path = os.path.join(args.out_dir, 'Velocity_histogram.png')
    plot_velocity_histogram(pooled_vels, args.vel_thresh, hist_path)
    print(f'  velocity hist -> {hist_path}')

    # -------------------------------------------------------------------
    # Stick-figure visual verification (NO VIDEO REQUIRED).
    # -------------------------------------------------------------------
    print('== Step 3/4 ==  Rendering stick-figure visuals (matplotlib)...')
    target_pkls = [p for p in pkls if chunk_id_from_path(p) == args.target_chunk]
    if not target_pkls:
        print(f'  WARNING: no pickle matches --target_chunk={args.target_chunk}; '
              f'falling back to the first pickle.')
        target_pkls = [pkls[0]]
    vis_info = render_stick_figure_outputs(
        target_pkls[0], args.out_dir,
        target_chunk_id=chunk_id_from_path(target_pkls[0]),
        clip_frames=args.clip_frames,
        fps=args.fps,
        seed=args.seed,
        video_dpi=args.video_dpi,
    )
    if vis_info:
        report['stick_figure'] = vis_info
        with open(report_path, 'w') as fh:
            json.dump(report, fh, indent=2)
        print(f"  trajectory -> {vis_info['trajectory_overlay']}")
        if vis_info.get('video'):
            print(f"  video      -> {vis_info['video']['mp4_path']}  "
                  f"({vis_info['video']['frames_written']} frames @ "
                  f"{vis_info['video']['fps']} fps)")

    # -------------------------------------------------------------------
    # Impossible-jump video clips (one short MP4 per flagged event).
    # -------------------------------------------------------------------
    print('== Step 4/4 ==  Rendering impossible-jump clips...')
    if int(args.jump_clips_per_chunk) <= 0:
        print('  --jump_clips_per_chunk=0 -> skipping jump clip rendering.')
        jump_clip_infos = []
    else:
        jump_clip_infos = render_jump_clips(
            merged_dir=args.merged_dir,
            summaries=summaries,
            out_dir=args.out_dir,
            jump_window=int(args.jump_window),
            fps=args.fps,
            video_dpi=args.video_dpi,
        )
    if jump_clip_infos:
        report['jump_clips'] = jump_clip_infos
        with open(report_path, 'w') as fh:
            json.dump(report, fh, indent=2)
        print(f'  wrote {len(jump_clip_infos)} jump clip MP4(s)')

    # -------------------------------------------------------------------
    # Console summary.
    # -------------------------------------------------------------------
    print('\n================= SLEAP QUALITY SUMMARY =================')
    print(f'  chunks                     : {len(summaries)}')
    print(f'  total frames               : {total_frames_all:,}')
    print(f'  % empty (no-track) frames  : {overall_empty_pct:6.2f}%')
    print(f'  avg per-track missing      : {avg_track_miss_pct:6.2f}%')
    print('  body-part quality:')
    for i in range(NUM_BODYPOINTS):
        print(f'    BP{i}:  miss={bp_missing_pct[i]:6.2f}%   '
              f'impossible_jumps={int(impossible[i]):>10,d} '
              f'({impossible_pct[i]:.4f}%)')
    print(f'  outputs in                 : {args.out_dir}')
    print('=========================================================\n')


if __name__ == '__main__':
    main()
