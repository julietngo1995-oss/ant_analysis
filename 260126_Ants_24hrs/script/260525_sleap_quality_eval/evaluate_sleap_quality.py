"""
============================================================================
SLEAP TRACKING-QUALITY EVALUATION  (CPU-only, parquet-driven, time-windowed)
============================================================================

Reads the per-camera parquet pairs in --input_dir (long format: Frame,
TrackID, Bodypoint, X, Y), where each parquet's `Frame` is LOCAL and
restarts at 0 inside its own chunk.  The chunks are continuous when chained
together, so a contiguous GLOBAL frame index is built by accumulating each
chunk's num_frames metadata in chunk-id order.

Time-window selection
---------------------
We never load files unrelated to the requested analysis window.

    global_start_frame = round(start_hour * 3600 * fps)
    global_end_frame   = round(end_hour   * 3600 * fps)

    e.g. fps=28, start_hour=0.0, end_hour=1.0
         -> global frames [0, 100_800)

Only chunks whose [offset, offset + num_frames) overlaps that window are
opened.  Inside an overlapping chunk we keep only the rows whose
(local_frame + offset) lies in the window.

Outputs
-------
    <out_dir>/h{START}-h{END}/sleap_quality_report.json
    <out_dir>/h{START}-h{END}/Missingness_heatmap.png
    <out_dir>/h{START}-h{END}/Velocity_histogram.png
    <out_dir>/h{START}-h{END}/Trajectory_overlay.png
    <out_dir>/h{START}-h{END}/overlay_frames{S}-{E}_stickfigure.mp4
    <out_dir>/h{START}-h{END}/jump_clips/*.mp4

The output folder name encodes the analysis window (e.g. h00.00-h03.00).
The same start/end values are also stored in `analysis_window` in the JSON
report.

Memory policy
-------------
- Workers process ONE chunk at a time.  Peak RAM is ~ workers * chunk_size.
- The wide pivot of a chunk is built once and freed before the next chunk.
- The stick-figure MP4 writer reuses one matplotlib Figure across the full
  8400-frame clip.

CPU-only dependencies
---------------------
numpy, pandas, matplotlib (Agg), opencv-python (cv2.VideoWriter mp4v),
fastparquet (for parquet num_frames metadata).  No torch, no GPU calls,
no ffmpeg dependency.
"""

import os
import re
import glob
import json
import argparse
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

# Force Agg backend BEFORE importing pyplot so matplotlib never tries to
# open an X display / GPU context on the server.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
NUM_BODYPOINTS         = 10
WIDE_X_COLS            = [f'X{i}' for i in range(NUM_BODYPOINTS)]
WIDE_Y_COLS            = [f'Y{i}' for i in range(NUM_BODYPOINTS)]

DEFAULT_CLIP_FRAMES    = 8400              # 5 minutes at 28 fps
DEFAULT_VIDEO_DPI      = 100
DEFAULT_FIG_W_INCH     = 10.0
DEFAULT_FIG_H_INCH     = 7.5
TIME_BIN_SEC           = 60                # 1-min bins in the heatmap
VELOCITY_SAMPLE_CAP    = 2_000_000
DEFAULT_VEL_THRESH_PX  = 100.0             # bio-impossible at 28 fps

CHUNK_RE = re.compile(r'chunk(\d+)', re.IGNORECASE)

# Skeleton edges (pairs of body-point indices joined by a line).  Mirrors
# the topology used in the existing 260518 pipeline visualizations.
SKELETON_EDGES = [
    (3, 1),                       # body axis (rear -> thorax)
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

    # Inputs / output
    p.add_argument('--input_dir', required=True,
                   help='Directory holding *_left.parquet / *_right.parquet '
                        'chunk pairs.')
    p.add_argument('--out_dir',   required=True,
                   help='Root output dir.  A h{START}-h{END} subfolder is '
                        'created inside.')

    # Analysis time window (hours since recording start)
    p.add_argument('--start_hour', type=float, default=0.0,
                   help='Start of analysis window (hours).')
    p.add_argument('--end_hour',   type=float, default=24.0,
                   help='End   of analysis window (hours).')

    # Capture / analysis parameters
    p.add_argument('--fps',         type=int,   default=28)
    p.add_argument('--vel_thresh',  type=float, default=DEFAULT_VEL_THRESH_PX,
                   help='Per-frame displacement (px) above which a point is '
                        'flagged as biologically impossible.')
    p.add_argument('--clip_frames', type=int,   default=DEFAULT_CLIP_FRAMES,
                   help='Length of the random verification clip in frames '
                        '(8400 = 5 min @ 28 fps).')
    p.add_argument('--video_dpi',   type=int,   default=DEFAULT_VIDEO_DPI,
                   help='DPI for the rasterized stick-figure MP4.')
    p.add_argument('--seed',        type=int,   default=0)

    # Impossible-jump clip parameters
    p.add_argument('--jump_clips_per_chunk', type=int, default=5,
                   help='Top-K impossible-jump events per chunk to export '
                        'as short MP4 clips (0 disables).')
    p.add_argument('--jump_window', type=int, default=60,
                   help='Half-window (frames) around each jump event.')

    # Parallelism
    p.add_argument('--workers', type=int, default=1,
                   help='Number of worker PROCESSES used for per-chunk '
                        'metric computation.  Each worker holds at most one '
                        'chunk in memory at a time.  Set 1 for serial.')

    return p.parse_args()


# ---------------------------------------------------------------------------
# FILE DISCOVERY + GLOBAL FRAME INDEX
# ---------------------------------------------------------------------------
def find_chunk_pairs(input_dir):
    """Return {chunk_id: (left_path, right_path)} for every matched pair."""
    pairs = {}
    for left in sorted(glob.glob(os.path.join(input_dir, '*_left.parquet'))):
        m = CHUNK_RE.search(os.path.basename(left))
        if not m:
            continue
        cid   = int(m.group(1))
        right = left.replace('_left.parquet', '_right.parquet')
        if not os.path.exists(right):
            print(f'  WARNING: right file missing for chunk {cid:03d}; skipped.')
            continue
        pairs[cid] = (left, right)
    return pairs


def get_num_frames(parquet_path):
    """
    Read `num_frames` from the parquet's key/value metadata.
    Falls back to max(Frame)+1 when the key is missing.
    Uses fastparquet so pyarrow is not required.
    """
    try:
        from fastparquet import ParquetFile
        pf = ParquetFile(parquet_path)
        kv = pf.key_value_metadata or {}
        for k, v in kv.items():
            key = k.decode() if isinstance(k, bytes) else str(k)
            if key == 'num_frames':
                val = v.decode() if isinstance(v, bytes) else v
                return int(val)
    except Exception:
        pass
    df = pd.read_parquet(parquet_path, columns=['Frame'])
    if df.empty:
        return 0
    return int(df['Frame'].max()) + 1


def build_global_index(pairs):
    """
    Walk chunks in ascending chunk-id order and accumulate num_frames so
    each chunk gets a global frame offset.  Returns:
        offsets : {cid: global_offset}
        nframes : {cid: num_frames_in_chunk}
        total   : grand total of frames across all chunks
    """
    offsets, nframes, cum = {}, {}, 0
    for cid in sorted(pairs.keys()):
        left_path, _ = pairs[cid]
        nf = get_num_frames(left_path)
        offsets[cid] = cum
        nframes[cid] = int(nf)
        cum         += int(nf)
    return offsets, nframes, int(cum)


def time_window_to_global_frames(start_hour, end_hour, fps, total_global_frames):
    """hours -> global frame range, clipped to [0, total)."""
    a = max(0, int(round(start_hour * 3600.0 * fps)))
    b = min(total_global_frames, int(round(end_hour * 3600.0 * fps)))
    if b <= a:
        raise RuntimeError(f'Empty window: start_hour={start_hour}, '
                           f'end_hour={end_hour}')
    return a, b


def chunks_intersecting(offsets, nframes, win_start, win_stop):
    """List of chunk_ids whose [offset, offset+num_frames) overlaps the
    requested global frame window."""
    out = []
    for cid in sorted(offsets.keys()):
        a = offsets[cid]
        b = a + nframes[cid]
        if b > win_start and a < win_stop:
            out.append(cid)
    return out


# ---------------------------------------------------------------------------
# PER-CHUNK: LOAD + WINDOW-FILTER + LEFT/RIGHT MERGE + LONG->WIDE PIVOT
# ---------------------------------------------------------------------------
def load_chunk_wide(left_path, right_path, frame_offset, num_frames_in_chunk,
                    win_start, win_stop, num_bps=NUM_BODYPOINTS):
    """
    Load left/right parquets for ONE chunk, restrict rows to the LOCAL frames
    that fall in the requested GLOBAL window, merge left/right per
    (Frame, TrackID) by keeping the camera with the most visible body points
    (left wins on ties), apply the global frame offset, and pivot long ->
    wide (Frame, TrackID, X0..X9, Y0..Y9).

    Filtering on LOCAL frames is done at parquet-read time so we never even
    deserialize rows outside the window.
    """
    # Local frame range to keep within this chunk.
    local_lo = max(0,                       win_start - frame_offset)
    local_hi = min(num_frames_in_chunk - 1, win_stop  - 1 - frame_offset)
    if local_hi < local_lo:
        cols = ['Frame', 'TrackID'] + \
               [f'{a}{i}' for i in range(num_bps) for a in ('X', 'Y')]
        return pd.DataFrame(columns=cols)

    # fastparquet (the engine pandas ends up using here) supports row-group
    # level predicates via `filters=` — this lets us skip row groups whose
    # min/max Frame falls outside the window before any decoding.
    flt = [('Frame', '>=', local_lo), ('Frame', '<=', local_hi)]
    try:
        left  = pd.read_parquet(left_path,  filters=flt)
        right = pd.read_parquet(right_path, filters=flt)
    except Exception:
        # If the engine doesn't support predicate pushdown, fall back to a
        # plain read + post-filter.  Still memory-bounded by chunk size.
        left  = pd.read_parquet(left_path)
        right = pd.read_parquet(right_path)
    # Always apply the predicate ourselves in case the engine ignored it.
    if not left.empty:
        left  = left[(left['Frame']  >= local_lo) & (left['Frame']  <= local_hi)]
    if not right.empty:
        right = right[(right['Frame'] >= local_lo) & (right['Frame'] <= local_hi)]

    if left.empty and right.empty:
        cols = ['Frame', 'TrackID'] + \
               [f'{a}{i}' for i in range(num_bps) for a in ('X', 'Y')]
        return pd.DataFrame(columns=cols)

    # Tag source camera so we can break ties consistently (left wins).
    left  = left.copy();  left['_source']  = 0
    right = right.copy(); right['_source'] = 1
    combined = pd.concat([left, right], ignore_index=True)

    # Per-(Frame, TrackID, source) visible-bp count.
    bp_count = (combined.groupby(['Frame', 'TrackID', '_source']).size()
                        .reset_index(name='_bp_count'))
    # Winner per (F, T) = highest _bp_count, ties broken to lower _source.
    bp_count = bp_count.sort_values(
        ['Frame', 'TrackID', '_bp_count', '_source'],
        ascending=[True, True, False, True])
    winners = bp_count.drop_duplicates(['Frame', 'TrackID'], keep='first')

    merged = combined.merge(
        winners[['Frame', 'TrackID', '_source']],
        on=['Frame', 'TrackID', '_source'], how='inner'
    ).drop(columns=['_source'])

    # local Frame -> global Frame.
    merged['Frame'] = merged['Frame'] + frame_offset

    # Long -> wide pivot.
    wide = merged.pivot_table(
        index=['Frame', 'TrackID'],
        columns='Bodypoint',
        values=['X', 'Y'],
        aggfunc='first')
    wide.columns = [f'{axis}{int(bp)}' for axis, bp in wide.columns]
    # Make sure every X{i}/Y{i} column exists even when this chunk has no
    # detections for some BP.
    for i in range(num_bps):
        for axis in ('X', 'Y'):
            col = f'{axis}{i}'
            if col not in wide.columns:
                wide[col] = np.nan
    wide = wide.reset_index()
    coord_cols = [f'{a}{i}' for i in range(num_bps) for a in ('X', 'Y')]
    wide = wide[['Frame', 'TrackID'] + coord_cols]
    wide['Frame']   = wide['Frame'].astype(np.int64)
    wide['TrackID'] = wide['TrackID'].astype(np.int64)
    return wide


# ---------------------------------------------------------------------------
# PER-CHUNK METRIC COMPUTATION  (executed in worker processes)
# ---------------------------------------------------------------------------
def process_chunk_task(task):
    """
    Worker entry point: load one chunk, restrict to window, compute metrics.
    Returns a JSON-serializable summary dict consumed by the main process.
    """
    cid          = task['chunk_id']
    left_path    = task['left_path']
    right_path   = task['right_path']
    frame_offset = task['frame_offset']
    num_frames   = task['num_frames']
    win_start    = task['win_start']
    win_stop     = task['win_stop']
    fps          = task['fps']
    vel_thresh   = task['vel_thresh']
    max_samples  = task['max_samples']
    top_k        = task['top_jump_events_per_chunk']
    time_bin_sec = task['time_bin_sec']

    # Load + filter + merge + pivot.
    wide = load_chunk_wide(left_path, right_path,
                           frame_offset=frame_offset,
                           num_frames_in_chunk=num_frames,
                           win_start=win_start, win_stop=win_stop)
    # Frames this chunk contributes to the analysis window.
    contributed = max(0, min(frame_offset + num_frames, win_stop)
                          - max(frame_offset, win_start))
    if wide.empty or contributed == 0:
        return _empty_summary(cid, left_path, right_path, frame_offset)

    # Frame extent of the data we kept.
    f_min = int(wide['Frame'].min())
    f_max = int(wide['Frame'].max())

    # ---- per-bp presence counts (denominator = total (F,T) rows kept) ----
    bp_present = np.array(
        [int(wide[f'X{i}'].notna().sum()) for i in range(NUM_BODYPOINTS)],
        dtype=np.int64)
    expected_FT = int(len(wide))

    # ---- time-bin geometry (relative to the chunk's slice of the window) ---
    bin_frames = max(1, int(fps * time_bin_sec))
    n_bins     = max(1, int(np.ceil(contributed / bin_frames)))
    slice_lo   = max(frame_offset, win_start)
    rel        = (wide['Frame'].to_numpy() - slice_lo).astype(np.int64)
    bin_idx    = np.clip(rel // bin_frames, 0, n_bins - 1)

    bin_expected = np.bincount(bin_idx, minlength=n_bins)[:n_bins].astype(np.int64)
    bin_present  = np.zeros((n_bins, NUM_BODYPOINTS), dtype=np.int64)
    for i in range(NUM_BODYPOINTS):
        m = wide[f'X{i}'].notna().to_numpy()
        if m.any():
            bin_present[:, i] = np.bincount(bin_idx[m], minlength=n_bins)[:n_bins]

    frames_with_data = int(wide['Frame'].nunique())
    track_frames     = {int(k): int(v)
                        for k, v in wide.groupby('TrackID').size().to_dict().items()}

    # ---- velocity / jitter check ----
    # Consecutive-frame displacement per (TrackID, bodypoint).  Anything
    # > vel_thresh px/frame is flagged as biologically impossible.
    wide_sorted = wide.sort_values(['TrackID', 'Frame'])
    g           = wide_sorted.groupby('TrackID', sort=False)
    dF          = g['Frame'].diff().to_numpy()
    valid_F     = (dF == 1)             # only consecutive frames

    total_disp = np.zeros(NUM_BODYPOINTS, dtype=np.int64)
    impossible = np.zeros(NUM_BODYPOINTS, dtype=np.int64)
    vel_samples  = []
    jump_records = []                   # (displacement, row_idx, bp)
    sorted_frames = wide_sorted['Frame'].to_numpy()
    sorted_tracks = wide_sorted['TrackID'].to_numpy()

    for i in range(NUM_BODYPOINTS):
        dx = g[f'X{i}'].diff().to_numpy()
        dy = g[f'Y{i}'].diff().to_numpy()
        with np.errstate(invalid='ignore'):
            d  = np.sqrt(dx * dx + dy * dy)
            ok = valid_F & np.isfinite(d)
        if not ok.any():
            continue
        d_v = d[ok]
        total_disp[i] = int(d_v.size)
        impossible[i] = int((d_v > vel_thresh).sum())

        # Velocity-sample reservoir (bounded RAM regardless of N).
        remaining = max_samples - len(vel_samples)
        if remaining > 0:
            take = int(min(remaining, d_v.size))
            if take == d_v.size:
                vel_samples.extend(d_v.tolist())
            else:
                idx = np.random.choice(d_v.size, size=take, replace=False)
                vel_samples.extend(d_v[idx].tolist())

        # Capture K largest impossible-jump events per bodypoint.
        if top_k > 0:
            imp_mask = ok & (d > vel_thresh)
            if imp_mask.any():
                imp_idx = np.where(imp_mask)[0]
                if imp_idx.size > top_k:
                    top_take = np.argpartition(-d[imp_idx], top_k - 1)[:top_k]
                    imp_idx  = imp_idx[top_take]
                for ri in imp_idx:
                    jump_records.append((float(d[ri]), int(ri), int(i)))

    # Reduce to top-K per chunk (across all body points).
    jump_records.sort(key=lambda t: -t[0])
    jump_records = jump_records[:top_k] if top_k > 0 else []
    top_jump_events = [
        {'frame':        int(sorted_frames[ri]),
         'track_id':     int(sorted_tracks[ri]),
         'bodypoint':    int(bp),
         'displacement': float(disp)}
        for disp, ri, bp in jump_records
    ]

    return {
        'chunk_id':         int(cid),
        'file_left':        os.path.basename(left_path),
        'file_right':       os.path.basename(right_path),
        'frame_offset':     int(frame_offset),
        'num_frames':       int(contributed),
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


def _empty_summary(cid, left_path='', right_path='', frame_offset=0):
    return {
        'chunk_id': int(cid),
        'file_left':  os.path.basename(left_path)  if left_path  else '',
        'file_right': os.path.basename(right_path) if right_path else '',
        'frame_offset': int(frame_offset),
        'num_frames': 0, 'f_min': 0, 'f_max': -1,
        'expected_FT': 0,
        'bp_present':   [0] * NUM_BODYPOINTS,
        'bin_expected': [], 'bin_present': [],
        'frames_with_data': 0, 'track_frames': {},
        'total_disp': [0] * NUM_BODYPOINTS,
        'impossible': [0] * NUM_BODYPOINTS,
        'vel_samples': [], 'top_jump_events': [],
        'n_bins': 0, 'bin_frames': 0,
    }


# ---------------------------------------------------------------------------
# QUANTITATIVE PLOTS
# ---------------------------------------------------------------------------
def plot_missingness_heatmap(summaries, out_path, time_bin_sec):
    """Heatmap of missing fraction per body part across time bins."""
    exp_lst = [np.asarray(s['bin_expected'], dtype=np.int64)
               for s in summaries if s['n_bins'] > 0]
    pre_lst = [np.asarray(s['bin_present'],  dtype=np.int64)
               for s in summaries if s['n_bins'] > 0]
    if not exp_lst:
        print('  (no data for missingness heatmap)')
        return
    bin_expected = np.concatenate(exp_lst, axis=0)
    bin_present  = np.concatenate(pre_lst, axis=0)
    safe = np.maximum(bin_expected, 1)
    miss = 1.0 - (bin_present / safe[:, None])
    miss[bin_expected == 0] = np.nan

    fig_w = float(min(22.0, max(8.0, miss.shape[0] / 4.0)))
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
    """Pooled per-frame displacement histogram (log y) with threshold line."""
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
# STICK-FIGURE RENDERING
# ---------------------------------------------------------------------------
def _row_to_arrays(row):
    xs = np.asarray([row[c] for c in WIDE_X_COLS], dtype=np.float64)
    ys = np.asarray([row[c] for c in WIDE_Y_COLS], dtype=np.float64)
    return xs, ys


def _compute_canvas_extent(sub):
    """Auto-fit canvas to all finite coords in the window, with padding."""
    xs = sub[WIDE_X_COLS].to_numpy()
    ys = sub[WIDE_Y_COLS].to_numpy()
    if np.all(~np.isfinite(xs)) or np.all(~np.isfinite(ys)):
        return (0.0, 1.0), (1.0, 0.0)
    x_min, x_max = float(np.nanmin(xs)), float(np.nanmax(xs))
    y_min, y_max = float(np.nanmin(ys)), float(np.nanmax(ys))
    pad_x = (x_max - x_min) * 0.05 if x_max > x_min else 100.0
    pad_y = (y_max - y_min) * 0.05 if y_max > y_min else 100.0
    # Invert Y so canvas mimics image coords (origin top-left).
    return (x_min - pad_x, x_max + pad_x), (y_max + pad_y, y_min - pad_y)


def _draw_frame_into_axes(ax, fdf, frame_idx, xlim, ylim, cmap):
    ax.set_facecolor('white')
    if fdf is not None and not fdf.empty:
        for tid, tdf in fdf.groupby('TrackID'):
            tid_int = int(tid)
            color   = cmap(tid_int % 20)
            row     = tdf.iloc[0]
            xs, ys  = _row_to_arrays(row)
            # Skeleton.
            for a, b in SKELETON_EDGES:
                if (np.isfinite(xs[a]) and np.isfinite(xs[b])
                    and np.isfinite(ys[a]) and np.isfinite(ys[b])):
                    ax.plot([xs[a], xs[b]], [ys[a], ys[b]],
                            color=color, linewidth=1.4, alpha=0.9)
            # Body points.
            ax.scatter(xs, ys, color=color, s=18, zorder=5,
                       edgecolors='black', linewidths=0.3)
            # Track-ID label by the head.
            if np.isfinite(xs[0]) and np.isfinite(ys[0]):
                ax.text(xs[0] + 10, ys[0] - 10, f'#{tid_int}',
                        color=color, fontsize=7, fontweight='bold')
    n_tracks = (int(fdf['TrackID'].nunique())
                if fdf is not None and not fdf.empty else 0)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect('equal', adjustable='box')
    ax.set_title(f'Frame {frame_idx}   |   N tracks = {n_tracks}')
    ax.set_xlabel('X (pixels)'); ax.set_ylabel('Y (pixels)')
    ax.grid(alpha=0.2)


def render_stick_figure_video(sub, mp4_path, start, stop, xlim, ylim,
                              fps, cmap, dpi=DEFAULT_VIDEO_DPI,
                              fig_w_inch=DEFAULT_FIG_W_INCH,
                              fig_h_inch=DEFAULT_FIG_H_INCH,
                              event_info=None):
    """
    Render one stick-figure frame per (start..stop-1) using matplotlib and
    encode the sequence into an MP4 via cv2.VideoWriter (mp4v codec, CPU only).
    """
    try:
        import cv2
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError as e:
        print(f'  ERROR: cv2 / matplotlib Agg canvas missing ({e}); '
              f'skipping MP4.')
        return None

    # Pre-index by Frame so per-frame lookup is O(1).
    sub_g = {int(f): grp for f, grp in sub.groupby('Frame', sort=False)}
    px_w = int(round(fig_w_inch * dpi))
    px_h = int(round(fig_h_inch * dpi))

    fig    = plt.figure(figsize=(fig_w_inch, fig_h_inch),
                        facecolor='white', dpi=dpi)
    canvas = FigureCanvasAgg(fig)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')        # CPU-only MP4 codec
    writer = cv2.VideoWriter(mp4_path, fourcc, float(fps), (px_w, px_h))
    if not writer.isOpened():
        plt.close(fig)
        raise RuntimeError(f'cv2.VideoWriter failed to open: {mp4_path}')

    n_written = 0
    try:
        total = stop - start
        tick  = max(1, total // 20)
        for i in range(total):
            f = start + i

            # Reuse the same Figure across all frames -- about 5x faster
            # than allocating + tearing down a Figure per frame.
            fig.clf()
            ax = fig.add_subplot(111)
            _draw_frame_into_axes(ax, sub_g.get(int(f)), int(f),
                                  xlim, ylim, cmap)

            # Jump-event overlay (red ring on the event frame + banner).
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

            # Matplotlib -> RGBA numpy buffer -> OpenCV BGR -> MP4 frame.
            canvas.draw()
            buf = np.asarray(canvas.buffer_rgba())
            bgr = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
            if bgr.shape[1] != px_w or bgr.shape[0] != px_h:
                bgr = cv2.resize(bgr, (px_w, px_h),
                                 interpolation=cv2.INTER_AREA)
            writer.write(bgr)
            n_written += 1

            if (i + 1) % tick == 0 or i == total - 1:
                print(f'    encoded {i+1:>6,}/{total:,} '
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
    n_drawn = 0
    for tid, tdf in sub.groupby('TrackID'):
        color = cmap(int(tid) % 20)
        tdf_s = tdf.sort_values('Frame')
        x = tdf_s['X0'].to_numpy(dtype=np.float64)
        y = tdf_s['Y0'].to_numpy(dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 2:
            continue
        ax.plot(x[ok], y[ok], color=color, linewidth=0.7, alpha=0.7)
        ax.scatter([x[ok][0]], [y[ok][0]], color=color, s=10,
                   edgecolors='black', linewidths=0.3, zorder=5)
        n_drawn += 1
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect('equal', adjustable='box')
    ax.set_title(f'Head (BP0) trajectories  '
                 f'frames {start}-{stop-1}   |   {n_drawn} tracks')
    ax.set_xlabel('X (pixels)'); ax.set_ylabel('Y (pixels)')
    ax.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# RANDOM 5-MIN CLIP WINDOW + LOADER FOR ITS CHUNKS
# ---------------------------------------------------------------------------
def pick_random_clip_window(win_start, win_stop, clip_frames, seed):
    available = win_stop - win_start
    if available <= 0:
        return None, 0
    if available <= clip_frames:
        return int(win_start), int(available)
    rng   = random.Random(seed)
    start = rng.randint(int(win_start), int(win_stop - clip_frames))
    return int(start), int(clip_frames)


def load_wide_for_global_range(pairs, offsets, nframes,
                               clip_start, clip_stop):
    """
    Load + merge + pivot ONLY the chunks intersecting [clip_start, clip_stop),
    one at a time, returning the concatenated wide-format slice for that
    range.  Used as the backing data for the stick-figure MP4.
    """
    parts = []
    for cid in chunks_intersecting(offsets, nframes, clip_start, clip_stop):
        left_path, right_path = pairs[cid]
        wide = load_chunk_wide(left_path, right_path,
                               frame_offset=offsets[cid],
                               num_frames_in_chunk=nframes[cid],
                               win_start=clip_start, win_stop=clip_stop)
        if not wide.empty:
            parts.append(wide)
        del wide
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# IMPOSSIBLE-JUMP CLIPS
# ---------------------------------------------------------------------------
def render_jump_clips(pairs, offsets, nframes, summaries, out_dir,
                      jump_window, fps, video_dpi, win_start, win_stop):
    """
    For every chunk's top impossible-jump events, render a short stick-figure
    MP4 centered on the offending frame.  Each chunk is loaded AT MOST ONCE.
    """
    clips_dir = os.path.join(out_dir, 'jump_clips')
    os.makedirs(clips_dir, exist_ok=True)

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
        if not events or cid not in pairs:
            continue
        left_path, right_path = pairs[cid]
        print(f'  chunk {cid:03d}: loading parquets for {len(events)} '
              f'jump clip(s)...')
        # Load the entire chunk's window-restricted wide slice once.
        wide = load_chunk_wide(left_path, right_path,
                               frame_offset=offsets[cid],
                               num_frames_in_chunk=nframes[cid],
                               win_start=win_start, win_stop=win_stop)
        if wide.empty:
            del wide
            continue
        chunk_f_min = int(wide['Frame'].min())
        chunk_f_max = int(wide['Frame'].max())

        for ev_idx, ev in enumerate(events):
            f_ev  = int(ev['frame'])
            start = max(chunk_f_min, f_ev - int(jump_window))
            stop  = min(chunk_f_max + 1, f_ev + int(jump_window) + 1)
            sub   = wide[(wide['Frame'] >= start) & (wide['Frame'] < stop)].copy()
            if sub.empty:
                continue
            xlim, ylim = _compute_canvas_extent(sub)
            disp_int = int(round(float(ev['displacement'])))
            name = (f'jump_chunk{cid:03d}_evt{ev_idx:02d}_'
                    f'frame{f_ev:08d}_track{int(ev["track_id"]):03d}_'
                    f'bp{int(ev["bodypoint"])}_disp{disp_int}px.mp4')
            mp4_path = os.path.join(clips_dir, name)
            print(f'    [{ev_idx+1}/{len(events)}] '
                  f'disp={ev["displacement"]:.1f}px frame={f_ev} '
                  f'track={int(ev["track_id"])} bp={int(ev["bodypoint"])} '
                  f'-> {name}')
            info = render_stick_figure_video(
                sub, mp4_path, start, stop, xlim, ylim,
                fps=fps, cmap=cmap, dpi=video_dpi,
                event_info=ev)
            if info is not None:
                info['event']       = ev
                info['chunk_id']    = int(cid)
                info['start_frame'] = int(start)
                info['stop_frame']  = int(stop)
                rendered.append(info)
        del wide
    return rendered


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)

    # ---- 0. Output dir tagged with the analysis window -------------------
    window_tag = f'h{args.start_hour:05.2f}-h{args.end_hour:05.2f}'
    out_dir    = os.path.join(args.out_dir, window_tag)
    os.makedirs(out_dir, exist_ok=True)
    print(f'== output dir == {out_dir}')

    # ---- 1. Discover chunks + build the GLOBAL frame index --------------
    pairs = find_chunk_pairs(args.input_dir)
    if not pairs:
        raise RuntimeError(f'No *_left.parquet/_right.parquet pairs in '
                           f'{args.input_dir}')
    print(f'Found {len(pairs)} chunk pairs in {args.input_dir}')

    print('Building global frame index from parquet num_frames metadata...')
    offsets, nframes, total_global = build_global_index(pairs)
    print(f'  total global frames: {total_global:,}  '
          f'(~{total_global / args.fps / 3600.0:.2f} h @ {args.fps} fps)')

    # ---- 2. Convert hours -> global frame range -------------------------
    win_start, win_stop = time_window_to_global_frames(
        args.start_hour, args.end_hour, args.fps, total_global)
    print(f'Analysis window: frames [{win_start:,}, {win_stop:,})  '
          f'-> {(win_stop - win_start) / args.fps / 3600.0:.2f} h')

    active_chunks = chunks_intersecting(offsets, nframes, win_start, win_stop)
    print(f'Chunks intersecting the window: {len(active_chunks)} '
          f'(ids: {active_chunks[:5]}{"..." if len(active_chunks) > 5 else ""})')

    # ---- 3. Per-chunk metric computation (parallel; 1 chunk per worker) -
    print(f'== Step 1/4 ==  Per-chunk metrics  (workers={args.workers})...')
    # Spread the velocity sample budget across chunks so high-density chunks
    # can't monopolize the pooled histogram.
    per_chunk_budget = max(1, VELOCITY_SAMPLE_CAP // max(1, len(active_chunks)))

    tasks = [
        {'chunk_id':                  cid,
         'left_path':                 pairs[cid][0],
         'right_path':                pairs[cid][1],
         'frame_offset':              offsets[cid],
         'num_frames':                nframes[cid],
         'win_start':                 win_start,
         'win_stop':                  win_stop,
         'fps':                       args.fps,
         'vel_thresh':                args.vel_thresh,
         'max_samples':               per_chunk_budget,
         'top_jump_events_per_chunk': int(args.jump_clips_per_chunk),
         'time_bin_sec':              TIME_BIN_SEC}
        for cid in active_chunks
    ]

    summaries = []
    if args.workers <= 1:
        for t in tasks:
            print(f'  chunk {t["chunk_id"]:03d}: '
                  f'{os.path.basename(t["left_path"])} + '
                  f'{os.path.basename(t["right_path"])}')
            summaries.append(process_chunk_task(t))
    else:
        # ProcessPoolExecutor: every worker is a fresh process; each handles
        # one task at a time -> peak RAM ~= workers * chunk_size.
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futures = {ex.submit(process_chunk_task, t): t for t in tasks}
            for fut in as_completed(futures):
                t = futures[fut]
                try:
                    s = fut.result()
                except Exception as e:
                    print(f'  chunk {t["chunk_id"]:03d} FAILED: {e}')
                    s = _empty_summary(t['chunk_id'])
                print(f'  chunk {t["chunk_id"]:03d}: '
                      f'{s["expected_FT"]:,} (F,T) rows, '
                      f'frames_with_data={s["frames_with_data"]:,}')
                summaries.append(s)
        # Restore chunk-id order so heatmap concatenation is monotonic.
        summaries.sort(key=lambda s: int(s['chunk_id']))

    # ---- 4. Aggregate metrics across chunks ------------------------------
    total_FT          = sum(s['expected_FT'] for s in summaries)
    bp_present_total  = (np.sum([s['bp_present'] for s in summaries], axis=0)
                         if summaries else np.zeros(NUM_BODYPOINTS, dtype=np.int64))
    bp_missing_pct    = (1.0 - bp_present_total / max(total_FT, 1)) * 100.0

    total_frames_all  = sum(s['num_frames'] for s in summaries)
    frames_with_data  = sum(s['frames_with_data'] for s in summaries)
    overall_empty_pct = (1.0 - frames_with_data / max(total_frames_all, 1)) * 100.0

    # Average per-track missing-frame rate -- computed within each chunk
    # first because TrackIDs are not globally unique across chunks.
    per_chunk_track_miss = []
    for s in summaries:
        if s['num_frames'] == 0 or not s['track_frames']:
            continue
        nf = s['num_frames']
        per_chunk_track_miss.append(
            float(np.mean([1.0 - c / nf for c in s['track_frames'].values()]) * 100.0))
    avg_track_miss_pct = (float(np.mean(per_chunk_track_miss))
                          if per_chunk_track_miss else 0.0)

    total_disp = (np.sum([s['total_disp'] for s in summaries], axis=0)
                  if summaries else np.zeros(NUM_BODYPOINTS, dtype=np.int64))
    impossible = (np.sum([s['impossible'] for s in summaries], axis=0)
                  if summaries else np.zeros(NUM_BODYPOINTS, dtype=np.int64))
    impossible_pct = np.where(total_disp > 0,
                              100.0 * impossible / np.maximum(total_disp, 1),
                              0.0)

    # ---- 5. JSON report --------------------------------------------------
    report = {
        'inputs': {
            'input_dir':            args.input_dir,
            'out_dir':              out_dir,
            'fps':                  int(args.fps),
            'vel_thresh_px_frame':  float(args.vel_thresh),
            'clip_frames':          int(args.clip_frames),
            'video_dpi':            int(args.video_dpi),
            'jump_clips_per_chunk': int(args.jump_clips_per_chunk),
            'jump_window':          int(args.jump_window),
            'time_bin_sec':         int(TIME_BIN_SEC),
            'workers':              int(args.workers),
            'seed':                 int(args.seed) if args.seed is not None else None,
        },
        'analysis_window': {
            'start_hour':       float(args.start_hour),
            'end_hour':         float(args.end_hour),
            'start_frame':      int(win_start),
            'stop_frame':       int(win_stop),
            'duration_hours':   float((win_stop - win_start) / (args.fps * 3600.0)),
            'total_global_frames_recording': int(total_global),
        },
        'totals': {
            'n_chunks':         len(summaries),
            'total_frames':     int(total_frames_all),
            'frames_with_data': int(frames_with_data),
            'pct_empty_frames': float(overall_empty_pct),
            'total_FT_pairs':   int(total_FT),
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
            'file_left':        s['file_left'],
            'file_right':       s['file_right'],
            'chunk_id':         s['chunk_id'],
            'frame_offset':     s['frame_offset'],
            'num_frames':       s['num_frames'],
            'FT_pairs':         s['expected_FT'],
            'frames_with_data': s['frames_with_data'],
        } for s in summaries],
    }
    report_path = os.path.join(out_dir, 'sleap_quality_report.json')
    with open(report_path, 'w') as fh:
        json.dump(report, fh, indent=2)
    print(f'  report -> {report_path}')

    # ---- 6. Quantitative plots ------------------------------------------
    print('== Step 2/4 ==  Quantitative plots...')
    heatmap_path = os.path.join(out_dir, 'Missingness_heatmap.png')
    plot_missingness_heatmap(summaries, heatmap_path, TIME_BIN_SEC)
    print(f'  heatmap -> {heatmap_path}')

    # Pool velocity samples + cap.
    pooled_vels = []
    for s in summaries:
        pooled_vels.extend(s['vel_samples'])
    if len(pooled_vels) > VELOCITY_SAMPLE_CAP:
        idx = np.random.choice(len(pooled_vels), VELOCITY_SAMPLE_CAP, replace=False)
        pooled_vels = [pooled_vels[i] for i in idx]
    hist_path = os.path.join(out_dir, 'Velocity_histogram.png')
    plot_velocity_histogram(pooled_vels, args.vel_thresh, hist_path)
    print(f'  velocity hist -> {hist_path}')

    # ---- 7. Stick-figure visual verification (random 5-min window) ------
    print('== Step 3/4 ==  Stick-figure visualization...')
    clip_start, clip_len = pick_random_clip_window(
        win_start, win_stop, int(args.clip_frames), args.seed)
    if clip_start is None or clip_len <= 0:
        print('  WARNING: analysis window too small for any clip; skipping.')
    else:
        clip_stop = clip_start + clip_len
        cc = chunks_intersecting(offsets, nframes, clip_start, clip_stop)
        print(f'  random clip: frames [{clip_start:,}, {clip_stop:,})  '
              f'spans chunks {cc}')
        sub = load_wide_for_global_range(pairs, offsets, nframes,
                                         clip_start, clip_stop)
        if sub is None or sub.empty:
            print('  WARNING: random clip is empty; skipping stick-figure.')
            vis_info = None
        else:
            xlim, ylim = _compute_canvas_extent(sub)
            cmap = plt.get_cmap('tab20')

            traj_path = os.path.join(out_dir, 'Trajectory_overlay.png')
            draw_trajectory_overlay(sub, traj_path, xlim, ylim, cmap,
                                    clip_start, clip_stop)
            mp4_path = os.path.join(
                out_dir,
                f'overlay_frames{clip_start:08d}-{clip_stop:08d}_stickfigure.mp4')
            print(f'  rendering {clip_len:,}-frame stick-figure MP4 '
                  f'-> {mp4_path}')
            video_info = render_stick_figure_video(
                sub, mp4_path, clip_start, clip_stop, xlim, ylim,
                fps=args.fps, cmap=cmap, dpi=args.video_dpi)
            vis_info = {
                'clip_start_frame':   int(clip_start),
                'clip_stop_frame':    int(clip_stop),
                'clip_frames':        int(clip_len),
                'trajectory_overlay': traj_path,
                'video':              video_info,
                'canvas_xlim':        [float(xlim[0]), float(xlim[1])],
                'canvas_ylim':        [float(ylim[0]), float(ylim[1])],
            }
            print(f'  trajectory -> {traj_path}')
            if video_info:
                print(f"  video      -> {video_info['mp4_path']}  "
                      f"({video_info['frames_written']} frames @ "
                      f"{video_info['fps']} fps)")
        if vis_info:
            report['stick_figure'] = vis_info
            with open(report_path, 'w') as fh:
                json.dump(report, fh, indent=2)

    # ---- 8. Impossible-jump clips ---------------------------------------
    print('== Step 4/4 ==  Impossible-jump clips...')
    if int(args.jump_clips_per_chunk) <= 0:
        print('  --jump_clips_per_chunk=0 -> skipping.')
        jump_clip_infos = []
    else:
        jump_clip_infos = render_jump_clips(
            pairs=pairs, offsets=offsets, nframes=nframes,
            summaries=summaries, out_dir=out_dir,
            jump_window=int(args.jump_window),
            fps=args.fps, video_dpi=args.video_dpi,
            win_start=win_start, win_stop=win_stop)
    if jump_clip_infos:
        report['jump_clips'] = jump_clip_infos
        with open(report_path, 'w') as fh:
            json.dump(report, fh, indent=2)
        print(f'  wrote {len(jump_clip_infos)} jump clip MP4(s)')

    # ---- 9. Console summary ---------------------------------------------
    print('\n================= SLEAP QUALITY SUMMARY =================')
    print(f'  analysis window            : '
          f'h{args.start_hour:.2f} - h{args.end_hour:.2f}  '
          f'(frames [{win_start:,}, {win_stop:,}))')
    print(f'  chunks                     : {len(summaries)}')
    print(f'  total frames in window     : {total_frames_all:,}')
    print(f'  % empty (no-track) frames  : {overall_empty_pct:6.2f}%')
    print(f'  avg per-track missing      : {avg_track_miss_pct:6.2f}%')
    print('  body-part quality:')
    for i in range(NUM_BODYPOINTS):
        print(f'    BP{i}:  miss={bp_missing_pct[i]:6.2f}%   '
              f'impossible_jumps={int(impossible[i]):>10,d} '
              f'({impossible_pct[i]:.4f}%)')
    print(f'  outputs in                 : {out_dir}')
    print('=========================================================\n')


if __name__ == '__main__':
    main()
