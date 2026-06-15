"""
Step 3 - VISUALIZE THE STATISTICAL SUMMARY.

Reads outputs of step 02 and emits plots.
"""
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor

NUM_BPS = 10
SEGMENTS = [('4', '5'), ('5', '6'), ('7', '8'), ('8', '9')]
ANGLES   = ['Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg']
ANGVELS  = [a.replace('Angle_', 'AngVel_') for a in ANGLES]
JOINT_PAIRS = [
    ('Dist_5_6', 'Angle_InL_deg'),
    ('Dist_4_5', 'Angle_OutL_deg'),
    ('Dist_8_9', 'Angle_InR_deg'),
    ('Dist_7_8', 'Angle_OutR_deg'),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stats_dir', required=True, help='Output dir of step 02')
    p.add_argument('--out_dir',   required=True)
    p.add_argument('--workers',   type=int, default=os.cpu_count())
    return p.parse_args()


def setup_mpl():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 9,
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def plot_missing(stats_csv, out_dir):
    df = pd.read_csv(stats_csv)
    bps = list(range(NUM_BPS))

    per_track = [df[f'Pct_Missing_BP{i}'].dropna().to_numpy() for i in bps]
    mean_pct = [v.mean() if v.size else np.nan for v in per_track]
    med_pct  = [np.median(v) if v.size else np.nan for v in per_track]
    total = df['Total_Frames'].sum()
    over_pct = [100.0 * df[f'Missing_BP{i}'].sum() / total for i in bps]

    # --- (A) summary bars (kept for the at-a-glance view) ---
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(NUM_BPS); w = 0.27
    ax.bar(x - w, mean_pct, w, label='Mean per track',   color='steelblue')
    ax.bar(x,     med_pct,  w, label='Median per track', color='slategray')
    ax.bar(x + w, over_pct, w, label='Overall (frames)', color='tomato')
    ax.set_xticks(x); ax.set_xticklabels([f'BP{i}' for i in bps])
    ax.set_ylabel('% missing'); ax.set_title('Body-point missing rate (all tracks)')
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'Missing_BPs.png')); plt.close(fig)

    # --- (B) per-track spread: jittered dot strip + mean/median markers ---
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, vals in enumerate(per_track):
        if vals.size == 0:
            continue
        xj = i + rng.uniform(-0.18, 0.18, size=vals.size)
        ax.scatter(xj, vals, s=6, alpha=0.25, color='steelblue',
                   edgecolor='none', rasterized=True)
        # Mean & median markers, with overall (frame-weighted) as a 3rd marker.
        ax.hlines(mean_pct[i], i - 0.32, i + 0.32, colors='black',
                  linewidth=2.0, label='Mean per track' if i == 0 else None)
        ax.hlines(med_pct[i], i - 0.32, i + 0.32, colors='tomato',
                  linewidth=2.0, label='Median per track' if i == 0 else None)
        ax.plot(i, over_pct[i], marker='D', color='darkorange',
                markersize=6, markeredgecolor='black',
                label='Overall (frames)' if i == 0 else None)

    ax.set_xticks(np.arange(NUM_BPS))
    ax.set_xticklabels([f'BP{i}' for i in bps])
    ax.set_ylabel('% missing per track')
    ax.set_title(f'Body-point missing rate per track (N={len(df)} tracks)')
    ax.set_ylim(bottom=-1)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.legend(fontsize=8, loc='upper left')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'Missing_BPs_spread.png'))
    plt.close(fig)

    # --- (C) tabular spread summary (mean/median/p25/p75/std/min/max) ---
    rows = []
    for i, vals in enumerate(per_track):
        rows.append({
            'BP': f'BP{i}',
            'n_tracks':   int(vals.size),
            'mean':       float(np.mean(vals))   if vals.size else np.nan,
            'median':     float(np.median(vals)) if vals.size else np.nan,
            'p25':        float(np.percentile(vals, 25)) if vals.size else np.nan,
            'p75':        float(np.percentile(vals, 75)) if vals.size else np.nan,
            'std':        float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan,
            'min':        float(np.min(vals))    if vals.size else np.nan,
            'max':        float(np.max(vals))    if vals.size else np.nan,
            'overall_frames_pct': over_pct[i],
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, 'Missing_BPs_spread.csv'), index=False)


def plot_hist(samples, col, p98, out_path, xlabel, range_=None):
    data = samples[col].dropna()
    if data.empty:
        return
    if range_ is None:
        lo = float(np.nanpercentile(data, 0.1))
        hi = float(np.nanpercentile(data, 99.5))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            lo, hi = float(np.nanmin(data)), float(np.nanmax(data))
        range_ = (lo, hi)

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.hist(data, bins=80, range=range_, color='steelblue',
            edgecolor='black', linewidth=0.3)
    if p98 is not None:
        ax.axvline(p98, color='red', linestyle='--', linewidth=1.1,
                   label=f'p98 = {p98:.2f}')
        ax.legend(fontsize=8)
    ax.set_xlabel(xlabel); ax.set_ylabel('Frequency'); ax.set_title(col)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_heatmap2d(samples, dist_col, ang_col, out_path):
    sub = samples[[dist_col, ang_col]].dropna()
    if sub.empty:
        return
    x_hi = float(np.nanpercentile(sub[dist_col], 99.5))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    h = ax.hist2d(sub[dist_col], sub[ang_col], bins=[60, 60],
                  range=[[0, x_hi if x_hi > 0 else 1.0], [0, 360]],
                  cmap='viridis', cmin=1)
    cb = fig.colorbar(h[3], ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('count')
    ax.set_xlabel(f'{dist_col} (px)'); ax.set_ylabel(f'{ang_col} (deg)')
    ax.set_title(f'{dist_col} vs {ang_col}')
    plt.tight_layout(); fig.savefig(out_path); plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    setup_mpl()

    stats_csv = os.path.join(args.stats_dir, 'Track_Statistics_Summary.csv')
    thresh_path = os.path.join(args.stats_dir, 'global_thresholds.json')
    thresholds = json.load(open(thresh_path))

    plot_missing(stats_csv, args.out_dir)

    sample_files = sorted(glob.glob(os.path.join(args.stats_dir, 'metric_samples', '*.pkl')))
    if not sample_files:
        print('No metric_samples/*.pkl found; skipping distribution plots.')
        return
    print(f'Loading {len(sample_files)} sample files on {args.workers} cores...')
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        dfs = list(ex.map(pd.read_pickle, sample_files))
    samples = pd.concat(dfs, ignore_index=True)
    print(f'Pooled sample rows: {len(samples):,}')

    items = [('Body_Size', 'Body size (px)', None)]
    for a, b in SEGMENTS:
        items.append((f'Dist_{a}_{b}', f'Segment {a}-{b} distance (px)', None))
    for a in ANGLES:
        items.append((a, 'Angle (deg)', (0, 360)))
    for v in ANGVELS:
        items.append((v, 'Angular velocity (deg/sec)', None))
    items.append(('BP0_Speed_px_frame', 'BP0 speed (px/frame)', None))
    items.append(('BP0_Accel_4F',       'BP0 4F acceleration (px/frame)', None))

    for col, xlab, rng in items:
        if col not in samples.columns:
            continue
        p98 = thresholds.get(col, {}).get('p98')
        plot_hist(samples, col, p98,
                  os.path.join(args.out_dir, f'Hist_{col}.png'), xlab, rng)

    for d, a in JOINT_PAIRS:
        if d in samples.columns and a in samples.columns:
            plot_heatmap2d(samples, d, a,
                           os.path.join(args.out_dir,
                                        f'Heatmap_{d}_vs_{a}.png'))

if __name__ == '__main__':
    main()