"""
Step 2 - STATISTICAL SUMMARY ACROSS ALL MERGED CHUNKS.

Two-pass design to fix the per-chunk threshold bug:

  Pass 1 (parallel, per chunk):
    Compute features (segment distances, joint angles, frame-gap-normalized
    angular velocities, body size, BP0 speed/acceleration, 4-frame turn).
    Emit per-track aggregate sums/counts AND a random metric sample (~50k rows
    per chunk) to disk for the global quantile pass.

  Pass 2 (serial):
    Concatenate all metric samples and compute GLOBAL p95/p98/p99 thresholds.
    Build the per-TrackID summary CSV.
"""
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

NUM_BPS = 10
SEGMENTS = [('4', '5'), ('5', '6'), ('7', '8'), ('8', '9')]
ANGLES   = ['Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg']
ANGVELS  = [a.replace('Angle_', 'AngVel_') for a in ANGLES]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input_dir',  required=True, help='Dir with merged .pkl files')
    p.add_argument('--out_dir',    required=True)
    p.add_argument('--fps',        type=int, default=28)
    p.add_argument('--turn_thresh',type=float, default=45.0,
                   help='Sudden turn threshold in degrees over a 4-frame window')
    p.add_argument('--sample_rows',type=int, default=50_000,
                   help='Rows per chunk sampled for global quantile estimation')
    p.add_argument('--workers',    type=int, default=os.cpu_count())
    return p.parse_args()


def calc_distance(df, a, b):
    return np.sqrt((df[f'X{a}'] - df[f'X{b}'])**2 + (df[f'Y{a}'] - df[f'Y{b}'])**2)


def get_vec(df, a, b):
    return np.column_stack([
        (df[f'X{b}'] - df[f'X{a}']).to_numpy(),
        (df[f'Y{b}'] - df[f'Y{a}']).to_numpy(),
    ])


def angle_between(v1, v2):
    a1 = np.arctan2(v1[:, 1], v1[:, 0])
    a2 = np.arctan2(v2[:, 1], v2[:, 0])
    d = (np.degrees(a2 - a1) + 360.0) % 360.0
    bad = ((np.linalg.norm(v1, axis=1) == 0) | (np.linalg.norm(v2, axis=1) == 0)
           | np.isnan(a1) | np.isnan(a2))
    d[bad] = np.nan
    return d


def compute_features(df, fps, turn_thresh):
    df = df.sort_values(['TrackID', 'Frame']).reset_index(drop=True)

    df['Body_Size'] = calc_distance(df, '3', '1')
    for a, b in SEGMENTS:
        df[f'Dist_{a}_{b}'] = calc_distance(df, a, b)

    df['Angle_InL_deg']  = 360.0 - angle_between(get_vec(df, '5', '4'), get_vec(df, '5', '6'))
    df['Angle_OutL_deg'] = angle_between(get_vec(df, '4', '1'), get_vec(df, '4', '5'))
    df['Angle_InR_deg']  = angle_between(get_vec(df, '8', '7'), get_vec(df, '8', '9'))
    df['Angle_OutR_deg'] = 360.0 - angle_between(get_vec(df, '7', '1'), get_vec(df, '7', '8'))

    # Frame-gap-normalized diffs
    df['Frame_Gap']   = df.groupby('TrackID')['Frame'].diff()
    df['Frame_Gap_4'] = df.groupby('TrackID')['Frame'].diff(periods=4)

    # Angular velocity in deg/sec (Safe gap-aware computation)
    for col in ANGLES:
        d = df.groupby('TrackID')[col].diff()
        d = (d + 180) % 360 - 180   # wrap to [-180, 180]
        vcol = col.replace('Angle_', 'AngVel_')
        df[vcol] = (d.abs() / df['Frame_Gap']) * fps
        # Prevent aliasing: Only trust angular velocity for contiguous frames
        df[vcol] = df[vcol].where(df['Frame_Gap'] == 1, np.nan)

    # Body orientation + 4-frame sudden turn (requires contiguous 4 frames)
    df['Orientation_Deg'] = np.degrees(np.arctan2(df['Y1'] - df['Y3'],
                                                  df['X1'] - df['X3']))
    do = df.groupby('TrackID')['Orientation_Deg'].diff(periods=4)
    do = (do + 180) % 360 - 180
    df['Delta_Orient_4F'] = do.where(df['Frame_Gap_4'] == 4, np.nan)
    df['Is_Sudden_Turn']  = df['Delta_Orient_4F'].abs() > turn_thresh

    # BP0 speed (px/frame, gap-normalized) and 4-frame acceleration
    bp0_dx = df.groupby('TrackID')['X0'].diff()
    bp0_dy = df.groupby('TrackID')['Y0'].diff()
    df['BP0_Speed_px_frame'] = np.sqrt(bp0_dx**2 + bp0_dy**2) / df['Frame_Gap']
    accel = df.groupby('TrackID')['BP0_Speed_px_frame'].diff(periods=4)
    df['BP0_Accel_4F'] = accel.where(df['Frame_Gap_4'] == 4, np.nan).abs()

    return df


def worker_chunk(args):
    pkl_path, fps, turn_thresh, sample_n, sample_dir = args
    try:
        df = pd.read_pickle(pkl_path)
    except Exception:
        return None
    if df.empty:
        return None

    df = compute_features(df, fps, turn_thresh)

    metric_cols = (['Body_Size']
                   + [f'Dist_{a}_{b}' for a, b in SEGMENTS]
                   + ANGLES + ANGVELS
                   + ['BP0_Speed_px_frame', 'BP0_Accel_4F'])

    # Sample for global quantile pass
    n = min(sample_n, len(df))
    if n > 0:
        sample = df[metric_cols].sample(n=n, random_state=42).copy()
        sample.to_pickle(
            os.path.join(sample_dir,
                         os.path.basename(pkl_path).replace('.pkl', '_sample.pkl'))
        )

    # Per-track aggregates for this chunk
    rows = []
    for tid, grp in df.groupby('TrackID'):
        row = {'TrackID': int(tid), 'Total_Frames': int(len(grp))}
        for bp in range(NUM_BPS):
            row[f'Missing_BP{bp}'] = int(
                grp[[f'X{bp}', f'Y{bp}']].isna().any(axis=1).sum()
            )
        row['Body_Size_Sum']   = float(grp['Body_Size'].sum(skipna=True))
        row['Body_Size_Valid'] = int(grp['Body_Size'].notna().sum())
        row['Body_Size_Max']   = float(grp['Body_Size'].max(skipna=True))
        for a, b in SEGMENTS:
            c = f'Dist_{a}_{b}'
            row[f'{c}_Sum']   = float(grp[c].sum(skipna=True))
            row[f'{c}_Valid'] = int(grp[c].notna().sum())
        for c in ANGLES + ANGVELS:
            row[f'{c}_Sum']   = float(grp[c].sum(skipna=True))
            row[f'{c}_Valid'] = int(grp[c].notna().sum())
        row['BP0_Accel_4F_Sum']   = float(grp['BP0_Accel_4F'].sum(skipna=True))
        row['BP0_Accel_4F_Valid'] = int(grp['BP0_Accel_4F'].notna().sum())
        row['Sudden_Turns_Count'] = int(grp['Is_Sudden_Turn'].sum())
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sample_dir = os.path.join(args.out_dir, 'metric_samples')
    os.makedirs(sample_dir, exist_ok=True)

    pkl_files = sorted(glob.glob(os.path.join(args.input_dir, '*.pkl')))
    if not pkl_files:
        print(f'No .pkl files in {args.input_dir}'); return

    print(f'Pass 1: feature extraction across {len(pkl_files)} chunks '
          f'on {args.workers} cores...')
    tasks = [(f, args.fps, args.turn_thresh, args.sample_rows, sample_dir)
             for f in pkl_files]
    chunk_dfs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in tqdm(ex.map(worker_chunk, tasks),
                        total=len(tasks), desc='Stats / chunk'):
            if res is not None and not res.empty:
                chunk_dfs.append(res)

    if not chunk_dfs:
        print('No valid data.'); return

    combined = pd.concat(chunk_dfs, ignore_index=True)
    g = combined.groupby('TrackID')

    final = pd.DataFrame()
    final['Total_Frames'] = g['Total_Frames'].sum()
    for bp in range(NUM_BPS):
        final[f'Missing_BP{bp}']     = g[f'Missing_BP{bp}'].sum()
        final[f'Pct_Missing_BP{bp}'] = 100.0 * final[f'Missing_BP{bp}'] / final['Total_Frames']

    final['Mean_Body_Size'] = (g['Body_Size_Sum'].sum()
                               / g['Body_Size_Valid'].sum().replace(0, np.nan))
    final['Max_Body_Size']  = g['Body_Size_Max'].max()
    for a, b in SEGMENTS:
        c = f'Dist_{a}_{b}'
        final[f'Mean_{c}'] = (g[f'{c}_Sum'].sum()
                              / g[f'{c}_Valid'].sum().replace(0, np.nan))
    for c in ANGLES + ANGVELS:
        final[f'Mean_{c}'] = (g[f'{c}_Sum'].sum()
                              / g[f'{c}_Valid'].sum().replace(0, np.nan))
    final['Mean_BP0_Accel_4F'] = (g['BP0_Accel_4F_Sum'].sum()
                                   / g['BP0_Accel_4F_Valid'].sum().replace(0, np.nan))
    final['Sudden_Turns_Count'] = g['Sudden_Turns_Count'].sum()
    final = final.reset_index()

    print('Pass 2: loading per-chunk metric samples for global quantiles...')
    sample_files = sorted(glob.glob(os.path.join(sample_dir, '*_sample.pkl')))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        samples = pd.concat(list(ex.map(pd.read_pickle, sample_files)),
                            ignore_index=True)
    print(f'Total sample rows: {len(samples):,}')

    quantiles = {}
    for col in samples.columns:
        s = samples[col].dropna()
        if s.empty:
            continue
        quantiles[col] = {
            'p50': float(s.quantile(0.50)),
            'p95': float(s.quantile(0.95)),
            'p98': float(s.quantile(0.98)),
            'p99': float(s.quantile(0.99)),
            'mean': float(s.mean()),
            'std':  float(s.std()),
        }

    summary_csv = os.path.join(args.out_dir, 'Track_Statistics_Summary.csv')
    final.to_csv(summary_csv, index=False)
    with open(os.path.join(args.out_dir, 'global_thresholds.json'), 'w') as fh:
        json.dump(quantiles, fh, indent=2)

    total_frames = int(final['Total_Frames'].sum())
    mean_pct = {bp: float(final[f'Pct_Missing_BP{bp}'].dropna().mean())   for bp in range(NUM_BPS)}
    med_pct  = {bp: float(final[f'Pct_Missing_BP{bp}'].dropna().median()) for bp in range(NUM_BPS)}
    over_pct = {bp: float(100.0 * final[f'Missing_BP{bp}'].sum() / total_frames)
                for bp in range(NUM_BPS)}
    report = {
        'n_tracks':                     int(len(final)),
        'total_frames':                 total_frames,
        'mean_pct_missing_per_track':   mean_pct,
        'median_pct_missing_per_track': med_pct,
        'overall_pct_missing':          over_pct,
        'global_thresholds':            quantiles,
    }
    with open(os.path.join(args.out_dir, 'stats_summary_report.json'), 'w') as fh:
        json.dump(report, fh, indent=2)

    print('\n=== STATISTICAL SUMMARY ===')
    print(f'Tracks                  : {len(final):,}')
    print(f'Total frames (sum)      : {total_frames:,}')
    print('\nGlobal p98 thresholds:')
    for col, q in quantiles.items():
        print(f'  {col:<28} p98 = {q["p98"]:>10.3f}')


if __name__ == '__main__':
    main()