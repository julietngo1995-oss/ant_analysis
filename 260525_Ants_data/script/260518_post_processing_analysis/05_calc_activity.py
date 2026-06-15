"""
Step 5 - ACTIVITY FEATURE EXTRACTION.

Reads strictly-filtered .pkl chunks from step 04 and computes per-track
behavioral features in user-configurable temporal bins.
"""
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import entropy
from scipy.spatial import cKDTree

DEFAULTS = {
    'FPS':           28,
    'GRID_SIZE':     400,
    'CONTACT_DIST':  300.0,
    'TARGET_X':      'X0',
    'TARGET_Y':      'Y0',
    'BIN_SEC':       1.0,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input_dir',  required=True, help='Strictly-filtered .pkl chunks')
    p.add_argument('--out_dir',    required=True)
    p.add_argument('--bin_sec',    type=float, default=DEFAULTS['BIN_SEC'])
    p.add_argument('--fps',        type=int,   default=DEFAULTS['FPS'])
    p.add_argument('--grid_size',  type=int,   default=DEFAULTS['GRID_SIZE'])
    p.add_argument('--contact_dist', type=float, default=DEFAULTS['CONTACT_DIST'])
    p.add_argument('--workers',    type=int,   default=os.cpu_count())
    p.add_argument('--speed_clip_p98', type=float, default=None)
    return p.parse_args()


def auto_speed_clip(stats_thresholds_path):
    if not os.path.exists(stats_thresholds_path):
        return None
    t = json.load(open(stats_thresholds_path))
    return t.get('BP0_Speed_px_frame', {}).get('p98')


def normalized_entropy(s):
    counts = s.value_counts()
    if len(counts) <= 1: return 0.0
    return entropy(counts) / np.log(len(counts))


def process_chunk(args):
    (pkl_path, fps, bin_sec, speed_clip,
     contact_dist, grid_size, x_col, y_col) = args
    try:
        df = pd.read_pickle(pkl_path)
    except Exception:
        return None
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return None

    df = df.dropna(subset=[x_col, y_col, 'Frame', 'TrackID']).copy()
    if df.empty:
        return None
    df['TrackID'] = df['TrackID'].astype(int)
    df['Frame']   = df['Frame'].astype(int)
    df = df.sort_values(['TrackID', 'Frame'])

    # Frame-gap-aware speed
    df['Frame_Gap'] = df.groupby('TrackID')['Frame'].diff()
    dx = df.groupby('TrackID')[x_col].diff()
    dy = df.groupby('TrackID')[y_col].diff()
    df['Step_px'] = np.sqrt(dx**2 + dy**2).fillna(0.0)
    df['Speed_px_frame'] = df['Step_px'] / df['Frame_Gap']
    if speed_clip is not None:
        df['Speed_px_frame'] = df['Speed_px_frame'].clip(upper=speed_clip)
    df['Speed_px_sec'] = df['Speed_px_frame'] * fps

    # Grid cells
    gx = (df[x_col] // grid_size).astype('Int64').astype(str)
    gy = (df[y_col] // grid_size).astype('Int64').astype(str)
    df['Grid_Cell'] = gx + '_' + gy

    # Contact via cKDTree per frame
    df['In_Contact'] = 0
    for _, fdata in df.groupby('Frame', sort=False):
        if len(fdata) < 2:
            continue
        pts = fdata[[x_col, y_col]].to_numpy()
        pairs = cKDTree(pts).query_pairs(r=contact_dist)
        if pairs:
            idx_arr = fdata.index.to_numpy()
            touched = set()
            for i, j in pairs:
                touched.add(idx_arr[i]); touched.add(idx_arr[j])
            df.loc[list(touched), 'In_Contact'] = 1

    # Temporal bin
    bin_frames = max(1, int(round(bin_sec * fps)))
    df['Bin'] = df['Frame'] // bin_frames

    agg = df.groupby(['TrackID', 'Bin']).agg(
        Max_Speed_px_frame=('Speed_px_frame', 'max'),
        Avg_Speed_px_frame=('Speed_px_frame', 'mean'),
        Avg_Speed_px_sec  =('Speed_px_sec',   'mean'),
        Total_Distance_px =('Step_px',        'sum'),
        N_Frames          =('Frame',          'count'),
        Contact_Time_Ratio=('In_Contact',     'mean'),
    ).reset_index()

    # Predictability transitions per bin (Contiguous frames only!)
    df['Prev_Grid'] = df.groupby('TrackID')['Grid_Cell'].shift()
    df['Is_Transition'] = ((df['Grid_Cell'] != df['Prev_Grid']) & (df['Frame_Gap'] == 1)).astype(int)
    trans = df.groupby(['TrackID', 'Bin'])['Is_Transition'].sum() \
              .rename('Predictability_Transitions').reset_index()

    # Spatial entropy per bin (Normalized to fix bias)
    ent = df.groupby(['TrackID', 'Bin'])['Grid_Cell'].apply(
        normalized_entropy
    ).rename('Spatial_Entropy').reset_index()

    return agg.merge(trans, on=['TrackID', 'Bin']).merge(ent, on=['TrackID', 'Bin'])


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    speed_clip = args.speed_clip_p98
    if speed_clip is None:
        guess = os.path.normpath(
            os.path.join(args.out_dir, '..', '02_stats', 'global_thresholds.json')
        )
        speed_clip = auto_speed_clip(guess)

    pkl_files = sorted(glob.glob(os.path.join(args.input_dir, '*.pkl')))
    if not pkl_files:
        print(f'No .pkl files in {args.input_dir}'); return

    bin_frames = max(1, int(round(args.bin_sec * args.fps)))
    tasks = [(f, args.fps, args.bin_sec, speed_clip,
              args.contact_dist, args.grid_size,
              DEFAULTS['TARGET_X'], DEFAULTS['TARGET_Y']) for f in pkl_files]

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in tqdm(ex.map(process_chunk, tasks),
                      total=len(tasks), desc='Activity / chunk'):
            if r is not None:
                results.append(r)

    if not results:
        print('No activity results.'); return

    final = pd.concat(results, ignore_index=True)

    final = final.groupby(['TrackID', 'Bin'], as_index=False).agg(
        Max_Speed_px_frame=('Max_Speed_px_frame', 'max'),
        Avg_Speed_px_frame=('Avg_Speed_px_frame', 'mean'),
        Avg_Speed_px_sec  =('Avg_Speed_px_sec',   'mean'),
        Total_Distance_px =('Total_Distance_px',  'sum'),
        N_Frames          =('N_Frames',           'sum'),
        Contact_Time_Ratio=('Contact_Time_Ratio', 'mean'),
        Predictability_Transitions=('Predictability_Transitions', 'sum'),
        Spatial_Entropy=('Spatial_Entropy', 'mean'),
    )

    final['Bin_Start_Sec'] = final['Bin'] * args.bin_sec
    final['Hour'] = (final['Bin_Start_Sec'] // 3600).astype(int)

    out_fine = os.path.join(args.out_dir, f'Activity_bin{args.bin_sec}s.csv')
    final.to_csv(out_fine, index=False)

    feats = ['Max_Speed_px_frame', 'Avg_Speed_px_frame', 'Total_Distance_px',
             'Predictability_Transitions', 'Spatial_Entropy', 'Contact_Time_Ratio']
    hourly = final.groupby(['TrackID', 'Hour'], as_index=False).agg(
        Max_Speed_px_frame=('Max_Speed_px_frame', 'max'),
        Avg_Speed_px_frame=('Avg_Speed_px_frame', 'mean'),
        Total_Distance_px =('Total_Distance_px',  'sum'),
        Predictability_Transitions=('Predictability_Transitions', 'sum'),
        Spatial_Entropy=('Spatial_Entropy', 'mean'),
        Contact_Time_Ratio=('Contact_Time_Ratio', 'mean'),
    )
    out_hourly = os.path.join(args.out_dir, 'Activity_per_hour.csv')
    hourly.to_csv(out_hourly, index=False)

if __name__ == '__main__':
    main()