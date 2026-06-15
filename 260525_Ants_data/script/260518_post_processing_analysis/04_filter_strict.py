"""
Step 4 - STRICT OUTLIER REMOVAL using GLOBAL thresholds (from step 02).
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
    p.add_argument('--input_dir',       required=True, help='Merged .pkl files')
    p.add_argument('--thresholds_json', required=True, help='global_thresholds.json')
    p.add_argument('--out_dir',         required=True)
    p.add_argument('--fps',             type=int,   default=28)
    p.add_argument('--turn_thresh',     type=float, default=45.0)
    p.add_argument('--workers',         type=int,   default=os.cpu_count())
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


def worker(args):
    pkl_path, out_dir, thresholds, fps, turn_thresh = args
    try:
        df = pd.read_pickle(pkl_path)
    except Exception:
        return None
    if df.empty:
        return None

    orig_cols = df.columns.tolist()
    df = df.sort_values(['TrackID', 'Frame']).reset_index(drop=True)

    # 1) Missing-BP filter
    bp_cols = [f'{ax}{i}' for i in range(NUM_BPS) for ax in ('X', 'Y') if f'{ax}{i}' in df.columns]
    mask_missing = df[bp_cols].isna().any(axis=1)

    # 2) Body size & segment distances (Safe .get() lookups)
    df['Body_Size'] = calc_distance(df, '3', '1')
    body_thresh = thresholds.get('Body_Size', {}).get('p98', np.inf)
    mask_body = df['Body_Size'] > body_thresh

    mask_dist = pd.Series(False, index=df.index)
    for a, b in SEGMENTS:
        col = f'Dist_{a}_{b}'
        df[col] = calc_distance(df, a, b)
        dist_thresh = thresholds.get(col, {}).get('p98', np.inf)
        mask_dist |= (df[col] > dist_thresh)

    # 3) Angles + angular velocities
    df['Frame_Gap']   = df.groupby('TrackID')['Frame'].diff()
    df['Frame_Gap_4'] = df.groupby('TrackID')['Frame'].diff(periods=4)

    df['Angle_InL_deg']  = 360.0 - angle_between(get_vec(df, '5', '4'), get_vec(df, '5', '6'))
    df['Angle_OutL_deg'] = angle_between(get_vec(df, '4', '1'), get_vec(df, '4', '5'))
    df['Angle_InR_deg']  = angle_between(get_vec(df, '8', '7'), get_vec(df, '8', '9'))
    df['Angle_OutR_deg'] = 360.0 - angle_between(get_vec(df, '7', '1'), get_vec(df, '7', '8'))

    mask_angle = pd.Series(False, index=df.index)
    for col in ANGLES:
        ang_thresh = thresholds.get(col, {}).get('p98', np.inf)
        mask_angle |= (df[col] > ang_thresh)
        
        # AngVel aliasing fix
        d = df.groupby('TrackID')[col].diff()
        d = (d + 180) % 360 - 180
        vcol = col.replace('Angle_', 'AngVel_')
        raw_vel = (d.abs() / df['Frame_Gap']) * fps
        df[vcol] = raw_vel.where(df['Frame_Gap'] == 1, np.nan)
        
        angvel_thresh = thresholds.get(vcol, {}).get('p98', np.inf)
        mask_angle |= (df[vcol] > angvel_thresh)
        
    mask_angle = mask_angle.fillna(False)

    # 4) 4F sudden turn
    df['Orientation_Deg'] = np.degrees(np.arctan2(df['Y1'] - df['Y3'],
                                                  df['X1'] - df['X3']))
    do = df.groupby('TrackID')['Orientation_Deg'].diff(periods=4)
    do = (do + 180) % 360 - 180
    do = do.where(df['Frame_Gap_4'] == 4, np.nan)
    mask_turn = (do.abs() > turn_thresh).fillna(False)

    # 5) BP0 4F acceleration (Safe .get() lookups)
    bp0_dx = df.groupby('TrackID')['X0'].diff()
    bp0_dy = df.groupby('TrackID')['Y0'].diff()
    bp0_speed = np.sqrt(bp0_dx**2 + bp0_dy**2) / df['Frame_Gap']
    bp0_accel = bp0_speed.groupby(df['TrackID']).diff(periods=4).abs()
    bp0_accel = bp0_accel.where(df['Frame_Gap_4'] == 4, np.nan)
    
    jump_thresh = thresholds.get('BP0_Accel_4F', {}).get('p98', np.inf)
    mask_jump = (bp0_accel > jump_thresh).fillna(False)

    drop = mask_missing | mask_body | mask_dist | mask_angle | mask_turn | mask_jump
    clean = df[~drop].copy()

    if not clean.empty:
        clean[orig_cols].to_pickle(os.path.join(out_dir, os.path.basename(pkl_path)))

    return {
        'file':    os.path.basename(pkl_path),
        'total':   int(len(df)),
        'missing': int(mask_missing.sum()),
        'body':    int(mask_body.sum()),
        'dist':    int(mask_dist.sum()),
        'angle':   int(mask_angle.sum()),
        'turn':    int(mask_turn.sum()),
        'jump':    int(mask_jump.sum()),
        'kept':    int((~drop).sum()),
    }


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.thresholds_json) as fh:
        thresholds = json.load(fh)

    pkls = sorted(glob.glob(os.path.join(args.input_dir, '*.pkl')))
    if not pkls:
        print(f'No .pkl files in {args.input_dir}'); return

    tasks = [(p, args.out_dir, thresholds, args.fps, args.turn_thresh) for p in pkls]
    totals = {k: 0 for k in ('total', 'missing', 'body', 'dist',
                             'angle', 'turn', 'jump', 'kept')}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in tqdm(ex.map(worker, tasks), total=len(tasks), desc='Strict filter'):
            if r:
                for k in totals:
                    totals[k] += r[k]

    if totals['total'] == 0:
        print('No data.'); return

    pct = lambda k: 100.0 * totals[k] / totals['total']
    print('\n=== STRICT FILTER SUMMARY ===')
    print(f'Total frames     : {totals["total"]:,}')
    print(f'Missing-BP       : {totals["missing"]:,}  ({pct("missing"):5.2f}%)')
    print(f'Body size p98    : {totals["body"]:,}  ({pct("body"):5.2f}%)')
    print(f'Distance p98     : {totals["dist"]:,}  ({pct("dist"):5.2f}%)')
    print(f'Angle/AngVel p98 : {totals["angle"]:,}  ({pct("angle"):5.2f}%)')
    print(f'4F sudden turn   : {totals["turn"]:,}  ({pct("turn"):5.2f}%)')
    print(f'BP0 4F accel p98 : {totals["jump"]:,}  ({pct("jump"):5.2f}%)')
    print(f'Kept             : {totals["kept"]:,}  ({pct("kept"):5.2f}%)')


if __name__ == '__main__':
    main()