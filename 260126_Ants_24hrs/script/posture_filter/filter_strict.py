"""
Strict Data Cleaning Pipeline:
Actively DROPS tracking frames that violate biological boundaries:
1. Lack of ANY body point (BP0 - BP9 contains NaN)
2. Body Size > 98th percentile
3. Segment Distances (4-5, 5-6, 7-8, 8-9) > 98th percentile
4. Sudden orientation change (> 45 deg) compared to the 4-frame Consensus Bin
5. Sudden body movement (Velocity Spike > 98th percentile) compared to Consensus Bin

Saves the cleaned raw coordinates to a new directory, retaining the 
1000-frame temporal chunk format.
"""
import os
import glob
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

CONFIG = {
    'TURN_THRESH': 45.0  # Degrees threshold for a sudden turn
}

def parse_args():
    p = argparse.ArgumentParser(description="Strictly filter tracking outliers.")
    p.add_argument('--input_dir', default="../../results/post_process/frame_merge", help='Raw merged .pkl files')
    p.add_argument('--out_dir', default="../../results/post_process/filter", help='Output dir for cleaned .pkl files')
    p.add_argument('--workers', type=int, default=16, help='CPU cores to use for parallel processing')
    return p.parse_args()

def calc_distance(df, bp_a, bp_b):
    xa, ya = f'X{bp_a}', f'Y{bp_a}'
    xb, yb = f'X{bp_b}', f'Y{bp_b}'
    if all(col in df.columns for col in [xa, ya, xb, yb]):
        return np.sqrt((df[xa] - df[xb])**2 + (df[ya] - df[yb])**2)
    return np.full(len(df), np.nan)

def worker_filter_chunk(args):
    pkl_file, out_dir = args
    try:
        df = pd.read_pickle(pkl_file)
    except Exception:
        return None
        
    if df.empty:
        return None

    # Keep track of original columns to maintain clean final output
    orig_cols = df.columns.tolist()
    
    # Sort for sequential calculations
    df = df.sort_values(by=['TrackID', 'Frame']).reset_index(drop=True)

    # -------------------------------------------------------------------------
    # 1. Missing Body Point Filter
    # -------------------------------------------------------------------------
    # Check if ANY of the X or Y columns for BP 0-9 are NaN
    bp_cols = [f'{axis}{i}' for i in range(10) for axis in ['X', 'Y']]
    available_bp_cols = [c for c in bp_cols if c in df.columns]
    
    mask_missing = df[available_bp_cols].isna().any(axis=1)

    # -------------------------------------------------------------------------
    # 2. Geometries & 98th Percentile Limits
    # -------------------------------------------------------------------------
    # Body Size
    df['Body_Size'] = calc_distance(df, '3', '1')
    q98_body = df['Body_Size'].quantile(0.98)
    mask_body = df['Body_Size'] > q98_body
    
    # Segment Distances
    mask_dist = pd.Series(False, index=df.index)
    for pair in [('4', '5'), ('5', '6'), ('7', '8'), ('8', '9')]:
        col = f'Dist_{pair[0]}_{pair[1]}'
        df[col] = calc_distance(df, pair[0], pair[1])
        q98_dist = df[col].quantile(0.98)
        mask_dist = mask_dist | (df[col] > q98_dist)

    # -------------------------------------------------------------------------
    # 3. Sudden Turn Filter (Consensus Bin Logic)
    # -------------------------------------------------------------------------
    df['Bin_4F'] = df['Frame'] // 4
    if all(c in df.columns for c in ['X1', 'Y1', 'X3', 'Y3']):
        df['Orientation_Deg'] = np.degrees(np.arctan2(df['Y1'] - df['Y3'], df['X1'] - df['X3']))
        
        # Circular Mean for the bin consensus
        df['Orient_rad'] = np.radians(df['Orientation_Deg'])
        df['Orient_sin'] = np.sin(df['Orient_rad'])
        df['Orient_cos'] = np.cos(df['Orient_rad'])
        
        bin_sin = df.groupby(['TrackID', 'Bin_4F'])['Orient_sin'].transform('mean')
        bin_cos = df.groupby(['TrackID', 'Bin_4F'])['Orient_cos'].transform('mean')
        
        df['Bin_Consensus_Orient'] = np.degrees(np.arctan2(bin_sin, bin_cos))
        df['Delta_Orient'] = (df['Orientation_Deg'] - df['Bin_Consensus_Orient'] + 180) % 360 - 180
        
        mask_turn = df['Delta_Orient'].abs() > CONFIG['TURN_THRESH']
        mask_turn = mask_turn.fillna(False)
    else:
        mask_turn = pd.Series(False, index=df.index)

    # -------------------------------------------------------------------------
    # 4. Sudden Body Movement / Velocity Spike (Consensus Bin Logic)
    # -------------------------------------------------------------------------
    if all(c in df.columns for c in ['X0', 'Y0']):
        df['Frame_Diff_1'] = df.groupby('TrackID')['Frame'].diff()
        df['BP0_dx'] = df.groupby('TrackID')['X0'].diff() / df['Frame_Diff_1']
        df['BP0_dy'] = df.groupby('TrackID')['Y0'].diff() / df['Frame_Diff_1']
        df['BP0_Speed'] = np.sqrt(df['BP0_dx']**2 + df['BP0_dy']**2)
        
        # Median consensus for speed in this bin
        df['Bin_Consensus_Speed'] = df.groupby(['TrackID', 'Bin_4F'])['BP0_Speed'].transform('median')
        df['BP0_Accel_4F'] = (df['BP0_Speed'] - df['Bin_Consensus_Speed']).abs()
        
        q98_bp0 = df['BP0_Accel_4F'].quantile(0.98)
        mask_jump = df['BP0_Accel_4F'] > q98_bp0
        mask_jump = mask_jump.fillna(False)
    else:
        mask_jump = pd.Series(False, index=df.index)

    # -------------------------------------------------------------------------
    # 5. Master Mask & Output Generation
    # -------------------------------------------------------------------------
    # Frame is dropped if ANY of these criteria are met
    final_drop_mask = mask_missing | mask_body | mask_dist | mask_turn | mask_jump
    
    clean_df = df[~final_drop_mask].copy()
    
    # Save the cleaned dataframe (keeping ONLY the original coordinate columns)
    out_path = os.path.join(out_dir, os.path.basename(pkl_file))
    
    # Only save if there is data left after filtering
    if not clean_df.empty:
        clean_df[orig_cols].to_pickle(out_path)

    # Return statistics
    return {
        'file': os.path.basename(pkl_file), 
        'total': len(df), 
        'dropped_missing': mask_missing.sum(),
        'dropped_body': mask_body.sum(),
        'dropped_dist': mask_dist.sum(),
        'dropped_turn': mask_turn.sum(),
        'dropped_jump': mask_jump.sum(),
        'total_dropped': final_drop_mask.sum(),
        'final_retained': len(clean_df)
    }

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    pkl_files = sorted(glob.glob(os.path.join(args.input_dir, "*.pkl")))
    if not pkl_files:
        print(f"Error: No .pkl files found in {args.input_dir}")
        return
        
    print(f"Found {len(pkl_files)} tracking files.")
    print("Applying strict filters (Missing BPs, >98% Size/Dist, >45° Turns, >98% Vel Spikes)...\n")
    
    tasks = [(f, args.out_dir) for f in pkl_files]
    
    stats = { 
        'total': 0, 'dropped_missing': 0, 'dropped_body': 0, 
        'dropped_dist': 0, 'dropped_turn': 0, 'dropped_jump': 0,
        'total_dropped': 0, 'final_retained': 0 
    }
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for res in tqdm(executor.map(worker_filter_chunk, tasks), total=len(tasks), desc="Filtering Data"):
            if res:
                for k in stats.keys(): 
                    stats[k] += res[k]
                
    if stats['total'] > 0:
        pct_dropped = (stats['total_dropped'] / stats['total']) * 100
        print("\n" + "="*50)
        print(" STRICT FILTRATION SUMMARY")
        print("="*50)
        print(f"Total Frames Scanned:       {stats['total']:,}")
        print("-" * 50)
        print(f"Dropped - Missing Points:   {stats['dropped_missing']:,}")
        print(f"Dropped - Body Size > 98%:  {stats['dropped_body']:,}")
        print(f"Dropped - Limb Dist > 98%:  {stats['dropped_dist']:,}")
        print(f"Dropped - Sudden Turns:     {stats['dropped_turn']:,}")
        print(f"Dropped - Vel/Accel Spikes: {stats['dropped_jump']:,}")
        print("-" * 50)
        print(f"Total Frames Dropped:       {stats['total_dropped']:,} ({pct_dropped:.2f}%)")
        print(f"Total Frames Retained:      {stats['final_retained']:,}")
        print(f"Cleaned Data Saved To:      {args.out_dir}")
        print("="*50)
    else:
        print("No valid data processed.")

if __name__ == "__main__":
    main()