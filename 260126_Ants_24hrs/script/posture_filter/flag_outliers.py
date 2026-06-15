"""
Data Cleaning Pipeline: Flags biologically impossible tracking outliers.
Instead of dropping frames, it adds boolean Flag columns (True/False):
1. Flag_BodySize_98: > 98th percentile Body Size
2. Flag_Dist_98: > 98th percentile Segment Distances (4-5, 5-6, 7-8, 8-9)
3. Flag_Turn_4F: Sudden orientation change (> 45 deg) within 4 frames
4. Flag_Angle_98: > 98th percentile Joint Angles or Angular Velocity
5. Flag_BP0_Accel: Sudden BP0 (head/mandible) velocity change in 4 frames
6. Is_Outlier: True if ANY of the above are True

Note: Saves ONLY the calculated features and flags to minimize disk usage, 
as the raw X/Y coordinates are already preserved in the input files.
"""
import os
import glob
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

CONFIG = {
    'FPS': 28,
    'TURN_THRESH': 45.0  # Degrees threshold for a sudden turn
}

def parse_args():
    p = argparse.ArgumentParser(description="Flag tracking outliers based on statistical thresholds.")
    p.add_argument('--input_dir', default="../../results/post_process/frame_merge", help='Raw merged .pkl files')
    p.add_argument('--out_dir', default="../../results/post_process/flagged_merge", help='Output dir for flagged .pkl files')
    p.add_argument('--workers', type=int, default=16, help='CPU cores to use for parallel processing')
    return p.parse_args()

def calc_distance(df, bp_a, bp_b):
    xa, ya = f'X{bp_a}', f'Y{bp_a}'
    xb, yb = f'X{bp_b}', f'Y{bp_b}'
    if all(col in df.columns for col in [xa, ya, xb, yb]):
        return np.sqrt((df[xa] - df[xb])**2 + (df[ya] - df[yb])**2)
    return np.full(len(df), np.nan)

def get_vec(df, bp_from, bp_to):
    xa, ya = f'X{bp_from}', f'Y{bp_from}'
    xb, yb = f'X{bp_to}', f'Y{bp_to}'
    if all(col in df.columns for col in [xa, ya, xb, yb]):
        dx = df[xb] - df[xa]
        dy = df[yb] - df[ya]
        return np.column_stack([dx.to_numpy(), dy.to_numpy()])
    return np.full((len(df), 2), np.nan)

def angle_between(v1, v2):
    ang1 = np.arctan2(v1[:, 1], v1[:, 0])
    ang2 = np.arctan2(v2[:, 1], v2[:, 0])
    ddeg = (np.degrees(ang2 - ang1) + 360.0) % 360.0
    l1 = np.linalg.norm(v1, axis=1)
    l2 = np.linalg.norm(v2, axis=1)
    bad = (l1 == 0) | (l2 == 0) | np.isnan(ang1) | np.isnan(ang2)
    ddeg[bad] = np.nan
    return ddeg

def worker_flag_chunk(args):
    pkl_file, out_dir = args
    try:
        df = pd.read_pickle(pkl_file)
    except Exception:
        return None
        
    if df.empty:
        return None
    
    # Sort for sequential calculations
    df = df.sort_values(by=['TrackID', 'Frame']).reset_index(drop=True)

    # -------------------------------------------------------------------------
    # 1. Feature Engineering
    # -------------------------------------------------------------------------
    
    # Distances & Body Size
    df['Dist_4_5'] = calc_distance(df, '4', '5')
    df['Dist_5_6'] = calc_distance(df, '5', '6')
    df['Dist_7_8'] = calc_distance(df, '7', '8')
    df['Dist_8_9'] = calc_distance(df, '8', '9')
    df['Body_Size'] = calc_distance(df, '3', '1')
    
    # Angles
    v_5_4 = get_vec(df, '5', '4')
    v_5_6 = get_vec(df, '5', '6')
    df['Angle_InL_deg'] = 360.0 - angle_between(v_5_4, v_5_6)

    v_4_1 = get_vec(df, '4', '1')
    v_4_5 = get_vec(df, '4', '5')
    df['Angle_OutL_deg'] = angle_between(v_4_1, v_4_5)

    v_8_7 = get_vec(df, '8', '7')
    v_8_9 = get_vec(df, '8', '9')
    df['Angle_InR_deg'] = angle_between(v_8_7, v_8_9)

    v_7_1 = get_vec(df, '7', '1')
    v_7_8 = get_vec(df, '7', '8')
    df['Angle_OutR_deg'] = 360.0 - angle_between(v_7_1, v_7_8)

    # Angular Velocities
    angle_cols = ['Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg']
    for col in angle_cols:
        vel_col = col.replace('Angle_', 'AngVel_')
        delta = df.groupby('TrackID')[col].diff()
        delta = (delta + 180) % 360 - 180 # Wrap around 360 safely
        df[vel_col] = delta.abs() * CONFIG['FPS']

    # Sudden Orientation Change (4-Frame Bin)
    if all(c in df.columns for c in ['X1', 'Y1', 'X3', 'Y3']):
        df['Orientation_Deg'] = np.degrees(np.arctan2(df['Y1'] - df['Y3'], df['X1'] - df['X3']))
        df['Frame_Diff_4'] = df.groupby('TrackID')['Frame'].diff(periods=4)
        delta_orient = df.groupby('TrackID')['Orientation_Deg'].diff(periods=4)
        df['Delta_Orient'] = (delta_orient + 180) % 360 - 180
        df.loc[df['Frame_Diff_4'] != 4, 'Delta_Orient'] = np.nan
        df['Flag_Turn_4F'] = df['Delta_Orient'].abs() > CONFIG['TURN_THRESH']
    else:
        df['Flag_Turn_4F'] = False

    # BP0 Sudden Velocity Change (4-Frame Window)
    if all(c in df.columns for c in ['X0', 'Y0']):
        # Step 1: Calculate frame-to-frame speed of BP0
        df['BP0_dx'] = df.groupby('TrackID')['X0'].diff()
        df['BP0_dy'] = df.groupby('TrackID')['Y0'].diff()
        df['BP0_Speed'] = np.sqrt(df['BP0_dx']**2 + df['BP0_dy']**2)
        
        # Step 2: Calculate the change in speed (acceleration) over a 4-frame window
        df['BP0_Accel_4F'] = df.groupby('TrackID')['BP0_Speed'].diff(periods=4).abs()
        
        # Step 3: Flag if > 98th percentile
        q98_bp0 = df['BP0_Accel_4F'].quantile(0.98)
        df['Flag_BP0_Accel'] = df['BP0_Accel_4F'] > q98_bp0
    else:
        df['Flag_BP0_Accel'] = False

    # -------------------------------------------------------------------------
    # 2. Applying 98th Percentile Flags
    # -------------------------------------------------------------------------
    
    # 1. Body Size
    q98_body = df['Body_Size'].quantile(0.98)
    df['Flag_BodySize_98'] = df['Body_Size'] > q98_body
    
    # 2. Segment Distances
    df['Flag_Dist_98'] = False
    for col in ['Dist_4_5', 'Dist_5_6', 'Dist_7_8', 'Dist_8_9']:
        q98 = df[col].quantile(0.98)
        df['Flag_Dist_98'] = df['Flag_Dist_98'] | (df[col] > q98)
        
    # 4. Angles and Angular Velocities
    df['Flag_Angle_98'] = False
    for col in angle_cols + [c.replace('Angle_', 'AngVel_') for c in angle_cols]:
        q98 = df[col].quantile(0.98)
        df['Flag_Angle_98'] = df['Flag_Angle_98'] | (df[col] > q98)

    # Master Flag (True if ANY condition is met)
    df['Is_Outlier'] = (
        df['Flag_BodySize_98'] | 
        df['Flag_Dist_98'] | 
        df['Flag_Turn_4F'] | 
        df['Flag_Angle_98'] | 
        df['Flag_BP0_Accel']
    )

    # -------------------------------------------------------------------------
    # 3. Output Preparation
    # -------------------------------------------------------------------------
    
    # Define explicitly which engineered columns to save
    feature_cols = [
        'Frame', 'TrackID',
        'Body_Size', 'Dist_4_5', 'Dist_5_6', 'Dist_7_8', 'Dist_8_9',
        'Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg',
        'AngVel_InL_deg', 'AngVel_OutL_deg', 'AngVel_InR_deg', 'AngVel_OutR_deg',
        'Orientation_Deg', 'Delta_Orient', 'BP0_Speed', 'BP0_Accel_4F'
    ]
    
    flag_cols = [
        'Flag_BodySize_98', 'Flag_Dist_98', 'Flag_Turn_4F', 
        'Flag_Angle_98', 'Flag_BP0_Accel', 'Is_Outlier'
    ]
    
    # Filter to ensure we only try to save columns that successfully generated
    final_cols = [c for c in feature_cols + flag_cols if c in df.columns]
    
    out_path = os.path.join(out_dir, os.path.basename(pkl_file))
    # Drop all the raw X/Y coordinates and save only features & flags
    df[final_cols].to_pickle(out_path)

    # Return statistics to print to the user
    return {
        'file': os.path.basename(pkl_file), 
        'total': len(df), 
        'bad_body': df['Flag_BodySize_98'].sum(),
        'bad_dist': df['Flag_Dist_98'].sum(),
        'bad_turn': df['Flag_Turn_4F'].sum(),
        'bad_angl': df['Flag_Angle_98'].sum(),
        'bad_bp0': df['Flag_BP0_Accel'].sum(),
        'total_outliers': df['Is_Outlier'].sum()
    }

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    pkl_files = sorted(glob.glob(os.path.join(args.input_dir, "*.pkl")))
    if not pkl_files:
        print(f"Error: No .pkl files found in {args.input_dir}")
        return
        
    print(f"Found {len(pkl_files)} tracking files.")
    print("Flagging 98th percentile outliers and tracking jitter...\n")
    
    tasks = [(f, args.out_dir) for f in pkl_files]
    
    stats = {
        'total': 0, 'bad_body': 0, 'bad_dist': 0, 
        'bad_turn': 0, 'bad_angl': 0, 'bad_bp0': 0, 'outliers': 0
    }
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for res in tqdm(executor.map(worker_flag_chunk, tasks), total=len(tasks), desc="Flagging Outliers"):
            if res:
                for k in stats.keys():
                    stats[k] += res[k]
                
    if stats['total'] > 0:
        pct_outliers = (stats['outliers'] / stats['total']) * 100
        print("\n" + "="*50)
        print(" FILTRATION SUMMARY (DATA FLAGGED)")
        print("="*50)
        print(f"Total Frames Processed:   {stats['total']:,}")
        print(f"Body Size Exceptions:     {stats['bad_body']:,}")
        print(f"Limb Dist Exceptions:     {stats['bad_dist']:,}")
        print(f"4-Frame Sudden Turns:     {stats['bad_turn']:,}")
        print(f"Angle/Velocity Exceptions:{stats['bad_angl']:,}")
        print(f"BP0 Acceleration Glitches:{stats['bad_bp0']:,}")
        print("-" * 50)
        print(f"Total Frames Flagged:     {stats['outliers']:,} ({pct_outliers:.2f}%)")
        print(f"Flagged Data Saved To:    {args.out_dir}")
        print("="*50)
    else:
        print("No valid data processed.")

if __name__ == "__main__":
    main()