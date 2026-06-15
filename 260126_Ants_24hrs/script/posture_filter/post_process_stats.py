"""
Statistically analyzes merged tracking data for:
1. Missing body points per track.
2. Body size distribution & sudden orientation changes.
3. Specific body segment distances (4-5, 5-6, 7-8, 8-9).
4. Joint Angles (Inner Left/Right, Outer Left/Right).
Uses Multiprocessing to process chunks in parallel and logs detailed frame data to CSVs.
"""
import os
import glob
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

def parse_args():
    p = argparse.ArgumentParser(description="Statistical post-processing of merged tracking data.")
    p.add_argument('--input_dir', default="../results/post_process/frame_merge", help='Directory with merged .pkl files')
    p.add_argument('--out_dir', default="../results/post_process/stat_inspect", help='Output directory for stats reports and CSV logs')
    p.add_argument('--workers', type=int, default=50, help='Number of CPU cores to use for parallel processing')
    p.add_argument('--turn_thresh', type=float, default=45.0, help='Degrees threshold to flag a sudden orientation change')
    return p.parse_args()

def calc_distance(df, bp_a, bp_b):
    """Calculates Euclidean distance between two bodypoints."""
    xa, ya = f'X{bp_a}', f'Y{bp_a}'
    xb, yb = f'X{bp_b}', f'Y{bp_b}'
    if all(col in df.columns for col in [xa, ya, xb, yb]):
        return np.sqrt((df[xa] - df[xb])**2 + (df[ya] - df[yb])**2)
    return np.full(len(df), np.nan)

def get_vec(df, bp_from, bp_to):
    """Calculates 2D vectors between two bodypoints."""
    xa, ya = f'X{bp_from}', f'Y{bp_from}'
    xb, yb = f'X{bp_to}', f'Y{bp_to}'
    
    if all(col in df.columns for col in [xa, ya, xb, yb]):
        dx = df[xb] - df[xa]
        dy = df[yb] - df[ya]
        return np.column_stack([dx.to_numpy(), dy.to_numpy()])
    return np.full((len(df), 2), np.nan)

def angle_between(v1, v2):
    """Calculates the angle between two sets of 2D vectors in degrees."""
    ang1 = np.arctan2(v1[:, 1], v1[:, 0])
    ang2 = np.arctan2(v2[:, 1], v2[:, 0])
    ddeg = (np.degrees(ang2 - ang1) + 360.0) % 360.0
    l1 = np.linalg.norm(v1, axis=1)
    l2 = np.linalg.norm(v2, axis=1)
    bad = (l1 == 0) | (l2 == 0) | np.isnan(ang1) | np.isnan(ang2)
    ddeg[bad] = np.nan
    return ddeg

def worker_process_chunk(args):
    """
    Worker function to process a single chunk:
    1. Loads the PKL.
    2. Calculates geometric features (Distances, Angles, Turns).
    3. Saves the processed frame-by-frame data to a CSV log.
    4. Returns aggregated track statistics for this chunk.
    """
    pkl_file, csv_out_dir, turn_thresh = args
    
    try:
        df = pd.read_pickle(pkl_file)
    except Exception:
        return pd.DataFrame()
        
    if df.empty:
        return pd.DataFrame()

    # =========================================================================
    # 1. FEATURE EXTRACTION
    # =========================================================================
    
    # A. Distances for Antenna/Leg segments
    df['Dist_4_5'] = calc_distance(df, '4', '5')
    df['Dist_5_6'] = calc_distance(df, '5', '6')
    df['Dist_7_8'] = calc_distance(df, '7', '8')
    df['Dist_8_9'] = calc_distance(df, '8', '9')
    
    # B. Body Size (Using BP 3 to BP 1 as main axis proxy)
    df['Body_Size'] = calc_distance(df, '3', '1')
    
    # C. Body Orientation (Angle of BP 3 -> BP 1)
    if all(c in df.columns for c in ['X1', 'Y1', 'X3', 'Y3']):
        df['Orientation_Deg'] = np.degrees(np.arctan2(df['Y1'] - df['Y3'], df['X1'] - df['X3']))
    else:
        df['Orientation_Deg'] = np.nan

    # D. Joint Angles (Inner/Outer, Left/Right)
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

    # E. Sudden Change in Orientation (4-Frame Window)
    df = df.sort_values(by=['TrackID', 'Frame']).reset_index(drop=True)
    df['Frame_Diff'] = df.groupby('TrackID')['Frame'].diff(periods=4)
    
    delta_angle = df.groupby('TrackID')['Orientation_Deg'].diff(periods=4)
    df['Delta_Angle'] = (delta_angle + 180) % 360 - 180
    df.loc[df['Frame_Diff'] != 4, 'Delta_Angle'] = np.nan
    df['Is_Sudden_Turn'] = df['Delta_Angle'].abs() > turn_thresh

    # =========================================================================
    # 2. LOG DATA TO CSV (For plotting downstream)
    # =========================================================================
    csv_name = os.path.basename(pkl_file).replace('.pkl', '.csv')
    csv_path = os.path.join(csv_out_dir, csv_name)
    
    # Drop the temporary Frame_Diff column before saving to keep it clean
    df.drop(columns=['Frame_Diff'], inplace=True, errors='ignore')
    df.to_csv(csv_path, index=False)

    # =========================================================================
    # 3. CHUNK STATISTICAL AGGREGATION
    # =========================================================================
    grouped = df.groupby('TrackID')
    stats_list = []
    
    for track_id, group in grouped:
        stats = {
            'TrackID': track_id,
            'Total_Frames': len(group)
        }
        
        # Missing Points Logic: Check if EITHER X or Y is missing
        for bp in range(10):
            x_col, y_col = f'X{bp}', f'Y{bp}'
            if x_col in group.columns and y_col in group.columns:
                stats[f'Missing_BP{bp}'] = group[[x_col, y_col]].isna().any(axis=1).sum()
            else:
                stats[f'Missing_BP{bp}'] = len(group)
            
        # Body Size Logic (Saving sums and valid counts for accurate global mean calculation)
        stats['Body_Size_Sum'] = group['Body_Size'].sum(skipna=True)
        stats['Body_Size_Max'] = group['Body_Size'].max(skipna=True)
        stats['Body_Size_Valid'] = group['Body_Size'].notna().sum()
        
        # Joint Distances
        for seg in ['4_5', '5_6', '7_8', '8_9']:
            col = f'Dist_{seg}'
            stats[f'{col}_Sum'] = group[col].sum(skipna=True)
            stats[f'{col}_Valid'] = group[col].notna().sum()
            
        # Joint Angles
        for ang in ['Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg']:
            stats[f'{ang}_Sum'] = group[ang].sum(skipna=True)
            stats[f'{ang}_Valid'] = group[ang].notna().sum()
            
        # Sudden Orientation Changes
        stats['Sudden_Turns_Count'] = group['Is_Sudden_Turn'].sum()
        
        stats_list.append(stats)

    return pd.DataFrame(stats_list)

def main():
    args = parse_args()
    
    # Directories setup
    csv_logs_dir = os.path.join(args.out_dir, "frame_csv_logs")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(csv_logs_dir, exist_ok=True)
    
    pkl_files = sorted(glob.glob(os.path.join(args.input_dir, "*.pkl")))
    if not pkl_files:
        print(f"No .pkl files found in {args.input_dir}")
        return

    print(f"Found {len(pkl_files)} chunk files.")
    print(f"Extracting features, saving CSV logs, and summarizing across {args.workers} CPU cores...\n")
    
    # Prepare Multiprocessing Tasks
    tasks = [(f, csv_logs_dir, args.turn_thresh) for f in pkl_files]
    
    # Run Process Pool
    chunk_summaries = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for res_df in tqdm(executor.map(worker_process_chunk, tasks), total=len(tasks), desc="Processing Chunks"):
            if not res_df.empty:
                chunk_summaries.append(res_df)
                
    if not chunk_summaries:
        print("No valid data was processed.")
        return

    # =========================================================================
    # 4. GLOBAL STATISTICAL AGGREGATION
    # =========================================================================
    print("\nAggregating global statistics per TrackID...")
    
    combined_summaries = pd.concat(chunk_summaries, ignore_index=True)
    g = combined_summaries.groupby('TrackID')
    
    final_stats = pd.DataFrame()
    final_stats['Total_Frames'] = g['Total_Frames'].sum()
    
    for i in range(10):
        final_stats[f'Missing_BP{i}'] = g[f'Missing_BP{i}'].sum()
        # Calculate the percentage of missing frames for this specific BP per TrackID
        final_stats[f'Pct_Missing_BP{i}'] = (final_stats[f'Missing_BP{i}'] / final_stats['Total_Frames']) * 100
        
    # Calculate True Global Means (Sum / Valid Count) to avoid skewing from missing data
    final_stats['Mean_Body_Size'] = g['Body_Size_Sum'].sum() / g['Body_Size_Valid'].sum().replace(0, np.nan)
    final_stats['Max_Body_Size'] = g['Body_Size_Max'].max()
    final_stats['Sudden_Turns_Count'] = g['Sudden_Turns_Count'].sum()
    
    for seg in ['4_5', '5_6', '7_8', '8_9']:
        # FIXED: Added 'Dist_' prefix to perfectly match the column name generated in the worker function
        final_stats[f'Mean_Dist_{seg}'] = g[f'Dist_{seg}_Sum'].sum() / g[f'Dist_{seg}_Valid'].sum().replace(0, np.nan)
        
    for ang in ['Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg']:
        final_stats[f'Mean_{ang}'] = g[f'{ang}_Sum'].sum() / g[f'{ang}_Valid'].sum().replace(0, np.nan)

    final_stats = final_stats.reset_index()

    # =========================================================================
    # 5. OUTPUT & REPORTING
    # =========================================================================
    out_csv = os.path.join(args.out_dir, "Track_Statistics_Summary.csv")
    final_stats.to_csv(out_csv, index=False)
    
    print("\n" + "="*50)
    print(" ANALYSIS REPORT SUMMARY")
    print("="*50)

    # Missing Body Points Spread
    print("\n--> Missing Body Points Spread (Global Average):")
    total_global_frames = final_stats['Total_Frames'].sum()
    for i in range(10):
        global_miss_rate = (final_stats[f'Missing_BP{i}'].sum() / total_global_frames) * 100
        print(f"  BP{i}: {global_miss_rate:.2f}% missing across all tracks")
    
    # Top 5 Largest Bodies (Requires at least 100 frames to avoid 1-frame glitches)
    robust_tracks = final_stats[final_stats['Total_Frames'] >= 100]
    if not robust_tracks.empty:
        largest = robust_tracks.nlargest(5, 'Mean_Body_Size')
        print("\n--> Top 5 Largest Ants (Mean Body Size > 100 frames):")
        print(largest[['TrackID', 'Total_Frames', 'Mean_Body_Size', 'Max_Body_Size']].to_string(index=False))
        
        # Top 5 Most Erratic (Most Sudden Turns)
        erratic = robust_tracks.nlargest(5, 'Sudden_Turns_Count')
        print(f"\n--> Top 5 Most Erratic Ants (> {args.turn_thresh} deg turn per 4 frames):")
        print(erratic[['TrackID', 'Total_Frames', 'Sudden_Turns_Count']].to_string(index=False))
    
    print(f"\nDetailed CSV logs saved to: {csv_logs_dir}")
    print(f"Global statistics saved to: {out_csv}")
    print("="*50)

if __name__ == "__main__":
    main()