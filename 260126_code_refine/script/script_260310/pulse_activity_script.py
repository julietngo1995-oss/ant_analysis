import os
import glob
import argparse
import math
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

FPS = 24

def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate speed across all ants for 50 pulses.")
    parser.add_argument('--input_dir', required=True, help="Directory containing .npy files")
    parser.add_argument('--stim_csv', required=True, help="Path to Stim CSV")
    parser.add_argument('--out_dir', required=True, help="Output directory")
    parser.add_argument('--workers', type=int, default=16, help="CPU cores")
    return parser.parse_args()

def process_chunk(npy_path):
    """Processes a single file to extract 1-second binned speed."""
    try:
        data = np.load(npy_path, allow_pickle=True)
        df = pd.DataFrame(data)
        
        # Use BodyPoint 0 (head/center) for general activity
        if 'BodyPoint' in df.columns:
            df = df[df['BodyPoint'] == '0'].copy()
            
        df = df.dropna(subset=['X', 'Y', 'Frame', 'TrackID'])
        df['X'] = pd.to_numeric(df['X'], errors='coerce')
        df['Y'] = pd.to_numeric(df['Y'], errors='coerce')
        df['Sec_Bin'] = df['Frame'] // FPS
        
        # Calculate per-frame speed
        df = df.sort_values(['TrackID', 'Frame'])
        df['dx'] = df.groupby('TrackID')['X'].diff()
        df['dy'] = df.groupby('TrackID')['Y'].diff()
        df['Speed'] = np.sqrt(df['dx']**2 + df['dy']**2)
        
        # Aggregate to 1-second bins per track
        sec_df = df.groupby(['TrackID', 'Sec_Bin']).agg({'Speed': 'mean'}).reset_index()
        sec_df = sec_df.rename(columns={'Speed': 'Avg_Speed_px_frame'})
        return sec_df
    except Exception:
        return None

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    stim_df = pd.read_csv(args.stim_csv)
    
    npy_files = glob.glob(os.path.join(args.input_dir, "*.npy"))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_chunk, f): f for f in npy_files}
        for future in tqdm(as_completed(futures), total=len(npy_files), desc="Loading Data"):
            res = future.result()
            if res is not None: results.append(res)
            
    if not results:
        print("No valid data loaded.")
        return
        
    full_df = pd.concat(results, ignore_index=True)
    
    # Slice +/- 5 minutes around each of the 50 pulses
    WINDOW_SEC = 5 * 60
    pulse_records = []
    
    for idx, row in stim_df.iterrows():
        p_sec = row['camframe'] // FPS
        strength = row['duty_percent']
        p_id = row['pulse_id']
        
        mask = (full_df['Sec_Bin'] >= p_sec - WINDOW_SEC) & (full_df['Sec_Bin'] <= p_sec + WINDOW_SEC)
        slice_df = full_df[mask].copy()
        
        if not slice_df.empty:
            slice_df['PulseID'] = p_id
            slice_df['Pulse_Strength'] = strength
            slice_df['Relative_Sec'] = slice_df['Sec_Bin'] - p_sec
            pulse_records.append(slice_df)
            
    if not pulse_records:
        print("No tracking data found in any pulse windows.")
        return
        
    all_pulses_df = pd.concat(pulse_records, ignore_index=True)
    
    # AGGREGATION ACROSS ALL ANTS: Calculate Mean and SEM per second per pulse
    print("Aggregating Mean & SEM across all individuals...")
    summary_df = all_pulses_df.groupby(['PulseID', 'Relative_Sec'])['Avg_Speed_px_frame'].agg(['mean', 'sem', 'count']).reset_index()
    summary_df = summary_df.dropna(subset=['mean'])
    
    # PLOTTING: 50 Pulses Grid
    unique_pulses = sorted(summary_df['PulseID'].unique())
    num_pulses = len(unique_pulses)
    cols = 5
    rows = math.ceil(num_pulses / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(25, 4 * rows), sharex=True, sharey=True)
    axes = axes.flatten()
    
    for i, p_id in enumerate(unique_pulses):
        ax = axes[i]
        p_data = summary_df[summary_df['PulseID'] == p_id]
        
        if not p_data.empty:
            # Plot Mean response
            ax.plot(p_data['Relative_Sec'], p_data['mean'], color='teal', linewidth=1.5, label='Mean')
            # Fill SEM (Standard Error of Mean)
            ax.fill_between(p_data['Relative_Sec'], 
                            p_data['mean'] - p_data['sem'], 
                            p_data['mean'] + p_data['sem'], 
                            color='teal', alpha=0.2)
            
            ax.axvline(x=0, color='red', linestyle='--', alpha=0.7)
            duty = stim_df[stim_df['pulse_id'] == p_id]['duty_percent'].iloc[0]
            ant_count = p_data['count'].max()
            ax.set_title(f"Pulse {int(p_id)} ({duty}% Duty, n={int(ant_count)})", fontsize=10)
        
        if i % cols == 0: ax.set_ylabel("Speed (px/frame)")
        if i >= num_pulses - cols: ax.set_xlabel("Relative Time (s)")
        
    # Hide extra axes
    for j in range(num_pulses, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle(f"Aggregate Response Across All Ants for {num_pulses} Pulses (Mean ± SEM)", fontsize=18, y=1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "AllAnts_Pulse_Aggregation_Grid.png"), dpi=300, bbox_inches='tight')
    
    # Save the summary data
    summary_df.to_csv(os.path.join(args.out_dir, "Pulse_Aggregation_Stats.csv"), index=False)
    print(f"Success! Aggregated plots saved to {args.out_dir}")

if __name__ == "__main__":
    main()