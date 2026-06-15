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

CONFIG = {
    'FPS': 24,
    'BP_CENTER': '0',
    'BP_REF': '1',
    'BP_ANT_L': ['4', '5', '6'],
    'BP_ANT_R': ['7', '8', '9']
}

def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate antenna velocity across all ants for 50 pulses.")
    parser.add_argument('--input_dir', required=True)
    parser.add_argument('--stim_csv', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--workers', type=int, default=16)
    return parser.parse_args()

def get_vec(df, bp_from, bp_to):
    dx = df[f'X_{bp_to}'] - df[f'X_{bp_from}']
    dy = df[f'Y_{bp_to}'] - df[f'Y_{bp_from}']
    return dx, dy

def calc_angle(dx1, dy1, dx2, dy2):
    dot = dx1*dx2 + dy1*dy2
    mag1 = np.sqrt(dx1**2 + dy1**2)
    mag2 = np.sqrt(dx2**2 + dy2**2)
    return np.degrees(np.arccos(np.clip(dot / (mag1 * mag2 + 1e-8), -1.0, 1.0)))

def process_chunk(npy_path):
    try:
        data = np.load(npy_path, allow_pickle=True)
        df = pd.DataFrame(data)
        
        # Pivot BodyPoints to columns
        if 'BodyPoint' in df.columns:
            df = df.pivot_table(index=['Frame', 'TrackID'], columns='BodyPoint', values=['X', 'Y']).reset_index()
            df.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in df.columns]
            
        df = df.dropna(subset=[f'X_{CONFIG["BP_CENTER"]}', f'Y_{CONFIG["BP_CENTER"]}']).copy()
        df['Sec_Bin'] = df['Frame'] // CONFIG['FPS']
        
        # Vector math for antenna angles
        ref_dx, ref_dy = get_vec(df, CONFIG['BP_CENTER'], CONFIG['BP_REF'])
        angle_cols = []
        for side, joints in [('L', CONFIG['BP_ANT_L']), ('R', CONFIG['BP_ANT_R'])]:
            for j in joints:
                j_dx, j_dy = get_vec(df, CONFIG['BP_CENTER'], j)
                col = f'Angle_{side}_{j}'
                df[col] = calc_angle(ref_dx, ref_dy, j_dx, j_dy)
                angle_cols.append(col)
                
        # Calculate Angular Velocity
        df = df.sort_values(['TrackID', 'Frame'])
        vel_cols = []
        for col in angle_cols:
            v_col = col.replace('Angle_', 'AngVel_')
            df[v_col] = df.groupby('TrackID')[col].diff().abs() * CONFIG['FPS']
            vel_cols.append(v_col)
            
        # Average velocity across all joints
        df['Avg_Total_Vel'] = df[vel_cols].mean(axis=1)
        
        # Aggregate to 1-second bins per track
        sec_df = df.groupby(['TrackID', 'Sec_Bin'])['Avg_Total_Vel'].mean().reset_index()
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
            
    if not results: return
    full_df = pd.concat(results, ignore_index=True)
    
    WINDOW_SEC = 5 * 60
    pulse_records = []
    
    for idx, row in stim_df.iterrows():
        p_sec = row['camframe'] // CONFIG['FPS']
        p_id = row['pulse_id']
        
        mask = (full_df['Sec_Bin'] >= p_sec - WINDOW_SEC) & (full_df['Sec_Bin'] <= p_sec + WINDOW_SEC)
        slice_df = full_df[mask].copy()
        if not slice_df.empty:
            slice_df['PulseID'] = p_id
            slice_df['Relative_Sec'] = slice_df['Sec_Bin'] - p_sec
            pulse_records.append(slice_df)
            
    if not pulse_records: return
    all_pulses_df = pd.concat(pulse_records, ignore_index=True)
    
    # Aggregation across all individuals
    print("Calculating Mean & SEM across all ants...")
    summary_df = all_pulses_df.groupby(['PulseID', 'Relative_Sec'])['Avg_Total_Vel'].agg(['mean', 'sem', 'count']).reset_index()
    summary_df = summary_df.dropna(subset=['mean'])
    
    unique_pulses = sorted(summary_df['PulseID'].unique())
    cols = 5
    rows = math.ceil(len(unique_pulses) / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(25, 4 * rows), sharex=True, sharey=True)
    axes = axes.flatten()
    
    for i, p_id in enumerate(unique_pulses):
        ax = axes[i]
        p_data = summary_df[summary_df['PulseID'] == p_id]
        
        if not p_data.empty:
            ax.plot(p_data['Relative_Sec'], p_data['mean'], color='darkviolet', linewidth=1.5)
            ax.fill_between(p_data['Relative_Sec'], 
                            p_data['mean'] - p_data['sem'], 
                            p_data['mean'] + p_data['sem'], 
                            color='darkviolet', alpha=0.2)
            ax.axvline(x=0, color='red', linestyle='--', alpha=0.7)
            
            duty = stim_df[stim_df['pulse_id'] == p_id]['duty_percent'].iloc[0]
            ax.set_title(f"Pulse {int(p_id)} ({duty}% Duty, n={int(p_data['count'].max())})", fontsize=10)
        
        if i % cols == 0: ax.set_ylabel("AngVel (Deg/s)")
        if i >= len(unique_pulses) - cols: ax.set_xlabel("Relative Time (s)")
        
    for j in range(len(unique_pulses), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle(f"Aggregate Antenna Response Across All Ants (Mean ± SEM) for {len(unique_pulses)} Pulses", fontsize=18, y=1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "AllAnts_Antenna_Velocity_Grid.png"), dpi=300, bbox_inches='tight')
    
    summary_df.to_csv(os.path.join(args.out_dir, "Antenna_Pulse_Aggregation_Stats.csv"), index=False)
    print(f"Success! Visualizations saved to {args.out_dir}")

if __name__ == "__main__":
    main()