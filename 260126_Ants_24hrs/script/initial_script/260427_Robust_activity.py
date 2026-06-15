"""
Analyzes wide-format tracking data for Tickling, Sleep, and Wake behaviors.
Includes robust cleaning, continuous tickle filtering (>1s), and frame-to-frame velocity.
"""
import sys
import os
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from scipy.signal import savgol_filter, find_peaks

# Multiprocessing safety
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CONFIG = {
    'FPS': 28,                      
    'BP_CENTER': '0',               
    'BIN_SIZE_SEC': 1 / 28.0,       
    
    # Cleaning
    'FILTER_QUANTILE': 0.90,        
    'MAX_INTERP_FRAMES': 28,        

    # Behavioral Thresholds
    'STABLE_SPEED_MAX': 100.0,      
    'MIN_SWEEP_ANGLE': 10.0,        
    'TICKLING_WINDOW_SEC': 1.0,     
    'TICKLING_SWEEP_THRESH': 4,     
    'MIN_CONTINUOUS_TICKLE_SEC': 1.0, 

    # Sleep Criteria (based on standard ant behavior)
    'SLEEP_SPEED_MAX': 50.0,        
    'SLEEP_VELOCITY_MAX': 60.0,     
    'MIN_CONTINUOUS_SLEEP_SEC': 1.0, 
    
    'CHUNK_MINUTES': 30             
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_csv', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--start_time', type=float, default=None)
    p.add_argument('--end_time', type=float, default=None)
    return p.parse_args()

# ==============================================================================
# HELPERS
# ==============================================================================
def get_vec(df, bp_from, bp_to):
    cx_to, cx_from = f'X_{bp_to}', f'X_{bp_from}'
    cy_to, cy_from = f'Y_{bp_to}', f'Y_{bp_from}'
    if cx_to not in df.columns: cx_to, cx_from = cx_to.lower(), cx_from.lower()
    if cy_to not in df.columns: cy_to, cy_from = cy_to.lower(), cy_from.lower()
    if cx_to not in df.columns: return np.full((len(df), 2), np.nan)
    return np.column_stack([(df[cx_to] - df[cx_from]).values, (df[cy_to] - df[cy_from]).values])

def angle_between(v1, v2):
    ang1, ang2 = np.arctan2(v1[:, 1], v1[:, 0]), np.arctan2(v2[:, 1], v2[:, 0])
    ddeg = (np.degrees(ang2 - ang1) + 360.0) % 360.0
    bad = (np.linalg.norm(v1, axis=1) == 0) | (np.linalg.norm(v2, axis=1) == 0) | np.isnan(ang1) | np.isnan(ang2)
    ddeg[bad] = np.nan
    return ddeg

# ==============================================================================
# PIPELINE
# ==============================================================================
def process_data(df, base_frame=None):
    df = df.sort_values(['Global_Frame']).drop_duplicates(subset=['Global_Frame']).copy()
    
    # 1. CLEANING
    f_min, f_max = df['Global_Frame'].min(), df['Global_Frame'].max()
    df = df.set_index('Global_Frame').reindex(np.arange(f_min, f_max + 1)).reset_index()
    
    x_cols = [c for c in df.columns if c.startswith(('X_', 'x_'))]
    y_cols = [c for c in df.columns if c.startswith(('Y_', 'y_'))]
    coord_cols = x_cols + y_cols
    
    # Skip missing antenna points
    for pts in [['4','5','6'], ['7','8','9']]:
        cols = [c for c in [f'X_{p}' for p in pts] + [f'Y_{p}' for p in pts] if c in df.columns]
        if cols: df.loc[df[cols].isna().any(axis=1), coord_cols] = np.nan

    # Size and Jump Filters
    min_x, max_x = df[x_cols].min(axis=1), df[x_cols].max(axis=1)
    min_y, max_y = df[y_cols].min(axis=1), df[y_cols].max(axis=1)
    df.loc[np.sqrt((max_x-min_x)**2 + (max_y-min_y)**2) > 1000.0, coord_cols] = np.nan

    bp0_x = next((c for c in [f'X_{CONFIG["BP_CENTER"]}', f'x_{CONFIG["BP_CENTER"]}'] if c in df.columns), None)
    bp0_y = next((c for c in [f'Y_{CONFIG["BP_CENTER"]}', f'y_{CONFIG["BP_CENTER"]}'] if c in df.columns), None)
    if bp0_x:
        dist_prev = np.sqrt(df[bp0_x].diff()**2 + df[bp0_y].diff()**2)
        dist_next = np.sqrt(df[bp0_x].diff(periods=-1)**2 + df[bp0_y].diff(periods=-1)**2)
        cutoff = dist_prev.quantile(CONFIG['FILTER_QUANTILE'])
        df.loc[(dist_prev > cutoff) & (dist_next > cutoff), coord_cols] = np.nan

    df[coord_cols] = df[coord_cols].interpolate(method='linear', limit=CONFIG['MAX_INTERP_FRAMES'])

    # 2. CALCULATION
    if base_frame is None: base_frame = df['Global_Frame'].min()
    df['Time_Sec'] = (df['Global_Frame'] - base_frame) / CONFIG['FPS']
    
    if bp0_x: df['Frame_Speed'] = np.sqrt(df[bp0_x].diff()**2 + df[bp0_y].diff()**2) * CONFIG['FPS']
    
    df['Angle_InL_deg'] = 360.0 - angle_between(get_vec(df,'5','4'), get_vec(df,'5','6'))
    df['Angle_OutL_deg'] = angle_between(get_vec(df,'4','1'), get_vec(df,'4','5'))
    df['Angle_InR_deg'] = angle_between(get_vec(df,'8','7'), get_vec(df,'8','9'))
    df['Angle_OutR_deg'] = 360.0 - angle_between(get_vec(df,'7','1'), get_vec(df,'7','8'))
    
    angle_cols = ['Angle_InL_deg', 'Angle_InR_deg', 'Angle_OutL_deg', 'Angle_OutR_deg']
    for col in angle_cols:
        v_col = col.replace('Angle_', 'AngVel_')
        df[v_col] = ((df[col].diff() + 180) % 360 - 180).abs() * CONFIG['FPS']

    # 3. SWEEP RATE & ANNOTATION
    window = int(CONFIG['FPS'] * CONFIG['TICKLING_WINDOW_SEC'])
    for col in angle_cols:
        unwrapped = np.degrees(np.unwrap(np.radians(df[col].ffill().fillna(0))))
        smoothed = savgol_filter(unwrapped, 7, 3) if len(df) > 7 else unwrapped
        p, _ = find_peaks(smoothed, prominence=CONFIG['MIN_SWEEP_ANGLE'])
        v, _ = find_peaks(-smoothed, prominence=CONFIG['MIN_SWEEP_ANGLE'])
        revs = np.zeros(len(df)); revs[p] = 1; revs[v] = 1
        df[f'{col}_SweepRate'] = pd.Series(revs).rolling(window, min_periods=1).sum()

    df['Sweep_Rate_Left'] = df['Angle_InL_deg_SweepRate'] + df['Angle_OutL_deg_SweepRate']
    df['Sweep_Rate_Right'] = df['Angle_InR_deg_SweepRate'] + df['Angle_OutR_deg_SweepRate']

    # 4. BINNING & STATES
    df['Time_Bin'] = np.floor(df['Time_Sec'] / CONFIG['BIN_SIZE_SEC'] + 1e-9) * CONFIG['BIN_SIZE_SEC']
    agg = {'Frame_Speed': 'mean', 'Sweep_Rate_Left': 'max', 'Sweep_Rate_Right': 'max'}
    for c in angle_cols + [c.replace('Angle_', 'AngVel_') for c in angle_cols]: agg[c] = 'mean'
    
    b_df = df.groupby('Time_Bin').agg(agg).reset_index().rename(columns={'Frame_Speed': 'Avg_Speed'})
    vel_cols = [c.replace('Angle_', 'AngVel_') for c in angle_cols]
    b_df['Avg_Total_Vel'] = b_df[vel_cols].mean(axis=1)

    # State Logic
    # 4a. Tickling (Continuous >= 1s)
    tick_raw = (b_df['Avg_Speed'] < CONFIG['STABLE_SPEED_MAX']) & ((b_df['Sweep_Rate_Left'] >= CONFIG['TICKLING_SWEEP_THRESH']) | (b_df['Sweep_Rate_Right'] >= CONFIG['TICKLING_SWEEP_THRESH']))
    
    min_cont_tickle = int(CONFIG['MIN_CONTINUOUS_TICKLE_SEC'] / CONFIG['BIN_SIZE_SEC'])
    tick_blocks = (tick_raw != tick_raw.shift()).cumsum()
    b_df['Is_Tickling'] = tick_raw & (tick_raw.groupby(tick_blocks).transform('size') >= min_cont_tickle)
    
    # 4b. Sleep (Continuous >= 1s, overriden by Tickling)
    sleep_raw = (b_df['Avg_Speed'] < CONFIG['SLEEP_SPEED_MAX']) & (b_df['Avg_Total_Vel'] < CONFIG['SLEEP_VELOCITY_MAX']) & (~b_df['Is_Tickling'])
    
    min_cont_sleep = int(CONFIG['MIN_CONTINUOUS_SLEEP_SEC'] / CONFIG['BIN_SIZE_SEC'])
    sleep_blocks = (sleep_raw != sleep_raw.shift()).cumsum()
    b_df['Is_Sleep'] = sleep_raw & (sleep_raw.groupby(sleep_blocks).transform('size') >= min_cont_sleep)
    
    # 4c. Wake
    b_df['Is_Wake'] = ~b_df['Is_Sleep'] & ~b_df['Is_Tickling']
    
    b_df['State'] = np.select([b_df['Is_Tickling'], b_df['Is_Sleep']], ['Tickling', 'Sleep'], default='Wake')
    return b_df

def _worker_plot(args):
    c_df, s_min, e_min, out_dir, bin_size, thresh = args
    fig, axes = plt.subplots(10, 1, sharex=True, figsize=(12, 20))
    fig.suptitle(f"Minutes {s_min}-{e_min}", fontsize=16, fontweight='bold')
    
    axes[0].plot(c_df['Time_Bin'], c_df['Avg_Speed'], color='black')
    cols = ['Angle_InL_deg', 'Angle_InR_deg', 'Angle_OutL_deg', 'Angle_OutR_deg']
    colors = ['#1f77b4', '#ff7f0e', '#1f77b4', '#ff7f0e']
    for i, c in enumerate(cols):
        axes[i+1].plot(c_df['Time_Bin'], c_df[c], color=colors[i])
        axes[i+5].plot(c_df['Time_Bin'], c_df[c.replace('Angle_','AngVel_')], color=colors[i])
    
    axes[9].plot(c_df['Time_Bin'], c_df['Sweep_Rate_Left'], color='#1f77b4', label='Sweeps L')
    axes[9].plot(c_df['Time_Bin'], c_df['Sweep_Rate_Right'], color='#ff7f0e', label='Sweeps R')
    axes[9].axhline(y=thresh, linestyle="--", color="red")
    
    for ax in axes:
        ax.fill_between(c_df['Time_Bin'], 0, 1, where=c_df['Is_Tickling'], facecolor="gold", alpha=0.3, transform=ax.get_xaxis_transform())
        ax.fill_between(c_df['Time_Bin'], 0, 1, where=c_df['Is_Sleep'], facecolor="lightblue", alpha=0.3, transform=ax.get_xaxis_transform())
    
    plt.tight_layout(); plt.subplots_adjust(top=0.96)
    fig.savefig(os.path.join(out_dir, f"Plot_{s_min}m.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)

def main():
    args = parse_args(); df = pd.read_csv(args.input_csv)
    if "Track[ID]" in args.out_dir: args.out_dir = args.out_dir.replace("Track[ID]", f"Track{df['TrackID'].iloc[0]}")
    os.makedirs(args.out_dir, exist_ok=True)
    
    base = df['Global_Frame'].min()
    df['T'] = (df['Global_Frame'] - base) / CONFIG['FPS']
    if args.start_time: df = df[df['T'] >= args.start_time]
    if args.end_time: df = df[df['T'] <= args.end_time]
    
    b_df = process_data(df.drop(columns=['T']), base_frame=base)
    b_df.to_csv(os.path.join(args.out_dir, "Behavioral_Results.csv"), index=False)
    
    chunk = CONFIG['CHUNK_MINUTES'] * 60
    tasks = []
    for c in range(int(b_df['Time_Bin'].min() // chunk), int(b_df['Time_Bin'].max() // chunk) + 1):
        c_df = b_df[(b_df['Time_Bin'] >= c*chunk) & (b_df['Time_Bin'] < (c+1)*chunk)]
        if not c_df.empty: tasks.append((c_df, int(c*chunk/60), int((c+1)*chunk/60), args.out_dir, CONFIG['BIN_SIZE_SEC'], CONFIG['TICKLING_SWEEP_THRESH']))

    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        list(tqdm(exe.map(_worker_plot, tasks), total=len(tasks), desc="Plotting"))

if __name__ == "__main__": main()