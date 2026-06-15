"""
speed_cal.py

Helper module for trajectory tracking and speed calculation.
Refined logic: 
- No strict start-frame filtering.
- Global outlier detection (all bodypoints).
- Tracks Bodypoint 0 for velocity.
- Includes visualization tools.
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import math

# ==========================================
# DEFAULT CONFIGURATION
# ==========================================
DEFAULT_CONFIG = {
    'FPS': 24,                  # Frames Per Second
    'SCALE': 1.0,               # 1.0 = Pixels per second (or mm if inputs are mm)
    'MAX_BOX_DIAGONAL': 7500,   # Threshold for "Oversized" detection (px)
    'INTERPOLATION_LIMIT': 4,   # Max gap size to fill (frames)
    'QUANTILE_THRESH': 0.995     # Cutoff percentile for speed spikes
}

def load_data(filepath):
    """
    Loads the pickle file and ensures Frame column is numeric.
    """
    print(f"Loading data from: {filepath}...")
    try:
        with open(filepath, "rb") as f:
            df = pickle.load(f)
        
        # Ensure Frame is numeric and sort
        df['Frame'] = pd.to_numeric(df['Frame'], errors='coerce')
        df = df.sort_values(by=['TrackID', 'Bodypoint', 'Frame'])
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return pd.DataFrame()

def process_tracking_pipeline(df, config=None):
    """
    Executes the cleaning and velocity calculation pipeline on a PER-FRAME basis.
    
    Pipeline Steps:
    1. GLOBAL SPATIAL FILTER: Use ALL bodypoints to check if Bounding Box > Threshold.
    2. SELECT BODYPOINT 0: Filter data to keep only Bodypoint 0.
    3. APPLY MASK: Nullify Bodypoint 0 coordinates if the global box was "Oversized".
    4. INTERPOLATION: Fill small gaps for Bodypoint 0.
    5. VELOCITY: Calculate speed of Bodypoint 0 frame-by-frame.
    6. OUTLIERS: Remove unrealistic speed spikes.
    
    Returns:
        DataFrame with columns: [TrackID, Frame, speed_mmps, X, Y]
    """
    if config is None:
        config = DEFAULT_CONFIG

    print("--- Starting Processing Pipeline ---")
    df = df.copy()

    # ====================================================
    # STEP 1: IDENTIFY OVERSIZED FRAMES (Using ALL Bodypoints)
    # ====================================================
    print("1. Detecting oversized bounding boxes (using all bodypoints)...")
    
    bbox = df.groupby(['TrackID', 'Frame'])[['X', 'Y']].agg(['min', 'max'])
    w = bbox['X']['max'] - bbox['X']['min']
    h = bbox['Y']['max'] - bbox['Y']['min']
    diag = np.sqrt(w**2 + h**2)

    oversized_mask = diag > config['MAX_BOX_DIAGONAL']
    bad_frames = oversized_mask[oversized_mask].reset_index()[['TrackID', 'Frame']]
    bad_frames['is_oversized'] = True
    
    print(f"   > Flagged {len(bad_frames)} frames as oversized.")

    # ====================================================
    # STEP 2: SELECT BODYPOINT 0
    # ====================================================
    print("2. Selecting Bodypoint 0 for trajectory tracking...")
    df_bp0 = df[df['Bodypoint'] == 0].copy()

    # ====================================================
    # STEP 3: APPLY OVERSIZED MASK TO BODYPOINT 0
    # ====================================================
    print("3. Masking Bodypoint 0 data in oversized frames...")
    
    df_bp0 = df_bp0.merge(bad_frames, on=['TrackID', 'Frame'], how='left')
    
    df_bp0['X_clean'] = df_bp0['X']
    df_bp0['Y_clean'] = df_bp0['Y']
    
    mask_rows = df_bp0['is_oversized'] == True
    df_bp0.loc[mask_rows, ['X_clean', 'Y_clean']] = np.nan
    
    print(f"   > Masked {mask_rows.sum()} Bodypoint 0 points.")

    # ====================================================
    # STEP 4: INTERPOLATION
    # ====================================================
    print(f"4. Interpolating gaps (Limit: {config['INTERPOLATION_LIMIT']} frames)...")

    def fill_gaps(group):
        if group['X_clean'].isna().all():
            return group

        min_f, max_f = group['Frame'].min(), group['Frame'].max()
        full_idx = np.arange(min_f, max_f + 1)
        
        g_indexed = group.set_index('Frame').reindex(full_idx)
        g_indexed['TrackID'] = g_indexed['TrackID'].ffill().bfill()
        
        limit = config['INTERPOLATION_LIMIT']
        g_indexed['X_clean'] = g_indexed['X_clean'].interpolate(method='linear', limit=limit, limit_area='inside')
        g_indexed['Y_clean'] = g_indexed['Y_clean'].interpolate(method='linear', limit=limit, limit_area='inside')
        
        return g_indexed.reset_index().rename(columns={'index': 'Frame'})

    df_interpolated = df_bp0.groupby('TrackID', group_keys=False).apply(fill_gaps)
    
    if 'index' in df_interpolated.columns:
        df_interpolated = df_interpolated.rename(columns={'index': 'Frame'})

    # ====================================================
    # STEP 5: CALCULATE VELOCITY (FRAME LEVEL)
    # ====================================================
    print("5. Calculating frame-by-frame velocity for Bodypoint 0...")
    
    df_interpolated = df_interpolated.sort_values(['TrackID', 'Frame'])
    
    df_interpolated['prev_TrackID'] = df_interpolated['TrackID'].shift(1)
    df_interpolated['prev_Frame'] = df_interpolated['Frame'].shift(1)
    df_interpolated['prev_X'] = df_interpolated['X_clean'].shift(1)
    df_interpolated['prev_Y'] = df_interpolated['Y_clean'].shift(1)

    dx = df_interpolated['X_clean'] - df_interpolated['prev_X']
    dy = df_interpolated['Y_clean'] - df_interpolated['prev_Y']
    distance_px = np.sqrt(dx**2 + dy**2)

    valid_step = (df_interpolated['TrackID'] == df_interpolated['prev_TrackID']) & \
                 (df_interpolated['Frame'] == df_interpolated['prev_Frame'] + 1)
    
    df_interpolated['speed_mmps'] = np.where(valid_step, distance_px * config['SCALE'] * config['FPS'], np.nan)

    # ====================================================
    # STEP 6: REMOVE SPIKES
    # ====================================================
    print(f"6. Removing outliers (Threshold: {config['QUANTILE_THRESH']})...")
    
    def get_cutoff(x):
        return x.quantile(config['QUANTILE_THRESH'])
    
    track_thresholds = df_interpolated.groupby('TrackID')['speed_mmps'].transform(get_cutoff)
    
    spike_mask = df_interpolated['speed_mmps'] > track_thresholds
    df_interpolated.loc[spike_mask, 'speed_mmps'] = np.nan
    
    print(f"   Removed {spike_mask.sum()} outlier points.")

    final_df = df_interpolated[['TrackID', 'Frame', 'speed_mmps', 'X_clean', 'Y_clean']].copy()
    final_df = final_df.rename(columns={'X_clean': 'X', 'Y_clean': 'Y'})
    
    return final_df

# ==========================================
# 7. ANALYSIS & PLOTTING FUNCTIONS
# ==========================================

def get_best_tracks(df, top_n=8):
    """
    Identifies the best tracks based on data quality (number of valid velocity points).
    """
    # Count non-NaN speed entries per track
    counts = df.groupby('TrackID')['speed_mmps'].count()
    best_ids = counts.sort_values(ascending=False).head(top_n).index.tolist()
    return best_ids

def plot_velocity_grid(df, track_ids=None):
    """
    Plots the speed profile for the specified Track IDs in a grid layout.
    Default: Plots the top 8 tracks if track_ids is None.
    """
    if track_ids is None:
        track_ids = get_best_tracks(df, top_n=8)
    
    if not track_ids:
        print("No tracks available to plot.")
        return

    num_plots = len(track_ids)
    cols = 4
    rows = math.ceil(num_plots / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows), sharex=True, constrained_layout=True)
    
    # Handle single plot case (axes is not a list)
    if num_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i, tid in enumerate(track_ids):
        ax = axes[i]
        track_data = df[df['TrackID'] == tid].sort_values('Frame')
        
        # Plot Speed
        ax.plot(track_data['Frame'], track_data['speed_mmps'], 
                color='teal', linewidth=1, alpha=0.9, label='Speed')
        
        # Plot Moving Average for cleaner visualization
        window = 12 # approx 0.5 sec
        if len(track_data) > window:
             ax.plot(track_data['Frame'], track_data['speed_mmps'].rolling(window=window).mean(), 
                     color='orange', linewidth=1.5, label='Avg (0.5s)')

        ax.set_title(f"Track ID: {tid}", fontsize=12, fontweight='bold')
        ax.set_ylabel("Speed (px/s)")
        ax.grid(True, linestyle=':', alpha=0.5)
        
        if i == 0:
            ax.legend(loc='upper right', fontsize='small')

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.suptitle("Velocity Profiles: Top 8 Tracks (Bodypoint 0)", fontsize=16)
    plt.xlabel("Frame")
    plt.show()

# ==========================================
# MAIN EXECUTION (FOR TESTING)
# ==========================================
# if __name__ == "__main__":
#     TEST_FILE = "../data/new_numpy_chunk000_right1000.pkl"
    
#     if os.path.exists(TEST_FILE):
#         df_raw = load_data(TEST_FILE)
        
#         # 1. Process
#         result_df = process_tracking_pipeline(df_raw, DEFAULT_CONFIG)
        
#         # 2. Get Best 8 Tracks
#         best_ids = get_best_tracks(result_df, top_n=8)
#         print(f"\nBest 8 Tracks detected: {best_ids}")
        
#         # 3. Plot
#         plot_velocity_grid(result_df, best_ids)
#     else:
#         print("Test file not found.")