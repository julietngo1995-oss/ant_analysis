import pandas as pd
import numpy as np
import glob
import os
import re
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
INPUT_DIR = '../260202_Reanalyze/data/cleaned_data/'
OUTPUT_DIR_CSV = '../260202_Reanalyze/results/csv/'
os.makedirs(OUTPUT_DIR_CSV, exist_ok=True)

OUTPUT_DETAILED_CSV = os.path.join(OUTPUT_DIR_CSV, 'movement_stats_per_file.csv')
OUTPUT_SUMMARY_CSV = os.path.join(OUTPUT_DIR_CSV, 'movement_stats_summary.csv')

# Time Logic
CUTOFF_TIMESTAMP_STR = "2024-01-17-16-00-00"
DATE_FORMAT = "%Y-%m-%d-%H-%M-%S"
TIMESTAMP_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

BIN_SIZE_FRAMES = 14     # 0.5 seconds
BIN_DURATION = 0.5       # Seconds
MOVEMENT_THRESHOLD_PX = 20.0  # Threshold (pixels per 0.5s) to define "Moving"

NUM_WORKERS = 16

# ==========================================
# 2. WORKER FUNCTION
# ==========================================
def process_file_movement(csv_path):
    try:
        filename = os.path.basename(csv_path)
        df = pd.read_csv(csv_path)
        if df.empty: return None

        # Standardize columns to lowercase
        df.columns = [c.lower() for c in df.columns]

        # --- COORDINATE SELECTION ---
        # Prioritize BP0 (Bodypart 0), fallback to mean centroid
        if 'bodypart' in df.columns and (df['bodypart'] == 'bp0').any():
            coords = df[df['bodypart'] == 'bp0'].copy()
        else:
            coords = df.groupby(['frame', 'trackid'])[['x', 'y']].mean().reset_index()
            
        coords = coords.sort_values(['trackid', 'frame'])
        
        # --- CALCULATE INSTANTANEOUS DISTANCE ---
        coords['prev_frame'] = coords.groupby('trackid')['frame'].shift(1)
        coords['dx'] = coords.groupby('trackid')['x'].diff()
        coords['dy'] = coords.groupby('trackid')['y'].diff()
        coords['step_dist'] = np.sqrt(coords['dx']**2 + coords['dy']**2)
        
        # Filter artifacts: reset distance to 0 if frame gap > 1
        coords.loc[(coords['frame'] - coords['prev_frame']) > 1, 'step_dist'] = 0
        coords['step_dist'] = coords['step_dist'].fillna(0)

        # --- BINNING (0.5s) ---
        start_frame = coords['frame'].min()
        coords['bin_id'] = (coords['frame'] - start_frame) // BIN_SIZE_FRAMES
        
        # Sum distance per bin
        bin_stats = coords.groupby(['trackid', 'bin_id'])['step_dist'].sum().reset_index(name='dist_bin')
        
        # Calculate Speed (pixels/second) for each bin
        bin_stats['speed_px_s'] = bin_stats['dist_bin'] / BIN_DURATION
        
        # --- METRICS CALCULATION ---
        # Only include bins where movement exceeds the threshold
        moving_bins = bin_stats[bin_stats['dist_bin'] > MOVEMENT_THRESHOLD_PX]
        
        results = []
        all_tracks = bin_stats['trackid'].unique()
        
        for tid in all_tracks:
            track_moving = moving_bins[moving_bins['trackid'] == tid]
            
            # Metric 1: Total Time of Movement
            move_time = len(track_moving) * BIN_DURATION
            
            # Metric 2: Median Speed (Calculated across active bins only)
            if len(track_moving) > 0:
                median_speed = track_moving['speed_px_s'].median()
            else:
                median_speed = 0.0
            
            results.append({
                'TrackID': tid,
                'Median_Speed_Moving': median_speed,
                'Total_Move_Time': move_time,
                'Filename': filename
            })
            
        return pd.DataFrame(results)
        
    except Exception as e:
        print(f"Error processing {os.path.basename(csv_path)}: {e}")
        return None

# ==========================================
# 3. MAIN PIPELINE
# ==========================================
def main():
    all_files = glob.glob(os.path.join(INPUT_DIR, "*_refined.csv"))
    print(f"Processing {len(all_files)} files for Movement Stats...")
    cutoff_dt = datetime.strptime(CUTOFF_TIMESTAMP_STR, DATE_FORMAT)
    
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_file_movement, all_files), total=len(all_files)))
    
    valid_results = [r for r in results if r is not None]
    if not valid_results: return

    raw_df = pd.concat(valid_results, ignore_index=True)
    
    # Fill missing ants (Zero-Filling)
    all_tracks = raw_df['TrackID'].unique()
    all_filenames = raw_df['Filename'].unique()
    master_index = pd.MultiIndex.from_product([all_filenames, all_tracks], names=['Filename', 'TrackID'])
    merged_df = pd.merge(pd.DataFrame(index=master_index).reset_index(), raw_df, on=['Filename', 'TrackID'], how='left')
    
    merged_df['Median_Speed_Moving'] = merged_df['Median_Speed_Moving'].fillna(0)
    merged_df['Total_Move_Time'] = merged_df['Total_Move_Time'].fillna(0)
    
    # Add Group Info
    def get_group(fname):
        match = TIMESTAMP_REGEX.search(fname)
        if match:
            dt = datetime.strptime(match.group(1), DATE_FORMAT)
            return "Before" if dt < cutoff_dt else "After"
        return "Unknown"

    merged_df['Group'] = merged_df['Filename'].apply(get_group)
    merged_df.to_csv(os.path.join(OUTPUT_DETAILED_CSV), index=False)
    
    # Generate Summaries (Pivot Table)
    summary = merged_df.pivot_table(
        index='TrackID', 
        columns='Group', 
        values=['Median_Speed_Moving', 'Total_Move_Time'], 
        aggfunc='median', # Using median of file-medians for robust summary
        fill_value=0
    ).reset_index()
    
    # Flatten MultiIndex Columns
    summary.columns = [f'{col[0]}_{col[1]}' if col[1] else col[0] for col in summary.columns]
    
    # Calculate Overall Medians
    overall = merged_df.groupby('TrackID')[['Median_Speed_Moving', 'Total_Move_Time']].median().add_suffix('_Total_Median').reset_index()
    final_summary = pd.merge(summary, overall, on='TrackID')
    
    final_summary.to_csv(os.path.join(OUTPUT_SUMMARY_CSV), index=False)
    print(f"\n[Success] Analysis Complete. Saved to {OUTPUT_DIR_CSV}")
    print(final_summary.head())

if __name__ == '__main__':
    main()