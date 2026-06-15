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
OUT_DIR = '../260202_Reanalyze/data/results/'
OUT_DIR_CSV = os.path.join(OUT_DIR, 'csv')
os.makedirs(OUT_DIR_CSV, exist_ok=True)

OUTPUT_DETAILED_CSV = os.path.join(OUT_DIR_CSV, 'distance_travelled_per_file.csv')
OUTPUT_SUMMARY_CSV = os.path.join(OUT_DIR_CSV, 'distance_travelled_summary.csv')

# Time Logic
CUTOFF_TIMESTAMP_STR = "2024-01-17-16-00-00"
DATE_FORMAT = "%Y-%m-%d-%H-%M-%S"
TIMESTAMP_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

BIN_SIZE_FRAMES = 14  # 0.5 seconds
NUM_WORKERS = 16

# ==========================================
# 2. WORKER FUNCTION
# ==========================================
def process_file_distance_travelled(csv_path):
    try:
        filename = os.path.basename(csv_path)
        df = pd.read_csv(csv_path)
        if df.empty: return None

        # Standardize columns
        df.columns = [c.lower() for c in df.columns]
        
        # --- COORDINATE SELECTION ---
        # Prioritize 'bp0' if bodypart column exists, else use centroid (mean of all points for that ID)
        if 'bodypart' in df.columns and (df['bodypart'] == 'BP0').any():
            coords = df[df['bodypart'] == 'BP0'].copy()
        else:
            coords = df.groupby(['frame', 'trackid'])[['x', 'y']].mean().reset_index()
            
        coords = coords.sort_values(['trackid', 'frame'])
        
        # --- CALCULATE FRAME-TO-FRAME DISTANCE ---
        # We ensure we only calculate distance between consecutive frames for the same TrackID
        coords['prev_frame'] = coords.groupby('trackid')['frame'].shift(1)
        coords['dx'] = coords.groupby('trackid')['x'].diff()
        coords['dy'] = coords.groupby('trackid')['y'].diff()
        
        # distance = 0 if it's the first frame or if there's a frame gap > 1 (optional logic)
        coords['step_dist'] = np.sqrt(coords['dx']**2 + coords['dy']**2)
        
        # Reset distance to 0 if tracking was lost (frame jump > 1) to avoid teleportation artifacts
        coords.loc[(coords['frame'] - coords['prev_frame']) > 1, 'step_dist'] = 0
        coords['step_dist'] = coords['step_dist'].fillna(0)

        # --- BINNING (0.5s) ---
        start_frame = coords['frame'].min()
        coords['bin_id'] = (coords['frame'] - start_frame) // BIN_SIZE_FRAMES
        
        # 1. Sum distances within each 0.5s bin (Distance moved per half-second)
        bin_sums = coords.groupby(['trackid', 'bin_id'])['step_dist'].sum().reset_index()
        
        # 2. Average those 0.5s movements for the whole file
        file_stats = bin_sums.groupby('trackid')['step_dist'].mean().reset_index()
        file_stats.rename(columns={'step_dist': 'mean_dist_per_0.5s'}, inplace=True)
        file_stats['Filename'] = filename
        
        return file_stats
        
    except Exception as e:
        print(f"Error processing {os.path.basename(csv_path)}: {e}")
        return None

# ==========================================
# 3. MAIN PIPELINE
# ==========================================
def main():
    all_files = glob.glob(os.path.join(INPUT_DIR, "*_refined.csv"))
    print(f"Analyzing movement for {len(all_files)} files...")
    cutoff_dt = datetime.strptime(CUTOFF_TIMESTAMP_STR, DATE_FORMAT)
    
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_file_distance_travelled, all_files), total=len(all_files)))
    
    valid_results = [r for r in results if r is not None]
    if not valid_results: return

    raw_df = pd.concat(valid_results, ignore_index=True)
    
    # Fill missing ants per file with 0 (Ant was present in experiment but not this file)
    all_tracks = raw_df['trackid'].unique()
    all_filenames = raw_df['Filename'].unique()
    master_index = pd.MultiIndex.from_product([all_filenames, all_tracks], names=['Filename', 'trackid'])
    merged_df = pd.merge(pd.DataFrame(index=master_index).reset_index(), raw_df, on=['Filename', 'trackid'], how='left')
    merged_df['mean_dist_per_0.5s'] = merged_df['mean_dist_per_0.5s'].fillna(0)
    
    # Time Grouping
    def get_group(fname):
        match = TIMESTAMP_REGEX.search(fname)
        if match:
            dt = datetime.strptime(match.group(1), DATE_FORMAT)
            return "Before" if dt < cutoff_dt else "After"
        return "Unknown"

    merged_df['Group'] = merged_df['Filename'].apply(get_group)
    merged_df.to_csv(OUTPUT_DETAILED_CSV, index=False)
    
    # Generate Summaries
    stim_summary = merged_df.pivot_table(
        index='trackid', columns='Group', values='mean_dist_per_0.5s', aggfunc='mean', fill_value=0
    ).reset_index()
    
    # Ensure columns exist even if one group is missing
    for col in ['Before', 'After']:
        if col not in stim_summary.columns: stim_summary[col] = 0
            
    stim_summary = stim_summary.rename(columns={'Before': 'Mean_Dist_Before', 'After': 'Mean_Dist_After'})
    
    # Final Summary
    overall_summary = merged_df.groupby('trackid')['mean_dist_per_0.5s'].mean().reset_index(name='Mean_Dist_Total')
    final_summary = pd.merge(stim_summary, overall_summary, on='trackid')
    
    final_summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)
    print(f"\n[Success] Data saved to {OUT_DIR_CSV}")
    print(final_summary.head())

if __name__ == '__main__':
    main()