import pandas as pd
import numpy as np
import glob
import os
import re
from scipy import stats
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import matplotlib.pyplot as plt
import math

# ==========================================
# 1. CONFIGURATION
# ==========================================
INPUT_DIR = '../260202_Reanalyze/data/cleaned_data/'
OUTPUT_DIR_CSV = '../260202_Reanalyze/results/csv/'
os.makedirs(OUTPUT_DIR_CSV, exist_ok=True)
OUTPUT_DETAILED_CSV = os.path.join(OUTPUT_DIR_CSV, 'entropy_cam_specific_per_file.csv')
OUTPUT_SUMMARY_CSV = os.path.join(OUTPUT_DIR_CSV, 'entropy_cam_specific_summary.csv')

# Time Logic
CUTOFF_TIMESTAMP_STR = "2024-01-17-16-00-00"
DATE_FORMAT = "%Y-%m-%d-%H-%M-%S"
TIMESTAMP_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

NUM_WORKERS = 16

# --- UPDATED GRID DEFINITION ---
IMG_WIDTH = 4024
IMG_HEIGHT = 3036

# Bin sizes (from your logic)
X_STEP = 400
Y_STEP = 250

# Calculate Grid Dimensions (Ceiling division to cover edges)
GRID_W = math.ceil(IMG_WIDTH / X_STEP)   # 4024/400 = 11 bins
GRID_H = math.ceil(IMG_HEIGHT / Y_STEP)  # 3036/250 = 13 bins
TOTAL_REGIONS = GRID_W * GRID_H

# Nest Boundary (Pixels)
NEST_Y_MAX = 2262

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def calculate_spatial_entropy(df_subset):
    """
    Calculates spatial entropy for a dataframe of coordinates.
    """
    if df_subset.empty: return {}

    # 1. Coordinate Selection (BP0 > Centroid)
    centroids = df_subset.groupby(['Frame', 'TrackID'])[['x', 'y']].mean()
    
    if 'BodyPart' in df_subset.columns and (df_subset['BodyPart'] == 'BP0').any():
        bp0 = df_subset[df_subset['BodyPart'] == 'BP0'].set_index(['Frame', 'TrackID'])[['x', 'y']]
        final_coords = centroids.copy()
        final_coords.update(bp0)
    else:
        final_coords = centroids
    
    final_coords = final_coords.reset_index().dropna(subset=['x', 'y'])
    if final_coords.empty: return {}

    # 2. Grid Assignment
    #    BinX: 0 to 10, BinY: 0 to 12
    final_coords['BinX'] = (final_coords['x'] // X_STEP).astype(int)
    final_coords['BinY'] = (final_coords['y'] // Y_STEP).astype(int)
    
    #    Filter points outside image dimensions (Safety check)
    valid_mask = (
        (final_coords['BinX'] >= 0) & (final_coords['BinX'] < GRID_W) &
        (final_coords['BinY'] >= 0) & (final_coords['BinY'] < GRID_H)
    )
    final_coords = final_coords[valid_mask].copy()
    
    if final_coords.empty: return {}

    # 3. Calculate RegionID
    #    Unique ID for each grid cell
    final_coords['RegionID'] = final_coords['BinX'] * GRID_H + final_coords['BinY']

    # 4. Calculate Entropy
    #    Count frames per Region per TrackID
    counts = pd.crosstab(final_coords['TrackID'], final_coords['RegionID'])
    
    #    Normalize to get probabilities (Time spent in Region i / Total Time)
    probs = counts.div(counts.sum(axis=1), axis=0)
    
    entropies = {}
    for tid, row in probs.iterrows():
        # stats.entropy calculates Shannon entropy: -sum(p * log(p))
        entropies[tid] = stats.entropy(row)
        
    return entropies

# ==========================================
# 3. WORKER FUNCTION
# ==========================================
def process_file_entropy_split(csv_path):
    try:
        filename = os.path.basename(csv_path)
        df = pd.read_csv(csv_path)
        if df.empty: return None

        # Determine Camera Column
        if 'Camera' in df.columns: cam_col = 'Camera'
        elif 'camera' in df.columns: cam_col = 'camera'
        else: return None

        # --- A. PROCESS CAM14 (IN-NEST) ---
        # Logic: Camera is 'cam14' AND Y is in [0, 2262]
        df14 = df[
            (df[cam_col] == 'cam14') & 
            (df['y'] <= NEST_Y_MAX) & 
            (df['y'] >= 0)
        ].copy()
        
        ent_in = calculate_spatial_entropy(df14)

        # --- B. PROCESS CAM19 (OUT-NEST) ---
        # Logic: Camera is 'cam19' (Entire view)
        df19 = df[df[cam_col] == 'cam19'].copy()
        
        ent_out = calculate_spatial_entropy(df19)
        
        # --- MERGE RESULTS ---
        all_tracks = set(ent_in.keys()).union(set(ent_out.keys()))
        
        results = []
        for tid in all_tracks:
            results.append({
                'TrackID': tid,
                'Entropy_InNest_Cam14': ent_in.get(tid, 0.0),
                'Entropy_OutNest_Cam19': ent_out.get(tid, 0.0),
                'Filename': filename
            })
            
        return pd.DataFrame(results)

    except Exception as e:
        print(f"Error processing {os.path.basename(csv_path)}: {e}")
        return None

# ==========================================
# 4. MAIN PIPELINE
# ==========================================
def main():
    # 1. Setup
    all_files = glob.glob(os.path.join(INPUT_DIR, "*_refined.csv"))
    print(f"Processing {len(all_files)} files for Entropy Analysis...")
    print(f"Grid: {IMG_WIDTH}x{IMG_HEIGHT} px | Cells: {GRID_W}x{GRID_H} ({TOTAL_REGIONS} regions)")
    print(f"In-Nest Limit: Y <= {NEST_Y_MAX} (Cam14)")
    
    cutoff_dt = datetime.strptime(CUTOFF_TIMESTAMP_STR, DATE_FORMAT)
    
    # 2. Parallel Processing
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_file_entropy_split, all_files), total=len(all_files)))
    
    valid_results = [r for r in results if r is not None]
    
    if not valid_results:
        print("No valid data found.")
        return

    # 3. Combine
    raw_df = pd.concat(valid_results, ignore_index=True)
    
    # 4. Zero Filling
    all_tracks = raw_df['TrackID'].unique()
    all_filenames = raw_df['Filename'].unique()
    
    master_index = pd.MultiIndex.from_product([all_filenames, all_tracks], names=['Filename', 'TrackID'])
    master_df = pd.DataFrame(index=master_index).reset_index()
    
    merged_df = pd.merge(master_df, raw_df, on=['Filename', 'TrackID'], how='left')
    
    merged_df['Entropy_InNest_Cam14'] = merged_df['Entropy_InNest_Cam14'].fillna(0)
    merged_df['Entropy_OutNest_Cam19'] = merged_df['Entropy_OutNest_Cam19'].fillna(0)
    
    # 5. Add Group Info
    def get_group(fname):
        match = TIMESTAMP_REGEX.search(fname)
        if match:
            dt = datetime.strptime(match.group(1), DATE_FORMAT)
            return "Before" if dt < cutoff_dt else "After"
        return "Unknown"

    merged_df['Group'] = merged_df['Filename'].apply(get_group)
    
    # Save Detailed
    merged_df.to_csv(OUTPUT_DETAILED_CSV, index=False)
    print(f"[Success] Detailed stats saved to: {OUTPUT_DETAILED_CSV}")
    
    # 6. Summaries
    print("Generating summaries...")
    
    # Pivot Before/After
    summary = merged_df.pivot_table(
        index='TrackID', 
        columns='Group', 
        values=['Entropy_InNest_Cam14', 'Entropy_OutNest_Cam19'], 
        aggfunc='mean',
        fill_value=0
    ).reset_index()
    
    # Flatten Columns
    summary.columns = [f'{col[0]}_{col[1]}' if col[1] else col[0] for col in summary.columns]
    
    # Overall Means
    overall = merged_df.groupby('TrackID')[['Entropy_InNest_Cam14', 'Entropy_OutNest_Cam19']].mean().add_suffix('_Overall').reset_index()
    
    # Final Merge
    final_summary = pd.merge(summary, overall, on='TrackID')
    
    # Save Summary
    final_summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)
    print(f"[Success] Summary saved to: {OUTPUT_SUMMARY_CSV}")
    print(final_summary.head())
    
    # 7. Histogram
    plt.figure(figsize=(10, 6))
    plt.hist(merged_df['Entropy_InNest_Cam14'], bins=50, alpha=0.6, label='In-Nest (Cam14)', color='blue', edgecolor='black')
    plt.hist(merged_df['Entropy_OutNest_Cam19'], bins=50, alpha=0.6, label='Out-Nest (Cam19)', color='orange', edgecolor='black')
    plt.title('Distribution of Spatial Entropy (Cam-Specific)')
    plt.xlabel('Entropy')
    plt.ylabel('Frequency (Count)')
    plt.legend()
    plt.savefig('entropy_cam_specific_hist.png')
    print("Histogram saved.")

if __name__ == '__main__':
    main()