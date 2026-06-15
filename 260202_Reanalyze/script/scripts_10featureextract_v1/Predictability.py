import pandas as pd
import numpy as np
import glob
import os
import re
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

OUTPUT_DETAILED_CSV = os.path.join(OUTPUT_DIR_CSV, 'predictability_cam_split_per_file.csv')
OUTPUT_SUMMARY_CSV = os.path.join(OUTPUT_DIR_CSV, 'predictability_cam_split_summary.csv')

# Time Logic
CUTOFF_TIMESTAMP_STR = "2024-01-17-16-00-00"
DATE_FORMAT = "%Y-%m-%d-%H-%M-%S"
TIMESTAMP_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

NUM_WORKERS = 16

# Grid Definition
IMG_WIDTH = 4024
IMG_HEIGHT = 3036
X_STEP = 400
Y_STEP = 250

# Dynamic Grid Size
GRID_W = math.ceil(IMG_WIDTH / X_STEP)
GRID_H = math.ceil(IMG_HEIGHT / Y_STEP)

# Region Limits
CAM14_Y_MAX = 2262

# ==========================================
# 2. HELPER: CALCULATE PREDICTABILITY
# ==========================================
def calculate_predictability(df_subset):
    """
    Calculates predictability (sum of region transitions) for a given dataframe.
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
    final_coords['BinX'] = (final_coords['x'] // X_STEP).astype(int)
    final_coords['BinY'] = (final_coords['y'] // Y_STEP).astype(int)
    
    # Filter Bounds (Safety check for grid indices)
    valid_mask = (
        (final_coords['BinX'] >= 0) & (final_coords['BinX'] < GRID_W) &
        (final_coords['BinY'] >= 0) & (final_coords['BinY'] < GRID_H)
    )
    final_coords = final_coords[valid_mask].copy()
    
    if final_coords.empty: return {}

    # Unique RegionID
    final_coords['RegionID'] = final_coords['BinX'] * GRID_H + final_coords['BinY']
    
    # 3. Calculate Transitions
    final_coords = final_coords.sort_values(['TrackID', 'Frame'])
    
    # Shift to get previous region
    final_coords['PrevRegion'] = final_coords.groupby('TrackID')['RegionID'].shift(1)
    
    # Fill NaN (first frame) with current to avoid counting start as a transition
    final_coords['PrevRegion'] = final_coords['PrevRegion'].fillna(final_coords['RegionID'])
    
    # Count Transitions
    final_coords['Transition'] = (final_coords['RegionID'] != final_coords['PrevRegion']).astype(int)
    
    # Sum
    pred_map = final_coords.groupby('TrackID')['Transition'].sum().to_dict()
    return pred_map

# ==========================================
# 3. WORKER FUNCTION
# ==========================================
def process_file_predictability_split(csv_path):
    try:
        filename = os.path.basename(csv_path)
        df = pd.read_csv(csv_path)
        if df.empty: return None

        # Determine Camera Column
        if 'Camera' in df.columns: cam_col = 'Camera'
        elif 'camera' in df.columns: cam_col = 'camera'
        else: return None

        # --- A. CAM14 (Restricted Region) ---
        # Filter: Camera is 'cam14' AND Y <= 2262
        df14 = df[
            (df[cam_col] == 'cam14') & 
            (df['y'] >= 0) & 
            (df['y'] <= CAM14_Y_MAX)
        ].copy()
        
        pred_cam14 = calculate_predictability(df14)

        # --- B. CAM19 (Whole View) ---
        # Filter: Camera is 'cam19'
        df19 = df[df[cam_col] == 'cam19'].copy()
        pred_cam19 = calculate_predictability(df19)
        
        # --- MERGE ---
        all_tracks = set(pred_cam14.keys()).union(set(pred_cam19.keys()))
        
        results = []
        for tid in all_tracks:
            results.append({
                'TrackID': tid,
                'Predictability_Cam14': pred_cam14.get(tid, 0.0),
                'Predictability_Cam19': pred_cam19.get(tid, 0.0),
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
    print(f"Processing {len(all_files)} files for Split Predictability Analysis...")
    cutoff_dt = datetime.strptime(CUTOFF_TIMESTAMP_STR, DATE_FORMAT)
    
    # 2. Parallel Processing
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_file_predictability_split, all_files), total=len(all_files)))
    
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
    
    merged_df['Predictability_Cam14'] = merged_df['Predictability_Cam14'].fillna(0)
    merged_df['Predictability_Cam19'] = merged_df['Predictability_Cam19'].fillna(0)
    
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
    
    # Pivot
    summary = merged_df.pivot_table(
        index='TrackID', 
        columns='Group', 
        values=['Predictability_Cam14', 'Predictability_Cam19'], 
        aggfunc='mean',
        fill_value=0
    ).reset_index()
    
    # Flatten
    summary.columns = [f'{col[0]}_{col[1]}' if col[1] else col[0] for col in summary.columns]
    
    # Overall Means
    overall = merged_df.groupby('TrackID')[['Predictability_Cam14', 'Predictability_Cam19']].mean().add_suffix('_Overall').reset_index()
    
    # Final Merge
    final_summary = pd.merge(summary, overall, on='TrackID')
    
    # Save Summary
    final_summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)
    print(f"[Success] Summary saved to: {OUTPUT_SUMMARY_CSV}")
    print(final_summary.head())
    
    # 7. Histogram
    plt.figure(figsize=(10, 6))
    plt.hist(merged_df['Predictability_Cam14'], bins=50, alpha=0.6, label='Cam14 (In-Nest)', color='blue', edgecolor='black')
    plt.hist(merged_df['Predictability_Cam19'], bins=50, alpha=0.6, label='Cam19 (Foraging)', color='orange', edgecolor='black')
    plt.title('Distribution of Predictability (Region Crossings)')
    plt.xlabel('Predictability (Move Sum)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.savefig('predictability_cam_split_hist.png')
    print("Histogram saved.")

if __name__ == '__main__':
    main()