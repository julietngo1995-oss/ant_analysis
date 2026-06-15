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
OUT_DIR_IMAGE = os.path.join(OUT_DIR, 'image')
os.makedirs(OUT_DIR_IMAGE, exist_ok=True)

OUTPUT_DETAILED_CSV = os.path.join(OUT_DIR_CSV, 'distance_to_edge_per_file.csv')
OUTPUT_SUMMARY_CSV = os.path.join(OUT_DIR_CSV, 'distance_to_edge_summary.csv')

# Time Logic
CUTOFF_TIMESTAMP_STR = "2024-01-17-16-00-00"
DATE_FORMAT = "%Y-%m-%d-%H-%M-%S"
TIMESTAMP_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

# Edge Coordinates (Line Segment)
EDGE_P1 = np.array([0, 0])
EDGE_P2 = np.array([4024, 0])

NUM_WORKERS = 16

# ==========================================
# 2. DISTANCE FUNCTION (Vectorized)
# ==========================================
def point_line_segment_distance(px, py, p1, p2):
    """
    Calculates the minimum distance from point(s) (px, py) to the segment P1-P2.
    """
    x1, y1 = p1
    x2, y2 = p2
    
    # Vectors
    ap_x = px - x1
    ap_y = py - y1
    ab_x = x2 - x1
    ab_y = y2 - y1
    
    # Project AP onto AB to find the closest point parameter 't'
    # Formula: t = dot(AP, AB) / dot(AB, AB)
    ab_len_sq = ab_x**2 + ab_y**2
    dot_prod = ap_x * ab_x + ap_y * ab_y
    
    # Avoid division by zero
    if ab_len_sq == 0:
        return np.sqrt(ap_x**2 + ap_y**2)
    
    t = dot_prod / ab_len_sq
    
    # Clamp t to segment [0, 1] to handle points beyond endpoints
    t = np.clip(t, 0, 1)
    
    # Find closest point on segment
    closest_x = x1 + t * ab_x
    closest_y = y1 + t * ab_y
    
    # Euclidean distance
    dist = np.sqrt((px - closest_x)**2 + (py - closest_y)**2)
    return dist

# ==========================================
# 3. WORKER FUNCTION
# ==========================================
def process_file_distance(csv_path):
    try:
        filename = os.path.basename(csv_path)
        
        # Load Data
        df = pd.read_csv(csv_path)
        if df.empty: return None

        # Filter Cam19
        if 'Camera' in df.columns:
            df = df[df['Camera'] == 'cam19'].copy()
        elif 'camera' in df.columns:
            df = df[df['camera'] == 'cam19'].copy()
        else:
            return None 
            
        if df.empty: return None
        
        # Calculate Body Centroids (Mean X, Mean Y per Frame/TrackID)
        centroids = df.groupby(['Frame', 'TrackID'])[['x', 'y']].mean().reset_index()
        
        if centroids.empty: return None
        
        # Calculate Distance to Edge
        dists = point_line_segment_distance(
            centroids['x'].values, 
            centroids['y'].values, 
            EDGE_P1, 
            EDGE_P2
        )
        
        centroids['dist_to_edge'] = dists
        
        # Average per TrackID for this file
        mean_dists = centroids.groupby('TrackID')['dist_to_edge'].mean().reset_index()
        mean_dists['Filename'] = filename
        
        return mean_dists
        
    except Exception as e:
        print(f"Error processing {os.path.basename(csv_path)}: {e}")
        return None

# ==========================================
# 4. MAIN PIPELINE
# ==========================================
def main():
    # 1. Setup
    all_files = glob.glob(os.path.join(INPUT_DIR, "*_refined.csv"))
    print(f"Processing {len(all_files)} files for Distance Analysis...")
    cutoff_dt = datetime.strptime(CUTOFF_TIMESTAMP_STR, DATE_FORMAT)

    # 2. Parallel Processing
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_file_distance, all_files), total=len(all_files)))
    
    valid_results = [r for r in results if r is not None]
    
    if not valid_results:
        print("No valid data found (Check 'cam19' filter).")
        return

    # 3. Combine Raw Results
    raw_df = pd.concat(valid_results, ignore_index=True)
    
    # 4. Handle Missing TrackIDs (Zero Filling)
    print("\nApplying Zero-Filling for missing ants...")
    
    # Get all unique TrackIDs and Filenames
    all_tracks = raw_df['TrackID'].unique()
    all_filenames = raw_df['Filename'].unique()
    
    # Create a Master Grid (All Files x All Tracks)
    master_index = pd.MultiIndex.from_product([all_filenames, all_tracks], names=['Filename', 'TrackID'])
    master_df = pd.DataFrame(index=master_index).reset_index()
    
    # Merge calculated data into Master Grid
    merged_df = pd.merge(master_df, raw_df, on=['Filename', 'TrackID'], how='left')
    
    # Fill NaN with 0 (Ants missing in a file get 0 distance)
    merged_df['dist_to_edge'] = merged_df['dist_to_edge'].fillna(0)
    
    # 5. Add Group Info (Before/After)
    def get_group(fname):
        match = TIMESTAMP_REGEX.search(fname)
        if match:
            dt = datetime.strptime(match.group(1), DATE_FORMAT)
            return "Before" if dt < cutoff_dt else "After"
        return "Unknown"

    merged_df['Group'] = merged_df['Filename'].apply(get_group)
    
    # Save Detailed Data
    merged_df.to_csv(OUTPUT_DETAILED_CSV, index=False)
    print(f"[Success] Saved detailed per-file data to: {OUTPUT_DETAILED_CSV}")
    
    # 6. Generate Summaries
    print("Generating summaries...")
    
    # Stim Summary: Pivot to get Mean Before vs Mean After per TrackID
    # (Includes 0s in the average, as per zero-filling logic)
    stim_summary = merged_df.pivot_table(
        index='TrackID', 
        columns='Group', 
        values='dist_to_edge', 
        aggfunc='mean',
        fill_value=0
    ).reset_index()
    
    # Rename columns
    if 'Before' not in stim_summary.columns: stim_summary['Before'] = 0
    if 'After' not in stim_summary.columns: stim_summary['After'] = 0
    stim_summary = stim_summary.rename(columns={'Before': 'Mean_Dist_Before', 'After': 'Mean_Dist_After'})
    
    # Final Summary: Overall Average (Across all files)
    overall_summary = merged_df.groupby('TrackID')['dist_to_edge'].mean().reset_index(name='Mean_Dist_Total')
    
    # Combine
    final_summary = pd.merge(stim_summary, overall_summary, on='TrackID')
    
    # Save
    final_summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)
    print(f"[Success] Saved final summary to: {OUTPUT_SUMMARY_CSV}")
    
    # Preview
    print("\n--- Summary Preview (First 5 Ants) ---")
    print(final_summary.head())

if __name__ == '__main__':
    main()