import pandas as pd
import numpy as np
import glob
import os
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
INPUT_DIR = '../260202_Reanalyze/data/cleaned_data/'
OUTPUT_DIR = '../260202_Reanalyze/results/csv/'
OUTPUT_FILE_DETAILED = os.path.join(OUTPUT_DIR, 'nest_time_per_file.csv')
OUTPUT_FILE_TOTAL = os.path.join(OUTPUT_DIR, 'nest_time_total_summary.csv')

NEST_Y_THRESHOLD = 2268       # Pixels (Y < 2268 means In Nest)
BIN_SIZE_FRAMES = 14          # Group 14 frames together
BIN_DURATION_SEC = 0.5        # Each group represents 0.5 seconds
NUM_WORKERS = 100              # Adjust based on your server's CPU cores (e.g., os.cpu_count())

# ==========================================
# 2. PROCESSING FUNCTION (Executed in Parallel)
# ==========================================
def process_file(csv_path):
    """
    Reads a single CSV, bins the data, and calculates time in nest per TrackID.
    Returns a DataFrame with columns: [Filename, TrackID, seconds_in_nest]
    """
    try:
        # Load data
        # Use simple read_csv; ensure header=0 matches your file structure
        df = pd.read_csv(csv_path, header=0, index_col=False)
        
        if df.empty:
            return None

        # Filter for Valid Data & Camera
        # Note: Adjust column name if your refined file uses 'Camera' or 'camera'
        valid_data = df.dropna(subset=['y']).copy()
        
        # Check if 'Camera' column exists (it might be 'camera' or 'Camera')
        if 'Camera' in valid_data.columns:
            valid_data = valid_data[valid_data['Camera'] == 'cam14']
        elif 'camera' in valid_data.columns:
            valid_data = valid_data[valid_data['camera'] == 'cam14']
        
        if valid_data.empty:
            return None

        # --- BINNING LOGIC ---
        # 1. Align bins relative to the start of this specific file
        start_frame = valid_data['Frame'].min()
        valid_data['BinID'] = (valid_data['Frame'] - start_frame) // BIN_SIZE_FRAMES

        # 2. Aggregate Data per Bin (Mean Y per Bin)
        bin_stats = valid_data.groupby(['TrackID', 'BinID'])['y'].mean().reset_index()

        # 3. Assign In/Out Status
        bin_stats['is_in_nest'] = bin_stats['y'] < NEST_Y_THRESHOLD

        # 4. Calculate Time
        time_stats = bin_stats.groupby('TrackID')['is_in_nest'].sum().reset_index()
        time_stats.columns = ['TrackID', 'in_nest_bins']
        time_stats['seconds_in_nest'] = time_stats['in_nest_bins'] * BIN_DURATION_SEC
        
        # Add Filename for tracking
        time_stats['Filename'] = os.path.basename(csv_path)
        
        return time_stats[['Filename', 'TrackID', 'seconds_in_nest']]

    except Exception as e:
        print(f"Error processing {os.path.basename(csv_path)}: {e}")
        return None

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
if __name__ == '__main__':
    # 1. Find all CSV files
    # Matches any file ending in _refined.csv in the directory
    all_files = glob.glob(os.path.join(INPUT_DIR, "*_refined.csv"))
    print(f"Found {len(all_files)} files to process.")

    # 2. Process in Parallel
    results_list = []
    
    # Use ProcessPoolExecutor for CPU-bound tasks
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        # Submit all tasks and wrap in tqdm for a progress bar
        results = list(tqdm(executor.map(process_file, all_files), total=len(all_files)))

    # 3. Aggregate Results
    # Filter out None results (failed files)
    valid_results = [res for res in results if res is not None]
    
    if valid_results:
        final_df = pd.concat(valid_results, ignore_index=True)
        
        # --- Output 1: Detailed (Per File) ---
        final_df.to_csv(OUTPUT_FILE_DETAILED, index=False)
        print(f"\nDetailed results saved to: {OUTPUT_FILE_DETAILED}")
        
        # --- Output 2: Total Summary (Aggregated per Ant) ---
        # Summing time across all video segments for each Ant
        total_summary = final_df.groupby('TrackID')['seconds_in_nest'].sum().reset_index()
        total_summary.to_csv(OUTPUT_FILE_TOTAL, index=False)
        print(f"Total summary saved to: {OUTPUT_FILE_TOTAL}")
        
        # Display Preview
        print("\n--- Total Time in Nest per Ant (First 10) ---")
        print(total_summary.head(10))
    else:
        print("No valid data processed.")