import pandas as pd
import numpy as np
import glob
import os
import re
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================
INPUT_DIR = '../260202_Reanalyze/data/cleaned_data/'
INPUT_DIR_ROI = '../260202_Reanalyze/data/Frame_extract/'

# Food Zone CSVs (Ensure these match your filenames)
FOOD_ZONE_BEFORE_CSV = 'first_frame_cam19_before_stim.csv'
FOOD_ZONE_AFTER_CSV = 'first_frame_cam19_after_stim.csv'
OUTPUT_DIR_CSV = '../260202_Reanalyze/results/csv/'
os.makedirs(OUTPUT_DIR_CSV, exist_ok=True)

OUTPUT_DETAILED_CSV = os.path.join(OUTPUT_DIR_CSV, 'time_in_food_cam19_detailed.csv')
OUTPUT_SUMMARY_CSV = os.path.join(OUTPUT_DIR_CSV, 'time_in_food_cam19_summary.csv')

# Time Logic
CUTOFF_TIMESTAMP_STR = "2024-01-17-16-00-00"
DATE_FORMAT = "%Y-%m-%d-%H-%M-%S"
TIMESTAMP_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

FRAME_TIME_SEC = 0.5 / 14  # Seconds per frame
NUM_WORKERS = 16

# ==========================================
# 2. LOAD FOOD ZONES (GLOBAL)
# ==========================================
print("Loading food zone definitions...")
try:
    # Construct full paths
    path_before = os.path.join(INPUT_DIR_ROI, FOOD_ZONE_BEFORE_CSV)
    path_after = os.path.join(INPUT_DIR_ROI, FOOD_ZONE_AFTER_CSV)

    # Load Before Zone
    df_before = pd.read_csv(path_before)
    FOOD_ZONE_BEFORE = set(zip(df_before['X'], df_before['Y']))
    print(f"  [Loaded] Before Stim Zone: {len(FOOD_ZONE_BEFORE)} pixels")

    # Load After Zone
    df_after = pd.read_csv(path_after)
    FOOD_ZONE_AFTER = set(zip(df_after['X'], df_after['Y']))
    print(f"  [Loaded] After Stim Zone: {len(FOOD_ZONE_AFTER)} pixels")
    
    CUTOFF_DT = datetime.strptime(CUTOFF_TIMESTAMP_STR, DATE_FORMAT)

except Exception as e:
    print(f"[Error] Failed to load food zone CSVs: {e}")
    # We exit here because without zones, we can't process anything
    exit()

# ==========================================
# 3. WORKER FUNCTION
# ==========================================
def process_file_food_time(csv_path):
    try:
        filename = os.path.basename(csv_path)
        
        # 1. Parse Timestamp
        match = TIMESTAMP_REGEX.search(filename)
        if not match:
            return None
        file_dt = datetime.strptime(match.group(1), DATE_FORMAT)

        # 2. Select Correct Food Zone
        if file_dt < CUTOFF_DT:
            target_zone = FOOD_ZONE_BEFORE
            zone_name = "Before_Stim"
        else:
            target_zone = FOOD_ZONE_AFTER
            zone_name = "After_Stim"

        # 3. Load Tracking Data
        df = pd.read_csv(csv_path)
        
        if df.empty: return None

        # --- FILTER FOR CAM19 ---
        if 'Camera' in df.columns:
            df = df[df['Camera'] == 'cam19'].copy()
        elif 'camera' in df.columns:
            df = df[df['camera'] == 'cam19'].copy()
        else:
            return None
            
        if df.empty: return None
        
        # 4. Filter for Valid Coordinates
        if 'x' not in df.columns or 'y' not in df.columns:
            return None
            
        valid_data = df.dropna(subset=['x', 'y']).copy()
        
        # 5. Check Food Zone Membership
        #    Round coordinates to integer pixels to match the zone map
        coords = zip(valid_data['x'].round().astype(int), 
                     valid_data['y'].round().astype(int))
        
        valid_data['is_in_food'] = [c in target_zone for c in coords]
        
        # 6. Calculate Time
        time_stats = valid_data.groupby('TrackID')['is_in_food'].sum().reset_index()
        time_stats.columns = ['TrackID', 'frames_in_food']
        time_stats['seconds_in_food'] = time_stats['frames_in_food'] * FRAME_TIME_SEC
        
        # Add metadata
        time_stats['Filename'] = filename
        time_stats['ZoneType'] = zone_name
        
        return time_stats

    except Exception as e:
        print(f"Error processing {os.path.basename(csv_path)}: {e}")
        return None

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
if __name__ == '__main__':
    all_files = glob.glob(os.path.join(INPUT_DIR, "*_refined.csv"))
    print(f"Processing {len(all_files)} files (Filter: Cam19 Only, Food Zone)...")
    
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_file_food_time, all_files), total=len(all_files)))
    
    valid_results = [r for r in results if r is not None]
    
    if valid_results:
        # Combine Results
        final_df = pd.concat(valid_results, ignore_index=True)
        
        # Save Detailed Report
        final_df.to_csv(OUTPUT_DETAILED_CSV, index=False)
        print(f"\n[Success] Detailed results saved to: {OUTPUT_DETAILED_CSV}")
        
        # Aggregate Total Time per Ant
        total_summary = final_df.groupby('TrackID')['seconds_in_food'].sum().reset_index()
        total_summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)
        print(f"[Success] Total summary saved to: {OUTPUT_SUMMARY_CSV}")
        
        # Preview
        print("\n--- Top 10 Ants (Time in Food) ---")
        print(total_summary.sort_values('seconds_in_food', ascending=False).head(10))
        
        # Plot Histogram
        plt.figure(figsize=(10, 6))
        plt.hist(total_summary['seconds_in_food'], bins=30, color='#d62728', edgecolor='black', alpha=0.7)
        plt.title('Distribution of Time Spent in Food Zone (Cam19)', fontsize=14)
        plt.xlabel('Total Time in Food (seconds)', fontsize=12)
        plt.ylabel('Number of Ants', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.savefig('time_in_food_cam19_hist.png')
        plt.show()
        
    else:
        print("No valid data found (Check if 'cam19' exists in your files).")