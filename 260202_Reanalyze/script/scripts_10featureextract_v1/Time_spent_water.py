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
WATER_ZONE_BEFORE_CSV = 'first_frame_cam19_before_stim2.csv'
WATER_ZONE_AFTER_CSV = 'first_frame_cam19_after_stim2.csv'

OUTPUT_DIR_CSV = '../260202_Reanalyze/results/csv/'
os.makedirs(OUTPUT_DIR_CSV, exist_ok=True)
OUTPUT_DETAILED_CSV = os.path.join(OUTPUT_DIR_CSV, 'time_in_water_cam19_detailed.csv')
OUTPUT_SUMMARY_CSV = os.path.join(OUTPUT_DIR_CSV, 'time_in_water_cam19_summary.csv')

# Time Logic
CUTOFF_TIMESTAMP_STR = "2024-01-17-16-00-00"
DATE_FORMAT = "%Y-%m-%d-%H-%M-%S"
TIMESTAMP_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

FRAME_TIME_SEC = 0.5 / 14  # Seconds per frame
NUM_WORKERS = 16

# ==========================================
# 2. LOAD WATER ZONES (GLOBAL)
# ==========================================
print("Loading water zone definitions...")
try:
    df_before = pd.read_csv(os.path.join(INPUT_DIR_ROI, WATER_ZONE_BEFORE_CSV))
    WATER_ZONE_BEFORE = set(zip(df_before['X'], df_before['Y']))
    print(f"  [Loaded] Before Stim Zone: {len(WATER_ZONE_BEFORE)} pixels")

    df_after = pd.read_csv(os.path.join(INPUT_DIR_ROI, WATER_ZONE_AFTER_CSV))
    WATER_ZONE_AFTER = set(zip(df_after['X'], df_after['Y']))
    print(f"  [Loaded] After Stim Zone: {len(WATER_ZONE_AFTER)} pixels")
    
    CUTOFF_DT = datetime.strptime(CUTOFF_TIMESTAMP_STR, DATE_FORMAT)

except Exception as e:
    print(f"[Error] Failed to load water zone CSVs: {e}")
    exit()

# ==========================================
# 3. WORKER FUNCTION
# ==========================================
def process_file_water_time(csv_path):
    try:
        filename = os.path.basename(csv_path)
        
        # 1. Parse Timestamp
        match = TIMESTAMP_REGEX.search(filename)
        if not match:
            return None
        file_dt = datetime.strptime(match.group(1), DATE_FORMAT)

        # 2. Select Correct Water Zone
        if file_dt < CUTOFF_DT:
            target_zone = WATER_ZONE_BEFORE
            zone_name = "Before_Stim"
        else:
            target_zone = WATER_ZONE_AFTER
            zone_name = "After_Stim"

        # 3. Load Data
        df = pd.read_csv(csv_path)
        
        if df.empty: return None

        # --- FILTER FOR CAM19 ---
        # Handle potential case differences in column name
        if 'Camera' in df.columns:
            df = df[df['Camera'] == 'cam19'].copy()
        elif 'camera' in df.columns:
            df = df[df['camera'] == 'cam19'].copy()
        else:
            # If no Camera column exists, we can't filter, so we might skip or assume mixed
            # Returning None is safer if we strictly require cam19
            return None
            
        if df.empty: return None
        
        # 4. Filter for Valid Coordinates
        if 'x' not in df.columns or 'y' not in df.columns:
            return None
            
        valid_data = df.dropna(subset=['x', 'y']).copy()
        
        # 5. Check Water Zone Membership
        #    Round coordinates to integer pixels
        coords = zip(valid_data['x'].round().astype(int), 
                     valid_data['y'].round().astype(int))
        
        valid_data['is_in_water'] = [c in target_zone for c in coords]
        
        # 6. Calculate Time
        time_stats = valid_data.groupby('TrackID')['is_in_water'].sum().reset_index()
        time_stats.columns = ['TrackID', 'frames_in_water']
        time_stats['seconds_in_water'] = time_stats['frames_in_water'] * FRAME_TIME_SEC
        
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
    print(f"Processing {len(all_files)} files (Filter: Cam19 Only)...")
    
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_file_water_time, all_files), total=len(all_files)))
    
    valid_results = [r for r in results if r is not None]
    
    if valid_results:
        # Combine
        final_df = pd.concat(valid_results, ignore_index=True)
        
        # Save Detailed
        final_df.to_csv(OUTPUT_DETAILED_CSV, index=False)
        print(f"\n[Success] Detailed results saved to: {OUTPUT_DETAILED_CSV}")
        
        # Aggregate Total per Ant
        total_summary = final_df.groupby('TrackID')['seconds_in_water'].sum().reset_index()
        total_summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)
        print(f"[Success] Total summary saved to: {OUTPUT_SUMMARY_CSV}")
        
        # Plot
        print("\n--- Top 10 Ants (Time in Water) ---")
        print(total_summary.sort_values('seconds_in_water', ascending=False).head(10))
        
        plt.figure(figsize=(10, 6))
        plt.hist(total_summary['seconds_in_water'], bins=30, color='#4c72b0', edgecolor='black', alpha=0.7)
        plt.title('Distribution of Time Spent in Water Zone (Cam19)', fontsize=14)
        plt.xlabel('Total Time in Water (seconds)', fontsize=12)
        plt.ylabel('Number of Ants', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.savefig('time_in_water_cam19_hist.png')
        plt.show()
        
    else:
        print("No valid data found (Check if 'cam19' exists in your files).")