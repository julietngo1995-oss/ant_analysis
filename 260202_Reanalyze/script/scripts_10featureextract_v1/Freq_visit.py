import pandas as pd
import numpy as np
import glob
import os
import re
import matplotlib.pyplot as plt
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
OUTPUT_DETAILED_CSV = os.path.join(OUT_DIR_CSV, 'nest_visits_per_file.csv')
OUTPUT_SUMMARY_CSV = os.path.join(OUT_DIR_CSV, 'nest_visits_total_summary.csv')

NEST_Y_THRESHOLD = 2262
BIN_SIZE_FRAMES = 14
NUM_WORKERS = 16

TIMESTAMP_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

# ==========================================
# 2. UTILITY & WORKER FUNCTIONS
# ==========================================
def extract_timestamp(filename):
    """Extracts datetime object from filename using regex."""
    match = TIMESTAMP_REGEX.search(filename)
    if match:
        return datetime.strptime(match.group(1), "%Y-%m-%d-%H-%M-%S")
    return None

def count_binned_visits(csv_path):
    """Processes a single file to count Outside -> Inside transitions."""
    try:
        df = pd.read_csv(csv_path)
        
        # Standardize column names to lowercase
        df.columns = [c.lower() for c in df.columns]
        
        # Filter for specific camera
        if 'camera' in df.columns:
            df = df[df['camera'] == 'cam14'].copy()
            
        if df.empty: 
            return None
        
        df = df.dropna(subset=['y']).copy()

        # --- BINNING & SMOOTHING ---
        start_frame = df['frame'].min()
        df['bin_id'] = (df['frame'] - start_frame) // BIN_SIZE_FRAMES

        # Group by track and bin to get mean position (reduces jitter)
        bin_stats = df.groupby(['trackid', 'bin_id'])['y'].mean().reset_index()
        
        # --- STATE LOGIC ---
        # 1 = Inside (y < threshold), 0 = Outside
        bin_stats['state'] = (bin_stats['y'] < NEST_Y_THRESHOLD).astype(int)

        # --- TRANSITION LOGIC ---
        bin_stats = bin_stats.sort_values(by=['trackid', 'bin_id'])
        # diff() = 1 means transition from 0 (Outside) to 1 (Inside)
        bin_stats['transition'] = bin_stats.groupby('trackid')['state'].diff()

        # Count occurrences of Outside -> Inside
        visit_counts = bin_stats[bin_stats['transition'] == 1].groupby('trackid').size().reset_index()
        visit_counts.columns = ['TrackID', 'visit_count']
        
        visit_counts['Filename'] = os.path.basename(csv_path)
        return visit_counts[['Filename', 'TrackID', 'visit_count']]

    except Exception as e:
        print(f"Error processing {os.path.basename(csv_path)}: {e}")
        return None

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
if __name__ == '__main__':
    # Ensure output directories exist
    os.makedirs(os.path.join(OUT_DIR, 'csv/'), exist_ok=True)
    
    all_files = glob.glob(os.path.join(INPUT_DIR, "*_refined.csv"))
    print(f"Found {len(all_files)} files. Starting processing...")

    # Parallel processing
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(count_binned_visits, all_files), total=len(all_files)))

    # Filter out None results
    valid_results = [r for r in results if r is not None]
    
    if valid_results:
        # Combine all dataframes
        total_visits = pd.concat(valid_results, ignore_index=True)
        
        # Apply timestamp extraction
        total_visits['Timestamp'] = total_visits['Filename'].apply(extract_timestamp)
        total_visits = total_visits.dropna(subset=['Timestamp']).sort_values('Timestamp')

        # --- SAVE DETAILED PER FILE ---
        output_detailed_path = os.path.join(OUTPUT_DETAILED_CSV)
        total_visits.to_csv(output_detailed_path, index=False)

        # --- SAVE SUMMARY PER ANT ---
        final_counts = total_visits.groupby('TrackID')['visit_count'].sum().reset_index()
        output_summary_path = os.path.join(OUTPUT_SUMMARY_CSV)
        final_counts.to_csv(output_summary_path, index=False)

        # --- PLOTTING ---
        # Aggregate visits across all ants per timestamp for the time-series
        time_series_data = total_visits.groupby('Timestamp')['visit_count'].sum().reset_index()

        plt.figure(figsize=(12, 6))
        plt.plot(time_series_data['Timestamp'], time_series_data['visit_count'], 
                 marker='o', markersize=4, linestyle='-', color='#2c3e50', alpha=0.8)

        plt.title('Colony Nest Visit Frequency Over Time (Outside -> Inside)', fontsize=14)
        plt.xlabel('Timestamp (extracted from filename)', fontsize=12)
        plt.ylabel('Total Entry Events', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()

        # Save plot to requested location
        plot_path = os.path.join(OUT_DIR_IMAGE, 'nest_visits_distribution.png')
        plt.savefig(plot_path)
        
        print(f"\n[Done] Processed {len(valid_results)} files.")
        print(f"Detailed CSV: {output_detailed_path}")
        print(f"Summary CSV:  {output_summary_path}")
        print(f"Plot saved:   {plot_path}")
        
        plt.show()
    else:
        print("No valid tracking data or timestamps found. Check file naming and paths.")