import pandas as pd
import numpy as np
import glob
import os
import re
import matplotlib.pyplot as plt
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from scipy.ndimage import label

# ==========================================
# 1. CONFIGURATION
# ==========================================
INPUT_DIR = '../260202_Reanalyze/data/cleaned_data/'
OUT_DIR = '../260202_Reanalyze/results/'
OUT_DIR_CSV = os.path.join(OUT_DIR, 'csv')
os.makedirs(OUT_DIR_CSV, exist_ok=True)
OUT_DIR_IMAGE = os.path.join(OUT_DIR, 'image')
os.makedirs(OUT_DIR_IMAGE, exist_ok=True)

OUTPUT_DETAILED_CSV = os.path.join(OUT_DIR_CSV, 'time_in_contact_per_file.csv')
OUTPUT_SUMMARY_CSV = os.path.join(OUT_DIR_CSV, 'time_in_contact_summary.csv')

DIST_THRESHOLD = 300       # Pixels (Contact threshold)
MIN_CONSECUTIVE_FRAMES = 14 # 0.5s threshold
TIMESTAMP_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

# ==========================================
# 2. CORE LOGIC FUNCTION
# ==========================================
def calculate_contact_time(csv_path):
    try:
        df = pd.read_csv(csv_path)
        df.columns = [c.lower() for c in df.columns]
        
        # Preprocess: Get Centroids
        df_centroids = df.groupby(['frame', 'trackid'])[['x', 'y']].mean().reset_index()
        if df_centroids.empty: return None

        # Pivot matrices
        X_mat = df_centroids.pivot(index='frame', columns='trackid', values='x')
        Y_mat = df_centroids.pivot(index='frame', columns='trackid', values='y')
        
        valid_contact_counts = pd.Series(0, index=X_mat.columns)
        total_frames = X_mat.shape[0]
        
        ants = X_mat.columns
        for ant_i in ants:
            # A. Euclidean Distances to ALL other ants
            dx = X_mat.subtract(X_mat[ant_i], axis=0)
            dy = Y_mat.subtract(Y_mat[ant_i], axis=0)
            dists = (dx**2 + dy**2)**0.5
            
            # B. Mask: Close to ANY partner (excluding self)
            close_mask = (dists < DIST_THRESHOLD)
            close_mask[ant_i] = False
            has_contact_signal = close_mask.any(axis=1).astype(int).values
            
            # C. Duration Filter: Identify consecutive frames
            # Use labeling to find contiguous blocks of contact (1s)
            structure = [1, 1, 1] 
            labeled_array, num_features = label(has_contact_signal)
            
            filtered_count = 0
            if num_features > 0:
                # Count size of each contiguous block
                feature_lengths = np.bincount(labeled_array)
                # Keep only blocks where length >= 14
                valid_labels = np.where(feature_lengths >= MIN_CONSECUTIVE_FRAMES)[0]
                # Exclude label 0 (which is the "no contact" background)
                valid_labels = valid_labels[valid_labels > 0]
                
                # Sum the frames of valid contact blocks
                filtered_count = feature_lengths[valid_labels].sum()
            
            valid_contact_counts[ant_i] = filtered_count

        # D. Calculate Ratio
        contact_ratio = valid_contact_counts / total_frames
        
        result = pd.DataFrame({
            'TrackID': contact_ratio.index,
            'contact_ratio': contact_ratio.values,
            'Filename': os.path.basename(csv_path)
        })
        return result

    except Exception as e:
        print(f"Error processing {os.path.basename(csv_path)}: {e}")
        return None

# ==========================================
# 3. MAIN PIPELINE
# ==========================================
if __name__ == '__main__':
    all_files = glob.glob(os.path.join(INPUT_DIR, "*_refined.csv"))
    
    with ProcessPoolExecutor(max_workers=16) as executor:
        results = list(tqdm(executor.map(calculate_contact_time, all_files), total=len(all_files)))
    
    valid_results = [r for r in results if r is not None]
    
    if valid_results:
        final_df = pd.concat(valid_results, ignore_index=True)
        
        # Timestamp Extraction
        def get_ts(f):
            m = TIMESTAMP_REGEX.search(f)
            return datetime.strptime(m.group(1), "%Y-%m-%d-%H-%M-%S") if m else None
        
        final_df['Timestamp'] = final_df['Filename'].apply(get_ts)
        final_df = final_df.dropna(subset=['Timestamp']).sort_values(['Timestamp', 'TrackID'])
        
        # Save Outputs
        final_df.to_csv(OUTPUT_DETAILED_CSV, index=False)
        summary = final_df.groupby('TrackID')['contact_ratio'].mean().reset_index()
        summary.to_csv(OUTPUT_SUMMARY_CSV, index=False)

        # ==========================================
        # 4. PLOTTING PROFILE ACROSS TIME
        # ==========================================
        plt.figure(figsize=(14, 8))
        
        # Plot individual lines for each ant
        for ant_id in final_df['TrackID'].unique():
            subset = final_df[final_df['TrackID'] == ant_id]
            plt.plot(subset['Timestamp'], subset['contact_ratio'], 
                     alpha=0.3, linewidth=1, color='gray')
            
        # Plot the colony average trend
        colony_avg = final_df.groupby('Timestamp')['contact_ratio'].mean().reset_index()
        plt.plot(colony_avg['Timestamp'], colony_avg['contact_ratio'], 
                 color='red', linewidth=3, label='Colony Average')

        plt.title('Time of Contact Profile (>0.5s duration filtered)', fontsize=14)
        plt.xlabel('Time', fontsize=12)
        plt.ylabel('Ratio of Time in Contact', fontsize=12)
        plt.xticks(rotation=45)
        plt.legend()
        plt.grid(True, which='both', linestyle='--', alpha=0.5)
        plt.tight_layout()
        
        plot_path = os.path.join(OUT_DIR_IMAGE, 'time_of_contact_profile.png')
        plt.savefig(plot_path)
        print(f"Profile plot saved to {plot_path}")
        plt.show()
        
    else:
        print("No valid data found.")