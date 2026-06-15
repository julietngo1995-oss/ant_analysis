"""
Behavioral Feature Extraction:
Computes 1-sec binned behavioral features: Max_Speed, Avg_Speed, 
Total_Distance, Predictability_Transitions, Spatial_Entropy, 
and Contact_Time_Ratio from STRICTLY FILTERED .pkl files.
"""
import sys
import os
import glob
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from scipy.stats import entropy
from scipy.spatial import cKDTree

CONFIG = {
    'FPS': 28,              # Aligned with project standard
    'GRID_SIZE': 400,       # px
    'CONTACT_DIST': 300.0,  # px
    'SPEED_QUANTILE': 0.98, 
    'TARGET_BP_X': 'X0',    # Head / Anchor Point
    'TARGET_BP_Y': 'Y0'
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', default="../../results/post_process/filter", help="Path to strictly filtered .pkl files")
    p.add_argument('--out_dir', default="../../results/post_process/activity", help="Output directory for CSVs")
    p.add_argument('--workers', type=int, default=16)
    return p.parse_args()

def process_chunk(pkl_path):
    try:
        df = pd.read_pickle(pkl_path)
        if df.empty: return None

        # Ensure required columns exist
        if CONFIG['TARGET_BP_X'] not in df.columns or CONFIG['TARGET_BP_Y'] not in df.columns:
            return None

        # Drop any leftover NaNs for safety
        df = df.dropna(subset=[CONFIG['TARGET_BP_X'], CONFIG['TARGET_BP_Y'], 'Frame', 'TrackID']).copy()
        if df.empty: return None

        df['TrackID'] = df['TrackID'].astype(int)
        df['Frame'] = df['Frame'].astype(int)
        df = df.sort_values(['TrackID', 'Frame'])
        
        # Calculate Speed
        df['dx'] = df.groupby('TrackID')[CONFIG['TARGET_BP_X']].diff()
        df['dy'] = df.groupby('TrackID')[CONFIG['TARGET_BP_Y']].diff()
        
        raw_speed = np.sqrt(df['dx']**2 + df['dy']**2)
        speed_limit = raw_speed.quantile(CONFIG['SPEED_QUANTILE'])
        df['Speed'] = raw_speed.clip(upper=speed_limit)
        
        # Calculate Grid Cell (Spatial Mapping)
        grid_x = (df[CONFIG['TARGET_BP_X']] // CONFIG['GRID_SIZE']).astype(int).astype(str)
        grid_y = (df[CONFIG['TARGET_BP_Y']] // CONFIG['GRID_SIZE']).astype(int).astype(str)
        df['Grid_Cell'] = grid_x + "_" + grid_y
        
        # Optimized Contact Calculation (cKDTree per frame)
        df['In_Contact'] = 0
        contact_indices = []
        for f, f_data in df.groupby('Frame'):
            if len(f_data) >= 2:
                pts = f_data[[CONFIG['TARGET_BP_X'], CONFIG['TARGET_BP_Y']]].values
                pairs = cKDTree(pts).query_pairs(r=CONFIG['CONTACT_DIST'])
                if pairs:
                    f_idx = f_data.index.values
                    for idx1, idx2 in pairs:
                        contact_indices.extend([f_idx[idx1], f_idx[idx2]])
                        
        if contact_indices: 
            df.loc[contact_indices, 'In_Contact'] = 1
            
        # BIN TO 1 SECOND
        df['Sec_Bin'] = df['Frame'] // CONFIG['FPS']
        
        # Aggregate 1-second statistics
        agg = df.groupby(['TrackID', 'Sec_Bin']).apply(lambda g: pd.Series({
            'Max_Speed_px_frame': g['Speed'].max(),
            'Avg_Speed_px_frame': g['Speed'].mean(),
            'Total_Distance_px': g['Speed'].sum(),
            'Predictability_Transitions': (g['Grid_Cell'] != g['Grid_Cell'].shift()).sum(),
            'Spatial_Entropy': entropy(g['Grid_Cell'].value_counts()) if len(g['Grid_Cell'].value_counts()) > 1 else 0.0,
            'Contact_Time_Ratio': g['In_Contact'].mean()
        }), include_groups=False).reset_index()
        
        return agg
        
    except Exception as e:
        print(f"Error on {os.path.basename(pkl_path)}: {e}")
        return None

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    pkl_files = sorted(glob.glob(os.path.join(args.input_dir, "*.pkl")))
    if not pkl_files:
        print(f"No .pkl files found in {args.input_dir}")
        return
        
    results = []
    print(f"Calculating 1-Sec Activity Bins across {len(pkl_files)} chunks...")
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_chunk, f): f for f in pkl_files}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Activity Calc 1-Sec"):
            res = future.result()
            if res is not None: 
                results.append(res)
                
    if results:
        final_df = pd.concat(results, ignore_index=True)
        # Average across chunks if there's overlap in Sec_Bins at chunk borders
        final_df = final_df.groupby(['TrackID', 'Sec_Bin']).mean().reset_index()
        
        out_file = os.path.join(args.out_dir, "Behavioral_Features_1Sec_Bins_All.csv")
        final_df.to_csv(out_file, index=False)
        print(f"\nSuccess! Features extracted to: {out_file}")

if __name__ == "__main__":
    main()