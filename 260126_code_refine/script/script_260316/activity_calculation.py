import sys, os, glob, argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from scipy.stats import entropy
from scipy.spatial import cKDTree

# ==============================================================================
# DESCRIPTION: Computes 1-sec binned behavioral features: Max_Speed, Avg_Speed, 
#              Total_Distance, Predictability_Transitions, Spatial_Entropy, 
#              and Contact_Time_Ratio.
# ==============================================================================

try:
    import numpy.rec
    sys.modules['numpy.rec'] = numpy.rec
except: pass

CONFIG = {
    'FPS': 24,
    'GRID_SIZE': 400,               
    'CONTACT_DIST': 300.0,          
    'SPEED_QUANTILE': 0.98,         
    'TARGET_BP': '0'                
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--workers', type=int, default=12)
    return p.parse_args()

def process_chunk(npy_path):
    try:
        df = pd.DataFrame(np.load(npy_path, allow_pickle=True))
        if 'BodyPoint' in df.columns:
            df = df[df['BodyPoint'] == CONFIG['TARGET_BP']].copy()
            
        df['X'] = pd.to_numeric(df['X'], errors='coerce')
        df['Y'] = pd.to_numeric(df['Y'], errors='coerce')
        df = df.dropna(subset=['X', 'Y', 'Frame', 'TrackID'])
        df['TrackID'] = df['TrackID'].astype(int)
        df['Frame'] = df['Frame'].astype(int)
        df = df.sort_values(['TrackID', 'Frame'])
        
        df['dx'] = df.groupby('TrackID')['X'].diff()
        df['dy'] = df.groupby('TrackID')['Y'].diff()
        df['Speed'] = np.sqrt(df['dx']**2 + df['dy']**2).clip(upper=df['dx'].quantile(CONFIG['SPEED_QUANTILE']))
        df['Grid_Cell'] = (df['X'] // CONFIG['GRID_SIZE']).astype(int).astype(str) + "_" + (df['Y'] // CONFIG['GRID_SIZE']).astype(int).astype(str)
        
        # Optimized Contact Calculation
        df['In_Contact'] = 0
        contact_indices = []
        for f, f_data in df.groupby('Frame'):
            if len(f_data) >= 2:
                pts = f_data[['X', 'Y']].values
                pairs = cKDTree(pts).query_pairs(r=CONFIG['CONTACT_DIST'])
                if pairs:
                    f_idx = f_data.index.values
                    for idx1, idx2 in pairs:
                        contact_indices.extend([f_idx[idx1], f_idx[idx2]])
        if contact_indices: df.loc[contact_indices, 'In_Contact'] = 1
            
        # BIN TO 1 SECOND
        df['Sec_Bin'] = df['Frame'] // CONFIG['FPS']
        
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
        print(f"Error on {os.path.basename(npy_path)}: {e}")
        return None

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    npy_files = glob.glob(os.path.join(args.input_dir, "*.npy"))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_chunk, f): f for f in npy_files}
        for future in tqdm(as_completed(futures), total=len(npy_files), desc="Activity Calc 1-Sec"):
            res = future.result()
            if res is not None: results.append(res)
    if results:
        final_df = pd.concat(results, ignore_index=True)
        # Average across chunks if there's overlap in Sec_Bins
        final_df = final_df.groupby(['TrackID', 'Sec_Bin']).mean().reset_index()
        final_df.to_csv(os.path.join(args.out_dir, "Behavioral_Features_1Sec_Bins_All.csv"), index=False)
        print("Success! Features extracted.")

if __name__ == "__main__":
    main()