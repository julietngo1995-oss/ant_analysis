import pandas as pd
import numpy as np
import glob, os, re, argparse
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--out_img', required=True) # Kept for compatibility
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--cutoff', default="2024-01-17-16-00-00")
    return parser.parse_args()

def process_file(csv_path):
    try:
        df = pd.read_csv(csv_path)
        if df.empty: return None
        
        # Normalize columns to lowercase to handle inconsistent input naming
        df.columns = [c.lower() for c in df.columns]
        
        # 1. Filter for BP0 Only
        if 'bodypart' in df.columns:
            df = df[df['bodypart'] == 'BP0'].copy()
            
        if df.empty: return None

        # 2. Sort by TrackID and Frame
        df = df.sort_values(['trackid', 'frame'])
        
        # 3. Calculate Euclidean Distance between frames
        df['dx'] = df.groupby('trackid')['x'].diff().fillna(0)
        df['dy'] = df.groupby('trackid')['y'].diff().fillna(0)
        df['step_dist'] = np.sqrt(df['dx']**2 + df['dy']**2)
        
        # 4. Sum Total Distance per TrackID for this file
        avg_dist = df.groupby('trackid')['step_dist'].mean().reset_index()
        
        # --- FIX: Rename 'trackid' back to 'TrackID' for consistency ---
        avg_dist.rename(columns={'step_dist': 'dist_travelled', 'trackid': 'TrackID'}, inplace=True)
        
        avg_dist['Filename'] = os.path.basename(csv_path)
        return avg_dist

    except Exception as e:
        # print(f"Error {csv_path}: {e}")
        return None

if __name__ == '__main__':
    args = parse_args()
    files = glob.glob(os.path.join(args.input, "*.csv"))
    
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        results = list(tqdm(exe.map(process_file, files), total=len(files)))
    
    valid = [r for r in results if r is not None]
    if not valid: 
        print("No valid data found.")
        exit()
    
    raw = pd.concat(valid, ignore_index=True)
    
    # Master Index (Now 'TrackID' exists because we renamed it above)
    master = pd.DataFrame(index=pd.MultiIndex.from_product(
        [raw['Filename'].unique(), raw['TrackID'].unique()], 
        names=['Filename', 'TrackID']
    )).reset_index()
    
    # Merge ensures we don't lose TrackIDs that might be missing in some files
    merged = pd.merge(master, raw, on=['Filename', 'TrackID'], how='left').fillna(0)
    
    # Timestamp Parsing
    cutoff_dt = datetime.strptime(args.cutoff, "%Y-%m-%d-%H-%M-%S")
    ts_regex = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")
    
    merged['Group'] = merged['Filename'].apply(
        lambda f: "Before" if datetime.strptime(ts_regex.search(f).group(1), "%Y-%m-%d-%H-%M-%S") < cutoff_dt else "After"
    )
    
    # Save Per-File Results
    merged.to_csv(os.path.join(args.out_csv, 'distance_travelled_per_file.csv'), index=False)
    
    # Create Summary Pivot (Mean and Std)
    summary = merged.pivot_table(
        index='TrackID', 
        columns='Group', 
        values='dist_travelled', 
        aggfunc=['mean', 'std'], 
        fill_value=0
    ).reset_index()
    
    # Flatten Columns: e.g., dist_travelled_mean_Before
    new_cols = []
    for col in summary.columns:
        if col[1]: # if level 1 exists (Group name)
            new_cols.append(f"dist_travelled_{col[0]}_{col[1]}")
        else:
            new_cols.append(col[0]) # TrackID
            
    summary.columns = new_cols
    summary.to_csv(os.path.join(args.out_csv, 'distance_travelled_summary.csv'), index=False)