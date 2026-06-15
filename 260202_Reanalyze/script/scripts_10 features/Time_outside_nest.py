import pandas as pd
import numpy as np
import glob, os, re, argparse
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from scipy.ndimage import label

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--out_img', required=True) # Kept for compatibility
    parser.add_argument('--nest_y', type=float, default=2262.0)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--cutoff', default="2024-01-17-16-00-00")
    
    # Camera Name (Only Nest Camera is needed for "Time In")
    parser.add_argument('--cam_nest', default="cam14")
    
    return parser.parse_args()

def process_file(args_tuple):
    # Unpack arguments
    csv_path, nest_y, cam_nest = args_tuple
    
    try:
        df = pd.read_csv(csv_path)
        if df.empty: return None

        # Normalize Columns
        df.columns = [c.lower() for c in df.columns]
        cam_col = 'camera' if 'camera' in df.columns else 'Camera' 
        
        # Filter for BP0 Only
        if 'bodypart' in df.columns:
            df = df[df['bodypart'] == 'BP0'].copy()
        
        if df.empty: return None

        results = []
        for tid, group in df.groupby('trackid'):
            # Define Full Time Range for this Track (Min to Max Frame)
            min_f, max_f = group['frame'].min(), group['frame'].max()
            total_frames = max_f - min_f + 1
            
            # Reindex to handle gaps (ensure consecutive means truly consecutive)
            group = group.set_index('frame').reindex(range(min_f, max_f + 1))
            
            # Identify "Inside Nest" Status:
            # 1. Camera is cam_nest
            # 2. Y < nest_y
            # Note: Missing rows (NaN after reindex) become False
            is_inside = (group[cam_col] == cam_nest) & (group['y'] < nest_y)
            is_inside = is_inside.fillna(False).astype(int).values
            
            # --- Specific Filtering Logic ---
            labeled, n_feat = label(is_inside)
            if n_feat > 0:
                lens = np.bincount(labeled)
                # Filter for consecutive frames >= 14
                valid = np.where(lens >= 14)[0]
                valid = valid[valid > 0] # exclude background 0
                count_inside = lens[valid].sum()
            else:
                count_inside = 0
            
            # Calculate Ratio OUTSIDE = 1 - Ratio INSIDE
            ratio_inside = count_inside / total_frames
            pct_out = (1.0 - ratio_inside) * 100.0
            
            results.append({
                'TrackID': tid,
                'pct_out_nest': pct_out,
                'Filename': os.path.basename(csv_path)
            })
            
        return pd.DataFrame(results)
        
    except Exception as e:
        return None

if __name__ == '__main__':
    args = parse_args()
    files = glob.glob(os.path.join(args.input, "*.csv"))
    
    # Prepare arguments tuple for workers
    map_args = [(f, args.nest_y, args.cam_nest) for f in files]
    
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        results = list(tqdm(exe.map(process_file, map_args), total=len(files)))
        
    valid = [r for r in results if r is not None]
    if not valid: exit()
    
    raw = pd.concat(valid, ignore_index=True)
    
    # Master Index
    master = pd.DataFrame(index=pd.MultiIndex.from_product(
        [raw['Filename'].unique(), raw['TrackID'].unique()], 
        names=['Filename', 'TrackID']
    )).reset_index()
    
    merged = pd.merge(master, raw, on=['Filename', 'TrackID'], how='left').fillna(0)
    
    # Timestamp Grouping (Before/After)
    cutoff_dt = datetime.strptime(args.cutoff, "%Y-%m-%d-%H-%M-%S")
    ts_regex = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")
    
    merged['Group'] = merged['Filename'].apply(
        lambda f: "Before" if datetime.strptime(ts_regex.search(f).group(1), "%Y-%m-%d-%H-%M-%S") < cutoff_dt else "After"
    )

    # Save Per-File Results
    if not os.path.exists(args.out_csv):
        os.makedirs(args.out_csv)
    merged.to_csv(os.path.join(args.out_csv, 'time_outside_nest_per_file.csv'), index=False)
    
    # Save Summary (Pivoted by Before/After using Percentage)
    summary = merged.pivot_table(
        index='TrackID', 
        columns='Group', 
        values='pct_out_nest', 
        aggfunc='mean', 
        fill_value=0
    ).reset_index()
    
    # Flatten columns
    summary.columns = [f'{c[0]}_{c[1]}' if c[1] else c[0] for c in summary.columns]
    summary.to_csv(os.path.join(args.out_csv, 'time_outside_nest_percentage_summary.csv'), index=False)