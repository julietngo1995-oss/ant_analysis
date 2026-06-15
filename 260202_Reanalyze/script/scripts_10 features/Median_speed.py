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
        
        # Normalize column names to lowercase (e.g., BodyPart -> bodypart)
        df.columns = [c.lower() for c in df.columns]
        
        # --- KEY CHANGE: Filter for BP0 only ---
        if 'bodypart' in df.columns:
            df = df[df['bodypart'] == 'BP0'].copy()
        
        if df.empty: return None

        # Calculate coordinates (specific to BP0)
        # Grouping by frame/trackid ensures we handle the data structure correctly
        coords = df.groupby(['frame', 'trackid'])[['x', 'y']].mean().reset_index().sort_values(['trackid', 'frame'])
        
        # Calculate Frame-to-Frame Difference
        coords['dx'] = coords.groupby('trackid')['x'].diff().fillna(0)
        coords['dy'] = coords.groupby('trackid')['y'].diff().fillna(0)
        coords['dist'] = np.sqrt(coords['dx']**2 + coords['dy']**2)
        
        # Binning (0.5s = 14 frames)
        coords['bin'] = (coords['frame'] - coords['frame'].min()) // 14
        
        # Sum distance per bin
        bin_stats = coords.groupby(['trackid', 'bin'])['dist'].sum().reset_index()
        
        # Calculate Speed (pixels/0.5s -> pixels/sec could be dist/0.5)
        # The prompt implies speed = dist per bin / 0.5s
        bin_stats['speed'] = bin_stats['dist'] / 0.5
        
        # Filter moving bins (>20px per 0.5s interval)
        moving = bin_stats[bin_stats['dist'] > 20]
        
        results = []
        for tid in bin_stats['trackid'].unique():
            subset = moving[moving['trackid'] == tid]
            
            # Calculate stats
            if not subset.empty:
                median_speed = subset['speed'].median()
                std_speed = subset['speed'].std()
                # Time = number of active bins * 0.5s
                total_time = len(subset) * 0.5
            else:
                median_speed = 0
                std_speed = 0
                total_time = 0
            
            results.append({
                'TrackID': tid,
                'Median_Speed': median_speed,
                'STD_Speed': std_speed,
                'Total_Move_Time': total_time,
                'Filename': os.path.basename(csv_path)
            })
            
        return pd.DataFrame(results)
    except Exception as e:
        # print(f"Error {csv_path}: {e}")
        return None

if __name__ == '__main__':
    args = parse_args()
    files = glob.glob(os.path.join(args.input, "*.csv"))
    
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        results = list(tqdm(exe.map(process_file, files), total=len(files)))
    
    valid = [r for r in results if r is not None]
    if not valid: exit()
    
    raw = pd.concat(valid, ignore_index=True)
    
    # Master Index
    master = pd.DataFrame(index=pd.MultiIndex.from_product(
        [raw['Filename'].unique(), raw['TrackID'].unique()], 
        names=['Filename', 'TrackID']
    )).reset_index()
    
    merged = pd.merge(master, raw, on=['Filename', 'TrackID'], how='left').fillna(0)
    
    # Timestamp Parsing
    cutoff_dt = datetime.strptime(args.cutoff, "%Y-%m-%d-%H-%M-%S")
    ts_regex = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")
    
    merged['Group'] = merged['Filename'].apply(
        lambda f: "Before" if datetime.strptime(ts_regex.search(f).group(1), "%Y-%m-%d-%H-%M-%S") < cutoff_dt else "After"
    )
    
    # Save Per-File Results
    merged.to_csv(os.path.join(args.out_csv, 'movement_stats_per_file.csv'), index=False)
    
    # Save Summary
    summary = merged.pivot_table(
        index='TrackID', 
        columns='Group', 
        values=['Median_Speed', 'STD_Speed', 'Total_Move_Time'], 
        aggfunc='median', 
        fill_value=0
    ).reset_index()
    
    summary.columns = [f'{c[0]}_{c[1]}' if c[1] else c[0] for c in summary.columns]
    summary.to_csv(os.path.join(args.out_csv, 'movement_stats_summary.csv'), index=False)