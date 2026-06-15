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
    parser.add_argument('--zone_before', required=True)
    parser.add_argument('--zone_after', required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--cutoff', default="2024-01-17-16-00-00")
    
    # Custom Camera
    parser.add_argument('--cam_forage', default="cam19")
    
    # Total Time arg removed/ignored as we calculate based on track duration
    parser.add_argument('--total_time', type=float, default=1800.0) 
    return parser.parse_args()

def load_zones(before_path, after_path):
    """Loads zone files into sets of (x, y) coordinates."""
    zb = pd.read_csv(before_path)
    # rounding to int ensures matching works with tracking data
    zone_b = set(zip(zb['X'].round().astype(int), zb['Y'].round().astype(int)))
    
    za = pd.read_csv(after_path)
    zone_a = set(zip(za['X'].round().astype(int), za['Y'].round().astype(int)))
    return zone_b, zone_a

def process_file(args_tuple):
    # Unpack all arguments from the tuple
    csv_path, zone_b, zone_a, cutoff_dt, cam_forage = args_tuple
    
    try:
        # 1. Parse Timestamp to decide which zone to use
        ts_match = re.search(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})", csv_path)
        if not ts_match: return None
        
        dt = datetime.strptime(ts_match.group(1), "%Y-%m-%d-%H-%M-%S")
        target_zone = zone_b if dt < cutoff_dt else zone_a
        
        # 2. Load and Filter Data
        df = pd.read_csv(csv_path)
        if df.empty: return None
        
        # Normalize columns
        df.columns = [c.lower() for c in df.columns]
        cam_col = 'camera' if 'camera' in df.columns else 'Camera'
        
        # Filter for specific camera and drop NaNs
        df = df[df[cam_col] == cam_forage].dropna(subset=['x', 'y'])
        
        if df.empty: return None
        
        # Filter for BP0 Only
        if 'bodypart' in df.columns:
            df = df[df['bodypart'] == 'BP0'].copy()
        
        if df.empty: return None
        
        results = []
        for tid, group in df.groupby('trackid'):
            # Define Full Time Range for this Track (Min to Max Frame)
            min_f, max_f = group['frame'].min(), group['frame'].max()
            total_frames = max_f - min_f + 1
            
            # Reindex to handle gaps
            group = group.set_index('frame').reindex(range(min_f, max_f + 1))
            
            # Check membership in Zone
            # We handle NaN rows (missing tracking) as NOT in zone
            valid_mask = ~group['x'].isna()
            
            # Create full boolean array initialized to False
            in_zone = np.zeros(total_frames, dtype=int)
            
            # Only check coordinates for valid rows
            if valid_mask.any():
                valid_coords = zip(group.loc[valid_mask, 'x'].round().astype(int), 
                                   group.loc[valid_mask, 'y'].round().astype(int))
                
                # Check membership
                in_zone_values = [c in target_zone for c in valid_coords]
                
                # Assign back to correct positions
                in_zone[valid_mask] = in_zone_values
            
            # --- Specific Filtering Logic ---
            labeled, n_feat = label(in_zone)
            if n_feat > 0:
                lens = np.bincount(labeled)
                # Filter for consecutive frames >= 14
                valid = np.where(lens >= 14)[0]
                valid = valid[valid > 0] # exclude background 0
                count = lens[valid].sum()
            else:
                count = 0
                
            # Calculate Percentage
            pct_time_food = (count / total_frames) * 100.0
            
            results.append({
                'TrackID': tid,
                'pct_time_food': pct_time_food,
                'Filename': os.path.basename(csv_path)
            })
            
        return pd.DataFrame(results)
        
    except Exception as e:
        return None

if __name__ == '__main__':
    args = parse_args()
    
    # Load globals once in main process
    ZONE_B, ZONE_A = load_zones(args.zone_before, args.zone_after)
    CUTOFF = datetime.strptime(args.cutoff, "%Y-%m-%d-%H-%M-%S")
    
    files = glob.glob(os.path.join(args.input, "*.csv"))
    
    # Prepare arguments for workers
    map_args = [(f, ZONE_B, ZONE_A, CUTOFF, args.cam_forage) for f in files]
    
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        results = list(tqdm(exe.map(process_file, map_args), total=len(files)))
        
    valid = [r for r in results if r is not None]
    if not valid: exit()
    
    raw = pd.concat(valid, ignore_index=True)
    
    # Create Master Index
    master = pd.DataFrame(index=pd.MultiIndex.from_product(
        [raw['Filename'].unique(), raw['TrackID'].unique()], 
        names=['Filename', 'TrackID']
    )).reset_index()
    
    merged = pd.merge(master, raw, on=['Filename', 'TrackID'], how='left').fillna(0)
    
    # Add Group (Before/After) for Summary
    ts_regex = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")
    merged['Group'] = merged['Filename'].apply(
        lambda f: "Before" if datetime.strptime(ts_regex.search(f).group(1), "%Y-%m-%d-%H-%M-%S") < CUTOFF else "After"
    )
    
    # Save Per-File Results
    merged.to_csv(os.path.join(args.out_csv, f'time_in_food_per_file.csv'), index=False)
    
    # Save Summary (Pivoted by Before/After using pct_time_food)
    summary = merged.pivot_table(
        index='TrackID', 
        columns='Group', 
        values='pct_time_food', 
        aggfunc='mean', 
        fill_value=0
    ).reset_index()
    
    summary.columns = [f'{c[0]}_{c[1]}' if c[1] else c[0] for c in summary.columns]
    summary.to_csv(os.path.join(args.out_csv, f'time_in_food_{args.cam_forage}_percentage_summary.csv'), index=False)