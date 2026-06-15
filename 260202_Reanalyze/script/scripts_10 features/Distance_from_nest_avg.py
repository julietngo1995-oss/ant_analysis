import pandas as pd
import numpy as np
import glob, os, re, argparse, sys
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--out_img', required=False) # Added for compatibility with shell script
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--cutoff', default="2024-01-17-16-00-00")
    
    # Nest Definition File
    parser.add_argument('--nest_file', required=True, help="CSV file containing nest XY coordinates")
    
    # --- FLEXIBLE CAMERA ARGUMENTS ---
    parser.add_argument('--cam_nest', default='cam12', help="Name of the Nest Camera (e.g., cam12 or cam14)")
    parser.add_argument('--cam_forage', default='cam17', help="Name of the Forage Camera (e.g., cam17 or cam19)")
    
    # Generic offset (mapped to cam19_edge_y in shell script)
    parser.add_argument('--cam19_edge_y', type=float, required=True, help="Distance offset for the forage camera (Y-axis)")
    
    return parser.parse_args()

def load_nest_centroid(filepath):
    """
    Reads the nest CSV and calculates the centroid (Mean X, Mean Y).
    """
    try:
        df = pd.read_csv(filepath)
        df.columns = [c.lower() for c in df.columns]
        if 'x' in df.columns and 'y' in df.columns:
            return df['x'].mean(), df['y'].mean()
        else:
            raise ValueError("Nest file must contain 'x' and 'y' columns.")
    except Exception as e:
        print(f"Error reading nest file {filepath}: {e}")
        sys.exit(1)

def process_file(args_tuple):
    # Unpack arguments
    csv_path, nest_xc, nest_yc, edge_offset, nest_cam, forage_cam = args_tuple
    
    try:
        df = pd.read_csv(csv_path)
        if df.empty: return None
        
        # Normalize columns
        df.columns = [c.lower() for c in df.columns]
        cam_col = 'camera' if 'camera' in df.columns else 'camera'
        
        # 1. Filter for BP0 Only
        if 'bodypart' in df.columns:
            df = df[df['bodypart'] == 'BP0'].copy()
        
        if df.empty: return None

        # 2. Group by Frame/TrackID
        data = df.groupby(['frame', 'trackid', cam_col])[['x', 'y']].mean().reset_index()
        
        # Initialize distance column
        data['dist'] = np.nan
        
        # --- Logic for NEST CAMERA (Dynamic Name) ---
        # Condition: "Out of Nest" -> y > nest_yc
        mask_nest = (data[cam_col] == nest_cam) & (data['y'] > nest_yc)
        
        if mask_nest.any():
            data.loc[mask_nest, 'dist'] = np.sqrt(
                (data.loc[mask_nest, 'x'] - nest_xc)**2 + 
                (data.loc[mask_nest, 'y'] - nest_yc)**2
            )

        # --- Logic for FORAGE CAMERA (Dynamic Name) ---
        # Condition: All Forage Cam is considered "Out"
        mask_forage = (data[cam_col] == forage_cam)
        
        if mask_forage.any():
            data.loc[mask_forage, 'dist'] = np.sqrt(
                (data.loc[mask_forage, 'x'] - nest_xc)**2 + 
                (data.loc[mask_forage, 'y'] + edge_offset)**2
            )

        # 3. Filter: Keep only calculated distances
        valid_data = data.dropna(subset=['dist'])
        
        if valid_data.empty: return None
        
        # 4. Aggregation
        stats = valid_data.groupby('trackid').agg(
            dist_mean=('dist', 'mean'),
            dist_std=('dist', 'std')
        ).reset_index()
        
        stats['Filename'] = os.path.basename(csv_path)
        stats.rename(columns={'trackid': 'TrackID'}, inplace=True)
        
        return stats

    except Exception as e:
        return None

if __name__ == '__main__':
    args = parse_args()
    
    # 1. Load Nest Centroid
    nest_xc, nest_yc = load_nest_centroid(args.nest_file)
    print(f"Loaded Nest Centroid: Xc={nest_xc:.2f}, Yc={nest_yc:.2f}")
    print(f"Config: Nest='{args.cam_nest}', Forage='{args.cam_forage}', Offset={args.cam19_edge_y}")

    files = glob.glob(os.path.join(args.input, "*.csv"))
    
    # Pack arguments
    # Note: args.cam19_edge_y is passed as 'edge_offset' to the worker
    map_args = [(f, nest_xc, nest_yc, args.cam19_edge_y, args.cam_nest, args.cam_forage) for f in files]
    
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        results = list(tqdm(exe.map(process_file, map_args), total=len(files)))
    
    valid = [r for r in results if r is not None]
    if not valid: 
        print("No valid data found.")
        sys.exit()
    
    raw = pd.concat(valid, ignore_index=True)
    
    # Create Master Index
    master = pd.DataFrame(index=pd.MultiIndex.from_product(
        [raw['Filename'].unique(), raw['TrackID'].unique()], 
        names=['Filename', 'TrackID']
    )).reset_index()
    
    merged = pd.merge(master, raw, on=['Filename', 'TrackID'], how='left').fillna(0)
    
    # Timestamp parsing
    cutoff_dt = datetime.strptime(args.cutoff, "%Y-%m-%d-%H-%M-%S")
    ts_regex = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")
    
    def get_group(filename):
        match = ts_regex.search(filename)
        if match:
            try:
                dt = datetime.strptime(match.group(1), "%Y-%m-%d-%H-%M-%S")
                return "Before" if dt < cutoff_dt else "After"
            except: pass
        return "Unknown"

    merged['Group'] = merged['Filename'].apply(get_group)

    # Save outputs
    if not os.path.exists(args.out_csv):
        os.makedirs(args.out_csv)

    merged.to_csv(os.path.join(args.out_csv, 'distance_from_nest_per_file.csv'), index=False)
    
    # Summary Pivot
    summary = merged.pivot_table(
        index='TrackID', 
        columns='Group', 
        values=['dist_mean', 'dist_std'], 
        aggfunc='mean', 
        fill_value=0
    ).reset_index()
    
    summary.columns = [f'{c[0]}_{c[1]}' if c[1] else c[0] for c in summary.columns]
    summary.to_csv(os.path.join(args.out_csv, 'distance_from_nest_summary.csv'), index=False)
    print(f"Saved to {args.out_csv}")