import pandas as pd
import numpy as np
import glob, os, re, math, argparse
from scipy import stats
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--out_img', required=False) 
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--cutoff', default="2024-01-17-16-00-00")
    
    # Parameters
    parser.add_argument('--nest_y', type=float, default=2262.0, help="Boundary line for nest")
    parser.add_argument('--edge_offset', type=float, default=215.0, help="Width of the edge area out of nest")
    
    # Camera Names
    parser.add_argument('--cam_nest', default="cam14")
    parser.add_argument('--cam_forage', default="cam19")
    return parser.parse_args()

def calc_entropy(df, x_step=400, y_step=250):
    if df.empty: return {}
    
    coords = df[['TrackID', 'x', 'y', 'Camera']].copy()
    
    coords['BinX'] = (coords['x'] // x_step).astype(int)
    coords['BinY'] = (coords['y'] // y_step).astype(int)
    
    # Create Region ID
    grid_h = math.ceil(3036 / y_step)
    coords['Reg'] = coords['BinX'] * grid_h + coords['BinY']
    
    # Offset cam_forage regions to treat them as distinct spatial zones
    if 'Camera' in coords.columns:
        coords.loc[coords['Camera'] != 'cam14', 'Reg'] += 100000

    counts = pd.crosstab(coords['TrackID'], coords['Reg'])
    probs = counts.div(counts.sum(axis=1), axis=0)
    return {tid: stats.entropy(row) for tid, row in probs.iterrows()}

def process_file(args_tuple):
    csv_path, nest_y, edge_offset, cam_nest, cam_forage = args_tuple
    
    try:
        df = pd.read_csv(csv_path)
        if df.empty: return None
        
        # 1. Filter for BP0
        if 'BodyPart' in df.columns:
            df = df[df['BodyPart'] == 'BP0'].copy()
        
        if df.empty: return None

        cam_col = 'Camera' if 'Camera' in df.columns else 'camera'
        
        # 2. Define Masks
        # Inner: Nest Camera inside nest
        mask_inner = (df[cam_col] == cam_nest) & (df['y'] <= nest_y)
        
        # Edge Part: Nest Camera outside nest band
        mask_edge_band = (df[cam_col] == cam_nest) & (df['y'] > nest_y) & (df['y'] <= (nest_y + edge_offset))
        
        # Forage Part: Forage Camera
        mask_forage = (df[cam_col] == cam_forage)
        
        # Outer: Combine Edge Band + Forage
        mask_outer = mask_edge_band | mask_forage
        
        # Total: Inner + Outer
        mask_total = mask_inner | mask_outer
        
        # 3. Calculate Entropy
        ent_inner = calc_entropy(df[mask_inner])
        ent_outer = calc_entropy(df[mask_outer])
        ent_total = calc_entropy(df[mask_total])
        
        # 4. Consolidate
        all_tracks = set(ent_inner.keys()).union(set(ent_outer.keys()), set(ent_total.keys()))
        
        # --- FIX: Return None if no tracks found to prevent empty DataFrame columns ---
        if not all_tracks:
            return None

        return pd.DataFrame([{
            'TrackID': tid,
            'Filename': os.path.basename(csv_path),
            'Entropy_Inner': ent_inner.get(tid, 0),
            'Entropy_Outer': ent_outer.get(tid, 0),
            'Entropy_Total': ent_total.get(tid, 0)
        } for tid in all_tracks])
        
    except Exception as e:
        return None

if __name__ == '__main__':
    args = parse_args()
    files = glob.glob(os.path.join(args.input, "*.csv"))
    
    # Map arguments for parallel processing
    map_args = [(f, args.nest_y, args.edge_offset, args.cam_nest, args.cam_forage) for f in files]
    
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        results = list(tqdm(exe.map(process_file, map_args), total=len(files)))
    
    valid = [r for r in results if r is not None]
    
    if not valid:
        print("No valid entropy data computed. Exiting.")
        exit()
    
    raw = pd.concat(valid, ignore_index=True)
    
    # Safety Check: Ensure 'Filename' exists
    if 'Filename' not in raw.columns:
        print("Error: 'Filename' column missing. Check input data.")
        exit()

    # Create Master Index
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

    if not os.path.exists(args.out_csv):
        os.makedirs(args.out_csv)
    
    merged.to_csv(os.path.join(args.out_csv, 'entropy_consolidated_per_file.csv'), index=False)
    
    summary = merged.pivot_table(
        index='TrackID', 
        columns='Group', 
        values=['Entropy_Inner', 'Entropy_Outer', 'Entropy_Total'], 
        aggfunc='mean', 
        fill_value=0
    ).reset_index()
    
    summary.columns = [f'{c[0]}_{c[1]}' if c[1] else c[0] for c in summary.columns]
    summary.to_csv(os.path.join(args.out_csv, 'entropy_consolidated_summary.csv'), index=False)
    print(f"Saved results to {args.out_csv}")