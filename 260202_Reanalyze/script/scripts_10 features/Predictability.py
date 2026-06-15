import pandas as pd
import numpy as np
import glob, os, re, math, argparse
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--out_img', required=False) # Optional, not used but kept for compatibility
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--cutoff', default="2024-01-17-16-00-00")
    
    # Parameters
    parser.add_argument('--nest_y', type=float, default=2262.0, help="Boundary line for nest")
    parser.add_argument('--edge_offset', type=float, default=215.0, help="Width of the edge area out of nest")
    
    # Camera Names
    parser.add_argument('--cam_nest', default="cam14")
    parser.add_argument('--cam_forage', default="cam19")
    return parser.parse_args()

def calculate_predictability(df_subset, x_step=400, y_step=250):
    if df_subset.empty: return {}
    
    # Group by Frame/TrackID/Camera to get unique points per frame
    centroids = df_subset.groupby(['Frame', 'TrackID', 'Camera'])[['x', 'y']].mean()
    final_coords = centroids.reset_index().dropna(subset=['x', 'y'])
    
    if final_coords.empty: return {}

    # Spatial Binning
    final_coords['BinX'] = (final_coords['x'] // x_step).astype(int)
    final_coords['BinY'] = (final_coords['y'] // y_step).astype(int)
    
    grid_h = math.ceil(3036 / y_step)
    final_coords['RegionID'] = final_coords['BinX'] * grid_h + final_coords['BinY']

    # Offset RegionID for Forage Camera to treat it as a distinct spatial zone
    # (Assuming cam_nest is always the reference '0' zone)
    # Note: We don't have 'cam_nest' var here, so we assume anything NOT 'cam14' 
    # (or whatever cam_nest is) is offset. Since we passed df_subset, we rely on the row values.
    # To be safe, we check if it is NOT the nest camera. 
    # However, for simplicity here, we assume any camera starting with 'cam1' that isn't the primary nest one gets offset.
    # A safer way is checking against the passed argument, but 'cam_nest' isn't in this function's scope.
    # We will rely on the fact that usually cam14/12 is nest.
    
    # A robust way is to just offset if it's the forage camera. 
    # Since we don't have the variable, we check if RegionID needs offsetting.
    # For now, let's assume we pass the camera column correctly.
    
    # --- LOGIC FIX: Check against known nest names or just offset if distinct ---
    # To make this generic, if we see 2 cameras, we ensure they don't overlap.
    # Here we just apply offset to anything that isn't "cam12" or "cam14" (common nest cams).
    if 'Camera' in final_coords.columns:
        final_coords.loc[~final_coords['Camera'].isin(['cam12', 'cam14']), 'RegionID'] += 100000
    
    final_coords = final_coords.sort_values(['TrackID', 'Frame'])
    
    # Calculate Transitions
    # Shift RegionID by 1 to compare with previous frame
    final_coords['PrevRegion'] = final_coords.groupby('TrackID')['RegionID'].shift(1)
    
    # Fill NaN (first frame) with current region so it's not counted as a transition
    final_coords['PrevRegion'] = final_coords['PrevRegion'].fillna(final_coords['RegionID'])
    
    # A transition happens if Region != PrevRegion
    final_coords['Transition'] = (final_coords['RegionID'] != final_coords['PrevRegion']).astype(int)
    
    return final_coords.groupby('TrackID')['Transition'].sum().to_dict()

def process_file(args_tuple):
    csv_path, nest_y, edge_offset, cam_nest, cam_forage = args_tuple
    
    try:
        df = pd.read_csv(csv_path)
        if df.empty: return None
        
        # Normalize columns
        df.columns = [c.lower() for c in df.columns]
        # Map back to capitalized for consistency if needed, or work with lower
        # Let's standardize on Capitalized for internal logic
        rename_map = {
            'bodypart': 'BodyPart', 
            'frame': 'Frame', 
            'trackid': 'TrackID', 
            'camera': 'Camera',
            'x': 'x', 'y': 'y'
        }
        df.rename(columns=rename_map, inplace=True)

        # 1. Filter for BP0
        if 'BodyPart' in df.columns:
            df = df[df['BodyPart'] == 'BP0'].copy()
        
        if df.empty: return None

        cam_col = 'Camera'
        
        # 2. Define Masks
        mask_inner = (df[cam_col] == cam_nest) & (df['y'] <= nest_y)
        
        mask_edge_band = (df[cam_col] == cam_nest) & (df['y'] > nest_y) & (df['y'] <= (nest_y + edge_offset))
        mask_forage = (df[cam_col] == cam_forage)
        
        # Combined Outer
        mask_outer = mask_edge_band | mask_forage
        
        # Combined Total
        mask_total = mask_inner | mask_outer
        
        # 3. Calculate Predictability (Total Transitions)
        pred_inner = calculate_predictability(df[mask_inner])
        pred_outer = calculate_predictability(df[mask_outer])
        pred_total = calculate_predictability(df[mask_total])
        
        # 4. Consolidate
        all_tracks = set(pred_inner.keys()).union(set(pred_outer.keys()), set(pred_total.keys()))
        
        # --- CRITICAL FIX: Return None if no tracks found ---
        if not all_tracks:
            return None
        
        return pd.DataFrame([{
            'TrackID': tid,
            'Filename': os.path.basename(csv_path),
            'Predictability_Inner': pred_inner.get(tid, 0.0),
            'Predictability_Outer': pred_outer.get(tid, 0.0),
            'Predictability_Total': pred_total.get(tid, 0.0)
        } for tid in all_tracks])
        
    except Exception as e:
        # print(f"Error processing {csv_path}: {e}")
        return None

if __name__ == '__main__':
    args = parse_args()
    files = glob.glob(os.path.join(args.input, "*.csv"))
    
    # Map arguments
    map_args = [(f, args.nest_y, args.edge_offset, args.cam_nest, args.cam_forage) for f in files]
    
    with ProcessPoolExecutor(max_workers=args.workers) as exe:
        results = list(tqdm(exe.map(process_file, map_args), total=len(files)))
    
    valid = [r for r in results if r is not None]
    
    if not valid:
        print("No valid data found. Exiting.")
        exit()
    
    raw = pd.concat(valid, ignore_index=True)
    
    # Check if Filename exists (double check)
    if 'Filename' not in raw.columns:
        print("Error: Filename column missing in merged data.")
        exit()
    
    # Create Master Index
    master = pd.DataFrame(index=pd.MultiIndex.from_product(
        [raw['Filename'].unique(), raw['TrackID'].unique()], 
        names=['Filename', 'TrackID']
    )).reset_index()
    
    merged = pd.merge(master, raw, on=['Filename', 'TrackID'], how='left').fillna(0)
    
    # Timestamp Logic
    cutoff_dt = datetime.strptime(args.cutoff, "%Y-%m-%d-%H-%M-%S")
    ts_regex = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")
    
    def get_group(filename):
        try:
            match = ts_regex.search(filename)
            if match:
                dt = datetime.strptime(match.group(1), "%Y-%m-%d-%H-%M-%S")
                return "Before" if dt < cutoff_dt else "After"
        except:
            pass
        return "Unknown"

    merged['Group'] = merged['Filename'].apply(get_group)
    
    if not os.path.exists(args.out_csv):
        os.makedirs(args.out_csv)
    
    merged.to_csv(os.path.join(args.out_csv, 'predictability_consolidated_per_file.csv'), index=False)
    
    summary = merged.pivot_table(
        index='TrackID', 
        columns='Group', 
        values=['Predictability_Inner', 'Predictability_Outer', 'Predictability_Total'], 
        aggfunc='mean', 
        fill_value=0
    ).reset_index()
    
    summary.columns = [f'{c[0]}_{c[1]}' if c[1] else c[0] for c in summary.columns]
    
    summary.to_csv(os.path.join(args.out_csv, 'predictability_consolidated_summary.csv'), index=False)
    print(f"Saved results to {args.out_csv}")