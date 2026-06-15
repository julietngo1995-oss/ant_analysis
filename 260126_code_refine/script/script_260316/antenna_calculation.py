import sys, os, glob, argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# ==============================================================================
# DESCRIPTION: Calculates 1-sec binned antenna angles and angular velocities 
#              for all track IDs globally using custom vector geometry.
# ==============================================================================

try:
    import numpy.rec
    sys.modules['numpy.rec'] = numpy.rec
except: pass

CONFIG = {'FPS': 24}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--workers', type=int, default=12)
    return p.parse_args()

def get_vec(df, bp_from, bp_to):
    col_x_to, col_x_from = f'X_{bp_to}', f'X_{bp_from}'
    col_y_to, col_y_from = f'Y_{bp_to}', f'Y_{bp_from}'
    if col_x_to not in df.columns or col_x_from not in df.columns:
        return np.full((len(df), 2), np.nan)
    dx = df[col_x_to] - df[col_x_from]
    dy = df[col_y_to] - df[col_y_from]
    return np.column_stack([dx.to_numpy(), dy.to_numpy()])

def angle_between(v1, v2):
    ang1 = np.arctan2(v1[:, 1], v1[:, 0])
    ang2 = np.arctan2(v2[:, 1], v2[:, 0])
    ddeg = (np.degrees(ang2 - ang1) + 360.0) % 360.0
    l1 = np.linalg.norm(v1, axis=1)
    l2 = np.linalg.norm(v2, axis=1)
    bad = (l1 == 0) | (l2 == 0) | np.isnan(ang1) | np.isnan(ang2)
    ddeg[bad] = np.nan
    return ddeg

def process_chunk(npy_path):
    try:
        df = pd.DataFrame(np.load(npy_path, allow_pickle=True))
        if 'BodyPoint' in df.columns:
            df = df.pivot_table(index=['Frame', 'TrackID'], columns='BodyPoint', values=['X', 'Y']).reset_index()
            df.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in df.columns]
        
        df = df.sort_values(['TrackID', 'Frame'])
        
        # Build vectors based on custom geometry
        v_5_4 = get_vec(df, '5', '4')
        v_5_6 = get_vec(df, '5', '6')
        v_4_1 = get_vec(df, '4', '1')
        v_4_5 = get_vec(df, '4', '5')
        
        v_8_7 = get_vec(df, '8', '7')
        v_8_9 = get_vec(df, '8', '9')
        v_7_1 = get_vec(df, '7', '1')
        v_7_8 = get_vec(df, '7', '8')
        
        # Calculate Angles
        df['Angle_InL_deg'] = 360.0 - angle_between(v_5_4, v_5_6)
        df['Angle_OutL_deg'] = angle_between(v_4_1, v_4_5)
        df['Angle_InR_deg'] = angle_between(v_8_7, v_8_9)
        df['Angle_OutR_deg'] = 360.0 - angle_between(v_7_1, v_7_8)
        
        angle_cols = ['Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg']
        v_cols = []
        
        # Calculate Angular Velocities (Wrap-around handled safely)
        for col in angle_cols:
            v_col = col.replace('Angle_', 'AngVel_')
            diffs = df.groupby('TrackID')[col].diff()
            diffs = (diffs + 180) % 360 - 180
            df[v_col] = diffs.abs() * CONFIG['FPS']
            v_cols.append(v_col)
            
        # Group to 1 second
        df['Sec_Bin'] = df['Frame'] // CONFIG['FPS']
        agg_dict = {c: 'mean' for c in angle_cols + v_cols}
        sec_df = df.groupby(['TrackID', 'Sec_Bin']).agg(agg_dict).reset_index()
        
        sec_df['Avg_Total_Angle'] = sec_df[angle_cols].mean(axis=1)
        sec_df['Avg_Total_Vel'] = sec_df[v_cols].mean(axis=1)
        return sec_df
    except: return None

def main():
    args = parse_args(); os.makedirs(args.out_dir, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_chunk, f): f for f in glob.glob(os.path.join(args.input_dir, "*.npy"))}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Antenna Calc 1-Sec"):
            res = future.result(); 
            if res is not None: results.append(res)
    if results:
        final_df = pd.concat(results, ignore_index=True).groupby(['TrackID', 'Sec_Bin']).mean().reset_index()
        final_df.to_csv(os.path.join(args.out_dir, "Antenna_Features_1Sec_Bins_All.csv"), index=False)
        print("Success! Antenna features extracted.")

if __name__ == "__main__":
    main()