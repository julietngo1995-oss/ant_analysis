import sys, os, glob, argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import numpy.rec
    sys.modules['numpy.rec'] = numpy.rec
except: pass

CONFIG = {
    'FPS': 24,
    'BP_CENTER': '0', 'BP_REF': '1',
    'BP_ANT_L': ['4', '5', '6'], 'BP_ANT_R': ['7', '8', '9'],
    'STABLE_SPEED_THRESH': 25.0,    
    'MIN_STABLE_SECONDS': 5         
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--workers', type=int, default=12)
    return p.parse_args()

def get_vec(df, bp_from, bp_to):
    return df[f'X_{bp_to}'] - df[f'X_{bp_from}'], df[f'Y_{bp_to}'] - df[f'Y_{bp_from}']

def calc_angle(dx1, dy1, dx2, dy2):
    return np.degrees(np.arccos(np.clip((dx1*dx2 + dy1*dy2) / (np.sqrt(dx1**2 + dy1**2) * np.sqrt(dx2**2 + dy2**2) + 1e-8), -1.0, 1.0)))

def process_chunk(npy_path):
    try:
        df = pd.DataFrame(np.load(npy_path, allow_pickle=True))
        if 'BodyPoint' in df.columns:
            df = df.pivot_table(index=['Frame', 'TrackID'], columns='BodyPoint', values=['X', 'Y']).reset_index()
            df.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in df.columns]
        df = df.dropna(subset=[f'X_{CONFIG["BP_CENTER"]}', f'Y_{CONFIG["BP_CENTER"]}']).copy()
        df = df.sort_values(['TrackID', 'Frame'])
        df['Speed'] = np.sqrt(df.groupby('TrackID')[f'X_{CONFIG["BP_CENTER"]}'].diff()**2 + df.groupby('TrackID')[f'Y_{CONFIG["BP_CENTER"]}'].diff()**2) * CONFIG['FPS']
        df['Sec_Bin'] = df['Frame'] // CONFIG['FPS']
        ref_dx, ref_dy = get_vec(df, CONFIG['BP_CENTER'], CONFIG['BP_REF'])
        angle_cols = []
        for s, jnts in [('L', CONFIG['BP_ANT_L']), ('R', CONFIG['BP_ANT_R'])]:
            for j in jnts:
                j_dx, j_dy = get_vec(df, CONFIG['BP_CENTER'], j); col = f'Angle_{s}_{j}'
                df[col] = calc_angle(ref_dx, ref_dy, j_dx, j_dy); angle_cols.append(col)
        agg_funcs = {'Speed': 'mean', 'Frame': 'min'}; 
        for col in angle_cols: agg_funcs[col] = 'mean'
        sec_df = df.groupby(['TrackID', 'Sec_Bin']).agg(agg_funcs).reset_index()
        for col in angle_cols: sec_df[col.replace('Angle_', 'AngVel_')] = sec_df.groupby('TrackID')[col].diff().abs()
        return sec_df
    except Exception: return None

def main():
    args = parse_args(); os.makedirs(args.out_dir, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_chunk, f): f for f in glob.glob(os.path.join(args.input_dir, "*.npy"))}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Antenna Stats"):
            res = future.result(); 
            if res is not None: results.append(res)
    if not results: return
    full_df = pd.concat(results, ignore_index=True).sort_values(['TrackID', 'Sec_Bin'])
    full_df['Is_Stationary'] = (full_df['Speed'] < CONFIG['STABLE_SPEED_THRESH']).astype(int)
    full_df['Bout_ID'] = (full_df.groupby('TrackID')['Is_Stationary'].diff() != 0).cumsum()
    valid_bouts = full_df[full_df['Is_Stationary'] == 1].groupby(['TrackID', 'Bout_ID']).size()
    valid_bouts = valid_bouts[valid_bouts >= CONFIG['MIN_STABLE_SECONDS']].index
    stationary_df = full_df.set_index(['TrackID', 'Bout_ID']).loc[valid_bouts].reset_index()
    stationary_df.to_csv(os.path.join(args.out_dir, "Stationary_Bout_Features_Raw.csv"), index=False)
    print("Success!")

if __name__ == "__main__":
    main()