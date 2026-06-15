import os, glob, argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

CONFIG = {
    'FPS': 24,
    'FRAMES_PER_MIN': 24 * 60,
    'BP_CENTER': '0', 'BP_REF': '1',
    'BP_ANT_L': ['4', '5', '6'], 'BP_ANT_R': ['7', '8', '9']
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True)
    p.add_argument('--stim_csv', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--workers', type=int, default=16)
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
        df['Min_Bin'] = df['Frame'] // CONFIG['FRAMES_PER_MIN']
        r_dx, r_dy = get_vec(df, CONFIG['BP_CENTER'], CONFIG['BP_REF'])
        angle_cols = []
        for s, jnts in [('L', CONFIG['BP_ANT_L']), ('R', CONFIG['BP_ANT_R'])]:
            for j in jnts:
                j_dx, j_dy = get_vec(df, CONFIG['BP_CENTER'], j); col = f'Angle_{s}_{j}'
                df[col] = calc_angle(r_dx, r_dy, j_dx, j_dy); angle_cols.append(col)
        df = df.sort_values(['TrackID', 'Frame'])
        vel_cols = []
        for col in angle_cols:
            v_col = col.replace('Angle_', 'AngVel_')
            df[v_col] = df.groupby('TrackID')[col].diff().abs() * CONFIG['FPS']
            vel_cols.append(v_col)
        return df.groupby(['TrackID', 'Min_Bin']).agg({c: 'mean' for c in vel_cols}).reset_index()
    except: return None

def main():
    args = parse_args(); os.makedirs(args.out_dir, exist_ok=True)
    stim_df = pd.read_csv(args.stim_csv)
    stim_df['Pulse_Min'] = stim_df['camframe'] // CONFIG['FRAMES_PER_MIN']
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_chunk, f): f for f in glob.glob(os.path.join(args.input_dir, "*.npy"))}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Antenna Velocity"):
            res = future.result(); 
            if res is not None: results.append(res)
    if not results: return
    full_df = pd.concat(results, ignore_index=True)
    vel_metrics = [c for c in full_df.columns if c.startswith('AngVel_')]
    delta_records = []
    for _, row in stim_df.iterrows():
        p_min = row['Pulse_Min']; strength = row['duty_percent']
        pre = full_df[full_df['Min_Bin'] == p_min - 1]; post = full_df[full_df['Min_Bin'] == p_min + 1]
        for tid in set(pre['TrackID']).intersection(set(post['TrackID'])):
            pre_vals = pre[pre['TrackID'] == tid].iloc[0]; post_vals = post[post['TrackID'] == tid].iloc[0]
            rec = {'TrackID': tid, 'Pulse_Min': p_min, 'Stim_Strength': strength}
            for col in vel_metrics: rec[f'Delta_{col}'] = post_vals[col] - pre_vals[col]
            delta_records.append(rec)
    if not delta_records: return
    delta_df = pd.DataFrame(delta_records)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, col in enumerate(vel_metrics):
        d_col = f'Delta_{col}'
        # DEBUG: CLEAN INF AND NAN VALUES TO PREVENT PEARSON ERROR
        clean_df = delta_df[['Stim_Strength', d_col]].dropna()
        clean_df = clean_df[np.isfinite(clean_df).all(axis=1)]
        
        sns.scatterplot(data=clean_df, x='Stim_Strength', y=d_col, ax=axes[i])
        
        # Pearson only if variance > 0 and len > 2
        if len(clean_df) > 2 and clean_df['Stim_Strength'].std() > 0 and clean_df[d_col].std() > 0:
            r, p = pearsonr(clean_df['Stim_Strength'], clean_df[d_col])
            axes[i].set_title(f"{col}\nr={r:.2f} (p={p:.3f})")
    plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "Antenna_Velocity_Change_vs_Stim_Strength.png"), dpi=300); print("Success!")

if __name__ == "__main__":
    main()