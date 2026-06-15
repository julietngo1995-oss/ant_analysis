import os, glob, argparse, math
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from scipy.stats import pearsonr, entropy
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# DESCRIPTION: Evaluates 6 core activities ±5 mins around pulses. Creates 50-grid 
#              plots (Best Ant & All Ants Mean±SEM), Boxplots (Pre/During/After), 
#              and Duty % Correlation Scatters.
# ==============================================================================

CONFIG = {
    'FPS': 24,
    'GRID_SIZE': 400,               
    'CONTACT_DIST': 300.0,          
    'SPEED_QUANTILE': 0.98,         
    'TARGET_BP': '0' 
}

FEATURES = [
    'Max_Speed_px_frame', 'Avg_Speed_px_frame', 'Total_Distance_px', 
    'Predictability_Transitions', 'Spatial_Entropy', 'Contact_Time_Ratio'
]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True)
    p.add_argument('--stim_csv', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--workers', type=int, default=16)
    return p.parse_args()

def process_chunk(npy_path):
    try:
        df = pd.DataFrame(np.load(npy_path, allow_pickle=True))
        if 'BodyPoint' in df.columns: df = df[df['BodyPoint'] == CONFIG['TARGET_BP']].copy()
        df['X'] = pd.to_numeric(df['X'], errors='coerce')
        df['Y'] = pd.to_numeric(df['Y'], errors='coerce')
        df = df.dropna(subset=['X', 'Y', 'Frame', 'TrackID'])
        df['TrackID'] = df['TrackID'].astype(int); df['Frame'] = df['Frame'].astype(int)
        df = df.sort_values(['TrackID', 'Frame'])
        
        df['dx'] = df.groupby('TrackID')['X'].diff()
        df['dy'] = df.groupby('TrackID')['Y'].diff()
        df['Speed'] = np.sqrt(df['dx']**2 + df['dy']**2).clip(upper=df['dx'].quantile(CONFIG['SPEED_QUANTILE']))
        df['Grid_Cell'] = (df['X'] // CONFIG['GRID_SIZE']).astype(int).astype(str) + "_" + (df['Y'] // CONFIG['GRID_SIZE']).astype(int).astype(str)
        
        df['In_Contact'] = 0
        contact_indices = []
        for f, f_data in df.groupby('Frame'):
            if len(f_data) >= 2:
                pts = f_data[['X', 'Y']].values
                pairs = cKDTree(pts).query_pairs(r=CONFIG['CONTACT_DIST'])
                if pairs:
                    f_idx = f_data.index.values
                    for idx1, idx2 in pairs: contact_indices.extend([f_idx[idx1], f_idx[idx2]])
        if contact_indices: df.loc[contact_indices, 'In_Contact'] = 1
            
        df['Sec_Bin'] = df['Frame'] // CONFIG['FPS']
        agg = df.groupby(['TrackID', 'Sec_Bin']).apply(lambda g: pd.Series({
            'Max_Speed_px_frame': g['Speed'].max(),
            'Avg_Speed_px_frame': g['Speed'].mean(),
            'Total_Distance_px': g['Speed'].sum(),
            'Predictability_Transitions': (g['Grid_Cell'] != g['Grid_Cell'].shift()).sum(),
            'Spatial_Entropy': entropy(g['Grid_Cell'].value_counts()) if len(g['Grid_Cell'].value_counts()) > 1 else 0.0,
            'Contact_Time_Ratio': g['In_Contact'].mean()
        }), include_groups=False).reset_index()
        return agg
    except: return None

def main():
    args = parse_args(); os.makedirs(args.out_dir, exist_ok=True)
    stim_df = pd.read_csv(args.stim_csv); results = []
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_chunk, f): f for f in glob.glob(os.path.join(args.input_dir, "*.npy"))}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting Pulse Data"):
            res = future.result()
            if res is not None: results.append(res)
            
    if not results: return
    full_df = pd.concat(results, ignore_index=True)
    WINDOW_SEC = 5 * 60
    pulse_records = []
    
    for _, row in stim_df.iterrows():
        p_sec = row['camframe'] // CONFIG['FPS']
        mask = (full_df['Sec_Bin'] >= p_sec - WINDOW_SEC) & (full_df['Sec_Bin'] <= p_sec + WINDOW_SEC)
        slice_df = full_df[mask].copy()
        if not slice_df.empty:
            slice_df['PulseID'] = row['pulse_id']
            slice_df['Duty_Percent'] = row['duty_percent']
            slice_df['Relative_Sec'] = slice_df['Sec_Bin'] - p_sec
            pulse_records.append(slice_df)
            
    if not pulse_records: return
    per_sec_df = pd.concat(pulse_records, ignore_index=True)
    
    # ---------------------------------------------------------
    # 1. 50-Pulse Grids (Best Ant & All Ants)
    # ---------------------------------------------------------
    best_id = per_sec_df['TrackID'].value_counts().index[0]
    best_df = per_sec_df[per_sec_df['TrackID'] == best_id].copy()
    unique_pulses = sorted(per_sec_df['PulseID'].unique())
    cols = 5; rows = math.ceil(len(unique_pulses) / cols)
    
    # Plot Best Ant
    fig_b, axes_b = plt.subplots(rows, cols, figsize=(25, 4 * rows), sharex=True, sharey=True)
    axes_b = axes_b.flatten()
    for i, p_id in enumerate(unique_pulses):
        evt = best_df[best_df['PulseID'] == p_id]
        if not evt.empty:
            sns.lineplot(data=evt, x='Relative_Sec', y='Avg_Speed_px_frame', ax=axes_b[i], color='purple')
            axes_b[i].axvline(x=0, color='red', linestyle='--')
            axes_b[i].set_title(f"Pulse {int(p_id)} (Best Ant)")
    plt.tight_layout(); fig_b.savefig(os.path.join(args.out_dir, "Grid_BestAnt_Pulse.png"), dpi=300); plt.close(fig_b)

    # Plot All Ants (Mean + SEM)
    fig_a, axes_a = plt.subplots(rows, cols, figsize=(25, 4 * rows), sharex=True, sharey=True)
    axes_a = axes_a.flatten()
    sum_df = per_sec_df.groupby(['PulseID', 'Relative_Sec'])['Avg_Speed_px_frame'].agg(['mean', 'sem']).reset_index()
    for i, p_id in enumerate(unique_pulses):
        p_data = sum_df[sum_df['PulseID'] == p_id].dropna(subset=['mean'])
        if not p_data.empty:
            axes_a[i].plot(p_data['Relative_Sec'], p_data['mean'], color='teal', linewidth=1.5)
            axes_a[i].fill_between(p_data['Relative_Sec'], p_data['mean'] - p_data['sem'], p_data['mean'] + p_data['sem'], color='teal', alpha=0.3)
            axes_a[i].axvline(x=0, color='red', linestyle='--')
            axes_a[i].set_title(f"Pulse {int(p_id)} (All Ants Mean±SEM)")
    plt.tight_layout(); fig_a.savefig(os.path.join(args.out_dir, "Grid_AllAnts_Pulse.png"), dpi=300); plt.close(fig_a)

    # ---------------------------------------------------------
    # 2. Phase Aggregation (Before, During, After) & Stats
    # ---------------------------------------------------------
    # Before: -300 to 0s | During: 0 to 60s | After: 60 to 300s
    conditions = [
        (per_sec_df['Relative_Sec'] < 0),
        (per_sec_df['Relative_Sec'] >= 0) & (per_sec_df['Relative_Sec'] <= 60),
        (per_sec_df['Relative_Sec'] > 60)
    ]
    choices = ['Before', 'During', 'After']
    per_sec_df['Phase'] = np.select(conditions, choices, default='Unknown')
    
    phase_agg = per_sec_df.groupby(['PulseID', 'Duty_Percent', 'TrackID', 'Phase'])[FEATURES].mean().reset_index()
    phase_agg['Phase'] = pd.Categorical(phase_agg['Phase'], categories=['Before', 'During', 'After'], ordered=True)
    
    # Plot Boxplots for all 6 features
    fig_box, axes_box = plt.subplots(2, 3, figsize=(18, 12))
    axes_box = axes_box.flatten()
    for i, feat in enumerate(FEATURES):
        sns.boxplot(data=phase_agg, x='Phase', y=feat, ax=axes_box[i], palette='Set2', showfliers=False)
        axes_box[i].set_title(f"{feat} by Phase")
    plt.tight_layout(); fig_box.savefig(os.path.join(args.out_dir, "Activities_Before_During_After.png"), dpi=300); plt.close(fig_box)

    # Calculate Deltas for Correlation (During - Before)
    delta_records = []
    for (p_id, duty), g in phase_agg.groupby(['PulseID', 'Duty_Percent']):
        for tid in g['TrackID'].unique():
            t_data = g[g['TrackID'] == tid].set_index('Phase')
            if 'Before' in t_data.index and 'During' in t_data.index:
                rec = {'PulseID': p_id, 'TrackID': tid, 'Duty_Percent': duty}
                for feat in FEATURES:
                    rec[f'Delta_{feat}'] = t_data.loc['During', feat] - t_data.loc['Before', feat]
                delta_records.append(rec)
    
    if delta_records:
        delta_df = pd.DataFrame(delta_records)
        fig_scat, axes_scat = plt.subplots(2, 3, figsize=(18, 12))
        axes_scat = axes_scat.flatten()
        for i, feat in enumerate(FEATURES):
            d_col = f'Delta_{feat}'
            # CLEAN INF AND NAN VALUES
            clean = delta_df[['Duty_Percent', d_col]].replace([np.inf, -np.inf], np.nan).dropna()
            sns.scatterplot(data=clean, x='Duty_Percent', y=d_col, ax=axes_scat[i], alpha=0.6)
            
            if len(clean) > 2 and clean['Duty_Percent'].std() > 0 and clean[d_col].std() > 0:
                r, p = pearsonr(clean['Duty_Percent'], clean[d_col])
                axes_scat[i].set_title(f"Delta {feat}\nr={r:.2f}, p={p:.3f}")
            else:
                axes_scat[i].set_title(f"Delta {feat} (Not Enough Var)")
        plt.tight_layout(); fig_scat.savefig(os.path.join(args.out_dir, "Activity_Correlation_vs_Duty.png"), dpi=300); plt.close(fig_scat)
        delta_df.to_csv(os.path.join(args.out_dir, "Pulse_Delta_Features.csv"), index=False)
    
    print("Success! Generated grids, boxplots, and correlation scatters.")

if __name__ == "__main__":
    main()