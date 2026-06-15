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
# DESCRIPTION: 
# 1. Boxplots: Global timeline (1h Before 1st pulse, 1h During, 1h After last pulse).
# 2. 50-Pulse Grids: Speed ±5 mins around pulses (Best Ant & All Ants Mean±SEM).
# 3. Correlation: 1-min Delta (During - Before), plotting 50 pulses (Mean±SEM).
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
    
    # ---------------------------------------------------------
    # 1. Global Boxplots (1h Before, 1h During, 1h After)
    # ---------------------------------------------------------
    first_pulse_sec = stim_df['camframe'].min() // CONFIG['FPS']
    last_pulse_sec = stim_df['camframe'].max() // CONFIG['FPS']
    
    c_before = (full_df['Sec_Bin'] >= first_pulse_sec - 3600) & (full_df['Sec_Bin'] < first_pulse_sec)
    c_during = (full_df['Sec_Bin'] >= first_pulse_sec) & (full_df['Sec_Bin'] < first_pulse_sec + 3600)
    c_after = (full_df['Sec_Bin'] > last_pulse_sec) & (full_df['Sec_Bin'] <= last_pulse_sec + 3600)
    
    full_df['Global_Phase'] = np.select([c_before, c_during, c_after], ['Before (1h)', 'During (1h)', 'After (1h)'], default='Other')
    box_df = full_df[full_df['Global_Phase'] != 'Other'].copy()
    box_df['Global_Phase'] = pd.Categorical(box_df['Global_Phase'], categories=['Before (1h)', 'During (1h)', 'After (1h)'], ordered=True)
    
    if not box_df.empty:
        phase_agg = box_df.groupby(['TrackID', 'Global_Phase'])[FEATURES].mean().reset_index()
        fig_box, axes_box = plt.subplots(2, 3, figsize=(18, 12))
        axes_box = axes_box.flatten()
        for i, feat in enumerate(FEATURES):
            sns.boxplot(data=phase_agg, x='Global_Phase', y=feat, ax=axes_box[i], palette='Set2', showfliers=False)
            axes_box[i].set_title(f"{feat} by Phase")
            axes_box[i].set_xlabel("")
        plt.tight_layout(); fig_box.savefig(os.path.join(args.out_dir, "Activities_Before_During_After_Boxplots.png"), dpi=300); plt.close(fig_box)

    # ---------------------------------------------------------
    # 2. Extract Data for 50-Pulse Grids (±5 mins) & Correlation
    # ---------------------------------------------------------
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
    
    # --- A. 50-Pulse Grids ---
    best_id = per_sec_df['TrackID'].value_counts().index[0]
    best_df = per_sec_df[per_sec_df['TrackID'] == best_id].copy()
    unique_pulses = sorted(per_sec_df['PulseID'].unique())
    cols = 5; rows = math.ceil(len(unique_pulses) / cols)
    
    # Grid: Best Ant
    fig_b, axes_b = plt.subplots(rows, cols, figsize=(25, 4 * rows), sharex=True, sharey=True)
    axes_b = axes_b.flatten()
    for i, p_id in enumerate(unique_pulses):
        evt = best_df[best_df['PulseID'] == p_id]
        if not evt.empty:
            sns.lineplot(data=evt, x='Relative_Sec', y='Avg_Speed_px_frame', ax=axes_b[i], color='purple')
            axes_b[i].axvline(x=0, color='red', linestyle='--')
            axes_b[i].set_title(f"Pulse {int(p_id)} (Best Ant)")
    plt.tight_layout(); fig_b.savefig(os.path.join(args.out_dir, "Grid_BestAnt_Pulse.png"), dpi=300); plt.close(fig_b)

    # Grid: All Ants (Mean + SEM)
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
    # 3. Correlation Scatters (1-min Delta, 50 Pulses Mean±SEM)
    # ---------------------------------------------------------
    min_mask = (per_sec_df['Relative_Sec'] >= -60) & (per_sec_df['Relative_Sec'] <= 60)
    corr_df = per_sec_df[min_mask].copy()
    corr_df['Phase_1m'] = np.where(corr_df['Relative_Sec'] < 0, 'Before_1m', 'During_1m')
    
    ant_pulse_agg = corr_df.groupby(['PulseID', 'Duty_Percent', 'TrackID', 'Phase_1m'])[FEATURES].mean().reset_index()
    
    delta_records = []
    for (p_id, duty), g in ant_pulse_agg.groupby(['PulseID', 'Duty_Percent']):
        for tid in g['TrackID'].unique():
            t_data = g[g['TrackID'] == tid].set_index('Phase_1m')
            if 'Before_1m' in t_data.index and 'During_1m' in t_data.index:
                rec = {'PulseID': p_id, 'TrackID': tid, 'Duty_Percent': duty}
                for feat in FEATURES:
                    rec[f'Delta_{feat}'] = t_data.loc['During_1m', feat] - t_data.loc['Before_1m', feat]
                delta_records.append(rec)
                
    if delta_records:
        delta_df = pd.DataFrame(delta_records)
        
        agg_dict = {}
        for feat in FEATURES:
            agg_dict[f'{feat}_mean'] = pd.NamedAgg(column=f'Delta_{feat}', aggfunc='mean')
            agg_dict[f'{feat}_sem'] = pd.NamedAgg(column=f'Delta_{feat}', aggfunc='sem')
            
        pulse_deltas = delta_df.groupby(['PulseID', 'Duty_Percent']).agg(**agg_dict).reset_index()
        
        fig_scat, axes_scat = plt.subplots(2, 3, figsize=(18, 12))
        axes_scat = axes_scat.flatten()
        
        for i, feat in enumerate(FEATURES):
            mean_col = f'{feat}_mean'
            sem_col = f'{feat}_sem'
            
            plot_df = pulse_deltas.replace([np.inf, -np.inf], np.nan).dropna(subset=['Duty_Percent', mean_col]).copy()
            plot_df[sem_col] = plot_df[sem_col].fillna(0)
            
            x_vals = plot_df['Duty_Percent'].values
            y_means = plot_df[mean_col].values
            y_sems = plot_df[sem_col].values
            
            axes_scat[i].errorbar(x_vals, y_means, yerr=y_sems, fmt='o', color='teal', ecolor='gray', capsize=4, alpha=0.8)
            
            if len(x_vals) > 2 and np.std(x_vals) > 0 and np.std(y_means) > 0:
                r, p = pearsonr(x_vals, y_means)
                axes_scat[i].set_title(f"Delta {feat} (1-min)\nr={r:.2f}, p={p:.3f}")
                m, b = np.polyfit(x_vals, y_means, 1)
                axes_scat[i].plot(x_vals, m*x_vals + b, color='red', linestyle='--', alpha=0.6)
            else:
                axes_scat[i].set_title(f"Delta {feat}\n(Not Enough Var)")
                
            axes_scat[i].set_xlabel("Duty Percent (%)")
            axes_scat[i].set_ylabel(f"Mean $\\Delta$ {feat} ± SEM")
            
        plt.tight_layout(); fig_scat.savefig(os.path.join(args.out_dir, "Activity_Correlation_vs_Duty_50Points.png"), dpi=300); plt.close(fig_scat)
        delta_df.to_csv(os.path.join(args.out_dir, "Pulse_1Min_Delta_Features_AllAnts.csv"), index=False)
        pulse_deltas.to_csv(os.path.join(args.out_dir, "Pulse_1Min_Delta_Features_Aggregated.csv"), index=False)

    print("Success! Generated global boxplots, 50-pulse grids, and 50-point correlation scatters.")

if __name__ == "__main__":
    main()