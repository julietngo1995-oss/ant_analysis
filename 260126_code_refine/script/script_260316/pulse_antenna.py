import os, glob, argparse, math
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# DESCRIPTION: 
# 1. Boxplots: Global timeline (1h Before 1st pulse, 1h During, 1h After last pulse).
# 2. 50-Pulse Grids: AngVel ±5 mins around pulses (Best Ant & All Ants Mean±SEM).
# 3. Correlation: 1-min Delta (During - Before), plotting 50 pulses (Mean±SEM).
# ==============================================================================

CONFIG = {'FPS': 24, 'BP_CENTER': '0'}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True)
    p.add_argument('--stim_csv', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--workers', type=int, default=16)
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
        
        v_5_4 = get_vec(df, '5', '4'); v_5_6 = get_vec(df, '5', '6')
        v_4_1 = get_vec(df, '4', '1'); v_4_5 = get_vec(df, '4', '5')
        v_8_7 = get_vec(df, '8', '7'); v_8_9 = get_vec(df, '8', '9')
        v_7_1 = get_vec(df, '7', '1'); v_7_8 = get_vec(df, '7', '8')
        
        df['Angle_InL_deg'] = 360.0 - angle_between(v_5_4, v_5_6)
        df['Angle_OutL_deg'] = angle_between(v_4_1, v_4_5)
        df['Angle_InR_deg'] = angle_between(v_8_7, v_8_9)
        df['Angle_OutR_deg'] = 360.0 - angle_between(v_7_1, v_7_8)
        
        angle_cols = ['Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg']
        v_cols = []
        for col in angle_cols:
            v_col = col.replace('Angle_', 'AngVel_')
            diffs = df.groupby('TrackID')[col].diff()
            diffs = (diffs + 180) % 360 - 180
            df[v_col] = diffs.abs() * CONFIG['FPS']
            v_cols.append(v_col)
            
        df['Avg_Total_Vel'] = df[v_cols].mean(axis=1)
        df['Sec_Bin'] = df['Frame'] // CONFIG['FPS']
        return df.groupby(['TrackID', 'Sec_Bin'])['Avg_Total_Vel'].mean().reset_index()
    except: return None

def main():
    args = parse_args(); os.makedirs(args.out_dir, exist_ok=True)
    stim_df = pd.read_csv(args.stim_csv); results = []
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_chunk, f): f for f in glob.glob(os.path.join(args.input_dir, "*.npy"))}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting Pulse Antenna"):
            res = future.result(); 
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
        phase_agg = box_df.groupby(['TrackID', 'Global_Phase'])['Avg_Total_Vel'].mean().reset_index()
        fig_box, ax_box = plt.subplots(figsize=(8, 6))
        sns.boxplot(data=phase_agg, x='Global_Phase', y='Avg_Total_Vel', ax=ax_box, palette='Set2', showfliers=False)
        ax_box.set_title("Antenna Angular Velocity by Global Phase")
        ax_box.set_xlabel("")
        ax_box.set_ylabel("Avg AngVel (Deg/s)")
        plt.tight_layout(); fig_box.savefig(os.path.join(args.out_dir, "Antenna_Before_During_After_Boxplots.png"), dpi=300); plt.close(fig_box)

    # ---------------------------------------------------------
    # 2. Extract Data for 50-Pulse Grids (±5 mins)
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
            sns.lineplot(data=evt, x='Relative_Sec', y='Avg_Total_Vel', ax=axes_b[i], color='purple')
            axes_b[i].axvline(x=0, color='red', linestyle='--')
            axes_b[i].set_title(f"Pulse {int(p_id)} (Best Ant)")
    plt.tight_layout(); fig_b.savefig(os.path.join(args.out_dir, "Grid_BestAnt_Pulse.png"), dpi=300); plt.close(fig_b)

    # Grid: All Ants (Mean + SEM)
    fig_a, axes_a = plt.subplots(rows, cols, figsize=(25, 4 * rows), sharex=True, sharey=True)
    axes_a = axes_a.flatten()
    sum_df = per_sec_df.groupby(['PulseID', 'Relative_Sec'])['Avg_Total_Vel'].agg(['mean', 'sem']).reset_index()
    for i, p_id in enumerate(unique_pulses):
        p_data = sum_df[sum_df['PulseID'] == p_id].dropna(subset=['mean'])
        if not p_data.empty:
            axes_a[i].plot(p_data['Relative_Sec'], p_data['mean'], color='darkviolet', linewidth=1.5)
            axes_a[i].fill_between(p_data['Relative_Sec'], p_data['mean'] - p_data['sem'], p_data['mean'] + p_data['sem'], color='darkviolet', alpha=0.3)
            axes_a[i].axvline(x=0, color='red', linestyle='--')
            axes_a[i].set_title(f"Pulse {int(p_id)} (All Ants Mean±SEM)")
    plt.tight_layout(); fig_a.savefig(os.path.join(args.out_dir, "Grid_AllAnts_Pulse.png"), dpi=300); plt.close(fig_a)

    # ---------------------------------------------------------
    # 3. Correlation Scatter (1-min Delta, 50 Pulses Mean±SEM)
    # ---------------------------------------------------------
    min_mask = (per_sec_df['Relative_Sec'] >= -60) & (per_sec_df['Relative_Sec'] <= 60)
    corr_df = per_sec_df[min_mask].copy()
    corr_df['Phase_1m'] = np.where(corr_df['Relative_Sec'] < 0, 'Before_1m', 'During_1m')
    
    ant_pulse_agg = corr_df.groupby(['PulseID', 'Duty_Percent', 'TrackID', 'Phase_1m'])['Avg_Total_Vel'].mean().reset_index()
    
    delta_records = []
    for (p_id, duty), g in ant_pulse_agg.groupby(['PulseID', 'Duty_Percent']):
        for tid in g['TrackID'].unique():
            t_data = g[g['TrackID'] == tid].set_index('Phase_1m')
            if 'Before_1m' in t_data.index and 'During_1m' in t_data.index:
                delta_records.append({
                    'PulseID': p_id, 'TrackID': tid, 'Duty_Percent': duty,
                    'Delta_Avg_Total_Vel': t_data.loc['During_1m', 'Avg_Total_Vel'] - t_data.loc['Before_1m', 'Avg_Total_Vel']
                })
                
    if delta_records:
        delta_df = pd.DataFrame(delta_records)
        pulse_deltas = delta_df.groupby(['PulseID', 'Duty_Percent']).agg(
            mean_delta=pd.NamedAgg(column='Delta_Avg_Total_Vel', aggfunc='mean'),
            sem_delta=pd.NamedAgg(column='Delta_Avg_Total_Vel', aggfunc='sem')
        ).reset_index()
        
        fig_scat, ax_scat = plt.subplots(figsize=(8, 6))
        plot_df = pulse_deltas.replace([np.inf, -np.inf], np.nan).dropna(subset=['Duty_Percent', 'mean_delta']).copy()
        plot_df['sem_delta'] = plot_df['sem_delta'].fillna(0)
        
        x_vals = plot_df['Duty_Percent'].values
        y_means = plot_df['mean_delta'].values
        y_sems = plot_df['sem_delta'].values
        
        ax_scat.errorbar(x_vals, y_means, yerr=y_sems, fmt='o', color='darkviolet', ecolor='gray', capsize=4, alpha=0.8)
        
        if len(x_vals) > 2 and np.std(x_vals) > 0 and np.std(y_means) > 0:
            r, p = pearsonr(x_vals, y_means)
            ax_scat.set_title(f"Delta Antenna Angular Velocity (1-min)\nr={r:.2f}, p={p:.3f}")
            m, b = np.polyfit(x_vals, y_means, 1)
            ax_scat.plot(x_vals, m*x_vals + b, color='red', linestyle='--', alpha=0.6)
        else:
            ax_scat.set_title("Delta Antenna Angular Velocity (Not Enough Var)")
            
        ax_scat.set_xlabel("Duty Percent (%)")
        ax_scat.set_ylabel("Mean $\\Delta$ AngVel (Deg/s) ± SEM")
        plt.tight_layout()
        fig_scat.savefig(os.path.join(args.out_dir, "Antenna_Vel_Correlation_vs_Duty_50Points.png"), dpi=300)
        plt.close(fig_scat)
        
        delta_df.to_csv(os.path.join(args.out_dir, "Antenna_1Min_Delta_Features_AllAnts.csv"), index=False)
        pulse_deltas.to_csv(os.path.join(args.out_dir, "Antenna_1Min_Delta_Features_Aggregated.csv"), index=False)
        
    print("Success! Generated global boxplots, 50-pulse grids, and 50-point correlation scatters.")

if __name__ == "__main__":
    main()