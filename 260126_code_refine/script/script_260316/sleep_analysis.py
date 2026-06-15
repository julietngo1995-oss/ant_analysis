import sys, os, glob, argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

try:
    import numpy.rec
    sys.modules['numpy.rec'] = numpy.rec
except: pass

CONFIG = {
    'FPS': 24,
    'BP_CENTER': '0',
    'STABLE_SPEED_THRESH': 50.0, 'MIN_STABLE_SECONDS': 1,
    'SLEEP_ANGLE_IN_MAX': 90.0, 'SLEEP_VELOCITY_MAX': 60.0      
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True)
    p.add_argument('--stim_csv', required=True)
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
        if f'X_{CONFIG["BP_CENTER"]}' in df.columns:
            df['Speed'] = np.sqrt(df.groupby('TrackID')[f'X_{CONFIG["BP_CENTER"]}'].diff()**2 + df.groupby('TrackID')[f'Y_{CONFIG["BP_CENTER"]}'].diff()**2) * CONFIG['FPS']
        else:
            df['Speed'] = np.nan
            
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
            
        df['Sec_Bin'] = df['Frame'] // CONFIG['FPS']
        agg_funcs = {'Speed': 'mean'}
        for col in angle_cols + v_cols: agg_funcs[col] = 'mean'
        sec_df = df.groupby(['TrackID', 'Sec_Bin']).agg(agg_funcs).reset_index()
        return sec_df
    except: return None

def main():
    args = parse_args(); os.makedirs(args.out_dir, exist_ok=True)
    stim_df = pd.read_csv(args.stim_csv)
    
    first_pulse_sec = stim_df['camframe'].min() // CONFIG['FPS']
    last_pulse_sec = stim_df['camframe'].max() // CONFIG['FPS']
    
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_chunk, f): f for f in glob.glob(os.path.join(args.input_dir, "*.npy"))}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Sleep Analysis"):
            res = future.result()
            if res is not None: results.append(res)
            
    if not results: return
    
    # --- CRITICAL FIX: Average overlapping chunk boundaries to prevent duplicate indices ---
    full_df = pd.concat(results, ignore_index=True)
    full_df = full_df.groupby(['TrackID', 'Sec_Bin']).mean().reset_index().sort_values(['TrackID', 'Sec_Bin'])
    
    full_df['Is_Immobile'] = (full_df['Speed'] < CONFIG['STABLE_SPEED_THRESH']).astype(int)
    full_df['Immobile_Bout'] = (full_df.groupby('TrackID')['Is_Immobile'].diff() != 0).cumsum()
    v_bouts = full_df[full_df['Is_Immobile'] == 1].groupby(['TrackID', 'Immobile_Bout']).size()
    v_bouts = v_bouts[v_bouts >= CONFIG['MIN_STABLE_SECONDS']].index
    
    full_df['Is_Stationary_Phase'] = 0
    full_df.loc[full_df.set_index(['TrackID', 'Immobile_Bout']).index.isin(v_bouts), 'Is_Stationary_Phase'] = 1
    
    a_cols = [c for c in full_df.columns if c.startswith('Angle_')]
    v_cols = [c for c in full_df.columns if c.startswith('AngVel_')]
    
    full_df['Is_Asleep'] = 0
    sleep_mask = (full_df['Is_Stationary_Phase'] == 1) & (full_df[a_cols] < CONFIG['SLEEP_ANGLE_IN_MAX']).all(axis=1) & (full_df[v_cols] < CONFIG['SLEEP_VELOCITY_MAX']).all(axis=1)
    full_df.loc[sleep_mask, 'Is_Asleep'] = 1

    # --- EXPAND TO CONTINUOUS TIMELINE (0 to max_sec) ---
    max_sec = 0
    if not full_df.empty:
        max_sec = int(full_df['Sec_Bin'].max())
        all_secs = np.arange(0, max_sec + 1)
        all_tracks = full_df['TrackID'].unique()
        
        multi_idx = pd.MultiIndex.from_product([all_tracks, all_secs], names=['TrackID', 'Sec_Bin'])
        full_df = full_df.set_index(['TrackID', 'Sec_Bin']).reindex(multi_idx).reset_index()
        
        # Fill missing state boolean markers with 0
        full_df['Is_Immobile'] = full_df['Is_Immobile'].fillna(0).astype(int)
        full_df['Is_Stationary_Phase'] = full_df['Is_Stationary_Phase'].fillna(0).astype(int)
        full_df['Is_Asleep'] = full_df['Is_Asleep'].fillna(0).astype(int)

    conditions = [
        (full_df['Sec_Bin'] < first_pulse_sec),
        (full_df['Sec_Bin'] >= first_pulse_sec) & (full_df['Sec_Bin'] <= last_pulse_sec),
        (full_df['Sec_Bin'] > last_pulse_sec)
    ]
    choices = ['Pre-Stim', 'Stim-Phase', 'Post-Stim']
    full_df['Phase'] = np.select(conditions, choices, default='Unknown')

    # Pre-calculate accurate phase durations in hours
    dur_total = max(1, max_sec + 1) / 3600.0
    dur_pre = max(1, first_pulse_sec) / 3600.0
    dur_stim = max(1, last_pulse_sec - first_pulse_sec + 1) / 3600.0
    dur_post = max(1, max_sec - last_pulse_sec) / 3600.0

    sleep_records = []
    for tid, g in full_df.groupby('TrackID'):
        
        # 1-hour specific masks
        m_before_1h = (g['Sec_Bin'] >= first_pulse_sec - 3600) & (g['Sec_Bin'] < first_pulse_sec)
        m_during_1h = (g['Sec_Bin'] >= first_pulse_sec) & (g['Sec_Bin'] < first_pulse_sec + 3600)
        m_after_1h  = (g['Sec_Bin'] > last_pulse_sec) & (g['Sec_Bin'] <= last_pulse_sec + 3600)

        # 1. Total Timeline
        sleep_records.append({
            'TrackID': tid, 'Phase': 'Total_Timeline', 
            'Phase_Duration_Seconds': len(g), 
            'Sleep_Seconds': g['Is_Asleep'].sum(),
            'Sleep_Sec_per_Hour': g['Is_Asleep'].sum() / dur_total
        })
        
        # 2. Global Phases
        for phase, dur_hr in zip(choices, [dur_pre, dur_stim, dur_post]):
            phase_data = g[g['Phase'] == phase]
            p_sleep = phase_data['Is_Asleep'].sum()
            sleep_records.append({
                'TrackID': tid, 'Phase': phase, 
                'Phase_Duration_Seconds': len(phase_data), 
                'Sleep_Seconds': p_sleep,
                'Sleep_Sec_per_Hour': p_sleep / dur_hr
            })
            
        # 3. Strict 1-Hour Bins (raw sleep sum is directly the sec/hour metric)
        sleep_records.append({'TrackID': tid, 'Phase': 'Before_1h', 'Phase_Duration_Seconds': 3600, 'Sleep_Seconds': g.loc[m_before_1h, 'Is_Asleep'].sum(), 'Sleep_Sec_per_Hour': g.loc[m_before_1h, 'Is_Asleep'].sum()})
        sleep_records.append({'TrackID': tid, 'Phase': 'During_1h', 'Phase_Duration_Seconds': 3600, 'Sleep_Seconds': g.loc[m_during_1h, 'Is_Asleep'].sum(), 'Sleep_Sec_per_Hour': g.loc[m_during_1h, 'Is_Asleep'].sum()})
        sleep_records.append({'TrackID': tid, 'Phase': 'After_1h',  'Phase_Duration_Seconds': 3600, 'Sleep_Seconds': g.loc[m_after_1h, 'Is_Asleep'].sum(),  'Sleep_Sec_per_Hour': g.loc[m_after_1h, 'Is_Asleep'].sum()})

    summary_df = pd.DataFrame(sleep_records)
    summary_df.to_csv(os.path.join(args.out_dir, "Sleep_Sec_Per_Hour_Summary.csv"), index=False)
    
    # Export full continuous timeline with requested columns
    export_cols = [
        'Sec_Bin', 'TrackID', 'Speed', 
        'Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg', 
        'AngVel_InL_deg', 'AngVel_OutL_deg', 'AngVel_InR_deg', 'AngVel_OutR_deg', 
        'Is_Immobile', 'Immobile_Bout', 'Is_Stationary_Phase', 'Is_Asleep'
    ]
    export_cols = [c for c in export_cols if c in full_df.columns]
    
    # Save the continuous timeline data
    full_df[export_cols].to_csv(os.path.join(args.out_dir, "Sleep_Phase_Raw_Data.csv"), index=False)
    
    # Filter strictly for the sleep state and save to a separate CSV
    sleep_only_df = full_df[full_df['Is_Asleep'] == 1]
    sleep_only_df[export_cols].to_csv(os.path.join(args.out_dir, "Sleep_Only_Filtered_Data.csv"), index=False)
    
    print("Success! Continuous sleep tracking and filtered sleep data exported.")

if __name__ == "__main__":
    main()