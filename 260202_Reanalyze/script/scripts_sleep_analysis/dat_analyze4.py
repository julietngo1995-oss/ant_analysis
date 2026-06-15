import os
import re
import glob
import cv2
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import concurrent.futures

from datetime import datetime, timedelta
from itertools import combinations
from tqdm import tqdm
from scipy.stats import ttest_ind, ttest_rel, ks_2samp, gaussian_kde
from scipy.interpolate import interp1d
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, leaves_list, fcluster, dendrogram
from statsmodels.stats.multitest import multipletests
from joblib import Parallel, delayed

# =============================================================================
# 1. CONFIGURATION & DIRECTORIES
# =============================================================================

# Paths defined by user (Adapted to relative for portability)
base_dir_rel = r"data/30min_segments/"
base_dir = os.path.abspath(base_dir_rel)
output_dir = os.path.join(base_dir, 'analyzed')
out_fig_dir = os.path.join(output_dir, "figures", "Sleep_pattern")

# Create directories
os.makedirs(output_dir, exist_ok=True)
os.makedirs(out_fig_dir, exist_ok=True)
os.makedirs(os.path.join(out_fig_dir, "KDE_comparison"), exist_ok=True)

print(f"Base Directory: {base_dir}")
print(f"Output Directory: {output_dir}")
print(f"Figures Directory: {out_fig_dir}")

# Camera settings
camera_numbers = ['cam14', 'cam12', 'cam17', 'cam19']
fps = 28

# Time definitions for phases
PHASE_TIMES = {
    'Baseline': (datetime(2024, 1, 17, 11, 0, 0), datetime(2024, 1, 17, 16, 0, 0)),
    'SD':       (datetime(2024, 1, 17, 16, 0, 0), datetime(2024, 1, 17, 20, 0, 0)),
    'Recovery': (datetime(2024, 1, 18, 1, 0, 0),  datetime(2024, 1, 18, 5, 0, 0))
}

# =============================================================================
# 2. DATA LOADING & INTEGRATION
# =============================================================================

def load_and_integrate_data():
    integrated_csv_path = os.path.join(output_dir, 'integrated_dataframe.csv')
    
    if os.path.exists(integrated_csv_path):
        print(f"Loading existing integrated dataframe from {integrated_csv_path}...")
        df = pd.read_csv(integrated_csv_path)
    else:
        # Fallback to standard name if legacy not found
        alt_path = os.path.join(output_dir, 'integrated_dataframe.csv')
        if os.path.exists(alt_path):
            print(f"Loading existing integrated dataframe from {alt_path}...")
            df = pd.read_csv(alt_path)
        else:
            print("Constructing integrated dataframe from raw CSVs...")
            df_list = []
            for cam in camera_numbers:
                input_dir = os.path.join(base_dir, f'{cam}', 'refined', 'df')
                if not os.path.exists(input_dir):
                    print(f"Warning: Directory not found {input_dir}")
                    continue

                for filename in os.listdir(input_dir):
                    if filename.endswith('.csv'):
                        parts = filename.split('_')
                        timestamp = None
                        for part in parts:
                            if re.match(r'\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}', part):
                                timestamp = part
                                break
                        if timestamp is None: continue

                        file_path = os.path.join(input_dir, filename)
                        try:
                            temp_df = pd.read_csv(file_path)
                            if temp_df.empty: continue
                            temp_df['timestamp'] = timestamp
                            temp_df['camera'] = cam
                            df_list.append(temp_df)
                        except pd.errors.EmptyDataError:
                            continue
            
            if df_list:
                df = pd.concat(df_list, ignore_index=True)
                df.to_csv(integrated_csv_path, index=False)
            else:
                print("No data found. Exiting.")
                return pd.DataFrame()

    if 'animal' in df.columns:
        df = df.rename(columns={'animal': 'track_id'})
    
    # Standardize timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='%Y-%m-%d-%H-%M-%S')
    reference_time = pd.to_datetime('2024-01-17 16:00:00')
    df['elapsed_time_hours'] = (df['timestamp'] - reference_time).dt.total_seconds() / 3600.0

    if 'elapsed_time' in df.columns:
        df['abs_start_time'] = df['timestamp'] + pd.to_timedelta(df['elapsed_time'], unit='s')
        if 'end_frame' in df.columns and 'start_frame' in df.columns:
            duration_sec = (df['end_frame'] - df['start_frame']) / fps
            df['abs_end_time'] = df['abs_start_time'] + pd.to_timedelta(duration_sec, unit='s')
    
    # Ensure abs_start_time is datetime
    df['abs_start_time'] = pd.to_datetime(df['abs_start_time'])
    
    return df.dropna()

# =============================================================================
# 3. VIDEO UTILITIES
# =============================================================================

def find_npy_files(directory, camera="cam14"):
    npy_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.npy') and 'analysis_refined' in file and camera in root:
                npy_files.append(os.path.join(root, file))
    return npy_files

def get_video_metadata(npy_file):
    pattern = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})_video_(.*)_frames_(\d+)-(\d+)\.analysis_refined\.npy")
    match = pattern.search(npy_file)
    if match:
        start_time = datetime.strptime(match.group(1), '%Y-%m-%d-%H-%M-%S')
        video_name = match.group(2)
        start_frame = int(match.group(3))
        end_frame = int(match.group(4))
        return start_time, video_name, start_frame, end_frame
    return None, None, None, None

def load_tracks_and_ids(npy_file):
    tracks = np.load(npy_file)
    aruco_id_file = os.path.join(os.path.dirname(npy_file), 'aruco_ids', os.path.basename(npy_file).replace('.npy', '_arucoIds.npy'))
    aruco_ids = np.load(aruco_id_file)
    return tracks, aruco_ids

def interpolate_missing_tracks_for_aruco(tracks, aruco_ids, aruco_id, part_ids=[0,3,4,5,6,7]):
    found = np.where(aruco_ids == aruco_id)
    if len(found[0]) == 0: return None
    aruco_idx = found[1][0] if aruco_ids.ndim == 2 else found[0][0]
    num_frames = tracks.shape[3]
    interpolated_mask = np.zeros(num_frames, dtype=bool)

    for part_id in part_ids:
        x_data = tracks[aruco_idx, 0, part_id, :].copy()
        y_data = tracks[aruco_idx, 1, part_id, :].copy()
        nan_mask = np.isnan(x_data) | np.isnan(y_data)
        interpolated_mask[nan_mask] = True
        
        # Simple 1D interpolation helper
        def interp_1d_arr(arr):
            n = len(arr)
            valid = ~np.isnan(arr)
            if valid.sum() < 2: 
                if valid.sum() == 1: return np.full(n, arr[valid][0])
                return arr
            return np.interp(np.arange(n), np.arange(n)[valid], arr[valid])

        tracks[aruco_idx, 0, part_id, :] = interp_1d_arr(x_data)
        tracks[aruco_idx, 1, part_id, :] = interp_1d_arr(y_data)
    return interpolated_mask

def generate_cropped_video_mp4(tracks, aruco_ids, aruco_id, start_frame, end_frame, 
                               start_time, video_head_frame, video_path, output_path, 
                               event_frames=None, crop_size=1200, radius=200, interpolated_mask=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return
    
    fps_vid = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps_vid, (crop_size, crop_size))

    found = np.where(aruco_ids == aruco_id)
    if len(found[0]) == 0: return
    aruco_idx = found[1][0] if aruco_ids.ndim == 2 else found[0][0]

    cap.set(cv2.CAP_PROP_POS_FRAMES, video_head_frame + start_frame - 1)
    frame_idx = 0
    focal_part_ids = [0, 3, 4, 5, 6, 7]
    last_valid_center = None

    while cap.isOpened() and frame_idx <= (end_frame - start_frame):
        ret, frame_img = cap.read()
        if not ret: break
        
        curr_track_frame = start_frame + frame_idx
        
        # Center crop on body part 3
        cx = tracks[aruco_idx, 0, 3, curr_track_frame]
        cy = tracks[aruco_idx, 1, 3, curr_track_frame]
        
        if np.isnan(cx) or np.isnan(cy):
            if last_valid_center: cx, cy = last_valid_center
            else: 
                frame_idx += 1
                continue
        else:
            last_valid_center = (cx, cy)
            
        x_start = int(max(cx - crop_size // 2, 0))
        y_start = int(max(cy - crop_size // 2, 0))
        cropped = frame_img[y_start:y_start+crop_size, x_start:x_start+crop_size]
        
        if cropped.shape[0] != crop_size or cropped.shape[1] != crop_size:
            cropped = cv2.resize(cropped, (crop_size, crop_size))
            
        # Draw overlay
        if interpolated_mask is not None and interpolated_mask[curr_track_frame]:
            cv2.putText(cropped, 'Interpolation', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
            
        ts_text = (start_time + timedelta(seconds=frame_idx/fps_vid)).strftime('%Y-%m-%d %H:%M:%S')
        cv2.putText(cropped, ts_text, (10, crop_size - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(cropped)
        frame_idx += 1
        
    cap.release()
    out.release()

# =============================================================================
# 4. BASIC STATISTICAL PLOTTING (Violin & KDE)
# =============================================================================

def bin_time(t):
    if -4 <= t < -2: return "(-4,-2)"
    elif -2 <= t < 0: return "(-2,0)"
    elif 0 <= t < 2: return "(0,2)"
    elif 2 <= t < 4: return "(2,4)"
    elif 4 <= t < 6: return "(4,6)"
    elif 6 <= t < 8: return "(6,8)"
    elif 8 <= t < 10: return "(8,10)"
    elif 10 <= t < 12: return "(10,12)"
    elif 12 <= t < 14: return "(12,14)"
    elif 14 <= t < 16: return "(14,16)"
    elif 16 <= t < 18: return "(16,18)"
    else: return np.nan

def plot_time_bins_violin(df):
    print("Generating Time Bin Violin Plots...")
    df_violin = df.copy()
    df_violin['time_bin'] = df_violin['elapsed_time_hours'].apply(bin_time)
    df_violin.dropna(subset=['time_bin'], inplace=True)
    
    time_bin_order = ["(-4,-2)", "(-2,0)", "(0,2)", "(2,4)", "(4,6)", 
                      "(6,8)", "(8,10)", "(10,12)", "(12,14)", "(14,16)", "(16,18)"]
    baseline_bins = ["(-4,-2)", "(-2,0)"]

    feature_columns = [col for col in df.columns if (('velocity' in col or 'accumulated_distance' in col or 'avg_angle' in col) and col != 'avg_angular_velocity')]

    for col in feature_columns:
        plt.figure(figsize=(12, 6))
        plot_data = df_violin[[col, 'time_bin']].copy()
        
        if 'avg_angle' not in col:
            plot_data[col] = plot_data[col].abs()
            if 'velocity' in col or 'accumulated_distance' in col:
                plot_data[col] = np.log10(plot_data[col].replace(0, 1e-6))

        # Stats against baseline
        baseline_data = plot_data[plot_data['time_bin'].isin(baseline_bins)][col]
        p_values = {}
        bins_to_test = [tb for tb in time_bin_order if tb not in baseline_bins]
        
        for tb in bins_to_test:
            bin_data = plot_data[plot_data['time_bin'] == tb][col]
            if len(bin_data) > 0 and len(baseline_data) > 0:
                _, p_val = ttest_ind(bin_data, baseline_data, nan_policy='omit')
                p_values[tb] = p_val
            else:
                p_values[tb] = np.nan

        p_vals_list = [p for p in p_values.values() if not np.isnan(p)]
        corrected_p_dict = {}
        if len(p_vals_list) > 0:
            _, pvals_corrected, _, _ = multipletests(p_vals_list, alpha=0.05, method='fdr_bh')
            j = 0
            for tb in bins_to_test:
                if not np.isnan(p_values[tb]):
                    corrected_p_dict[tb] = pvals_corrected[j]
                    j += 1
        else:
            corrected_p_dict = {tb: np.nan for tb in bins_to_test}

        ax = sns.violinplot(x='time_bin', y=col, data=plot_data, order=time_bin_order, inner="quartile")
        
        for tb in bins_to_test:
            p_val_corr = corrected_p_dict.get(tb, np.nan)
            if not np.isnan(p_val_corr):
                marker = "**" if p_val_corr < 0.01 else "*" if p_val_corr < 0.05 else ""
                if marker:
                    x_coord = time_bin_order.index(tb)
                    y_max = plot_data[plot_data['time_bin'] == tb][col].max()
                    ax.text(x_coord, y_max * 1.1, marker, ha='center', color='black', fontsize=14)

        plt.title(f'{col} by Time Bin')
        plt.xlabel('Time Bin (Elapsed Hours)')
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(out_fig_dir, f"violin_timebin_{col.replace('/', '_')}.png"), dpi=300)
        plt.close()

def plot_kde_comparison(df):
    print("Generating KDE Comparison Plots...")
    df_violin = df.copy()
    df_violin['time_bin'] = df_violin['elapsed_time_hours'].apply(bin_time)
    
    df_bin_1 = df_violin[df_violin['time_bin'].isin(["(0,2)", "(2,4)"])]
    df_bin_2 = df_violin[df_violin['time_bin'].isin(["(8,10)", "(10,12)"])]
    
    feature_columns = [col for col in df.columns if (('velocity' in col or 'accumulated_distance' in col or 'avg_angle' in col) and col != 'avg_angular_velocity')]
    
    for col in feature_columns:
        data_1 = df_bin_1[col].dropna()
        data_2 = df_bin_2[col].dropna()
        if len(data_1) < 2 or len(data_2) < 2: continue

        if 'velocity' in col or 'accumulated_distance' in col:
            data_1 = np.log10(np.abs(data_1).replace(0, 1e-6))
            data_2 = np.log10(np.abs(data_2).replace(0, 1e-6))

        try:
            kde_1 = gaussian_kde(data_1)
            kde_2 = gaussian_kde(data_2)
            x_vals = np.linspace(min(data_1.min(), data_2.min()), max(data_1.max(), data_2.max()), 100)
            
            plt.figure(figsize=(8, 6))
            plt.plot(x_vals, kde_1(x_vals), '--', color='blue', label="(0,4)h")
            plt.plot(x_vals, kde_2(x_vals), '-', color='red', label="(8,12)h")
            plt.fill_between(x_vals, kde_2(x_vals) - kde_1(x_vals), 0, alpha=0.3)
            plt.title(f"KDE Difference: {col}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(out_fig_dir, "KDE_comparison", f"KDEdiff_{col}.png"), dpi=300)
            plt.close()
        except Exception:
            pass

# =============================================================================
# 5. SLEEP DEFINITION, EVENTS & FILTERING
# =============================================================================

def apply_sleep_classification(df):
    sleep_conditions = (
        (df['accumulated_distance'] < 0.1) &
        (df['avg_angle_A'] < 90) & (df['avg_angle_B'] < 90) &
        (df['avg_angle_C'] < 100) & (df['avg_angle_D'] < 100) &
        (df['avg_angular_velocity_A'] < 0.25) & (df['avg_angular_velocity_B'] < 0.25) &
        (df['avg_angular_velocity_C'] < 0.3) & (df['avg_angular_velocity_D'] < 0.3)
    )
    df['sleep'] = np.where(sleep_conditions, 1, 0)
    return df

def create_sleep_init_event(df):
    print("Detecting Sleep Initiation Events...")
    event_list = []
    refractory = 60 # seconds
    
    for aruco, group in df.groupby('aruco_id'):
        group = group.sort_values('abs_start_time')
        group['prev_sleep'] = group['sleep'].shift(1, fill_value=0)
        # Transition 0 -> 1
        transitions = group[(group['prev_sleep'] == 0) & (group['sleep'] == 1)]
        
        last_time = None
        for _, row in transitions.iterrows():
            curr_time = row['abs_start_time']
            if last_time is None or (curr_time - last_time).total_seconds() >= refractory:
                event_list.append({'timestamp': curr_time, 'aruco_id': aruco})
                last_time = curr_time
                
    return pd.DataFrame(event_list)

def filter_events_refractory(df_events, refractory_seconds=10, time_col='timestamp'):
    filtered = []
    if 'aruco_id' in df_events.columns:
        groups = df_events.groupby('aruco_id')
    else:
        groups = [(None, df_events)]
        
    for _, group in groups:
        group = group.sort_values(time_col)
        last_t = None
        for _, row in group.iterrows():
            curr_t = row[time_col]
            if last_t is None or (curr_t - last_t).total_seconds() >= refractory_seconds:
                filtered.append(row)
                last_t = curr_t
    return pd.DataFrame(filtered).reset_index(drop=True)

def filter_events_by_mean_accumulated_distance(df, events, time_window=(-2, 0), min_mean=None, max_mean=None):
    # Filters events based on mean accumulated_distance in the window prior to event
    print("Filtering Events by Mean Accumulated Distance...")
    filtered_indices = []
    
    # Pre-sort df for faster lookups? or simple slice
    # For speed in pandas, using index is better
    df_sorted = df.set_index('abs_start_time').sort_index()
    
    means = []
    for i, evt in tqdm(events.iterrows(), total=len(events)):
        t0 = evt['timestamp']
        aid = evt['aruco_id']
        t_s = t0 + timedelta(seconds=time_window[0])
        t_e = t0 + timedelta(seconds=time_window[1])
        
        # Simple slice
        # Note: Depending on dataframe size this loop might be slow. 
        # But this matches logic of original code.
        subset = df[(df['aruco_id'] == aid) & (df['abs_start_time'] >= t_s) & (df['abs_start_time'] <= t_e)]
        
        val = subset['accumulated_distance'].mean() if not subset.empty else np.nan
        means.append(val)
        
    events = events.copy()
    events['mean_accumulated_distance'] = means
    
    if min_mean is not None: events = events[events['mean_accumulated_distance'] >= min_mean]
    if max_mean is not None: events = events[events['mean_accumulated_distance'] <= max_mean]
    
    return events.reset_index(drop=True)

# =============================================================================
# 6. EVENT TRIGGERED AVERAGES & HEATMAPS
# =============================================================================

def plot_event_triggered_average(df, events, column, time_window, dt=0.5, events2=None, shuffle=False):
    print(f"Plotting ETA for {column}...")
    if isinstance(events, pd.DataFrame):
        e1_times = [pd.Timestamp(t).timestamp() for t in events['timestamp']]
        e1_ids = events['aruco_id'].values
    else: return None
    
    common_time = np.arange(time_window[0], time_window[1] + dt/2, dt)
    n_time = len(common_time)

    def compute_matrix(times, ids):
        mat = []
        for i, t_evt in enumerate(times):
            aid = ids[i]
            # Optimization: Pre-filter per animal
            sub = df[df['aruco_id'] == aid]
            sub_t = sub['abs_start_time'].astype(np.int64) / 1e9
            vals = sub[column].abs().values # Using abs as per original
            
            f = interp1d(sub_t, vals, bounds_error=False, fill_value=np.nan)
            mat.append(f(t_evt + common_time))
        return np.array(mat)

    mat1 = compute_matrix(e1_times, e1_ids)
    mean1 = np.nanmean(mat1, axis=0)
    sem1 = np.nanstd(mat1, axis=0) / np.sqrt(np.sum(~np.isnan(mat1), axis=0))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(common_time, mean1, color='blue', label='Events')
    ax.fill_between(common_time, mean1 - sem1, mean1 + sem1, color='blue', alpha=0.3)
    ax.axvline(0, color='red', linestyle='--')

    mat2 = None
    if shuffle:
        # Generate random controls
        print("Generating Shuffled Controls...")
        rand_evts = []
        for aid, grp in df.groupby('aruco_id'):
            n = len(events[events['aruco_id'] == aid])
            if n == 0: continue
            min_t, max_t = grp['abs_start_time'].min(), grp['abs_start_time'].max()
            rand_ts = [min_t + (max_t - min_t)*np.random.rand() for _ in range(n)]
            for t in rand_ts: rand_evts.append({'timestamp': t, 'aruco_id': aid})
        
        if rand_evts:
            df_rand = pd.DataFrame(rand_evts)
            mat2 = compute_matrix([t.timestamp() for t in df_rand['timestamp']], df_rand['aruco_id'].values)
            col_plot = 'gray'
            label_plot = 'Shuffle'
            
    elif events2 is not None and not events2.empty:
        e2_times = [pd.Timestamp(t).timestamp() for t in events2['timestamp']]
        e2_ids = events2['aruco_id'].values
        mat2 = compute_matrix(e2_times, e2_ids)
        col_plot = 'orange'
        label_plot = 'Comparison'

    if mat2 is not None:
        mean2 = np.nanmean(mat2, axis=0)
        sem2 = np.nanstd(mat2, axis=0) / np.sqrt(np.sum(~np.isnan(mat2), axis=0))
        ax.plot(common_time, mean2, color=col_plot, label=label_plot)
        ax.fill_between(common_time, mean2 - sem2, mean2 + sem2, color=col_plot, alpha=0.3)
        
        # Stats bars
        y_lim = ax.get_ylim()[1]
        for j in range(n_time):
            d1 = mat1[:, j]
            d2 = mat2[:, j]
            d1 = d1[~np.isnan(d1)]
            d2 = d2[~np.isnan(d2)]
            if len(d1)>1 and len(d2)>1:
                _, p = ttest_ind(d1, d2, equal_var=False)
                if p < 0.05:
                    ax.hlines(y_lim, common_time[j]-dt/2, common_time[j]+dt/2, color='black', lw=2)

    ax.set_title(f'ETA: {column}')
    ax.set_xlabel('Time (s)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_fig_dir, f"ETA_{column}.png"), dpi=300)
    plt.close()
    
    return fig, mat1, common_time, mat2

def plot_eta_heatmap(mat1, mat2, common_time, title_prefix=""):
    print(f"Generating ETA Heatmaps for {title_prefix}...")
    # Clean NaNs
    c1 = mat1[~np.isnan(mat1).any(axis=1)]
    c2 = mat2[~np.isnan(mat2).any(axis=1)] if mat2 is not None else None
    
    if len(c1) < 2: return

    # Cluster
    Z1 = linkage(c1, method='ward')
    idx1 = leaves_list(Z1)
    ord1 = c1[idx1, :]

    fig, axes = plt.subplots(1, 2 if c2 is not None else 1, figsize=(12, 6))
    if c2 is None: axes = [axes]
    
    sns.heatmap(ord1, ax=axes[0], cmap='viridis', cbar=True)
    axes[0].set_title(f"{title_prefix} Primary Events")
    axes[0].set_xticks(np.linspace(0, len(common_time)-1, 5))
    axes[0].set_xticklabels(np.round(np.linspace(common_time[0], common_time[-1], 5), 1))
    
    if c2 is not None and len(c2) > 2:
        Z2 = linkage(c2, method='ward')
        idx2 = leaves_list(Z2)
        ord2 = c2[idx2, :]
        sns.heatmap(ord2, ax=axes[1], cmap='viridis', cbar=True)
        axes[1].set_title(f"{title_prefix} Comparison Events")
        axes[1].set_xticks(np.linspace(0, len(common_time)-1, 5))
        axes[1].set_xticklabels(np.round(np.linspace(common_time[0], common_time[-1], 5), 1))
        
    plt.tight_layout()
    plt.savefig(os.path.join(out_fig_dir, f"Heatmap_{title_prefix}.png"), dpi=300)
    plt.close()

# =============================================================================
# 7. PROXIMITY ANALYSIS (Vectorized & Optimized)
# =============================================================================

def get_tracks_files_info(camera, base_directory):
    tracks_dir = os.path.join(base_directory, camera, 'refined')
    if not os.path.exists(tracks_dir): return []
    tracks_files_info = []
    for filename in os.listdir(tracks_dir):
        if filename.endswith('.npy'):
            match = re.search(r'start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})', filename)
            if match:
                start_time = datetime.strptime(match.group(1), '%Y-%m-%d-%H-%M-%S')
                tracks_files_info.append({
                    'start_time': start_time,
                    'end_time': start_time + timedelta(minutes=30),
                    'filename': os.path.join(tracks_dir, filename)
                })
    tracks_files_info.sort(key=lambda x: x['start_time'])
    return tracks_files_info

def interpolate_missing_data(tracks, body_parts=[0, 2]):
    for i in range(tracks.shape[0]):
        for bp in body_parts:
            coords = tracks[i, :, bp, :]
            valid = ~np.isnan(coords[0]) & ~np.isnan(coords[1])
            if np.sum(valid) < 2: continue
            valid_idx = np.where(valid)[0]
            for dim in range(2):
                f = interp1d(valid_idx, coords[dim, valid], bounds_error=False, fill_value="extrapolate")
                missing = np.where(~valid)[0]
                if len(missing) > 0: coords[dim, missing] = f(missing)
    return tracks

def detect_proximity_vectorized(tracks, track_id, width=50):
    """
    Vectorized proximity detection.
    tracks: (N_animals, 2, N_parts, N_frames)
    track_id: focal animal ID
    width: distance threshold
    
    Returns: Array of frame indices where proximity is detected.
    """
    N_animals, _, N_parts, N_frames = tracks.shape
    
    # 1. Extract Focal Ant Segment (Head=0, Abdomen=2) for ALL frames
    # Shape: (2, N_frames) -> Transpose to (N_frames, 2)
    P0 = tracks[track_id, :, 0, :].T 
    P2 = tracks[track_id, :, 2, :].T 
    
    # 2. Extract All Other Ants Parts
    # Mask for other ants
    other_indices = [i for i in range(N_animals) if i != track_id]
    if not other_indices:
        return np.array([])
        
    # Shape: (N_others, 2, N_parts, N_frames) -> Permute to (N_frames, N_others, N_parts, 2)
    Others = tracks[other_indices, :, :, :]
    Others = np.transpose(Others, (3, 0, 2, 1)) 
    
    # 3. Vector math for Point-to-Line-Segment
    # Segment Vector AB
    AB = P2 - P0  # (N_frames, 2)
    
    # Reshape AB and P0 for broadcasting against Others
    # AB: (N_frames, 1, 1, 2)
    AB_exp = AB[:, np.newaxis, np.newaxis, :]
    P0_exp = P0[:, np.newaxis, np.newaxis, :]
    
    # Vector AP (From P0 to every other point)
    # Others: (N_frames, N_others, N_parts, 2)
    AP = Others - P0_exp
    
    # Dot products
    # dot(AP, AB) for all points
    dot_AP_AB = np.sum(AP * AB_exp, axis=-1)
    # dot(AB, AB) for the segments
    norm_sq = np.sum(AB_exp * AB_exp, axis=-1)
    
    # Avoid division by zero
    norm_sq[norm_sq == 0] = 1e-6
    
    # Projection scalar t
    t = dot_AP_AB / norm_sq
    t = np.clip(t, 0, 1)
    
    # Closest Point on Segment
    # P0 + t * AB
    # t is (N_frames, N_others, N_parts) -> add axis for XY
    closest = P0_exp + t[..., np.newaxis] * AB_exp
    
    # Distance Squared
    diff = Others - closest
    dist_sq = np.sum(diff * diff, axis=-1)
    
    # Check threshold (squared to avoid sqrt)
    threshold_sq = width * width
    
    # Boolean mask: (N_frames, N_others, N_parts)
    # Ignore NaNs (interactions involving NaN parts are False)
    with np.errstate(invalid='ignore'):
        in_range = dist_sq <= threshold_sq
    
    # Collapse: If ANY part of ANY other ant is close in a frame, that frame is a hit
    # (N_frames,)
    frame_hits_mask = np.any(np.any(in_range, axis=-1), axis=-1)
    
    # Get indices
    hit_indices = np.where(frame_hits_mask)[0]
    return hit_indices

_tracks_cache = {}

def process_file_group(file_key, grouped_rows, base_dir, fps):
    """
    Processes all animals in a single track file at once to minimize I/O.
    """
    camera, filename = file_key
    results = []
    
    # 1. Load Track File
    if not os.path.exists(filename):
        return []
    
    # Local cache check (optional, but good if multiple groups map to same file unexpectedly)
    # Note: in multiprocessing, this cache is per-worker.
    if filename not in _tracks_cache:
        try:
            d = np.load(filename)
            # Pre-interpolate
            _tracks_cache[filename] = interpolate_missing_data(d)
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            return []
            
    tracks_data = _tracks_cache[filename]
    total_frames = tracks_data.shape[3]
    
    # 2. Get File Start Time
    # Assuming filename format is standard, extract start time
    match = re.search(r'start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})', filename)
    if not match: return []
    file_start_time = datetime.strptime(match.group(1), '%Y-%m-%d-%H-%M-%S')

    # 3. Process Each Request in this File
    for row in grouped_rows:
        aid = int(row['aruco_id'])
        tid = int(row['track_id'])
        row_start = row['abs_start_time']
        row_end = row['abs_end_time']
        
        # Calculate frame range relative to file start
        frame_s = int((row_start - file_start_time).total_seconds() * fps)
        frame_e = int((row_end - file_start_time).total_seconds() * fps)
        
        # Clip
        frame_s = max(0, frame_s)
        frame_e = min(total_frames - 1, frame_e)
        
        if frame_s >= frame_e: continue
        
        # Slice tracks for just this time window? 
        # Actually, vectorized function works on the whole array or a slice. 
        # Slicing the numpy array is fast.
        track_slice = tracks_data[:, :, :, frame_s:frame_e+1]
        
        # Run Vectorized Detection
        hits_relative = detect_proximity_vectorized(track_slice, tid, width=50)
        
        # Convert relative hits back to absolute times
        for h in hits_relative:
            abs_time = row_start + timedelta(seconds=float(h)/fps)
            results.append({
                'aruco_id': aid,
                'timestamp': row['timestamp'], # Keep original segment timestamp for reference
                'abs_proximity_time': abs_time
            })
            
    return results

def run_proximity_analysis(df, start, end):
    print(f"Running Proximity Analysis (Vectorized) for {start} to {end}...")
    mask = (df['timestamp'] >= start) & (df['timestamp'] <= end)
    sub = df[mask].copy()
    if sub.empty: return pd.DataFrame()
    
    # 1. Map rows to track files
    # We need to assign each row to a filename first
    cameras = sub['camera'].unique()
    track_map = {} # (camera) -> list of file info dicts
    for c in cameras:
        track_map[c] = get_tracks_files_info(c, base_dir)
        
    # Assign filename to each row
    rows_with_file = []
    for r in sub.to_dict('records'):
        c = r['camera']
        t = r['abs_start_time']
        found = False
        for info in track_map.get(c, []):
            if info['start_time'] <= t < info['end_time']:
                r['filename'] = info['filename']
                rows_with_file.append(r)
                found = True
                break
    
    if not rows_with_file: return pd.DataFrame()
    
    # 2. Group by Filename
    df_mapped = pd.DataFrame(rows_with_file)
    groups = df_mapped.groupby(['camera', 'filename'])
    
    tasks = []
    for (cam, fname), group in groups:
        tasks.append(((cam, fname), group.to_dict('records')))
        
    print(f"Processing {len(tasks)} file groups...")

    # 3. Parallel Execution
    all_hits = []
    # Use fewer workers if memory is tight, or many if files are small
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(len(tasks), 16)) as exe:
        futs = {exe.submit(process_file_group, key, rows, base_dir, fps): key for key, rows in tasks}
        
        for f in tqdm(concurrent.futures.as_completed(futs), total=len(futs)):
            res = f.result()
            if res: all_hits.extend(res)
            
    res = pd.DataFrame(all_hits)
    if not res.empty:
        res = res.rename(columns={'abs_proximity_time': 'timestamp'}) 
    return res

# =============================================================================
# 8. SLEEP DURATION & CLUSTERING PLOTS
# =============================================================================

def plot_sleep_duration_hourly(df):
    print("Generating Sleep Duration Hourly Plot...")
    analysis_start = pd.Timestamp("2024-01-17 11:00:00")
    analysis_end   = pd.Timestamp("2024-01-18 06:59:59")
    df_range = df[(df['abs_start_time'] >= analysis_start) & (df['abs_start_time'] <= analysis_end)].copy()
    df_sleep = df_range[df_range['sleep'] == 1].copy()
    
    if 'abs_end_time' in df_sleep.columns:
        df_sleep['duration'] = (df_sleep['abs_end_time'] - df_sleep['abs_start_time']).dt.total_seconds()
    else: df_sleep['duration'] = 1/fps

    df_sleep['hour_bin'] = df_sleep['abs_start_time'].dt.floor('h')
    grouped = df_sleep.groupby(['aruco_id', 'hour_bin'])['duration'].sum().reset_index()
    pivot = grouped.pivot(index='hour_bin', columns='aruco_id', values='duration')

    plt.figure(figsize=(10, 5))
    cmap = plt.get_cmap('bone')
    for i, col in enumerate(pivot.columns):
        plt.plot(pivot.index, pivot[col], color=cmap(float(i)/len(pivot.columns)), alpha=0.5)
        
    avg = pivot.mean(axis=1)
    sem = pivot.std(axis=1) / np.sqrt(pivot.count(axis=1))
    plt.errorbar(pivot.index, avg, yerr=sem, color='black', lw=2, marker='o', label='Average')
    plt.axvspan(pd.Timestamp("2024-01-17 16:00:00"), pd.Timestamp("2024-01-17 20:00:00"), color='lightcoral', alpha=0.3)
    plt.ylabel("Sleep Duration (sec/hour)")
    plt.title("Total Sleep Duration per Hour")
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_fig_dir, "sleep_duration_hourly.png"), dpi=300)
    plt.close()
    return pivot

def plot_sleep_bout_duration(df):
    print("Generating Sleep Bout Duration Plot...")
    bouts = []
    for aruco, group in df.groupby('aruco_id'):
        group = group.sort_values('abs_start_time').set_index('abs_start_time')
        resampled = group['sleep'].resample('4s').mean()
        is_sleep = resampled >= 0.8
        
        res_df = is_sleep.to_frame(name='is_sleep')
        res_df['group'] = (res_df['is_sleep'] != res_df['is_sleep'].shift()).cumsum()
        
        for _, block in res_df.groupby('group'):
            if block['is_sleep'].iloc[0]:
                bouts.append({
                    'aruco_id': aruco, 
                    'bout_start': block.index[0], 
                    'duration': len(block)*4
                })
    
    if not bouts: return
    bouts_df = pd.DataFrame(bouts)
    bouts_df = bouts_df[(bouts_df['bout_start'] >= pd.Timestamp("2024-01-17 11:00:00")) & 
                        (bouts_df['bout_start'] <= pd.Timestamp("2024-01-18 06:59:59"))]
    bouts_df['hour_bin'] = bouts_df['bout_start'].dt.floor('h')
    pivot = bouts_df.groupby(['aruco_id', 'hour_bin'])['duration'].mean().reset_index().pivot(index='hour_bin', columns='aruco_id', values='duration')
    
    plt.figure(figsize=(10, 5))
    cmap = plt.get_cmap('bone')
    for i, col in enumerate(pivot.columns):
        plt.plot(pivot.index, pivot[col], color=cmap(float(i)/len(pivot.columns)), alpha=0.5)
    avg = pivot.mean(axis=1)
    sem = pivot.std(axis=1) / np.sqrt(pivot.count(axis=1))
    plt.errorbar(pivot.index, avg, yerr=sem, color='black', lw=2, marker='o')
    plt.ylabel("Mean Sleep Bout Duration (s)")
    plt.title("Sleep Bout Duration per Hour")
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_fig_dir, "sleep_bout_duration_hourly.png"), dpi=300)
    plt.close()

def plot_bar_comparison(data_lists, labels, title, ylabel, filename):
    print(f"Generating Bar Comparison: {title}")
    means = [np.nanmean(d) for d in data_lists]
    sems = [np.nanstd(d, ddof=1) / np.sqrt(len(d)) for d in data_lists]
    
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(range(len(labels)), means, yerr=sems, capsize=5, color=['gray', 'red', 'blue'], alpha=0.7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    
    pairs = [(0, 1), (0, 2), (1, 2)]
    pvals = []
    for i, j in pairs:
        if len(data_lists[i]) > 1 and len(data_lists[j]) > 1:
            pvals.append(ttest_ind(data_lists[i], data_lists[j], nan_policy='omit')[1])
        else: pvals.append(1.0)
            
    _, p_corr, _, _ = multipletests(pvals, method='fdr_bh')
    y_max = max(m + s for m, s in zip(means, sems))
    offset = y_max * 0.15
    
    for k, (i, j) in enumerate(pairs):
        if p_corr[k] < 0.05:
            h = y_max + (k+1)*offset*0.5
            ax.plot([i, i, j, j], [h, h+offset*0.1, h+offset*0.1, h], c='k', lw=1)
            sig = "**" if p_corr[k] < 0.01 else "*"
            ax.text((i+j)/2, h+offset*0.1, sig, ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(out_fig_dir, filename), dpi=300)
    plt.close()

def process_plot_and_stats(df_plot, cluster_name, subcluster_name, filename, output_path_base):
    stats_records = []
    try:
        conditions = ["Baseline", "SD", "Recovery"]
        pairs = [("Baseline", "SD"), ("SD", "Recovery"), ("Baseline", "Recovery")]
        annot_base = 230
        annot_offset = 15
        y_annots = [annot_base + annot_offset * i for i in range(len(pairs))]
        max_y_lim = y_annots[-1] + annot_offset + 10
        inch = 25.4
        bar_colors = ["gray", "red", "blue"]

        # --- 1. Calculate Statistics Explicitly ---
        pvals = []
        for t1, t2 in pairs:
            # Drop NaNs for the specific pair to get accurate N
            valid_data = df_plot[[t1, t2]].dropna()
            n_samples = len(valid_data)
            
            if n_samples > 1:
                t_stat, p_val = ttest_rel(valid_data[t1], valid_data[t2])
            else:
                t_stat, p_val = np.nan, np.nan
            
            pvals.append(p_val)
            
            # Log record
            stats_records.append({
                "Cluster": cluster_name,
                "SubCluster": subcluster_name,
                "Comparison": f"{t1} vs {t2}",
                "T_Statistic": t_stat,
                "P_Value_Raw": p_val,
                "N_Samples": n_samples,
                "Mean_1": valid_data[t1].mean(),
                "Mean_2": valid_data[t2].mean()
            })

        # FDR Correction
        clean_pvals = [p if not np.isnan(p) else 1.0 for p in pvals]
        _, p_corr, _, _ = multipletests(clean_pvals, method="fdr_bh")

        # Update records with corrected p-values
        for i, rec in enumerate(stats_records):
            rec["P_Value_FDR"] = p_corr[i]
            rec["Significance"] = "***" if p_corr[i] < 0.001 else "**" if p_corr[i] < 0.01 else "*" if p_corr[i] < 0.05 else "ns"

        # --- 2. Plotting ---
        # Rename index to 'aruco_id' if needed to prevent melt errors
        df_plot_reset = df_plot.reset_index()
        if 'aruco_id' not in df_plot_reset.columns:
             # assume the index was aruco_id, but name was lost or different
             df_plot_reset = df_plot_reset.rename(columns={df_plot.index.name: 'aruco_id'})
             # If index name was None, column name defaults to 'index'
             if 'index' in df_plot_reset.columns:
                 df_plot_reset = df_plot_reset.rename(columns={'index': 'aruco_id'})

        df_long_plot = df_plot_reset.melt(
            id_vars="aruco_id", 
            value_vars=conditions, 
            var_name="condition", 
            value_name="sleep"
        )

        fig, ax = plt.subplots(figsize=(70/inch, 70/inch))

        # Bars
        means = df_plot[conditions].mean()
        sems  = df_plot[conditions].std(ddof=1) / np.sqrt(len(df_plot))
        ax.bar(conditions, means, yerr=sems, capsize=5, color=bar_colors, zorder=0)

        # Lines
        for _, row in df_plot[conditions].iterrows():
            ax.plot([0, 1, 2], row.values, color="gray", alpha=0.6, linewidth=0.8, zorder=1)

        # Swarm
        sns.swarmplot(x="condition", y="sleep", data=df_long_plot, order=conditions,
                      ax=ax, color="black", size=3, zorder=2)

        # Styling
        ax.set_ylim(0, max_y_lim)
        title_str = f"Cluster {cluster_name}"
        if subcluster_name != "Main":
            title_str += f" -> Sub {subcluster_name}"
            
        ax.set_title(title_str)
        ax.set_ylabel("Sleep (sec/hour)")
        ax.set_xlabel("Condition")

        # Annotate Significance
        for i, (t1, t2) in enumerate(pairs):
            x1 = conditions.index(t1)
            x2 = conditions.index(t2)
            y_line = y_annots[i]
            
            ax.hlines(y_line, x1, x2, color="black", linewidth=1, zorder=3)
            
            sig_label = stats_records[i]["Significance"]
            ax.text((x1 + x2)/2, y_line, sig_label, ha="center", va="bottom", zorder=4)

        plt.tight_layout()
        out_path = os.path.join(output_path_base, filename)
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        
        return stats_records

    except Exception as e:
        print(f"Error processing {cluster_name}-{subcluster_name}: {e}")
        return []

# =============================================================================
# 9. SPECIFIC PLOTS FOR ID 29 (Antenna & Sleep)
# =============================================================================

def plot_single_ant_metrics(df, aruco_id, phases, output_dir):
    """
    Plots Total Antenna Movement and Sleep Duration for a specific aruco_id.
    """
    print(f"Generating specific plots for Aruco ID: {aruco_id}")
    
    if 'aruco_id' in df.columns:
        if aruco_id not in df['aruco_id'].unique():
            print(f"Aruco ID {aruco_id} not found in dataset. Skipping specific plots.")
            return
    
    phase_data = {'Baseline': [], 'SD': [], 'Recovery': []}
    
    for phase_name, (start_time, end_time) in phases.items():
        # Filter for time and ID
        mask = (df['abs_start_time'] >= start_time) & (df['abs_start_time'] <= end_time) & (df['aruco_id'] == aruco_id)
        phase_df = df[mask].copy()
        
        if phase_df.empty:
            phase_data[phase_name] = {'antenna': np.array([]), 'sleep': np.array([])}
            continue
            
        phase_df.set_index('abs_start_time', inplace=True)
        
        # Resample to 1 Hour to get statistical samples
        # Calculate mean rate per hour
        hourly_ant = phase_df['total_angular_movement'].resample('1h').mean()
        hourly_sleep = phase_df['sleep'].resample('1h').mean() * 3600
        
        phase_data[phase_name] = {
            'antenna': hourly_ant.dropna().values,
            'sleep': hourly_sleep.dropna().values
        }

    def create_bar_plot(metric_key, ylabel, title, filename):
        # Conversion: If antenna movement (radians/sec), convert to degrees/sec
        # Factor: 180 / pi = 57.2958
        scale_factor = (180 / np.pi) if metric_key == 'antenna' else 1.0
        
        data_list = [phase_data[p][metric_key] * scale_factor for p in ['Baseline', 'SD', 'Recovery']]
        means = [np.nanmean(d) if len(d)>0 else 0 for d in data_list]
        sems = [np.nanstd(d, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0 for d in data_list]
        
        labels = ['Baseline', 'SD', 'Recovery']
        x_pos = np.arange(len(labels))
        colors = ['gray', 'red', 'blue']
        
        fig, ax = plt.subplots(figsize=(4, 5))
        ax.bar(x_pos, means, yerr=sems, align='center', alpha=0.7, capsize=5, color=colors)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        
        comparisons = [(0, 1), (0, 2), (1, 2)] 
        p_values = []
        for i, j in comparisons:
            if len(data_list[i]) > 1 and len(data_list[j]) > 1:
                _, p = ttest_ind(data_list[i], data_list[j], nan_policy='omit')
            else: p = 1.0
            p_values.append(p)
            
        _, corrected_p, _, _ = multipletests(p_values, method='fdr_bh')
        
        y_max = max([m + s for m, s in zip(means, sems)]) if any(means) else 1
        y_offset = y_max * 0.1
        current_y = y_max + y_offset
        
        for k, (i, j) in enumerate(comparisons):
            if corrected_p[k] < 0.05:
                ax.plot([i, i, j, j], [current_y, current_y + y_offset*0.2, current_y + y_offset*0.2, current_y], color='k', lw=1)
                sig = "**" if corrected_p[k] < 0.01 else "*"
                ax.text((i+j)/2, current_y + y_offset*0.3, sig, ha='center')
                current_y += y_offset
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_fig_dir, filename), dpi=300)
        plt.close()

    create_bar_plot('antenna', 'Total antenna movement (deg./sec)', f'Antenna Movement (ID {aruco_id})', f'antenna_movement_id{aruco_id}.png')
    create_bar_plot('sleep', 'Sleep duration (sec/hour)', f'Sleep Duration (ID {aruco_id})', f'sleep_duration_id{aruco_id}.png')

# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    # 1. Load
    df = load_and_integrate_data()
    if df.empty: return

    # 2. Features
    df['total_angular_movement'] = (df['avg_angular_velocity_A'].abs() + df['avg_angular_velocity_B'].abs() + 
                                    df['avg_angular_velocity_C'].abs() + df['avg_angular_velocity_D'].abs())

    # 3. Basic Visuals
    plot_time_bins_violin(df)
    plot_kde_comparison(df)

    # 4. Sleep Classification
    df = apply_sleep_classification(df)

    # 5. Sleep Initiation ETA
    print("Generating Sleep Initiation ETA...")
    sleep_events = create_sleep_init_event(df)
    if not sleep_events.empty:
        fig, m1, com, m2 = plot_event_triggered_average(
            df, sleep_events, 'accumulated_distance', [-60, 200], dt=0.5, shuffle=True
        )
        if m1 is not None:
             plot_eta_heatmap(m1, m2, com, "Sleep_Init")

    # 6. Sleep vs Wake (Grid Plot)
    print("Generating Sleep vs Wake Grid Plot...")
    df_s = df[df['sleep']==1]
    df_w = df[df['sleep']==0]
    cols = ["accumulated_distance"] + [c for c in df.columns if "avg_" in c]
    
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(15, 20))
    axes = axes.flatten()
    for ax in axes[len(cols):]: ax.set_visible(False)
    
    for ax, col in zip(axes, cols):
        ds = df_s[col].dropna()
        dw = df_w[col].dropna()
        if col == "accumulated_distance":
            ds = ds[ds<18]
            dw = dw[dw<18]
        if len(ds) > 0 and len(dw) > 0:
            sns.violinplot(data=[ds, dw], ax=ax, palette=["blue", "gray"])
            ax.set_xticks([0,1])
            ax.set_xticklabels(["Sleep", "Wake"])
            ax.set_title(col)
            _, p = ttest_ind(ds, dw, equal_var=False, nan_policy='omit')
            if p < 0.05:
                y_max = max(ds.max(), dw.max())
                ax.text(0.5, y_max, "**" if p < 0.01 else "*", ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(out_fig_dir, "Sleep_vs_Wake_Grid.png"), dpi=300)
    plt.close()

    # 7. Sleep Duration & Bouts
    pivot_sleep = plot_sleep_duration_hourly(df)
    plot_sleep_bout_duration(df)

    # 8. Sleep Clustering & Comparisons
    if not pivot_sleep.empty:
        # Resample to 4h for heatmap visualization (optional)
        data_binned = pivot_sleep.resample('4h', closed='left', label='left').mean().iloc[1:]
        clean = data_binned.T.dropna()
        
        # Visual Clustering (Heatmap)
        if not clean.empty:
            Z = linkage(pdist(clean.values), method='ward')
            # Note: The visual heatmap clustering is separate from the statistical grouping below
            row_cols = pd.Series(fcluster(Z, t=180, criterion='distance'), index=clean.index).map(dict(zip(np.unique(fcluster(Z, t=180, criterion='distance')), sns.color_palette("tab10"))))
            sns.clustermap(clean, row_linkage=Z, col_cluster=False, cmap='viridis', row_colors=row_cols, figsize=(10, 10))
            plt.savefig(os.path.join(out_fig_dir, "Sleep_Clustermap.png"), dpi=300)
            plt.close()

            # --- Statistical Clustering & Comparison ---
            print("Generating Cluster Comparison Plots & Stats...")
            ts_base = pd.Timestamp("2024-01-17 14:00:00")
            ts_sd   = pd.Timestamp("2024-01-17 18:00:00")
            ts_rec  = pd.Timestamp("2024-01-18 02:00:00")
            
            pivot_T = pivot_sleep.T
            df_wide = pd.DataFrame(index=pivot_T.index)
            # Find closest columns
            for label, target_ts in zip(["Baseline", "SD", "Recovery"], [ts_base, ts_sd, ts_rec]):
                if target_ts in pivot_T.columns:
                    df_wide[label] = pivot_T[target_ts]
                else:
                    nearest = min(pivot_T.columns, key=lambda d: abs(d - target_ts))
                    df_wide[label] = pivot_T[nearest]

            # Drop NaNs before clustering to ensure valid distance matrix
            df_analysis = df_wide.dropna()

            if not df_analysis.empty:
                # Perform Clustering on the 3 Timepoints (Baseline, SD, Recovery)
                dist_matrix = pdist(df_analysis.values, metric='euclidean')
                link_matrix = linkage(dist_matrix, method='ward')
                CLUSTER_THRESHOLD = 200 
                cluster_ids = fcluster(link_matrix, t=CLUSTER_THRESHOLD, criterion='distance')
                df_analysis['cluster'] = cluster_ids

                plot_tasks = []
                unique_clusters = sorted(df_analysis['cluster'].unique())

                for target_cluster in unique_clusters:
                    # 1. Main Cluster Task
                    df_current = df_analysis[df_analysis['cluster'] == target_cluster].copy()
                    
                    # Save CSV
                    df_current.to_csv(os.path.join(out_fig_dir, f"cluster{target_cluster}_full.csv"))
                    
                    plot_tasks.append({
                        "df": df_current,
                        "c_name": str(target_cluster),
                        "sc_name": "Main",
                        "filename": f"cluster{target_cluster}_main.png"
                    })

                    # 2. Sub-Cluster Tasks (if N >= 2)
                    if len(df_current) >= 2:
                        try:
                            data_for_sub = df_current[["Baseline", "SD", "Recovery"]]
                            dist_sub = pdist(data_for_sub.values, metric='euclidean')
                            link_sub = linkage(dist_sub, method='ward')
                            sub_ids = fcluster(link_sub, t=80, criterion='distance')
                            df_current['sub_cluster'] = sub_ids
                            
                            df_current.to_csv(os.path.join(out_fig_dir, f"cluster{target_cluster}_with_subclusters.csv"))
                            
                            unique_subs = sorted(df_current['sub_cluster'].unique())
                            for sc in unique_subs:
                                df_sub = df_current[df_current['sub_cluster'] == sc]
                                if len(df_sub) > 0:
                                    plot_tasks.append({
                                        "df": df_sub,
                                        "c_name": str(target_cluster),
                                        "sc_name": str(sc),
                                        "filename": f"cluster{target_cluster}_sub{sc}.png"
                                    })
                        except Exception as e:
                            print(f"Skipping subclustering for Cluster {target_cluster} due to error: {e}")

                # Run Parallel
                print(f"Processing {len(plot_tasks)} cluster plots and statistics...")
                results = Parallel(n_jobs=-1)(
                    delayed(process_plot_and_stats)(
                        task["df"], task["c_name"], task["sc_name"], task["filename"], out_fig_dir
                    ) 
                    for task in plot_tasks
                )

                # Flatten and Save Statistics
                all_stats = []
                for res in results:
                    if res:
                        all_stats.extend(res)
                
                if all_stats:
                    stats_df = pd.DataFrame(all_stats)
                    stats_csv_path = os.path.join(out_fig_dir, "cluster_stats_full.csv")
                    stats_df.to_csv(stats_csv_path, index=False)
                    print(f"Statistics saved to {stats_csv_path}")

    # 9. Sleep Duration Bar Plot (Overall)
    def get_period_data(pivot, t_range):
        t1, t2 = t_range
        mask = (pivot.index >= t1) & (pivot.index < t2)
        return pivot[mask].mean(axis=0).values

    d_base = get_period_data(pivot_sleep, PHASE_TIMES['Baseline'])
    d_sd   = get_period_data(pivot_sleep, PHASE_TIMES['SD'])
    d_rec  = get_period_data(pivot_sleep, PHASE_TIMES['Recovery'])
    
    plot_bar_comparison([d_base, d_sd, d_rec], ['Baseline', 'SD', 'Recovery'], 
                       "Sleep Duration Comparison", "Sleep (sec/hour)", "sleep_duration_barplot.png")

    # 10. Specific Analysis for ID 29 (Requested addition)
    print("Running specific analysis for Aruco ID 29 (Antenna & Sleep)...")
    plot_single_ant_metrics(df, 29, PHASE_TIMES, out_fig_dir)

    # 11. Proximity & Responsiveness
    # Run analysis
    # prox_base = run_proximity_analysis(df, PHASE_TIMES['Baseline'][0], PHASE_TIMES['Baseline'][1])
    # prox_sd   = run_proximity_analysis(df, PHASE_TIMES['SD'][0], PHASE_TIMES['SD'][1])
    # prox_rec  = run_proximity_analysis(df, PHASE_TIMES['Recovery'][0], PHASE_TIMES['Recovery'][1])
    print("Skipping Proximity Analysis as requested.")

    # Filter & Plot ETA
    res_vals = []
    
    # for name, events in zip(['Baseline', 'SD', 'Recovery'], [prox_base, prox_sd, prox_rec]):
    #     if events.empty: 
    #         res_vals.append([])
    #         continue
            
    #     # Refractory Filter
    #     events = filter_events_refractory(events, refractory_seconds=10)
    #     # Mean Distance Filter (Wakefulness check)
    #     events = filter_events_by_mean_accumulated_distance(df, events, min_mean=None, max_mean=0.05)
        
    #     # Plot ETA
    #     fig, m1, com, _ = plot_event_triggered_average(
    #         df, events, 'total_angular_movement', [-2, 10], dt=0.5, shuffle=False
    #     )
    #     if m1 is not None:
    #         plot_eta_heatmap(m1, None, com, f"Proximity_{name}")
            
    #         # Calculate responsiveness (mean in 0-10s or similar)
    #         # ETA matrix is aligned to event at 0. Find indices for > 0
    #         idx_resp = np.where(com >= 0)[0]
    #         if len(idx_resp) > 0:
    #             resp = np.nanmean(m1[:, idx_resp], axis=1) * 2 # Convert to deg/s approx if needed
    #             res_vals.append(resp)
    #         else:
    #             res_vals.append([])

    # Responsiveness Bar Plot
    # if all(len(x) > 0 for x in res_vals):
    #     plot_bar_comparison(res_vals, ['Baseline', 'SD', 'Recovery'],
    #                        "Responsiveness (Antenna)", "Angular Mov (deg/s)", "responsiveness_barplot.png")

if __name__ == "__main__":
    main()