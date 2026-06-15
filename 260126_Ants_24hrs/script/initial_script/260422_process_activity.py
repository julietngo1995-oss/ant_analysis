"""
Analyzes wide-format tracking data to calculate activity and antenna features,
detects 'tickling' (rapid movement) phases, plots interactive graphs in 30-minute chunks,
and generates a skeleton animation video.
Accelerated using Multiprocessing.
"""
import sys
import os
import argparse
import numpy as np
import pandas as pd
import tempfile
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use('Agg')  # Force headless mode for background video rendering
import matplotlib.pyplot as plt
import cv2

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CONFIG = {
    'FPS': 28,                      
    'BP_CENTER': '0',               
    'BIN_SIZE_SEC': 0.25,           
    
    # Tickling Detection (Using FFT)
    'FFT_WINDOW_SEC': 1.0,          # 1 second sliding window for FFT
    'TICKLING_FFT_THRESH': 1500.0,  # Power threshold for high-frequency oscillation
    
    # Configurations for Chunking and Video
    'CHUNK_MINUTES': 30,            # Generate a new plot every 30 minutes
    'SKELETON': [                   # Define which body points connect to form the skeleton
        ('3', '2'), ('2', '0'), ('0', '1'),              # Body
        ('1', '4'), ('4', '5'), ('5', '6'),              # Left side
        ('1', '7'), ('7', '8'), ('8', '9')               # Right side
    ]
}

def parse_args():
    p = argparse.ArgumentParser(description="Analyze antenna tickling, plot chunks, and animate.")
    p.add_argument('--input_csv', default="../results/target_trajectory_wide.csv", help="Path to the wide-format CSV file")
    p.add_argument('--out_dir', default="../results/Track[ID]", help="Directory to save the plots and data")
    p.add_argument('--make_video', action='store_true', default=True, help="Set to False to skip video generation")
    p.add_argument('--workers', type=int, default=32, help="Number of CPU cores to use for acceleration")
    
    if 'ipykernel' in sys.modules:
        return p.parse_args(args=[])
    else:
        return p.parse_args()

# ==============================================================================
# VECTOR GEOMETRY FUNCTIONS
# ==============================================================================
def get_vec(df, bp_from, bp_to):
    col_x_to, col_x_from = f'X_{bp_to}', f'X_{bp_from}'
    col_y_to, col_y_from = f'Y_{bp_to}', f'Y_{bp_from}'
    
    if col_x_to not in df.columns: col_x_to = col_x_to.lower()
    if col_x_from not in df.columns: col_x_from = col_x_from.lower()
    if col_y_to not in df.columns: col_y_to = col_y_to.lower()
    if col_y_from not in df.columns: col_y_from = col_y_from.lower()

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

# ==============================================================================
# DATA PROCESSING
# ==============================================================================
def process_data(df):
    df = df.sort_values(['Global_Frame']).copy()
    
    # 0. ENSURE GLOBAL FRAME STARTS AT 0
    if not df.empty:
        df['Global_Frame'] = df['Global_Frame'] - df['Global_Frame'].min()
    
    # 1. Calculate Body Speed (Per Frame)
    bp_c_x = f'X_{CONFIG["BP_CENTER"]}'
    bp_c_y = f'Y_{CONFIG["BP_CENTER"]}'
    
    if bp_c_x not in df.columns: bp_c_x = bp_c_x.lower()
    if bp_c_y not in df.columns: bp_c_y = bp_c_y.lower()
    
    if bp_c_x in df.columns:
        dx = df[bp_c_x].diff()
        dy = df[bp_c_y].diff()
        df['Frame_Speed'] = np.sqrt(dx**2 + dy**2) * CONFIG['FPS']
        df['Distance_Moved'] = np.sqrt(dx**2 + dy**2)
    else:
        df['Frame_Speed'] = np.nan
        df['Distance_Moved'] = np.nan
        
    # 2. Calculate Antenna Angles
    v_5_4 = get_vec(df, '5', '4'); v_5_6 = get_vec(df, '5', '6')
    v_4_1 = get_vec(df, '4', '1'); v_4_5 = get_vec(df, '4', '5')
    v_8_7 = get_vec(df, '8', '7'); v_8_9 = get_vec(df, '8', '9')
    v_7_1 = get_vec(df, '7', '1'); v_7_8 = get_vec(df, '7', '8')
    
    df['Angle_InL_deg'] = 360.0 - angle_between(v_5_4, v_5_6)
    df['Angle_OutL_deg'] = angle_between(v_4_1, v_4_5)
    df['Angle_InR_deg'] = angle_between(v_8_7, v_8_9)
    df['Angle_OutR_deg'] = 360.0 - angle_between(v_7_1, v_7_8)
    
    angle_cols = ['Angle_InL_deg', 'Angle_InR_deg', 'Angle_OutL_deg', 'Angle_OutR_deg']
    
    # 3. Calculate Antenna Angular Velocity (Keep signs for FFT!)
    v_cols = []
    for col in angle_cols:
        v_col = col.replace('Angle_', 'AngVel_')
        diffs = df[col].diff()
        diffs = (diffs + 180) % 360 - 180 # Wrap around 360 degrees
        df[v_col] = diffs * CONFIG['FPS'] # Signed velocity captures back-and-forth
        v_cols.append(v_col)
        
    # 4. FFT TICKLING DETECTION
    # Uses a sliding window to detect high-frequency back-and-forth oscillations
    window_frames = int(CONFIG['FPS'] * CONFIG['FFT_WINDOW_SEC'])
    if len(df) >= window_frames:
        tickling_scores = np.zeros(len(df))
        for col in v_cols:
            vel = df[col].fillna(0).values
            # Fast vectorized sliding window
            windows = np.lib.stride_tricks.sliding_window_view(vel, window_shape=window_frames)
            
            # Apply Fast Fourier Transform across the sliding window
            fft_mags = np.abs(np.fft.rfft(windows, axis=1))
            
            # Sum power of frequencies >= 3 Hz (excluding DC and slow drifts)
            # Nyquist is 14 Hz. Bins 3+ correspond to faster repetitive patterns.
            power = np.sum(fft_mags[:, 3:], axis=1)
            
            # Pad the beginning with 0s to match dataframe length
            power_padded = np.pad(power, (window_frames - 1, 0), mode='constant')
            tickling_scores += power_padded
            
        df['FFT_Tickling_Power'] = tickling_scores / len(v_cols)
    else:
        df['FFT_Tickling_Power'] = 0.0

    # Convert angular velocities to absolute magnitude for visual plotting
    for col in v_cols:
        df[col] = df[col].abs()

    # 5. CUSTOM TIME BINNING
    df['Time_Sec'] = df['Global_Frame'] / CONFIG['FPS']
    df['Time_Bin'] = (df['Time_Sec'] // CONFIG['BIN_SIZE_SEC']) * CONFIG['BIN_SIZE_SEC']
    
    # 6. Aggregate Data
    agg_funcs = {
        'Frame_Speed': 'mean',         
        'Distance_Moved': 'sum',
        'FFT_Tickling_Power': 'mean'
    }
    for col in angle_cols + v_cols: 
        agg_funcs[col] = 'mean'
        
    binned_df = df.groupby('Time_Bin').agg(agg_funcs).reset_index()
    binned_df = binned_df.rename(columns={'Frame_Speed': 'Avg_Speed'})
    
    # Tickling is flagged if the high-frequency FFT power crosses the threshold
    binned_df['Is_Tickling'] = binned_df['FFT_Tickling_Power'] >= CONFIG['TICKLING_FFT_THRESH']
    
    return binned_df, df

# ==============================================================================
# INTERACTIVE PLOTTING (MULTIPROCESSING)
# ==============================================================================
def _worker_plot(args):
    """Worker function to generate a single interactive plot chunk."""
    chunk_df, start_min, end_min, out_dir, bin_size, thresh = args
    
    subplot_titles = (
        "Body Speed (px/sec)",
        "Angle Inner Left (deg)", "Angle Inner Right (deg)",
        "Angle Outer Left (deg)", "Angle Outer Right (deg)",
        "Angular Vel Inner Left (deg/sec)", "Angular Vel Inner Right (deg/sec)",
        "Angular Vel Outer Left (deg/sec)", "Angular Vel Outer Right (deg/sec)",
        "Tickling FFT Power (High-Freq Oscillation Strength)"
    )
    
    fig = make_subplots(
        rows=10, cols=1, shared_xaxes=True, vertical_spacing=0.015,
        subplot_titles=subplot_titles
    )

    # 1. Body Speed
    fig.add_trace(go.Scatter(x=chunk_df['Time_Bin'], y=chunk_df['Avg_Speed'], mode='lines', name='Body Speed', line=dict(color='black', width=2)), row=1, col=1)
                             
    angle_cols_ordered = ['Angle_InL_deg', 'Angle_InR_deg', 'Angle_OutL_deg', 'Angle_OutR_deg']
    v_cols_ordered = [col.replace('Angle_', 'AngVel_') for col in angle_cols_ordered]
    line_colors = ['#1f77b4', '#ff7f0e', '#aec7e8', '#ffbb78'] 
    
    # 2-5. Antenna Angles
    for i, (col, color) in enumerate(zip(angle_cols_ordered, line_colors)):
        fig.add_trace(go.Scatter(x=chunk_df['Time_Bin'], y=chunk_df[col], mode='lines', name=col.replace('_deg', ''), line=dict(color=color)), row=i+2, col=1)

    # 6-9. Angular Velocities
    for i, (col, color) in enumerate(zip(v_cols_ordered, line_colors)):
        fig.add_trace(go.Scatter(x=chunk_df['Time_Bin'], y=chunk_df[col], mode='lines', name=col.replace('_deg', ''), line=dict(color=color)), row=i+6, col=1)
        
    # 10. FFT Power
    fig.add_trace(go.Scatter(x=chunk_df['Time_Bin'], y=chunk_df['FFT_Tickling_Power'], mode='lines', name='FFT Power', line=dict(color='purple', width=2)), row=10, col=1)
    fig.add_hline(y=thresh, line_dash="dash", line_color="red", row=10, col=1, annotation_text="Tickling Threshold")

    # Highlight tickling zones across all subplots
    is_tickling = chunk_df['Is_Tickling'].values
    times = chunk_df['Time_Bin'].values
    start_time = None
    for i in range(len(chunk_df)):
        if is_tickling[i] and start_time is None: start_time = times[i]
        elif not is_tickling[i] and start_time is not None:
            fig.add_vrect(x0=start_time, x1=times[i], fillcolor="gold", opacity=0.3, line_width=0, layer="below")
            start_time = None
    if start_time is not None:
        fig.add_vrect(x0=start_time, x1=times[-1], fillcolor="gold", opacity=0.3, line_width=0, layer="below")

    fig.update_layout(
        title=f"Tickling Detection ({start_min} to {end_min} mins) - Bins: {bin_size}s",
        height=2000, hovermode="x unified", showlegend=False, plot_bgcolor='white'
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_xaxes(title_text="Global Time (Seconds)", row=10, col=1)

    plot_path = os.path.join(out_dir, f"Tickling_Plot_{start_min}m_to_{end_min}m.html")
    fig.write_html(plot_path)
    return plot_path

def create_chunked_plots_parallel(df, out_dir, workers):
    chunk_size_sec = CONFIG['CHUNK_MINUTES'] * 60
    max_sec = df['Time_Bin'].max()
    num_chunks = int(max_sec // chunk_size_sec) + 1
    
    tasks = []
    for c in range(num_chunks):
        start_sec = c * chunk_size_sec
        end_sec = (c + 1) * chunk_size_sec
        chunk_df = df[(df['Time_Bin'] >= start_sec) & (df['Time_Bin'] < end_sec)].copy()
        
        if not chunk_df.empty:
            start_min = int(start_sec / 60)
            end_min = int(end_sec / 60)
            tasks.append((chunk_df, start_min, end_min, out_dir, CONFIG['BIN_SIZE_SEC'], CONFIG['TICKLING_FFT_THRESH']))
            
    if not tasks: return

    print(f"Generating {len(tasks)} interactive plot chunks across {workers} cores...")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        list(tqdm(executor.map(_worker_plot, tasks), total=len(tasks), desc="HTML Plots"))

# ==============================================================================
# SKELETON VIDEO GENERATION (MULTIPROCESSING)
# ==============================================================================
def _worker_video_frames(args):
    """Worker function to render a batch of Matplotlib frames and save to temp files."""
    frames, df_subset, x_cols, y_cols, x_min, x_max, y_min, y_max, skeleton_cfg, temp_dir = args
    
    fig, ax = plt.subplots(figsize=(8, 8))
    for f in frames:
        ax.clear()
        
        frame_data = df_subset[df_subset["Global_Frame"] == f].iloc[0]
        bp_dict = {}
        for col in x_cols:
            bp = col.split('_')[1]
            y_col = [c for c in y_cols if c.endswith(f'_{bp}')][0]
            x_val = frame_data[col]
            y_val = frame_data[y_col]
            
            if pd.notna(x_val) and pd.notna(y_val):
                bp_dict[bp] = (x_val, y_val)
        
        if bp_dict:
            xs = [v[0] for v in bp_dict.values()]
            ys = [v[1] for v in bp_dict.values()]
            ax.scatter(xs, ys, color='blue', s=60, label='Bodypoints', zorder=3)
            
            for bp, (x_val, y_val) in bp_dict.items():
                ax.annotate(str(bp), (x_val, y_val), textcoords="offset points", 
                            xytext=(5, 5), ha='left', color='red', fontweight='bold', zorder=4)
            
            for bp1, bp2 in skeleton_cfg:
                if bp1 in bp_dict and bp2 in bp_dict:
                    ax.plot([bp_dict[bp1][0], bp_dict[bp2][0]], 
                            [bp_dict[bp1][1], bp_dict[bp2][1]], color='black', linewidth=2, zorder=2)
        
        ax.set_title(f"Ant Body Parts Assembly @ Frame: {int(f)}")
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.invert_yaxis()
        ax.grid(True, linestyle='--', alpha=0.6)
        if bp_dict:
            ax.legend(loc='upper right')
        
        fig.canvas.draw()
        img_rgba = np.asarray(fig.canvas.buffer_rgba())
        img_bgr = cv2.cvtColor(img_rgba, cv2.COLOR_RGBA2BGR)
        
        path = os.path.join(temp_dir, f"frame_{int(f):08d}.jpg")
        cv2.imwrite(path, img_bgr)
        
    plt.close(fig)
    return True

def create_skeleton_video_parallel(df, out_dir, workers):
    print(f"Starting skeleton video generation across {workers} cores...")
    video_path = os.path.join(out_dir, "Skeleton_Animation.mp4")
    temp_dir = tempfile.mkdtemp()
    
    x_cols = [c for c in df.columns if c.startswith('X_') or c.startswith('x_')]
    y_cols = [c for c in df.columns if c.startswith('Y_') or c.startswith('y_')]
    
    x_min, x_max = df[x_cols].min().min() - 50, df[x_cols].max().max() + 50
    y_min, y_max = df[y_cols].min().min() - 50, df[y_cols].max().max() + 50
    if pd.isna(x_min): x_min, x_max = 0, 1000
    if pd.isna(y_min): y_min, y_max = 0, 1000

    frames = sorted(df['Global_Frame'].unique())
    
    # Split frames evenly among workers
    frame_batches = np.array_split(frames, workers)
    tasks = []
    for batch in frame_batches:
        if len(batch) > 0:
            df_subset = df[df['Global_Frame'].isin(batch)]
            tasks.append((batch, df_subset, x_cols, y_cols, x_min, x_max, y_min, y_max, CONFIG['SKELETON'], temp_dir))
            
    # Render all frames to temp disk in parallel
    with ProcessPoolExecutor(max_workers=workers) as executor:
        list(tqdm(executor.map(_worker_video_frames, tasks), total=len(tasks), desc="Rendering Video Frames"))
        
    print("Stitching rendered frames into MP4...")
    # Determine video dimensions from the very first frame
    first_frame_path = os.path.join(temp_dir, f"frame_{int(frames[0]):08d}.jpg")
    if os.path.exists(first_frame_path):
        sample_img = cv2.imread(first_frame_path)
        h, w = sample_img.shape[:2]
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(video_path, fourcc, CONFIG['FPS'], (w, h))
        
        for f in tqdm(frames, desc="Writing Video File"):
            frame_path = os.path.join(temp_dir, f"frame_{int(f):08d}.jpg")
            if os.path.exists(frame_path):
                img_bgr = cv2.imread(frame_path)
                writer.write(img_bgr)
                
        writer.release()
    else:
        print("Warning: Failed to render first frame, video skipped.")
        
    # Clean up temp files
    shutil.rmtree(temp_dir)
    print(f"Video saved successfully to: {video_path}")

def main():
    args = parse_args()
    
    if not os.path.exists(args.input_csv):
        print(f"Error: Could not find input file at {args.input_csv}")
        return
        
    print("Loading data...")
    df = pd.read_csv(args.input_csv)
    if df.empty:
        print("Data is empty. Exiting.")
        return

    # Dynamically resolve TrackID if placeholder exists in out_dir
    if "Track[ID]" in args.out_dir:
        t_id = df['TrackID'].iloc[0] if 'TrackID' in df.columns else df['track_id'].iloc[0] if 'track_id' in df.columns else "Unknown"
        args.out_dir = args.out_dir.replace("Track[ID]", f"Track{t_id}")
    
    os.makedirs(args.out_dir, exist_ok=True)
        
    # Process the data
    binned_df, raw_df = process_data(df)
    
    # Save the analyzed CSV
    csv_out = os.path.join(args.out_dir, f"Tickling_Features_{CONFIG['BIN_SIZE_SEC']}s.csv")
    binned_df.to_csv(csv_out, index=False)
    
    # 1. Create interactive HTML plots (Accelerated)
    create_chunked_plots_parallel(binned_df, args.out_dir, args.workers)
    
    # 2. Create the skeleton animation video (Accelerated)
    if args.make_video:
        create_skeleton_video_parallel(raw_df, args.out_dir, args.workers)

if __name__ == "__main__":
    main()