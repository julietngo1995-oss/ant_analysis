"""
Visualizes population-level distributions of Joint Distances and Angles.
Features:
1. Multi-core CSV loading.
2. Distance & Angle Histograms (4x3 cm).
3. 2D Heatmaps (Angle vs Distance) with heatmap scales (8x3 cm).
4. Logging Top 10 extreme cases (>98th percentile) as skeleton images (4x3 cm).
5. Logging Top 10 Sudden Turns (4-frame bin) as an MP4 video highlight reel.
6. Missing Body Point spread bar chart (8x3 cm).
Format: 600 DPI, Arial Bold 8pt.
"""
import os
import glob
import argparse
import tempfile
import shutil
import cv2
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless mode
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# --- Formatting & Skeleton Constants ---
CM_TO_INCH = 1 / 2.54
SIZE_SHORT = (4 * CM_TO_INCH, 3 * CM_TO_INCH)  # 4x3 cm
SIZE_LONG = (8 * CM_TO_INCH, 3 * CM_TO_INCH)   # 8x3 cm

CONFIG = {
    'SKELETON': [
        ('3', '2'), ('2', '0'), ('0', '1'),  # Body
        ('1', '4'), ('4', '5'), ('5', '6'),  # Left side
        ('1', '7'), ('7', '8'), ('8', '9')   # Right side
    ]
}

def setup_matplotlib():
    """Configures matplotlib for strictly defined publication standards."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 8,
        'xtick.labelsize': 6,  
        'ytick.labelsize': 6,
        'axes.linewidth': 0.8,
        'lines.linewidth': 0.8,
        'figure.dpi': 600,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05
    })

def parse_args():
    p = argparse.ArgumentParser(description="Visualize population distributions and extreme cases.")
    p.add_argument('--input_dir', default="../../results/post_process/stats/frame_csv_logs", help='Path to frame-by-frame CSV logs')
    p.add_argument('--out_dir', default="../../results/post_process/stats/plots", help='Output directory for plots')
    p.add_argument('--workers', type=int, default=16, help='CPU cores to use for loading CSVs')
    return p.parse_args()

def worker_load_columns(csv_file):
    """Worker: Extracts metrics and coordinates for math and skeleton rendering."""
    metric_cols = [
        'Dist_4_5', 'Dist_5_6', 'Dist_7_8', 'Dist_8_9', 'Body_Size',
        'Angle_InL_deg', 'Angle_OutL_deg', 'Angle_InR_deg', 'Angle_OutR_deg',
        'Is_Sudden_Turn', 'Delta_Angle', 'Frame', 'TrackID'
    ]
    coord_cols = [f'X{i}' for i in range(10)] + [f'Y{i}' for i in range(10)]
    all_cols = metric_cols + coord_cols
    
    try:
        df = pd.read_csv(csv_file)
        available = [c for c in all_cols if c in df.columns]
        return df[available]
    except Exception:
        return pd.DataFrame()

def plot_missing_points_spread(df, out_dir):
    """Generates an 8x3 cm bar chart showing the global missing percentage for each Body Point."""
    missing_rates = []
    labels = [f'BP{i}' for i in range(10)]
    
    for i in range(10):
        x_col, y_col = f'X{i}', f'Y{i}'
        if x_col in df.columns and y_col in df.columns:
            # Check if either X or Y is missing for this BP
            rate = df[[x_col, y_col]].isna().any(axis=1).mean() * 100
            missing_rates.append(rate)
        else:
            missing_rates.append(100.0) # Column completely missing
            
    fig, ax = plt.subplots(figsize=SIZE_LONG)
    ax.bar(labels, missing_rates, color='slategray', edgecolor='black', linewidth=0.5)
    
    ax.set_title('Global Missing Body Points Spread')
    ax.set_ylabel('% Missing')
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(out_dir, "Missing_BP_Spread.png"))
    plt.close(fig)

def plot_individual_distance_histograms(df, out_dir):
    """Generates 4x3 cm histograms for segment lengths."""
    segments = ['Dist_4_5', 'Dist_5_6', 'Dist_7_8', 'Dist_8_9']
    titles = ['Seg 4-5 (L)', 'Seg 5-6 (L)', 'Seg 7-8 (R)', 'Seg 8-9 (R)']
    colors = ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78']
    
    for seg, title, color in zip(segments, titles, colors):
        if seg not in df.columns: continue
        data = df[seg].dropna()
        if data.empty: continue
            
        fig, ax = plt.subplots(figsize=SIZE_SHORT)
        ax.hist(data, bins=50, color=color, edgecolor='black', linewidth=0.3)
        ax.set_title(title)
        ax.set_xlabel('Dist (px)')
        ax.set_ylabel('Freq')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout(pad=0.1)
        fig.savefig(os.path.join(out_dir, f"Dist_{seg}.png"))
        plt.close(fig)

def plot_individual_angle_histograms(df, out_dir):
    """Generates 4x3 cm histograms for joint angles."""
    angles = ['Angle_OutL_deg', 'Angle_InL_deg', 'Angle_OutR_deg', 'Angle_InR_deg']
    titles = ['Out L Ang', 'In L Ang', 'Out R Ang', 'In R Ang']
    colors = ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78']
    
    for ang, title, color in zip(angles, titles, colors):
        if ang not in df.columns: continue
        data = df[ang].dropna()
        if data.empty: continue
            
        fig, ax = plt.subplots(figsize=SIZE_SHORT)
        ax.hist(data, bins=50, range=(0, 360), color=color, edgecolor='black', linewidth=0.3)
        ax.set_title(title)
        ax.set_xlabel('Angle (deg)')
        ax.set_ylabel('Freq')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout(pad=0.1)
        fig.savefig(os.path.join(out_dir, f"Angle_{ang}.png"))
        plt.close(fig)

def plot_individual_heatmaps(df, out_dir):
    """Generates 8x3 cm 2D Histograms with a colorbar scale."""
    pairs = [
        ('Dist_4_5', 'Angle_OutL_deg', 'Out L: D(4-5) vs Ang'),
        ('Dist_5_6', 'Angle_InL_deg', 'In L: D(5-6) vs Ang'),
        ('Dist_7_8', 'Angle_OutR_deg', 'Out R: D(7-8) vs Ang'),
        ('Dist_8_9', 'Angle_InR_deg', 'In R: D(8-9) vs Ang')
    ]
    
    for dist_col, ang_col, title in pairs:
        if dist_col not in df.columns or ang_col not in df.columns: continue
        valid_data = df[[dist_col, ang_col]].dropna()
        if valid_data.empty: continue
            
        fig, ax = plt.subplots(figsize=SIZE_LONG)
        x = valid_data[dist_col]
        y = valid_data[ang_col]
        
        ret = ax.hist2d(x, y, bins=[40, 40], range=[[0, x.max()], [0, 360]], cmap='viridis', cmin=1)
        
        # Add Heat Map Scale (Colorbar)
        cb = fig.colorbar(ret[3], ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=5)
        cb.outline.set_linewidth(0.5)
        
        ax.set_title(title, fontsize=8)
        ax.set_xlabel('Dist (px)', fontsize=8)
        ax.set_ylabel('Angle (deg)', fontsize=8)
        
        plt.tight_layout(pad=0.1)
        fig.savefig(os.path.join(out_dir, f"Heatmap_{dist_col}_vs_{ang_col}.png"))
        plt.close(fig)

def render_skeleton_to_ax(ax, row, title=""):
    """Draws the ant skeleton using extracted X/Y coordinates."""
    bp_dict = {}
    for i in range(10):
        x_val, y_val = row.get(f'X{i}'), row.get(f'Y{i}')
        if pd.notna(x_val) and pd.notna(y_val):
            bp_dict[str(i)] = (x_val, y_val)
    
    if bp_dict:
        xs = [v[0] for v in bp_dict.values()]
        ys = [v[1] for v in bp_dict.values()]
        ax.scatter(xs, ys, color='blue', s=20, zorder=3)
        
        for bp1, bp2 in CONFIG['SKELETON']:
            if bp1 in bp_dict and bp2 in bp_dict:
                ax.plot([bp_dict[bp1][0], bp_dict[bp2][0]], 
                        [bp_dict[bp1][1], bp_dict[bp2][1]], color='black', linewidth=1.0, zorder=2)
        
        ax.invert_yaxis()
        ax.set_aspect('equal')
    
    ax.set_title(title, fontsize=6)
    ax.axis('off')

def log_extreme_cases(df, out_dir):
    """Finds >98th percentile data and saves the top 10 skeletons as 4x3 cm images."""
    log_dir = os.path.join(out_dir, "extreme_cases_98th")
    os.makedirs(log_dir, exist_ok=True)
    
    metrics = {
        'Body_Size': 'Body Size',
        'Dist_4_5': 'Seg 4-5',
        'Dist_5_6': 'Seg 5-6',
        'Dist_7_8': 'Seg 7-8',
        'Dist_8_9': 'Seg 8-9',
        'Angle_InL_deg': 'In Angle L',
        'Angle_OutL_deg': 'Out Angle L',
        'Angle_InR_deg': 'In Angle R',
        'Angle_OutR_deg': 'Out Angle R'
    }
    
    print("Finding and logging top 10 extreme cases (>98th percentile)...")
    for col, label in metrics.items():
        if col not in df.columns: continue
        
        threshold = df[col].quantile(0.98)
        # Extract the absolute top 10 frames that sit above the 98% threshold
        extremes = df[df[col] >= threshold].nlargest(10, col)
        
        for i, (idx, row) in enumerate(extremes.iterrows()):
            fig, ax = plt.subplots(figsize=SIZE_SHORT)
            val = row[col]
            title = f"{label}: {val:.1f} (>98%)"
            
            render_skeleton_to_ax(ax, row, title)
            
            save_path = os.path.join(log_dir, f"Top10_{col.replace('_','-')}_rank{i+1}.png")
            fig.savefig(save_path)
            plt.close(fig)

def log_sudden_turn_highlights(df, out_dir):
    """Finds frames with sudden turns (4-frame bin) and creates an MP4 highlight video."""
    if 'Is_Sudden_Turn' not in df.columns: 
        print("Sudden turn data missing. Skipping video.")
        return
        
    turn_frames = df[df['Is_Sudden_Turn'] == True].copy()
    if turn_frames.empty:
        print("No sudden turns detected to log.")
        return

    print(f"Detected {len(turn_frames)} sudden turns. Generating highlights video...")
    
    # Sample top 10 most extreme turns by Delta_Angle magnitude
    turn_frames['abs_delta'] = turn_frames['Delta_Angle'].abs()
    highlights = turn_frames.nlargest(10, 'abs_delta')
    
    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(out_dir, "Sudden_Turns_4FrameGap.mp4")
    
    frame_paths = []
    fig, ax = plt.subplots(figsize=(6, 6))
    
    for i, (idx, turn_row) in enumerate(highlights.iterrows()):
        ax.clear()
        title = f"Sudden Turn (4-Frame Gap) | ID: {int(turn_row['TrackID'])} | \u0394 Angle: {turn_row['Delta_Angle']:.1f}\u00b0"
        render_skeleton_to_ax(ax, turn_row, title)
        
        coords_x = [turn_row[f'X{j}'] for j in range(10) if pd.notna(turn_row[f'X{j}'])]
        coords_y = [turn_row[f'Y{j}'] for j in range(10) if pd.notna(turn_row[f'Y{j}'])]
        if coords_x:
            ax.set_xlim(min(coords_x)-50, max(coords_x)+50)
            ax.set_ylim(min(coords_y)-50, max(coords_y)+50)
            ax.invert_yaxis()

        f_path = os.path.join(temp_dir, f"turn_{i:04d}.jpg")
        fig.savefig(f_path, dpi=150)
        frame_paths.append(f_path)
        
    plt.close(fig)
    
    # Stitch frames into a slow-motion highlights reel
    if frame_paths:
        sample = cv2.imread(frame_paths[0])
        h, w = sample.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(video_path, fourcc, 2, (w, h)) 
        
        for p in frame_paths:
            img = cv2.imread(p)
            # FORCE RESIZE to match the exact dimensions of the first frame
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            writer.write(img)
            
        writer.release()
        print(f"Sudden turn highlights saved to: {video_path}")
        
    shutil.rmtree(temp_dir)

def main():
    setup_matplotlib()
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    csv_files = sorted(glob.glob(os.path.join(args.input_dir, "*.csv")))
    if not csv_files:
        print(f"Error: No CSV files found in {args.input_dir}")
        return
        
    print(f"Loading {len(csv_files)} frame logs across {args.workers} cores...")
    
    df_list = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for res_df in tqdm(executor.map(worker_load_columns, csv_files), total=len(csv_files), desc="Reading CSVs"):
            if not res_df.empty:
                df_list.append(res_df)
                
    if not df_list:
        print("No valid data loaded.")
        return
        
    print("Concatenating data (population pooling)...")
    master_df = pd.concat(df_list, ignore_index=True)
    print(f"Total valid frames loaded: {len(master_df):,}")
    
    print("Generating distribution plots and heatmaps...")
    plot_missing_points_spread(master_df, args.out_dir)
    plot_individual_distance_histograms(master_df, args.out_dir)
    plot_individual_angle_histograms(master_df, args.out_dir)
    plot_individual_heatmaps(master_df, args.out_dir)
    
    print("Logging top extreme skeleton images...")
    log_extreme_cases(master_df, args.out_dir)
    
    print("Logging sudden turns (4-frame gap)...")
    log_sudden_turn_highlights(master_df, args.out_dir)
    
    print(f"Success! All graphs and images saved to: {args.out_dir}")

if __name__ == "__main__":
    main()