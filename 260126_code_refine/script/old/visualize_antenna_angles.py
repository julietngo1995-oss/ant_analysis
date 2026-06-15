import sys, os, glob, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# DESCRIPTION: Visual verification tool. Plots the skeletal geometry of a 
#              single TrackID over 4 consecutive frames, annotating the 
#              calculated Inner/Outer L/R angles directly on the joints.
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Visualize antenna angle calculations.")
    p.add_argument('--input_dir', required=True, help="Directory containing .npy files")
    p.add_argument('--out_dir', required=True, help="Output directory for the plot")
    p.add_argument('--track_id', type=int, default=None, help="Specific TrackID to plot (Optional)")
    return p.parse_args()

# --- Exact Math Functions from your Pipeline ---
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

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    npy_files = glob.glob(os.path.join(args.input_dir, "*.npy"))
    if not npy_files:
        print("No .npy files found.")
        return

    # Load the first file to find a sample
    print(f"Loading data from {npy_files[0]}...")
    df = pd.DataFrame(np.load(npy_files[0], allow_pickle=True))
    
    if 'BodyPoint' in df.columns:
        df = df.pivot_table(index=['Frame', 'TrackID'], columns='BodyPoint', values=['X', 'Y']).reset_index()
        df.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in df.columns]
        
    df = df.sort_values(['TrackID', 'Frame'])
    
    # Select a TrackID if not provided
    target_tid = args.track_id
    if target_tid is None:
        # Find a track ID that has valid points for all antenna joints
        valid_mask = df[['X_1', 'X_4', 'X_5', 'X_6', 'X_7', 'X_8', 'X_9']].notna().all(axis=1)
        valid_tids = df[valid_mask]['TrackID'].value_counts()
        if valid_tids.empty:
            print("Could not find any tracks with full antenna visibility in this chunk.")
            return
        target_tid = valid_tids.index[0]
        
    print(f"Plotting geometry for TrackID: {target_tid}")
    
    # Filter to specific track and get 4 consecutive frames with valid data
    track_df = df[df['TrackID'] == target_tid].copy()
    track_df = track_df.dropna(subset=['X_1', 'X_4', 'X_5', 'X_6', 'X_7', 'X_8', 'X_9'])
    
    if len(track_df) < 4:
        print("Not enough continuous valid frames for this TrackID.")
        return
        
    sample_df = track_df.head(4).copy()
    
    # --- Perform Angle Calculations ---
    v_5_4 = get_vec(sample_df, '5', '4'); v_5_6 = get_vec(sample_df, '5', '6')
    v_4_1 = get_vec(sample_df, '4', '1'); v_4_5 = get_vec(sample_df, '4', '5')
    v_8_7 = get_vec(sample_df, '8', '7'); v_8_9 = get_vec(sample_df, '8', '9')
    v_7_1 = get_vec(sample_df, '7', '1'); v_7_8 = get_vec(sample_df, '7', '8')
    
    sample_df['Angle_InL'] = 360.0 - angle_between(v_5_4, v_5_6)
    sample_df['Angle_OutL'] = angle_between(v_4_1, v_4_5)
    sample_df['Angle_InR'] = angle_between(v_8_7, v_8_9)
    sample_df['Angle_OutR'] = 360.0 - angle_between(v_7_1, v_7_8)

    # --- Plotting ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    axes = axes.flatten()
    
    for i, (idx, row) in enumerate(sample_df.iterrows()):
        ax = axes[i]
        
        # Invert Y axis to match video coordinates (origin top-left)
        ax.invert_yaxis()
        
        # Plot Body Points
        points = {
            '0': (row['X_0'], row['Y_0']), '1': (row['X_1'], row['Y_1']),
            '4': (row['X_4'], row['Y_4']), '5': (row['X_5'], row['Y_5']), '6': (row['X_6'], row['Y_6']),
            '7': (row['X_7'], row['Y_7']), '8': (row['X_8'], row['Y_8']), '9': (row['X_9'], row['Y_9'])
        }
        
        # Draw skeleton lines
        def draw_line(p1, p2, color):
            if not np.isnan(points[p1][0]) and not np.isnan(points[p2][0]):
                ax.plot([points[p1][0], points[p2][0]], [points[p1][1], points[p2][1]], color=color, lw=2, zorder=1)
                
        # Left Antenna (Blue)
        draw_line('1', '4', 'royalblue')
        draw_line('4', '5', 'royalblue')
        draw_line('5', '6', 'royalblue')
        
        # Right Antenna (Red)
        draw_line('1', '7', 'crimson')
        draw_line('7', '8', 'crimson')
        draw_line('8', '9', 'crimson')
        
        # Body (Gray)
        draw_line('1', '0', 'gray')

        # Scatter points & Annotate IDs
        for bp, (x, y) in points.items():
            if not np.isnan(x):
                ax.scatter(x, y, s=100, color='black', zorder=2)
                ax.text(x+2, y+2, f"BP{bp}", fontsize=10, fontweight='bold', color='black')

        # Annotate Angles at the specific joints
        def annotate_angle(bp, angle_val, label):
            x, y = points[bp]
            if not np.isnan(x) and not np.isnan(angle_val):
                ax.text(x-20, y-10, f"{label}: {angle_val:.1f}°", fontsize=11, 
                        bbox=dict(facecolor='yellow', alpha=0.6, edgecolor='none'))

        annotate_angle('4', row['Angle_OutL'], 'OutL')
        annotate_angle('5', row['Angle_InL'], 'InL')
        annotate_angle('7', row['Angle_OutR'], 'OutR')
        annotate_angle('8', row['Angle_InR'], 'InR')
        
        ax.set_title(f"TrackID: {target_tid} | Frame: {int(row['Frame'])}", fontsize=14)
        ax.set_aspect('equal') # Keep geometry physically accurate
        ax.grid(True, linestyle=':', alpha=0.6)

    plt.suptitle("Geometric Verification of Antenna Angles", fontsize=20, y=1.02)
    plt.tight_layout()
    
    out_file = os.path.join(args.out_dir, f"Antenna_Geometry_Verification_TID{target_tid}.png")
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"Verification plot successfully saved to: {out_file}")

if __name__ == "__main__":
    main()