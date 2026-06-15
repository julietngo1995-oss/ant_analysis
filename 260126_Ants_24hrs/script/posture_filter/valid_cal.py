"""
Mathematical Validation Script:
Extracts the FIRST TrackID from the FIRST .pkl file, calculates all features,
and plots the exact skeleton alongside the calculated metrics to visually 
confirm the accuracy of angles, distances, and 4-frame orientation tracking.
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CONFIG = {
    'FPS': 28,
    'TURN_THRESH': 45.0,  # Degrees threshold for a sudden turn
    'SKELETON': [
        ('3', '2'), ('2', '0'), ('0', '1'),  # Body
        ('1', '4'), ('4', '5'), ('5', '6'),  # Left side
        ('1', '7'), ('7', '8'), ('8', '9')   # Right side
    ]
}

# --- Exact Math Functions from the Pipeline ---
def calc_distance(df, bp_a, bp_b):
    xa, ya = f'X{bp_a}', f'Y{bp_a}'
    xb, yb = f'X{bp_b}', f'Y{bp_b}'
    if all(col in df.columns for col in [xa, ya, xb, yb]):
        return np.sqrt((df[xa] - df[xb])**2 + (df[ya] - df[yb])**2)
    return np.full(len(df), np.nan)

def get_vec(df, bp_from, bp_to):
    xa, ya = f'X{bp_from}', f'Y{bp_from}'
    xb, yb = f'X{bp_to}', f'Y{bp_to}'
    if all(col in df.columns for col in [xa, ya, xb, yb]):
        dx = df[xb] - df[xa]
        dy = df[yb] - df[ya]
        return np.column_stack([dx.to_numpy(), dy.to_numpy()])
    return np.full((len(df), 2), np.nan)

def angle_between(v1, v2):
    ang1 = np.arctan2(v1[:, 1], v1[:, 0])
    ang2 = np.arctan2(v2[:, 1], v2[:, 0])
    ddeg = (np.degrees(ang2 - ang1) + 360.0) % 360.0
    l1 = np.linalg.norm(v1, axis=1)
    l2 = np.linalg.norm(v2, axis=1)
    bad = (l1 == 0) | (l2 == 0) | np.isnan(ang1) | np.isnan(ang2)
    ddeg[bad] = np.nan
    return ddeg

def render_skeleton_with_stats(ax, row):
    """Draws the skeleton and overlays the calculated text metrics."""
    bp_dict = {}
    for i in range(10):
        x_val, y_val = row.get(f'X{i}'), row.get(f'Y{i}')
        if pd.notna(x_val) and pd.notna(y_val):
            bp_dict[str(i)] = (x_val, y_val)
    
    # Plot Body Points
    if bp_dict:
        xs = [v[0] for v in bp_dict.values()]
        ys = [v[1] for v in bp_dict.values()]
        ax.scatter(xs, ys, color='royalblue', s=30, zorder=3)
        
        # Plot Skeleton Lines
        for bp1, bp2 in CONFIG['SKELETON']:
            if bp1 in bp_dict and bp2 in bp_dict:
                ax.plot([bp_dict[bp1][0], bp_dict[bp2][0]], 
                        [bp_dict[bp1][1], bp_dict[bp2][1]], color='black', linewidth=1.5, zorder=2)
        
        # Invert Y to match image coordinates
        ax.invert_yaxis()
        ax.set_aspect('equal')
        
        # Auto-scale limits with some padding
        ax.set_xlim(min(xs) - 20, max(xs) + 20)
        ax.set_ylim(max(ys) + 20, min(ys) - 20) # Inverted Y limits
    
    # Compile the text overlay
    is_turn = row.get('Flag_Turn_4F', False)
    is_jump = row.get('Flag_BP0_Accel', False)
    
    stats_text = (
        f"Frame: {int(row['Frame'])}\n"
        f"Body Size: {row.get('Body_Size', np.nan):.1f} px\n"
        f"Dist(4-5): {row.get('Dist_4_5', np.nan):.1f} px\n"
        f"In Angle L: {row.get('Angle_InL_deg', np.nan):.1f}°\n"
        f"Orient: {row.get('Orientation_Deg', np.nan):.1f}°\n"
        f"Δ Orient(4F): {row.get('Delta_Orient', np.nan):.1f}°\n"
        f"BP0 Accel(4F): {row.get('BP0_Accel_4F', np.nan):.1f} px\n"
        f"Turn Flag: {is_turn}\n"
        f"Jump Flag: {is_jump}"
    )
    
    # Place text box in the upper left corner of the subplot
    # Highlight the box in red if an anomaly is detected
    box_color = 'lightcoral' if (is_turn or is_jump) else 'wheat'
    props = dict(boxstyle='round', facecolor=box_color, alpha=0.8)
    
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', bbox=props)
    
    ax.axis('off')

def main():
    input_dir = "../../results/post_process/frame_merge"
    out_dir = "../../results/post_process/stats/plots/validation"
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Find the first PKL file
    pkl_files = sorted(glob.glob(os.path.join(input_dir, "*.pkl")))
    if not pkl_files:
        print(f"Error: No .pkl files found in {input_dir}")
        return
        
    first_file = pkl_files[0]
    print(f"Loading first chunk for validation: {os.path.basename(first_file)}")
    df = pd.read_pickle(first_file)
    
    # 2. Get the very first TrackID
    target_track = df['TrackID'].unique()[0]
    print(f"Isolating TrackID: {target_track}")
    
    df = df[df['TrackID'] == target_track].sort_values('Frame').reset_index(drop=True)
    
    # 3. Calculate all features
    df['Dist_4_5'] = calc_distance(df, '4', '5')
    df['Dist_5_6'] = calc_distance(df, '5', '6')
    df['Dist_7_8'] = calc_distance(df, '7', '8')
    df['Dist_8_9'] = calc_distance(df, '8', '9')
    df['Body_Size'] = calc_distance(df, '3', '1')
    
    v_5_4 = get_vec(df, '5', '4')
    v_5_6 = get_vec(df, '5', '6')
    df['Angle_InL_deg'] = 360.0 - angle_between(v_5_4, v_5_6)
    
    v_4_1 = get_vec(df, '4', '1')
    v_4_5 = get_vec(df, '4', '5')
    df['Angle_OutL_deg'] = angle_between(v_4_1, v_4_5)
    
    # Sudden Turn Calculation
    if all(c in df.columns for c in ['X1', 'Y1', 'X3', 'Y3']):
        df['Orientation_Deg'] = np.degrees(np.arctan2(df['Y1'] - df['Y3'], df['X1'] - df['X3']))
        df['Frame_Diff_4'] = df['Frame'].diff(periods=4)
        delta_orient = df['Orientation_Deg'].diff(periods=4)
        df['Delta_Orient'] = (delta_orient + 180) % 360 - 180
        df.loc[df['Frame_Diff_4'] != 4, 'Delta_Orient'] = np.nan
        df['Flag_Turn_4F'] = df['Delta_Orient'].abs() > CONFIG['TURN_THRESH']
    else:
        df['Orientation_Deg'] = np.nan
        df['Delta_Orient'] = np.nan
        df['Flag_Turn_4F'] = False

    # Sudden Jump Calculation (BP0 Velocity)
    if all(c in df.columns for c in ['X0', 'Y0']):
        df['BP0_dx'] = df['X0'].diff()
        df['BP0_dy'] = df['Y0'].diff()
        df['BP0_Speed'] = np.sqrt(df['BP0_dx']**2 + df['BP0_dy']**2)
        df['BP0_Accel_4F'] = df['BP0_Speed'].diff(periods=4).abs()
        
        # Calculate 98th percentile for this specific track to flag jumps
        q98_bp0 = df['BP0_Accel_4F'].quantile(0.98)
        df['Flag_BP0_Accel'] = df['BP0_Accel_4F'] > q98_bp0
    else:
        df['BP0_Accel_4F'] = np.nan
        df['Flag_BP0_Accel'] = False

    # 4. Save detailed CSV for manual inspection
    csv_out = os.path.join(out_dir, f"Validation_Track_{int(target_track)}.csv")
    df.to_csv(csv_out, index=False)
    print(f"Saved highly detailed coordinate and math CSV to: {csv_out}")

    # 5. Plot 5 frames sequentially (Starting from frame index 4 to ensure the 4-Frame diff is calculated)
    start_idx = 4
    end_idx = min(start_idx + 5, len(df))
    plot_df = df.iloc[start_idx:end_idx]
    
    if plot_df.empty:
        print("Not enough frames to plot validation.")
        return

    fig, axes = plt.subplots(1, len(plot_df), figsize=(16, 4), dpi=300)
    if len(plot_df) == 1: axes = [axes] # Handle single frame edge case
    
    for ax, (idx, row) in zip(axes, plot_df.iterrows()):
        render_skeleton_with_stats(ax, row)
        
    plt.tight_layout()
    img_out = os.path.join(out_dir, f"Validation_Skeleton_Track_{int(target_track)}.png")
    fig.savefig(img_out)
    plt.close(fig)
    
    print(f"Saved visual posture verification to: {img_out}")
    print("\nValidation complete! Please check the output images and CSV.")

if __name__ == "__main__":
    main()