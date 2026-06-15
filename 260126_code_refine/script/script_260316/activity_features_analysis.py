import sys, os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Import Machine Learning Libraries
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
try:
    import umap
except ImportError:
    print("WARNING: 'umap-learn' is not installed. Please run: pip install umap-learn")
    umap = None

# ==========================================
# 1. PARAMETERS & CONFIGURATION
# ==========================================
CONFIG = {
    'FPS': 24,
    'BIN_SEC': 300  # 5-minute bins
}

UMAP_PARAMS = {
    'n_components': 3,
    'min_dist': 0.1,
    'metric': 'euclidean',
    'random_state': 42,
    'n_neighbors_max': 15 
}

DBSCAN_PARAMS = {
    'eps': 0.6,
    'min_samples': 4
}

MIN_SAMPLES = 3 

FEATURES = [
    'Max_Speed_px_frame', 'Avg_Speed_px_frame', 'Total_Distance_px', 
    'Predictability_Transitions', 'Spatial_Entropy', 'Contact_Time_Ratio'
]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--activity_csv', required=True, help="Path to Behavioral_Features_1Sec_Bins_All.csv")
    p.add_argument('--stim_csv', required=True, help="Path to Stim_timetable_extracted.csv")
    p.add_argument('--out_dir', required=True, help="Output directory")
    return p.parse_args()

# ==========================================
# 2. PLOTTING FUNCTIONS
# ==========================================
def plot_activity_heatmaps_v2(minute_df, stim_df, out_dir):
    """Heatmap adapted for 'Min_Bin' and the new feature list."""
    print("Generating V2 Activity Heatmaps with Stimulus Pulses...")
    
    df = minute_df.copy().sort_values(by=['TrackID', 'Min_Bin'])
    pulse_minutes = []

    if stim_df is not None and not stim_df.empty:
        pulse_minutes = (stim_df['camframe'] / (CONFIG['FPS'] * 60)).values

    for metric in [f for f in FEATURES if f in df.columns]:
        heatmap_data = df.pivot_table(index='TrackID', columns='Min_Bin', values=metric, aggfunc='mean')
        
        valid_tracks = heatmap_data.dropna(thresh=MIN_SAMPLES).index
        if len(valid_tracks) == 0:
            continue
            
        heatmap_data = heatmap_data.loc[valid_tracks].fillna(0)
        
        plt.figure(figsize=(16, 7))
        ax = sns.heatmap(heatmap_data, cmap="viridis", cbar_kws={'label': metric})
        
        if len(pulse_minutes) > 0:
            cols = heatmap_data.columns.values
            for pm in pulse_minutes:
                # Align pulse minute to the closest Min_Bin index
                closest_idx = np.argmin(np.abs(cols - pm))
                ax.axvline(x=closest_idx, color='white', linestyle='--', linewidth=1.2, alpha=0.8)
                
        plt.title(f"{metric} Across 5-Min Bins with Stimulus Pulses")
        plt.xlabel("Minute Bin")
        plt.ylabel("Track ID")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"Heatmap_{metric}.png"), dpi=300)
        plt.close()

def plot_clustering_results(z_score_df, embedding, labels, name_prefix, out_dir):
    """Plots a heatmap of feature profiles per cluster and a 3D UMAP scatter plot."""
    
    # --- Plot A: Cluster Profiles (Heatmap) ---
    plt.figure(figsize=(12, 6))
    
    # Prevent TrackID from being averaged and plotted as a feature
    heatmap_df = z_score_df.drop(columns=['TrackID'], errors='ignore')
    cluster_profiles = heatmap_df.groupby('Cluster').mean()
    
    sns.heatmap(cluster_profiles, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title(f"Average Z-Scores by Cluster: {name_prefix.replace('_', ' ')}")
    plt.ylabel("DBSCAN Cluster (-1 = Noise)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Cluster_Profile_Heatmap_{name_prefix}.png"), dpi=300)
    plt.close()

    # --- Plot B: 3D UMAP Scatter Plot ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    noise_mask = labels == -1
    cluster_mask = labels != -1

    if np.any(noise_mask):
        ax.scatter(embedding[noise_mask, 0], embedding[noise_mask, 1], embedding[noise_mask, 2], 
                   c='gray', marker='x', alpha=0.3, label='Noise')
    
    if np.any(cluster_mask):
        scatter = ax.scatter(embedding[cluster_mask, 0], embedding[cluster_mask, 1], embedding[cluster_mask, 2], 
                             c=labels[cluster_mask], cmap='Spectral', alpha=0.9, s=50, edgecolor='k')
        plt.colorbar(scatter, label='DBSCAN Cluster')
    
    ax.set_title(f"3D UMAP Embedding: {name_prefix.replace('_', ' ')}")
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_zlabel('UMAP 3')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"UMAP_3D_{name_prefix}.png"), dpi=300)
    plt.close()

# ==========================================
# 3. CLUSTERING PIPELINE
# ==========================================
def perform_clustering_and_plot(summary_df, feature_cols, name_prefix, out_dir):
    print(f"\nStarting Clustering Pipeline for: {name_prefix}")
    
    summary_clean = summary_df[['TrackID'] + feature_cols].dropna().copy()
    if len(summary_clean) < MIN_SAMPLES or umap is None:
        print(f"Skipping {name_prefix}: Not enough data or UMAP missing.")
        return

    # 1. Scale Features
    scaler = StandardScaler()
    z_scores_array = scaler.fit_transform(summary_clean[feature_cols])
    z_score_df = pd.DataFrame(z_scores_array, columns=feature_cols, index=summary_clean['TrackID'])
    
    # 2. UMAP Projection
    safe_neighbors = min(UMAP_PARAMS['n_neighbors_max'], len(summary_clean) - 1)
    reducer = umap.UMAP(
        n_components=UMAP_PARAMS['n_components'],
        min_dist=UMAP_PARAMS['min_dist'],
        metric=UMAP_PARAMS['metric'],
        random_state=UMAP_PARAMS['random_state'],
        n_neighbors=max(2, safe_neighbors)
    )
    embedding = reducer.fit_transform(z_scores_array)
    
    # 3. DBSCAN on the Embedding
    dbscan = DBSCAN(eps=DBSCAN_PARAMS['eps'], min_samples=DBSCAN_PARAMS['min_samples'])
    cluster_labels = dbscan.fit_predict(embedding)
    
    summary_clean['Cluster'] = cluster_labels
    z_score_df['Cluster'] = cluster_labels
    
    num_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    print(f" -> Clusters found: {num_clusters}")
    
    # 4. Plot and Save Standard Clustering Output
    plot_clustering_results(z_score_df.reset_index(), embedding, cluster_labels, name_prefix, out_dir)
    
    # 5. NEW: Generate Phase Shift Boxplots Grouped by Cluster
    is_global = "Global_Phases" in name_prefix
    is_1hour = "1Hour_Phases" in name_prefix
    
    if is_global or is_1hour:
        print(f" -> Generating Grouped Phase Shift Boxplots for {name_prefix}...")
        fig_box, axes_box = plt.subplots(2, 3, figsize=(20, 12))
        axes_box = axes_box.flatten()
        
        phases = ['PreAll', 'StimAll', 'PostAll'] if is_global else ['Before1h', 'During1h', 'After1h']
        phase_labels = ['Before (Pre)', 'During (Stim)', 'After (Post)'] if is_global else ['Before (1h)', 'During (1h)', 'After (1h)']
        
        for i, feat in enumerate(FEATURES):
            feat_phase_cols = [f'{feat}_{p}_mean' for p in phases]
            existing_cols = [c for c in feat_phase_cols if c in summary_clean.columns]
            
            if len(existing_cols) == len(phases):
                melt_cols = ['TrackID', 'Cluster'] + existing_cols
                plot_df = summary_clean[melt_cols].melt(id_vars=['TrackID', 'Cluster'], var_name='Phase', value_name='Value')
                
                phase_map = {f'{feat}_{p}_mean': label for p, label in zip(phases, phase_labels)}
                plot_df['Phase'] = plot_df['Phase'].map(phase_map)
                
                sns.boxplot(data=plot_df, x='Cluster', y='Value', hue='Phase', ax=axes_box[i], palette='Set2', showfliers=False)
                axes_box[i].set_title(f"{feat} Shifts by Cluster", fontsize=12)
                axes_box[i].set_xlabel("DBSCAN Cluster (-1 = Noise)")
                axes_box[i].set_ylabel("Mean Value")
                
        plt.suptitle(f"Phase Shifts by Specific Clusters: {name_prefix.replace('_', ' ')}", fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"Phase_Shift_Boxplots_by_Cluster_{name_prefix}.png"), dpi=300)
        plt.close(fig_box)

    out_csv = os.path.join(out_dir, f"Clustered_{name_prefix}.csv")
    summary_clean.to_csv(out_csv, index=False)


# ==========================================
# 4. MAIN EXECUTION
# ==========================================
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    print("Loading Activity Data and Stimulations...")
    try:
        act_df = pd.read_csv(args.activity_csv)
        stim_df = pd.read_csv(args.stim_csv)
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return

    first_pulse_sec = (stim_df['camframe'].min() // CONFIG['FPS'])
    last_pulse_sec = (stim_df['camframe'].max() // CONFIG['FPS'])
    
    # --- 5-Minute Binning Engine ---
    print("Converting 1-sec data into 5-minute bins...")
    # Min_Bin represents the starting minute of the bin (e.g., 0, 5, 10...)
    act_df['Min_Bin'] = (act_df['Sec_Bin'] // CONFIG['BIN_SEC']) * 5 
    
    # Calculate means of the raw 1-sec features within each 5-min block
    min_df = act_df.groupby(['TrackID', 'Min_Bin'])[FEATURES].mean().reset_index()
    track_ids = min_df['TrackID'].unique()

    # --- Generate Heatmaps ---
    plot_activity_heatmaps_v2(min_df, stim_df, args.out_dir)

    # --- Generate Timeline Plot ---
    print("Generating Continuous Timeline Plot...")
    timeline_agg = min_df.groupby('Min_Bin')[FEATURES].agg(['mean', 'sem']).reset_index()
    timeline_agg['Relative_Hour'] = (timeline_agg['Min_Bin'] - (first_pulse_sec / 60.0)) / 60.0

    fig_time, axes_time = plt.subplots(len(FEATURES), 1, figsize=(14, 3 * len(FEATURES)), sharex=True)
    for i, feat in enumerate(FEATURES):
        ax = axes_time[i]
        mean_vals = timeline_agg[(feat, 'mean')]
        sem_vals = timeline_agg[(feat, 'sem')]
        rel_hour = timeline_agg['Relative_Hour']
        
        ax.plot(rel_hour, mean_vals, color='darkcyan', linewidth=2, label=f'Mean {feat}')
        ax.fill_between(rel_hour, mean_vals - sem_vals, mean_vals + sem_vals, color='darkcyan', alpha=0.3)

        for p in stim_df['camframe']:
            p_sec = p / CONFIG['FPS']
            ax.axvline(x=(p_sec - first_pulse_sec) / 3600.0, color='red', linestyle='-', alpha=0.4, lw=1)

        ax.set_ylabel(feat, fontsize=10)
        ax.grid(True, alpha=0.3)

    axes_time[-1].set_xlabel("Time Relative to First Pulse (Hours)", fontsize=12)
    plt.suptitle("Colony Activity Dynamics (5-Min Bins)", fontsize=16, y=1.01)
    plt.tight_layout()
    fig_time.savefig(os.path.join(args.out_dir, "Activity_Timeline_Continuous.png"), dpi=300, bbox_inches='tight')
    plt.close(fig_time)

    # --- Feature Extraction (Based on the 5-min bins) ---
    print("Extracting Phase Features...")
    
    first_pulse_min = first_pulse_sec / 60.0
    last_pulse_min = last_pulse_sec / 60.0
    
    features_list = []
    for tid in track_ids:
        t_df = min_df[min_df['TrackID'] == tid]
        
        m_before_1h = (t_df['Min_Bin'] >= first_pulse_min - 60) & (t_df['Min_Bin'] < first_pulse_min)
        m_during_1h = (t_df['Min_Bin'] >= first_pulse_min) & (t_df['Min_Bin'] < first_pulse_min + 60)
        m_after_1h  = (t_df['Min_Bin'] > last_pulse_min) & (t_df['Min_Bin'] <= last_pulse_min + 60)

        m_pre_all = t_df['Min_Bin'] < first_pulse_min
        m_stim_all = (t_df['Min_Bin'] >= first_pulse_min) & (t_df['Min_Bin'] <= last_pulse_min)
        m_post_all = t_df['Min_Bin'] > last_pulse_min
        
        track_dict = {'TrackID': tid}
        for feat in FEATURES:
            track_dict[f'{feat}_Total_mean'] = t_df[feat].mean()
            track_dict[f'{feat}_PreAll_mean'] = t_df.loc[m_pre_all, feat].mean()
            track_dict[f'{feat}_StimAll_mean'] = t_df.loc[m_stim_all, feat].mean()
            track_dict[f'{feat}_PostAll_mean'] = t_df.loc[m_post_all, feat].mean()
            track_dict[f'{feat}_Before1h_mean'] = t_df.loc[m_before_1h, feat].mean()
            track_dict[f'{feat}_During1h_mean'] = t_df.loc[m_during_1h, feat].mean()
            track_dict[f'{feat}_After1h_mean'] = t_df.loc[m_after_1h, feat].mean()
            
        features_list.append(track_dict)
        
    feat_df = pd.DataFrame(features_list)
    feat_df.to_csv(os.path.join(args.out_dir, "Activity_Clustering_Features_Per_Track.csv"), index=False)

    # --- Phase Shift Box Plots (Overall Colony) ---
    print("Generating Phase Box Plots...")
    fig_box, axes_box = plt.subplots(2, 3, figsize=(18, 10))
    axes_box = axes_box.flatten()
    
    for i, feat in enumerate(FEATURES):
        cols_to_melt = ['TrackID', f'{feat}_Before1h_mean', f'{feat}_During1h_mean', f'{feat}_After1h_mean']
        plot_df = feat_df[cols_to_melt].melt(id_vars='TrackID', var_name='Phase', value_name='Value')
        
        plot_df['Phase'] = plot_df['Phase'].map({
            f'{feat}_Before1h_mean': 'Before (1h)', 
            f'{feat}_During1h_mean': 'During (1h)', 
            f'{feat}_After1h_mean': 'After (1h)'
        })

        sns.boxplot(data=plot_df.dropna(), x='Phase', y='Value', ax=axes_box[i], palette='viridis', showfliers=False)
        axes_box[i].set_title(f"{feat} Shift", fontsize=12)
        axes_box[i].set_xlabel("")
        axes_box[i].set_ylabel("Mean Value (from 5-min bins)")

    plt.suptitle("Overall Colony Activity Shifts by 1-Hour Phase", fontsize=16)
    plt.tight_layout()
    fig_box.savefig(os.path.join(args.out_dir, "Activity_Before_During_After_1h_BoxPlots.png"), dpi=300)
    plt.close(fig_box)

    # --- Run UMAP/DBSCAN Clustering (7 Separate Runs) ---
    print("\nExecuting 7 independent clustering pipelines...")
    
    # 1. Total Activity
    perform_clustering_and_plot(feat_df, [f'{f}_Total_mean' for f in FEATURES], "1_Activity_Total", args.out_dir)
    
    # 2. Global Pre-Stim
    perform_clustering_and_plot(feat_df, [f'{f}_PreAll_mean' for f in FEATURES], "2_Activity_Global_Pre", args.out_dir)
    
    # 3. Global Stim Phase
    perform_clustering_and_plot(feat_df, [f'{f}_StimAll_mean' for f in FEATURES], "3_Activity_Global_Stim", args.out_dir)
    
    # 4. Global Post-Stim
    perform_clustering_and_plot(feat_df, [f'{f}_PostAll_mean' for f in FEATURES], "4_Activity_Global_Post", args.out_dir)
    
    # 5. Acute 1-Hour Before
    perform_clustering_and_plot(feat_df, [f'{f}_Before1h_mean' for f in FEATURES], "5_Activity_1Hour_Before", args.out_dir)
    
    # 6. Acute 1-Hour During
    perform_clustering_and_plot(feat_df, [f'{f}_During1h_mean' for f in FEATURES], "6_Activity_1Hour_During", args.out_dir)
    
    # 7. Acute 1-Hour After
    perform_clustering_and_plot(feat_df, [f'{f}_After1h_mean' for f in FEATURES], "7_Activity_1Hour_After", args.out_dir)

    print(f"\nSuccess! All 7 clustering tasks and visualizations complete. Results saved to: {args.out_dir}")

if __name__ == "__main__":
    main()