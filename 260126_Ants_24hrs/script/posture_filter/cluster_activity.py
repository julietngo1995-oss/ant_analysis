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
    'FPS': 28,      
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
    p.add_argument('--activity_csv', default="../../results/post_process/activity/Behavioral_Features_1Sec_Bins_All.csv")
    p.add_argument('--out_dir', default="../../results/post_process/activity/clustering_plots")
    return p.parse_args()

# ==========================================
# 2. PLOTTING FUNCTIONS
# ==========================================
def plot_activity_heatmaps_24h(minute_df, out_dir):
    print("Generating 24-Hour Activity Heatmaps...")
    df = minute_df.copy().sort_values(by=['TrackID', 'Min_Bin'])

    for metric in [f for f in FEATURES if f in df.columns]:
        heatmap_data = df.pivot_table(index='TrackID', columns='Min_Bin', values=metric, aggfunc='mean')
        
        valid_tracks = heatmap_data.dropna(thresh=MIN_SAMPLES).index
        if len(valid_tracks) == 0: continue
            
        heatmap_data = heatmap_data.loc[valid_tracks].fillna(0)
        
        plt.figure(figsize=(16, 7))
        ax = sns.heatmap(heatmap_data, cmap="viridis", cbar_kws={'label': metric})
                
        plt.title(f"{metric} Across 24 Hours (5-Min Bins)")
        plt.xlabel("Minute Bin")
        plt.ylabel("Track ID")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"Heatmap_{metric}_24h.png"), dpi=300)
        plt.close()

def plot_clustering_results(z_score_df, embedding, labels, name_prefix, out_dir):
    # Plot A: Cluster Profiles (Heatmap)
    plt.figure(figsize=(12, 6))
    heatmap_df = z_score_df.drop(columns=['TrackID'], errors='ignore')
    cluster_profiles = heatmap_df.groupby('Cluster').mean()
    
    sns.heatmap(cluster_profiles, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title(f"Average Z-Scores by Cluster: {name_prefix.replace('_', ' ')}")
    plt.ylabel("DBSCAN Cluster (-1 = Noise)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Cluster_Profile_Heatmap_{name_prefix}.png"), dpi=300)
    plt.close()

    # Plot B: 3D UMAP Scatter Plot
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

    scaler = StandardScaler()
    z_scores_array = scaler.fit_transform(summary_clean[feature_cols])
    z_score_df = pd.DataFrame(z_scores_array, columns=feature_cols, index=summary_clean['TrackID'])
    
    safe_neighbors = min(UMAP_PARAMS['n_neighbors_max'], len(summary_clean) - 1)
    reducer = umap.UMAP(
        n_components=UMAP_PARAMS['n_components'],
        min_dist=UMAP_PARAMS['min_dist'],
        metric=UMAP_PARAMS['metric'],
        random_state=UMAP_PARAMS['random_state'],
        n_neighbors=max(2, safe_neighbors)
    )
    embedding = reducer.fit_transform(z_scores_array)
    
    dbscan = DBSCAN(eps=DBSCAN_PARAMS['eps'], min_samples=DBSCAN_PARAMS['min_samples'])
    cluster_labels = dbscan.fit_predict(embedding)
    
    summary_clean['Cluster'] = cluster_labels
    z_score_df['Cluster'] = cluster_labels
    
    num_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    print(f" -> Clusters found: {num_clusters}")
    
    plot_clustering_results(z_score_df.reset_index(), embedding, cluster_labels, name_prefix, out_dir)
    
    out_csv = os.path.join(out_dir, f"Clustered_{name_prefix}.csv")
    summary_clean.to_csv(out_csv, index=False)

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    try:
        act_df = pd.read_csv(args.activity_csv)
    except FileNotFoundError:
        print(f"Error: Activity CSV not found at {args.activity_csv}. Run calc_activity.py first!")
        return

    print("Converting 1-sec data into 5-minute bins...")
    act_df['Min_Bin'] = (act_df['Sec_Bin'] // CONFIG['BIN_SEC']) * 5 
    min_df = act_df.groupby(['TrackID', 'Min_Bin'])[FEATURES].mean().reset_index()
    track_ids = min_df['TrackID'].unique()

    # --- Generate Heatmaps ---
    plot_activity_heatmaps_24h(min_df, args.out_dir)

    # --- Generate Timeline Plot ---
    print("Generating Continuous 24-Hour Timeline Plot...")
    timeline_agg = min_df.groupby('Min_Bin')[FEATURES].agg(['mean', 'sem']).reset_index()
    
    # Calculate absolute time in hours based on the minute bin
    timeline_agg['Hour'] = timeline_agg['Min_Bin'] / 60.0

    fig_time, axes_time = plt.subplots(len(FEATURES), 1, figsize=(14, 3 * len(FEATURES)), sharex=True)
    for i, feat in enumerate(FEATURES):
        ax = axes_time[i]
        mean_vals = timeline_agg[(feat, 'mean')]
        sem_vals = timeline_agg[(feat, 'sem')]
        hour = timeline_agg['Hour']
        
        ax.plot(hour, mean_vals, color='darkcyan', linewidth=2, label=f'Mean {feat}')
        ax.fill_between(hour, mean_vals - sem_vals, mean_vals + sem_vals, color='darkcyan', alpha=0.3)

        ax.set_ylabel(feat, fontsize=10)
        ax.grid(True, alpha=0.3)

    axes_time[-1].set_xlabel("Time (Hours)", fontsize=12)
    plt.suptitle("Colony Activity Dynamics Over 24 Hours", fontsize=16, y=1.01)
    plt.tight_layout()
    fig_time.savefig(os.path.join(args.out_dir, "Activity_Timeline_24h_Continuous.png"), dpi=300, bbox_inches='tight')
    plt.close(fig_time)

    # --- Feature Extraction (Overall 24-Hour Mean) ---
    print("Extracting 24-Hour Overall Features...")
    features_list = []
    for tid in track_ids:
        t_df = min_df[min_df['TrackID'] == tid]
        
        track_dict = {'TrackID': tid}
        for feat in FEATURES:
            # Generate a single average feature score covering the entire 24h lifespan of the track
            track_dict[f'{feat}_24h_mean'] = t_df[feat].mean()
            
        features_list.append(track_dict)
        
    feat_df = pd.DataFrame(features_list)
    feat_df.to_csv(os.path.join(args.out_dir, "Activity_Clustering_Features_Per_Track_24h.csv"), index=False)

    # --- Run UMAP/DBSCAN Clustering (1 Single Run) ---
    print("\nExecuting Clustering Pipeline for 24-Hour Data...")
    perform_clustering_and_plot(feat_df, [f'{f}_24h_mean' for f in FEATURES], "Colony_Activity_24h", args.out_dir)

    print(f"\nSuccess! 24-Hour clustering and visualizations complete. Results saved to: {args.out_dir}")

if __name__ == "__main__":
    main()