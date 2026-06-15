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
    print("WARNING: 'umap-learn' is not installed. UMAP visualizations will be skipped.")
    print("Please run: pip install umap-learn")
    umap = None

# ==============================================================================
# CONFIGURATION & PARAMETERS
# ==============================================================================
CONFIG = {
    'FPS': 24,
    'BIN_SEC': 3600,  # 1-hour bins for timeline plot
    
    # --- Clustering & UMAP Parameters (Easily change these!) ---
    'DBSCAN_EPS': 0.65,        # Max distance between points for DBSCAN (higher = fewer/larger clusters)
    'DBSCAN_MIN_SAMPLES': 1,   # Min points to form a core cluster
    'UMAP_N_NEIGHBORS': 10,    # Balances local vs global structure in UMAP
    'UMAP_MIN_DIST': 0.1       # Controls how tightly UMAP packs points together
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--sleep_csv', required=True, help="Path to Sleep_Phase_Raw_Data.csv")
    p.add_argument('--stim_csv', required=True, help="Path to Stim_timetable_extracted.csv")
    p.add_argument('--out_dir', required=True, help="Output directory")
    p.add_argument('--summary_csv', required=False, default=None, help="Path to Sleep_Sec_Per_Hour_Summary.csv")
    return p.parse_args()

def perform_clustering(df, feature_cols, name_prefix, out_dir, summary_df=None):
    """Applies Z-score, DBSCAN, and UMAP to a specific subset of features."""
    # 1. Prepare Data (Drop ants that are missing/NaN in these specific phases)
    # We keep all columns in sub_df so we can always plot the phases later
    sub_df = df.dropna(subset=feature_cols).copy()
    
    if len(sub_df) < 3:
        print(f"Skipping {name_prefix}: Not enough valid tracks for clustering.")
        return
        
    X = sub_df[feature_cols].values
    
    # 2. Z-Score Standardization
    X_scaled = StandardScaler().fit_transform(X)
    
    # 3. DBSCAN Clustering (Using parameters from CONFIG)
    dbscan = DBSCAN(eps=CONFIG['DBSCAN_EPS'], min_samples=CONFIG['DBSCAN_MIN_SAMPLES'])
    clusters = dbscan.fit_predict(X_scaled)
    sub_df['ClusterID'] = clusters
    
    # --- Create Cluster Labels with Sample Counts ---
    cluster_counts = sub_df['ClusterID'].value_counts()
    sub_df['Cluster_Label'] = sub_df['ClusterID'].apply(
        lambda x: f"Noise (-1) (N={cluster_counts[x]})" if x == -1 else f"Cluster {x} (N={cluster_counts[x]})"
    )
    
    # --- Plot Z-Score distributions as HEATMAP ---
    z_df = pd.DataFrame(X_scaled, columns=feature_cols)
    z_df['Cluster_Label'] = sub_df['Cluster_Label'].values
    
    # Calculate mean Z-score per cluster for the heatmap
    z_mean = z_df.groupby('Cluster_Label')[feature_cols].mean()
    
    plt.figure(figsize=(max(8, len(feature_cols) * 1.5), max(4, len(z_mean) * 0.8)))
    sns.heatmap(z_mean, cmap='coolwarm', center=0, annot=True, fmt=".2f", linewidths=.5)
    plt.title(f"Mean Z-Score Heatmap by Cluster: {name_prefix.replace('_', ' ')}")
    plt.ylabel("Cluster")
    plt.xlabel("Feature")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"ZScore_Heatmap_By_Cluster_{name_prefix}.png"), dpi=300)
    plt.close()
    
    # --- UMAP & Scatter Visualization ---
    if len(feature_cols) >= 2 and umap is not None:
        # Run 2D UMAP
        reducer_2d = umap.UMAP(
            n_components=2, 
            random_state=42,
            n_neighbors=CONFIG['UMAP_N_NEIGHBORS'],
            min_dist=CONFIG['UMAP_MIN_DIST']
        )
        embedding_2d = reducer_2d.fit_transform(X_scaled)
        sub_df['UMAP_1'] = embedding_2d[:, 0]
        sub_df['UMAP_2'] = embedding_2d[:, 1]
        
        plt.figure(figsize=(10, 8))
        plot_data = sub_df.sort_values('ClusterID') # Noise gets drawn first
        sns.scatterplot(
            data=plot_data, x='UMAP_1', y='UMAP_2', 
            hue='Cluster_Label', palette='tab10', 
            s=80, edgecolor='black', alpha=0.8
        )
        plt.title(f"2D UMAP Projection: {name_prefix.replace('_', ' ')}", fontsize=16)
        plt.xlabel("UMAP Dimension 1")
        plt.ylabel("UMAP Dimension 2")
        plt.legend(title="DBSCAN Clusters", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"UMAP_2D_Cluster_{name_prefix}.png"), dpi=300)
        plt.close()

    if len(feature_cols) >= 3 and umap is not None:
        # Run 3D UMAP
        reducer_3d = umap.UMAP(
            n_components=3, 
            random_state=42,
            n_neighbors=CONFIG['UMAP_N_NEIGHBORS'],
            min_dist=CONFIG['UMAP_MIN_DIST']
        )
        embedding_3d = reducer_3d.fit_transform(X_scaled)
        sub_df['UMAP_3D_1'] = embedding_3d[:, 0]
        sub_df['UMAP_3D_2'] = embedding_3d[:, 1]
        sub_df['UMAP_3D_3'] = embedding_3d[:, 2]
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        unique_clusters = sorted(sub_df['ClusterID'].unique())
        cmap = plt.get_cmap('tab10')
        
        for cid in unique_clusters:
            c_df = sub_df[sub_df['ClusterID'] == cid]
            label_str = c_df['Cluster_Label'].iloc[0]
            if cid == -1:
                ax.scatter(c_df['UMAP_3D_1'], c_df['UMAP_3D_2'], c_df['UMAP_3D_3'], 
                           c='gray', label=label_str, s=30, alpha=0.5)
            else:
                color = cmap(cid % 10)
                ax.scatter(c_df['UMAP_3D_1'], c_df['UMAP_3D_2'], c_df['UMAP_3D_3'], 
                           c=[color], label=label_str, s=60, edgecolor='k', alpha=0.9)
                           
        ax.set_title(f"3D UMAP Clustering: {name_prefix.replace('_', ' ')}")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_zlabel("UMAP 3")
        ax.legend(loc='best', bbox_to_anchor=(1.05, 1))
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"UMAP_3D_Cluster_{name_prefix}.png"), dpi=300)
        plt.close()

    # --- Plot Total Sleep Time (Before, During, After) By Cluster ---
    plot_labels = ['Before Stim', 'During Stim', 'After Stim']
    
    if summary_df is not None:
        # Link the pre-calculated summary data to the clusters assigned above
        cluster_map = sub_df[['TrackID', 'ClusterID', 'Cluster_Label']]
        merged_summary = pd.merge(summary_df, cluster_map, on='TrackID', how='inner')
        melted_raw = merged_summary[merged_summary['Phase'].isin(['Pre-Stim', 'Stim-Phase', 'Post-Stim'])].copy()
        melted_raw['Phase'] = melted_raw['Phase'].map({
            'Pre-Stim': 'Before Stim', 
            'Stim-Phase': 'During Stim', 
            'Post-Stim': 'After Stim'
        })
        y_col = 'Sleep_Sec_per_Hour'
    else:
        # Fallback to calculated means if summary_csv is missing
        plot_cols = ['Mean_Before_Sleep', 'Mean_During_Sleep', 'Mean_After_Sleep']
        melted_raw = sub_df.melt(
            id_vars=['TrackID', 'ClusterID', 'Cluster_Label'],
            value_vars=plot_cols,
            var_name='Phase',
            value_name='Mean_Sleep'
        )
        phase_map = dict(zip(plot_cols, plot_labels))
        melted_raw['Phase'] = melted_raw['Phase'].map(phase_map)
        y_col = 'Mean_Sleep'
    
    # Create a faceted grid of boxplots (one plot per cluster)
    g = sns.catplot(
        data=melted_raw.sort_values('ClusterID'), 
        x='Phase', y=y_col, 
        col='Cluster_Label', col_wrap=3,
        kind='box', 
        palette=['#3F5182', '#2A827E', '#6CBE6C'], # Custom palette matching earlier styles
        order=plot_labels, showfliers=False
    )
    
    # Overlay stripplot to show the individual ants' data points
    g.map_dataframe(
        sns.stripplot, x='Phase', y=y_col, 
        order=plot_labels, color='black', alpha=0.4, jitter=True, size=4
    )
    
    g.set_titles("{col_name}")
    g.set_axis_labels("", "Sleep Time (Sec / Hour)")
            
    plt.suptitle(f"Sleep Phase Comparison by Cluster\nClustering Method: {name_prefix.replace('_', ' ')}", y=1.05, fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Cluster_Phase_BoxPlots_{name_prefix}.png"), dpi=300)
    plt.close()

    # --- Export ---
    out_csv = os.path.join(out_dir, f"Clustered_{name_prefix}.csv")
    sub_df.to_csv(out_csv, index=False)
    print(f" -> Generated clustering for {name_prefix} (Saved to {os.path.basename(out_csv)})")

def main():
    sns.set_theme(style="whitegrid") # Apply clean grid theme
    
    args = parse_args()
    
    # Create sub-directory for all analysis outputs
    results_dir = os.path.join(args.out_dir, "sleep_analysis_results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Attempt to automatically locate the summary CSV if not explicitly passed
    summary_path = args.summary_csv
    if not summary_path:
        parent_dir = os.path.dirname(os.path.normpath(args.out_dir))
        inferred_path = os.path.join(parent_dir, "Sleep_Sec_Per_Hour_Summary.csv")
        if os.path.exists(inferred_path):
            summary_path = inferred_path
            
    summary_df = None
    if summary_path and os.path.exists(summary_path):
        print(f"Loading pre-calculated summary data from {summary_path}...")
        summary_df = pd.read_csv(summary_path)
    
    print("Loading Sleep Raw Data and Stimulations...")
    try:
        sleep_df = pd.read_csv(args.sleep_csv)
        stim_df = pd.read_csv(args.stim_csv)
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return

    # Convert stim frames to seconds
    stim_df['Pulse_Sec'] = stim_df['camframe'] // CONFIG['FPS']
    first_pulse = stim_df['Pulse_Sec'].min()
    last_pulse = stim_df['Pulse_Sec'].max()

    # Define boundaries based on pulses and data
    min_sec = min(sleep_df['Sec_Bin'].min(), first_pulse - 3600)
    max_sec = max(sleep_df['Sec_Bin'].max(), last_pulse + 3600)
    track_ids = sleep_df['TrackID'].unique()

    sleep_df['Is_Asleep'] = pd.to_numeric(sleep_df['Is_Asleep'], errors='coerce').fillna(0)

    # ==========================================================================
    # 1. CONTINUOUS TIMELINE PLOT
    # ==========================================================================
    print("Generating Continuous Timeline Plot...")
    bins = np.arange(min_sec, max_sec + CONFIG['BIN_SEC'], CONFIG['BIN_SEC'])
    
    sleep_df['Time_Bin'] = pd.cut(sleep_df['Sec_Bin'], bins=bins, labels=bins[:-1], right=False)
    
    bin_stats = sleep_df.groupby(['TrackID', 'Time_Bin'], observed=False).agg(
        Sleep_Seconds=('Is_Asleep', 'sum')
    ).reset_index()
    
    bin_stats['Sleep_Sec_per_Hour'] = bin_stats['Sleep_Seconds'] * (3600 / CONFIG['BIN_SEC'])

    timeline_agg = bin_stats.groupby('Time_Bin', observed=False)['Sleep_Sec_per_Hour'].agg(['mean', 'sem']).reset_index()
    timeline_agg['Relative_Hour'] = (timeline_agg['Time_Bin'].astype(float) - first_pulse) / 3600

    fig_time, ax_time = plt.subplots(figsize=(8, 8))
    ax_time.plot(timeline_agg['Relative_Hour'], timeline_agg['mean'], color='navy', linewidth=2, label='Mean Sleep (sec/hr)')
    ax_time.fill_between(timeline_agg['Relative_Hour'], 
                         timeline_agg['mean'] - timeline_agg['sem'], 
                         timeline_agg['mean'] + timeline_agg['sem'], 
                         color='navy', alpha=0.3, label='SEM')

    for p in stim_df['Pulse_Sec']:
        ax_time.axvline(x=(p - first_pulse) / 3600, color='red', linestyle='-', alpha=0.4, lw=1)

    ax_time.set_title("Colony Sleep Dynamics Across Timeline", fontsize=16)
    ax_time.set_xlabel("Time Relative to First Pulse (Hours)", fontsize=12)
    ax_time.set_ylabel("Sleep Time (Sec / Hour)", fontsize=12)
    ax_time.legend(loc='upper left')
    plt.tight_layout()
    fig_time.savefig(os.path.join(results_dir, "Sleep_Timeline_Continuous.png"), dpi=300)
    plt.close(fig_time)

    # ==========================================================================
    # 2. CALCULATE HOURLY BINS & EXTRACT FEATURES PER TRACK ID
    # ==========================================================================
    print("Extracting features per Track ID from Hourly Bins...")

    # Calculate an Hour Index relative to the first stimulation pulse (Hour 0 = 1st Stim Hour)
    sleep_df['Hour_Index'] = (sleep_df['Sec_Bin'] - first_pulse) // 3600
    
    # Calculate the total sleep time in seconds for EACH hour bin, for EACH Track ID
    hourly_sleep = sleep_df.groupby(['TrackID', 'Hour_Index'])['Is_Asleep'].sum().reset_index()
    hourly_sleep.rename(columns={'Is_Asleep': 'Hourly_Total_Sleep'}, inplace=True)
    
    # Identify the hour index where the last pulse occurred
    stim_end_hr = (last_pulse - first_pulse) // 3600

    features = []
    for tid in track_ids:
        t_hourly = hourly_sleep[hourly_sleep['TrackID'] == tid]
        
        # Calculate the 7 Requested Means of the Hourly Total Sleep Bins
        mean_whole = t_hourly['Hourly_Total_Sleep'].mean()
        mean_before = t_hourly[t_hourly['Hour_Index'] < 0]['Hourly_Total_Sleep'].mean()
        mean_during = t_hourly[(t_hourly['Hour_Index'] >= 0) & (t_hourly['Hour_Index'] <= stim_end_hr)]['Hourly_Total_Sleep'].mean()
        mean_after = t_hourly[t_hourly['Hour_Index'] > stim_end_hr]['Hourly_Total_Sleep'].mean()
        
        # Specific 1-hour bins (-1 is hour before stim, 0 is hour of 1st stim, stim_end_hr + 1 is hour after last stim)
        b1h = t_hourly[t_hourly['Hour_Index'] == -1]['Hourly_Total_Sleep'].mean()
        d1h = t_hourly[t_hourly['Hour_Index'] == 0]['Hourly_Total_Sleep'].mean()
        a1h = t_hourly[t_hourly['Hour_Index'] == stim_end_hr + 1]['Hourly_Total_Sleep'].mean()
        
        # Append features (filling NaNs with 0 if an ant has completely missing bins for a phase)
        features.append({
            'TrackID': tid,
            'Mean_Whole_Sleep': mean_whole if pd.notna(mean_whole) else 0,
            'Mean_Before_Sleep': mean_before if pd.notna(mean_before) else 0,
            'Mean_During_Sleep': mean_during if pd.notna(mean_during) else 0,
            'Mean_After_Sleep': mean_after if pd.notna(mean_after) else 0,
            'Mean_Before_1h_Sleep': b1h if pd.notna(b1h) else 0,
            'Mean_During_1h_Sleep': d1h if pd.notna(d1h) else 0,
            'Mean_After_1h_Sleep': a1h if pd.notna(a1h) else 0
        })
        
    feat_df = pd.DataFrame(features)
    feat_df.to_csv(os.path.join(results_dir, "Sleep_Clustering_Features_Per_Track.csv"), index=False)

    summary_stats = feat_df.drop(columns='TrackID').agg(['mean', 'sem']).T.reset_index()
    summary_stats.columns = ['Feature', 'Mean', 'SEM']
    summary_stats.to_csv(os.path.join(results_dir, "Sleep_Clustering_Features_Summary.csv"), index=False)

    # ==========================================================================
    # 2.5 GENERAL COLONY 1-HOUR SLEEP PHASES BAR PLOT (NO CLUSTERING)
    # ==========================================================================
    print("Generating General Colony 1-Hour Phase Bar Plot...")
    
    colony_1h_labels = ['Before (1h)', 'During (1h)', 'After (1h)']
    
    # If the user-provided summary CSV exists, use it so the math identically matches their records
    if summary_df is not None:
        colony_1h_melt = summary_df[summary_df['Phase'].isin(['Before_1h', 'During_1h', 'After_1h'])].copy()
        colony_1h_melt['Phase'] = colony_1h_melt['Phase'].map({
            'Before_1h': 'Before (1h)', 
            'During_1h': 'During (1h)', 
            'After_1h': 'After (1h)'
        })
        y_col = 'Sleep_Sec_per_Hour'
    else:
        colony_1h_cols = ['Mean_Before_1h_Sleep', 'Mean_During_1h_Sleep', 'Mean_After_1h_Sleep']
        colony_1h_melt = feat_df.melt(
            id_vars=['TrackID'],
            value_vars=colony_1h_cols,
            var_name='Phase',
            value_name='Sleep_sec_hr'
        )
        colony_1h_melt['Phase'] = colony_1h_melt['Phase'].map(dict(zip(colony_1h_cols, colony_1h_labels)))
        y_col = 'Sleep_sec_hr'
    
    fig_bar, ax_bar = plt.subplots(figsize=(8, 6))
    sns.barplot(
        data=colony_1h_melt, 
        x='Phase', 
        y=y_col, 
        ax=ax_bar, 
        order=colony_1h_labels,
        palette=['#3F5182', '#2A827E', '#6CBE6C'], 
        capsize=0.1, 
        errorbar=('ci', 68) # 68% CI acts like Standard Error (prevents massive negative error bars!)
    )
    
    ax_bar.set_title("Sleep Time Shift by 1-Hour Phase", fontsize=15)
    ax_bar.set_xlabel("Experimental Phase", fontsize=12)
    ax_bar.set_ylabel("Sleep Time (Sec / Hour)", fontsize=12)
    plt.tight_layout()
    fig_bar.savefig(os.path.join(results_dir, "General_Colony_1Hour_Phase_Bars.png"), dpi=300)
    plt.close(fig_bar)

    # ==========================================================================
    # 3. Z-SCORE, DBSCAN, & UMAP CLUSTERING
    # ==========================================================================
    print("Performing Clustering Analysis...")
    
    all_7_features = [
        'Mean_Whole_Sleep', 
        'Mean_Before_Sleep', 'Mean_During_Sleep', 'Mean_After_Sleep',
        'Mean_Before_1h_Sleep', 'Mean_During_1h_Sleep', 'Mean_After_1h_Sleep'
    ]
    
    # -------------------------------------------------------------------------
    # Set 1: Run individual clustering for EACH of the 7 features
    # -------------------------------------------------------------------------
    for feature in all_7_features:
        perform_clustering(
            feat_df, 
            [feature], 
            f"Individual_{feature}", 
            results_dir,
            summary_df
        )
    
    # -------------------------------------------------------------------------
    # Set 2: Global Phases Multi-Feature (2D & 3D UMAP)
    # -------------------------------------------------------------------------
    perform_clustering(
        feat_df, 
        ['Mean_Before_Sleep', 'Mean_During_Sleep', 'Mean_After_Sleep'], 
        "Global_Phases_Sleep", 
        results_dir,
        summary_df
    )
    
    # -------------------------------------------------------------------------
    # Set 3: 1-Hour Phases Multi-Feature (2D & 3D UMAP)
    # -------------------------------------------------------------------------
    perform_clustering(
        feat_df, 
        ['Mean_Before_1h_Sleep', 'Mean_During_1h_Sleep', 'Mean_After_1h_Sleep'], 
        "1Hour_Phases_Sleep", 
        results_dir,
        summary_df
    )
    
    # -------------------------------------------------------------------------
    # Set 4: All 7 Extracted Features Simultaneously
    # -------------------------------------------------------------------------
    perform_clustering(
        feat_df, 
        all_7_features, 
        "All_7_Features_Sleep", 
        results_dir,
        summary_df
    )

    print(f"Success! All clustering tasks complete. Check output directory: {results_dir}")

if __name__ == "__main__":
    main()