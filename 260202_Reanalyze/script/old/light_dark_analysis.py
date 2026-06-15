import pandas as pd
import numpy as np
import matplotlib
# Set backend to Agg to run on headless CPU servers without display errors
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
import re
from datetime import datetime
import concurrent.futures
from functools import partial

# Machine Learning Imports
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import umap

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

CLUSTER_LOG_PATH = "result/results/results_full/before_cluster_log.csv"
STIM_START = pd.Timestamp("2024-01-17 16:00:00")
STIM_END = pd.Timestamp("2024-01-17 20:00:00")
CONDITION_ORDER = ["Before_Light", "Before_Dark", "After_Light", "After_Dark"]

MASTER_FILE = "result/results/results_full/Master_Feature_Data_Combined_w_Cluster.csv"
ACTIVITY_OUTPUT_DIR = "result/results/heatmap_activity"
CLUSTERING_OUTPUT_DIR = "result/results/clustering"
START_PLOT_TIME = pd.Timestamp("2024-01-16 14:00:00")
FEATURES_TO_PLOT = [
    'dist_mean', 'dist_travelled', 'Entropy_Inner', 'Entropy_Outer',
    'Median_Speed', 'Total_Move_Time', 'visit_count', 'Predictability_Inner', 
    'Predictability_Outer', 'ratio', 'pct_time_food', 'pct_time_water', 'pct_out_nest'
]

RAW_DATA_DIRS = [
    "data/combined_data_14_19_aruco/",
    "data/combined_data_12_17_aruco/"
]
SPATIAL_OUTPUT_DIR = "result/results/spatial_dist"
TARGET_ANT_IDS = [5]
X_STEP = 400
Y_STEP = 250
TARGET_CAMERAS = ["cam14", "cam19", "cam12", "cam17"]
CAMERA_Y_OFFSETS = {
    "cam14": 0, "cam12": 0, "cam19": 3500, "cam17": 3500     
}
TS_REGEX = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

NUM_CORES = os.cpu_count() or 4

# =============================================================================
# 2. SHARED HELPER FUNCTIONS & ENVIRONMENT SETUP
# =============================================================================

def assign_condition(ts):
    if pd.isna(ts):
        return None
    if ts < STIM_START:
        period = "Before"
    elif STIM_START <= ts < STIM_END:
        return "Stimulation"
    else:
        period = "After"
        
    if 8 <= ts.hour < 20:
        phase = "Light"
    else:
        phase = "Dark"
        
    return f"{period}_{phase}"

def parse_time_from_filename(filename):
    if pd.isna(filename):
        return None
    match = TS_REGEX.search(str(filename))
    if match:
        return pd.to_datetime(match.group(1), format='%Y-%m-%d-%H-%M-%S')
    return None

# =============================================================================
# 3. WORKER FUNCTIONS FOR PARALLEL PROCESSING
# =============================================================================

def plot_single_activity_feature(feature, df_filtered, id_to_cluster):
    if feature not in df_filtered.columns:
        return f"Skipped {feature} - not in columns"

    pivot_df = df_filtered.pivot_table(index='TrackID', columns='Condition', values=feature, aggfunc='mean')
    if pivot_df.empty:
        return f"Skipped {feature} - pivot empty"

    cols_present = [c for c in CONDITION_ORDER if c in pivot_df.columns]
    pivot_df = pivot_df[cols_present]

    row_sorter = pd.DataFrame(index=pivot_df.index)
    row_sorter['Cluster'] = row_sorter.index.map(id_to_cluster)
    row_sorter = row_sorter.sort_values(by=['Cluster', 'TrackID'])
    pivot_df = pivot_df.reindex(row_sorter.index)

    y_labels = [f"ID {i} (C{id_to_cluster.get(i, '?')})" for i in pivot_df.index]

    plt.figure(figsize=(10, 12))
    sns.heatmap(pivot_df, yticklabels=y_labels, cmap="viridis", robust=True, annot=True, fmt=".2f", cbar_kws={'label': feature})
    plt.title(f"Average {feature} by Phase\n(Rows sorted by Cluster ID)", fontsize=16)
    plt.xlabel("Sampling Phase", fontsize=14)
    plt.ylabel("Ant Track ID (Cluster)", fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    clusters_ordered = row_sorter['Cluster'].values
    change_indices = np.where(clusters_ordered[:-1] != clusters_ordered[1:])[0] + 1
    for idx in change_indices:
        plt.axhline(idx, color='white', linewidth=2, linestyle='--')

    plt.tight_layout()
    plt.savefig(os.path.join(ACTIVITY_OUTPUT_DIR, f"heatmap_phase_{feature}.png"), dpi=300)
    plt.close()
    return f"Completed {feature}"

def plot_activity_grid_page(chunk_info, df_filtered, id_to_cluster):
    page_num, chunk = chunk_info
    rows, cols = 2, 3
    fig, axes = plt.subplots(rows, cols, figsize=(24, 16))
    axes = axes.flatten()
    
    for ax_idx, feature in enumerate(chunk):
        ax = axes[ax_idx]
        if feature not in df_filtered.columns:
            ax.axis('off')
            continue

        pivot_df = df_filtered.pivot_table(index='TrackID', columns='Condition', values=feature, aggfunc='mean')
        if pivot_df.empty:
            ax.axis('off')
            continue
            
        cols_present = [c for c in CONDITION_ORDER if c in pivot_df.columns]
        pivot_df = pivot_df[cols_present]

        row_sorter = pd.DataFrame(index=pivot_df.index)
        row_sorter['Cluster'] = row_sorter.index.map(id_to_cluster)
        row_sorter = row_sorter.sort_values(by=['Cluster', 'TrackID'])
        pivot_df = pivot_df.reindex(row_sorter.index)
        
        y_labels = [f"ID {i} (C{id_to_cluster.get(i, '?')})" for i in pivot_df.index]
        
        sns.heatmap(pivot_df, yticklabels=y_labels, cmap="viridis", robust=True, annot=True, fmt=".1f", cbar_kws={'label': feature, 'shrink': 0.8}, ax=ax)
        ax.set_title(feature, fontsize=14, fontweight='bold')
        ax.set_ylabel("ID (Cluster)", fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis='x', rotation=45)
        ax.tick_params(axis='y', labelsize=8)

        clusters_ordered = row_sorter['Cluster'].values
        change_indices = np.where(clusters_ordered[:-1] != clusters_ordered[1:])[0] + 1
        for idx in change_indices:
            ax.axhline(idx, color='white', linewidth=1, linestyle='--')
    
    for k in range(len(chunk), len(axes)):
        axes[k].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(ACTIVITY_OUTPUT_DIR, f"heatmap_phase_summary_page_{page_num}.png"), dpi=300)
    plt.close(fig)
    return f"Completed Grid Page {page_num}"

def process_single_spatial_file(file, interested_ids):
    file_dt = parse_time_from_filename(os.path.basename(file))
    condition = assign_condition(file_dt)
    
    if condition == "Stimulation" or condition is None:
        return None
        
    try:
        temp_df = pd.read_csv(file)
    except:
        return None
    
    temp_df.columns = [c.lower() for c in temp_df.columns]
    
    if 'camera' in temp_df.columns:
        temp_df['camera'] = temp_df['camera'].astype(str).str.lower()
        temp_df = temp_df[temp_df['camera'].isin(TARGET_CAMERAS)]
    else:
        temp_df['camera'] = 'cam12' if "12_17" in file else 'cam14'
            
    if 'trackid' in temp_df.columns:
        temp_df = temp_df[temp_df['trackid'].isin(interested_ids)].copy()
        if not temp_df.empty:
            if 'frame' in temp_df.columns:
                coords = temp_df.groupby(['frame', 'trackid', 'camera'])[['x', 'y']].mean().reset_index()
            else:
                coords = temp_df[['trackid', 'camera', 'x', 'y']].copy()
            
            coords['x'] = pd.to_numeric(coords['x'], errors='coerce')
            coords['y'] = pd.to_numeric(coords['y'], errors='coerce')
            coords = coords.dropna(subset=['x', 'y'])
            
            if not coords.empty:
                coords['y_offset'] = coords['camera'].map(CAMERA_Y_OFFSETS).fillna(0)
                coords['y'] = coords['y'] + coords['y_offset']
                coords['Condition'] = condition
                return coords[['trackid', 'x', 'y', 'Condition']]
    return None

def plot_single_ant_spatial(ant_id, spatial_prob, full_x_range, full_y_range, id_to_cluster):
    ant_data = spatial_prob[spatial_prob['TrackID'] == ant_id]
    if ant_data.empty: 
        return f"Skipped Ant {ant_id} - no data"
        
    fig, axes = plt.subplots(1, 4, figsize=(22, 5), sharex=True, sharey=True)
    vmax = ant_data['Probability'].max()
    im = None

    for ax, cond in zip(axes, CONDITION_ORDER):
        cond_data = ant_data[ant_data['Condition'] == cond]
        if cond_data.empty:
            ax.set_title(f"{cond}\n(No Data)", fontsize=14); ax.axis('off'); continue

        mat = cond_data.pivot(index='BinY', columns='BinX', values='Probability').reindex(index=full_y_range, columns=full_x_range).fillna(0.0).sort_index(ascending=False)
        im = sns.heatmap(mat, cmap='rainbow', annot=False, vmin=0, vmax=vmax, cbar=False, ax=ax)
        ax.set_title(cond, fontsize=14, fontweight='bold')
        ax.set_xlabel("X Bins", fontsize=12)
        if cond == "Before_Light": ax.set_ylabel("Y Bins", fontsize=12)

    if im is not None:
        fig.subplots_adjust(right=0.9)
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        fig.colorbar(im.get_children()[0], cax=cbar_ax, label='Probability')

    plt.suptitle(f"Spatial Distribution: Ant {ant_id}", fontsize=16, y=1.05)
    plt.savefig(os.path.join(SPATIAL_OUTPUT_DIR, f"ant_{ant_id}_spatial_heatmap.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    return f"Completed Spatial Plot for Ant {ant_id}"

# =============================================================================
# 4. Z-SCORE, DBSCAN & UMAP CLUSTERING LOGIC 
# =============================================================================

def run_clustering_and_zscore(df_filtered, id_to_cluster):
    print("\n" + "="*50)
    print("STARTING Z-SCORE, DBSCAN & UMAP CLUSTERING ANALYSIS")
    print("="*50)
    
    os.makedirs(CLUSTERING_OUTPUT_DIR, exist_ok=True)
    
    for cond in CONDITION_ORDER:
        cond_df = df_filtered[df_filtered['Condition'] == cond]
        if cond_df.empty:
            continue
            
        pivot = cond_df.groupby('TrackID')[FEATURES_TO_PLOT].mean().dropna()
        if pivot.empty or len(pivot) < 3:
            print(f"  -> Not enough data for {cond} clustering. Skipping.")
            continue
            
        pivot['Original_Cluster'] = pivot.index.map(id_to_cluster)
        
        # 1. Z-Score Normalization
        feature_data = pivot[FEATURES_TO_PLOT]
        scaler = StandardScaler()
        z_scaled = scaler.fit_transform(feature_data)
        
        z_scaled_df = pd.DataFrame(z_scaled, index=pivot.index, columns=FEATURES_TO_PLOT)
        z_scaled_df['Original_Cluster'] = pivot['Original_Cluster']
        
        z_scaled_df = z_scaled_df.sort_values(by='Original_Cluster')
        heatmap_data = z_scaled_df.drop(columns=['Original_Cluster'])
        
        plt.figure(figsize=(14, 10))
        sns.heatmap(heatmap_data, cmap="coolwarm", center=0, annot=False, cbar_kws={'label': 'Z-Score'})
        plt.title(f"Standardized Activity Features (Z-Scores) - {cond}\n(Sorted by predefined Cluster)", fontsize=16)
        plt.xlabel("Features", fontsize=14)
        plt.ylabel("Ant Track ID", fontsize=14)
        plt.xticks(rotation=45, ha='right')
        
        clusters_ordered = z_scaled_df['Original_Cluster'].values
        change_indices = np.where(clusters_ordered[:-1] != clusters_ordered[1:])[0] + 1
        for idx in change_indices:
            plt.axhline(idx, color='black', linewidth=1.5, linestyle='--')
            
        plt.tight_layout()
        plt.savefig(os.path.join(CLUSTERING_OUTPUT_DIR, f"zscore_heatmap_{cond}.png"), dpi=300)
        plt.close()
        
        # 2. DBSCAN Application
        print(f"  -> Running DBSCAN and UMAP for {cond}...")
        dbscan = DBSCAN(eps=1.5, min_samples=3)
        db_labels = dbscan.fit_predict(z_scaled)
        z_scaled_df['DBSCAN_Cluster'] = db_labels
        
        # 3. UMAP Dimensionality Reduction
        n_neighbors = min(15, len(z_scaled) - 1)
        if n_neighbors < 2:
            n_neighbors = 2 
            
        reducer = umap.UMAP(n_neighbors=n_neighbors, n_components=2, random_state=42)
        umap_coords = reducer.fit_transform(z_scaled)
        
        z_scaled_df['UMAP1'] = umap_coords[:, 0]
        z_scaled_df['UMAP2'] = umap_coords[:, 1]
        
        z_scaled_df.to_csv(os.path.join(CLUSTERING_OUTPUT_DIR, f"zscore_dbscan_umap_{cond}.csv"))
        
        # 4. Plot UMAP colored by DBSCAN Clusters
        plt.figure(figsize=(10, 8))
        unique_labels = set(db_labels)
        palette = sns.color_palette("tab10", n_colors=len(unique_labels))
        color_dict = {label: palette[i] for i, label in enumerate(unique_labels) if label != -1}
        
        if -1 in unique_labels:
            color_dict[-1] = (0.5, 0.5, 0.5) 
            
        sns.scatterplot(
            x=umap_coords[:, 0], 
            y=umap_coords[:, 1], 
            hue=db_labels, 
            palette=color_dict,
            legend='full',
            s=100,
            alpha=0.8
        )
        
        for i, txt in enumerate(pivot.index):
            plt.annotate(str(txt), (umap_coords[i, 0] + 0.05, umap_coords[i, 1] + 0.05), fontsize=8, alpha=0.7)
            
        plt.title(f"UMAP Projection (DBSCAN Clusters) - {cond}", fontsize=14)
        plt.xlabel("UMAP Dimension 1", fontsize=12)
        plt.ylabel("UMAP Dimension 2", fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(CLUSTERING_OUTPUT_DIR, f"umap_dbscan_{cond}.png"), dpi=300)
        plt.close()

        print(f"  -> Completed plotting for {cond}. Saved to {CLUSTERING_OUTPUT_DIR}")


# =============================================================================
# 5. MAIN EXECUTION PIPELINE
# =============================================================================
def main():
    os.makedirs(ACTIVITY_OUTPUT_DIR, exist_ok=True)
    os.makedirs(SPATIAL_OUTPUT_DIR, exist_ok=True)

    print(f"Server Initialized. utilizing {NUM_CORES} CPU cores for parallel processing.")
    
    print("\nLoading Cluster Log...")
    if not os.path.exists(CLUSTER_LOG_PATH):
        raise FileNotFoundError(f"Cluster log not found at: {CLUSTER_LOG_PATH}")

    df_cluster = pd.read_csv(CLUSTER_LOG_PATH)
    df_cluster['aruco_id'] = pd.to_numeric(df_cluster['aruco_id'], errors='coerce').astype(int)
    interested_ids = set(df_cluster['aruco_id'].unique())
    
    id_to_cluster = dict(zip(df_cluster['aruco_id'], df_cluster['cluster']))

    # -------------------------------------------------------------------------
    # PART A: ACTIVITY FEATURE ANALYSIS
    # -------------------------------------------------------------------------
    print("\n" + "="*50)
    print("STARTING ACTIVITY FEATURE ANALYSIS")
    print("="*50)
    
    if os.path.exists(MASTER_FILE):
        df_master = pd.read_csv(MASTER_FILE)
        df_master['TrackID'] = pd.to_numeric(df_master['TrackID'], errors='coerce')
        df_master = df_master.dropna(subset=['TrackID'])
        df_master['TrackID'] = df_master['TrackID'].astype(int)

        df_master['Timestamp'] = df_master['Filename'].apply(parse_time_from_filename)
        df_master['Condition'] = df_master['Timestamp'].apply(assign_condition)
        df_master = df_master.dropna(subset=['Timestamp'])
        
        df_master = df_master[(df_master['Timestamp'] >= START_PLOT_TIME) & (df_master['Condition'] != "Stimulation")]
        df_filtered = df_master[df_master['TrackID'].isin(interested_ids)].copy()

        if not df_filtered.empty:
            df_filtered['Cluster_Map'] = df_filtered['TrackID'].map(id_to_cluster)

            print(f"Parallelizing Individual Activity Heatmaps ({len(FEATURES_TO_PLOT)} tasks)...")
            plot_func = partial(plot_single_activity_feature, df_filtered=df_filtered, id_to_cluster=id_to_cluster)
            with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
                results = list(executor.map(plot_func, FEATURES_TO_PLOT))
            for res in results: print(f"  -> {res}")

            print("\nParallelizing 2x3 Subplot Grids...")
            grid_features = FEATURES_TO_PLOT[:12]
            plots_per_fig = 6
            chunks = [(i // plots_per_fig + 1, grid_features[i : i + plots_per_fig]) for i in range(0, len(grid_features), plots_per_fig)]
            
            grid_func = partial(plot_activity_grid_page, df_filtered=df_filtered, id_to_cluster=id_to_cluster)
            with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
                results = list(executor.map(grid_func, chunks))
            for res in results: print(f"  -> {res}")
            
            run_clustering_and_zscore(df_filtered, id_to_cluster)
            
        else:
            print("No matching TrackIDs found in Master file. Skipping Activity Plots & Clustering.")

    # -------------------------------------------------------------------------
    # PART B: SPATIAL DISTRIBUTION ANALYSIS
    # -------------------------------------------------------------------------
    print("\n" + "="*50)
    print("STARTING SPATIAL DISTRIBUTION ANALYSIS")
    print("="*50)

    all_files = []
    for data_dir in RAW_DATA_DIRS:
        all_files.extend(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))

    print(f"Found {len(all_files)} raw CSV files. Parallel parsing and filtering coordinates...")
    
    data_list = []
    parse_func = partial(process_single_spatial_file, interested_ids=interested_ids)
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
        for result_df in executor.map(parse_func, all_files):
            if result_df is not None:
                data_list.append(result_df)

    if data_list:
        df_raw = pd.concat(data_list, ignore_index=True)
        df_raw.rename(columns={'trackid': 'TrackID'}, inplace=True)
        df_raw['Cluster'] = df_raw['TrackID'].map(id_to_cluster)

        print(f"\nLoaded {len(df_raw)} frame-by-frame coordinate points. Calculating probabilities...")
        df_raw = df_raw.dropna(subset=['x', 'y'])
        df_raw['BinX'] = (df_raw['x'] // X_STEP).astype(int)
        df_raw['BinY'] = (df_raw['y'] // Y_STEP).astype(int)

        total_points = df_raw.groupby(['TrackID', 'Condition']).size().reset_index(name='TotalPoints')
        binned_counts = df_raw.groupby(['TrackID', 'Cluster', 'Condition', 'BinX', 'BinY']).size().reset_index(name='BinCount')
        spatial_prob = pd.merge(binned_counts, total_points, on=['TrackID', 'Condition'])
        spatial_prob['Probability'] = spatial_prob['BinCount'] / spatial_prob['TotalPoints']

        min_x, max_x = spatial_prob['BinX'].min(), spatial_prob['BinX'].max()
        min_y, max_y = spatial_prob['BinY'].min(), spatial_prob['BinY'].max()
        full_x_range = np.arange(min_x, max_x + 1)
        full_y_range = np.arange(min_y, max_y + 1)

        print("\nGenerating Aggregate Cluster Spatial Heatmaps (Sequential)...")
        cluster_binned = df_raw.groupby(['Cluster', 'Condition', 'BinX', 'BinY']).size().reset_index(name='BinCount')
        cluster_totals = df_raw.groupby(['Cluster', 'Condition']).size().reset_index(name='TotalPoints')
        cluster_prob = pd.merge(cluster_binned, cluster_totals, on=['Cluster', 'Condition'])
        cluster_prob['Probability'] = cluster_prob['BinCount'] / cluster_prob['TotalPoints']

        unique_clusters = sorted(cluster_prob['Cluster'].unique())
        num_clusters = len(unique_clusters)
        
        if num_clusters > 0:
            fig, axes = plt.subplots(num_clusters, 4, figsize=(22, 5 * num_clusters), sharex=True, sharey=True)
            if num_clusters == 1: axes = np.array([axes])
            global_im = None

            for row_idx, cluster_id in enumerate(unique_clusters):
                c_data = cluster_prob[cluster_prob['Cluster'] == cluster_id]
                vmax = c_data['Probability'].max() if not c_data.empty else 1.0

                for col_idx, cond in enumerate(CONDITION_ORDER):
                    ax = axes[row_idx, col_idx]
                    cond_data = c_data[c_data['Condition'] == cond]
                    if cond_data.empty:
                        ax.set_title(f"Cluster {cluster_id}\n{cond}\n(No Data)", fontsize=14); ax.axis('off'); continue

                    spatial_matrix = cond_data.pivot(index='BinY', columns='BinX', values='Probability').reindex(index=full_y_range, columns=full_x_range).fillna(0.0).sort_index(ascending=False)
                    im = sns.heatmap(spatial_matrix, cmap='rainbow', annot=False, vmin=0, vmax=vmax, cbar=False, ax=ax)
                    global_im = im 
                    
                    ax.set_title(f"Cluster {cluster_id} - {cond}", fontsize=14, fontweight='bold')
                    if row_idx == num_clusters - 1: ax.set_xlabel("X Bins", fontsize=12)
                    if col_idx == 0: ax.set_ylabel("Y Bins", fontsize=12)

            if global_im is not None:
                fig.subplots_adjust(right=0.9)
                cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
                fig.colorbar(global_im.get_children()[0], cax=cbar_ax, label='Overall Probability')

            fig.suptitle("Aggregate Spatial Distribution by Phase", fontsize=16, y=1.02)
            plt.savefig(os.path.join(SPATIAL_OUTPUT_DIR, "aggregate_cluster_spatial_heatmap.png"), dpi=300, bbox_inches='tight')
            plt.close(fig)

        print(f"\nParallelizing Individual Ant Spatial Plots ({len(TARGET_ANT_IDS)} tasks)...")
        targets_found = [ant for ant in TARGET_ANT_IDS if ant in interested_ids]
        
        spatial_plot_func = partial(plot_single_ant_spatial, spatial_prob=spatial_prob, full_x_range=full_x_range, full_y_range=full_y_range, id_to_cluster=id_to_cluster)
        with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
            results = list(executor.map(spatial_plot_func, targets_found))
        for res in results: print(f"  -> {res}")

    else:
        print("No valid spatial coordinates found. Skipping Spatial Plots.")

    print("\nAll pipeline tasks completed successfully.")

if __name__ == '__main__':
    main()