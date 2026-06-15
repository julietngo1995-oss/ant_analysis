import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster
from joblib import Parallel, delayed

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# Default parameters as requested
# Assuming CWD is 260202_Reanalyze and data is located at data/30min_segments/ relative to script execution context
base_dir    = r"data/30min_segments/"
output_dir  = os.path.join(base_dir, 'analyzed/')
out_fig_dir = os.path.join(output_dir, "figures", "Sleep_pattern")

# Resolve absolute paths for clarity in print statements
base_dir_abs = os.path.abspath(base_dir)
output_dir_abs = os.path.abspath(output_dir)
out_fig_dir_abs = os.path.abspath(out_fig_dir)

os.makedirs(out_fig_dir_abs, exist_ok=True)

print(f"Base Dir (Resolved):   {base_dir_abs}")
print(f"Output Dir (Resolved): {output_dir_abs}")
print(f"Figures (Resolved):    {out_fig_dir_abs}")

# -----------------------------------------------------------------------------
# 1. Load & Clean Data
# -----------------------------------------------------------------------------
print("\n--- Step 1: Loading Data ---")
file_path = os.path.join(output_dir, 'integrated_dataframe_legacy.csv')

if not os.path.exists(file_path):
    # Try resolving against the absolute path just in case
    file_path_abs = os.path.join(output_dir_abs, 'integrated_dataframe_legacy.csv')
    if not os.path.exists(file_path_abs):
        raise FileNotFoundError(f"File not found: {os.path.abspath(file_path)}")
    file_path = file_path_abs

integrated_df = pd.read_csv(file_path)

# Drop rows with NaN and rename 'animal' -> 'track_id'
df = integrated_df.dropna().rename(columns={'animal': 'track_id'})

# Convert timestamps
df['timestamp'] = pd.to_datetime(df['timestamp'], format='%Y-%m-%d-%H-%M-%S')

# -----------------------------------------------------------------------------
# 2. Time & Duration Calculation
# -----------------------------------------------------------------------------
print("--- Step 2: Calculating Absolute Time & Duration ---")
fps = 28.0

# Calculate absolute start time for every row
df['abs_start_time'] = df['timestamp'] + pd.to_timedelta(df['elapsed_time'], unit='s')

# Calculate duration of each row (tracklet)
df['duration_sec'] = (df['end_frame'] - df['start_frame']) / fps

# Calculate absolute end time
df['abs_end_time'] = df['abs_start_time'] + pd.to_timedelta(df['duration_sec'], unit='s')

# -----------------------------------------------------------------------------
# 3. Define Sleep State
# -----------------------------------------------------------------------------
print("--- Step 3: Defining Sleep State ---")
sleep_conditions = (
    (df['accumulated_distance'] < 0.1) &
    (df['avg_angle_A'] < 90) &
    (df['avg_angle_B'] < 90) &
    (df['avg_angle_C'] < 100) &
    (df['avg_angle_D'] < 100) &
    (df['avg_angular_velocity_A'] < 0.25) &
    (df['avg_angular_velocity_B'] < 0.25) &
    (df['avg_angular_velocity_C'] < 0.3) &
    (df['avg_angular_velocity_D'] < 0.3)
)

df['sleep'] = np.where(sleep_conditions, True, False)
print(f"Total sleep rows identified: {df['sleep'].sum()}")

# -----------------------------------------------------------------------------
# 4. Extract Experimental Phases (Baseline, SD, Recovery)
# -----------------------------------------------------------------------------
print("--- Step 4: Extracting Baseline, SD, and Recovery Phases ---")

phases = {
    "Baseline": ("2024-01-17 11:00:00", "2024-01-17 16:00:00"),
    "SD":       ("2024-01-17 16:00:00", "2024-01-17 20:00:00"),
    "Recovery": ("2024-01-18 01:00:00", "2024-01-18 05:00:00")
}

phase_data = []
unique_ants = df['aruco_id'].unique()

for phase_name, (start_str, end_str) in phases.items():
    start_ts = pd.Timestamp(start_str)
    end_ts   = pd.Timestamp(end_str)
    
    # Duration in hours for normalization
    phase_duration_hours = (end_ts - start_ts).total_seconds() / 3600.0
    
    # Filter data
    mask = (df['abs_start_time'] >= start_ts) & (df['abs_start_time'] < end_ts)
    df_phase = df.loc[mask]
    
    # Sum sleep duration (in seconds) for each ant
    sleep_sums = df_phase[df_phase['sleep'] == True].groupby('aruco_id')['duration_sec'].sum()
    
    # Reindex to ensure all ants are included (fill missing with 0)
    sleep_sums = sleep_sums.reindex(unique_ants, fill_value=0)
    
    # Normalize: Seconds per Hour
    sleep_per_hour = sleep_sums / phase_duration_hours
    
    # Store
    temp_df = sleep_per_hour.to_frame(name=phase_name)
    phase_data.append(temp_df)

# Combine: Rows=Ants, Cols=Phases
df_analysis = pd.concat(phase_data, axis=1)

# Drop ants with missing data (if any entire phase is NaN)
df_analysis = df_analysis.dropna()

print("Computed Sleep (sec/hour) for each phase:")
print(df_analysis.head())

# -----------------------------------------------------------------------------
# 5. Clustering & Sub-Clustering
# -----------------------------------------------------------------------------
print("--- Step 5: Clustering ---")

# Main Cluster (using profile across phases)
dist_matrix = pdist(df_analysis.values, metric='euclidean')
link_matrix = linkage(dist_matrix, method='ward')

CLUSTER_THRESHOLD = 200 # Adjust as needed
cluster_ids = fcluster(link_matrix, t=CLUSTER_THRESHOLD, criterion='distance')
df_analysis['cluster'] = cluster_ids

# Target Cluster Analysis
target_cluster = 3
cluster_counts = df_analysis['cluster'].value_counts()

if target_cluster not in cluster_counts:
    print(f"Cluster {target_cluster} not found. Clusters found: {cluster_counts.to_dict()}")
else:
    print(f"Processing Cluster {target_cluster} (n={cluster_counts[target_cluster]})...")
    
    # Isolate Cluster 3
    df_c3 = df_analysis[df_analysis['cluster'] == target_cluster].copy()
    
    # Sub-Clustering
    data_for_sub = df_c3[["Baseline", "SD", "Recovery"]]
    dist_c3 = pdist(data_for_sub.values, metric='euclidean')
    link_c3 = linkage(dist_c3, method='ward')
    
    sub_threshold = 80  # Adjust based on dendrogram if needed
    sub_ids = fcluster(link_c3, t=sub_threshold, criterion='distance')
    df_c3['sub_cluster'] = sub_ids
    
    sub_labels = sorted(df_c3['sub_cluster'].unique())
    print(f"Identified {len(sub_labels)} sub-clusters.")

    # -----------------------------------------------------------------------------
    # 6. Parallel Plotting Function
    # -----------------------------------------------------------------------------
    def process_and_plot_subcluster(sc, df_sub, target_clust, output_path_base):
        """
        Function to process and plot a single sub-cluster.
        Designed to be run in parallel.
        """
        try:
            conditions = ["Baseline", "SD", "Recovery"]
            pairs = [("Baseline", "SD"), ("SD", "Recovery"), ("Baseline", "Recovery")]
            
            annot_base   = 230
            annot_offset = 15
            y_annots     = [annot_base + annot_offset * i for i in range(len(pairs))]
            max_y_lim    = y_annots[-1] + annot_offset + 10
            inch         = 25.4
            bar_colors   = ["gray", "red", "blue"]

            # Get data
            df_sc = df_sub[df_sub['sub_cluster'] == sc][conditions]
            
            # Melt for seaborn
            df_long = df_sc.reset_index().melt(
                id_vars="aruco_id", 
                value_vars=conditions, 
                var_name="condition", 
                value_name="sleep"
            )

            # Plot
            # Create a new figure instance for thread safety
            fig, ax = plt.subplots(figsize=(70/inch, 70/inch))

            # a) Bars (Mean + SEM)
            means = df_sc.mean()
            sems  = df_sc.std(ddof=1) / np.sqrt(len(df_sc))
            ax.bar(conditions, means, yerr=sems, capsize=5, color=bar_colors, zorder=0)

            # b) Individual Lines
            for _, row in df_sc.iterrows():
                ax.plot([0, 1, 2], row.values, color="gray", alpha=0.6, linewidth=0.8, zorder=1)

            # c) Swarm Points
            sns.swarmplot(x="condition", y="sleep", data=df_long, order=conditions,
                          ax=ax, color="black", size=3, zorder=2)

            # d) Styling
            ax.set_ylim(0, max_y_lim)
            ax.set_title(f"Cluster {target_clust} -> Sub-cluster {sc}")
            ax.set_ylabel("Sleep (sec/hour)")
            ax.set_xlabel("Condition")

            # e) Stats (Paired t-test + FDR)
            pvals = [ttest_rel(df_sc[t1], df_sc[t2], nan_policy="omit")[1] for t1, t2 in pairs]
            _, p_corr, _, _ = multipletests(pvals, method="fdr_bh")

            for i, (t1, t2) in enumerate(pairs):
                x1 = conditions.index(t1)
                x2 = conditions.index(t2)
                y_line = y_annots[i]
                
                ax.hlines(y_line, x1, x2, color="black", linewidth=1, zorder=3)
                
                sig = "ns"
                if p_corr[i] < 0.001: sig = "***"
                elif p_corr[i] < 0.01: sig = "**"
                elif p_corr[i] < 0.05: sig = "*"
                
                ax.text((x1 + x2)/2, y_line, sig, ha="center", va="bottom", zorder=4)

            plt.tight_layout()
            
            # Save as PNG
            out_path = os.path.join(output_path_base, f"cluster{target_clust}_sub{sc}.png")
            plt.savefig(out_path, dpi=300, bbox_inches="tight")
            plt.close(fig) # Close explicitly to free memory in loop
            return f"Saved: {out_path}"
        except Exception as e:
            return f"Error processing sub-cluster {sc}: {e}"

    # -----------------------------------------------------------------------------
    # 7. Execute Parallel Processing
    # -----------------------------------------------------------------------------
    print(f"Starting parallel processing for {len(sub_labels)} sub-clusters...")
    
    # n_jobs=-1 uses all available CPU cores
    results = Parallel(n_jobs=-1)(
        delayed(process_and_plot_subcluster)(sc, df_c3, target_cluster, out_fig_dir_abs) 
        for sc in sub_labels
    )
    
    for res in results:
        print(res)