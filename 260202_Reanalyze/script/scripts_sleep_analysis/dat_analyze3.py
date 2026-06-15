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
base_dir    = r"data/30min_segments/"
output_dir  = os.path.join(base_dir, 'analyzed/')
out_fig_dir = os.path.join(output_dir, "figures", "Sleep_pattern")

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
    file_path_abs = os.path.join(output_dir_abs, 'integrated_dataframe_legacy.csv')
    if not os.path.exists(file_path_abs):
        raise FileNotFoundError(f"File not found: {os.path.abspath(file_path)}")
    file_path = file_path_abs

integrated_df = pd.read_csv(file_path)
df = integrated_df.dropna().rename(columns={'animal': 'track_id'})
df['timestamp'] = pd.to_datetime(df['timestamp'], format='%Y-%m-%d-%H-%M-%S')

# -----------------------------------------------------------------------------
# 2. Time & Duration Calculation
# -----------------------------------------------------------------------------
print("--- Step 2: Calculating Absolute Time & Duration ---")
fps = 28.0
df['abs_start_time'] = df['timestamp'] + pd.to_timedelta(df['elapsed_time'], unit='s')
df['duration_sec'] = (df['end_frame'] - df['start_frame']) / fps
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
    phase_duration_hours = (end_ts - start_ts).total_seconds() / 3600.0
    
    mask = (df['abs_start_time'] >= start_ts) & (df['abs_start_time'] < end_ts)
    df_phase = df.loc[mask]
    
    sleep_sums = df_phase[df_phase['sleep'] == True].groupby('aruco_id')['duration_sec'].sum()
    sleep_sums = sleep_sums.reindex(unique_ants, fill_value=0)
    sleep_per_hour = sleep_sums / phase_duration_hours
    
    temp_df = sleep_per_hour.to_frame(name=phase_name)
    phase_data.append(temp_df)

df_analysis = pd.concat(phase_data, axis=1)
df_analysis = df_analysis.dropna()
print("Computed Sleep (sec/hour) for each phase:")
print(df_analysis.head())

# -----------------------------------------------------------------------------
# 5. Clustering
# -----------------------------------------------------------------------------
print("--- Step 5: Clustering ---")
dist_matrix = pdist(df_analysis.values, metric='euclidean')
link_matrix = linkage(dist_matrix, method='ward')
CLUSTER_THRESHOLD = 200 
cluster_ids = fcluster(link_matrix, t=CLUSTER_THRESHOLD, criterion='distance')
df_analysis['cluster'] = cluster_ids

unique_clusters = sorted(df_analysis['cluster'].unique())
print(f"Found {len(unique_clusters)} main clusters: {unique_clusters}")

# -----------------------------------------------------------------------------
# 6. Plotting & Statistics Function
# -----------------------------------------------------------------------------
def process_plot_and_stats(df_plot, cluster_name, subcluster_name, filename, output_path_base):
    stats_records = []
    try:
        conditions = ["Baseline", "SD", "Recovery"]
        pairs = [("Baseline", "SD"), ("SD", "Recovery"), ("Baseline", "Recovery")]
        
        annot_base   = 230
        annot_offset = 15
        y_annots     = [annot_base + annot_offset * i for i in range(len(pairs))]
        max_y_lim    = y_annots[-1] + annot_offset + 10
        inch         = 25.4
        bar_colors   = ["gray", "red", "blue"]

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
        # Handle cases where pvals might contain NaNs
        clean_pvals = [p if not np.isnan(p) else 1.0 for p in pvals]
        _, p_corr, _, _ = multipletests(clean_pvals, method="fdr_bh")

        # Update records with corrected p-values
        for i, rec in enumerate(stats_records):
            rec["P_Value_FDR"] = p_corr[i]
            rec["Significance"] = "***" if p_corr[i] < 0.001 else "**" if p_corr[i] < 0.01 else "*" if p_corr[i] < 0.05 else "ns"

        # --- 2. Plotting ---
        df_long_plot = df_plot.reset_index().melt(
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
            
            # Use the significance calculated earlier
            sig_label = stats_records[i]["Significance"]
            ax.text((x1 + x2)/2, y_line, sig_label, ha="center", va="bottom", zorder=4)

        plt.tight_layout()
        out_path = os.path.join(output_path_base, filename)
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        
        return stats_records, f"Saved: {out_path}"

    except Exception as e:
        return [], f"Error processing {cluster_name}-{subcluster_name}: {e}"

# -----------------------------------------------------------------------------
# 7. Execution Loop
# -----------------------------------------------------------------------------
plot_tasks = []

for target_cluster in unique_clusters:
    # 1. Main Cluster Task
    df_current = df_analysis[df_analysis['cluster'] == target_cluster].copy()
    
    # Save CSV
    df_current.to_csv(os.path.join(output_dir, f"cluster{target_cluster}_full.csv"))
    
    plot_tasks.append({
        "df": df_current,
        "c_name": str(target_cluster),
        "sc_name": "Main",
        "filename": f"cluster{target_cluster}_main.png"
    })

    # 2. Sub-Cluster Tasks (if N >= 2)
    if len(df_current) >= 2:
        data_for_sub = df_current[["Baseline", "SD", "Recovery"]]
        dist_sub = pdist(data_for_sub.values, metric='euclidean')
        link_sub = linkage(dist_sub, method='ward')
        sub_ids = fcluster(link_sub, t=80, criterion='distance')
        df_current['sub_cluster'] = sub_ids
        
        df_current.to_csv(os.path.join(output_dir, f"cluster{target_cluster}_with_subclusters.csv"))
        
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

# Run Parallel
print(f"\nProcessing {len(plot_tasks)} plots and statistics...")
results = Parallel(n_jobs=-1)(
    delayed(process_plot_and_stats)(
        task["df"], task["c_name"], task["sc_name"], task["filename"], out_fig_dir_abs
    ) 
    for task in plot_tasks
)

# -----------------------------------------------------------------------------
# 8. Aggregate and Log Statistics
# -----------------------------------------------------------------------------
all_stats = []

for res_stats, res_msg in results:
    print(res_msg)
    if res_stats:
        all_stats.extend(res_stats)

# Convert to DataFrame
stats_df = pd.DataFrame(all_stats)

# Reorder columns for readability
cols = ["Cluster", "SubCluster", "Comparison", "T_Statistic", "P_Value_Raw", "P_Value_FDR", "Significance", "N_Samples", "Mean_1", "Mean_2"]
stats_df = stats_df[cols]

# Save to CSV
stats_out_path = os.path.join(output_dir, "statistics_summary.csv")
stats_df.to_csv(stats_out_path, index=False)

print("\n" + "="*80)
print("STATISTICAL SUMMARY (All p-values and statistics)")
print("="*80)
# Print full dataframe to console so user can see it in logs
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
print(stats_df)
print("="*80)
print(f"Statistics saved to: {stats_out_path}")
print("All processing complete.")