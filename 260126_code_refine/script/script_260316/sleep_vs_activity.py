import sys, os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Try importing Plotly for the Sankey/Alluvial Diagram
try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    print("WARNING: 'plotly' is not installed. Sankey flow diagram will be skipped.")
    print("Please run: pip install plotly")
    PLOTLY_AVAILABLE = False

# ==============================================================================
# CONFIGURATION & PATHS (HARDCODED)
# ==============================================================================
ACT_CSV = "/home/juliet/JULIET/260126_code_refine/results/pipeline_run_20260318_110348/activity_calculation/Clustered_5_Activity_1Hour_Before.csv"
SLEEP_CSV = "/home/juliet/JULIET/260126_code_refine/results/pipeline_run_20260318_110348/sleep_analysis/sleep_analysis_results/Clustered_Global_Phases_Sleep.csv"
OUT_DIR = "/home/juliet/JULIET/260126_code_refine/results/pipeline_run_20260318_110348/cluster_comparison_results"

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sns.set_theme(style="white")

    print("Loading data...")
    # Load Activity Data
    try:
        df_act = pd.read_csv(ACT_CSV)
        if 'Cluster' in df_act.columns:
            act_col = 'Cluster'
        elif 'ClusterID' in df_act.columns:
            act_col = 'ClusterID'
        else:
            raise ValueError("Could not find a 'Cluster' or 'ClusterID' column in Activity CSV.")
            
        df_act = df_act[['TrackID', act_col]].copy()
        df_act.rename(columns={act_col: 'Act_ClusterID'}, inplace=True)
    except Exception as e:
        print(f"Error loading Activity CSV: {e}")
        return

    # Load Sleep Data
    try:
        df_sleep = pd.read_csv(SLEEP_CSV)
        if 'ClusterID' in df_sleep.columns:
            sleep_col = 'ClusterID'
        elif 'Cluster' in df_sleep.columns:
            sleep_col = 'Cluster'
        else:
            raise ValueError("Could not find a 'ClusterID' or 'Cluster' column in Sleep CSV.")
            
        df_sleep = df_sleep[['TrackID', sleep_col]].copy()
        df_sleep.rename(columns={sleep_col: 'Sleep_ClusterID'}, inplace=True)
    except Exception as e:
        print(f"Error loading Sleep CSV: {e}")
        return

    # Merge on TrackID to find the shared ants
    df_merged = pd.merge(df_act, df_sleep, on='TrackID', how='inner')
    shared_count = len(df_merged)
    print(f"Found {shared_count} shared TrackIDs between both analyses.")

    if shared_count == 0:
        print("Error: No overlapping TrackIDs found between the two files. Cannot compare.")
        return

    # Create readable labels (Keeping the Noise -1 cluster)
    df_merged['Activity_Cluster'] = df_merged['Act_ClusterID'].apply(
        lambda x: "Act Noise (-1)" if x == -1 else f"Act Cluster {x}"
    )
    df_merged['Sleep_Cluster'] = df_merged['Sleep_ClusterID'].apply(
        lambda x: "Sleep Noise (-1)" if x == -1 else f"Sleep Cluster {x}"
    )

    # Sort the dataframes so plots render in a logical order
    df_merged = df_merged.sort_values(by=['Act_ClusterID', 'Sleep_ClusterID'])

    # =========================================================================
    # 1. HEATMAP: Absolute Counts (Confusion Matrix)
    # =========================================================================
    print("Generating Overlap Count Heatmap...")
    crosstab_counts = pd.crosstab(df_merged['Activity_Cluster'], df_merged['Sleep_Cluster'])
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(crosstab_counts, annot=True, fmt='d', cmap='Blues', linewidths=1, linecolor='white')
    plt.title(f"Cluster Overlap: Absolute Counts\n(Total Shared Ants: {shared_count})", fontsize=15, pad=20)
    plt.xlabel("Sleep Clusters", fontsize=12, labelpad=10)
    plt.ylabel("Activity Clusters", fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Cluster_Overlap_Counts.png"), dpi=300)
    plt.close()

    # =========================================================================
    # 2. HEATMAP: Row Percentages (Probability)
    # =========================================================================
    print("Generating Overlap Percentage Heatmap...")
    # normalize='index' calculates percentage across rows (Activity clusters)
    crosstab_pct = pd.crosstab(df_merged['Activity_Cluster'], df_merged['Sleep_Cluster'], normalize='index') * 100
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(crosstab_pct, annot=True, fmt='.1f', cmap='viridis', linewidths=1, linecolor='white', vmin=0, vmax=100)
    plt.title("Cluster Overlap: Row Percentages (%)\n(How Activity Clusters break down into Sleep Clusters)", fontsize=15, pad=20)
    plt.xlabel("Sleep Clusters", fontsize=12, labelpad=10)
    plt.ylabel("Activity Clusters", fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Cluster_Overlap_Percentages.png"), dpi=300)
    plt.close()

    # =========================================================================
    # 3. STACKED BAR CHART: Composition
    # =========================================================================
    print("Generating Stacked Composition Bar Chart...")
    sns.set_theme(style="whitegrid")
    
    # Use the percentage crosstab to make a 100% stacked bar chart
    ax = crosstab_pct.plot(kind='bar', stacked=True, figsize=(10, 7), colormap='tab20')
    
    plt.title("Sleep Cluster Composition per Activity Cluster", fontsize=15, pad=15)
    plt.xlabel("Activity Clusters", fontsize=12)
    plt.ylabel("Percentage of Ants (%)", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title="Sleep Clusters", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Move x-axis slightly to make room for labels
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Cluster_Composition_Bar.png"), dpi=300)
    plt.close()

    # =========================================================================
    # 4. SANKEY DIAGRAM (ALLUVIAL FLOW PLOT)
    # =========================================================================
    if PLOTLY_AVAILABLE:
        print("Generating Sankey Flow Diagram...")
        # Get counts of all transitions from Activity to Sleep
        flow_counts = df_merged.groupby(['Activity_Cluster', 'Sleep_Cluster']).size().reset_index(name='Count')
        flow_counts = flow_counts[flow_counts['Count'] > 0]
        
        # Create a unique list of nodes for both sides
        act_nodes = list(flow_counts['Activity_Cluster'].unique())
        sleep_nodes = list(flow_counts['Sleep_Cluster'].unique())
        all_nodes = act_nodes + sleep_nodes
        
        # Map nodes to integer indices for Plotly
        node_indices = {node: i for i, node in enumerate(all_nodes)}
        
        source_indices = flow_counts['Activity_Cluster'].map(node_indices).tolist()
        target_indices = flow_counts['Sleep_Cluster'].map(node_indices).tolist()
        values = flow_counts['Count'].tolist()
        
        # Set node colors (blue-ish for activity, green-ish for sleep)
        node_colors = ['#1f77b4' if node in act_nodes else '#2ca02c' for node in all_nodes]
        
        fig = go.Figure(data=[go.Sankey(
            node = dict(
              pad = 20,
              thickness = 25,
              line = dict(color = "black", width = 0.5),
              label = all_nodes,
              color = node_colors
            ),
            link = dict(
              source = source_indices,
              target = target_indices,
              value = values,
              color = "rgba(180, 180, 180, 0.4)" # Light grey links
            )
        )])

        fig.update_layout(
            title_text="Flow from Activity Clusters to Sleep Clusters", 
            font_size=12,
            width=900,
            height=600
        )
        
        # Save as Interactive HTML (Always works)
        html_path = os.path.join(OUT_DIR, "Cluster_Flow_Sankey.html")
        fig.write_html(html_path)
        print(f" -> Interactive Sankey saved to {html_path}")
        
        # Try to save as static PNG (Requires 'kaleido' package)
        try:
            png_path = os.path.join(OUT_DIR, "Cluster_Flow_Sankey.png")
            fig.write_image(png_path, scale=2)
            print(f" -> Static Sankey saved to {png_path}")
        except Exception as e:
            print(" -> NOTE: Could not save Sankey as PNG. To save static images, please install 'kaleido' (pip install -U kaleido).")

    # =========================================================================
    # 5. STATISTICAL METRICS (ARI & NMI)
    # =========================================================================
    print("Calculating Similarity Metrics...")
    
    ari = adjusted_rand_score(df_merged['Act_ClusterID'], df_merged['Sleep_ClusterID'])
    nmi = normalized_mutual_info_score(df_merged['Act_ClusterID'], df_merged['Sleep_ClusterID'])
    
    # Save metrics to text file
    metrics_path = os.path.join(OUT_DIR, "Cluster_Similarity_Metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("=== CLUSTER OVERLAP SIMILARITY METRICS ===\n")
        f.write(f"Total Shared Track IDs: {shared_count}\n\n")
        
        f.write("1. Adjusted Rand Index (ARI): {:.4f}\n".format(ari))
        f.write("   - Interpretation: Range is [-1, 1]. \n")
        f.write("   - 1.0 indicates perfect agreement between the two clustering methods.\n")
        f.write("   - 0.0 indicates completely random/independent assignments.\n\n")
        
        f.write("2. Normalized Mutual Information (NMI): {:.4f}\n".format(nmi))
        f.write("   - Interpretation: Range is [0, 1]. \n")
        f.write("   - 1.0 indicates perfect correlation/information overlap.\n")
        f.write("   - 0.0 indicates no mutual information between the clusters.\n")
        
    print(f"Metrics saved to {metrics_path}")
    print(f"Done! Check the '{OUT_DIR}' folder for the visual comparisons.")

if __name__ == "__main__":
    main()