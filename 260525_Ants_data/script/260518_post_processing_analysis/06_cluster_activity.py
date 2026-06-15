"""
Step 6 - CLUSTERING + VISUALIZATIONS for the activity features.

Reads:
    <activity_dir>/Activity_bin*.csv     - fine-bin features for the activity heatmap
    <activity_dir>/Activity_per_hour.csv - per-hour features for clustering
    <activity_dir>/activity_metadata.json

Produces (in --out_dir):
    Activity_heatmap_per_track.png    Per-track activity heatmap at the configured
                                       bin width (1s default), TrackID x time.
    Activity_Timeline_per_hour.png    Population mean +/- SEM, one panel per feature.
    Cluster_Profile_ZScore.png        Z-score heatmap of cluster centroids.
    UMAP_3D_Clusters.png              UMAP embedding colored by DBSCAN cluster.
    ZScores_per_track.csv             Per-track z-scores for each feature.
    Clustered_per_track.csv           Track -> cluster assignments.

All plotting & loading run on multiple CPU cores via ProcessPoolExecutor / vectorized
pandas; clustering itself is in-memory (single-process).
"""
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

try:
    import umap
except ImportError:
    umap = None

FEATURES = ['Max_Speed_px_frame', 'Avg_Speed_px_frame', 'Total_Distance_px',
            'Predictability_Transitions', 'Spatial_Entropy', 'Contact_Time_Ratio']

# All numeric features to render as per-track heatmaps (one PNG each).
HEATMAP_METRICS = ['Max_Speed_px_frame', 'Avg_Speed_px_frame', 'Avg_Speed_px_sec',
                   'Total_Distance_px', 'Contact_Time_Ratio',
                   'Predictability_Transitions', 'Spatial_Entropy']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--activity_dir', required=True)
    p.add_argument('--out_dir',      required=True)
    p.add_argument('--umap_neighbors',    type=int,   default=15)
    p.add_argument('--dbscan_eps',        type=float, default=0.6)
    p.add_argument('--dbscan_min_samples',type=int,   default=4)
    p.add_argument('--heatmap_max_tracks',type=int,   default=200,
                   help='Cap rows in the per-track heatmap (top-N by total frames)')
    return p.parse_args()


def setup_mpl():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'axes.titleweight': 'bold',
        'axes.labelweight': 'bold',
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def plot_activity_heatmap(fine_csv, meta, out_dir, max_tracks):
    df = pd.read_csv(fine_csv)
    if df.empty:
        return

    # Rank rows once using the same top-N tracks (by total frames) for every metric
    # so that row indices are comparable across heatmaps.
    top = (df.groupby('TrackID')['N_Frames'].sum()
             .sort_values(ascending=False)
             .head(max_tracks).index.tolist())
    sub = df[df['TrackID'].isin(top)]
    bin_sec = meta.get('bin_sec', 1.0)

    metrics = [m for m in HEATMAP_METRICS if m in df.columns]
    if not metrics:
        return

    for metric in metrics:
        pivot = sub.pivot_table(index='TrackID', columns='Bin',
                                values=metric, aggfunc='mean')
        # Preserve track order across heatmaps (top-N by N_Frames)
        pivot = pivot.reindex(top).dropna(how='all').fillna(0.0)
        if pivot.empty:
            continue

        x_min_sec = float(pivot.columns.min()) * bin_sec
        x_max_sec = float(pivot.columns.max()) * bin_sec
        x_min_h, x_max_h = x_min_sec / 3600.0, x_max_sec / 3600.0

        # Clip colormap to robust range so a few outliers don't flatten the field.
        vals = pivot.values
        vmax = float(np.nanpercentile(vals[vals > 0], 99)) if (vals > 0).any() else None
        vmax = vmax if vmax and np.isfinite(vmax) and vmax > 0 else None

        fig, ax = plt.subplots(figsize=(16, max(4, len(pivot) * 0.05)))
        im = ax.imshow(vals, aspect='auto', cmap='viridis',
                       extent=[x_min_h, x_max_h, len(pivot), 0],
                       vmin=0, vmax=vmax)
        cb = plt.colorbar(im, ax=ax); cb.set_label(metric)
        ax.set_xlabel(f'Time (hours)   |   bin = {bin_sec}s')
        ax.set_ylabel(f'Track rank (top {len(pivot)} by N frames)')
        ax.set_title(f'Per-track activity heatmap - {metric}')
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f'Activity_heatmap_{metric}.png'))
        plt.close(fig)


def plot_timeline(hourly_df, out_dir):
    timeline = hourly_df.groupby('Hour')[FEATURES].agg(['mean', 'sem']).reset_index()
    fig, axes = plt.subplots(len(FEATURES), 1,
                             figsize=(12, 2.5 * len(FEATURES)), sharex=True)
    for ax, feat in zip(axes, FEATURES):
        m = timeline[(feat, 'mean')]; s = timeline[(feat, 'sem')]
        h = timeline['Hour']
        ax.plot(h, m, color='darkcyan', linewidth=2.0)
        ax.fill_between(h, m - s, m + s, color='darkcyan', alpha=0.3)
        ax.set_ylabel(feat, fontsize=9); ax.grid(alpha=0.3)
    axes[-1].set_xlabel('Hour')
    fig.suptitle('Colony Activity Dynamics (per hour, mean +/- SEM)', y=1.0)
    plt.tight_layout(); fig.savefig(os.path.join(out_dir, 'Activity_Timeline_per_hour.png'))
    plt.close(fig)


def do_clustering(hourly_df, out_dir, neighbors, eps, min_samples):
    track_feats = hourly_df.groupby('TrackID')[FEATURES].mean().reset_index().dropna()
    if len(track_feats) < min_samples:
        print(f'Skipping clustering: only {len(track_feats)} tracks.')
        return None
    if umap is None:
        print("Skipping clustering: 'umap-learn' is not installed.")
        return None

    scaler = StandardScaler()
    Z = scaler.fit_transform(track_feats[FEATURES])
    z_df = pd.DataFrame(Z, columns=FEATURES, index=track_feats['TrackID'].values)

    safe_n = max(2, min(neighbors, len(track_feats) - 1))
    embed = umap.UMAP(n_components=3, n_neighbors=safe_n,
                      min_dist=0.1, metric='euclidean',
                      random_state=42).fit_transform(Z)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(embed)

    track_feats['Cluster'] = labels
    z_df['Cluster'] = labels

    # Z-score cluster profile heatmap
    profile = z_df.groupby('Cluster')[FEATURES].mean()
    fig, ax = plt.subplots(figsize=(10, max(3, 0.5 * len(profile))))
    sns.heatmap(profile, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
    ax.set_title('Cluster z-score profile (DBSCAN; -1 = noise)')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'Cluster_Profile_ZScore.png')); plt.close(fig)

    # 3D UMAP scatter
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    noise = labels == -1; signal = ~noise
    if noise.any():
        ax.scatter(embed[noise, 0], embed[noise, 1], embed[noise, 2],
                   c='gray', marker='x', alpha=0.35, label='Noise')
    if signal.any():
        sc = ax.scatter(embed[signal, 0], embed[signal, 1], embed[signal, 2],
                        c=labels[signal], cmap='Spectral',
                        alpha=0.9, s=42, edgecolor='k')
        plt.colorbar(sc, label='Cluster')
    ax.set_xlabel('UMAP1'); ax.set_ylabel('UMAP2'); ax.set_zlabel('UMAP3')
    ax.set_title('UMAP 3D embedding (tracks colored by DBSCAN cluster)')
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'UMAP_3D_Clusters.png')); plt.close(fig)

    track_feats.to_csv(os.path.join(out_dir, 'Clustered_per_track.csv'), index=False)
    z_df.reset_index().rename(columns={'index': 'TrackID'}) \
        .to_csv(os.path.join(out_dir, 'ZScores_per_track.csv'), index=False)

    n_clust = len(set(labels)) - (1 if -1 in labels else 0)
    print(f'Clusters: {n_clust}   Noise tracks: {(labels == -1).sum()}/{len(labels)}')
    return {'n_clusters': n_clust, 'noise': int((labels == -1).sum()),
            'n_tracks':   int(len(labels))}


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    setup_mpl()

    meta_path = os.path.join(args.activity_dir, 'activity_metadata.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    fine_csvs = sorted(glob.glob(os.path.join(args.activity_dir, 'Activity_bin*.csv')))
    if not fine_csvs:
        print(f'No Activity_bin*.csv in {args.activity_dir}'); return
    fine_csv = fine_csvs[0]
    hourly_csv = os.path.join(args.activity_dir, 'Activity_per_hour.csv')
    if not os.path.exists(hourly_csv):
        print(f'Missing {hourly_csv}'); return

    hourly = pd.read_csv(hourly_csv)

    print('Plotting per-track activity heatmap...')
    plot_activity_heatmap(fine_csv, meta, args.out_dir, args.heatmap_max_tracks)

    print('Plotting per-hour activity timeline...')
    plot_timeline(hourly, args.out_dir)

    print('Running clustering...')
    do_clustering(hourly, args.out_dir,
                  args.umap_neighbors, args.dbscan_eps, args.dbscan_min_samples)

    print(f'\nDone. Plots and CSVs saved to: {args.out_dir}')


if __name__ == '__main__':
    main()
