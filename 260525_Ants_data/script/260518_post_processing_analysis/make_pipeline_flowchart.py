"""Render a PNG flow chart of the 6-step post-processing pipeline.

Usage:
    python make_pipeline_flowchart.py [--out pipeline_flow.png]
"""
import argparse
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


STEPS = [
    {
        'tag': 'IN',
        'title': 'INPUT',
        'subtitle': 'data/*.parquet\n(left + right tracking, per chunk)',
        'color': '#dbe9f6', 'edge': '#3a6ea5',
    },
    {
        'tag': 'S1',
        'title': 'Step 1 - Merge L/R',
        'subtitle': '01_merge_frame.py\n-> 01_merged/*.pkl\ndedup by (Frame, TrackID)',
        'color': '#fff2cc', 'edge': '#bf9000',
    },
    {
        'tag': 'S2',
        'title': 'Step 2 - Stats summary',
        'subtitle': ('02_stats_summary.py\n'
                     '-> 02_stats/Track_Statistics_Summary.csv\n'
                     '-> global_thresholds.json (p95/p98/p99)\n'
                     '-> metric_samples/*.pkl'),
        'color': '#fff2cc', 'edge': '#bf9000',
    },
    {
        'tag': 'S3',
        'title': 'Step 3 - Visualize stats',
        'subtitle': ('03_visualize_stats.py\n'
                     '-> 03_stats_plots/\n'
                     'Missing_BPs.png  Missing_BPs_spread.png\n'
                     'Missing_BPs_spread.csv  Hist_*.png  Heatmap_*.png'),
        'color': '#e2f0d9', 'edge': '#548235',
    },
    {
        'tag': 'S4',
        'title': 'Step 4 - Strict filter',
        'subtitle': ('04_filter_strict.py\n'
                     'uses global p98 thresholds + 4F sudden-turn\n'
                     '-> 04_filtered/*.pkl'),
        'color': '#fff2cc', 'edge': '#bf9000',
    },
    {
        'tag': 'S5',
        'title': 'Step 5 - Activity features',
        'subtitle': ('05_calc_activity.py\n'
                     'speed, distance, contact, transitions, spatial entropy\n'
                     'bin = BIN_SEC (default 1.0 s)\n'
                     '-> 05_activity/Activity_bin{BIN}s.csv\n'
                     '-> 05_activity/Activity_per_hour.csv'),
        'color': '#fff2cc', 'edge': '#bf9000',
    },
    {
        'tag': 'S6',
        'title': 'Step 6 - Cluster + heatmaps',
        'subtitle': ('06_cluster_activity.py\n'
                     '-> 06_clustering/\n'
                     'Activity_heatmap_<METRIC>.png  (one per feature)\n'
                     'Activity_Timeline_per_hour.png\n'
                     'UMAP_3D_Clusters.png  Cluster_Profile_ZScore.png\n'
                     'ZScores_per_track.csv  Clustered_per_track.csv'),
        'color': '#e2f0d9', 'edge': '#548235',
    },
]

# Lateral data-flow arrows (label, from_tag, to_tag)
SIDE_EDGES = [
    ('global_thresholds.json (p98)', 'S2', 'S4'),
    ('metric_samples/*.pkl',         'S2', 'S3'),
    ('Track_Statistics_Summary.csv', 'S2', 'S3'),
]


def draw_box(ax, x, y, w, h, title, subtitle, face, edge):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.02,rounding_size=0.08',
        linewidth=1.6, edgecolor=edge, facecolor=face, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.18, title,
            ha='center', va='top', fontsize=11, fontweight='bold', zorder=3)
    ax.text(x + w / 2, y + h - 0.45, subtitle,
            ha='center', va='top', fontsize=8.5,
            color='#222', zorder=3, family='monospace')


def arrow(ax, x1, y1, x2, y2, color='#444', style='->', lw=1.6, ls='-'):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=14,
        linewidth=lw, linestyle=ls, color=color, zorder=4,
    ))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'pipeline_flow.png'))
    args = ap.parse_args()

    # Layout: a single vertical column of boxes.
    box_w, box_h = 6.4, 1.6
    x = 1.5
    gap = 0.55

    n = len(STEPS)
    total_h = n * box_h + (n - 1) * gap
    fig_h = total_h + 1.2
    fig_w = box_w + 5.5  # room on the right for side arrows

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect('equal')
    ax.axis('off')

    # Place boxes top-to-bottom.
    positions = {}
    y = fig_h - 0.6 - box_h
    for s in STEPS:
        draw_box(ax, x, y, box_w, box_h, s['title'], s['subtitle'],
                 face=s['color'], edge=s['edge'])
        positions[s['tag']] = (x, y, box_w, box_h)
        y -= (box_h + gap)

    # Main downward arrows between consecutive steps.
    for a, b in zip(STEPS, STEPS[1:]):
        x_a, y_a, w_a, h_a = positions[a['tag']]
        x_b, y_b, w_b, h_b = positions[b['tag']]
        cx = x_a + w_a / 2
        arrow(ax, cx, y_a, cx, y_b + h_b, color='#333', lw=1.8)

    # Side arrows on the right showing data hand-off (dashed).
    right_edge = x + box_w
    side_x = right_edge + 0.4
    side_far = side_x + 3.8
    for i, (label, src, dst) in enumerate(SIDE_EDGES):
        xs, ys, ws, hs = positions[src]
        xd, yd, wd, hd = positions[dst]
        y_src = ys + hs / 2
        y_dst = yd + hd / 2
        x_out = xs + ws
        # bracket: out to the right, down/up, then back in
        arrow(ax, x_out, y_src, side_x + 0.05 * i, y_src,
              color='#777', ls='--', lw=1.2)
        arrow(ax, side_x + 0.05 * i, y_src, side_x + 0.05 * i, y_dst,
              color='#777', ls='--', lw=1.2)
        arrow(ax, side_x + 0.05 * i, y_dst, x_out, y_dst,
              color='#777', ls='--', lw=1.2)
        ax.text(side_far, (y_src + y_dst) / 2 - 0.18 * i, label,
                fontsize=8, color='#555', va='center', ha='right',
                family='monospace')

    # Driver / orchestration callout.
    ax.text(0.2, fig_h - 0.25,
            'Pipeline driver: run_all.sh <NUM_CORES> <BIN_SEC>\n'
            'env overrides: FPS  TURN_THRESH  UMAP_NEIGHBORS  '
            'DBSCAN_EPS  DBSCAN_MINSAMP  HEATMAP_MAX_TRACKS',
            fontsize=9, va='top', ha='left', color='#333',
            family='monospace')

    fig.suptitle('260518 Ant 24h Post-Processing Pipeline',
                 fontsize=14, fontweight='bold', y=0.995)

    plt.tight_layout()
    fig.savefig(args.out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
