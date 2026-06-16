# Ant Analysis Workspace

This repository is a working analysis directory for ant tracking, activity, posture, antenna movement, and sleep-state classification. The current sleep-classifier work is under `260126_code_refine/`, with the refined command-line pipeline in `260126_code_refine/script/script_260316/`.

The user-facing request referred to "sleep classifier 260125 code refine"; the directory present in this workspace is named `260126_code_refine`, so this README documents that code path.

## Directory Map

```text
.
|-- 260126_code_refine/
|   |-- notebook/
|   |   |-- 260126_code/
|   |   |-- 260308_clustering.ipynb
|   |   |-- 260311_sleep_cluster.ipynb
|   |   |-- Compare_sleep_and_activity.ipynb
|   |   `-- inspect.ipynb
|   `-- script/
|       |-- old/
|       |-- script_260310/
|       `-- script_260316/
|-- 260126_Ants_24hrs/
|   |-- notebook/
|   `-- script/
|       |-- initial_script/
|       |-- posture_filter/
|       `-- 260525_sleap_quality_eval/
|-- 260202_Reanalyze/
|   `-- script/
|       |-- old/
|       |-- scripts_sleep_analysis/
|       |-- scripts_10 features/
|       `-- scripts_10featureextract_v1/
`-- 260525_Ants_data/
    `-- script/
        |-- 260518_post_processing_analysis/
        `-- 260525_sleap_quality_eval/
```

## Main Project Areas

### `260126_code_refine/`

Primary location for the refined sleep classifier and related stimulus-response analyses.

- `notebook/260126_code/`: earlier exploratory notebooks and helper scripts for pkl conversion, preprocessing, track refinement, speed calculation, antenna angle calculation, and perturbation-response checks.
- `notebook/260311_sleep_cluster.ipynb`, `260308_clustering.ipynb`, `Compare_sleep_and_activity.ipynb`: exploratory sleep clustering and comparison notebooks.
- `script/old/`: older QR, SLEAP, track-refinement, preprocessing, and visualization scripts.
- `script/script_260310/`: earlier scripted version of activity, antenna, pulse, and sleep analysis.
- `script/script_260316/`: current refined command-line pipeline. This is the most important directory for the sleep classifier.

### `260126_Ants_24hrs/`

Scripts for a 24-hour ant recording workflow. It includes:

- `script/initial_script/`: early activity and top-track discovery scripts.
- `script/posture_filter/`: merge, strict filtering, outlier flagging, activity calculation, clustering, visualization, and statistics scripts.
- `script/260525_sleap_quality_eval/`: SLEAP quality evaluation directly from left/right parquet files.

### `260202_Reanalyze/`

Older reanalysis scripts, including sleep analysis and behavioral feature extraction.

- `scripts_sleep_analysis/`: long-form sleep reanalysis scripts, including an HPC-style `run_data_sleep.sh`.
- `scripts_10featureextract_v1/`: feature-specific scripts for nest time, food/water time, distance, median speed, contact, visit frequency, entropy, and predictability.
- `old/`: older conversion, frame extraction, and light/dark analysis scripts.

### `260525_Ants_data/`

Later post-processing pipeline for another ant dataset.

- `script/260518_post_processing_analysis/`: six-step post-processing pipeline: merge, stats, visualization, strict filtering, activity calculation, and clustering.
- `script/260525_sleap_quality_eval/`: SLEAP quality evaluation from merged wide-format pickle files.

## Sleep Classifier: Current Refined Code

The refined sleep classifier is:

```text
260126_code_refine/script/script_260316/sleep_analysis.py
```

It is designed to run on processed `.npy` tracking chunks and a stimulation timetable CSV. It classifies sleep at one-second resolution per `TrackID`.

### Expected Inputs

`sleep_analysis.py` expects:

- `--input_dir`: directory containing processed `.npy` files.
- `--stim_csv`: stimulation timetable CSV with at least `camframe`.
- `--out_dir`: directory for CSV outputs.
- `--workers`: number of parallel processes, default `12`.

The processed `.npy` files are expected to contain tracking rows with fields such as:

- `Frame`
- `TrackID`
- `BodyPoint`
- `X`
- `Y`

If the file is in long body-point format, the script pivots it to wide columns like `X_0`, `Y_0`, `X_4`, `Y_4`, etc.

### Core Sleep Logic

The classifier uses a rule-based posture and movement definition rather than a trained model.

Configuration in `script_260316/sleep_analysis.py`:

```python
CONFIG = {
    'FPS': 24,
    'BP_CENTER': '0',
    'STABLE_SPEED_THRESH': 50.0,
    'MIN_STABLE_SECONDS': 1,
    'SLEEP_ANGLE_IN_MAX': 90.0,
    'SLEEP_VELOCITY_MAX': 60.0
}
```

Processing steps:

1. Load every `.npy` chunk in `--input_dir`.
2. Pivot body-point rows to wide coordinate columns if needed.
3. Compute center-body speed from body point `0`.
4. Compute four antenna/posture angles:
   - `Angle_InL_deg`
   - `Angle_OutL_deg`
   - `Angle_InR_deg`
   - `Angle_OutR_deg`
5. Compute angular velocity for each angle with wrap-around correction.
6. Aggregate all features into one-second bins using `Sec_Bin = Frame // FPS`.
7. Merge chunks and average duplicate `(TrackID, Sec_Bin)` rows from overlapping chunk boundaries.
8. Mark immobile seconds where `Speed < 50.0`.
9. Keep stationary phases with at least `MIN_STABLE_SECONDS`.
10. Classify a second as asleep when:
    - the ant is in a stationary phase,
    - all angle columns are below `90.0`,
    - all angular-velocity columns are below `60.0`.
11. Reindex each track to a continuous second-by-second timeline and fill missing state markers with `0`.
12. Split time into `Pre-Stim`, `Stim-Phase`, and `Post-Stim` using the first and last `camframe` values in `stim_csv`.

### Sleep Classifier Outputs

`sleep_analysis.py` writes three CSV files to `--out_dir`:

```text
Sleep_Sec_Per_Hour_Summary.csv
Sleep_Phase_Raw_Data.csv
Sleep_Only_Filtered_Data.csv
```

`Sleep_Phase_Raw_Data.csv` is the main per-second classified timeline. Typical columns include:

- `Sec_Bin`
- `TrackID`
- `Speed`
- `Angle_InL_deg`
- `Angle_OutL_deg`
- `Angle_InR_deg`
- `Angle_OutR_deg`
- `AngVel_InL_deg`
- `AngVel_OutL_deg`
- `AngVel_InR_deg`
- `AngVel_OutR_deg`
- `Is_Immobile`
- `Immobile_Bout`
- `Is_Stationary_Phase`
- `Is_Asleep`

`Sleep_Only_Filtered_Data.csv` is the subset where `Is_Asleep == 1`.

`Sleep_Sec_Per_Hour_Summary.csv` summarizes sleep seconds per hour for:

- `Total_Timeline`
- `Pre-Stim`
- `Stim-Phase`
- `Post-Stim`
- `Before_1h`
- `During_1h`
- `After_1h`

## Running the Refined Pipeline

The main wrapper is:

```text
260126_code_refine/script/script_260316/run_pipeline.sh
```

Run it from inside `script_260316`:

```bash
cd 260126_code_refine/script/script_260316
bash run_pipeline.sh
```

The wrapper runs these scripts in order:

```text
activity_calculation.py
pulse_activity_script.py
antenna_calculation.py
antenna_stats.py
pulse_antenna.py
sleep_analysis.py
```

Important: `run_pipeline.sh` currently contains hardcoded absolute paths under `/home/juliet/JULIET/260126_code_refine`. Before running it on another machine or checkout, update:

- `INPUT_DIR`
- `BASE_RESULTS_DIR`
- `STIM_CSV`
- `WORKERS`

The wrapper creates a timestamped results folder:

```text
results/pipeline_run_YYYYMMDD_HHMMSS/
```

and writes one subdirectory per script plus a shared `pipeline_execution.log`.

## Running Only the Sleep Classifier

From `script_260316`, run:

```bash
python3 sleep_analysis.py \
  --input_dir /path/to/processed_npy \
  --stim_csv /path/to/Stim_timetable_extracted.csv \
  --out_dir /path/to/results/sleep_analysis \
  --workers 12
```

For reproducibility, record the exact values of the classifier thresholds in `sleep_analysis.py` whenever results are shared.

## Downstream Sleep Feature and Clustering Analysis

After `Sleep_Phase_Raw_Data.csv` exists, run:

```text
260126_code_refine/script/script_260316/sleep_features_analysis.py
```

Example:

```bash
python3 sleep_features_analysis.py \
  --sleep_csv /path/to/Sleep_Phase_Raw_Data.csv \
  --stim_csv /path/to/Stim_timetable_extracted.csv \
  --out_dir /path/to/results/sleep_analysis
```

This creates:

```text
sleep_analysis_results/
```

with outputs such as:

- `Sleep_Timeline_Continuous.png`
- `Sleep_Clustering_Features_Per_Track.csv`
- `Sleep_Clustering_Features_Summary.csv`
- `General_Colony_1Hour_Phase_Bars.png`
- `Clustered_Global_Phases_Sleep.csv`
- `Clustered_1Hour_Phases_Sleep.csv`
- `Clustered_All_7_Features_Sleep.csv`
- UMAP plots and cluster heatmaps when `umap-learn` is installed.

Feature groups used for clustering:

- Whole-record mean sleep.
- Mean sleep before, during, and after stimulation.
- Mean sleep in the specific one-hour windows before first stimulation, during first stimulation hour, and after last stimulation.
- All seven sleep features together.

Clustering uses:

- `StandardScaler`
- `DBSCAN`
- optional 2D and 3D UMAP projections through `umap-learn`

## Activity and Antenna Companion Scripts

The sleep classifier is meant to be interpreted alongside activity and antenna outputs.

In `script_260316`:

- `activity_calculation.py`: computes one-second behavioral features from center body point tracking.
- `pulse_activity_script.py`: analyzes activity before, during, and after stimulus pulses, including pulse grids and duty-percent correlations.
- `antenna_calculation.py`: computes one-second antenna angles and angular velocities.
- `antenna_stats.py`: summarizes stationary-phase antenna distributions.
- `pulse_antenna.py`: analyzes antenna angular velocity around stimulus pulses.
- `activity_features_analysis.py`: clusters activity features and generates heatmaps, UMAP plots, and phase-shift boxplots.
- `sleep_vs_activity.py`: compares activity-cluster and sleep-cluster assignments using overlap heatmaps, stacked composition bars, Sankey flow, ARI, and NMI.

`sleep_vs_activity.py` currently has hardcoded absolute paths to one historical pipeline run. Edit `ACT_CSV`, `SLEEP_CSV`, and `OUT_DIR` before reuse.

## Earlier Sleep Classifier Version: `script_260310`

`260126_code_refine/script/script_260310/sleep_analysis.py` is an earlier version. Key differences from `script_260316`:

- Uses a stricter immobility threshold: `STABLE_SPEED_THRESH = 25.0`.
- Requires longer immobile bouts: `MIN_STABLE_SECONDS = 5`.
- Uses `SLEEP_ANGLE_IN_MAX = 60.0`.
- Uses `SLEEP_VELOCITY_MAX = 10.0`.
- Computes angle columns from body point `0` to reference and antenna points rather than the later four-angle custom geometry.
- Does not expand each track onto a full continuous second-by-second timeline.

For current analysis, prefer `script_260316` unless you intentionally need the earlier thresholding behavior.

## Dependencies

The scripts are plain Python plus scientific/data-analysis libraries. Based on imports in the repository, the main dependencies are:

```text
numpy
pandas
scipy
tqdm
matplotlib
seaborn
scikit-learn
umap-learn        # optional but needed for UMAP plots
plotly            # optional for Sankey output in sleep_vs_activity.py
kaleido           # optional for static Plotly PNG export
opencv-python     # used in SLEAP quality and some older video scripts
statsmodels       # used in older reanalysis scripts
joblib            # used in older reanalysis scripts
hdbscan           # used in parts of older reanalysis scripts
```

Most shell wrappers assume a conda environment named `tf_env`, but no environment file is included in this repository.

## Data and Results

This checkout mainly contains scripts, notebooks, logs, and a few generated/static artifacts. Large data and result directories are not present at the root. Many scripts refer to external absolute paths such as:

```text
/home/juliet/JULIET/...
/home/juliet/JULIET_3/...
/mnt/shared3/JULIET/...
```

Before running a pipeline in a new environment, update these paths or convert them to local/configurable paths.

Common expected data formats:

- Processed `.npy` chunks for `260126_code_refine/script/script_260316`.
- Left/right `.parquet` files for `260126_Ants_24hrs` SLEAP evaluation.
- Merged wide-format `.pkl` files for `260525_Ants_data` SLEAP evaluation.
- `Stim_timetable_extracted.csv` with `camframe`, and for pulse scripts usually `pulse_id` and `duty_percent`.

## Practical Notes and Caveats

- The refined sleep classifier is threshold-based, not trained. Any change to speed, angle, or angular-velocity thresholds changes the biological definition of sleep.
- `FPS` is hardcoded as `24` in the 260126 refined classifier scripts. Confirm this matches the recording before interpreting seconds, one-hour windows, and pulse timing.
- The script averages duplicate `(TrackID, Sec_Bin)` rows after concatenating chunks. This is intentional in `script_260316` to handle overlapping chunk boundaries.
- Missing timeline rows are added during reindexing, but sleep-state markers are filled as non-sleep. This makes summary denominators continuous but may undercount sleep if tracking gaps are common.
- Several scripts catch exceptions broadly inside `process_chunk`. Failed chunks may be silently skipped or only lightly reported. Check output row counts and logs after long runs.
- Generated notebooks contain exploratory code and outputs. Treat `script_260316` as the more reproducible pipeline entry point.
