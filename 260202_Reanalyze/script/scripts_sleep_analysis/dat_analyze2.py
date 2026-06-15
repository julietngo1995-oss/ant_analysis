import os
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

# Directory paths
base_dir = r"data/30min_segments/"
output_dir = os.path.join(base_dir, 'analyzed/')

# Camera numbers to process
camera_numbers = ['cam14', 'cam19']

# Initialize an empty list to hold the dataframes
df_list = []
if not os.path.exists(os.path.join(output_dir, 'integrated_dataframe.csv')):
    # Loop through each camera number
    for cam in camera_numbers:
        input_dir = os.path.join(base_dir, f'{cam}/refined/df/')

        # Loop through all CSV files in the directory
        for filename in os.listdir(input_dir):
            if filename.endswith('.csv'):
                # Extract the timestamp from the filename
                timestamp = filename.split('_')[1]

                # Load the dataframe
                file_path = os.path.join(input_dir, filename)
                try:
                    df = pd.read_csv(file_path)
                    if df.empty:
                        continue

                    # Add the timestamp and camera number as new columns
                    df['timestamp'] = timestamp
                    df['camera'] = cam

                    # Append to the list
                    df_list.append(df)
                except pd.errors.EmptyDataError:
                    print(f"Empty data in file: {filename}")
                    continue

    # Concatenate all dataframes
    if df_list:
        integrated_df = pd.concat(df_list, ignore_index=True)

        # Save the integrated dataframe
        integrated_df.to_csv(os.path.join(output_dir, 'integrated_dataframe.csv'), index=False)


# Load the integrated dataframe
integrated_df = pd.read_csv(os.path.join(output_dir, 'integrated_dataframe_legacy.csv')) # Legacy for cam14 and cam19 
# Drop rows with any NaN values
df_clean = integrated_df.dropna().rename(columns={'animal':'track_id'})

np.unique(df_clean['track_id'])
np.unique(df_clean['aruco_id'])
np.unique(df_clean['camera'])
## Check the distribution of each metric
feature_columns = [
    col for col in df_clean.columns if ('velocity' in col or 'accumulated_distance' in col or 'avg_angle' in col) and col != 'avg_angular_velocity'
]

# Plot histograms for each variable
for col in feature_columns:
    plt.figure(figsize=(12, 6))
    data = df_clean[col]
    if 'avg_angle' in col:
        plt.hist(data, log=False, alpha=0.7, color='blue', edgecolor='black', label='Positive')
        plt.title(f'Histogram of {col}')
    else:
        # Separate positive and negative values
        positive_data = data[data > 0]
        negative_data = data[data < 0]

        # Plot positive values
        if len(positive_data) > 0:
            bins_pos = np.logspace(np.log10(positive_data.min()), np.log10(positive_data.max()), 30)
            plt.hist(positive_data, bins=bins_pos, log=False, alpha=0.7, color='blue', edgecolor='black', label='Positive')
            plt.xscale('log')

        # Plot negative values (as absolute values)
        if len(negative_data) > 0:
            bins_neg = np.logspace(np.log10(abs(negative_data).min()), np.log10(abs(negative_data).max()), 30)
            plt.hist(abs(negative_data), bins=bins_neg, log=False, alpha=0.7, color='red', edgecolor='black', label='Negative (abs)')
            plt.xscale('log')
        plt.title(f'Histogram of {col} (Log-Spaced Bins)')

    # Add labels, title, and legend
    
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.show()


## See the change of the distribution in time.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

# Convert timestamp to datetime and compute elapsed time in hours
df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'], format='%Y-%m-%d-%H-%M-%S')
reference_time = pd.to_datetime('2024-01-17 16:00:00')
df_clean['elapsed_time_hours'] = (df_clean['timestamp'] - reference_time).dt.total_seconds() / 3600.0

# Define the binning function for time intervals
def bin_time(t):
    if -4 <= t < -2:
        return "(-4,-2)"
    elif -2 <= t < 0:
        return "(-2,0)"
    elif 0 <= t < 2:
        return "(0,2)"
    elif 2 <= t < 4:
        return "(2,4)"
    elif 4 <= t < 6:
        return "(4,6)"
    elif 6 <= t < 8:
        return "(6,8)"
    elif 8 <= t < 10:
        return "(8,10)"
    elif 10 <= t < 12:
        return "(10,12)"
    elif 12 <= t < 14:
        return "(12,14)"
    elif 14 <= t < 16:
        return "(14,16)"
    elif 16 <= t < 18:
        return "(16,18)"
    else:
        return np.nan

# Create a copy and bin the elapsed time
df_violin = df_clean.copy()
df_violin['time_bin'] = df_violin['elapsed_time_hours'].apply(bin_time)
df_violin.dropna(subset=['time_bin'], inplace=True)

# Define the time bin order for plotting
time_bin_order = ["(-4,-2)", "(-2,0)", "(0,2)", "(2,4)", "(4,6)", 
                  "(6,8)", "(8,10)", "(10,12)", "(12,14)", "(14,16)", "(16,18)"]

# Select the feature columns
feature_columns = [
    col for col in df_clean.columns 
    if (('velocity' in col or 'accumulated_distance' in col or 'avg_angle' in col) 
        and col != 'avg_angular_velocity')
]

# For each feature, create a violin plot by time bin and annotate significance
for col in feature_columns:
    plt.figure(figsize=(12, 6))
    
    # Prepare data: use raw data for 'avg_angle' features, and absolute value for others.
    if 'avg_angle' in col:
        plot_data = df_violin[[col, 'time_bin']].copy()
    else:
        plot_data = df_violin[[col, 'time_bin']].copy()
        plot_data[col] = plot_data[col].abs()  # Take absolute values
        
        # Convert to log10 scale if it contains velocity or accumulated_distance
        if 'velocity' in col or 'accumulated_distance' in col:
            plot_data[col] = np.log10(plot_data[col].replace(0, 1e-6))  # Avoid log(0)

    # Define baseline as the combined period of bins "(-4,-2)" and "(-2,0)"
    baseline_bins = ["(-4,-2)", "(-2,0)"]
    baseline_data = plot_data[plot_data['time_bin'].isin(baseline_bins)][col]
    
    # For all other bins, perform a t-test against the baseline
    p_values = {}
    bins_to_test = [tb for tb in time_bin_order if tb not in baseline_bins]
    for tb in bins_to_test:
        bin_data = plot_data[plot_data['time_bin'] == tb][col]
        if len(bin_data) > 0:
            t_stat, p_val = ttest_ind(bin_data, baseline_data, nan_policy='omit')
            p_values[tb] = p_val
        else:
            p_values[tb] = np.nan

    # Apply FDR correction (Benjamini/Hochberg) across all non-baseline comparisons
    p_vals_list = [p for p in p_values.values() if not np.isnan(p)]
    if len(p_vals_list) > 0:
        reject, pvals_corrected, _, _ = multipletests(p_vals_list, alpha=0.05, method='fdr_bh')
        corrected_p_dict = {}
        j = 0
        for tb in bins_to_test:
            if not np.isnan(p_values[tb]):
                corrected_p_dict[tb] = pvals_corrected[j]
                j += 1
            else:
                corrected_p_dict[tb] = np.nan
    else:
        corrected_p_dict = {tb: np.nan for tb in bins_to_test}

    # Create the violin plot with the given order and inner quartiles
    ax = sns.violinplot(x='time_bin', y=col, data=plot_data, order=time_bin_order, inner="quartile")
    
    # Annotate significance markers on the plot for non-baseline bins
    for tb in bins_to_test:
        p_val_corr = corrected_p_dict[tb]
        if not np.isnan(p_val_corr):
            if p_val_corr < 0.01:
                marker = "**"
            elif p_val_corr < 0.05:
                marker = "*"
            else:
                marker = ""
            if marker:
                # Determine x position from the index of the bin in the order list.
                x_coord = time_bin_order.index(tb)
                # Compute the maximum y-value for the current bin, and add an offset for annotation.
                bin_vals = plot_data[plot_data['time_bin'] == tb][col]
                if len(bin_vals) > 0:
                    y_max = bin_vals.max()
                    # Offset value for annotation
                    offset = 1.1 if 'avg_angle' in col else 1.2
                    y_pos = y_max * offset
                    ax.text(x_coord, y_pos, marker, ha='center', va='bottom', color='black', fontsize=14)

    # Update labels and scale
    plt.title(f'Violin Plot of {col} by Time Bin')
    plt.xlabel('Time Bin (Elapsed Hours)')
    plt.ylabel(f'log10({col})' if 'velocity' in col or 'accumulated_distance' in col else col)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.show()

## See the difference of distribution during and after SD experiment
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp
from scipy.stats import gaussian_kde

# Define the time bins for comparison
time_bin_1_label = "(0,4)"
time_bin_2_label = "(8,12)"

# Filter data for each bin
df_bin_1 = df_violin[df_violin['time_bin'].isin(["(0,2)", "(2,4)"])]
df_bin_2 = df_violin[df_violin['time_bin'].isin(["(8,10)", "(10,12)"])]

# Initialize dictionary to store test results
statistical_results = []
crossover_points = []


# Iterate through each feature
for col in feature_columns:
    plt.figure(figsize=(10, 6))

    # Extract values for both time bins
    data_1 = df_bin_1[col].dropna()
    data_2 = df_bin_2[col].dropna()

    # Convert to log scale if needed
    if 'velocity' in col or 'accumulated_distance' in col:
        data_1 = np.log10(np.abs(data_1).replace(0, 1e-6))
        data_2 = np.log10(np.abs(data_2).replace(0, 1e-6))

    # Compute KDE
    kde_1 = gaussian_kde(data_1)
    kde_2 = gaussian_kde(data_2)

    # Create a range of values for KDE evaluation
    x_min, x_max = min(data_1.min(), data_2.min()), max(data_1.max(), data_2.max())
    x_vals = np.linspace(x_min, x_max, 100)

    # Compute KDE values
    kde_1_vals = kde_1(x_vals)
    kde_2_vals = kde_2(x_vals)

    # Compute KDE difference
    kde_diff = kde_2_vals - kde_1_vals
    
    sign_changes = np.where(np.diff(np.sign(kde_diff)))[0]

    # Store the x-values (feature values) where KDE densities match
    for idx in sign_changes:
        crossover_points.append({"Feature": col, "Crossover Value": x_vals[idx]})

    # Plot KDEs
    plt.plot(x_vals, kde_1_vals, label=f"KDE {time_bin_1_label}", linestyle="--", color='blue')
    plt.plot(x_vals, kde_2_vals, label=f"KDE {time_bin_2_label}", linestyle="-", color='red')

    # Plot difference
    plt.fill_between(x_vals, kde_diff, 0, where=(kde_diff > 0), interpolate=True, color="red", alpha=0.3, label="Increase")
    plt.fill_between(x_vals, kde_diff, 0, where=(kde_diff < 0), interpolate=True, color="blue", alpha=0.3, label="Decrease")

    plt.title(f"KDE Difference: {col} ({time_bin_2_label} - {time_bin_1_label})")
    plt.xlabel(f"log10({col})" if 'velocity' in col or 'accumulated_distance' in col else col)
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

    # Perform statistical tests
    ks_stat, ks_pval = ks_2samp(data_1, data_2)
    # Store results
    statistical_results.append({
        "Feature": col,
        "KS Statistic": ks_stat,
        "KS p-value": ks_pval
    })

# Convert results to DataFrame
df_stats = pd.DataFrame(statistical_results)
df_crossover = pd.DataFrame(crossover_points)
print(df_stats)
for col in feature_columns:
    print(col)
    print(df_crossover[df_crossover['Feature']==col])

import os
from matplotlib import rcParams
from scipy.stats import ks_2samp, gaussian_kde

# ─── Config ───────────────────────────────────────────────────────────────────
out_dir = "../data/results/figures/Manual_sleep_classification/KDE_comparison"
os.makedirs(out_dir, exist_ok=True)

mm      = 1.0 / 25.4                     # mm‑to‑inch
fig_w   = fig_h = 30 * mm                # 30 mm → inch
title_fs, label_fs = 8, 6

# optional: make these the default for this block
rcParams.update({
    "font.size": label_fs,
    "axes.titlesize": title_fs,
    "axes.labelsize": label_fs,
    "xtick.labelsize": label_fs,
    "ytick.labelsize": label_fs,
})

statistical_results = []
crossover_points    = []

for col in feature_columns:
    # ----------------------------------------------------------------─ extract
    data_1 = df_bin_1[col].dropna()
    data_2 = df_bin_2[col].dropna()

    if ('velocity' in col) or ('accumulated_distance' in col):
        data_1 = np.log10(np.abs(data_1).replace(0, 1e-6))
        data_2 = np.log10(np.abs(data_2).replace(0, 1e-6))

    # ---------------------------------------------------------------- KDE diff
    kde_1, kde_2 = gaussian_kde(data_1), gaussian_kde(data_2)
    x_min, x_max = min(data_1.min(), data_2.min()), max(data_1.max(), data_2.max())
    x_vals       = np.linspace(x_min, x_max, 100)

    kde_diff = kde_2(x_vals) - kde_1(x_vals)
    sign_changes = np.where(np.diff(np.sign(kde_diff)))[0]
    for idx in sign_changes:
        crossover_points.append({"Feature": col, "Crossover Value": x_vals[idx]})

    # ----------------------------------------------------------------- figure
    plt.figure(figsize=(fig_w, fig_h))
    plt.plot(x_vals, kde_1(x_vals), '--',  color='blue', label=f"KDE {time_bin_1_label}")
    plt.plot(x_vals, kde_2(x_vals), '-',   color='red',  label=f"KDE {time_bin_2_label}")
    plt.fill_between(x_vals, kde_diff, 0, where=kde_diff>0, color='red',  alpha=0.3)
    plt.fill_between(x_vals, kde_diff, 0, where=kde_diff<0, color='blue', alpha=0.3)

    plt.title(f"{col}", fontsize=title_fs)
    plt.xlabel(f"log10({col})" if ('velocity' in col or 'accumulated_distance' in col) else col,
               fontsize=label_fs)
    plt.ylabel("Density", fontsize=label_fs)
    plt.legend(fontsize=label_fs, frameon=False)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()

    # ----------------------------- save & close
    save_path = os.path.join(out_dir, f"KDEdiff_{col}.pdf")
    plt.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------------- stats
    ks_stat, ks_pval = ks_2samp(data_1, data_2)
    statistical_results.append(
        {"Feature": col, "KS Statistic": ks_stat, "KS p-value": ks_pval}
    )

# ─── results tables ───────────────────────────────────────────────────────────
df_stats      = pd.DataFrame(statistical_results)
df_crossover  = pd.DataFrame(crossover_points)

print(df_stats)
for col in feature_columns:
    print(col)
    print(df_crossover[df_crossover["Feature"] == col])


# Define sleep threshold conditions
sleep_conditions = (
    (df_clean['accumulated_distance'] < 0.1) &
    (df_clean['avg_angle_A'] < 90) &
    (df_clean['avg_angle_B'] < 90) &
    (df_clean['avg_angle_C'] < 100) &
    (df_clean['avg_angle_D'] < 100) &
    (df_clean['avg_angular_velocity_A'] < 0.25) &
    (df_clean['avg_angular_velocity_B'] < 0.25) &
    (df_clean['avg_angular_velocity_C'] < 0.3) &
    (df_clean['avg_angular_velocity_D'] < 0.3)
)

# Add sleep column
df_clean['sleep'] = np.where(sleep_conditions, 1, 0)
### Filter the dataframe based on the threshold.
import os
import pandas as pd
import numpy as np
import cv2
from datetime import datetime, timedelta

############################
# A) Convert df_clean rows into absolute intervals
############################

# 1) Ensure 'timestamp' is a true datetime
df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'], format='%Y-%m-%d-%H-%M-%S')

# 2) Frames-per-second (28 in your case)
fps = 28

# 3) Compute absolute start time for each row:
#    abs_start_time = (timestamp of this 30-min segment) + (elapsed_time in seconds)
df_clean['abs_start_time'] = (
    df_clean['timestamp']
    + pd.to_timedelta(df_clean['elapsed_time'], unit='s')
)

# 4) Compute absolute end time for each row:
#    The row covers frames [start_frame..end_frame), so that duration = (end_frame - start_frame)/fps seconds
df_clean['abs_end_time'] = df_clean.apply(
    lambda row: row['abs_start_time'] + timedelta(seconds=(row['end_frame'] - row['start_frame'])/fps),
    axis=1
)


### Extract vidoe clip of the center of the cluster and edge conditions.
def rows_for_bins(df, x_comp, y_comp, xedges, yedges, bins_of_interest, max_per_bin=3):
    """
    Return a sub-DataFrame of rows that map to the given bins_of_interest (list of (bx,by) tuples).
    We'll keep up to `max_per_bin` rows per bin to avoid huge outputs.
    """
    results = []
    
    # Group df by bin index for performance (optional approach)
    # or do a direct row-by-row approach. We'll do direct row-by-row for clarity:
    count_by_bin = dict()  # track how many we've taken from each bin
    def bin_index_for_row(row):
        bx = get_bin_index(row[x_comp], xedges)
        by = get_bin_index(row[y_comp], yedges)
        return (bx, by)

    for idx, row in df.iterrows():
        bx, by = bin_index_for_row(row)
        if (bx, by) in bins_of_interest:
            # check how many we've taken for that bin
            if (bx, by) not in count_by_bin:
                count_by_bin[(bx, by)] = 0
            if count_by_bin[(bx, by)] < max_per_bin:
                results.append(idx)
                count_by_bin[(bx, by)] += 1

    return df.loc[results].copy()

#### Define helper functions
# Define the function to find npy files
def find_npy_files(directory, camera="cam14"):
    npy_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.npy') and 'analysis_refined' in file and camera in root:
                npy_files.append(os.path.join(root, file))
    return npy_files

def get_video_metadata(npy_file):
    pattern = re.compile(r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})_video_(.*)_frames_(\d+)-(\d+)\.analysis_refined\.npy")
    match = pattern.search(npy_file)
    if match:
        start_time = datetime.strptime(match.group(1), '%Y-%m-%d-%H-%M-%S')
        video_name = match.group(2)
        start_frame = int(match.group(3))
        end_frame = int(match.group(4))
        return start_time, video_name, start_frame, end_frame
    return None, None, None, None


def load_tracks_and_ids(npy_file):
    tracks = np.load(npy_file)
    aruco_id_file = os.path.join(os.path.dirname(npy_file), 'aruco_ids', os.path.basename(npy_file).replace('.npy', '_arucoIds.npy'))
    aruco_ids = np.load(aruco_id_file)
    return tracks, aruco_ids

def find_video_file(video_name, search_directory):
    for root, _, files in os.walk(search_directory):
        for file in files:
            if file == video_name:
                return os.path.join(root, file)
    return None

def time_to_snippet_frame(t, snippet_start_time, fps=28):
    """
    Convert an absolute datetime 't' into the snippet's frame index (0-based),
    using the snippet's real-world start time and fps.
    """
    return int((t - snippet_start_time).total_seconds() * fps)



def interpolate_1d(data):
    """
    Given a 1D NumPy array 'data' which may contain np.nan,
    returns a new array of the same length with NaNs replaced
    by linear interpolation.

    Note: Any leading or trailing NaNs are filled with the first/last
    valid value. If there are no valid values, the array remains all NaN.
    """
    # Indices of valid and invalid entries
    n = len(data)
    valid_mask = ~np.isnan(data)
    
    # If all are NaN or only 1 is valid, we cannot do a full interpolation
    if valid_mask.sum() < 2:
        # Fallback: if at least one valid point, fill everything with that
        if valid_mask.sum() == 1:
            valid_value = data[valid_mask][0]
            data = np.full(n, valid_value)
        # Otherwise, remains all NaN
        return data

    x_all = np.arange(n)
    x_valid = x_all[valid_mask]
    y_valid = data[valid_mask]

    # Use np.interp to fill missing indices
    interpolated = np.interp(x_all, x_valid, y_valid)

    return interpolated


def interpolate_missing_tracks_for_aruco(tracks, aruco_ids, aruco_id, part_ids=[0,3,4,5,6,7]):
    """
    Interpolate (in-place) the x/y coordinates for the specified aruco_id
    in the 'tracks' array. Also returns an array indicating which frames
    had missing data originally (for any part).
    """
    found = np.where(aruco_ids == aruco_id)
    if len(found[0]) == 0:
        print(f"Aruco ID {aruco_id} not found in aruco_ids.")
        return None
    
    # Adjust indexing depending on shape of aruco_ids
    aruco_idx = found[1][0] if aruco_ids.ndim == 2 else found[0][0]

    num_frames = tracks.shape[3]
    # This mask will be True if frame had any missing data for these body parts
    interpolated_mask = np.zeros(num_frames, dtype=bool)

    for part_id in part_ids:
        x_data = tracks[aruco_idx, 0, part_id, :].copy()
        y_data = tracks[aruco_idx, 1, part_id, :].copy()
        
        # Identify frames that were NaN
        nan_mask = np.isnan(x_data) | np.isnan(y_data)
        # If that part was missing in these frames, mark them as interpolated
        interpolated_mask[nan_mask] = True
        
        # Interpolate in 1D
        x_data_interp = interpolate_1d(x_data)
        y_data_interp = interpolate_1d(y_data)

        # Replace
        tracks[aruco_idx, 0, part_id, :] = x_data_interp
        tracks[aruco_idx, 1, part_id, :] = y_data_interp

    print(f"Interpolation completed for ArUco ID {aruco_id} on parts {part_ids}.")
    return interpolated_mask

def generate_cropped_video_mp4( ## TODO aruco ID and track_id correspondance WRONG CODE
    tracks,
    aruco_ids,
    aruco_id,
    start_frame,
    end_frame,
    start_time,
    video_head_frame,
    video_path,
    output_path,
    event_frames=None,
    crop_size=1200,
    radius=200,
    interpolated_mask=None  # <-- pass in the array that indicates frames with interpolation
):
    """
    Extended video generation function:
      - If a frame was interpolated (based on interpolated_mask), overlay the text "Interpolation".
      - Draw red points for the body parts of the targeted (focal) ant.
    """

    cap = cv2.VideoCapture(video_path)
    print("Using video file:", video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    # Use 'mp4v' codec for MP4 files
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    # Ensure the output path has .mp4 extension
    if not output_path.endswith('.mp4'):
        output_path = output_path.rsplit('.', 1)[0] + '.mp4'
    out = cv2.VideoWriter(output_path, fourcc, fps, (crop_size, crop_size))

    # Find index of focal ArUco ID
    found = np.where(aruco_ids == aruco_id)
    if len(found[0]) == 0:
        print(f"Aruco ID {aruco_id} not found.")
        return
    aruco_idx = found[1][0] if aruco_ids.ndim == 2 else found[0][0]

    frame_idx = 0
    last_valid_x_center, last_valid_y_center = None, None

    # Convert event_frames to a set if it's not None
    if event_frames is not None:
        event_frames_set = set(event_frames)
    else:
        event_frames_set = set()

    # Start reading from the correct position
    cap.set(cv2.CAP_PROP_POS_FRAMES, video_head_frame + start_frame - 1)

    # Body parts we care about for the focal animal (and want to draw)
    focal_part_ids = [0, 3, 4, 5, 6, 7]

    while cap.isOpened() and frame_idx <= (end_frame - start_frame):
        ret, frame_img = cap.read()
        if not ret:
            break

        current_frame_in_tracks = start_frame + frame_idx

        # For the focal animal, gather part positions
        body_parts = {}
        for part_id in focal_part_ids:
            x = tracks[aruco_idx, 0, part_id, current_frame_in_tracks]
            y = tracks[aruco_idx, 1, part_id, current_frame_in_tracks]
            body_parts[part_id] = (x, y)

        # Use body part 3 (arbitrary choice) as the center for cropping
        x_center, y_center = body_parts[3]
        if np.isnan(x_center) or np.isnan(y_center):
            # fallback if needed
            if last_valid_x_center is not None and last_valid_y_center is not None:
                x_center, y_center = last_valid_x_center, last_valid_y_center
            else:
                frame_idx += 1
                continue
        else:
            last_valid_x_center, last_valid_y_center = x_center, y_center

        # Crop the frame around (x_center, y_center)
        x_start = int(max(x_center - crop_size // 2, 0))
        y_start = int(max(y_center - crop_size // 2, 0))
        x_end = x_start + crop_size
        y_end = y_start + crop_size

        cropped_frame = frame_img[y_start:y_end, x_start:x_end]

        # If near the edges, we might get partial frames, so resize to the desired shape
        if cropped_frame.shape[0] != crop_size or cropped_frame.shape[1] != crop_size:
            cropped_frame = cv2.resize(cropped_frame, (crop_size, crop_size))

        # Adjust focal body-part coordinates relative to the cropped frame, then draw
        adjusted_body_parts = {}
        for part_id, (x, y) in body_parts.items():
            x_rel = int(x - x_start)
            y_rel = int(y - y_start)
            adjusted_body_parts[part_id] = (x_rel, y_rel)

        # 1) Draw red **points** on the focal ant's body parts
        for part_id in focal_part_ids:
            if part_id in adjusted_body_parts:
                px, py = adjusted_body_parts[part_id]
                cv2.circle(cropped_frame, (px, py), 5, (0, 0, 255), -1)  # red filled circle

        # 2) Draw lines between some body parts if desired
        line_pairs = [(0, 4), (4, 5), (0, 6), (6, 7)]
        for part_a, part_b in line_pairs:
            if part_a in adjusted_body_parts and part_b in adjusted_body_parts:
                cv2.line(
                    cropped_frame,
                    adjusted_body_parts[part_a],
                    adjusted_body_parts[part_b],
                    (0, 255, 255),  # yellow line
                    2
                )

        # 3) Optionally draw other animals' body parts in different color
        num_animals = tracks.shape[0]
        num_body_parts = tracks.shape[2]
        for other_aruco_idx in range(num_animals): #TODO this is wrong. 
            if other_aruco_idx == aruco_idx:
                continue
            for body_part_idx in range(num_body_parts):
                ox = tracks[other_aruco_idx, 0, body_part_idx, current_frame_in_tracks]
                oy = tracks[other_aruco_idx, 1, body_part_idx, current_frame_in_tracks]
                if np.isnan(ox) or np.isnan(oy):
                    continue
                ox_rel = int(ox - x_start)
                oy_rel = int(oy - y_start)
                if 0 <= ox_rel < crop_size and 0 <= oy_rel < crop_size:
                    # small circle for non-focal animal
                    cv2.circle(cropped_frame, (ox_rel, oy_rel), 3, (255, 0, 0), -1)  # blue

        # 4) Check if current frame is in event_frames => "Inactive period"
        if frame_idx in event_frames_set:
            cv2.putText(cropped_frame, 'Inactive period', (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)

        # 5) If there's an interpolated_mask, see if this frame was interpolated
        if interpolated_mask is not None:
            # current_frame_in_tracks is your absolute frame index in 'tracks'
            if interpolated_mask[current_frame_in_tracks]:
                cv2.putText(cropped_frame, 'Interpolation', (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3, cv2.LINE_AA)

        # 6) Overlay the timestamp
        current_time = start_time + timedelta(seconds=frame_idx / fps)
        timestamp_text = current_time.strftime('%Y-%m-%d %H:%M:%S')
        cv2.putText(cropped_frame, timestamp_text, (10, crop_size - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(cropped_frame)
        frame_idx += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()

import os
import numpy as np
import cv2
from datetime import datetime, timedelta
import random
import re

def export_snippet_for_row(
    row,
    camera,
    npy_files,
    search_directory,
    output_dir,
    tracks_part_ids=[0,3,4,5,6,7],
    fps=28,
    crop_size=1200
):
    """
    Generate a cropped MP4 snippet for the row's own Aruco ID.

    row              : one row from df_clean, must have columns:
                       'abs_start_time', 'abs_end_time', 'aruco_id', ...
    camera           : camera label (e.g. 'cam14')
    npy_files        : list of .npy track files from find_npy_files(...)
    search_directory : base path to search for the actual .mp4
    output_dir       : where to save the snippet .mp4
    tracks_part_ids  : body part indices to interpolate & draw
    fps              : frame rate
    crop_size        : how large the crop is in the output

    Returns:
      output_path    : path to the generated MP4, or None if not found
    """
    
    # Extract the snippet times from the row
    clip_start = row["abs_start_time"]
    clip_end   = row["abs_end_time"]
    
    # Derive the Aruco ID for this row
    row_aruco_id = row["aruco_id"]

    snippet_found = False
    output_path = None

    for npy_file in npy_files:
        start_time, video_name, start_frame_in_video, end_frame_in_video = get_video_metadata(npy_file)
        if start_time is None:
            continue

        # Duration of this snippet in frames
        snippet_duration_frames = (end_frame_in_video - start_frame_in_video)
        snippet_real_end = start_time + timedelta(seconds=snippet_duration_frames / fps)

        # Check if clip_start is within this snippet
        if start_time <= clip_start < snippet_real_end:
            snippet_found = True
            print(f"Found snippet covering time {clip_start} in file {npy_file}")

            # Load SLEAP tracks
            tracks, aruco_ids = load_tracks_and_ids(npy_file)

            # Interpolate missing data for THIS row's ArUco
            interpolated_mask = interpolate_missing_tracks_for_aruco(
                tracks, aruco_ids, aruco_id=row_aruco_id, part_ids=tracks_part_ids
            )

            # Find the actual .mp4
            video_path = find_video_file(video_name, search_directory)
            if not video_path:
                print(f"Could not find video file {video_name} in {search_directory}")
                return None

            # Convert clip_start..clip_end to snippet frames
            snippet_start_time = start_time
            start_frame_idx = time_to_snippet_frame(clip_start, snippet_start_time, fps)
            end_frame_idx   = time_to_snippet_frame(clip_end,   snippet_start_time, fps)

            # Safety check
            if start_frame_idx < 0 or end_frame_idx >= tracks.shape[3]:
                print("WARNING: Clip extends beyond snippet's frames. Adjusting bounds if needed.")
                start_frame_idx = max(start_frame_idx, 0)
                end_frame_idx   = min(end_frame_idx, tracks.shape[3] - 1)

            # Build output name
            os.makedirs(output_dir, exist_ok=True)
            output_filename = (
                f"snippet_{camera}_aruco_{row_aruco_id}_"
                f"{clip_start.strftime('%Y%m%d_%H%M%S')}__"
                f"{clip_end.strftime('%Y%m%d_%H%M%S')}.mp4"
            )
            output_path = os.path.join(output_dir, output_filename)

            # Generate the video
            generate_cropped_video_mp4(
                tracks=tracks,
                aruco_ids=aruco_ids,
                aruco_id=row_aruco_id,
                start_frame=start_frame_idx,
                end_frame=end_frame_idx,
                start_time=snippet_start_time,  # for overlay text
                video_head_frame=start_frame_in_video, 
                video_path=video_path,
                output_path=output_path,
                event_frames=None,
                crop_size=crop_size,
                interpolated_mask=interpolated_mask
            )
            break

    if not snippet_found:
        print(f"No snippet found covering {clip_start}..{clip_end} for row {row.name}")

    return output_path

def export_snippets_from_df(
    df_subset,
    camera,
    npy_files,
    search_directory,
    output_dir,
    sample_size=3
):
    """
    For each row in df_subset, read the row's 'aruco_id',
    then export a snippet for that row.
    We'll sample up to `sample_size` rows if df_subset is large.
    """
    sample_size = min(sample_size, len(df_subset))
    if sample_size > 0:
        df_sample = df_subset.sample(sample_size, random_state=42)
    else:
        df_sample = df_subset

    print(f"Exporting up to {sample_size} snippets from {len(df_subset)} total rows.")

    for idx, row in df_sample.iterrows():
        print(f"Row ID: {idx}, aruco_id={row['aruco_id']}, start={row['abs_start_time']}, end={row['abs_end_time']}")
        vid_path = export_snippet_for_row(
            row=row,
            camera=camera,
            npy_files=npy_files,
            search_directory=search_directory,
            output_dir=output_dir
        )
        if vid_path:
            print(f"Snippet saved: {vid_path}")
        else:
            print("Snippet could not be generated.")

## Check if the state meets the criteria of sleep
### Immobility
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind
df_sleep_both = df_clean[df_clean['sleep'] == True]
df_not_sleep = df_clean[df_clean['sleep'] == False]
# Specify columns to plot
columns_to_plot = [col for col in df_clean.columns if "avg_" in col]
columns_to_plot = ["accumulated_distance"] + columns_to_plot

# Define the number of columns and rows for the subplots
n_cols = 3
n_rows = 4

# Ensure we have at least as many rows as needed
fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(5 * n_cols, 6 * n_rows))

# Flatten axes array for easy iteration
axes = axes.flatten()

# Ensure we have enough axes for all plots, otherwise add empty ones
for ax in axes[len(columns_to_plot):]:
    ax.set_visible(False)  # Hide unused subplots

# Iterate through columns and plot violin plots with t-test results
for ax, col in zip(axes, columns_to_plot):
    
    # Prepare data
    if col == "accumulated_distance":
        data_sleep = df_sleep_both[col].dropna()
        data_others = df_not_sleep[col].dropna()
        data_sleep = data_sleep[data_sleep<18]
        data_others = data_others[data_others<18]
    data_sleep = df_sleep_both[col].dropna()
    data_others = df_not_sleep[col].dropna()

    # Perform t-test
    t_stat, p_val = ttest_ind(data_sleep, data_others, equal_var=False, nan_policy='omit')
    
    # Plot violin plot
    sns.violinplot(
        data=[data_sleep, data_others],
        ax=ax,
        cut=0,
        inner="box",
        palette=["blue", "gray"]
    )
    
    # Format plot
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Sleep", "Others"], fontsize=20, fontname='Arial')
    ax.set_title(f"{col} Distribution")
    ax.set_ylabel(col, fontsize=20)
    ax.tick_params(axis='y', labelsize=18)
    
    # Show significance with horizontal bar
    if p_val < 0.05:
        # Define y position for the bar
        y_max = max(data_sleep.max(), data_others.max())
        y_min = min(data_sleep.min(), data_others.min())
        y_bar = y_max + 0.1 * (y_max - y_min)
        
        # Add bar
        ax.plot([0, 1], [y_bar, y_bar], color='black', linewidth=1.5)
        
        # Add asterisks based on p-value
        if p_val < 0.01:
            sig_label = "**"
        else:
            sig_label = "*"
        ax.text(0.5, y_bar + 0.005 * (y_max - y_min), sig_label, ha='center', va='bottom', fontsize=14, fontweight='bold')

# Adjust layout and show plot
plt.tight_layout()
plt.show()

np.unique(df_not_sleep['track_id'])
### Reversibility

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

def plot_event_triggered_average(df, events, column, time_window, dt=None, events2=None, shuffle=False):
    """
    Plots an event-triggered average for a specified column in df using absolute time 
    from the 'abs_start_time' column, using binned averaging (no interpolation) and 
    returns the aligned data matrix. In addition, the function can:
      (a) Accept a secondary event array (events2) to compare two conditions.
      (b) If shuffle=True, generate a randomized control event array (for the primary events)
          and plot its average in gray.
      (c) Perform a statistical test (per time bin) between the two groups, with FDR correction.
          For each time bin, if the difference is significant:
             - p < 0.05: a single black bar is drawn on top of the panel.
             - p < 0.01: a double black bar is drawn.
    
    Parameters
    ----------
    df : pandas.DataFrame
        The main DataFrame (e.g. df_clean) that must include at least:
          - 'abs_start_time': the start time of the binned entry (as datetime)
          - 'track_id'        : the track_id.
          - and the data column specified by `column`
    events : array-like or pandas.DataFrame
        Primary events for alignment. Each event must include:
            - a timestamp (absolute time as a pd.Timestamp) stored under 'timestamp'
            - an animal identifier stored under 'aruco_id'
        For example, events can be a DataFrame with columns "timestamp" and "aruco_id".
    column : str
        The name of the column in df to plot.
    time_window : list or tuple
        Two numbers (in seconds), e.g. [-5, 60], specifying the time window relative to the event.
    dt : float, optional
        The desired time resolution (in seconds) for the common time grid. If None,
        the original resolution (estimated from df) is used. If provided, it is forced to be an 
        integer multiple of the original resolution.
    events2 : array-like or pandas.DataFrame, optional
        A second set of events (with the same format as `events`) for comparison.
    shuffle : bool, optional
        If True, in addition to the primary event-triggered average, a randomized control
        event array (generated internally) is computed and overlaid on the same plot in gray.
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure.
    event_matrix : 2D numpy.ndarray
        Array of shape (n_events, n_time_points) for the primary events.
    common_time : 1D numpy.ndarray
        The common time vector (in seconds, relative to event time) used for binning.
    second_event_matrix : 2D numpy.ndarray or None
        The matrix for the comparison group (randomized control if shuffle=True, or the one 
        computed from events2), or None if no secondary group was provided.
    """
    # Check that we do not use shuffle and events2 simultaneously.
    if shuffle and events2 is not None:
        raise ValueError("Cannot use shuffle and secondary events simultaneously.")
    
    # --- Process the primary events ---
    if isinstance(events, pd.DataFrame):
        if not {'timestamp', 'aruco_id'}.issubset(events.columns):
            raise ValueError("Primary events must have 'timestamp' and 'aruco_id' columns.")
        event_times = np.array([pd.Timestamp(t).timestamp() for t in events['timestamp'].values])
        event_animals = events['aruco_id'].values
    else:
        events = np.asarray(events)
        if events.ndim != 2 or events.shape[1] < 2:
            raise ValueError("Primary events must be a 2D array-like with at least two columns: timestamp and aruco_id.")
        event_times = np.array([pd.Timestamp(t).timestamp() for t in events[:, 0]])
        event_animals = events[:, 1]
    n_events = len(event_times)
    
    # --- Estimate original dt from df ---
    dt_list = []
    for aruco, group in df.groupby('aruco_id'):
        times = group['abs_start_time'].astype(np.int64) / 1e9  # convert datetime to seconds
        times = np.sort(times)
        if len(times) > 1:
            dt_list.append(np.median(np.diff(times)))
    if len(dt_list) == 0:
        raise ValueError("Could not compute original dt from df; check 'abs_start_time' column.")
    dt_orig = np.median(dt_list)
    
    # --- Determine new dt resolution ---
    if dt is None:
        dt_new = dt_orig
    else:
        mult = max(1, round(dt / dt_orig))
        dt_new = mult * dt_orig
        if abs(dt_new - dt) > 1e-6:
            print(f"Desired dt ({dt}) adjusted to nearest multiple of original dt: {dt_new} seconds.")
    
    # --- Create common time vector (bin centers) ---
    common_time = np.arange(time_window[0], time_window[1] + dt_new/2, dt_new)
    n_time = len(common_time)
    
    # --- Define inner function to compute event matrix ---
    def compute_event_matrix(event_times_arr, event_animals_arr):
        matrix = []
        for i in tqdm(range(len(event_times_arr)), desc="Processing events"):
            ev_time = event_times_arr[i]
            ev_animal = event_animals_arr[i]
            # Select data for this animal and sort by absolute start time.
            animal_data = df[df['aruco_id'] == ev_animal].copy().sort_values('abs_start_time')
            times = (animal_data['abs_start_time'].astype(np.int64) / 1e9).to_numpy()
            # Take absolute values if desired.
            values = np.abs(animal_data[column].values)
            
            trace = np.empty(n_time)
            trace.fill(np.nan)
            for j, t_center in enumerate(common_time):
                bin_lower = ev_time + t_center - dt_new/2
                bin_upper = ev_time + t_center + dt_new/2
                left_idx = np.searchsorted(times, bin_lower, side='left')
                right_idx = np.searchsorted(times, bin_upper, side='right')
                if right_idx > left_idx:
                    trace[j] = np.mean(values[left_idx:right_idx])
                else:
                    trace[j] = np.nan
            matrix.append(trace)
        return np.array(matrix)
    
    # Compute the primary event matrix.
    event_matrix = compute_event_matrix(event_times, event_animals)
    mean_trace = np.nanmean(event_matrix, axis=0)
    counts = np.sum(~np.isnan(event_matrix), axis=0)
    sem_trace = np.nanstd(event_matrix, axis=0) / np.sqrt(counts)
    
    # --- Compute the comparison group matrix ---
    if shuffle:
        # Generate randomized control events.
        if isinstance(events, pd.DataFrame):
            orig_events_df = events.copy()
        else:
            orig_events_df = pd.DataFrame({
                'timestamp': pd.to_datetime(events[:, 0]),
                'aruco_id': event_animals
            })
        random_event_list = []
        for aruco, group in orig_events_df.groupby('aruco_id'):
            count = len(group)
            animal_data = df[df['aruco_id'] == aruco].copy().sort_values('abs_start_time')
            times_animal = animal_data['abs_start_time'].astype(np.int64) / 1e9
            T_min = times_animal.iloc[0]
            T_max = times_animal.iloc[-1]
            # Valid event times such that the entire window is within the recording.
            lower_bound = T_min - time_window[0]
            upper_bound = T_max - time_window[1]
            random_times = np.random.uniform(lower_bound, upper_bound, count)
            for t in random_times:
                random_event_list.append({
                    'timestamp': pd.to_datetime(t, unit='s'),
                    'aruco_id': aruco
                })
        random_events_df = pd.DataFrame(random_event_list)
        random_event_times = np.array([pd.Timestamp(t).timestamp() for t in random_events_df['timestamp'].values])
        random_event_animals = random_events_df['aruco_id'].values
        comp_event_matrix = compute_event_matrix(random_event_times, random_event_animals)
        comp_mean_trace = np.nanmean(comp_event_matrix, axis=0)
        comp_counts = np.sum(~np.isnan(comp_event_matrix), axis=0)
        comp_sem_trace = np.nanstd(comp_event_matrix, axis=0) / np.sqrt(comp_counts)
    elif events2 is not None:
        if isinstance(events2, pd.DataFrame):
            if not {'timestamp', 'aruco_id'}.issubset(events2.columns):
                raise ValueError("Secondary events must have 'timestamp' and 'aruco_id' columns.")
            event2_times = np.array([pd.Timestamp(t).timestamp() for t in events2['timestamp'].values])
            event2_animals = events2['aruco_id'].values
        else:
            events2 = np.asarray(events2)
            if events2.ndim != 2 or events2.shape[1] < 2:
                raise ValueError("Secondary events must be a 2D array-like with at least two columns: timestamp and animal id.")
            event2_times = np.array([pd.Timestamp(t).timestamp() for t in events2[:, 0]])
            event2_animals = events2[:, 1]
        comp_event_matrix = compute_event_matrix(event2_times, event2_animals)
        comp_mean_trace = np.nanmean(comp_event_matrix, axis=0)
        comp_counts = np.sum(~np.isnan(comp_event_matrix), axis=0)
        comp_sem_trace = np.nanstd(comp_event_matrix, axis=0) / np.sqrt(comp_counts)
    else:
        comp_event_matrix = None
    
    # --- Create the plot ---
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot primary event-triggered average.
    ax.plot(common_time, mean_trace, color='blue', lw=2, label='Primary Events')
    ax.fill_between(common_time, mean_trace - sem_trace, mean_trace + sem_trace, 
                    color='blue', alpha=0.3, label='Primary SEM')
    
    # Plot vertical line at time 0.
    ax.axvline(0, color='red', linestyle='--', label='Event time')
    
    # Plot comparison group (if available).
    if comp_event_matrix is not None:
        if shuffle:
            ax.plot(common_time, comp_mean_trace, color='gray', lw=2, label='Randomized Control')
            ax.fill_between(common_time, comp_mean_trace - comp_sem_trace, comp_mean_trace + comp_sem_trace,
                            color='gray', alpha=0.3, label='Randomized SEM')
        else:
            ax.plot(common_time, comp_mean_trace, color='orange', lw=2, label='Secondary Events')
            ax.fill_between(common_time, comp_mean_trace - comp_sem_trace, comp_mean_trace + comp_sem_trace,
                            color='orange', alpha=0.3, label='Secondary SEM')
    
    ax.set_xlabel('Time from event (s)', fontsize=20)
    ax.set_ylabel(column, fontsize=20)
    ax.set_title(f'Event-triggered average of {column}')
    ax.tick_params(axis='y', labelsize=18)
    ax.tick_params(axis='x', labelsize=18)
    #ax.legend()
    
    # --- Statistical testing between the two groups ---
    # We assume that either shuffle is True or events2 is provided (and not both).
    if comp_event_matrix is not None:
        # For each time bin, perform a two-sample t-test between the two groups.
        pvals = []
        for j in range(n_time):
            group1 = event_matrix[:, j]
            group2 = comp_event_matrix[:, j]
            # Remove NaN values.
            group1 = group1[~np.isnan(group1)]
            group2 = group2[~np.isnan(group2)]
            if (len(group1) < 2) or (len(group2) < 2):
                pvals.append(1.0)
            else:
                # Use Welch's t-test (assuming unequal variances).
                stat, p = ttest_ind(group1, group2, equal_var=False, nan_policy='omit')
                pvals.append(p)
        pvals = np.array(pvals)
        # Apply FDR correction (Benjamini–Hochberg)
        reject, pvals_corrected, _, _ = multipletests(pvals, alpha=0.05, method='fdr_bh')
        
        # Now add significance bars on top of the panel.
        # Get current y-axis limits.
        ymin, ymax = ax.get_ylim()
        # Define vertical positions for significance bars.
        # We'll use one bar (single) for corrected p < 0.05 and two bars (double) for corrected p < 0.01.
        bar_height = 0.05 * (ymax - ymin)
        y_single = ymax - bar_height
        y_double1 = ymax - bar_height
        y_double2 = ymax - 2*bar_height
        
        # For each bin, if significant, draw a horizontal line spanning the bin width.
        for j, p_corr in enumerate(pvals_corrected):
            if p_corr < 0.01:
                # Double bar: draw two parallel lines.
                x_start = common_time[j] - dt_new/2
                x_end   = common_time[j] + dt_new/2
                ax.hlines(y_double1, x_start, x_end, colors='black', linewidth=2)
                ax.hlines(y_double2, x_start, x_end, colors='black', linewidth=2)
            elif p_corr < 0.05:
                x_start = common_time[j] - dt_new/2
                x_end   = common_time[j] + dt_new/2
                ax.hlines(y_single, x_start, x_end, colors='black', linewidth=2)
    
    plt.tight_layout()
    plt.show()
    
    return fig, event_matrix, common_time, comp_event_matrix


def create_sleep_init_event(df):
    """
    Create a DataFrame of sleep initiation events by detecting transitions
    from False to True in the 'sleep' column using absolute time (abs_start_time),
    while enforcing a refractory period of 1 minute between registered events.
    
    This function assumes that 'abs_start_time' is already in datetime format.
    
    Parameters
    ----------
    df : pandas.DataFrame
        The input DataFrame (e.g. df_clean) that must include at least:
           - 'aruco_id'        : animal identifier
           - 'abs_start_time': the start time of the binned entry (as datetime)
           - 'sleep'         : boolean column, where True indicates sleep state.
    
    Returns
    -------
    sleep_init_event : pandas.DataFrame
        A DataFrame with columns:
           - 'timestamp': the absolute time (as a pd.Timestamp) when sleep state is initiated.
           - 'aruco_id'   : the corresponding aruco_id.
    """
    event_list = []
    refractory_seconds = 60  # 1 minute refractory period

    # Process each animal separately.
    for aruco, group in df.groupby('aruco_id'):
        # Sort by time.
        group = group.sort_values('abs_start_time').copy()
        group['prev_sleep'] = group['sleep'].shift(1, fill_value=False)
        # Detect transitions from False to True.
        transitions = group[(group['prev_sleep'] == False) & (group['sleep'] == True)]
        
        last_event_time = None
        # Process transitions in time order.
        for _, row in transitions.iterrows():
            current_time = row['abs_start_time']
            # Register event if no previous event has been registered,
            # or if current event is at least 60 seconds after the last event.
            if last_event_time is None or (current_time - last_event_time).total_seconds() >= refractory_seconds:
                event_list.append({
                    'timestamp': current_time,  # Already a pd.Timestamp.
                    'aruco_id': aruco
                })
                last_event_time = current_time  # Update the last registered event time.
    
    sleep_init_event = pd.DataFrame(event_list)
    return sleep_init_event

# kokokara

# 1. Create the sleep initiation events DataFrame.
sleep_init_event = create_sleep_init_event(df_clean)
print("Sleep initiation events (first few rows):")
print(sleep_init_event.head())

# 2. Use the sleep initiation events to compute and plot an event-triggered average.
#    For example, plot the event-triggered average of 'accumulated_distance' with a time window of [-5, 60] seconds.
fig, event_matrix, common_time, _ = plot_event_triggered_average(
    df_clean, 
    sleep_init_event, 
    column='accumulated_distance', 
    time_window=[-60, 200],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=True
)
fig.savefig("../data/results/figures/Manual_sleep_classification/recovery_from_sleep.pdf")
### Less reaction to external stimulus
def get_tracks_files_info(camera, base_dir):
    import os
    import re
    from datetime import datetime, timedelta

    tracks_dir = os.path.join(base_dir, camera, 'refined')
    tracks_files_info = []

    for filename in os.listdir(tracks_dir):
        if filename.endswith('.npy'):
            # Adjust the regex to match your filename pattern
            match = re.search(r'start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})', filename)
            if match:
                timestamp_str = match.group(1)
                start_time = datetime.strptime(timestamp_str, '%Y-%m-%d-%H-%M-%S')
                # Assuming each tracks file covers a 30-minute duration
                end_time = start_time + timedelta(minutes=30)
                tracks_files_info.append({
                    'start_time': start_time,
                    'end_time': end_time,
                    'filename': os.path.join(tracks_dir, filename)
                })
            else:
                print(f"Could not parse timestamp from filename: {filename}")
    # Sort the list by start_time
    tracks_files_info.sort(key=lambda x: x['start_time'])
    return tracks_files_info
import numpy as np
from scipy.interpolate import interp1d
def _legacy_interpolate_missing_data(tracks, body_parts_to_interpolate=[0, 2]):
    import numpy as np
    from scipy.interpolate import interp1d

    num_animals, num_positions, num_body_parts, num_time_points = tracks.shape

    for track_id in range(num_animals):
        for part_id in body_parts_to_interpolate:
            for axis in range(num_positions):  # 0 for x, 1 for y
                coords = tracks[track_id, axis, part_id, :]
                # Find indices where data is not NaN
                valid_indices = ~np.isnan(coords)
                if valid_indices.any():
                    valid_times = np.where(valid_indices)[0]
                    valid_coords = coords[valid_indices]
                    # Create an interpolation function
                    f = interp1d(valid_times, valid_coords, bounds_error=False, fill_value="extrapolate")
                    # Interpolate the missing data
                    interpolated_coords = f(np.arange(num_time_points))
                    # Update the tracks data with interpolated values
                    tracks[track_id, axis, part_id, :] = interpolated_coords
                else:
                    # If all data is missing, fill with zeros or a default value
                    tracks[track_id, axis, part_id, :] = 0
    return tracks

def interpolate_missing_data(tracks, body_parts_to_interpolate):
    """
    Interpolate missing data for specified body parts if there are at least two valid entries.
    tracks: numpy array with shape (num_animals, num_coordinates, num_body_parts, num_frames)
    body_parts_to_interpolate: list of indices for the body parts to process.
    """
    num_animals, num_coords, num_body_parts, num_frames = tracks.shape
    # Loop over each animal and each specified body part
    for track_id in range(num_animals):
        for bp in body_parts_to_interpolate:
            # Extract the coordinate time series for this body part.
            # Assume the two coordinates are in order (x, y) at index 0 and 1.
            coords = tracks[track_id, :, bp, :]  # shape: (2, num_frames)
            # Identify frames where both coordinates are not NaN.
            valid_mask = ~np.isnan(coords[0, :]) & ~np.isnan(coords[1, :])
            valid_times = np.where(valid_mask)[0]
            if valid_times.size < 2:
                # Not enough data to interpolate for this body part.
                # You could leave the data as is or set all missing values to NaN explicitly.
                # Here we simply continue without interpolation.
                continue
            # Interpolate x and y separately.
            for coord_idx in range(2):
                valid_values = coords[coord_idx, valid_mask]
                # Create an interpolator.
                f = interp1d(valid_times, valid_values, bounds_error=False, fill_value="extrapolate")
                # Fill in missing values.
                missing_idx = np.where(~valid_mask)[0]
                if missing_idx.size > 0:
                    coords[coord_idx, missing_idx] = f(missing_idx)
            # Save the interpolated coordinates back.
            tracks[track_id, :, bp, :] = coords
    return tracks


def is_point_near_line_segment(point, A, B, threshold):
    # Vector from A to B
    AB = B - A
    # Vector from A to point
    AP = point - A
    # Compute the projection scalar
    t = np.dot(AP, AB) / np.dot(AB, AB)
    # Clamp t to the range [0,1] to stay within the segment
    t = max(0, min(1, t))
    # Find the closest point on the segment to the point
    closest_point = A + t * AB
    # Compute the distance from the point to the closest point on the segment
    return distance(point, closest_point) <= threshold

def distance(p1, p2):
    return np.linalg.norm(p1 - p2)
def detect_proximity_events_bodyline(tracks, track_id, time_points=None, width=50):
    num_animals, num_positions, num_body_parts, num_time_points = tracks.shape
    proximity_timepoints = []

    if time_points is None:
        time_points = range(num_time_points)

    for t in time_points:
        if t < 0 or t >= num_time_points:
            continue  # Skip invalid frame indices

        # Get the specific animal's body part positions (body parts 0 and 2)
        #print("detect_proximity_event_loop started")
        specific_parts = {}
        missing_data = False
        for part_id in [0, 2, 3, 4, 5, 6, 7]:
            coords = tracks[track_id, :, part_id, t]
            if np.isnan(coords).any():
                missing_data = True
                break
            specific_parts[part_id] = coords
        if missing_data:
            #print("missiong_data")
            continue  # Skip time points with missing data
            
        line_segments = [
            (specific_parts[0], specific_parts[4]),
            (specific_parts[4], specific_parts[5]),
            (specific_parts[0], specific_parts[6]),
            (specific_parts[6], specific_parts[7])
        ]


        A = specific_parts[0]  # Position of body part 0
        B = specific_parts[2]  # Position of body part 2

        # Compute length of vector from A to B
        AB = B - A
        L = np.linalg.norm(AB)
        if L == 0:
            continue  # Skip if length is zero

        # Width of the rectangle (50 pixels)
        rect_width = width

        # Check other animals
        overlap_found = False
        for other_track_idx in range(num_animals):
            if other_track_idx == track_id:
                #print("checking the same animal")
                continue
            for body_part_idx in range(num_body_parts):
                other_coords = tracks[other_track_idx, :, body_part_idx, t]
                if np.isnan(other_coords).any():
                    #print("NaN included")
                    continue
                # Check if point is inside rectangle
                if is_point_near_line_segment(other_coords, A, B, rect_width):
                    proximity_timepoints.append(t)
                    overlap_found = True
                    #print(f"overlap_found animal_is: {track_id} and {other_track_idx}")
                    break  # Overlap found
                # Check line segment overlap
                for C, D in line_segments:
                    if is_point_near_line_segment(other_coords, C, D, 5):
                        proximity_timepoints.append(t)
                        overlap_found = True
                        break
            if overlap_found:
                break  # Break if overlap detected

    return proximity_timepoints

import os
import numpy as np
import pandas as pd
from datetime import timedelta
from tqdm import tqdm
import concurrent.futures

# Global cache for tracks in each process (each process will have its own copy)
_tracks_cache = {}

def process_proximity_row(row, tracks_files_info, base_dir, FRAME_RATE):
    """
    Process one row (as a dict) from the filtered data_of_interest.
    This function performs steps 6a–6e from your original function:
      - It identifies the appropriate .npy track file (using tracks_files_info)
      - Loads (and caches) the tracks data
      - Converts the absolute time interval into frame indices
      - Calls detect_proximity_events_bodyline to detect proximity timepoints
      - Returns a list of dictionaries (one for each detected proximity event)
    
    Parameters
    ----------
    row : dict
        A dictionary representation of one row from data_of_interest. It must contain at least:
          - 'camera'
          - 'aruco_id'
          - 'track_id'
          - 'timestamp' (a pd.Timestamp)
          - 'abs_start_time' (a pd.Timestamp)
          - 'abs_end_time' (a pd.Timestamp)
    tracks_files_info : dict
        Mapping from camera to a list of track-file info dictionaries (obtained from get_tracks_files_info).
    base_dir : str
        Base directory for the tracks files.
    FRAME_RATE : int or float
        Frame rate of the video (e.g., 28).
    
    Returns
    -------
    results : list of dict
        A list of proximity event dictionaries for this row.
    """
    results = []
    camera = row['camera']
    aruco_id_row = int(row['aruco_id'])
    track_id = int(row['track_id'])
    abs_start_time = row['abs_start_time']
    abs_end_time = row['abs_end_time']
    
    # (6a) Find the track file covering abs_start_time for this camera.
    tracks_file = None
    snippet_start_time = None
    track_info_list = tracks_files_info.get(camera, [])
    for info in track_info_list:
        st = info['start_time']
        en = info['end_time']
        if st <= abs_start_time < en:
            tracks_file = info['filename']
            snippet_start_time = st
            break
    if not tracks_file:
        return results  # No matching track file
    
    # (6b) Load tracks from file (use per-process cache)
    tracks_key = (camera, tracks_file)
    if tracks_key not in _tracks_cache:
        if os.path.exists(tracks_file):
            tracks_data = np.load(tracks_file)
            # Assume interpolate_missing_data is defined elsewhere
            tracks_data = interpolate_missing_data(tracks_data, body_parts_to_interpolate=[0, 2])
            _tracks_cache[tracks_key] = tracks_data
        else:
            return results
    else:
        tracks_data = _tracks_cache[tracks_key]
    
    total_frames = tracks_data.shape[3]
    
    # (6c) Convert absolute times to frame indices relative to snippet_start_time
    frame_start = int((abs_start_time - snippet_start_time).total_seconds() * FRAME_RATE)
    frame_end   = int((abs_end_time - snippet_start_time).total_seconds() * FRAME_RATE)
    if frame_start < 0:
        frame_start = 0
    if frame_end >= total_frames:
        frame_end = total_frames - 1
    if frame_start > frame_end:
        return results
    
    # (6d) Build time_points as a range of frames
    time_points = range(frame_start, frame_end + 1)
    
    # (6e) Detect proximity events using detect_proximity_events_bodyline
    try:
        proximity_timepoints = detect_proximity_events_bodyline(tracks_data, track_id, time_points=time_points)
        if proximity_timepoints:
            for pt in proximity_timepoints:
                # Calculate offset in seconds relative to the snippet's start frame
                proximity_sec_offset = (pt - frame_start) / FRAME_RATE
                results.append({
                    'camera': camera,
                    'aruco_id': aruco_id_row,
                    'track_id': track_id,
                    'timestamp': row['timestamp'],
                    'abs_start_time': abs_start_time,
                    'abs_end_time': abs_end_time,
                    'proximity_frame': pt,
                    'proximity_sec_offset': proximity_sec_offset
                })
    except Exception as e:
        # Optionally log error message
        # For parallel processing, printing might be limited
        pass
    
    return results

def process_proximity_events(df_clean, aruco_id=None, start_time=None, end_time=None):
    """
    Modified version that uses absolute timestamps (abs_start_time, abs_end_time)
    to determine frame ranges, instead of the local half-second bin approach.
    This version parallelizes the per-row processing using ProcessPoolExecutor and
    shows progress via tqdm.
    
    Parameters
    ----------
    df_clean : pandas.DataFrame
        The main DataFrame that must include at least the following columns:
          - 'camera'
          - 'aruco_id'
          - 'track_id'
          - 'timestamp' (as a string or pd.Timestamp)
          - 'abs_start_time' (as pd.Timestamp)
          - 'abs_end_time' (as pd.Timestamp)
    aruco_id : int, optional
        If provided, only rows with this aruco_id are processed.
    start_time : datetime, optional
        Only process rows with 'timestamp' >= start_time.
    end_time : datetime, optional
        Only process rows with 'timestamp' <= end_time.
    
    Returns
    -------
    proximity_df : pandas.DataFrame
        DataFrame of detected proximity events.
    """
    FRAME_RATE = 28  # FPS
    base_dir = r"data/30min_segments/"
    
    # 1) Filter data by aruco_id and time range.
    data_of_interest = df_clean.copy()
    if aruco_id is not None:
        data_of_interest = data_of_interest[data_of_interest['aruco_id'] == aruco_id]
    
    # Ensure timestamp is in datetime (and remove timezone information)
    data_of_interest['timestamp'] = pd.to_datetime(data_of_interest['timestamp']).dt.tz_localize(None)
    
    if start_time is not None:
        data_of_interest = data_of_interest[data_of_interest['timestamp'] >= start_time]
    if end_time is not None:
        data_of_interest = data_of_interest[data_of_interest['timestamp'] <= end_time]
    
    if data_of_interest.empty:
        print("No data to process within specified time range.")
        return pd.DataFrame()
    
    # 2) Sort rows by timestamp.
    data_of_interest = data_of_interest.sort_values(by='timestamp')
    
    # 3) Build mapping from camera -> list of track-file info.
    cameras = data_of_interest['camera'].unique()
    tracks_files_info = {}
    for cam in cameras:
        tracks_files_info[cam] = get_tracks_files_info(cam, base_dir)
    
    # 4) Prepare rows as a list of dictionaries.
    rows = data_of_interest.to_dict(orient='records')
    
    # 5) Process rows in parallel.
    results = []
    with concurrent.futures.ProcessPoolExecutor() as executor:
        # Submit one task per row.
        futures = {executor.submit(process_proximity_row, row, tracks_files_info, base_dir, FRAME_RATE): row for row in rows}
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing rows"):
            res = future.result()
            if res:
                results.extend(res)
    
    # 6) Combine results into a DataFrame.
    proximity_df = pd.DataFrame(results)
    if not proximity_df.empty and 'abs_start_time' in proximity_df.columns:
        proximity_df['abs_proximity_time'] = (
            proximity_df['abs_start_time'] 
            + pd.to_timedelta(proximity_df['proximity_sec_offset'], unit='s')
        )
    else:
        proximity_df['abs_proximity_time'] = pd.NaT
    
    return proximity_df

# Define the time window of interest.
specific_start_time = datetime.strptime("2024-01-17-11-00-00", '%Y-%m-%d-%H-%M-%S')
specific_end_time   = datetime.strptime("2024-01-17-16-00-00", '%Y-%m-%d-%H-%M-%S')

# --- Process proximity events for sleep state ---
# Get unique aruco_ids from the sleep data
aruco_ids_sleep = df_sleep_both['aruco_id'].unique()

sleep_proximity_list = []
for aruco in aruco_ids_sleep:
    print(f"Processing aruco_id {aruco} for sleep state...")
    prox_df = process_proximity_events(
        df_sleep_both,
        aruco_id=aruco,
        start_time=specific_start_time,
        end_time=specific_end_time
    )
    # Only add non-empty results
    if not prox_df.empty:
        sleep_proximity_list.append(prox_df)

# Concatenate all sleep state proximity events into one dataframe
if sleep_proximity_list:
    proximity_df_sleep_all = pd.concat(sleep_proximity_list, ignore_index=True)
else:
    proximity_df_sleep_all = pd.DataFrame()

# Add a column to mark the state
proximity_df_sleep_all['state'] = 'sleep'

# --- Process proximity events for non-sleep state ---
# Get unique aruco_ids from the non-sleep data
aruco_ids_notsleep = df_not_sleep['aruco_id'].unique()

notsleep_proximity_list = []
for aruco in aruco_ids_notsleep:
    print(f"Processing aruco_id {aruco} for non-sleep state...")
    prox_df = process_proximity_events(
        df_not_sleep,
        aruco_id=aruco,
        start_time=specific_start_time,
        end_time=specific_end_time
    )
    if not prox_df.empty:
        notsleep_proximity_list.append(prox_df)

if notsleep_proximity_list:
    proximity_df_notsleep_all = pd.concat(notsleep_proximity_list, ignore_index=True)
else:
    proximity_df_notsleep_all = pd.DataFrame()

proximity_df_notsleep_all['state'] = 'not_sleep'

# --- Combine the two sets of proximity events into one DataFrame ---
combined_proximity_df = pd.concat(
    [proximity_df_sleep_all, proximity_df_notsleep_all],
    ignore_index=True
)

# Optional: display a summary
print("Combined proximity events for all aruco_ids:")
print(combined_proximity_df.head())

# --- Extract event arrays for use with plot_event_triggered_average ---
# For the sleep state (if needed separately)
sleep_event_array = proximity_df_sleep_all[['abs_proximity_time', 'aruco_id']].copy()
sleep_event_array = sleep_event_array.rename(columns={'abs_proximity_time': 'timestamp'})
#sleep_event_array = sleep_event_array.rename(columns={'track_id': 'animal'})

# For the non-sleep state (if needed separately)
not_sleep_event_array = proximity_df_notsleep_all[['abs_proximity_time', 'aruco_id']].copy()
not_sleep_event_array = not_sleep_event_array.rename(columns={'abs_proximity_time': 'timestamp'})
#not_sleep_event_array = not_sleep_event_array.rename(columns={'animal_id': 'animal'})

def filter_events_refractory(df_events, refractory_seconds=10, time_col='timestamp'):
    """
    Filters events so that for each animal (if the column 'animal' is present),
    successive events are at least refractory_seconds apart.
    
    This function is compatible with event arrays generated from either sleep state
    transitions or proximity events.
    
    Parameters
    ----------
    df_events : pandas.DataFrame
        DataFrame that must include at least:
          - time_col: event time as a pd.Timestamp (default: "timestamp")
          - 'aruco_id': animal identifier (if multiple animals exist; otherwise the entire DataFrame is processed together)
    refractory_seconds : float, optional
        The minimum allowed time difference (in seconds) between successive events.
        Default is 10 seconds.
    time_col : str, optional
        The column name that contains the event time.
        Default is "timestamp".
    
    Returns
    -------
    filtered_df : pandas.DataFrame
        A DataFrame containing only events that are at least refractory_seconds apart.
    """
    filtered_list = []
    
    # If 'aruco_id' column is present, process events separately per animal;
    # otherwise, treat the entire DataFrame as one group.
    if 'aruco_id' in df_events.columns:
        groups = df_events.groupby('aruco_id')
    else:
        groups = [(None, df_events)]
    
    for aruco, group in groups:
        # Sort events by the specified time column
        group_sorted = group.sort_values(time_col)
        last_event_time = None
        for idx, row in group_sorted.iterrows():
            # Ensure the time is a pd.Timestamp
            current_time = row[time_col]
            if not isinstance(current_time, pd.Timestamp):
                current_time = pd.Timestamp(current_time)
            # Accept the event if either it's the first event or it's at least refractory_seconds later
            if last_event_time is None or (current_time - last_event_time).total_seconds() >= refractory_seconds:
                filtered_list.append(row)
                last_event_time = current_time
                
    filtered_df = pd.DataFrame(filtered_list).reset_index(drop=True)
    return filtered_df

# --- Example usage ---

# For sleep events (e.g. sleep_event_array)
filtered_sleep_event_array = filter_events_refractory(sleep_event_array, refractory_seconds=10, time_col='timestamp')
print("Filtered Sleep Events:")
print(filtered_sleep_event_array.head())

# For proximity events (e.g. not_sleep_event_array)
filtered_not_sleep_event_array = filter_events_refractory(not_sleep_event_array, refractory_seconds=10, time_col='timestamp')
print("Filtered Proximity (Non-sleep) Events:")
print(filtered_not_sleep_event_array.head())


fig, event_matrix, common_time, second_event_matrix = plot_event_triggered_average(
    df_clean, 
    filtered_sleep_event_array, 
    column='accumulated_distance', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False,
    events2=filtered_not_sleep_event_array
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list

# -------------------------
# 1. Remove rows that contain any NaN values
# -------------------------
clean_event_matrix = event_matrix[~np.isnan(event_matrix).any(axis=1)]
clean_second_event_matrix = second_event_matrix[~np.isnan(second_event_matrix).any(axis=1)]

# -------------------------
# 2. Apply hierarchical clustering to each matrix
#    Here we use Ward’s method.
# -------------------------
# For primary event matrix:
Z1 = linkage(clean_event_matrix, method='ward')
order1 = leaves_list(Z1)
ordered_event_matrix = clean_event_matrix[order1, :]

# For secondary event matrix:
Z2 = linkage(clean_second_event_matrix, method='ward')
order2 = leaves_list(Z2)
ordered_second_event_matrix = clean_second_event_matrix[order2, :]

# -------------------------
# 3. Specify color bar range
# -------------------------
color_vmin = 0    # Set the minimum value for the color scale.
color_vmax = 0.3  # Set the maximum value for the color scale.
# Adjust these values as needed for your data.

# -------------------------
# 4. Plot heatmaps with common_time as the x-axis and specified color range
# -------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# For primary event matrix:
ax = axes[0]
sns.heatmap(ordered_event_matrix, ax=ax, cmap='viridis', cbar=True, vmin=color_vmin, vmax=color_vmax)
ax.set_title("Primary Event Matrix (Cluster Ordered)")
ax.set_xlabel("Time from event (s)")
ax.set_ylabel("Events")
num_bins = len(common_time)
ax.set_xticks(np.arange(num_bins) + 0.5)
ax.set_xticklabels(np.round(common_time, 2), rotation=45, ha='right')

# For secondary event matrix:
ax2 = axes[1]
sns.heatmap(ordered_second_event_matrix, ax=ax2, cmap='viridis', cbar=True, vmin=color_vmin, vmax=color_vmax)
ax2.set_title("Secondary Event Matrix (Cluster Ordered)")
ax2.set_xlabel("Time from event (s)")
ax2.set_ylabel("Events")
ax2.set_xticks(np.arange(num_bins) + 0.5)
ax2.set_xticklabels(np.round(common_time, 2), rotation=45, ha='right')

plt.tight_layout()
plt.show()


df_clean.columns
fig, event_matrix, common_time, second_event_matrix = plot_event_triggered_average(
    df_clean, 
    filtered_sleep_event_array, 
    column='avg_angular_velocity', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False,
    events2=filtered_not_sleep_event_array
)

df_clean['total_angular_movement'] = np.abs(df_clean['avg_angular_velocity_A']) + np.abs(df_clean['avg_angular_velocity_B'])+np.abs(df_clean['avg_angular_velocity_C'])+np.abs(df_clean['avg_angular_velocity_D']) 
fig, event_matrix, common_time, second_event_matrix = plot_event_triggered_average(
    df_clean, 
    filtered_sleep_event_array, 
    column='total_angular_movement', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False,
    events2=filtered_not_sleep_event_array
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list

# -------------------------
# 1. Remove rows that contain any NaN values
# -------------------------
clean_event_matrix = event_matrix[~np.isnan(event_matrix).any(axis=1)]
clean_second_event_matrix = second_event_matrix[~np.isnan(second_event_matrix).any(axis=1)]

# -------------------------
# 2. Apply hierarchical clustering to each matrix
#    Here we use Ward’s method.
# -------------------------
# For primary event matrix:
Z1 = linkage(clean_event_matrix, method='ward')
order1 = leaves_list(Z1)
ordered_event_matrix = clean_event_matrix[order1, :]

# For secondary event matrix:
Z2 = linkage(clean_second_event_matrix, method='ward')
order2 = leaves_list(Z2)
ordered_second_event_matrix = clean_second_event_matrix[order2, :]

# -------------------------
# 3. Specify color bar range
# -------------------------
color_vmin = 0    # Set the minimum value for the color scale.
color_vmax = 10  # Set the maximum value for the color scale.
# Adjust these values as needed for your data.

# -------------------------
# 4. Plot heatmaps with common_time as the x-axis and specified color range
# -------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# For primary event matrix:
ax = axes[0]
sns.heatmap(ordered_event_matrix, ax=ax, cmap='viridis', cbar=True, vmin=color_vmin, vmax=color_vmax)
ax.set_title("Primary Event Matrix (Cluster Ordered)")
ax.set_xlabel("Time from event (s)")
ax.set_ylabel("Events")
num_bins = len(common_time)
ax.set_xticks(np.arange(num_bins) + 0.5)
ax.set_xticklabels(np.round(common_time, 2), rotation=45, ha='right')

# For secondary event matrix:
ax2 = axes[1]
sns.heatmap(ordered_second_event_matrix, ax=ax2, cmap='viridis', cbar=True, vmin=color_vmin, vmax=color_vmax)
ax2.set_title("Secondary Event Matrix (Cluster Ordered)")
ax2.set_xlabel("Time from event (s)")
ax2.set_ylabel("Events")
ax2.set_xticks(np.arange(num_bins) + 0.5)
ax2.set_xticklabels(np.round(common_time, 2), rotation=45, ha='right')

plt.tight_layout()
plt.show()


from tqdm import tqdm

def filter_events_by_mean_accumulated_distance(df, events, time_window=(-2, 0), 
                                               min_mean=None, max_mean=None):
    """
    For each event in `events`, compute the mean of "accumulated_distance" in the time window
    relative to the event time (default is from -2 to 0 sec). Then, optionally filter the events
    based on minimum and/or maximum thresholds on that mean value.
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing at least the following columns:
          - 'abs_start_time': the absolute timestamp of each entry (pd.Timestamp)
          - 'animal': the animal identifier
          - 'accumulated_distance': the value to average
    events : pandas.DataFrame
        DataFrame of events with at least:
          - 'timestamp': event time as pd.Timestamp
          - 'animal': animal identifier
    time_window : tuple of two numbers, optional
        The time window (in seconds, relative to the event) over which to compute the mean.
        Default is (-2, 0), meaning from event time minus 2 seconds up to the event time.
    min_mean : float, optional
        If provided, only events with a mean accumulated_distance >= min_mean are kept.
    max_mean : float, optional
        If provided, only events with a mean accumulated_distance <= max_mean are kept.
    
    Returns
    -------
    filtered_events : pandas.DataFrame
        A copy of the original events DataFrame that has been augmented with a new column 
        "mean_accumulated_distance" and then filtered (if criteria are provided).
    """
    # Copy events so that we do not modify the original DataFrame.
    events = events.copy()
    
    # Prepare a list to store computed mean values.
    mean_values = []
    
    # Define the time offsets.
    start_offset, end_offset = time_window  # e.g., (-2, 0)
    
    # Loop over each event.
    # (Using tqdm for progress display; if the events DataFrame is small, you can remove tqdm.)
    for idx, row in tqdm(events.iterrows(), total=len(events), desc="Filtering events"):
        # Get event time and animal id.
        event_time = row['timestamp']
        aruco_id = row['aruco_id']
        
        # Ensure event_time is a pd.Timestamp.
        if not isinstance(event_time, pd.Timestamp):
            event_time = pd.to_datetime(event_time)
        
        # Compute the time window boundaries (in absolute time).
        window_start = event_time + pd.Timedelta(seconds=start_offset)
        window_end   = event_time + pd.Timedelta(seconds=end_offset)
        
        # Select data from df for the same animal and within the specified time window.
        # (Assuming df['abs_start_time'] is of type pd.Timestamp.)
        mask = (
            (df['aruco_id'] == aruco_id) &
            (df['abs_start_time'] >= window_start) &
            (df['abs_start_time'] <= window_end)
        )
        window_data = df.loc[mask, 'accumulated_distance']
        
        # Compute the mean; if no data is found, set the mean to NaN.
        if not window_data.empty:
            mean_val = window_data.mean()
        else:
            mean_val = float('nan')
        mean_values.append(mean_val)
    
    # Add the computed means to the events DataFrame.
    events['mean_accumulated_distance'] = mean_values
    
    # Optionally filter by provided criteria.
    if min_mean is not None:
        events = events[events['mean_accumulated_distance'] >= min_mean]
    if max_mean is not None:
        events = events[events['mean_accumulated_distance'] <= max_mean]
    
    # Reset index and return.
    events = events.reset_index(drop=True)
    return events



baseline_filtered_not_sleep_events = filter_events_by_mean_accumulated_distance(
    df_clean, 
    filtered_not_sleep_event_array, 
    time_window=(-2, 0),
    min_mean=None,   # you can specify a minimum threshold if desired
    max_mean=0.05 # you can specify a maximum threshold if desired
)

print("Filtered sleep events with computed mean accumulated_distance:")
print(baseline_filtered_not_sleep_events)


baseline_filtered_sleep_events = filter_events_by_mean_accumulated_distance(
    df_clean, 
    filtered_sleep_event_array, 
    time_window=(-2, 0),
    min_mean=None,   # you can specify a minimum threshold if desired
    max_mean=0.05    # you can specify a maximum threshold if desired
)

print("Filtered sleep events with computed mean accumulated_distance:")
print(baseline_filtered_sleep_events)
fig, event_matrix, common_time, second_event_matrix = plot_event_triggered_average(
    df_clean, 
    baseline_filtered_sleep_events, 
    column='accumulated_distance', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False,
    events2=baseline_filtered_not_sleep_events
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list

# -------------------------
# 1. Remove rows that contain any NaN values
# -------------------------
clean_event_matrix = event_matrix[~np.isnan(event_matrix).any(axis=1)]
clean_second_event_matrix = second_event_matrix[~np.isnan(second_event_matrix).any(axis=1)]

# -------------------------
# 2. Apply hierarchical clustering to each matrix
#    Here we use Ward’s method.
# -------------------------
# For primary event matrix:
Z1 = linkage(clean_event_matrix, method='ward')
order1 = leaves_list(Z1)
ordered_event_matrix = clean_event_matrix[order1, :]

# For secondary event matrix:
Z2 = linkage(clean_second_event_matrix, method='ward')
order2 = leaves_list(Z2)
ordered_second_event_matrix = clean_second_event_matrix[order2, :]

# -------------------------
# 3. Specify color bar range
# -------------------------
color_vmin = 0    # Set the minimum value for the color scale.
color_vmax = 1  # Set the maximum value for the color scale.
# Adjust these values as needed for your data.

# -------------------------
# 4. Plot heatmaps with common_time as the x-axis and specified color range
# -------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# For primary event matrix:
ax = axes[0]
sns.heatmap(ordered_event_matrix, ax=ax, cmap='viridis', cbar=True, vmin=color_vmin, vmax=color_vmax)
ax.set_title("Sleep Event Matrix (Cluster Ordered)")
ax.set_xlabel("Time from event (s)")
ax.set_ylabel("Events")
num_bins = len(common_time)
ax.set_xticks(np.arange(num_bins) + 0.5)
ax.set_xticklabels(np.round(common_time, 2), rotation=45, ha='right')

# For secondary event matrix:
ax2 = axes[1]
sns.heatmap(ordered_second_event_matrix, ax=ax2, cmap='viridis', cbar=True, vmin=color_vmin, vmax=color_vmax)
ax2.set_title("Non-sleep Event Matrix (Cluster Ordered)")
ax2.set_xlabel("Time from event (s)")
ax2.set_ylabel("Events")
ax2.set_xticks(np.arange(num_bins) + 0.5)
ax2.set_xticklabels(np.round(common_time, 2), rotation=45, ha='right')

plt.tight_layout()
plt.show()

# baseline_filtered_sleep_events
fig, event_matrix, common_time, second_event_matrix = plot_event_triggered_average(
    df_clean, 
    baseline_filtered_sleep_events, 
    column='avg_angular_velocity', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False,
    events2=baseline_filtered_not_sleep_events
)
fig, event_matrix, common_time, second_event_matrix = plot_event_triggered_average(
    df_clean, 
    baseline_filtered_sleep_events, 
    column='Total angular movement (rad/sec)', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False,
    events2=baseline_filtered_not_sleep_events
)
fig.savefig("../data/results/figures/response_to_external_stimulus.pdf")
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list

# -------------------------
# 1. Remove rows that contain any NaN values
# -------------------------
clean_event_matrix = event_matrix[~np.isnan(event_matrix).any(axis=1)]
clean_second_event_matrix = second_event_matrix[~np.isnan(second_event_matrix).any(axis=1)]

# -------------------------
# 2. Apply hierarchical clustering to each matrix
#    Here we use Ward’s method.
# -------------------------
# For primary event matrix:
Z1 = linkage(clean_event_matrix, method='ward')
order1 = leaves_list(Z1)
ordered_event_matrix = clean_event_matrix[order1, :]

# For secondary event matrix:
Z2 = linkage(clean_second_event_matrix, method='ward')
order2 = leaves_list(Z2)
ordered_second_event_matrix = clean_second_event_matrix[order2, :]

# -------------------------
# 3. Specify color bar range
# -------------------------
color_vmin = 0    # Set the minimum value for the color scale.
color_vmax = 15  # Set the maximum value for the color scale.
# Adjust these values as needed for your data.

# -------------------------
# 4. Plot heatmaps with common_time as the x-axis and specified color range
# -------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# For primary event matrix:
ax = axes[0]
sns.heatmap(ordered_event_matrix, ax=ax, cmap='viridis', cbar=True, vmin=color_vmin, vmax=color_vmax)
ax.set_title("Sleep Event Matrix (Cluster Ordered)")
ax.set_xlabel("Time from event (s)")
ax.set_ylabel("Events")
num_bins = len(common_time)
ax.set_xticks(np.arange(num_bins) + 0.5)
ax.set_xticklabels(np.round(common_time, 2), rotation=45, ha='right')

# For secondary event matrix:
ax2 = axes[1]
sns.heatmap(ordered_second_event_matrix, ax=ax2, cmap='viridis', cbar=True, vmin=color_vmin, vmax=color_vmax)
ax2.set_title("Non-sleep Event Matrix (Cluster Ordered)")
ax2.set_xlabel("Time from event (s)")
ax2.set_ylabel("Events")
ax2.set_xticks(np.arange(num_bins) + 0.5)
ax2.set_xticklabels(np.round(common_time, 2), rotation=45, ha='right')

plt.tight_layout()
plt.show()

# 1. Create the sleep initiation events DataFrame.
sleep_init_event = create_sleep_init_event(df_clean)
print("Sleep initiation events (first few rows):")
print(sleep_init_event.head())

# 2. Use the sleep initiation events to compute and plot an event-triggered average.
#    For example, plot the event-triggered average of 'accumulated_distance' with a time window of [-5, 60] seconds.
fig, event_matrix, common_time, _ = plot_event_triggered_average(
    df_clean, 
    sleep_init_event, 
    column='accumulated_distance', 
    time_window=[-60, 200],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=True
)



np.mean(clean_event_matrix[:,4][:])
plt.figure()
plt.hist(np.hstack([clean_second_event_matrix[:,4][:],clean_event_matrix[:,4][:]]))
plt.show()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

# =============================================================================
# Data Preparation: Convert and filter the dataframe.
# =============================================================================

# Ensure that abs_start_time and abs_end_time are datetime.
df_clean['abs_start_time'] = pd.to_datetime(df_clean['abs_start_time'])
df_clean['abs_end_time'] = pd.to_datetime(df_clean['abs_end_time'])

# Define the analysis time range.
analysis_start = pd.Timestamp("2024-01-17 11:00:00")
analysis_end   = pd.Timestamp("2024-01-18 06:59:59")

# Filter the dataframe to the desired time range based on abs_start_time.
df_range = df_clean[(df_clean['abs_start_time'] >= analysis_start) & 
                    (df_clean['abs_start_time'] <= analysis_end)].copy()

# =============================================================================
# Figure 1: Total Sleep Duration per Hour
# =============================================================================

# We assume that rows where 'sleep' == True indicate sleep periods.
# Compute sleep duration for each row (in seconds).
df_range_sleep = df_range[df_range['sleep'] == True].copy()
df_range_sleep['duration'] = (df_range_sleep['abs_end_time'] - df_range_sleep['abs_start_time']).dt.total_seconds()

# Create a new column 'hour_bin' by flooring abs_start_time to the hour.
df_range_sleep['hour_bin'] = df_range_sleep['abs_start_time'].dt.floor('H')

# Group by aruco_id and hour_bin to sum the sleep durations.
grouped_sleep = df_range_sleep.groupby(['aruco_id', 'hour_bin'])['duration'].sum().reset_index()

# Pivot the result so that rows are hour bins and columns are animals.
pivot_sleep = grouped_sleep.pivot(index='hour_bin', columns='aruco_id', values='duration')

# Create x-axis values (hour bins)
x_hours = pivot_sleep.index

# Plot individual animal curves in the "bone" colormap.
plt.figure(figsize=(6, 3))
cmap = plt.get_cmap('bone')
animals = pivot_sleep.columns
num_animals = len(animals)

for i, animal in enumerate(animals):
    color = cmap(float(i)/num_animals)
    plt.plot(x_hours, pivot_sleep[animal], color=color, alpha=0.5, label=f'Animal {animal}')

# Compute the overall average and standard error (SEM) per hour.
avg_sleep = pivot_sleep.mean(axis=1)
sem_sleep = pivot_sleep.std(axis=1) / np.sqrt(pivot_sleep.count(axis=1))

# Plot the overall average with error bars (no cap).
plt.errorbar(x_hours, avg_sleep, yerr=sem_sleep, color='black', lw=2, marker='o', capsize=0, label='Average')

# Shade the region between 16:00 and 20:00 on 2024-01-17.
shade_start = pd.Timestamp("2024-01-17 16:00:00")
shade_end   = pd.Timestamp("2024-01-17 20:00:00")
plt.axvspan(shade_start, shade_end, color='lightcoral', alpha=0.3)

plt.xlabel("Time")
plt.ylabel("Total Sleep Duration (sec/hour)")
plt.title("Total Sleep Duration per Hour")
#plt.legend(loc='upper left', fontsize='small')
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("../data/results/figures/Manual_sleep_classification/sleep_duration_individual.pdf")
plt.show()
# TODO 単位あってる？
import pandas as pd
import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

def compute_sleep_bouts_bins(df, bin_duration='4S', threshold=0.5):
    """
    Compute sleep bouts (continuous episodes of sleep) by first binning the data into
    fixed intervals (default 4 sec). For each bin, if at least 50% of entries (rows) are
    marked as sleep (i.e. True in the 'sleep' column), then the bin is regarded as sleep.
    Then, consecutive sleep bins are grouped into bouts and the bout duration is calculated.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame with at least the following columns:
          - 'aruco_id'         : animal identifier.
          - 'abs_start_time' : start time of the recording entry (as datetime or convertible).
          - 'abs_end_time'   : end time of the recording entry (as datetime or convertible).
          - 'sleep'          : boolean, True if the entry is in sleep state.
    bin_duration : str, optional
        Duration string for resampling, e.g. '4S' for 4 seconds (default '4S').
    threshold : float, optional
        Proportion threshold (default 0.8) for marking a bin as sleep.
    
    Returns
    -------
    bouts_df : pandas.DataFrame
        DataFrame with columns: animal, bout_start, bout_end, bout_duration.
    """
    bouts = []
    # Process each animal separately.
    for aruco, group in df.groupby('aruco_id'):
        group = group.copy()
        group['abs_start_time'] = pd.to_datetime(group['abs_start_time'])
        group['abs_end_time'] = pd.to_datetime(group['abs_end_time'])
        # Sort by abs_start_time and set it as the index.
        group = group.sort_values('abs_start_time').set_index('abs_start_time')
        
        # Resample the 'sleep' column into bins of bin_duration.
        # The mean here gives the proportion of rows that are True.
        resampled = group['sleep'].resample(bin_duration).agg(['mean', 'count'])
        # If a bin has no data, fill with 0.
        resampled['mean'] = resampled['mean'].fillna(0)
        resampled['count'] = resampled['count'].fillna(0)
        # Mark bin as sleep if the proportion is >= threshold.
        resampled['bin_sleep'] = resampled['mean'] >= threshold
        # Reset index so that the bin start time becomes a column.
        resampled = resampled.reset_index().rename(columns={'abs_start_time': 'bin_start'})
        bin_td = pd.Timedelta(bin_duration)
        resampled['bin_end'] = resampled['bin_start'] + bin_td
        
        # Identify changes in sleep state.
        resampled['sleep_change'] = resampled['bin_sleep'] != resampled['bin_sleep'].shift(1)
        resampled['bout_id'] = resampled['sleep_change'].cumsum()
        
        # For each bout, if the bout is sleep, record bout start, end, and duration.
        for bout_id, bout_group in resampled.groupby('bout_id'):
            if bout_group['bin_sleep'].iloc[0]:  # Only keep sleep bouts.
                bout_start = bout_group['bin_start'].iloc[0]
                bout_end = bout_group['bin_end'].iloc[-1]
                duration = (bout_end - bout_start).total_seconds()
                bouts.append({
                    'aruco_id': aruco,
                    'bout_start': bout_start,
                    'bout_end': bout_end,
                    'bout_duration': duration
                })
    return pd.DataFrame(bouts)

# ---------------------
# Compute sleep bouts using 4-second bins and 80% threshold.
# ---------------------
bouts_df = compute_sleep_bouts_bins(df_clean, bin_duration='4S', threshold=0.8)

# Define the analysis time range.
analysis_start = pd.Timestamp("2024-01-17 11:00:00")
analysis_end   = pd.Timestamp("2024-01-18 06:59:59")
bouts_df = bouts_df[(bouts_df['bout_start'] >= analysis_start) & (bouts_df['bout_start'] <= analysis_end)]

# Create an hour bin for each bout using bout_start.
bouts_df['hour_bin'] = bouts_df['bout_start'].dt.floor('H')

# Group by animal and hour bin to compute the mean bout duration.
grouped_bouts = bouts_df.groupby(['aruco_id', 'hour_bin'])['bout_duration'].mean().reset_index()
pivot_bouts = grouped_bouts.pivot(index='hour_bin', columns='aruco_id', values='bout_duration')

# ---------------------
# Compute overall average and SEM for bout durations, omitting NaN values.
# ---------------------
# Using np.nanmean and np.nanstd to ensure NaN values are omitted.
avg_bout = np.nanmean(pivot_bouts, axis=1)
# Count number of non-NaN values per row.
count_bout = np.sum(~np.isnan(pivot_bouts), axis=1)
sem_bout = np.nanstd(pivot_bouts, axis=1) / np.sqrt(count_bout)

# ---------------------
# Plot the results.
# ---------------------
plt.figure(figsize=(12, 6))
cmap = plt.get_cmap('bone')
animals_bouts = pivot_bouts.columns
num_animals_bouts = len(animals_bouts)

for i, animal in enumerate(animals_bouts):
    plt.plot(pivot_bouts.index, pivot_bouts[animal], color=cmap(float(i)/num_animals_bouts), alpha=0.5, label=f'Animal {animal}')

plt.errorbar(pivot_bouts.index, avg_bout, yerr=sem_bout, color='black', lw=2, marker='o', capsize=0, label='Average')

plt.xlabel("Time")
plt.ylabel("Mean Sleep Bout Duration (s)")
plt.title("Mean Sleep Bout Duration per Hour")
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#TODO bouts_df に含まれるaruco_idが少ない
np.unique(df_clean[df_clean['sleep']==1]['aruco_id'])
np.unique(bouts_df['aruco_id'])
df_sorted
bouts_df
bouts_df_sorted = bouts_df.sort_values(['animal', 'bout_start'])
bouts_df_sorted
## ***For presentation***: Difference of responsiveness in baseline/SD/recovery period
### Baseline
# Define the time window of interest.
specific_start_time = datetime.strptime("2024-01-17-11-00-00", '%Y-%m-%d-%H-%M-%S')
specific_end_time   = datetime.strptime("2024-01-17-16-00-00", '%Y-%m-%d-%H-%M-%S')

# --- Process proximity events for sleep state ---
# Get unique aruco_ids from the sleep data
aruco_ids_unique = df_clean['aruco_id'].unique()

proximity_list = []
for aruco in aruco_ids_unique:
    print(f"Processing aruco_id {aruco} for sleep state...")
    prox_df = process_proximity_events(
        df_clean,
        aruco_id=aruco,
        start_time=specific_start_time,
        end_time=specific_end_time
    )
    # Only add non-empty results
    if not prox_df.empty:
        proximity_list.append(prox_df)


# Concatenate all sleep state proximity events into one dataframe
if proximity_list:
    proximity_df_all = pd.concat(proximity_list, ignore_index=True)
else:
    proximity_df_all = pd.DataFrame()


# --- Extract event arrays for use with plot_event_triggered_average ---
# For the sleep state (if needed separately)
baseline_event_array = proximity_df_all[['abs_proximity_time', 'aruco_id']].copy()
baseline_event_array = baseline_event_array.rename(columns={'abs_proximity_time': 'timestamp'})
#baseline_event_array = baseline_event_array.rename(columns={'animal_id': 'animal'})

filtered_baseline_event_array = filter_events_refractory(baseline_event_array, refractory_seconds=10, time_col='timestamp')
print("Filtered Sleep Events:")
print(filtered_baseline_event_array.head())

fig, filtered_baseline_event_matrix, common_time, _ = plot_event_triggered_average(
    df_clean, 
    filtered_baseline_event_array, 
    column='total_angular_movement', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False
)

mean_filtered_baseline_events_array = filter_events_by_mean_accumulated_distance(
    df_clean, 
    filtered_baseline_event_array, 
    time_window=(-2, 0),
    min_mean=None,   # you can specify a minimum threshold if desired
    max_mean=0.05 # you can specify a maximum threshold if desired
)

fig, mean_filtered_baseline_event_matrix, common_time, _ = plot_event_triggered_average(
    df_clean, 
    mean_filtered_baseline_events_array, 
    column='total_angular_movement', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False
)
### During SD
# Define the time window of interest.
specific_start_time = datetime.strptime("2024-01-17-16-00-00", '%Y-%m-%d-%H-%M-%S')
specific_end_time   = datetime.strptime("2024-01-17-19-59-59", '%Y-%m-%d-%H-%M-%S')

# --- Process proximity events for sleep state ---
# Get unique aruco_ids from the sleep data
aruco_ids_unique = df_clean['aruco_id'].unique()

SD_proximity_list = []
for aruco in aruco_ids_unique:
    print(f"Processing aruco_id {aruco} for sleep state...")
    prox_df = process_proximity_events(
        df_clean,
        aruco_id=aruco,
        start_time=specific_start_time,
        end_time=specific_end_time
    )
    # Only add non-empty results
    if not prox_df.empty:
        SD_proximity_list.append(prox_df)

# Concatenate all sleep state proximity events into one dataframe
if SD_proximity_list:
    SD_proximity_df_all = pd.concat(SD_proximity_list, ignore_index=True)
else:
    SD_proximity_df_all = pd.DataFrame()



# --- Extract event arrays for use with plot_event_triggered_average ---
# For the sleep state (if needed separately)
SD_event_array = SD_proximity_df_all[['abs_proximity_time', 'aruco_id']].copy()
SD_event_array = SD_event_array.rename(columns={'abs_proximity_time': 'timestamp'})
#SD_event_array = SD_event_array.rename(columns={'animal_id': 'animal'})

filtered_SD_event_array = filter_events_refractory(SD_event_array, refractory_seconds=10, time_col='timestamp')
print("Filtered Sleep Events:")
print(filtered_SD_event_array.head())

fig, filtered_SD_event_matrix, common_time, _ = plot_event_triggered_average(
    df_clean, 
    filtered_SD_event_array, 
    column='total_angular_movement', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False
)

mean_filtered_SD_events_array = filter_events_by_mean_accumulated_distance(
    df_clean, 
    filtered_SD_event_array, 
    time_window=(-2, 0),
    min_mean=None,   # you can specify a minimum threshold if desired
    max_mean=0.05 # you can specify a maximum threshold if desired
)

fig, mean_filtered_SD_event_matrix, common_time, _ = plot_event_triggered_average(
    df_clean, 
    mean_filtered_SD_events_array, 
    column='total_angular_movement', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False
)
### Recovery period
# Define the time window of interest.
specific_start_time = datetime.strptime("2024-01-18-01-00-00", '%Y-%m-%d-%H-%M-%S')
specific_end_time   = datetime.strptime("2024-01-18-04-59-59", '%Y-%m-%d-%H-%M-%S')

# --- Process proximity events for sleep state ---
# Get unique aruco_ids from the sleep data
aruco_ids_unique = df_clean['aruco_id'].unique()

recovery_proximity_list = []
for aruco in aruco_ids_unique:
    print(f"Processing aruco_id {aruco} for sleep state...")
    prox_df = process_proximity_events(
        df_clean,
        aruco_id=aruco,
        start_time=specific_start_time,
        end_time=specific_end_time
    )
    # Only add non-empty results
    if not prox_df.empty:
        recovery_proximity_list.append(prox_df)

# Concatenate all sleep state proximity events into one dataframe
if recovery_proximity_list:
    recovery_proximity_df_all = pd.concat(recovery_proximity_list, ignore_index=True)
else:
    recovery_proximity_df_all = pd.DataFrame()



# --- Extract event arrays for use with plot_event_triggered_average ---
# For the sleep state (if needed separately)
recovery_event_array = recovery_proximity_df_all[['abs_proximity_time', 'aruco_id']].copy()
recovery_event_array = recovery_event_array.rename(columns={'abs_proximity_time': 'timestamp'})
#recovery_event_array = recovery_event_array.rename(columns={'animal_id': 'animal'})

filtered_recovery_event_array = filter_events_refractory(recovery_event_array, refractory_seconds=10, time_col='timestamp')
print("Filtered Sleep Events:")
print(filtered_recovery_event_array.head())

fig, filtered_recovery_event_matrix, common_time, _ = plot_event_triggered_average(
    df_clean, 
    filtered_recovery_event_array, 
    column='total_angular_movement', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False
)

mean_filtered_recovery_events_array = filter_events_by_mean_accumulated_distance(
    df_clean, 
    filtered_recovery_event_array, 
    time_window=(-2, 0),
    min_mean=None,   # you can specify a minimum threshold if desired
    max_mean=0.05 # you can specify a maximum threshold if desired
)

fig, mean_filtered_recovery_event_matrix, common_time, _ = plot_event_triggered_average(
    df_clean, 
    mean_filtered_recovery_events_array, 
    column='total_angular_movement', 
    time_window=[-2, 10],
    dt=0.5,  # desired resolution in seconds (will be adjusted if needed)
    shuffle=False
)

np.nanmean(filtered_SD_event_matrix[:,4])
avg_antenna_mov_proximity = [filtered_baseline_event_matrix[:,4],filtered_SD_event_matrix[:,4],filtered_recovery_event_matrix[:,4]]
means = [np.nanmean(data) for data in avg_antenna_mov_proximity]
standard_errors = [np.nanstd(data, ddof=1) / np.sqrt(len(data)) for data in avg_antenna_mov_proximity]

# Labels and x positions
labels = ['Baseline period', 'SD period', 'Recovery period']
x_pos = np.arange(len(labels))
colors = ['gray', 'red', 'blue']

# Perform pairwise t-tests with FDR correction
p_values = [
    ttest_ind(avg_antenna_mov_proximity[0], avg_antenna_mov_proximity[1], nan_policy='omit').pvalue,
    ttest_ind(avg_antenna_mov_proximity[0], avg_antenna_mov_proximity[2], nan_policy='omit').pvalue,
    ttest_ind(avg_antenna_mov_proximity[1], avg_antenna_mov_proximity[2], nan_policy='omit').pvalue
]

# FDR correction
_, corrected_p_values, _, _ = multipletests(p_values, method='fdr_bh')

# Create the bar plot
fig, ax = plt.subplots()
bars = ax.bar(x_pos, means, yerr=standard_errors, align='center', alpha=0.7, capsize=5, color=colors)
ax.set_xticks(x_pos)
ax.set_xticklabels(labels)
ax.set_ylabel('Mean Value')
ax.set_title('Bar Graph with Standard Error Bars')

comparisons = [(0, 1), (0, 2), (1, 2)]
for i, (x1, x2) in enumerate(comparisons):
    if corrected_p_values[i] < 0.05:
        bar_height = y_max + i * y_offset
        ax.plot([x_pos[x1], x_pos[x1], x_pos[x2], x_pos[x2]], 
                [bar_height, bar_height + 0.02, bar_height + 0.02, bar_height], 
                'k', linewidth=1.5)

        # Adding asterisks
        if corrected_p_values[i] < 0.01:
            ax.text((x_pos[x1] + x_pos[x2]) / 2, bar_height + 0.03, '**', ha='center', fontsize=12)
        else:
            ax.text((x_pos[x1] + x_pos[x2]) / 2, bar_height + 0.03, '*', ha='center', fontsize=12)

# Display the plot
plt.show()

avg_antenna_mov_proximity = [mean_filtered_baseline_event_matrix[:,4],mean_filtered_SD_event_matrix[:,4],mean_filtered_recovery_event_matrix[:,4]]
avg_antenna_mov_proximity = [data*2 for data in avg_antenna_mov_proximity] # Convert into degree/sec
print(avg_antenna_mov_proximity[0].shape[:])
print(avg_antenna_mov_proximity[1].shape[:])
print(avg_antenna_mov_proximity[2].shape[:])
means = [np.nanmean(data) for data in avg_antenna_mov_proximity]
standard_errors = [np.nanstd(data, ddof=1) / np.sqrt(len(data)) for data in avg_antenna_mov_proximity]

# Labels and x positions
labels = ['Baseline period', 'SD period', 'Recovery period']
x_pos = np.arange(len(labels))
colors = ['gray', 'red', 'blue']

# Adding significance markers
comparisons = [(0, 1), (0, 2), (1, 2)]
y_max = max(means) + max(standard_errors) + 0.1  # Adjust for placing significance markers
y_offset = 1# Offset between significance bars


# Perform pairwise t-tests with FDR correction
p_values = [
    ttest_ind(avg_antenna_mov_proximity[0], avg_antenna_mov_proximity[1], nan_policy='omit').pvalue,
    ttest_ind(avg_antenna_mov_proximity[0], avg_antenna_mov_proximity[2], nan_policy='omit').pvalue,
    ttest_ind(avg_antenna_mov_proximity[1], avg_antenna_mov_proximity[2], nan_policy='omit').pvalue
]

# FDR correction
_, corrected_p_values, _, _ = multipletests(p_values, method='fdr_bh')

# Set figure size in inches (100mm x 100mm = 3.94in x 3.94in)
fig, ax = plt.subplots(figsize=(3.94, 3.94), dpi=300)  # High DPI for better resolution

# Create the bar plot
bars = ax.bar(x_pos, means, yerr=standard_errors, align='center', alpha=0.7, capsize=5, color=colors)

# Format x-axis and y-axis
ax.set_xticks(x_pos)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel('Total antenna movement (deg./sec)', fontsize=8)
ax.tick_params(axis='y', labelsize=7)

# Remove top and right spines (frame)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Adding significance markers
for i, (x1, x2) in enumerate(comparisons):
    if corrected_p_values[i] < 0.05:
        bar_height = y_max + i * y_offset
        ax.plot([x_pos[x1], x_pos[x1], x_pos[x2], x_pos[x2]], 
                [bar_height, bar_height + 0.02, bar_height + 0.02, bar_height], 
                'k', linewidth=0.5)  # Thin black line

        # Adding asterisks
        significance = '**' if corrected_p_values[i] < 0.01 else '*'
        ax.text((x_pos[x1] + x_pos[x2]) / 2, bar_height + 0.03, significance, 
                ha='center', fontsize=8)

# Adjust layout
plt.tight_layout()

# Define save path
save_path_png = "../data/results/figures/responsiveness_bar_plot.png"
save_path_pdf = "../data/results/figures/responsiveness_bar_plot.pdf"

# Save the figure in both EPS and PDF formats
fig.savefig(save_path_png, format='png', bbox_inches='tight')
fig.savefig(save_path_pdf, format='pdf', bbox_inches='tight')

# Display the plot
plt.show()

## ***For presentation***: Quantification of sleep duration
pivot_sleep
# Extracting required data from pivot_sleep
baseline = pivot_sleep.iloc[:5].values.flatten()  # First 5 rows as baseline
SD_period = pivot_sleep.iloc[5:9].values.flatten()  # Next 5 rows as SD period
recovery = pivot_sleep.iloc[-6:-3].values.flatten()  # Next 5 rows as Recovery period

sleep_duration = [baseline, SD_period, recovery]

# Compute means and standard errors
means = [np.nanmean(data*12) for data in sleep_duration]
standard_errors = [np.nanstd(data*12, ddof=1) / np.sqrt(len(data)) for data in sleep_duration]

# Labels and x positions
labels = ['Baseline', 'SD', 'Recovery']
x_pos = np.arange(len(labels))
colors = ['gray', 'red', 'blue']

# Adding significance markers
comparisons = [(0, 1), (0, 2), (1, 2)]
y_max = max(means) + max(standard_errors) + 1  # Adjust for placing significance markers
y_offset = 8*12  # Offset between significance bars

# Perform pairwise t-tests with FDR correction
p_values = [
    ttest_ind(sleep_duration[0], sleep_duration[1], nan_policy='omit').pvalue,
    ttest_ind(sleep_duration[0], sleep_duration[2], nan_policy='omit').pvalue,
    ttest_ind(sleep_duration[1], sleep_duration[2], nan_policy='omit').pvalue
]

# FDR correction
_, corrected_p_values, _, _ = multipletests(p_values, method='fdr_bh')

# Set figure size in inches (100mm x 100mm = 3.94in x 3.94in)
fig, ax = plt.subplots(figsize=(2.36, 2.36), dpi=300)

# Create the bar plot
bars = ax.bar(x_pos, means, yerr=standard_errors, align='center', alpha=0.7, capsize=5, color=colors)

# Format x-axis and y-axis
ax.set_xticks(x_pos)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel('Sleep duration (sec/hour)', fontsize=8)
ax.tick_params(axis='y', labelsize=7)

# Remove top and right spines (frame)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Adding significance markers
for i, (x1, x2) in enumerate(comparisons):
    if corrected_p_values[i] < 0.05:
        bar_height = y_max + i * y_offset
        ax.plot([x_pos[x1], x_pos[x1], x_pos[x2], x_pos[x2]], 
                [bar_height, bar_height + 2.4, bar_height + 2.4, bar_height], 
                'k', linewidth=0.5)  # Thin black line

        # Adding asterisks
        significance = '**' if corrected_p_values[i] < 0.01 else '*'
        ax.text((x_pos[x1] + x_pos[x2]) / 2, bar_height + 3.6, significance, 
                ha='center', fontsize=8)

# Adjust layout
plt.tight_layout()

# Define save path
save_path_png = "../data/results/figures/sleep_duration_bar_plot.png"
save_path_pdf = "../data/results/figures/sleep_duration_bar_plot.pdf"

# Save the figure in both PNG and PDF formats
fig.savefig(save_path_png, format='png', bbox_inches='tight')
fig.savefig(save_path_pdf, format='pdf', bbox_inches='tight')

# Display the plot
plt.show()

corrected_p_values
# Individual sleep phenotyping
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.cluster.hierarchy import linkage, dendrogram
import scipy.spatial.distance as ssd

# 1) 4 h bins, left‑closed, left‑labeled, using nanmean
data_binned = pivot_sleep.resample('4H', closed='left', label='left') \
                         .agg(np.nanmean)

# 2) Drop any animal (row) that contains at least one NaN
data_T       = data_binned.T                        # rows=animals, cols=bins
data_T_clean = data_T.dropna(axis=0, how='any')     # drop any animal with a NaN
animals_clean = data_T_clean.index                  # animal names

# 3) Cluster on the cleaned data
dist            = ssd.pdist(data_T_clean.values, metric='euclidean')
link            = linkage(dist, method='ward')
leaves          = dendrogram(link, no_plot=True)['leaves']
ordered_animals = animals_clean[leaves]

# 4) Re‑order the original binned table to match the clustered animals
ordered = data_binned[ordered_animals]

# 5) Mask NaNs for plotting
masked = np.ma.masked_invalid(ordered.T)

# 6) Prepare colormap (NaNs → white)
cmap = plt.cm.viridis
cmap.set_bad(color='white')

# 7) Plot
fig, ax = plt.subplots(figsize=(10,5))
start = mdates.date2num(ordered.index[0])
# extend the right edge by 4 h now
end   = mdates.date2num(ordered.index[-1] + pd.Timedelta(hours=4))

im = ax.imshow(
    masked,
    aspect='auto',
    interpolation='nearest',
    extent=[start, end, 0, len(ordered_animals)],
    origin='lower',
    cmap=cmap
)

# 8) X‑ticks every 4 h
ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
plt.xticks(rotation=45)

# 9) Animal labels at row centers
ax.set_yticks(np.arange(0.5, len(ordered_animals), 1))
ax.set_yticklabels(ordered_animals)

plt.colorbar(im, ax=ax, label='Sleep duration (sec)')
ax.set_title('Sleep per 4 h Bin (animals with no missing data)')
ax.set_xlabel('Time');  ax.set_ylabel('Animal')
plt.tight_layout()
plt.show()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.cluster.hierarchy import linkage, dendrogram
import scipy.spatial.distance as ssd

# 1) 4 h bins, left‑closed, left‑labeled, using nanmean
data_binned = pivot_sleep.resample('4H', closed='left', label='left') \
                         .agg(np.nanmean)

# 2) Transpose so that rows=animals, cols=bins
data_T = data_binned.T

# 3) Linearly interpolate NaNs for clustering (both directions)
data_interp = data_T.interpolate(axis=1, method='linear', limit_direction='both')

# 4) Perform hierarchical clustering on the interpolated data
dist       = ssd.pdist(data_interp.values, metric='euclidean')
link       = linkage(dist, method='ward')
leaves     = dendrogram(link, no_plot=True)['leaves']
ordered_animals = data_interp.index[leaves]

# 5) Re‑order the original (non‑interpolated) binned table so true NaNs remain
ordered = data_binned[ordered_animals]

# 6) Mask NaNs for plotting (they’ll show as white)
masked = np.ma.masked_invalid(ordered.T)

# 7) Prepare colormap (NaNs → white)
cmap = plt.cm.viridis
cmap.set_bad(color='white')

# 8) Plot
fig, ax = plt.subplots(figsize=(10, 5))

# compute extent: left edge at first bin, right edge 4 h past last bin
start = mdates.date2num(ordered.index[0])
end   = mdates.date2num(ordered.index[-1] + pd.Timedelta(hours=4))

im = ax.imshow(
    masked,
    aspect='auto',
    interpolation='nearest',
    extent=[start, end, 0, len(ordered_animals)],
    origin='lower',
    cmap=cmap
)

# 9) X‑ticks every 4 h
ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
plt.xticks(rotation=45)

# 10) Y‑labels at row centers
ax.set_yticks(np.arange(0.5, len(ordered_animals), 1))
ax.set_yticklabels(ordered_animals)

plt.colorbar(im, ax=ax, label='Sleep duration (sec)')
ax.set_title('Sleep per 4 h Bin (interp for clustering, NaNs white)')
ax.set_xlabel('Time')
ax.set_ylabel('Animal')
plt.tight_layout()
plt.show()

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster

# ─── Configuration ─────────────────────────────────────────────────────────────
BIN_HOURS         = 4
CLUSTER_THRESHOLD = 200
CMAP_NAME         = 'viridis'

# ─── 1) Resample into 4‑hour bins with nanmean ──────────────────────────────────
data_binned = (
    pivot_sleep
    .resample(f'{BIN_HOURS}H', closed='left', label='left')
    .agg(np.nanmean)
    .iloc[1:]
)
if data_binned.empty:
    raise ValueError("No data after resampling; check your pivot_sleep.")

# ─── 2) Transpose & drop animals with any NaN ──────────────────────────────────
heat_df_clean = data_binned.T.dropna(axis=0, how='any')
if heat_df_clean.empty:
    raise ValueError("All animals have missing data; nothing to cluster.")

# ─── 3) Compute linkage & flat clusters ───────────────────────────────────────
heat_array  = heat_df_clean.values
dist_vec    = pdist(heat_array, metric='euclidean')
row_linkage = linkage(dist_vec, method='ward')
cluster_ids = fcluster(
    row_linkage,
    t=CLUSTER_THRESHOLD,
    criterion='distance'
)

# ─── 4) Build row color map for clusters ──────────────────────────────────────
unique_ids        = np.unique(cluster_ids)
palette           = sns.color_palette("tab10", len(unique_ids))
cluster_color_map = {uid: palette[i] for i, uid in enumerate(unique_ids)}
row_colors        = pd.Series(cluster_ids, index=heat_df_clean.index) \
                       .map(cluster_color_map)

# ─── 5) Draw the clustermap, pushing the colorbar all the way right ──────────
cg = sns.clustermap(
    heat_df_clean,
    row_linkage = row_linkage,
    col_cluster = False,
    cmap        = CMAP_NAME,
    row_colors  = row_colors,
    figsize     = (10, 13),
    cbar_pos    = (0.91, 0.42, 0.02, 0.4454)
)

# ─── 5.1) Thicken the dendrogram branches ────────────────────────────────────
for lc in cg.ax_row_dendrogram.collections:
    lc.set_linewidth(2)

# ─── 6) Vertical cut‑line at the threshold ─────────────────────────────────────
ax = cg.ax_row_dendrogram
ax.axvline(
    x=CLUSTER_THRESHOLD,
    color='grey',
    linestyle='--',
    linewidth=2
)

# ─── 7) Tidy up axes (ticks, labels, etc.) ────────────────────────────────────
# 7.1 Shift x‑tick labels by half a bin and make them smaller
xticks   = cg.ax_heatmap.get_xticklabels()
half_bin = pd.Timedelta(hours=BIN_HOURS/2)
new_xticks = [
    (pd.to_datetime(lbl.get_text()) + half_bin).strftime('%H:%M')
    for lbl in xticks
]
cg.ax_heatmap.set_xticklabels(new_xticks, rotation=0, ha='center')
cg.ax_heatmap.tick_params(axis='x', labelsize=15)
cg.ax_heatmap.set_ylabel('')
cg.ax_heatmap.set_xlabel('')

# 7.2 Remove y‑ticks and y‑tick labels, but keep axis label area blank
cg.ax_heatmap.set_yticks([])
# (no need to clear ylabel since it’s blank)

# 8) Label the colorbar and set its tick label size
cg.cax.set_ylabel('Sleep duration (sec/hour)',
                  rotation=270,
                  labelpad=15,
                  fontsize=15)
cg.cax.tick_params(axis='y', labelsize=15)

plt.tight_layout()
plt.savefig(
    f'../data/results/figures/sleep_heatmap_{BIN_HOURS}h_{CLUSTER_THRESHOLD}.pdf',
    format='pdf',
    dpi=300
)
plt.show()

# Put them in umap
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.preprocessing import StandardScaler
import umap
from mpl_toolkits.mplot3d import Axes3D  # registers 3D projection

# ─── 1) Sleep clustering ───────────────────────────────────────────────────────
BIN_HOURS         = 4
CLUSTER_THRESHOLD = 100
CMAP_NAME         = 'viridis'

# 1.1) Resample & average
data_binned = (
    pivot_sleep
      .resample(f'{BIN_HOURS}H', closed='left', label='left')
      .agg(np.nanmean)
      .iloc[1:]
)
if data_binned.empty:
    raise ValueError("No data after resampling; check your pivot_sleep.")

# 1.2) Transpose & drop any with NaNs
heat_df_clean = data_binned.T.dropna(how='any')
if heat_df_clean.empty:
    raise ValueError("All animals have missing data; nothing to cluster.")

# 1.3) Hierarchical clustering
dist_vec    = pdist(heat_df_clean.values, metric='euclidean')
row_linkage = linkage(dist_vec, method='ward')
cluster_ids = fcluster(row_linkage, t=CLUSTER_THRESHOLD, criterion='distance')

# 1.4) Build the exact same color map
unique_ids        = np.unique(cluster_ids)
palette           = sns.color_palette("tab10", len(unique_ids))
cluster_color_map = {uid: palette[i] for i, uid in enumerate(unique_ids)}

# 1.5) Create a Series of sleep‐cluster labels
sleep_cluster = pd.Series(cluster_ids,
                          index=heat_df_clean.index,
                          name='sleep_cluster')

# ─── 2) UMAP embedding of your metrics ─────────────────────────────────────────
metrics_path = "../data/p-High_res_social_clustering/high_res_metrics.csv"
df = pd.read_csv(metrics_path, index_col="aruco_id")

# 2.1) Standardize features
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df.values)

# 2.2) 3D UMAP
reducer   = umap.UMAP(n_neighbors=30, min_dist=0.0,
                     n_components=3, random_state=42)
embedding = reducer.fit_transform(X_scaled)

# 2.3) Assemble into DataFrame
umap_df = pd.DataFrame(
    embedding,
    index   = df.index,
    columns = ["UMAP1", "UMAP2", "UMAP3"]
)

# ─── 3) Join sleep clusters & map colors ───────────────────────────────────────
# 3.1) join (IDs not in sleep_cluster become NaN)
umap_df = umap_df.join(sleep_cluster, how="left")

# 3.2) map to RGBA using the *same* cluster_color_map, NaN→lightgrey
colors = (
    umap_df["sleep_cluster"]
      .map(cluster_color_map)
      .fillna("lightgrey")
)

# ─── 4) Plot 2D UMAP with sleep‐cluster colors ────────────────────────────────
plt.figure(figsize=(8,6))
plt.scatter(
    umap_df["UMAP1"], umap_df["UMAP2"],
    c=colors, s=15
)
plt.title("UMAP (2D) — colored by sleep clusters")
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.show()

# ─── 5) Plot 3D UMAP with sleep‐cluster colors ────────────────────────────────
fig = plt.figure(figsize=(8,6))
ax  = fig.add_subplot(111, projection="3d")
ax.scatter(
    umap_df["UMAP1"], umap_df["UMAP2"], umap_df["UMAP3"],
    c=colors, s=15
)
ax.set_title("UMAP (3D) — colored by sleep clusters")
ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")
ax.set_zlabel("UMAP 3")
ax.view_init(elev=30, azim=45)
plt.show()

#!/usr/bin/env python3
import os
import glob

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan
from mpl_toolkits.mplot3d import Axes3D  # registers 3D projection
from matplotlib.patches import Patch

# ─── Configurations ──────────────────────────────────────────────────────────
BIN_HOURS         = 4
CLUSTER_THRESHOLD = 100
CMAP_NAME         = 'viridis'
SEED              = 42

LOW_DIR   = "../data/prj-ants-main/data/extracted_metric"
LOW_GLOB  = os.path.join(LOW_DIR, "filtered_t*_angle_*_metric.csv")
HIGH_PATH = "../data/p-High_res_social_clustering/high_res_metrics.csv"


# ─── 1) Sleep clustering & heatmap ────────────────────────────────────────────
data_binned = (
    pivot_sleep
      .resample(f'{BIN_HOURS}H', closed='left', label='left')
      .mean()
      .iloc[1:]
)
heat_df_clean = data_binned.T.dropna(how='any')

dist_vec    = pdist(heat_df_clean.values, metric='euclidean')
row_linkage = linkage(dist_vec, method='ward')
cluster_ids = fcluster(row_linkage, t=CLUSTER_THRESHOLD, criterion='distance')

unique_ids        = np.unique(cluster_ids)
palette           = sns.color_palette("tab10", len(unique_ids))
cluster_color_map = {cid: palette[i] for i, cid in enumerate(unique_ids)}
row_colors        = pd.Series(cluster_ids, index=heat_df_clean.index).map(cluster_color_map)

cg = sns.clustermap(
    heat_df_clean,
    row_linkage = row_linkage,
    col_cluster = False,
    cmap        = CMAP_NAME,
    row_colors  = row_colors,
    figsize     = (10, 13),
    cbar_pos    = (0.91, 0.42, 0.02, 0.4454)
)
for lc in cg.ax_row_dendrogram.collections:
    lc.set_linewidth(2)
cg.ax_row_dendrogram.axvline(x=CLUSTER_THRESHOLD, color='grey', linestyle='--', linewidth=2)

xticks   = cg.ax_heatmap.get_xticklabels()
half_bin = pd.Timedelta(hours=BIN_HOURS/2)
new_xticks = [(pd.to_datetime(lbl.get_text()) + half_bin).strftime('%H:%M') for lbl in xticks]
cg.ax_heatmap.set_xticklabels(new_xticks, rotation=0, ha='center')
cg.ax_heatmap.tick_params(axis='x', labelsize=15)
cg.ax_heatmap.set_yticks([])
cg.ax_heatmap.set_xlabel([])
cg.cax.set_ylabel('Sleep duration (sec/hour)', rotation=270, labelpad=15, fontsize=15)
cg.cax.tick_params(axis='y', labelsize=15)

legend_handles = [
    Patch(facecolor=cluster_color_map[cid], label=f"Cluster {cid}") 
    for cid in unique_ids
]
#cg.ax_heatmap.legend(
#    handles=legend_handles,
#    title="Sleep Cluster",
#    loc="upper left",
#    bbox_to_anchor=(1.02,1),
#    borderaxespad=0
#)

plt.tight_layout()
plt.savefig(f'../data/results/figures/sleep_heatmap_{BIN_HOURS}h_{CLUSTER_THRESHOLD}.pdf', dpi=300)
plt.show()

# raw sleep_cluster indexed by integer aruco_id
sleep_cluster = pd.Series(cluster_ids, index=heat_df_clean.index, name='sleep_cluster')


# ─── 2) Load & prepare low‑res + high‑res metrics ─────────────────────────────
low_paths = [p for p in glob.glob(LOW_GLOB) if "-2_" not in os.path.basename(p)]
low_dfs = []
for p in low_paths:
    tmp = pd.read_csv(p, index_col="aruco_id")
    prefix = os.path.splitext(os.path.basename(p))[0]
    tmp.index = tmp.index.map(lambda aid: f"{prefix}_{aid}")
    low_dfs.append(tmp)
df_low = pd.concat(low_dfs, axis=0)
df_low["group"] = "low_res"
cols_low = df_low.columns.drop("group")
df_low[cols_low] = StandardScaler().fit_transform(df_low[cols_low].values)

df_high = pd.read_csv(HIGH_PATH, index_col="aruco_id")
df_high.index = df_high.index.map(lambda aid: f"high_{aid}")
df_high["group"] = "high_res"
cols_high = df_high.columns.drop("group")
df_high[cols_high] = StandardScaler().fit_transform(df_high[cols_high].values)

df = pd.concat([df_low, df_high], axis=0)
print(f"Combined {len(df_low)} low-res + {len(df_high)} high-res → {len(df)} rows")


# ─── 3) UMAP → 3D embedding & HDBSCAN ─────────────────────────────────────────
X = df.drop(columns="group").values
emb = umap.UMAP(n_neighbors=30, min_dist=0.0, n_components=3, random_state=SEED).fit_transform(X)

labels = hdbscan.HDBSCAN(min_cluster_size=5, min_samples=10, metric="euclidean") \
                 .fit_predict(emb)
df["umap_cluster"] = labels


# ─── 4) Map sleep clusters only onto high_res rows ───────────────────────────
# recover integer ID from the prefixed index
df["base_id"] = df.index.map(lambda s: int(s.rsplit("_", 1)[-1]))

# init and mask
df["sleep_cluster"] = np.nan
mask_high = df["group"] == "high_res"

# map only high_res back to integer‐indexed sleep_cluster
df.loc[mask_high, "sleep_cluster"] = df.loc[mask_high, "base_id"].map(sleep_cluster)

# color mapping (NaN → grey)
colors = df["sleep_cluster"].map(cluster_color_map).fillna("lightgrey")


# ─── 5) Plot 2D UMAP colored by sleep cluster (high_res only) ────────────────
plt.figure(figsize=(8,6))
plt.scatter(
    emb[~mask_high,0], emb[~mask_high,1],
    c="lightgrey", s=10, label="low_res"
)
plt.scatter(
    emb[mask_high,0], emb[mask_high,1],
    c=colors[mask_high], s=10, label="high_res (sleep cluster)"
)
plt.legend(loc="upper right")
plt.title("UMAP (2D) — sleep clusters on high_res only")
plt.xlabel("UMAP 1"); plt.ylabel("UMAP 2")
plt.tight_layout()
plt.show()


# ─── 6) Plot 3D UMAP colored by sleep cluster (high_res only) ────────────────
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(
    emb[~mask_high,0], emb[~mask_high,1], emb[~mask_high,2],
    c="lightgrey", s=10, label="low_res"
)
ax.scatter(
    emb[mask_high,0], emb[mask_high,1], emb[mask_high,2],
    c=colors[mask_high], s=10, label="high_res (sleep cluster)"
)
ax.set(
    title="UMAP (3D) — sleep clusters on high_res only",
    xlabel="UMAP 1", ylabel="UMAP 2", zlabel="UMAP 3"
)
ax.view_init(elev=30, azim=45)
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()
# ─── 7) Plot UMAP clusters in 2D ───────────────────────────────────────────────
cluster_labels = df["umap_cluster"].values
mask_noise    = cluster_labels < 0

plt.figure(figsize=(8,6))
# plot noise in light grey
plt.scatter(
    emb[mask_noise, 0], emb[mask_noise, 1],
    c="lightgrey", s=10, label="noise"
)
# plot actual clusters
plt.scatter(
    emb[~mask_noise, 0], emb[~mask_noise, 1],
    c=cluster_labels[~mask_noise],
    cmap="Spectral",
    s=10
)
plt.colorbar(label="HDBSCAN cluster")
plt.legend(markerscale=2, loc="upper right")
plt.title("UMAP (2D) — HDBSCAN clusters on UMAP features")
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.tight_layout()
plt.show()


# ─── 8) Plot UMAP clusters in 3D ───────────────────────────────────────────────
fig = plt.figure(figsize=(8,6))
ax  = fig.add_subplot(111, projection="3d")
# noise
ax.scatter(
    emb[mask_noise, 0], emb[mask_noise, 1], emb[mask_noise, 2],
    c="lightgrey", s=10, label="noise"
)
# clusters
sc = ax.scatter(
    emb[~mask_noise, 0], emb[~mask_noise, 1], emb[~mask_noise, 2],
    c=cluster_labels[~mask_noise],
    cmap="Spectral",
    s=10
)
fig.colorbar(sc, ax=ax, shrink=0.6, label="HDBSCAN cluster")
ax.set_title("UMAP (3D) — HDBSCAN clusters on UMAP features")
ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")
ax.set_zlabel("UMAP 3")
ax.view_init(elev=30, azim=45)
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# Change the sleep phenotype clustering
#!/usr/bin/env python3
import os
import glob

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan
from mpl_toolkits.mplot3d import Axes3D  # registers 3D projection
from matplotlib.patches import Patch

# ─── Configurations ──────────────────────────────────────────────────────────
BIN_HOURS         = 4
CLUSTER_THRESHOLD = 180
CMAP_NAME         = 'viridis'
SEED              = 42

LOW_DIR   = "../data/prj-ants-main/data/extracted_metric"
LOW_GLOB  = os.path.join(LOW_DIR, "filtered_t*_angle_*_metric.csv")
HIGH_PATH = "../data/p-High_res_social_clustering/high_res_metrics.csv"


# ─── 1) Sleep clustering & heatmap ────────────────────────────────────────────
data_binned = (
    pivot_sleep
      .resample(f'{BIN_HOURS}H', closed='left', label='left')
      .mean()
      .iloc[1:]
)
heat_df_clean = data_binned.T.dropna(how='any')

dist_vec    = pdist(heat_df_clean.values, metric='euclidean')
row_linkage = linkage(dist_vec, method='ward')
cluster_ids = fcluster(row_linkage, t=CLUSTER_THRESHOLD, criterion='distance')

unique_ids        = np.unique(cluster_ids)
palette           = sns.color_palette("tab10", len(unique_ids))
cluster_color_map = {cid: palette[i] for i, cid in enumerate(unique_ids)}
row_colors        = pd.Series(cluster_ids, index=heat_df_clean.index).map(cluster_color_map)

cg = sns.clustermap(
    heat_df_clean,
    row_linkage = row_linkage,
    col_cluster = False,
    cmap        = CMAP_NAME,
    row_colors  = row_colors,
    figsize     = (10, 13),
    cbar_pos    = (0.91, 0.42, 0.02, 0.4454)
)
for lc in cg.ax_row_dendrogram.collections:
    lc.set_linewidth(2)
cg.ax_row_dendrogram.axvline(x=CLUSTER_THRESHOLD, color='grey', linestyle='--', linewidth=2)

xticks   = cg.ax_heatmap.get_xticklabels()
half_bin = pd.Timedelta(hours=BIN_HOURS/2)
new_xticks = [(pd.to_datetime(lbl.get_text()) + half_bin).strftime('%H:%M') for lbl in xticks]
cg.ax_heatmap.set_xticklabels(new_xticks, rotation=0, ha='center')
cg.ax_heatmap.tick_params(axis='x', labelsize=15)
cg.ax_heatmap.set_yticks([])
cg.ax_heatmap.set_xlabel([])
cg.cax.set_ylabel('Sleep duration (sec/hour)', rotation=270, labelpad=15, fontsize=15)
cg.cax.tick_params(axis='y', labelsize=15)

legend_handles = [
    Patch(facecolor=cluster_color_map[cid], label=f"Cluster {cid}") 
    for cid in unique_ids
]
cg.ax_heatmap.legend(
    handles=legend_handles,
    title="Sleep Cluster",
    loc="upper left",
    bbox_to_anchor=(1.02,1),
    borderaxespad=0
)

plt.tight_layout()
#plt.savefig(f'../data/results/figures/sleep_heatmap_{BIN_HOURS}h_{CLUSTER_THRESHOLD}.pdf', dpi=300)
plt.show()

# raw sleep_cluster indexed by integer aruco_id
sleep_cluster = pd.Series(cluster_ids, index=heat_df_clean.index, name='sleep_cluster')


# ─── 2) Load & prepare low‑res + high‑res metrics ─────────────────────────────
low_paths = [p for p in glob.glob(LOW_GLOB) if "-2_" not in os.path.basename(p)]
low_dfs = []
for p in low_paths:
    tmp = pd.read_csv(p, index_col="aruco_id")
    prefix = os.path.splitext(os.path.basename(p))[0]
    tmp.index = tmp.index.map(lambda aid: f"{prefix}_{aid}")
    low_dfs.append(tmp)
df_low = pd.concat(low_dfs, axis=0)
df_low["group"] = "low_res"
cols_low = df_low.columns.drop("group")
df_low[cols_low] = StandardScaler().fit_transform(df_low[cols_low].values)

df_high = pd.read_csv(HIGH_PATH, index_col="aruco_id")
df_high.index = df_high.index.map(lambda aid: f"high_{aid}")
df_high["group"] = "high_res"
cols_high = df_high.columns.drop("group")
df_high[cols_high] = StandardScaler().fit_transform(df_high[cols_high].values)

df = pd.concat([df_low, df_high], axis=0)
print(f"Combined {len(df_low)} low-res + {len(df_high)} high-res → {len(df)} rows")


# ─── 3) UMAP → 3D embedding & HDBSCAN ─────────────────────────────────────────
X = df.drop(columns="group").values
emb = umap.UMAP(n_neighbors=30, min_dist=0.0, n_components=3, random_state=SEED).fit_transform(X)

labels = hdbscan.HDBSCAN(min_cluster_size=5, min_samples=10, metric="euclidean") \
                 .fit_predict(emb)
df["umap_cluster"] = labels


# ─── 4) Map sleep clusters only onto high_res rows ───────────────────────────
# recover integer ID from the prefixed index
df["base_id"] = df.index.map(lambda s: int(s.rsplit("_", 1)[-1]))

# init and mask
df["sleep_cluster"] = np.nan
mask_high = df["group"] == "high_res"

# map only high_res back to integer‐indexed sleep_cluster
df.loc[mask_high, "sleep_cluster"] = df.loc[mask_high, "base_id"].map(sleep_cluster)

# color mapping (NaN → grey)
colors = df["sleep_cluster"].map(cluster_color_map).fillna("lightgrey")


# ─── 5) Plot 2D UMAP colored by sleep cluster (high_res only) ────────────────
import matplotlib.pyplot as plt

# convert mm to inches
mm_to_inch = 1 / 25.4
fig_size = (50 * mm_to_inch, 50 * mm_to_inch)  # 50 mm × 50 mm

# update font sizes
plt.rcParams.update({
    'font.size': 7,
    'axes.titlesize': 7,
    'axes.labelsize': 7,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6
})

# Plot UMAP (2D) — colored by sleep cluster on high_res only
fig, ax = plt.subplots(figsize=fig_size)

# plot low_res points in light grey
ax.scatter(
    emb[~mask_high, 0],
    emb[~mask_high, 1],
    c="lightgrey",
    s=10,
    label="low_res"
)

# plot high_res (sleep cluster) points
ax.scatter(
    emb[mask_high, 0],
    emb[mask_high, 1],
    c=colors[mask_high],
    s=10,
    label="high_res (sleep cluster)"
)

# equal aspect ratio
ax.set_aspect('equal', 'box')

# decorations
ax.legend(loc="upper right", frameon=False)
ax.set_title("UMAP (2D) — sleep clusters on high_res only", pad=4)
ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")

plt.tight_layout()
plt.savefig("../data/results/figures/Social_role/sleep_cluster_on_umap.pdf")
plt.show()


# ─── 6) Plot 3D UMAP colored by sleep cluster (high_res only) ────────────────
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(
    emb[~mask_high,0], emb[~mask_high,1], emb[~mask_high,2],
    c="lightgrey", s=10, label="low_res"
)
ax.scatter(
    emb[mask_high,0], emb[mask_high,1], emb[mask_high,2],
    c=colors[mask_high], s=10, label="high_res (sleep cluster)"
)
ax.set(
    title="UMAP (3D) — sleep clusters on high_res only",
    xlabel="UMAP 1", ylabel="UMAP 2", zlabel="UMAP 3"
)
ax.view_init(elev=30, azim=45)
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()
# ─── 7) Plot UMAP clusters in 2D ───────────────────────────────────────────────
cluster_labels = df["umap_cluster"].values
mask_noise    = cluster_labels < 0

plt.figure(figsize=(8,6))
# plot noise in light grey
plt.scatter(
    emb[mask_noise, 0], emb[mask_noise, 1],
    c="lightgrey", s=10, label="noise"
)
# plot actual clusters
plt.scatter(
    emb[~mask_noise, 0], emb[~mask_noise, 1],
    c=cluster_labels[~mask_noise],
    cmap="Spectral",
    s=10
)
plt.colorbar(label="HDBSCAN cluster")
plt.legend(markerscale=2, loc="upper right")
plt.title("UMAP (2D) — HDBSCAN clusters on UMAP features")
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.tight_layout()
plt.show()


# ─── 8) Plot UMAP clusters in 3D ───────────────────────────────────────────────
fig = plt.figure(figsize=(8,6))
ax  = fig.add_subplot(111, projection="3d")
# noise
ax.scatter(
    emb[mask_noise, 0], emb[mask_noise, 1], emb[mask_noise, 2],
    c="lightgrey", s=10, label="noise"
)
# clusters
sc = ax.scatter(
    emb[~mask_noise, 0], emb[~mask_noise, 1], emb[~mask_noise, 2],
    c=cluster_labels[~mask_noise],
    cmap="Spectral",
    s=10
)
fig.colorbar(sc, ax=ax, shrink=0.6, label="HDBSCAN cluster")
ax.set_title("UMAP (3D) — HDBSCAN clusters on UMAP features")
ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")
ax.set_zlabel("UMAP 3")
ax.view_init(elev=30, azim=45)
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

data_binned
pivot_sleep
import os
import seaborn as sns
import numpy as np
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

# make sure the folder exists
out_dir = "../data/results/figures/Sleep_pattern"
os.makedirs(out_dir, exist_ok=True)

# parameters
times        = ["14:00","18:00","02:00"]
labels       = ["Baseline","SD","Recovery"]
pairs        = [("14:00","18:00"), ("18:00","02:00"), ("14:00","02:00")]
clusters     = sorted(df_wide["cluster"].unique())
inch         = 25.4

# annotation settings
annot_base   = 230
annot_offset = 15
y_annots     = [annot_base + annot_offset*i for i in range(len(pairs))]
max_y_lim    = y_annots[-1] + annot_offset + 10

# bar colors
bar_colors = ["gray","red","blue"]

for cl in clusters:
    df_cl   = df_wide[df_wide["cluster"] == cl]
    df_long = (
        df_cl
        .reset_index()
        .melt(id_vars="aruco_id", value_vars=times,
              var_name="time_of_day", value_name="sleep")
    )

    fig, ax = plt.subplots(figsize=(70/inch, 70/inch))

    # bars = means ± SEM
    means = df_cl[times].mean()
    sems  = df_cl[times].std(ddof=1)/np.sqrt(len(df_cl))
    ax.bar(times, means, yerr=sems, capsize=5,
           color=bar_colors, zorder=0)

    # connecting lines
    for _, grp in df_long.groupby("aruco_id"):
        xs = [times.index(t) for t in grp["time_of_day"]]
        ys = grp["sleep"]
        ax.plot(xs, ys, color="gray", alpha=0.6, linewidth=0.8, zorder=1)

    # swarm
    sns.swarmplot(x="time_of_day", y="sleep", data=df_long,
                  ax=ax, color="black", size=3, zorder=2)

    # labels / limits
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max_y_lim)
    ax.set_title(f"Cluster {cl}: Sleep at Baseline, SD & Recovery")
    ax.set_ylabel("Sleep (sec)")
    ax.set_xlabel("Condition")

    # paired tests + BH + horizontal asterisks
    pvals = [ttest_rel(df_cl[t1], df_cl[t2], nan_policy="omit")[1]
             for t1, t2 in pairs]
    _, p_corr, _, _ = multipletests(pvals, method="fdr_bh")

    for i, (t1, t2) in enumerate(pairs):
        x1, x2 = times.index(t1), times.index(t2)
        y_line = y_annots[i] + annot_offset/2
        ax.hlines(y_line, x1, x2, color="black", linewidth=1, zorder=3)
        sig = "***" if p_corr[i]<0.001 else "**" if p_corr[i]<0.01 else "*" if p_corr[i]<0.05 else "ns"
        ax.text((x1+x2)/2, y_line, sig, ha="center", va="bottom", zorder=4)

    plt.tight_layout()

    # ---- save as PDF ----
    out_path = os.path.join(out_dir, f"cluster_{cl}.pdf")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.show(fig)   # close to free memory

df_long