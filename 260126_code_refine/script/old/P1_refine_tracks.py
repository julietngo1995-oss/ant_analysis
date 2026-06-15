import numpy as np
import os
import glob
import argparse
import h5py
import re
from scipy.ndimage import median_filter

def interpolate_nans(time, positions):
    nan_mask = np.isnan(positions)
    not_nan_indices = np.arange(len(positions))[~nan_mask]
    nan_indices = np.arange(len(positions))[nan_mask]
    positions[nan_indices] = np.interp(nan_indices, not_nan_indices, positions[not_nan_indices])
    return positions

def detect_jumps_with_nans(track, threshold):
    x = track[:, 0]
    y = track[:, 1]
    n = len(x)
    jump_id = np.zeros(n, dtype=bool)

    for i in range(1, n):
        if np.isnan(x[i]) or np.isnan(y[i]):
            for j in range(i + 1, n):
                if not np.isnan(x[j]) and not np.isnan(y[j]):
                    distance = np.sqrt((x[j] - x[i-1])**2 + (y[j] - y[i-1])**2)
                    if distance > threshold:
                        jump_id[i:j] = True
                    break
    return jump_id

def filter_arcuo_tracks(tracks):
    counts = np.sum(tracks[:, :, 0] > 0, axis=0)
    max_count = np.max(counts)
    aruco_ids = np.where(counts > (max_count / 2))
    id_tracks = tracks[:, aruco_ids[0], :]
    id_tracks = np.swapaxes(id_tracks, 1, 0)
    id_tracks[id_tracks == 0] = np.nan

    scale = 0.025  # mm/pixel
    FPS = 28  # frames/sec
    SpeedTh = 36  # mm/sec

    speed = np.linalg.norm(np.diff(id_tracks, axis=1), axis=2) * scale * FPS

    thresh_id = np.hstack([speed > SpeedTh, np.full((speed.shape[0], 1), False)])

    for i in range(id_tracks.shape[0]):
        id_tracks[i, thresh_id[i, :], 0] = np.nan
        id_tracks[i, thresh_id[i, :], 1] = np.nan

    filtered_tracks = np.zeros_like(id_tracks)
    jump_ids = np.zeros_like(id_tracks, dtype=bool)

    for i, track in enumerate(id_tracks):
        jump_ids[i, :, 0] = detect_jumps_with_nans(track, 500)
        jump_ids[i, :, 1] = jump_ids[i, :, 0]
        filtered_tracks[i, :, 0] = interpolate_nans(range(0, track.shape[1]), track[:, 0])
        filtered_tracks[i, :, 1] = interpolate_nans(range(0, track.shape[1]), track[:, 1])

    filtered_tracks[jump_ids] = np.nan
    return filtered_tracks, aruco_ids

def extract_frame_numbers(filename):
    pattern = r"frames_(\d+)-(\d+)\.analysis\.h5"
    match = re.search(pattern, filename)

    if match:
        start_frame_num = int(match.group(1))
        end_frame_num = int(match.group(2))
        return start_frame_num, end_frame_num
    else:
        raise ValueError("Filename does not match the expected pattern")

def link_to_sleap(filtered_tracks, sleap_file, d_thresh):
    frames = extract_frame_numbers(sleap_file)
    with h5py.File(sleap_file, 'r') as f:
        tracks_matrix = f['tracks'][:, :, :, frames[0]-1:frames[1]]

    sleap_instance_num, _, posture_num, frame_num = tracks_matrix.shape
    aruco_instance_num, frame_num, _ = filtered_tracks.shape

    refined_tracks = np.nan * np.ones((aruco_instance_num, 2, posture_num, frame_num))
    for frame in range(frame_num):
        for aruco_ind in range(aruco_instance_num):
            curr_aruco = filtered_tracks[aruco_ind, frame, :]
            curr_sleaps = tracks_matrix[:, :, 8, frame]
            distances = np.sqrt(np.sum((curr_sleaps - curr_aruco)**2, axis=1))
            distances[np.isnan(distances)] = d_thresh
            curr_id = np.argmin(distances)
            if np.min(distances) < d_thresh:
                refined_tracks[aruco_ind, :, :, frame] = tracks_matrix[curr_id, :, :, frame]

    return refined_tracks

def apply_median_filter(filtered_tracks, window=28*5):
    cleaned_tracks = np.copy(filtered_tracks)
    num_animals, num_time_points, num_positions = filtered_tracks.shape
    
    for animal in range(num_animals):
        for position in range(num_positions):
            cleaned_tracks[animal, :, position] = median_filter(filtered_tracks[animal, :, position], size=window)
    
    return cleaned_tracks

def remove_outliers_with_distance(filtered_tracks, smoothed_tracks, threshold=2):
    distances = np.linalg.norm(filtered_tracks - smoothed_tracks, axis=2)
    std_distance = np.nanstd(distances,axis=1,keepdims=True)
    outlier_mask = distances > threshold * std_distance
    cleaned_tracks = np.copy(filtered_tracks)
    for i in range(filtered_tracks.shape[0]):
        for j in range(filtered_tracks.shape[1]):
            if outlier_mask[i, j]:
                cleaned_tracks[i, j] = smoothed_tracks[i, j]
    
    return cleaned_tracks

def process_files(camera_number, force_process=False):
    h5_path = os.path.join("/workspace/sleap_result/30min_segments/", camera_number)
    aruco_path = os.path.join(h5_path, "aruco")
    refined_path = os.path.join(h5_path, "refined")
    tag_path = os.path.join(h5_path, "refined", "aruco_ids")
    os.makedirs(refined_path, exist_ok=True)
    os.makedirs(tag_path, exist_ok=True)
    print("process")
    log_file = os.path.join(h5_path, "P1_error_log.txt")

    analysis_files = glob.glob(os.path.join(h5_path, "*.analysis.h5"))

    for sleap_file in analysis_files:
        base_name = os.path.splitext(os.path.basename(sleap_file))[0]
        print(f"Processing {base_name}")

        com_file = os.path.join(aruco_path, f"{base_name}.h5.npyaruco_com.npy")
        tracks_file = os.path.join(aruco_path, f"{base_name}.h5.npyaruco_tracks.npy")
        output_file = os.path.join(refined_path, f"{base_name}_refined.npy")
        output_file_ids = os.path.join(tag_path, f"{base_name}_refined_arucoIds.npy")

        if not force_process and os.path.exists(output_file) and os.path.exists(output_file_ids):
            print(f"Output files for {base_name} already exist, skipping.")
            continue

        if os.path.exists(com_file) and os.path.exists(tracks_file):
            try:
                print(f"Processing tracks for {base_name}")
                com = np.load(com_file)
                tracks = np.load(tracks_file)

                filtered_tracks, aruco_ids = filter_arcuo_tracks(tracks)
                refined_tracks = link_to_sleap(filtered_tracks, sleap_file, 100)
                refined_tracks[:, :, 8, :] = filtered_tracks.transpose(0, 2, 1)

                np.save(output_file, refined_tracks)
                np.save(output_file_ids, aruco_ids)
                print(f"Saved refined tracks to {output_file}")

            except Exception as e:
                with open(log_file, "a") as log:
                    log.write(f"Error processing {sleap_file}: {e}\n")
                print(f"Error processing {sleap_file}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Process analysis.h5 and corresponding npy files.")
    parser.add_argument("camera_number", type=str, help="Path to the directory containing the analysis.h5 files.")
    parser.add_argument("--force", action="store_true", help="Force processing of all files regardless of existing output files.")
    args = parser.parse_args()

    process_files(args.camera_number, args.force)

if __name__ == "__main__":
    main()
