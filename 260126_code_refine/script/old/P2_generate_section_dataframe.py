import numpy as np
import pandas as pd
import os
import argparse
from scipy import signal

def sample_entropy_multivariate(data, m=2, r=None):
    """
    Calculate the sample entropy of a multivariate time series.
    
    Parameters:
        data: numpy array with shape (d, L) where d is the number of dimensions 
              and L is the window length. Each column represents a time point.
        m: Embedding dimension (default=2).
        r: Tolerance for matching. If None, set as 0.2 * std of flattened data.
        
    Returns:
        sampen: Sample entropy.
    """
    data = np.array(data).T  # shape: (L, d)
    N = data.shape[0]
    if r is None:
        r = 0.2 * np.std(data, ddof=1)
    
    def _phi(m):
        templates = np.array([data[i: i + m].flatten() for i in range(N - m + 1)])
        n_templates = templates.shape[0]
        count = 0
        for i in range(n_templates):
            for j in range(i+1, n_templates):
                if np.max(np.abs(templates[i] - templates[j])) <= r:
                    count += 1
        total_pairs = n_templates * (n_templates - 1) / 2.0
        return count, total_pairs

    count_m, _ = _phi(m)
    count_m1, _ = _phi(m+1)
    if count_m == 0 or count_m1 == 0:
        return np.inf
    sampen = -np.log(count_m1 / count_m)
    return sampen

def replace_nans(signal_array):
    """Replace NaN values with the mean of the valid elements."""
    if np.isnan(signal_array).any():
        return np.where(np.isnan(signal_array), np.nanmean(signal_array), signal_array)
    else:
        return signal_array

def compute_spectrum_from_position(pos_signal, fs, n_fft):
    """
    Compute the power spectrum of a position signal.
    
    Parameters:
        pos_signal: 1D numpy array (length L, e.g., 14).
        fs: Sampling frequency in Hz.
        n_fft: FFT length (will zero-pad pos_signal to this length).
        
    Returns:
        power_spec: 1D numpy array of length (n_fft//2+1) with power spectral density values.
    """
    pos_signal = replace_nans(pos_signal)
    padded = np.zeros(n_fft)
    L = len(pos_signal)
    padded[:L] = pos_signal
    fft_vals = np.fft.rfft(padded, n=n_fft)
    power_spec = (np.abs(fft_vals)**2) / (fs * n_fft)
    return power_spec

def calculate_activity(tracks, aruco_ids, epoch_length=14):
    """
    Calculate activity features, sample entropy for antenna positions,
    and compute the power spectrum (per epoch) from the position signals.
    
    For spectral features:
      - For each epoch, the code uses the raw position signals (x and y) of the left and right antenna.
      - Left antenna is assumed to be body part index 5; right antenna is body part index 7.
      - For each antenna and each coordinate, the 1D signal (of length epoch_length) is zero-padded to n_fft samples.
      - The power spectrum is computed (one-sided FFT) and then the x and y spectra are averaged.
      - Finally, the averaged spectra from left and right antennas are averaged element-wise.
      - The result is a 33-element vector (if n_fft=64), which is stored in separate columns.
    
    Parameters:
        tracks: numpy array of shape (num_animals, num_positions, num_body_parts, num_time_points).
        aruco_ids: numpy array of aruco IDs.
        epoch_length: Number of timepoints per epoch.
        
    Returns:
        activity_df: A pandas DataFrame with one row per epoch, including the spectral features.
    """
    num_animals, num_positions, num_body_parts, num_time_points = tracks.shape
    center_body_part_idx = 8
    antenna_body_parts = [0, 4, 5, 6, 7]  # for other features
    
    fs = 28.0  # sampling frequency in Hz
    n_fft = 64  # chosen so that the FFT produces 64//2 + 1 = 33 frequency bins.
    
    activity_data = []
    
    # For each animal (for non-spectral features, we use antenna_joint etc.)
    for animal_idx in range(num_animals):
        center_positions = tracks[animal_idx, :, center_body_part_idx, :]
        antenna = tracks[animal_idx, :, antenna_body_parts, :]  # shape: (2, len(antenna_body_parts), num_time_points)
        d = antenna.shape[0] * antenna.shape[1]
        antenna_joint = antenna.reshape(d, num_time_points)
        
        for start_frame in range(0, num_time_points, epoch_length):
            end_frame = min(start_frame + epoch_length, num_time_points)
            
            # --- Other Activity Features ---
            segment = center_positions[:, start_frame:end_frame]
            distances = np.sqrt(np.sum(np.diff(segment, axis=1)**2, axis=0)) * 0.025
            accumulated_distance = np.nansum(distances)
            median_speed = np.nanmedian(distances * fs)
            elapsed_time = start_frame / fs
            
            vectors_0_1 = tracks[animal_idx, :, 1, start_frame:end_frame].T - tracks[animal_idx, :, 0, start_frame:end_frame].T
            vectors_0_4 = tracks[animal_idx, :, 4, start_frame:end_frame].T - tracks[animal_idx, :, 0, start_frame:end_frame].T
            vectors_0_6 = tracks[animal_idx, :, 6, start_frame:end_frame].T - tracks[animal_idx, :, 0, start_frame:end_frame].T
            vectors_4_0 = -vectors_0_4
            vectors_4_5 = tracks[animal_idx, :, 5, start_frame:end_frame].T - tracks[animal_idx, :, 4, start_frame:end_frame].T
            vectors_6_0 = -vectors_0_6
            vectors_6_7 = tracks[animal_idx, :, 7, start_frame:end_frame].T - tracks[animal_idx, :, 6, start_frame:end_frame].T
            vectors_1_3 = tracks[animal_idx, :, 3, start_frame:end_frame].T - tracks[animal_idx, :, 1, start_frame:end_frame].T

            def calc_angle(v1, v2):
                ang1 = np.arctan2(v1[:,1], v1[:,0])
                ang2 = np.arctan2(v2[:,1], v2[:,0])
                diff_deg = np.degrees(ang2 - ang1)
                return np.mod(diff_deg + 360, 360)

            angle_A = calc_angle(vectors_0_1, vectors_0_4)
            angle_B = calc_angle(vectors_0_1, vectors_0_6)
            angle_C = calc_angle(vectors_4_0, vectors_4_5)
            angle_D = calc_angle(vectors_6_0, vectors_6_7)
            angle_head = calc_angle(-vectors_0_1, vectors_1_3)

            avg_angle_A = 360 - np.nanmean(angle_A)
            avg_angle_B = np.nanmean(angle_B)
            avg_angle_C = np.nanmean(angle_C)
            avg_angle_D = 360 - np.nanmean(angle_D)
            avg_angle_head = np.nanmean(angle_head)

            angular_velocity_A = np.nanmean(np.diff(angle_A))
            angular_velocity_B = np.nanmean(np.diff(angle_B))
            angular_velocity_C = np.nanmean(np.diff(angle_C))
            angular_velocity_D = np.nanmean(np.diff(angle_D))
            angular_velocity_head = np.nanmean(np.diff(angle_head))
            avg_angular_velocity = np.nanmean([angular_velocity_A, angular_velocity_B, angular_velocity_C, angular_velocity_D])
            avg_angular_velocity_head = angular_velocity_head

            sample_entropy = sample_entropy_multivariate(antenna_joint[:, start_frame:end_frame], m=2, r=None)
            
            # --- Compute Spectral Features from Antenna Position Signals ---
            # For each antenna, we will compute spectra from the raw position signals for x and y,
            # then average the x and y spectra, and then average left and right.
            # Assume left antenna is body part 5 and right antenna is body part 7.
            
            # Left antenna:
            left_x = tracks[animal_idx, 0, 5, start_frame:end_frame]
            left_y = tracks[animal_idx, 1, 5, start_frame:end_frame]
            spec_left_x = compute_spectrum_from_position(left_x, fs, n_fft)
            spec_left_y = compute_spectrum_from_position(left_y, fs, n_fft)
            left_spec = (spec_left_x + spec_left_y) / 2
            
            # Right antenna:
            right_x = tracks[animal_idx, 0, 7, start_frame:end_frame]
            right_y = tracks[animal_idx, 1, 7, start_frame:end_frame]
            spec_right_x = compute_spectrum_from_position(right_x, fs, n_fft)
            spec_right_y = compute_spectrum_from_position(right_y, fs, n_fft)
            right_spec = (spec_right_x + spec_right_y) / 2
            
            # Average the left and right spectra element-wise.
            avg_spec = (left_spec + right_spec) / 2
            
            # --- Also compute velocity using the center position ---
            dx_center = np.diff(tracks[animal_idx, 0, center_body_part_idx, start_frame:end_frame])
            dy_center = np.diff(tracks[animal_idx, 1, center_body_part_idx, start_frame:end_frame])
            distances_center = np.sqrt(dx_center**2 + dy_center**2)
            total_distance_center = np.sum(distances_center) * 0.025
            epoch_duration = epoch_length / fs
            velocity = total_distance_center / epoch_duration

            # Assemble the features into a dictionary.
            epoch_dict = {
                'animal': animal_idx,
                'aruco_id': int(aruco_ids[:, animal_idx]),
                'elapsed_time': elapsed_time,
                'start_frame': start_frame,
                'end_frame': end_frame,
                'accumulated_distance': accumulated_distance,
                'median_speed': median_speed,
                'avg_angle_A': avg_angle_A,
                'avg_angle_B': avg_angle_B,
                'avg_angle_C': avg_angle_C,
                'avg_angle_D': avg_angle_D,
                'avg_angle_head': avg_angle_head,
                'avg_angular_velocity_A': angular_velocity_A,
                'avg_angular_velocity_B': angular_velocity_B,
                'avg_angular_velocity_C': angular_velocity_C,
                'avg_angular_velocity_D': angular_velocity_D,
                'avg_angular_velocity': avg_angular_velocity,
                'avg_angular_velocity_head': avg_angular_velocity_head,
                'sample_entropy': sample_entropy,
                'velocity': velocity
            }
            # Add spectral features (one value per frequency bin; total n_fft//2+1 columns).
            num_spec_bins = n_fft//2 + 1
            for bin_i in range(num_spec_bins):
                epoch_dict[f"spec_bin_{bin_i}"] = avg_spec[bin_i]
            
            activity_data.append(epoch_dict)

    activity_df = pd.DataFrame(activity_data)
    return activity_df

def main(camera_number, force_process=False):
    try:
        os.listdir("/workspace")
        base_path = "/workspace"
    except Exception as e:
        print(f"Cannot access /workspace: {e}\nSwitching to /mnt/shared2/NOMURA/NOMURA/p-Ants")
        base_path = "/mnt/shared2/NOMURA/NOMURA/p-Ants"
    
    data_path = os.path.join(base_path, f"sleap_result/30min_segments/{camera_number}/refined")
    output_path = os.path.join(data_path, "df")
    os.makedirs(output_path, exist_ok=True)
    log_file = os.path.join(output_path, "P2_error_log.txt")
    
    for file_name in os.listdir(data_path):
        if file_name.endswith('.npy'):
            file_path = os.path.join(data_path, file_name)
            output_file_path = os.path.join(output_path, file_name.replace('.npy', '.csv'))
            
            if not force_process and os.path.exists(output_file_path):
                print(f"Output file for {file_name} already exists, skipping.")
                continue

            tracks = np.load(file_path)
            arucoids_path = os.path.join(
                data_path,
                "aruco_ids",
                os.path.basename(os.path.splitext(file_path)[0] + "_arucoIds.npy")
            )
            if os.path.exists(arucoids_path):
                try:
                    aruco_ids = np.load(arucoids_path)
                    activity_df = calculate_activity(tracks, aruco_ids)
                    activity_df.to_csv(output_file_path, index=False)
                    print(f"Saved {output_file_path}")
                except Exception as e:
                    with open(log_file, "a") as log:
                        log.write(f"Error processing {file_path}: {e}\n")
                    print(f"Error processing {file_path}: {e}")
            else:
                print(f"No matching aruco_ids file for {file_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process npy files to generate activity DataFrames")
    parser.add_argument('camera_number', type=str, help='Camera number (e.g., cam19)')
    parser.add_argument('--force', action='store_true', help='Force processing of all files regardless of existing output files.')
    args = parser.parse_args()
    main(args.camera_number, args.force)
