import os
import re
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ==========================================
# 1. CONFIGURATION
# ==========================================
# Update this to your absolute path
BASE_DIRECTORY = '/home/juliet/JULIET/260202_Reanalyze/data' 
OUTPUT_FOLDER = os.path.join(BASE_DIRECTORY, "combined_data_12_17_aruco")

# Parallelism Settings
# set to 100 or leave as None to use all available cores automatically
MAX_WORKERS = None  

# Camera Settings
TARGET_CAMERAS = ["cam12", "cam17"]
BODY_PARTS = [f"BP{i}" for i in range(9)] 

# Regex for "start_YYYY-MM-DD-HH-MM-SS"
TIMESTAMP_PATTERN = re.compile(r"(start_\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")

# ==========================================
# 2. DATA PROCESSING FUNCTIONS (Worker Logic)
# ==========================================

def get_start_frame(filename):
    """Extract start frame number from filename string."""
    match = re.search(r"frames_(\d+)-", filename)
    return int(match.group(1)) if match else 0

def load_data_pairs(track_path):
    """
    Loads the track NPY file and finds the matching ArUco ID NPY file.
    Returns: (tracks, aruco_ids)
    """
    if not os.path.exists(track_path):
        return None, None
        
    try:
        # 1. Load Tracks
        tracks = np.load(track_path)

        # 2. Construct ArUco ID Path
        folder_path = os.path.dirname(track_path)
        filename = os.path.basename(track_path)
        
        # Look for _arucoIds.npy
        id_filename = filename.replace('.npy', '_arucoIds.npy')
        id_path = os.path.join(folder_path, "aruco_ids", id_filename)

        # 3. Load IDs
        if os.path.exists(id_path):
            ids = np.load(id_path)
            ids = ids.flatten() # Flatten (1, 20) to (20,)
        else:
            # Fallback: Create dummy IDs matching number of tracks
            ids = np.arange(tracks.shape[0])

        return tracks, ids
    except Exception as e:
        print(f"    [Error] Corrupt file {track_path}: {e}")
        return None, None

def convert_to_df(tracks, ids, start_frame, camera_name):
    """
    Vectorized conversion of 4D Tracks + IDs to DataFrame.
    """
    # Tracks Shape: (Animals, XY, BodyParts, Frames)
    try:
        n_animals, n_dims, n_bps, n_frames = tracks.shape

        if n_animals != ids.size:
            return None

        # --- Generate Indices ---
        frames = np.arange(n_frames) + start_frame
        animals = np.arange(n_animals)
        bps = np.arange(n_bps)

        # --- Flatten Data ---
        # Transpose to: (Frames, Animals, BodyParts, XY)
        tracks_t = tracks.transpose(3, 0, 2, 1) 
        x_flat = tracks_t[..., 0].flatten()
        y_flat = tracks_t[..., 1].flatten()

        # --- Create Index Columns ---
        col_frames = np.repeat(frames, n_animals * n_bps)
        col_animals_idx = np.tile(np.repeat(animals, n_bps), n_frames)
        col_bps_idx = np.tile(bps, n_frames * n_animals)

        # --- Map to Real Values ---
        col_real_ids = ids[col_animals_idx]
        bp_names = np.array(BODY_PARTS)
        col_bp_names = bp_names[col_bps_idx]

        # --- Assemble DataFrame ---
        df = pd.DataFrame({
            "Frame": col_frames,
            "TrackID": col_real_ids,
            "BodyPart": col_bp_names,
            "x": x_flat,
            "y": y_flat,
            "Camera": camera_name # Tag immediately
        })
        return df
    except Exception as e:
        print(f"    [Error] Conversion failed for {camera_name}: {e}")
        return None

# ==========================================
# 3. WORKER ENTRY POINT
# ==========================================

def process_timestamp_group(timestamp, file_info_list):
    """
    Runs on a single CPU core.
    Loads files -> Converts to DF -> Merges Cameras -> Saves Combined CSV.
    """
    dfs_to_merge = []
    
    # 1. Load and Convert all files for this timestamp
    for info in file_info_list:
        f_path = info['path']
        cam_id = info['cam']
        
        tracks, ids = load_data_pairs(f_path)
        if tracks is not None:
            start_frame = get_start_frame(os.path.basename(f_path))
            df = convert_to_df(tracks, ids, start_frame, cam_id)
            if df is not None:
                dfs_to_merge.append(df)
    
    if not dfs_to_merge:
        return f"Skipped {timestamp} (No valid data)"

    # 2. Combine (Merge Camera Views)
    combined_df = pd.concat(dfs_to_merge, ignore_index=True)

    # 3. Save (Directly save combined data without refinement)
    output_filename = f"{timestamp}_combined.csv"
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)
    combined_df.to_csv(output_path, index=False)
    
    return f"Success {timestamp}: Saved {len(combined_df)} rows"

# ==========================================
# 4. MAIN DRIVER
# ==========================================
def main():
    # Setup Output Directory
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    print(f"Output Directory: {OUTPUT_FOLDER}")
    
    # --- Step 1: Scan and Group Files ---
    print("Scanning files...")
    tasks_map = {} # { 'start_2024...': [ {'path':..., 'cam':...}, ... ] }

    for cam in TARGET_CAMERAS:
        refined_dir = os.path.join(BASE_DIRECTORY, cam, "refined")
        if not os.path.exists(refined_dir):
            print(f"Warning: Directory not found: {refined_dir}")
            continue

        # Find all NPY files (excluding ID files)
        files = [f for f in os.listdir(refined_dir) 
                 if f.endswith('.npy') and "arucoIds" not in f]
        
        for f in files:
            # Extract timestamp to group files
            match = TIMESTAMP_PATTERN.search(f)
            if match:
                timestamp = match.group(1)
                if timestamp not in tasks_map:
                    tasks_map[timestamp] = []
                
                tasks_map[timestamp].append({
                    'path': os.path.join(refined_dir, f),
                    'cam': cam
                })

    print(f"Found {len(tasks_map)} unique timestamps (jobs) to process.")

    # --- Step 2: Parallel Execution ---
    job_args = [(ts, files) for ts, files in tasks_map.items()]

    workers = MAX_WORKERS if MAX_WORKERS else multiprocessing.cpu_count()
    print(f"Starting Pool with {workers} workers...")

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(process_timestamp_group, ts, files) for ts, files in job_args]
        
        completed = 0
        total = len(futures)
        for future in futures:
            try:
                result = future.result()
                completed += 1
                if completed % 10 == 0:
                    print(f"Progress: {completed}/{total} - {result}")
            except Exception as exc:
                print(f"Job generated an exception: {exc}")

    print("\nAll Parallel Jobs Complete.")

if __name__ == "__main__":
    main()