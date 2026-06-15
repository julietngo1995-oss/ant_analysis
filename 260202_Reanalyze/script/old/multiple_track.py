import cv2
import numpy as np
import os
import re
import glob
import concurrent.futures
import pandas as pd
from datetime import datetime

# =============================================================================
# CONFIGURATION
# =============================================================================

# Paths (Relative)
NPY_DIR_PATH = "data/30min_segments/cam17/refined/"
VIDEO_ROOT_DIR = "data_video/"
CSV_FILE_PATH = "result/results/results_full/before_cluster_log.csv"

# Settings
BODY_PART_IDX = 3  # Index 3 is typically the Thorax/Center
FPS = 28
FINAL_OUTPUT_FILENAME = "combined_cluster_annotation_after_outer2.mp4"
NUM_CORES = 30 

# Frame Sampling Configuration
# Set to 1 to process every frame. 
# Set to 1680 for approx 1 frame every minute (assuming 28 FPS).
FRAME_STEP = 28

# Time Range Filtering
START_TIME = datetime(2024, 1, 17, 20, 0, 0)
END_TIME = datetime(2024, 1, 17, 23, 59, 59)

# Colors for Clusters (BGR Format for OpenCV)
CLUSTER_COLORS = {
    1: (0, 0, 255),    # Red
    2: (0, 255, 0),    # Green
    3: (255, 0, 0),    # Blue
    4: (0, 255, 255),  # Yellow
    'default': (255, 255, 255) # White
}

# Special IDs Configuration
# These IDs will receive the SPECIAL_COLOR regardless of their cluster
SPECIAL_IDS = [20, 21, 31]
SPECIAL_COLOR = (255, 0, 255) # Magenta

# =============================================================================
# SHARED GLOBAL DATA (For Efficient Multiprocessing)
# =============================================================================
global_tracks = None
global_video_path = None
# List of dictionaries: [{'track_idx': int, 'id': int, 'color': (B,G,R)}]
global_ants_to_annotate = [] 
VIDEO_PATH_MAP = {}  # Cache for video paths

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def load_ant_clusters(csv_path):
    """Loads the CSV and creates a mapping of ArucoID -> ClusterID."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    # create dict: {aruco_id: cluster_id}
    cluster_map = dict(zip(df['aruco_id'], df['cluster']))
    return cluster_map

def parse_filename_metadata(filename):
    """Parses NPY filename for timestamp, video name, and frame range."""
    pattern = r"start_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})_video_(.*?)_frames_(\d+)-(\d+)"
    match = re.search(pattern, filename)
    
    if match:
        timestamp_str = match.group(1)
        video_name = match.group(2)
        start_frame = int(match.group(3))
        end_frame = int(match.group(4))
        
        dt_obj = datetime.strptime(timestamp_str, "%Y-%m-%d-%H-%M-%S")
        print(f"Parsed: {filename} -> {dt_obj}, {video_name}, frames {start_frame}-{end_frame}")
        return dt_obj, video_name, start_frame, end_frame
    return None, None, None, None

def index_video_files(root_dir):
    """Recursively finds all video files and populates VIDEO_PATH_MAP."""
    print(f"Indexing videos in {root_dir}...")
    count = 0
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith(('.avi', '.mp4', '.mov', '.mkv')): 
                VIDEO_PATH_MAP[file] = os.path.join(root, file)
                count += 1
    print(f"Found {count} video files.")

def get_video_path(video_name):
    """Retrieves the full path for a video name from the cache."""
    return VIDEO_PATH_MAP.get(video_name)

def load_tracking_data(npy_path):
    """Loads tracks and ArUco IDs."""
    if not os.path.exists(npy_path):
        raise FileNotFoundError(f"NPY file not found: {npy_path}")
        
    tracks = np.load(npy_path)
    
    base_dir = os.path.dirname(npy_path)
    filename = os.path.basename(npy_path)
    aruco_ids_dir = os.path.join(base_dir, 'aruco_ids')
    if not os.path.exists(aruco_ids_dir):
        aruco_ids_dir = base_dir
        
    aruco_filename = filename.replace('.npy', '_arucoIds.npy')
    aruco_path = os.path.join(aruco_ids_dir, aruco_filename)
    
    if not os.path.exists(aruco_path):
        raise FileNotFoundError(f"ArUco IDs file not found at: {aruco_path}")
        
    aruco_ids = np.load(aruco_path)
    return tracks, aruco_ids

# =============================================================================
# PARALLEL WORKER FUNCTION
# =============================================================================

def process_video_chunk(chunk_info):
    """
    Worker function to process a chunk of frames.
    Supports FRAME_STEP to skip frames efficiently (seeking instead of reading).
    """
    chunk_id, start_track_idx, end_track_idx, start_video_frame, width, height = chunk_info
    
    temp_filename = f"temp_chunk_{chunk_id}.mp4"
    
    cap = cv2.VideoCapture(global_video_path)
    if not cap.isOpened():
        return None
    
    # Setup Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_filename, fourcc, FPS, (width, height))
    
    frames_in_chunk = end_track_idx - start_track_idx

    # Logic to find the first frame within this chunk that matches the global sampling grid
    # We treat the beginning of the NPY file (track index 0) as the grid origin.
    # Therefore, we want indices where (start_track_idx + i) % FRAME_STEP == 0
    
    chunk_global_start = start_track_idx
    remainder = chunk_global_start % FRAME_STEP
    
    if remainder == 0:
        first_i = 0
    else:
        first_i = FRAME_STEP - remainder

    # Loop with STEP
    for i in range(first_i, frames_in_chunk, FRAME_STEP):
        # Calculate exact positions
        curr_track_idx = start_track_idx + i
        curr_video_frame = start_video_frame + i
        
        # Seek to the specific frame directly (Faster than reading all intermediates)
        cap.set(cv2.CAP_PROP_POS_FRAMES, curr_video_frame)
        ret, frame = cap.read()
        
        if not ret:
            break
            
        # Iterate over all ants we want to track
        for ant in global_ants_to_annotate:
            ant_track_idx = ant['track_idx']
            color = ant['color']
            aid = ant['id']
            cluster = ant['cluster']
            
            # Get coordinates
            x = global_tracks[ant_track_idx, 0, BODY_PART_IDX, curr_track_idx]
            y = global_tracks[ant_track_idx, 1, BODY_PART_IDX, curr_track_idx]
            
            if not np.isnan(x) and not np.isnan(y):
                ix, iy = int(x), int(y)
                
                # Draw Circle
                cv2.circle(frame, (ix, iy), 20, color, 2)
                
                # Draw Text (ID:Cluster)
                label = f"{aid}:C{cluster}"
                cv2.putText(frame, label, (ix - 20, iy - 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
        out.write(frame)
        
    cap.release()
    out.release()
    return temp_filename

# =============================================================================
# SINGLE FILE PROCESSOR
# =============================================================================

def process_single_npy_file(npy_path, video_path, start_frame_global, end_frame_global, file_index, cluster_map):
    """
    Sets up globals (including the list of ants to track for this specific file)
    and runs parallel processing.
    """
    global global_tracks, global_ants_to_annotate, global_video_path
    
    print(f"\nProcessing File {file_index}: {os.path.basename(npy_path)}")
    print(f"Video Source: {video_path}")

    # 1. Load Data
    try:
        global_tracks, ids = load_tracking_data(npy_path)
        global_video_path = video_path
        ids_flat = ids.flatten()
        
        # 2. Determine which ants to track in this file
        global_ants_to_annotate = []
        
        # Find intersection of CSV IDs and IDs in this NPY file
        for aid, cluster_id in cluster_map.items():
            if aid in ids_flat:
                track_idx = np.where(ids_flat == aid)[0][0]
                
                # Check for special IDs
                if aid in SPECIAL_IDS:
                    color = SPECIAL_COLOR
                else:
                    color = CLUSTER_COLORS.get(cluster_id, CLUSTER_COLORS['default'])
                
                global_ants_to_annotate.append({
                    'id': aid,
                    'track_idx': track_idx,
                    'cluster': cluster_id,
                    'color': color
                })
        
        print(f"  Tracking {len(global_ants_to_annotate)} ants found in this segment.")
        if not global_ants_to_annotate:
            print("  No matching ants found. Skipping.")
            return None

    except Exception as e:
        print(f"  Error loading data: {e}")
        return None

    # 2. Get Video Properties
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  Error: Could not open video file {video_path}")
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # 3. Calculate Chunks
    num_frames_data = global_tracks.shape[3]
    num_frames_meta = end_frame_global - start_frame_global
    total_frames = min(num_frames_data, num_frames_meta)
    
    # If using large steps, adjust chunk size to ensure chunks aren't too small/empty
    # However, keeping original core logic is fine as process_video_chunk handles offsets.
    chunk_size = int(np.ceil(total_frames / NUM_CORES))
    chunks = []
    
    for i in range(NUM_CORES):
        start_idx = i * chunk_size
        if start_idx >= total_frames:
            break
        end_idx = min((i + 1) * chunk_size, total_frames)
        chunk_video_start = start_frame_global + start_idx
        chunk_id = f"{file_index}_{i}"
        chunks.append((chunk_id, start_idx, end_idx, chunk_video_start, width, height))

    # 4. Run Parallel Workers
    temp_files = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
        results = list(executor.map(process_video_chunk, chunks))
        temp_files = [r for r in results if r is not None]

    # 5. Merge Chunks
    segment_filename = f"segment_{file_index}.mp4"
    print(f"  Merging chunks into {segment_filename}...")
    
    # Use existing FPS (will create a timelapse effect if FRAME_STEP is high)
    final_out = cv2.VideoWriter(segment_filename, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (width, height))
    
    def sort_key(name):
        return int(name.split('_')[-1].split('.')[0])

    for temp_file in sorted(temp_files, key=sort_key):
        cap_temp = cv2.VideoCapture(temp_file)
        while True:
            ret, frame = cap_temp.read()
            if not ret: break
            final_out.write(frame)
        cap_temp.release()
        try:
            os.remove(temp_file)
        except OSError:
            pass

    final_out.release()
    return segment_filename

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print(f"--- Starting Cluster Annotation (Sampled) ---")
    print(f"Sampling 1 frame every {FRAME_STEP} frames.")
    print(f"Processing range: {START_TIME} to {END_TIME}")
    
    # 1. Index Video Files
    index_video_files(VIDEO_ROOT_DIR)

    # 2. Load Cluster Map
    try:
        cluster_map = load_ant_clusters(CSV_FILE_PATH)
        print(f"Loaded {len(cluster_map)} ants from CSV.")
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # 3. Gather and Filter Files
    npy_files = glob.glob(os.path.join(NPY_DIR_PATH, "*.npy"))
    valid_files = []
    
    for f in npy_files:
        dt, video_name, s_frame, e_frame = parse_filename_metadata(os.path.basename(f))
        
        # Check strict time range
        if dt and START_TIME <= dt < END_TIME:
            if "analysis_refined" in f:
                # Use cached video path
                video_path = get_video_path(video_name)
                
                if not video_path:
                    print(f"Warning: Video {video_name} not found for NPY {os.path.basename(f)}. Skipping.")
                    continue

                valid_files.append({
                    'path': f,
                    'timestamp': dt,
                    'video_path': video_path,
                    'start_frame': s_frame,
                    'end_frame': e_frame
                })
    
    valid_files.sort(key=lambda x: x['timestamp'])
    print(f"Found {len(valid_files)} valid files in range {START_TIME} - {END_TIME}.")

    # 4. Process Each File
    segment_videos = []
    for i, file_info in enumerate(valid_files):
        seg_vid = process_single_npy_file(
            file_info['path'], 
            file_info['video_path'], 
            file_info['start_frame'], 
            file_info['end_frame'], 
            i,
            cluster_map
        )
        if seg_vid:
            segment_videos.append(seg_vid)

    # 5. Combine All Segments
    if not segment_videos:
        print("No segments generated.")
        return

    print(f"\nCombining {len(segment_videos)} segments into {FINAL_OUTPUT_FILENAME}...")
    
    # Read dimensions from first segment
    cap = cv2.VideoCapture(segment_videos[0])
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    out_final = cv2.VideoWriter(FINAL_OUTPUT_FILENAME, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (width, height))
    
    for seg in segment_videos:
        print(f"  Appending {seg}...")
        cap_seg = cv2.VideoCapture(seg)
        while True:
            ret, frame = cap_seg.read()
            if not ret: break
            out_final.write(frame)
        cap_seg.release()
        os.remove(seg)
        
    out_final.release()
    print(f"--- Done. Saved to {FINAL_OUTPUT_FILENAME} ---")

if __name__ == "__main__":
    main()