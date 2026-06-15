import cv2
import numpy as np
import os
import re
import concurrent.futures
import multiprocessing
from functools import partial

# =============================================================================
# CONFIGURATION
# =============================================================================

# Target settings
TARGET_ARUCO_ID = 27
BODY_PART_IDX = 0  # Index 3 is typically the Thorax/Center in your dataset
FPS = 28
OUTPUT_FILENAME = "annotated_id5_segment.mp4"
NUM_CORES = 30  # As requested

# Paths provided (Relative to current directory)
NPY_FILE_PATH = "data/30min_segments/cam14/refined/start_2024-01-16-14-00-00_video_cam4_2024-01-16-13-30-14_cam14.avi_frames_50008-58408.analysis_refined.npy"
VIDEO_FILE_PATH = "data_video/20240116_1/cam4_2024-01-16-13-30-14_cam14.avi"

# =============================================================================
# SHARED GLOBAL DATA (For Efficient Multiprocessing)
# =============================================================================
# These will be populated in main and accessed by workers (copy-on-write)
global_tracks = None
global_ant_idx = None
global_video_path = None

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def extract_frames_from_filename(filename):
    """Extracts start and end frame indices from the NPY filename."""
    match = re.search(r'frames_(\d+)-(\d+)', filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    raise ValueError(f"Could not extract frame range from filename: {filename}")

def load_tracking_data(npy_path):
    """Loads tracks and corresponding ArUco IDs."""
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
    Worker function to process a specific range of frames.
    chunk_info: tuple (chunk_id, start_track_idx, end_track_idx, start_video_frame, width, height)
    """
    chunk_id, start_track_idx, end_track_idx, start_video_frame, width, height = chunk_info
    
    # Define temp filename
    temp_filename = f"temp_chunk_{chunk_id}.mp4"
    
    # Initialize Video Capture for this worker
    cap = cv2.VideoCapture(global_video_path)
    if not cap.isOpened():
        return None
    
    # Seek to the start frame for this chunk
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_video_frame)
    
    # Initialize Video Writer for this chunk
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_filename, fourcc, FPS, (width, height))
    
    frames_to_process = end_track_idx - start_track_idx
    
    for i in range(frames_to_process):
        ret, frame = cap.read()
        if not ret:
            break
            
        # Current index in the global tracking array
        curr_track_idx = start_track_idx + i
        
        # Get coordinates
        # global_tracks is (n_animals, 2, n_body_parts, n_frames)
        x = global_tracks[global_ant_idx, 0, BODY_PART_IDX, curr_track_idx]
        y = global_tracks[global_ant_idx, 1, BODY_PART_IDX, curr_track_idx]
        
        # Annotate
        if not np.isnan(x) and not np.isnan(y):
            ix, iy = int(x), int(y)
            cv2.circle(frame, (ix, iy), 20, (0, 0, 255), 2)
            cv2.putText(frame, f"ID {TARGET_ARUCO_ID}", (ix - 20, iy - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
        out.write(frame)
        
    cap.release()
    out.release()
    return temp_filename

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    global global_tracks, global_ant_idx, global_video_path
    
    print(f"--- Starting Parallel Annotation for ID {TARGET_ARUCO_ID} using {NUM_CORES} cores ---")

    # 1. Parse Metadata & Load Data
    try:
        start_frame_global, end_frame_global = extract_frames_from_filename(os.path.basename(NPY_FILE_PATH))
        global_tracks, ids = load_tracking_data(NPY_FILE_PATH)
        global_video_path = VIDEO_FILE_PATH
        print(f"Data loaded. Tracks shape: {global_tracks.shape}")
        
        ids_flat = ids.flatten()
        if TARGET_ARUCO_ID not in ids_flat:
            print(f"Error: ArUco ID {TARGET_ARUCO_ID} not found.")
            return
        global_ant_idx = np.where(ids_flat == TARGET_ARUCO_ID)[0][0]
        
    except Exception as e:
        print(f"Initialization Error: {e}")
        return

    # 2. Video Properties
    cap = cv2.VideoCapture(VIDEO_FILE_PATH)
    if not cap.isOpened():
        print("Error: Could not open video file for metadata reading.")
        return
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # 3. Calculate Chunks
    num_frames_data = global_tracks.shape[3]
    num_frames_meta = end_frame_global - start_frame_global
    total_frames = min(num_frames_data, num_frames_meta)
    
    chunk_size = int(np.ceil(total_frames / NUM_CORES))
    chunks = []
    
    print(f"Total Frames: {total_frames}. Chunk size: {chunk_size}")

    for i in range(NUM_CORES):
        start_idx = i * chunk_size
        if start_idx >= total_frames:
            break
        end_idx = min((i + 1) * chunk_size, total_frames)
        
        # Calculate video start frame for this chunk
        chunk_video_start = start_frame_global + start_idx
        
        chunks.append((i, start_idx, end_idx, chunk_video_start, width, height))

    # 4. Parallel Processing
    temp_files = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
        results = list(executor.map(process_video_chunk, chunks))
        temp_files = [r for r in results if r is not None]

    print(f"Processed {len(temp_files)} chunks. Merging...")

    # 5. Merge Chunks
    final_out = cv2.VideoWriter(OUTPUT_FILENAME, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (width, height))
    
    for temp_file in sorted(temp_files, key=lambda x: int(re.search(r'chunk_(\d+)', x).group(1))):
        print(f"Merging {temp_file}...")
        cap_temp = cv2.VideoCapture(temp_file)
        while True:
            ret, frame = cap_temp.read()
            if not ret: break
            final_out.write(frame)
        cap_temp.release()
        os.remove(temp_file) # Cleanup temp file

    final_out.release()
    print(f"Done. Saved annotated video to {OUTPUT_FILENAME}")

if __name__ == "__main__":
    main()