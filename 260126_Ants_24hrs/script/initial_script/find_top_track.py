"""
Inspects all parquet files in a directory to find the top 10 Track IDs
with the most frames containing full body point coordinates (no missing points).
Supports multiprocessing for faster execution across multiple CPU cores.
"""
import os
import sys
import glob
import argparse
import pandas as pd
from collections import Counter
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

def parse_args():
    p = argparse.ArgumentParser(description="Find top 10 track IDs with most full-body frames.")
    p.add_argument('--input_dir', default="../data", help='Directory containing .parquet chunk files')
    p.add_argument('--workers', type=int, default=1, help='Number of CPU cores to use for multiprocessing')
    
    if 'ipykernel' in sys.modules:
        return p.parse_args(args=[])
    else:
        return p.parse_args()

def process_file(f):
    """
    Worker function to process a single parquet file and return the counts
    of full-body frames for each Track ID in that file.
    """
    try:
        # Using fastparquet engine as requested
        temp_df = pd.read_parquet(f, engine='fastparquet')
    except Exception:
        return Counter(), None
        
    if temp_df.empty:
        return Counter(), None
        
    # Dynamically determine column names based on tracking format variations
    track_col = next((c for c in ['TrackID', 'track_id', 'Track_ID'] if c in temp_df.columns), None)
    bp_col = next((c for c in ['Bodypoint', 'BodyPoint', 'body_point'] if c in temp_df.columns), None)
    x_col = next((c for c in ['X', 'x'] if c in temp_df.columns), None)
    y_col = next((c for c in ['Y', 'y'] if c in temp_df.columns), None)
    frame_col = next((c for c in ['Frame', 'frame'] if c in temp_df.columns), None)
    
    if not all([track_col, bp_col, x_col, y_col, frame_col]):
        return Counter(), None
        
    # Filter out rows with NaN coordinates
    valid_rows = temp_df.dropna(subset=[x_col, y_col])
    
    if valid_rows.empty:
        return Counter(), None
        
    # Determine the total expected number of unique body parts based on this file
    expected_bps = valid_rows[bp_col].nunique()
    
    # Group by TrackID and Frame, count unique body points present in that frame
    bp_counts = valid_rows.groupby([track_col, frame_col])[bp_col].nunique()
    
    # Identify frames that have the full set of coordinates (no missing points)
    full_frames = bp_counts[bp_counts == expected_bps]
    
    local_counts = Counter()
    if not full_frames.empty:
        # Count occurrences per TrackID
        track_chunk_counts = full_frames.reset_index().groupby(track_col).size()
        for track_id, count in track_chunk_counts.items():
            local_counts[track_id] += count
            
    return local_counts, expected_bps

def main():
    args = parse_args()
    
    parquet_files = sorted(glob.glob(os.path.join(args.input_dir, "*.parquet")))
    if not parquet_files:
        print(f"No Parquet files found in {args.input_dir}")
        return
        
    print(f"Found {len(parquet_files)} parquet files.")
    print(f"Inspecting for full body frames using {args.workers} workers...")
    
    track_full_frame_counts = Counter()
    global_expected_bps = None
    
    # Use ProcessPoolExecutor to distribute file processing across CPU cores
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_file, f): f for f in parquet_files}
        
        for future in tqdm(as_completed(futures), total=len(parquet_files), desc="Scanning files"):
            local_counts, file_expected_bps = future.result()
            
            # Record the number of body points we are looking for (e.g., 10)
            if file_expected_bps is not None and global_expected_bps is None:
                global_expected_bps = file_expected_bps
                
            track_full_frame_counts.update(local_counts)

    # Print Results
    print("\n" + "="*55)
    print(f"TOP 10 TRACK IDs WITH MOST FULL-BODY FRAMES")
    bps_text = global_expected_bps if global_expected_bps is not None else "Unknown"
    print(f"(Requiring all {bps_text} body points per frame)")
    print("="*55)
    
    if not track_full_frame_counts:
        print("No valid full-body frames found across any tracks.")
        return
        
    top_10 = track_full_frame_counts.most_common(10)
    print(f"{'Rank':<5} | {'Track ID':<15} | {'Total Full Frames':<15}")
    print("-" * 50)
    for rank, (track_id, count) in enumerate(top_10, 1):
        print(f"{rank:<5} | {track_id:<15} | {count:<15,}")

if __name__ == "__main__":
    main()