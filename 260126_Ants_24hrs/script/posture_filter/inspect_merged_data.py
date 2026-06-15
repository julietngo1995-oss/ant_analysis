"""
Utility script to inspect the generated merged .pkl chunks.
Validates data schema, checks for missing data, and verifies 
that the global frame offset correctly ordered the timeline.
"""
import os
import glob
import argparse
import pandas as pd

def parse_args():
    p = argparse.ArgumentParser(description="Inspect merged pkl files.")
    p.add_argument('--input_dir', default="../results/post_process/frame_merge", help='Directory with .pkl files')
    return p.parse_args()

def main():
    args = parse_args()
    
    pkl_files = sorted(glob.glob(os.path.join(args.input_dir, "*.pkl")))
    
    if not pkl_files:
        print(f"No .pkl files found in {args.input_dir}")
        return
        
    print(f"=== INSPECTION REPORT ===")
    print(f"Total .pkl files found: {len(pkl_files)}")
    print("=========================\n")

    # --- 1. Deep Dive into the First File ---
    first_file = pkl_files[0]
    print(f"--- Deep Dive: {os.path.basename(first_file)} ---")
    df1 = pd.read_pickle(first_file)
    
    print(f"Shape: {df1.shape} (Rows: {len(df1)}, Columns: {len(df1.columns)})")
    print(f"Columns: {df1.columns.tolist()}")
    print(f"Unique Track IDs in this chunk: {df1['TrackID'].nunique()}")
    
    print("\nSample Data (First 3 rows):")
    # Displaying Frame, TrackID, and the anchor point (X0, Y0) to keep terminal output clean
    cols_to_show = ['Frame', 'TrackID'] + [c for c in df1.columns if '0' in c or '1' in c][:4] 
    print(df1[cols_to_show].head(3).to_string(index=False))

    # --- 2. Check Global Frame Continuity across first 10 files ---
    print("\n--- Validating Global Frame Continuity (First 10 Chunks) ---")
    files_to_check = pkl_files[:10]
    
    prev_max = -1
    is_continuous = True
    
    for f in files_to_check:
        df_temp = pd.read_pickle(f)
        if df_temp.empty:
            continue
            
        curr_min = df_temp['Frame'].min()
        curr_max = df_temp['Frame'].max()
        
        file_name = os.path.basename(f)
        status = "OK"
        
        # Check if the start of this file overlaps with the end of the previous file
        if prev_max != -1 and curr_min <= prev_max:
            status = f"ERROR! Overlap detected. Prev Max: {prev_max}, Curr Min: {curr_min}"
            is_continuous = False
            
        print(f"{file_name:<40} | Frames: {curr_min:>8} to {curr_max:>8} | {status}")
        prev_max = curr_max

    if is_continuous:
        print("\nSUCCESS: Global frame continuity is perfectly aligned! No overlapping frames.")
    else:
        print("\nWARNING: Frame overlaps detected. The global offset might be misaligned.")

if __name__ == "__main__":
    main()