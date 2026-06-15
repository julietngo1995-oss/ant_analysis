# ==============================================================================
# processing_pkl_npy.py
# ------------------------------------------------------------------------------
# DESCRIPTION: File converter that transforms .pkl tracking data into structured 
#              .npy arrays with a specific column order: Filename, Frame (stitched),
#              TrackID, BodyPoint, X, Y, and finally Camera.
# INPUT:       .pkl tracking files and 'chunk_table_right.csv'.
# OUTPUT:      Structured .npy records saved to the 'npy' output folder.
# CONDITIONS:  Column 0 is Filename. Column 1 is the stitched Frame. 
#              Bodypoint renamed to BodyPoint. Coordinates kept as X and Y.
#              Final column is Camera (left/right).
# ==============================================================================

import sys
import os
import glob
import time
import traceback
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

# ==========================================
# CONFIGURATION
# ==========================================
DATA_DIR = "/home/juliet/JULIET/260126_code_refine/data/transfer_32261_files_1d22b632/processed"
OUTPUT_DIR = "/home/juliet/JULIET/260126_code_refine/data/transfer_32261_files_1d22b632/npy_260319"
CSV_PATH = "/home/juliet/JULIET/260126_code_refine/data/transfer_32261_files_1d22b632/chunk_table_right.csv"

def process_pkl_file(args):
    """
    Worker function to process a single PKL file into the requested NPY format.
    """
    pkl_path, offset = args
    filename = os.path.basename(pkl_path)
    
    try:
        # 1. Load the pickle file
        df = pd.read_pickle(pkl_path)
        
        # 2. Handle MultiIndex columns if present (simplifying to X, Y)
        if isinstance(df.columns, pd.MultiIndex):
            new_cols = []
            for bp, metric in df.columns:
                m_l = metric.lower()
                if m_l == 'x': new_cols.append('X')
                elif m_l == 'y': new_cols.append('Y')
                else: new_cols.append(metric)
            df.columns = new_cols
        
        # 3. Reset index to ensure all attributes (like BodyPoint or TrackID) are columns
        df = df.reset_index()

        # 4. Handle Frame (Stitched)
        local_frame_col = None
        for col in ['frame_idx', 'frame', 'frame_number', 'Frame', 'index']:
            if col in df.columns:
                local_frame_col = col
                break
        
        # Calculate stitched Frame as the primary 'Frame' column
        if local_frame_col:
            df['Frame'] = df[local_frame_col].astype(np.int64) + offset
        else:
            df['Frame'] = np.arange(len(df), dtype=np.int64) + offset
            
        # 5. Column Renaming and Type Casting
        # Rename 'Bodypoint' to 'BodyPoint'
        if 'Bodypoint' in df.columns:
            df = df.rename(columns={'Bodypoint': 'BodyPoint'})
        
        # Ensure TrackID is int64
        if 'TrackID' in df.columns:
            df['TrackID'] = df['TrackID'].fillna(-1).astype(np.int64)
            
        # 6. Metadata: Filename and Camera
        df['Filename'] = filename
        if '_left' in filename:
            df['Camera'] = 'left'
        elif '_right' in filename:
            df['Camera'] = 'right'
        else:
            df['Camera'] = 'unknown'

        # 7. Organize Column Order
        # Requested Structure: Filename, Frame (stitched), TrackID, BodyPoint, X, Y ... Camera
        core_cols = ['Filename', 'Frame']
        
        if 'TrackID' in df.columns: core_cols.append('TrackID')
        if 'BodyPoint' in df.columns: core_cols.append('BodyPoint')
        if 'X' in df.columns: core_cols.append('X')
        if 'Y' in df.columns: core_cols.append('Y')
        
        # Identify any remaining columns (excluding those already handled and Camera)
        exclude = set(core_cols) | {'index', local_frame_col, 'file_name', 'Camera'}
        other_cols = [c for c in df.columns if c not in exclude]
        
        # Final Order: Core columns + remaining data columns + Camera at the very end
        final_order = core_cols + other_cols + ['Camera']
        df = df[final_order]

        # 8. Type Cleanup for NumPy 2.0 (Convert objects/strings)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str)

        # 9. Save
        npy_filename = filename.replace('.pkl', '.npy')
        npy_path = os.path.join(OUTPUT_DIR, npy_filename)
        
        records = df.to_records(index=False)
        np.save(npy_path, records)
        
        return f"Success: {filename} (Frames: {df['Frame'].min()} - {df['Frame'].max()})"
        
    except Exception as e:
        return f"Error on {filename}:\n{traceback.format_exc()}"

def main():
    print("==================================================")
    print(" PKL to NPY Conversion (Final Schema Alignment)   ")
    print("==================================================")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if not os.path.exists(CSV_PATH):
        print(f"[!] Error: CSV mapping not found at {CSV_PATH}")
        return
        
    df_csv = pd.read_csv(CSV_PATH)
    df_csv['chunk_base'] = df_csv['file'].str.replace('_right.pkl', '', regex=False)
    offset_map = dict(zip(df_csv['chunk_base'], df_csv['start_global']))
    
    pkl_files = glob.glob(os.path.join(DATA_DIR, "*.pkl"))
    if not pkl_files:
        print(f"[!] No PKL files found in {DATA_DIR}")
        return
        
    tasks = []
    for pkl_file in pkl_files:
        bn = os.path.basename(pkl_file)
        cb = bn.replace('_left.pkl', '').replace('_right.pkl', '')
        tasks.append((pkl_file, offset_map.get(cb, 0)))
        
    SAFE_WORKERS = min(11, os.cpu_count() or 20)
    start_time = time.time()
    
    print(f"Processing {len(tasks)} files using {SAFE_WORKERS} workers...")
    
    with ProcessPoolExecutor(max_workers=SAFE_WORKERS) as executor:
        futures = {executor.submit(process_pkl_file, t): t for t in tasks}
        for idx, future in enumerate(as_completed(futures), 1):
            print(f"[{idx}/{len(tasks)}] {future.result()}")
                
    print("\n==================================================")
    print("             FINAL INSPECTION                     ")
    print("==================================================")
    
    generated_files = glob.glob(os.path.join(OUTPUT_DIR, "*.npy"))
    if generated_files:
        sample = generated_files[0]
        data = np.load(sample, allow_pickle=True)
        print(f"File: {os.path.basename(sample)}")
        print(f"Column dtypes:\n{data.dtype}")
        print("-" * 30)
        # Display sample for column order verification
        sample_df = pd.DataFrame(data[:5])
        print("Sample Data (First 5 Rows):")
        print(sample_df)
    else:
        print("No files were generated.")
    print("==================================================")

if __name__ == "__main__":
    main()