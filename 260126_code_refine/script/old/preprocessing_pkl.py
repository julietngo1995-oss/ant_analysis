import sys
import os
import glob
import time
import traceback
import numpy as np
import pandas as pd
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import gc 

# ==========================================
# NUMPY 2.0 & PANDAS COMPATIBILITY HACKS
# ==========================================
# 1. Directly assign numpy.rec to stop _isna_array RecursionError in pandas
try:
    import numpy.rec
    np.rec = numpy.rec
    sys.modules['numpy.rec'] = numpy.rec
except ImportError:
    pass

# 2. Bridge the deprecated 'numpy.core' for older Pandas versions running on Numpy 2.0+
if np.__version__.startswith('2.'):
    try:
        import numpy._core
        sys.modules['numpy.core'] = numpy._core
        import numpy._core.records
        sys.modules['numpy.core.records'] = numpy._core.records
    except ImportError:
        pass
else:
    try:
        import numpy.core.records
        sys.modules['numpy.rec'] = numpy.core.records
        np.rec = numpy.core.records
    except ImportError:
        pass

# ==========================================
# CONFIGURATION
# ==========================================
DATA_DIR = "/home/juliet/JULIET/260126_code_refine/data/transfer_32261_files_1d22b632/processed/npy"
OUTPUT_DIR = "/home/juliet/JULIET/260126_code_refine/results/transfer_32261_files_1d22b632/processed_npy"
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

CONFIG = {
    'MAX_BOX_DIAGONAL': 500.0,    # Maximum valid ant size
    'INTERPOLATION_LIMIT': 10,    # Max frames to interpolate over gaps
    'NULL_INT_VALUE': -99999,     # Dummy integer for missing points
    'X_CAMERA_SPLIT': 8895        # X coordinate threshold for right camera
}

# ==========================================
# 1. Canvas Plotting Function
# ==========================================
def draw_trajectory_canvas(df, output_path, title):
    plot_df = df[df['X'] != CONFIG['NULL_INT_VALUE']]
    
    if plot_df.empty:
        return 
        
    # Get first 10 frames that actually contain data
    first_10_frames = plot_df['Frame'].drop_duplicates().nsmallest(10)
    plot_df = plot_df[plot_df['Frame'].isin(first_10_frames)]
    
    if plot_df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 8))
    canvas = FigureCanvas(fig)
    
    track_ids = plot_df['TrackID'].unique()
    colors = plt.cm.tab20(np.linspace(0, 1, len(track_ids)))
    color_map = dict(zip(track_ids, colors))

    for track_id, track_data in plot_df.groupby('TrackID'):
        c = color_map[track_id]
        ax.scatter(track_data['X'], track_data['Y'], label=f'Ant {track_id}', s=10, alpha=0.8, color=c)
        
        for frame, frame_data in track_data.groupby('Frame'):
            min_x, max_x = frame_data['X'].min(), frame_data['X'].max()
            min_y, max_y = frame_data['Y'].min(), frame_data['Y'].max()
            w = max_x - min_x
            h = max_y - min_y
            rect = patches.Rectangle((min_x, min_y), w, h, linewidth=1.5, edgecolor=c, facecolor='none', alpha=0.6, linestyle='--')
            ax.add_patch(rect)
            
    ax.set_title(f"Ant Tracks & Bounding Boxes (10 Frames): {title}")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.invert_yaxis() 
    
    if len(track_ids) <= 15:
        ax.legend(loc='upper right', fontsize='small')
        
    canvas.print_figure(output_path, dpi=100)
    
    fig.clf()
    plt.close(fig)
    gc.collect()

# ==========================================
# 2. Pipeline Processing Functions
# ==========================================
def process_chunk_pair(chunk_base_name):
    left_npy = os.path.join(DATA_DIR, f"{chunk_base_name}_left.npy")
    right_npy = os.path.join(DATA_DIR, f"{chunk_base_name}_right.npy")
    output_npy = os.path.join(OUTPUT_DIR, f"{chunk_base_name}_cleaned.npy")
    output_plot = os.path.join(PLOT_DIR, f"{chunk_base_name}_trajectories.png")

    if not os.path.exists(right_npy):
        return f"Skipped {chunk_base_name}: Missing right.npy file."

    try:
        # --- 1. Load and Combine ---
        df_left = pd.DataFrame(np.load(left_npy, allow_pickle=True))
        df_right = pd.DataFrame(np.load(right_npy, allow_pickle=True))
        df = pd.concat([df_left, df_right], ignore_index=True)
        
        del df_left, df_right
        gc.collect()

        # Safely convert to float first so we don't trigger type casting bugs
        df['X'] = pd.to_numeric(df['X'], errors='coerce').astype(float)
        df['Y'] = pd.to_numeric(df['Y'], errors='coerce').astype(float)
        
        # Fast boolean replacement (avoids Pandas .replace() deep internal bugs)
        df.loc[df['X'] == float(CONFIG['NULL_INT_VALUE']), 'X'] = np.nan
        df.loc[df['Y'] == float(CONFIG['NULL_INT_VALUE']), 'Y'] = np.nan
        
        # Drop rows where X or Y are missing before processing
        df = df.dropna(subset=['X', 'Y'])

        # --- 2. Camera Assignment & Deduplication ---
        df['Camera'] = np.where(df['X'] >= CONFIG['X_CAMERA_SPLIT'], 'Right', 'Left')
        df = df.drop_duplicates(subset=['Frame', 'TrackID', 'BodyPoint'])

        # --- 3. Spatial Bounding Box Filter ---
        bbox = df.groupby(['Frame', 'TrackID'])[['X', 'Y']].agg(['min', 'max'])
        w = bbox['X']['max'] - bbox['X']['min']
        h = bbox['Y']['max'] - bbox['Y']['min']
        diag = np.sqrt(w**2 + h**2)

        valid_size_frames = diag[diag <= CONFIG['MAX_BOX_DIAGONAL']].reset_index()[['Frame', 'TrackID']]
        df_filtered = df.merge(valid_size_frames, on=['Frame', 'TrackID'], how='inner')

        del df, bbox, valid_size_frames
        gc.collect()

        # --- 4. Interpolation (Signal Refinement) ---
        interpolated_chunks = []
        for (tid, bp), group in df_filtered.groupby(['TrackID', 'BodyPoint']):
            if group['X'].isna().all():
                interpolated_chunks.append(group)
                continue
                
            min_f, max_f = int(group['Frame'].min()), int(group['Frame'].max())
            full_idx = np.arange(min_f, max_f + 1)
            
            # Reindex introduces NaNs for newly inserted missing frames
            g_indexed = group.set_index('Frame').reindex(full_idx)
            
            # Explicitly set the identifiers from the groupby tuple for any new rows
            g_indexed['TrackID'] = tid
            g_indexed['BodyPoint'] = bp
            
            g_indexed['X'] = g_indexed['X'].interpolate(method='linear', limit=CONFIG['INTERPOLATION_LIMIT'], limit_area='inside')
            g_indexed['Y'] = g_indexed['Y'].interpolate(method='linear', limit=CONFIG['INTERPOLATION_LIMIT'], limit_area='inside')
            
            g_indexed = g_indexed.reset_index()
            # Standardize column name back to 'Frame'
            if 'index' in g_indexed.columns:
                g_indexed = g_indexed.rename(columns={'index': 'Frame'})
                
            interpolated_chunks.append(g_indexed)

        # Concatenate all interpolated chunks back together safely
        if interpolated_chunks:
            df_interpolated = pd.concat(interpolated_chunks, ignore_index=True)
        else:
            df_interpolated = pd.DataFrame(columns=df_filtered.columns)

        del df_filtered, interpolated_chunks
        gc.collect()
        
        # Drop rows that still couldn't be interpolated to guarantee clean int-casting later
        df_interpolated = df_interpolated.dropna(subset=['X', 'Y']).copy()
        
        # Re-assign camera for the newly interpolated missing frames
        df_interpolated['Camera'] = np.where(df_interpolated['X'] >= CONFIG['X_CAMERA_SPLIT'], 'Right', 'Left')

        # --- 5. Plotting ---
        draw_trajectory_canvas(df_interpolated, output_plot, chunk_base_name)

        # --- 6. FORMAT AND SAVE (NumPy 2.0 Compatible) ---
        res = df_interpolated[['Frame', 'TrackID', 'BodyPoint', 'X', 'Y', 'Camera']].copy()
        
        # Explicit, strict type conversions (NaNs are dropped, so this will not error)
        res['Frame'] = res['Frame'].astype(np.int64)
        res['TrackID'] = res['TrackID'].astype(np.int64)
        res['X'] = res['X'].round().astype(np.int32)
        res['Y'] = res['Y'].round().astype(np.int32)
        res['BodyPoint'] = res['BodyPoint'].astype(str)
        res['Camera'] = res['Camera'].astype(str)

        dtype = [
            ('Frame', 'i8'), 
            ('TrackID', 'i8'), 
            ('BodyPoint', 'U32'), 
            ('X', 'i4'), 
            ('Y', 'i4'), 
            ('Camera', 'U32')
        ]
        
        structured_data = np.empty(len(res), dtype=dtype)
        for col in res.columns:
            structured_data[col] = res[col].values

        np.save(output_npy, structured_data)
        
        row_count = len(res)
        del df_interpolated, res, structured_data
        gc.collect()

        return f"Success: Processed {chunk_base_name} ({row_count} points)"

    except Exception as e:
        return f"Error on {chunk_base_name}:\n{traceback.format_exc()}"

# ==========================================
# 3. Main Execution Block
# ==========================================
if __name__ == "__main__":
    print(f"USING PYTHON: {sys.executable}")
    print(f"USING NUMPY: {np.__version__}")
    print(f"USING PANDAS: {pd.__version__}")
    
    start_time = time.time()
    
    left_files = glob.glob(os.path.join(DATA_DIR, "*_left.npy"))
    chunk_bases = [os.path.basename(f).replace('_left.npy', '') for f in left_files]
    
    if not chunk_bases:
        print(f"No *_left.npy files found in {DATA_DIR}")
    else:
        SAFE_WORKERS = 2  
        print(f"Found {len(chunk_bases)} chunk pairs. Using {SAFE_WORKERS} workers.")
        
        with ProcessPoolExecutor(max_workers=SAFE_WORKERS) as executor:
            futures = {executor.submit(process_chunk_pair, chunk): chunk for chunk in chunk_bases}
            
            for idx, future in enumerate(as_completed(futures), 1):
                try:
                    result_msg = future.result()
                    print(f"[{idx}/{len(chunk_bases)}] {result_msg}")
                except Exception as exc:
                    print(f"[{idx}/{len(chunk_bases)}] Job failed: {exc}")

        elapsed = time.time() - start_time
        print(f"\nCompleted in {elapsed:.2f} seconds. Output: {OUTPUT_DIR}")