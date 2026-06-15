import sys
import os
import glob
import time
import traceback
import numpy as np
import pandas as pd
import multiprocessing as mp
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import gc 

# ==========================================
# NUMPY 2.0 & PANDAS COMPATIBILITY HACKS
# ==========================================
try:
    import numpy.rec
    np.rec = numpy.rec
    sys.modules['numpy.rec'] = numpy.rec
except ImportError:
    pass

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
DATA_DIR = "/home/juliet/JULIET/260126_code_refine/data/transfer_32261_files_1d22b632/npy_260319"
OUTPUT_DIR = "/home/juliet/JULIET/260126_code_refine/data/transfer_32261_files_1d22b632/npy_260319/processed_npy"
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

CONFIG = {
    'MAX_BOX_DIAGONAL': 500.0,    # Maximum valid ant size
    'NULL_INT_VALUE': -99999,     # Dummy integer for missing points
    'X_CAMERA_SPLIT': 8895        # X coordinate threshold for right camera
}

# ==========================================
# 1. Plotting & Data Extraction Functions
# ==========================================
def extract_plot_sample(df):
    """Extracts only the first 10 frames to keep memory usage minimal."""
    plot_df = df[df['X'] != CONFIG['NULL_INT_VALUE']]
    if plot_df.empty:
        return plot_df
        
    first_10_frames = plot_df['Frame'].drop_duplicates().nsmallest(10)
    return plot_df[plot_df['Frame'].isin(first_10_frames)].copy()

def draw_comparison_canvas(df_before, df_after, output_path, title_base):
    if df_before.empty and df_after.empty:
        return

    # Create a 1x2 subplot layout
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    canvas = FigureCanvas(fig)
    
    def plot_on_axis(ax, plot_df, subtitle):
        if plot_df.empty:
            ax.set_title(f"{subtitle} (No Data)")
            return
            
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
                
        ax.set_title(subtitle)
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.invert_yaxis() 
        
        if len(track_ids) <= 15:
            ax.legend(loc='upper right', fontsize='small')

    # Plot Before and After on their respective axes
    plot_on_axis(axes[0], df_before, f"Before Processing (10 Frames)")
    plot_on_axis(axes[1], df_after, f"After Processing (10 Frames)")
    
    fig.suptitle(f"Ant Tracks Comparison: {title_base}", fontsize=16)
    plt.tight_layout()
    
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
    output_plot = os.path.join(PLOT_DIR, f"{chunk_base_name}_comparison.png")

    if not os.path.exists(right_npy):
        return f"Skipped {chunk_base_name}: Missing right.npy file."

    try:
        # --- 1. Aggressive Early Memory Cleanup ---
        # Load Left
        df_left = pd.DataFrame(np.load(left_npy, allow_pickle=True))
        df_left['X'] = pd.to_numeric(df_left['X'], errors='coerce')
        df_left['Y'] = pd.to_numeric(df_left['Y'], errors='coerce')
        df_left = df_left.dropna(subset=['X', 'Y'])
        df_left = df_left[df_left['X'] != float(CONFIG['NULL_INT_VALUE'])]
        
        # Load Right
        df_right = pd.DataFrame(np.load(right_npy, allow_pickle=True))
        df_right['X'] = pd.to_numeric(df_right['X'], errors='coerce')
        df_right['Y'] = pd.to_numeric(df_right['Y'], errors='coerce')
        df_right = df_right.dropna(subset=['X', 'Y'])
        df_right = df_right[df_right['X'] != float(CONFIG['NULL_INT_VALUE'])]

        df = pd.concat([df_left, df_right], ignore_index=True)
        del df_left, df_right
        gc.collect()

        # --- EXTRACT BEFORE DATA ---
        # We grab the 10 frames now so we can safely delete 'df' later
        sample_before = extract_plot_sample(df)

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

        # --- EXTRACT AFTER DATA & PLOT ---
        sample_after = extract_plot_sample(df_filtered)
        draw_comparison_canvas(sample_before, sample_after, output_plot, chunk_base_name)
        
        del sample_before, sample_after
        gc.collect()

        # --- 4. FORMAT AND SAVE (NumPy 2.0 RAM-Safe Method) ---
        res = df_filtered[['Frame', 'TrackID', 'BodyPoint', 'X', 'Y', 'Camera']].copy()

        res['Frame'] = res['Frame'].astype(np.int64)
        res['TrackID'] = res['TrackID'].astype(np.int64)
        res['BodyPoint'] = res['BodyPoint'].astype(str)
        res['X'] = res['X'].round().astype(np.int32)
        res['Y'] = res['Y'].round().astype(np.int32)
        res['Camera'] = res['Camera'].astype(str)

        dtype = [
            ('Frame', 'i8'), 
            ('TrackID', 'i8'), 
            ('BodyPoint', 'U32'), 
            ('X', 'i4'), 
            ('Y', 'i4'), 
            ('Camera', 'U32')
        ]
        
        structured_data = np.array(res.to_records(index=False), dtype=dtype)
        np.save(output_npy, structured_data)
        
        row_count = len(res)
        del df_filtered, res, structured_data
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
        MAX_CORES = 22
        WORKERS = min(MAX_CORES, mp.cpu_count())
        
        print(f"Found {len(chunk_bases)} chunk pairs. Using {WORKERS} workers to protect RAM limits.")
        
        with mp.Pool(processes=WORKERS, maxtasksperchild=1) as pool:
            for idx, result_msg in enumerate(pool.imap_unordered(process_chunk_pair, chunk_bases), 1):
                print(f"[{idx}/{len(chunk_bases)}] {result_msg}")

        elapsed = time.time() - start_time
        print(f"\nCompleted in {elapsed:.2f} seconds. Output: {OUTPUT_DIR}")