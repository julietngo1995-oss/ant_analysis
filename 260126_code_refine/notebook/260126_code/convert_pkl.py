import numpy as np
import pickle
import os

# --- SET PATHS ---
base_dir = '/home/juliet/JULIET/260126_code_refine/results'
npy_file = os.path.join(base_dir, 'sleap_tracks.npy')
pkl_file = os.path.join(base_dir, 'final_tracks.pkl')

print(f"Fixing file: {npy_file}")

if os.path.exists(npy_file):
    try:
        # 1. Load using standard numpy (force no pickle to avoid version errors)
        # Since refined_tracks is just numbers, we don't need allow_pickle=True
        data = np.load(npy_file, allow_pickle=False)
        
        # 2. Save it back as a compatible Pickle file
        with open(pkl_file, 'wb') as f:
            pickle.dump(data, f, protocol=4) # Protocol 4 is safe for Python 3.7+
            
        print(f"Success! Fixed and saved to: {pkl_file}")
        
    except Exception as e:
        print(f"Error loading .npy file: {e}")
        print("Try re-running the 'v_inference_qr.py' script inside the 'sleapp2' environment.")
else:
    print("File not found.")