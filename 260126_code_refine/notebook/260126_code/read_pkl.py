import pickle
import numpy as np
import os

# --- PATH TO YOUR FILE ---
file_path = '/home/juliet/JULIET/260126_code_refine/results/final_tracks.pkl'

print(f"Attempting to read: {file_path}")

if os.path.exists(file_path):
    # 1. Load the file
    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    # 2. Inspect the data
    print("\n--- Data Summary ---")
    print(f"Type: {type(data)}")

    if isinstance(data, np.ndarray):
        print(f"Shape: {data.shape}")
        print(f"Data Type: {data.dtype}")
        
        # 3. Print a sample (first non-empty entry)
        print("\n--- Data Sample (First 5 frames of first track) ---")
        # Try to find a track that isn't all NaNs/Zeros for the sample
        sample_found = False
        for i in range(data.shape[0]): # Iterate instances
            if not np.all(np.isnan(data[i])) and not np.all(data[i] == 0):
                print(f"Instance Index: {i}")
                # Assuming shape is (Instances, X/Y, Nodes, Frames) based on previous script
                if len(data.shape) == 4:
                    print(data[i, :, :, 0:5]) 
                # Or if shape is (Frames, IDs, X/Y)
                elif len(data.shape) == 3:
                    print(data[0:5, i, :])
                sample_found = True
                break
        
        if not sample_found:
            print("Note: The array appears to be mostly empty (NaNs or Zeros).")

    elif isinstance(data, dict):
        print(f"Keys: {list(data.keys())}")
        print("\n--- First Item Sample ---")
        first_key = list(data.keys())[0]
        print(f"Key: {first_key}")
        print(data[first_key])

    else:
        print("Content:")
        print(data)

else:
    print(f"cd Error: File not found at {file_path}")