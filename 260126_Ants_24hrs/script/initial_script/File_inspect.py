#%%
import pandas as pd

def run_downstream_ops(file_path):
    print(f"Loading {file_path}...\n")
    
    # 1. Read the parquet file using fastparquet
    try:
        df = pd.read_parquet(file_path, engine='fastparquet')
    except Exception as e:
        print(f"Failed to load file: {e}")
        return

    # ---------------------------------------------------------
    # Operation 1: Reconstruct a per-track trajectory
    # ---------------------------------------------------------
    anchor_bp = 0
    
    traj = (
        df[df["Bodypoint"] == anchor_bp]
        .sort_values(["TrackID", "Frame"])
    )
    
    if not traj.empty:
        # Dynamically pick the first available TrackID instead of hardcoding 12
        sample_track_id = traj["TrackID"].iloc[0]
        
        # Extract the trajectory for that specific track
        t_sample = traj[traj["TrackID"] == sample_track_id][["Frame", "X", "Y"]]
        
        print(f"=== Trajectory for TrackID {sample_track_id} (Anchor BP: {anchor_bp}) ===")
        print(t_sample.head(10)) # Print first 10 rows
        print(f"... (Total frames for this track: {len(t_sample)})\n")
    else:
        print(f"No data found for anchor bodypoint {anchor_bp}.\n")

    # ---------------------------------------------------------
    # Operation 2: Pivot to a wide table
    # ---------------------------------------------------------
    print("=== Pivoted Wide Table (per frame, per track) ===")
    
    wide = df.pivot_table(
        index=["Frame", "TrackID"],
        columns="Bodypoint",
        values=["X", "Y"],
        aggfunc="first"
    )
    
    # Display the resulting multi-index dataframe
    print(wide.head(30))
    print(f"\nWide table shape: {wide.shape}")

    # Accessing a specific index
    frame_num = 100
    track_id = 12

    try:
        # Use .loc with a tuple of the index values: (Frame, TrackID)
        bodypoints_row = wide.loc[(frame_num, track_id)]
        print(bodypoints_row)
    except KeyError:
        print(f"Track {track_id} does not exist in Frame {frame_num}.")

if __name__ == "__main__":
    target_file = "../data/20251118_121514_chunk000_left.parquet"
    
    # Run the inspection
    run_downstream_ops(target_file)
# %%
