#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec  9 17:17:05 2023
@author: sam
Edited by nomura
Edited by Juliet 2026-01-26
"""
import h5py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from cv2 import aruco
from matplotlib import cm
import argparse
import sys
import os

def interpolate_nans(time, positions):
    nan_mask = np.isnan(positions)
    not_nan_indices = np.arange(len(positions))[~nan_mask]
    nan_indices = np.arange(len(positions))[nan_mask]
    positions[nan_indices] = np.interp(nan_indices, not_nan_indices, positions[not_nan_indices])
    return positions

def get_aruco_tracks(video_file, dictionary_size=100, first_frame=0, end_frame=float('inf')):

    cap = cv2.VideoCapture(video_file)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if end_frame < length:
        length = end_frame

    tracks = np.zeros((length-first_frame+1, dictionary_size, 2))

    print(f"Detecting ArUco tags in: {video_file}")
    for frame_count in tqdm(range(length), total=length-first_frame):

        if first_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame-1)

        ret, img = cap.read()
        if not ret:
            break
            
        corners, ids, rejected = detector.detectMarkers(img)

        # --- FIX: Skip frame if no tags detected to prevent crash ---
        if ids is None:
            continue
        # -----------------------------------------------------------

        # Get center of mass (com) from corners
        com = []
        for corner in corners:
            com.append(np.mean(corner[0], axis=0))

        extract_ids = []
        for i, curr_id in enumerate(ids):
            extract_ids.append(curr_id[0])
        
        extract_ids = np.array(extract_ids)
        # extract_ids = np.unique(extract_ids) # Optional: usually redundant if ids are unique per frame

        for i, curr_id in enumerate(ids):
             # Safety check to ensure ID is within dictionary size range
             current_id_val = ids[i][0]
             if current_id_val < dictionary_size:
                tracks[frame_count, current_id_val, :] = [com[i][0], com[i][1]]

    return tracks


def filter_arcuo_tracks(tracks):
    # Counts how many times each ID appears
    counts = np.sum(tracks[:,:,0] > 0, axis=0)
    
    # Filter IDs that appear in more than 25 frames (adjustable)
    aruco_ids = np.where(counts > 25)[0] 
    
    id_tracks = tracks[:, aruco_ids, :]
    id_tracks = np.swapaxes(id_tracks, 1, 0)
    id_tracks[id_tracks == 0] = np.nan

    filtered_tracks = np.zeros_like(id_tracks)

    for i, track in enumerate(id_tracks):
        # Interpolate missing values (NaNs)
        filtered_tracks[i,:,0] = interpolate_nans(range(0, track.shape[1]), track[:,0])
        filtered_tracks[i,:,1] = interpolate_nans(range(0, track.shape[1]), track[:,1])

    return filtered_tracks


def link_to_sleap(filtered_tracks, sleap_file, d_thresh, first_frame=0, end_frame=float('inf')):
    
    print(f"Linking to SLEAP file: {sleap_file}")
    with h5py.File(sleap_file, 'r') as f:
        tracks_matrix = f['tracks'][:]

    sleap_instance_num, _, posture_num, frame_num = tracks_matrix.shape
    aruco_instance_num = filtered_tracks.shape[0]

    if end_frame < frame_num:
        frame_num = end_frame

    # Prepare output array
    refined_tracks = np.nan * np.ones((aruco_instance_num, 2, posture_num, frame_num - first_frame))
    
    for frame in tqdm(range(first_frame, frame_num), desc="Matching Tracks"):
        for aruco_ind in range(0, aruco_instance_num):
           
           # Get current ArUco position
           curr_aruco = filtered_tracks[aruco_ind, frame, :]
           
           # Get all SLEAP tracks for the center node (usually node 8 or 0 depending on model)
           # Note: Make sure index 8 is correct for your model (thorax/center)
           curr_sleaps = tracks_matrix[:, :, 0, frame] 

           # Calculate distance between this ArUco tag and all SLEAP instances
           distances = np.sqrt(np.sum((curr_sleaps - curr_aruco)**2, axis=1))
           distances[np.isnan(distances)] = d_thresh * 2 # Set NaNs to high distance
           
           if len(distances) > 0:
               curr_id = np.argmin(distances)
               if np.min(distances) < d_thresh:
                   # If close enough, assign SLEAP track to this ArUco ID
                   refined_tracks[aruco_ind, :, :, frame - first_frame] = tracks_matrix[curr_id, :, :, frame]

    return refined_tracks


# --- ARGUMENT PARSER (Kept for compatibility, but overwritten below) ---
p = argparse.ArgumentParser('arcuo-sleap')
p.add_argument('--video-file')
p.add_argument('--sleap-file')
p.add_argument('--d-thresh', default=50, type=int)
p.add_argument('--plot-output', action='store_true')
p.add_argument('--output', default="./")
p.add_argument('--first-frame', default=0, type=int)
p.add_argument('--end-frame', default=int(sys.float_info.max), type=int)
args = p.parse_args()


# --- ARUCO DETECTOR SETUP ---
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
detectParams = aruco.DetectorParameters()
detectParams.adaptiveThreshConstant = 3
detectParams.adaptiveThreshWinSizeMin = 10
detectParams.adaptiveThreshWinSizeMax = 40
detectParams.adaptiveThreshWinSizeStep = 10
detectParams.errorCorrectionRate = 1
detector = aruco.ArucoDetector(aruco_dict, detectParams)


# --- HARDCODED PATHS (Updated for your Linux Server) ---
# Base directory on your server
base_dir = '/home/juliet/JULIET/260126_code_refine'

# 1. Video Path
video_file = f'{base_dir}/data/videos/output_trimmed_fast.avi'

# 2. SLEAP Analysis Path
# Note: Pointing to the specific .h5 file inside the folder you provided
sleap_file = f'{base_dir}/results/sleap_result/20251027_new_camerasystem_w_perturbation/data/output_trimmed_fast/out_full.analysis.h5'

# 3. Output Folder
output_path = f'{base_dir}/results'

# Verify files exist before running
if not os.path.exists(video_file):
    print(f"Error: Video file not found at: {video_file}")
    sys.exit(1)
if not os.path.exists(sleap_file):
    print(f"Error: SLEAP file not found at: {sleap_file}")
    sys.exit(1)
if not os.path.exists(output_path):
    os.makedirs(output_path)


# --- MAIN EXECUTION ---
# 1. Get ArUco Tracks
# Note: Using hardcoded 'video_file' instead of args
tracks = get_aruco_tracks(video_file, 100, args.first_frame, args.end_frame)

# 2. Filter Tracks
filtered_tracks = filter_arcuo_tracks(tracks)

# 3. Link to SLEAP
# Note: Using hardcoded 'sleap_file' instead of args
refined_tracks = link_to_sleap(filtered_tracks, sleap_file, args.d_thresh, args.first_frame, args.end_frame)

# 4. Save Output
output_npy = os.path.join(output_path, 'sleap_tracks.npy')
np.save(output_npy, refined_tracks)
print(f" Saved refined tracks to: {output_npy}")

# --- OPTIONAL PLOTTING ---
if args.plot_output:
    frame_num = refined_tracks.shape[3]
    instance_num = refined_tracks.shape[0]
    num_rows = int(np.ceil(np.sqrt(instance_num)))
    num_cols = int(np.ceil(np.sqrt(instance_num)))

    fig, axes = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(10, 12))
    tally = 0
    
    # Flatten axes if needed for easy iteration
    if instance_num > 1:
        axes_flat = axes.flatten()
    else:
        axes_flat = [axes]

    for i in range(len(axes_flat)):
        if tally < instance_num:
            # Plotting center node (index 8 here, change if needed)
            axes_flat[i].scatter(refined_tracks[tally,0,8,0:frame_num], refined_tracks[tally,1,8,0:frame_num], c=range(0,frame_num), cmap=cm.viridis, marker='o', alpha=0.8)
            axes_flat[i].invert_yaxis()
            axes_flat[i].set_title('instance ' + str(tally))
            tally += 1
    
    plt.show()