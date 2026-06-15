#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 2024/02/03

@author: nomura
"""

import h5py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from cv2 import aruco
from matplotlib import cm
import argparse
import json
import sleap
import os

def get_aruco_tracks(labels,dict,param,dictionary_size=100):

    frames=labels.frames(labels.video,from_frame_idx=labels[0].frame_idx)
    frames=filter(lambda lf: lf.has_user_instances, frames)
    frames_usr=list(frames)
    length=len(frames_usr)

    tracks=np.zeros((length,dictionary_size,2))
    tracks[:,:,:]=np.nan

    for frame_count in tqdm(range(length),total=length):
        video_file_tmp=frames_usr[frame_count].video.backend.filename
        frame_idx=frames_usr[frame_count].frame_idx
        if frame_count==0:
            video_file=video_file_tmp
            cap = cv2.VideoCapture(video_file)
        elif video_file!=video_file_tmp:
            video_file=video_file_tmp
            cap = cv2.VideoCapture(video_file)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, img = cap.read()
        corners,ids,rejected=aruco.detectMarkers(img,dict, parameters=param)

        #get com from corners
        com=[]
        for corner in corners:
            com.append(np.mean(corner[0], axis=0))

        for i, curr_id in enumerate(ids):
            tracks[frame_count,ids[i][0],:] = [com[i][0],com[i][1]]

    return tracks

def assign_aruco_id_to_trackID(labels,tracks,d_thresh,dictionary_size=100):

    frames=labels.frames(labels.video,from_frame_idx=labels[0].frame_idx)
    frames=filter(lambda lf: lf.has_user_instances, frames)
    frames_usr=list(frames)
    length=len(frames_usr)

    for frame_count in tqdm(range(length),total=length):
        instances=frames_usr[frame_count].instances
        num_instance=len(instances)
        for instance_count in range(num_instance):
            curr_sleaps=[instances[instance_count][1][0],instances[instance_count][1][1]]
            # Adjust 8:aruco as you need.
            curr_aruco=tracks[frame_count,:,:]
            distances = np.sqrt(np.sum((curr_sleaps - curr_aruco)**2, axis=1))
            distances[np.isnan(distances)]=d_thresh
            curr_id=np.argmin(distances)
            if np.min(distances)<d_thresh:
                # Re-assign the track id. See sleap/gui/commands.py for further information.
                new_track=None
                for track_count in range(len(labels.tracks)):
                    if labels.tracks[track_count].name==str(curr_id):
                        new_track=labels.tracks[track_count]

                if new_track is None:
                    new_track = sleap.instance.Track(spawned_on=frames_usr[frame_count].frame_idx, name=str(curr_id))
                    labels.add_track(frames_usr[frame_count].video,new_track)

                labels.track_set_instance(frames_usr[frame_count],instances[instance_count],new_track)
                # Add linked predicted instance to new track
                if instances[instance_count].from_predicted is not None:
                    instances[instance_count].from_predicted.track = new_track
    return labels

def clean_sleap_labels(labels):
    # Remove predictions
    lf_inst_list=[
    (lf, inst)
    for lf in labels
    for inst in lf
    if type(inst)==sleap.instance.PredictedInstance
    ]
    # Delete the instances
    lfs_to_remove = []
    for lf, inst in lf_inst_list:
        labels.remove_instance(lf, inst, in_transaction=True)
        if len(lf.instances) == 0:
            lfs_to_remove.append(lf)

    labels.remove_frames(lfs_to_remove)

    # Update caches since we skipped doing this after each deletion
    labels.update_cache()
    labels.remove_all_tracks()
    return labels

p = argparse.ArgumentParser('arcuo-detctor')
p.add_argument('--slp-file')
p.add_argument('--d-thresh', default=50, type=int)
args = p.parse_args()

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
detectParams=aruco.DetectorParameters_create()
detectParams.adaptiveThreshConstant=5
detectParams.adaptiveThreshWinSizeMin=10
detectParams.adaptiveThreshWinSizeMax=40
detectParams.adaptiveThreshWinSizeStep=2
detectParams.errorCorrectionRate=1


labels = sleap.load_file(args.slp_file)
print("Clean labels")
labels = clean_sleap_labels(labels)
print("Aruco detection")
tracks=get_aruco_tracks(labels, aruco_dict, detectParams)
print("Matching to sleap IDs")
labels_modified=assign_aruco_id_to_trackID(labels, tracks, args.d_thresh)
filename,_=os.path.splitext(os.path.basename(args.slp_file))
directory_path = os.path.dirname(args.slp_file)
labels.save_file(labels_modified,os.path.join(directory_path,filename+'.modified.slp'))
