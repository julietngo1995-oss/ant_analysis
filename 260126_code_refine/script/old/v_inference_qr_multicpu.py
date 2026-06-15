#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec  9 17:17:05 2023

@author: sam

Edited by nomura

Edited by Juliet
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

def interpolate_nans(time, positions):
    nan_mask = np.isnan(positions)
    not_nan_indices = np.arange(len(positions))[~nan_mask]
    nan_indices = np.arange(len(positions))[nan_mask]
    positions[nan_indices] = np.interp(nan_indices, not_nan_indices, positions[not_nan_indices])
    return positions

def get_aruco_tracks(video_file,dictionary_size=100,start_frame=0, end_frame=int(sys.float_info.max)):

    cap = cv2.VideoCapture(video_file)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if end_frame < length:
        length = end_frame - start_frame+1
    else:
        length = length - start_frame+1

    tracks=np.zeros((length,dictionary_size,2))
    for frame_count in tqdm(range(start_frame,end_frame),total=length):

        if start_frame > 0 and frame_count==start_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame-1)

        ret, img = cap.read()
        corners,ids,rejected=detector.detectMarkers(img)
        #get com from corners
        com=[]
        for corner in corners:
            com.append(np.mean(corner[0], axis=0))

        extract_ids=[]
        for i, curr_id in enumerate(ids):
            extract_ids.append(curr_id[0])
        extract_ids=np.array(extract_ids)
        extract_ids=np.unique(extract_ids)
        ids = np.array(ids).T[0]

        for i, curr_id in enumerate(ids):
             tracks[frame_count-start_frame,curr_id,:] = [com[i][0],com[i][1]]

    return tracks, corners


def filter_arcuo_tracks(tracks):

    counts=np.sum(tracks[:,:,0]>0,axis=0)
    max_count=np.max(counts)
    aruco_ids=np.where(counts>25)#(max_count/2))[0]  #may need to adjust exclusion criterion
    print(aruco_ids)
    row=len(aruco_ids)
    col=len(aruco_ids[0])
    print(row,col)
    print("aruco_ids.shape")
    id_tracks=tracks[:,aruco_ids[0],:]
    print(id_tracks.shape[:])
    print("Before swapaxes")
    id_tracks=np.swapaxes(id_tracks,1,0)
    print(id_tracks.shape[:])
    print("After swapaxes")
    id_tracks[id_tracks==0]=np.nan
    print(id_tracks.shape[:])
    #filter trajectory, play with different things. Can probably implement a velocity filter
    filtered_tracks=np.zeros_like(id_tracks)

    for i, track in enumerate(id_tracks):
        print(track.shape[:])
        print("track.shape[:]")
        filtered_tracks[i,:,0]=interpolate_nans(range(0,track.shape[1]), track[:,0])
        filtered_tracks[i,:,1]=interpolate_nans(range(0,track.shape[1]), track[:,1])

    return filtered_tracks


def link_to_sleap(filtered_tracks, sleap_file, d_thresh, start_frame=0, end_frame=float('inf')):

    with h5py.File(sleap_file, 'r') as f:
        tracks_matrix = f['tracks'][:,:,:,start_frame:end_frame+1]

    sleap_instance_num,_,posture_num,frame_num=tracks_matrix.shape
    print(frame_num)
    print("tracks_matrix frame_num")
    aruco_instance_num, frame_num, _ = filtered_tracks.shape
    print(frame_num)
    print("filtered_tracks frame num")
    refined_tracks=np.nan*np.ones((aruco_instance_num,2,posture_num,frame_num))
    for frame in range(frame_num):
        for aruco_ind in range(0, aruco_instance_num):

           curr_aruco=filtered_tracks[aruco_ind, frame,:]
           curr_sleaps=tracks_matrix[:,:,8,frame]  #make it automatic to look for the one called aruco!
           distances = np.sqrt(np.sum((curr_sleaps - curr_aruco)**2, axis=1))
           distances[np.isnan(distances)]=d_thresh
           curr_id=np.argmin(distances)
           if np.min(distances)<d_thresh:
              # sleap_id_mat[aruco_ind, frame]=curr_id
               refined_tracks[aruco_ind,:,:,frame]=tracks_matrix[curr_id,:,:,frame]

    return refined_tracks



p = argparse.ArgumentParser('arcuo-sleap')
p.add_argument('--video-file')
p.add_argument('--sleap-file')
p.add_argument('--d-thresh', default=50, type=int)
p.add_argument('--plot-output', action='store_true')
p.add_argument('--output', default="./")
p.add_argument('--start-frame', default=0, type=int)
p.add_argument('--end-frame', default=int(sys.float_info.max), type=int)

args = p.parse_args()

#load aruco detector
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
detectParams=aruco.DetectorParameters()
detectParams.adaptiveThreshConstant=3
detectParams.adaptiveThreshWinSizeMin=10
detectParams.adaptiveThreshWinSizeMax=40
detectParams.adaptiveThreshWinSizeStep=10
detectParams.errorCorrectionRate=1
detector=aruco.ArucoDetector(aruco_dict,detectParams)


# video_file='/home/sam/Videos/testAnt_out.mp4'
# sleap_file='/home/sam/Videos/predictions/ant_reencode_test.slp.231221_111428.predictions.000_testAnt_out.analysis.h5'
# output_path='/home/sam/Videos/'

#tracks, com=get_aruco_tracks(args.video_file,100, args.start_frame, args.end_frame) #size of aruco dict
try:
    tracks, com = get_aruco_tracks(args.video_file, 100, args.start_frame, args.end_frame)  # size of aruco dict
except TypeError as e:
    if 'NoneType' in str(e):
        # Create an empty file if NoneType error occurs
        tracks = np.zeros((0, 100, 2))
        com = []
    else:
        raise e
# print(tracks.shape[:])
# print("before_filter_arco")
# filtered_tracks=filter_arcuo_tracks(tracks)
# refined_tracks=link_to_sleap(filtered_tracks, args.sleap_file, args.d_thresh, args.start_frame, args.end_frame)

np.save(args.output + 'aruco_tracks.npy', tracks)
np.save(args.output + 'aruco_com.npy',np.array(com))
