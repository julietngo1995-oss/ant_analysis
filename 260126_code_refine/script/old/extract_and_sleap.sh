#!/bin/bash

# Function to extract the number of frames from the video using ffprobe
extract_frames() {
    local video_file=$1
    local num_frames=$(ffprobe -v error -select_streams v -show_entries stream=nb_frames -of csv=p=0 "$video_file")
    echo "$num_frames"
}

# Function to extract the duration of the video using ffprobe
extract_duration() {
    local video_file=$1
    local duration=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$video_file")
    echo "$duration"
}

# Function to generate the video list based on provided folders
generate_video_list() {
    local folders=("$@")
    local video_list=()
    for folder in "${folders[@]}"; do
        # Ensure find command is executed in the correct path
        if [ -d "$folder" ]; then
            video_list+=($(find "$folder" -type f -name "*.avi"))
        else
            echo "Directory $folder does not exist."
        fi
    done
    echo "${video_list[@]}"
}

# Function to find the nearest earlier video based on camera number and timestamp
find_nearest_video() {
    local cam_number=$1
    local timestamp=$2
    local video_list=("${@:3}")
    local nearest_video=""
    local nearest_time=0

    timestamp_formatted=$(echo "$timestamp" | sed 's/\([0-9]\{4\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)/\1\/\2\/\3 \4:\5:\6/')
    timestamp_epoch=$(date -d "$timestamp_formatted" "+%s" 2>/dev/null)

    if [ -z "$timestamp_epoch" ]; then
        echo "Invalid timestamp format: $timestamp_formatted"
        exit 1
    fi

    for video in "${video_list[@]}"; do
        if [[ "$video" == *"$cam_number"* ]]; then
            video_time=$(basename "$video" | grep -oP '\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}')
            video_time_formatted=$(echo "$video_time" | sed 's/\([0-9]\{4\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)/\1\/\2\/\3 \4:\5:\6/')
            video_epoch=$(date -d "$video_time_formatted" "+%s" 2>/dev/null)
            
            if [ -z "$video_epoch" ]; then
                echo "Invalid video date format in file name: $video_time_formatted"
                continue
            fi

            if (( video_epoch <= timestamp_epoch )) && (( video_epoch > nearest_time )); then
                nearest_time=$video_epoch
                nearest_video=$video
            fi
        fi
    done

    echo "$nearest_video"
}

# Function to check the size and validity of the .h5 file
check_h5_file() {
    local file=$1
    local min_size=$2
    local is_valid=true

    # Check file size
    file_size=$(stat -c%s "$file")
    if [ "$file_size" -lt "$min_size" ]; then
        echo "File size too small: $file_size bytes"
        is_valid=false
    else
        # Check if the file can be opened using h5dump
        h5dump "$file" &> /dev/null
        if [ $? -ne 0 ]; then
            echo "Failed to open .h5 file: $file"
            is_valid=false
        fi
    fi

    echo "$is_valid"
}

# Main script to extract 5-minute segments every 30 minutes
if [ "$#" -lt 4 ]; then
    echo "Usage: $0 <camera_number> <start_time> <end_time> <folder1> [<folder2> ... <folderN>]"
    exit 1
fi

camera_number=$1
start_time=$2
end_time=$3
shift 3
folders=("$@")

# Generate video list from provided folders
video_list=($(generate_video_list "${folders[@]}"))

# Convert start and end times to epoch
start_epoch=$(date -d "$(echo $start_time)" "+%s")
end_epoch=$(date -d "$(echo $end_time)" "+%s")

current_epoch=$start_epoch
segment_duration=300  # 5 minutes in seconds
interval=1800  # 30 minutes in seconds

# Paths to SLEAP models
centroid_model="/mnt/shared2/NOMURA/NOMURA/p-Ants/Ants_data_from_Makoto/231223_113827.centroid.n=82/training_config.json"
centered_instance_model="/mnt/shared2/NOMURA/NOMURA/p-Ants/Ants_data_from_Makoto/231223_142806.centered_instance.n=82/training_config.json"
sleap_folder="/mnt/shared2/NOMURA/NOMURA/p-Ants/sleap_result/30min_segments/${camera_number}"
log_file="${sleap_folder}/process_log.txt"

# Check if the output folder exists, create it if not
if [ ! -d "${sleap_folder}" ]; then
    echo "Output folder not found. Creating ${sleap_folder}"
    mkdir -p "${sleap_folder}"
fi

min_h5_size=$((1024 * 1024))  # 1 MB as the minimum size threshold

while [ "$current_epoch" -lt "$end_epoch" ]; do
    # Convert current_epoch to timestamp
    current_timestamp=$(date -d "@$current_epoch" "+%Y-%m-%d-%H-%M-%S")
    
    # Find the nearest video
    video_name=$(find_nearest_video "$camera_number" "$current_timestamp" "${video_list[@]}")
    
    if [ -z "$video_name" ]; then
        echo "No matching video found for timestamp $current_timestamp"
        current_epoch=$((current_epoch + interval))
        continue
    fi

    # Calculate start and end frames
    video_start_time=$(basename "$video_name" | grep -oP '\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}')
    video_start_time_formatted=$(echo "$video_start_time" | sed 's/\([0-9]\{4\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)-\([0-9]\{2\}\)/\1\/\2\/\3 \4:\5:\6/')
    video_start_epoch=$(date -d "$video_start_time_formatted" "+%s" 2>/dev/null)
    
    if [ -z "$video_start_epoch" ]; then
        echo "Invalid video start date format: $video_start_time_formatted"
        current_epoch=$((current_epoch + interval))
        continue
    fi

    num_frames=$(extract_frames "$video_name")
    frame_rate=$(ffprobe -v error -select_streams v -show_entries stream=r_frame_rate -of csv=p=0 "$video_name")
    frame_rate=$(echo $frame_rate | awk -F'/' '{if($2) print $1 / $2; else print $1}')

    elapsed_seconds=$(echo "$current_epoch - $video_start_epoch" | bc)
    start_frame=$(echo "$elapsed_seconds * $frame_rate" | bc -l)
    start_frame=$(printf "%.0f" $start_frame)

    end_frame=$(echo "($elapsed_seconds + $segment_duration) * $frame_rate" | bc -l)
    end_frame=$(printf "%.0f" $end_frame)

    if [ "$start_frame" -lt 0 ]; then
        start_frame=0
    fi

    if [ "$end_frame" -gt "$num_frames" ]; then
        end_frame=$num_frames
    fi

    echo "Processing segment from $current_timestamp (frames $start_frame to $end_frame) from video $video_name"

    # SLEAP file name
    sleap_file="${sleap_folder}/start_${current_timestamp}_video_$(basename ${video_name})_frames_${start_frame}-${end_frame}.slp"
    analysis_file="${sleap_folder}/start_${current_timestamp}_video_$(basename ${video_name})_frames_${start_frame}-${end_frame}.analysis.h5"

    echo "Processing segment: current_timestamp=$current_timestamp, start_frame=$start_frame, end_frame=$end_frame" >> $log_file
    echo "SLEAP file: $sleap_file" >> $log_file

    # SLEAP tracking process
    sleap-track "${video_name}" --frames ${start_frame}-${end_frame} \
    -m "${centroid_model}" \
    -m "${centered_instance_model}" \
    --tracking.tracker simple --tracking.target_instance_count 1 --tracking.pre_cull_to_target 0 \
    --tracking.pre_cull_iou_threshold 0.8 \
    --tracking.similarity iou \
    --tracking.match hungarian \
    --tracking.track_window 5 \
    --tracking.post_connect_single_breaks 0 \
    --output "${sleap_file}" \
    --verbosity json --no-empty-frames

    # Convert SLEAP analysis file
    sleap-convert "${sleap_file}" -o "${analysis_file}" --format analysis

    # Validate the generated .h5 file
    valid_h5=$(check_h5_file "${analysis_file}" $min_h5_size)

    if [ "$valid_h5" = false ]; then
        echo "Invalid .h5 file detected. Re-running sleap-convert for $sleap_file" >> $log_file
        sleap-convert "${sleap_file}" -o "${analysis_file}" --format analysis
    fi

    echo "Completed processing segment: current_timestamp=$current_timestamp, start_frame=$start_frame, end_frame=$end_frame" >> $log_file

    current_epoch=$((current_epoch + interval))
done

echo "Processing completed."
