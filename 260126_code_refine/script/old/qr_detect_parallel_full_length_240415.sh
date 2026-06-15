#!/bin/bash

# Check if sufficient arguments are provided
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <camera_number> [--force]"
    exit 1
fi

# Set the base path and folder name
camera_number=$1
force_process=false

# Check if the force flag is set
if [ "$#" -eq 2 ] && [ "$2" == "--force" ]; then
    force_process=true
fi

base_path="/mnt/shared2/NOMURA/NOMURA/p-Ants"

# Path where the videos are located
analysis_folder=${base_path}/"sleap_result"/"full_length"/${camera_number}

# Check if the video folder exists
if [ ! -d "${analysis_folder}" ]; then
    echo "Analysis folder not found: ${analysis_folder}"
    exit 1
fi

# Log file to record missing or small h5 files
log_file="${analysis_folder}/log_file_aruco.txt"

# Function to search for the video file under base_path
find_video_file() {
    local video_name="$1"
    local base_path="$2"
    local video_file=$(find "${base_path}" -type f -name "${video_name}" -path "*/202401[0-9][0-9]*")
    echo "$video_file"
}

# Loop through all .slp files in the video folder
for file in ${analysis_folder}/*.analysis.h5; do
    # Extract video name and frame range using regex
    start_time=$(echo $(basename $file) | grep -oP '(?<=start_)\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}')
    video_name=$(echo $(basename $file) | grep -oP '(?<=video_).+?(?=_frames)')
    frames=$(echo $(basename $file) | grep -oP '(?<=frames_)\d+-\d+')
    start_frame=$(echo $frames | cut -d'-' -f1)
    end_frame=$(echo $frames | cut -d'-' -f2)

    if [[ -z "$video_name" || -z "$start_frame" || -z "$end_frame" ]]; then
        echo "Filename $file does not match the expected pattern" >> "$log_file"
    else
        echo "Video_name: $video_name" >> "$log_file"
        echo "start_frame: $start_frame" >> "$log_file"
        echo "start_time: $start_time" >> "$log_file"

        # Search for the video file
        video_file=$(find_video_file "$video_name" "$base_path")

        if [ -z "$video_file" ]; then
            echo "Video file not found for: ${video_name}" >> "$log_file"
            continue
        fi

        # Define paths and filenames for the Python script
        analysis_file="$file"
        batch_start=$start_frame
        batch_end=$end_frame

        # Determine output file path
        output_folder="${analysis_folder}/aruco"
        output_file="${output_folder}/$(basename $file).npy"

        # Check if the output file already exists and is not empty, unless force flag is set
        if [ "$force_process" = false ] && [ -f "${output_file}" ] && [ -s "${output_file}" ]; then
            echo "Output file already exists and is not empty, skipping: ${output_file}" >> "$log_file"
            continue
        fi

        # Ensure the output directory exists
        mkdir -p "${output_folder}"

        # Execute the Python script in the background
        python3 v_inference_qr_multicpu.py --video-file "${video_file}" --sleap-file "${analysis_file}" --start-frame ${batch_start} --end-frame ${batch_end} --output "${output_file}" &
        
        # Limit the number of parallel jobs
        [ $(jobs -p | wc -l) -ge 30 ] && wait -n  # Adjust 30 to the number of parallel jobs you want to run
    fi
done

# Wait for all background jobs to finish
wait
