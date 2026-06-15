#!/bin/bash
# GPU Check: Verify that TensorFlow can actually see the GPU
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/juliet/miniconda3/envs/sleapp2/lib
echo "Checking for GPU availability..."

python3 -c "import tensorflow as tf; import sys; sys.exit(0) if len(tf.config.list_physical_devices('GPU')) > 0 else sys.exit(1)"

if [ $? -ne 0 ]; then
    echo "CRITICAL ERROR: No GPU detected by TensorFlow."
    echo "The script will stop now to prevent memory exhaustion on the CPU."
    echo "Please check your CUDA/LD_LIBRARY_PATH settings."
    exit 1
else
    echo "GPU detected. Proceeding with analysis..."
fi

# 引数の数が正しいかを確認
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <exp_date> [--process-folder] [video_name]"
    exit 1
fi

# 引数から実験日を取得
exp_date=$1

# ベースパスを設定
base_path="/mnt/shared2/JULIET/260126_code_refine"
sleap_folder="${base_path}/results/sleap_result/${exp_date}"

# SLEAPモデルのパス
centroid_model="${base_path}/pretrain_sleap/Pretrained_sleap_model_by_Makoto/231223_113827.centroid.n=82/training_config.json"
centered_instance_model="${base_path}/pretrain_sleap/Pretrained_sleap_model_by_Makoto/231223_142806.centered_instance.n=82/training_config.json"

process_folder=false
video_name=""

# 引数を解析
for arg in "$@"
do
    case $arg in
        --process-folder)
        process_folder=true
        shift
        ;;
        *)
        video_name=$arg
        ;;
    esac
done

process_video() {
    local video_file=$1
    local sleap_folder=$2
    # ファイル名から拡張子を除去
    local video_base_name=$(basename -- "$video_file")
    local video_name="${video_base_name%.*}"

    # SLEAPファイル名
    sleap_file="${sleap_folder}/${video_name}/out_full.slp"
    analysis_file="${sleap_folder}/${video_name}/out_full.analysis.h5"

    # Check if the output folder exists, create it if not
    if [ ! -d "${sleap_folder}/${video_name}" ]; then
        mkdir -p "${sleap_folder}/${video_name}"
    fi

    # SLEAPのトラッキング処理
    sleap-track "${video_file}" \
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

    # SLEAPの解析ファイルを変換
    sleap-convert "${sleap_file}" -o "${analysis_file}" --format analysis
}

# フォルダから全ての動画を処理する場合
if [ "$process_folder" = true ]; then
    for video_file in "${base_path}/${exp_date}"/*.avi; do
        process_video "$video_file" "$sleap_folder"
    done
else
    # 特定の動画ファイルを処理する
    video_file="${base_path}/${exp_date}/${video_name}"
    process_video "$video_file" "$sleap_folder"
fi