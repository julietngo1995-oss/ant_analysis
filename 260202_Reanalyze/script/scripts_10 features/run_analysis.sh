#!/bin/bash

# ==========================================
# 1. BATCH CONFIGURATION (The 4 Folders)
# ==========================================
# Arrays must be the same length. Index 0 of Inputs matches Index 0 of Outputs.
INPUT_FOLDERS=("combined_csv_12_17" "cleaned_data_12_17")
OUTPUT_SUFFIXES=("combined" "cleaned" "combined_aruco" "cleaned_aruco")

# ==========================================
# 2. GLOBAL PATHS & SETTINGS
# ==========================================
CODE_DIR="../260202_Reanalyze"
DATA_BASE="../260202_Reanalyze/data"
RESULTS_BASE="../260202_Reanalyze/results_12_17"
ZONE_DIR="../260202_Reanalyze/data/Frame_extract/"

# Global Analysis Parameters
WORKERS=100
CUTOFF_DATE="2024-01-17-16-00-00"

# --- Camera & Zone Configuration (12_17) ---
CAM_NEST="cam12"
CAM_FORAGE="cam17"

NEST_Y=2268           # Hard threshold (Predictability/Entropy)
EDGE_OFFSET=215       # Width of the "Edge" band
CAM19_EDGE_Y=215      # Additive offset for Distance Calculation

# Zone Files
# NOTE: Ensure these file paths are correct for the 12/17 pair. 
# (Fixed typo 'cam14 l9' -> 'cam19' below)
WATER_BEFORE="${ZONE_DIR}first_frame_cam17_before_stim2.csv" 
WATER_AFTER="${ZONE_DIR}first_frame_cam17_after_stim2.csv"
FOOD_BEFORE="${ZONE_DIR}first_frame_cam17_before_stim.csv"
FOOD_AFTER="${ZONE_DIR}first_frame_cam17_after_stim.csv"
NEST_FILE="${ZONE_DIR}first_frame_cam14_before_stim_gate.csv"

# ==========================================
# 3. MAIN LOOP
# ==========================================

# Loop through the indices of the arrays (0, 1, 2, 3)
for i in "${!INPUT_FOLDERS[@]}"; do
    
    # Get current folder names
    IN_NAME="${INPUT_FOLDERS[$i]}"
    OUT_NAME="${OUTPUT_SUFFIXES[$i]}"

    # Construct full paths
    INPUT_DIR="${DATA_BASE}/${IN_NAME}/"
    OUT_CSV_DIR="${RESULTS_BASE}/csv_${OUT_NAME}/"
    OUT_IMG_DIR="${RESULTS_BASE}/images_${OUT_NAME}/"

    # Create Output Directories
    mkdir -p "$OUT_CSV_DIR"
    mkdir -p "$OUT_IMG_DIR"

    echo ""
    echo "##########################################################"
    echo "  RUNNING BATCH $((i+1))/4"
    echo "  Input:  $IN_NAME"
    echo "  Output: $OUT_NAME"
    echo "##########################################################"

    # 1. Predictability
    echo "[1/10] Running Predictability..."
    python "$CODE_DIR/Predictability.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --nest_y "$NEST_Y" --edge_offset "$EDGE_OFFSET" \
        --workers "$WORKERS" --cutoff "$CUTOFF_DATE" \
        --cam_nest "$CAM_NEST" --cam_forage "$CAM_FORAGE"

    # 2. Median Speed & Move Time
    echo "[2/10] Running Median Speed & Move Time..."
    python "$CODE_DIR/Median_speed.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --workers "$WORKERS" --cutoff "$CUTOFF_DATE"

    # 3. Frequency of Visits
    echo "[3/10] Running Visit Frequency..."
    python "$CODE_DIR/Freq_visit.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --nest_y "$NEST_Y" --workers "$WORKERS" \
        --cam_nest "$CAM_NEST"

    # 4. Entropy
    echo "[4/10] Running Entropy..."
    python "$CODE_DIR/Entropy.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --nest_y "$NEST_Y" --edge_offset "$EDGE_OFFSET" \
        --workers "$WORKERS" --cutoff "$CUTOFF_DATE" \
        --cam_nest "$CAM_NEST" --cam_forage "$CAM_FORAGE"

    # 5. Distance from Nest (Avg & Std)
    echo "[5/10] Running Distance from Nest..."
    python "$CODE_DIR/Distance_from_nest_avg.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --workers "$WORKERS" --cutoff "$CUTOFF_DATE" \
        --nest_file "$NEST_FILE" \
        --cam19_edge_y "$CAM19_EDGE_Y" \
        --cam_nest "$CAM_NEST" \
        --cam_forage "$CAM_FORAGE"

    # 6. Distance Travelled (Total)
    echo "[6/10] Running Total Distance Travelled..."
    python "$CODE_DIR/Distance_average.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --workers "$WORKERS" --cutoff "$CUTOFF_DATE"

    # 7. Time in Water (%)
    echo "[7/10] Running Time in Water..."
    python "$CODE_DIR/Time_spent_water.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --zone_before "$WATER_BEFORE" --zone_after "$WATER_AFTER" \
        --workers "$WORKERS" --cutoff "$CUTOFF_DATE" \
        --cam_forage "$CAM_FORAGE"

    # 8. Time in Food (%)
    echo "[8/10] Running Time in Food..."
    python "$CODE_DIR/Time_spent_food.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --zone_before "$FOOD_BEFORE" --zone_after "$FOOD_AFTER" \
        --workers "$WORKERS" --cutoff "$CUTOFF_DATE" \
        --cam_forage "$CAM_FORAGE"

    # 9. Time of Contact
    echo "[9/10] Running Time of Contact..."
    python "$CODE_DIR/Time_of_contact.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --workers "$WORKERS"

    # 10. Time Outside Nest (%)
    echo "[10/10] Running Time Outside Nest..."
    python "$CODE_DIR/Time_outside_nest.py" \
        --input "$INPUT_DIR" --out_csv "$OUT_CSV_DIR" --out_img "$OUT_IMG_DIR" \
        --nest_y "$NEST_Y" --workers "$WORKERS" --cutoff "$CUTOFF_DATE" \
        --cam_nest "$CAM_NEST"

    echo "Finished Batch: $OUT_NAME"
done

echo ""
echo "=========================================="
echo "      ALL 4 FOLDERS PROCESSED"
echo "=========================================="