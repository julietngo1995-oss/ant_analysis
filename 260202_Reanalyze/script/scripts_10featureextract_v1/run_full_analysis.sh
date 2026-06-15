#!/bin/bash

# Exit if any command fails
set -e

# Define log file
LOG_FILE="../260202_Reanalyze/results/analysis_log.txt"
mkdir -p "../260202_Reanalyze/results/"

echo "Starting Full Ant Colony Analysis Pipeline: $(date)" | tee $LOG_FILE

# List of all scripts to execute in logical order
SCRIPTS=(
    "Time_inside_nest.py"
    "Time_spent_food.py"
    "Time_spent_water.py"
    "Distance_average.py"
    "Distance_from_nest_avg.py"
    "Median_speed.py"
    "Time_of_contact.py"
    "Freq_visit.py"
    "Entropy.py"
    "Predictability.py"
)

for script in "${SCRIPTS[@]}"; do
    if [ -f "$script" ]; then
        echo "------------------------------------------------" | tee -a $LOG_FILE
        echo "RUNNING: $script" | tee -a $LOG_FILE
        echo "------------------------------------------------" | tee -a $LOG_FILE
        
        # Execute and pipe both stdout and stderr to the log
        python3 "$script" >> $LOG_FILE 2>&1
        
        echo "COMPLETED: $script" | tee -a $LOG_FILE
    else
        echo "WARNING: $script not found, skipping..." | tee -a $LOG_FILE
    fi
done

echo "------------------------------------------------" | tee -a $LOG_FILE
echo "Pipeline Finished at: $(date)" | tee -a $LOG_FILE
echo "Summary logs saved to: $LOG_FILE"