#!/bin/bash
# Exit immediately if any command fails
set -e

echo "=================================================="
echo "Starting the PKL to NPY Conversion Pipeline"
echo "Date: $(date)"
echo "=================================================="

# Define the Python script name
PYTHON_SCRIPT="preprocessing_trackID.py"
LOG_FILE="output.log"

echo "Running $PYTHON_SCRIPT with standard configuration..."
echo "Standard output and errors will be saved to $LOG_FILE"

# Run the python script and log both stdout and stderr to the log file.
python3 -u $PYTHON_SCRIPT | tee $LOG_FILE

echo "=================================================="
echo "Pipeline execution finished at: $(date)"
echo "=================================================="