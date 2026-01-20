#!/bin/bash
set -e
echo "--- Shell Script Start ---"

# Activate venv
echo "--- Activate Virtual Environment ---"
source venv/bin/activate

# Run inference
echo "--- Run Inference ---"
python3 src/inference.py \
  --test_path "$2" \
  --output_path predictions.csv

# Deactivate
echo "--- Deactivate Virtual Environment ---"
deactivate

echo "--- Shell Script Stop ---"
