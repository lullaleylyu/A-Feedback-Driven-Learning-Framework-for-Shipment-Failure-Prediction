#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

DATA_DIR="${1:-${DATA_DIR:-/mnt/data}}"
OUTPUT_DIR="${2:-${OUTPUT_DIR:-outputs}}"
FRAME="$OUTPUT_DIR/_work/modeling_frame.pkl"
RUNS="$OUTPUT_DIR/_model_runs"
PYTHON="${PYTHON:-python}"

echo "[1/11] Build features"
"$PYTHON" build_features.py --data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR"

mkdir -p "$RUNS"

echo "[2/11] Train M1 Linear Baseline"
"$PYTHON" train_single_model.py --frame-pkl "$FRAME" --output-dir "$RUNS" --name M1_Linear_Baseline --model-type linear --feature-key base --threshold-policy f1
echo "[3/11] Train M2 Linear Feedback"
"$PYTHON" train_single_model.py --frame-pkl "$FRAME" --output-dir "$RUNS" --name M2_Linear_Feedback --model-type linear --feature-key feedback --threshold-policy f1
echo "[4/11] Train M3 GB Baseline"
"$PYTHON" train_single_model.py --frame-pkl "$FRAME" --output-dir "$RUNS" --name M3_GB_Baseline --model-type hgb --feature-key base --threshold-policy f1
echo "[5/11] Train M4 GB Feedback"
"$PYTHON" train_single_model.py --frame-pkl "$FRAME" --output-dir "$RUNS" --name M4_GB_Feedback_F1 --model-type hgb --feature-key feedback --threshold-policy f1 --save-model

echo "[6/11] Ablation A1"
"$PYTHON" train_single_model.py --frame-pkl "$FRAME" --output-dir "$RUNS" --name A1_Baseline_Operational --model-type hgb --feature-key A1_Baseline_Operational --threshold-policy f1
echo "[7/11] Ablation A2"
"$PYTHON" train_single_model.py --frame-pkl "$FRAME" --output-dir "$RUNS" --name A2_Plus_Historical_Feedback --model-type hgb --feature-key A2_Plus_Historical_Feedback --threshold-policy f1
echo "[8/11] Ablation A3"
"$PYTHON" train_single_model.py --frame-pkl "$FRAME" --output-dir "$RUNS" --name A3_Plus_Rolling_Feedback --model-type hgb --feature-key A3_Plus_Rolling_Feedback --threshold-policy f1
echo "[9/11] Ablation A4"
"$PYTHON" train_single_model.py --frame-pkl "$FRAME" --output-dir "$RUNS" --name A4_Plus_Escalation --model-type hgb --feature-key A4_Plus_Escalation --threshold-policy f1
echo "[10/11] Ablation A5"
"$PYTHON" train_single_model.py --frame-pkl "$FRAME" --output-dir "$RUNS" --name A5_Full_Feedback_Interactions --model-type hgb --feature-key A5_Full_Feedback_Interactions --threshold-policy f1

echo "[11/11] Aggregate results"
"$PYTHON" aggregate_results.py "$OUTPUT_DIR"
