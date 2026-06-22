# Enhanced Modular Feedback-Driven Risk Accumulation Package

This package contains the enhanced modular code, output tables, figures, and trained model artifact for the supply-chain shipment failure prediction experiments.

## What changed from the previous model

The earlier version mainly used a linear SGD/logistic-style model. The enhanced version adds:

1. Nonlinear Gradient Boosting using `HistGradientBoostingClassifier`.
2. Rolling-window feedback signals such as 7-day, 14-day, and 30-day shifted late-rate features.
3. Shifted EWMA feedback memory features.
4. Explicit interaction terms aligned with the framework's interaction-amplification logic.
5. F1, F2, and cost-sensitive threshold evaluation.
6. Ranking metrics for top-risk shipment prioritization.
7. Modular one-model-per-process execution for easier review and reproducibility.

## Main result summary

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | FN | FP | FN5 Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 Linear Baseline | 0.7767 | 0.8401 | 0.5995 | 0.9375 | 0.7314 | 931 | 9,329 | 13,984 |
| M2 Linear Feedback | 0.8351 | 0.8783 | 0.7403 | 0.8007 | 0.7693 | 2,969 | 4,184 | 19,029 |
| M3 GB Baseline | 0.8018 | 0.8609 | 0.5927 | 0.9954 | 0.7430 | 68 | 10,190 | 10,530 |
| M4 GB Feedback, F1 threshold | 0.8582 | 0.8944 | 0.7374 | 0.8442 | 0.7872 | 2,321 | 4,478 | 16,083 |
| M5 GB Feedback, F2 threshold | 0.8582 | 0.8944 | 0.6187 | 0.9819 | 0.7591 | 269 | 9,017 | 10,362 |
| M6 GB Feedback, cost-optimal FN5 | 0.8582 | 0.8944 | 0.6187 | 0.9819 | 0.7591 | 269 | 9,017 | 10,362 |

Key interpretation: the enhanced nonlinear feedback model improves ROC-AUC, PR-AUC, and F1 relative to the linear feedback model and the GB baseline in this chronological test split. The F1-optimized feedback GB model reaches the strongest conventional predictive performance among the included models. The F2/cost-sensitive threshold variant shifts the same probability model toward high-recall early-warning behavior; its cost result depends on the assumed false-negative/false-positive ratio and should be treated as scenario analysis, not a calibrated industry cost estimate.

## Ablation result summary

| Ablation Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 Baseline Operational | 0.8018 | 0.8609 | 0.5927 | 0.9954 | 0.7430 | 68 | 10,190 |
| A2 + Historical Feedback | 0.7990 | 0.8589 | 0.5981 | 0.9742 | 0.7412 | 384 | 9,754 |
| A3 + Rolling Feedback | 0.8573 | 0.8941 | 0.7415 | 0.8338 | 0.7849 | 2,476 | 4,331 |
| A4 + Escalation | 0.8571 | 0.8938 | 0.7383 | 0.8394 | 0.7856 | 2,392 | 4,433 |
| A5 Full Feedback Interactions | 0.8582 | 0.8944 | 0.7374 | 0.8442 | 0.7872 | 2,321 | 4,478 |

The ablation study shows that the largest performance gain comes from adding rolling feedback memory. Escalation and interaction terms provide smaller incremental improvements, but they strengthen the interpretability and framework alignment of the model.

## Important output files

```text
outputs/enhanced_model_results.csv
outputs/enhanced_ablation_results.csv
outputs/cost_sensitivity_results.csv
outputs/ranking_metrics_topk.csv
outputs/enhanced_feature_importance_top40.csv
outputs/enhanced_monthly_stability.csv
outputs/enhanced_modeling_feature_sample_5000.csv
outputs/data_dictionary.csv
outputs/best_enhanced_gb_feedback_model.joblib
outputs/figures/
```

## Modular code structure

```text
src/
├── config.py
├── data_loader.py
├── preprocessing.py
├── feedback_features.py
├── models.py
├── evaluation.py
├── visualization.py
└── reporting.py

build_features.py
train_single_model.py
aggregate_results.py
run_all.sh
run_enhanced_experiment.py
```

## How to reproduce

The raw files are not included in this zip because they are large. Place these files in `/mnt/data` or edit `src/config.py` to point to your data folder:

```text
DataCoSupplyChainDataset(1).csv
DescriptionDataCoSupplyChain(2).csv
tokenized_access_logs(1).csv
```

Then run:

```bash
bash run_all.sh /path/to/data outputs
```

You can also set `DATA_DIR` and `OUTPUT_DIR`:

```bash
DATA_DIR=/path/to/data OUTPUT_DIR=outputs bash run_all.sh
```

Or run the steps manually:

```bash
python build_features.py
python train_single_model.py --frame-pkl outputs/_work/modeling_frame.pkl --output-dir outputs/_model_runs --name M4_GB_Feedback_F1 --model-type hgb --feature-key feedback --threshold-policy f1 --save-model
python aggregate_results.py
```

## Notes on interpretation

The enhanced model should be positioned as a stronger early-warning and risk-ranking framework. It now has a clearer empirical advantage over the previous linear version, especially in ROC-AUC, PR-AUC, and F1. The cost-sensitive version should be used when the operational objective is to reduce missed shipment failures under an asymmetric false-negative cost assumption.

Important code-review caveat: source code now initializes cold-start feedback priors with a fixed neutral prior rather than the full-sample target mean. The raw files are not included here, so regenerate the result CSV/JSON files before final journal submission and refresh manuscript numbers if they change.
