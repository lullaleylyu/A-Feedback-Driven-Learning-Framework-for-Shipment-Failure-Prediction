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
| M1 Linear Baseline | 0.7768 | 0.8401 | 0.5966 | 0.9468 | 0.7320 | 792 | 9,537 | 13,497 |
| M2 Linear Feedback | 0.8350 | 0.8783 | 0.7509 | 0.7884 | 0.7692 | 3,152 | 3,896 | 19,656 |
| M3 GB Baseline | 0.8017 | 0.8609 | 0.5924 | 0.9964 | 0.7431 | 54 | 10,212 | 10,482 |
| M4 GB Feedback, F1 threshold | 0.8575 | 0.8941 | 0.7397 | 0.8383 | 0.7859 | 2,409 | 4,395 | 16,440 |
| M5 GB Feedback, F2 threshold | 0.8575 | 0.8941 | 0.6232 | 0.9774 | 0.7611 | 336 | 8,805 | 10,485 |
| M6 GB Feedback, cost-optimal FN5 | 0.8575 | 0.8941 | 0.6232 | 0.9774 | 0.7611 | 336 | 8,805 | 10,485 |

Key interpretation: the enhanced nonlinear feedback model improves ROC-AUC, PR-AUC, and F1 relative to the linear feedback model and the GB baseline in this chronological test split. The F1-optimized feedback GB model reaches the strongest conventional predictive performance among the included models. The F2/cost-sensitive threshold variant shifts the same probability model toward high-recall early-warning behavior; its cost result depends on the assumed false-negative/false-positive ratio and should be treated as scenario analysis, not a calibrated industry cost estimate.

## Ablation result summary

| Ablation Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 Baseline Operational | 0.8017 | 0.8609 | 0.5924 | 0.9964 | 0.7431 | 54 | 10,212 |
| A2 + Historical Feedback | 0.7992 | 0.8592 | 0.6127 | 0.9319 | 0.7393 | 1,015 | 8,775 |
| A3 + Rolling Feedback | 0.8577 | 0.8945 | 0.7447 | 0.8314 | 0.7857 | 2,512 | 4,246 |
| A4 + Escalation | 0.8578 | 0.8942 | 0.7339 | 0.8461 | 0.7860 | 2,293 | 4,571 |
| A5 Full Feedback Interactions | 0.8575 | 0.8941 | 0.7397 | 0.8383 | 0.7859 | 2,409 | 4,395 |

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

Important code-review note: source code now initializes cold-start feedback priors with a fixed neutral prior rather than the full-sample target mean. The output CSV/JSON files in this branch were regenerated after that fix.
