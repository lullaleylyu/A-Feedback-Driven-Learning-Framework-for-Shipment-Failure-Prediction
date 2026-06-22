# A-Feedback-Driven-Learning-Framework-for-Shipment-Failure-Prediction

# Feedback-Driven Supply Chain Reliability Prediction - Modular Code Package

This package reproduces the experiments for the manuscript framework:

**From Weak Signals to Shipment Failures: A Feedback-Driven Risk Accumulation Framework for Supply Chain Reliability Prediction**

The package has been refactored from a single research script into separate modules so that the framework, features, models, and evaluations are easier to inspect.

## Package structure

```text
Detailed Codes & Figures/
├── build_features.py                   # Builds the leakage-controlled modeling frame
├── train_single_model.py               # Trains one configured model per process
├── aggregate_results.py                # Aggregates metrics, thresholds, figures, and summary JSON
├── run_enhanced_experiment.py          # Convenience entry point
├── run_all.sh                          # Full enhanced experiment workflow
├── requirements.txt
├── README.md
├── src/
│   ├── config.py                       # Feature lists, paths, random seed, cost settings
│   ├── data_loader.py                  # CSV loading and data dictionary export
│   ├── preprocessing.py                # Target creation, date sorting, base variables
│   ├── feedback_features.py            # Historical feedback, rolling memory, escalation, risk score
│   ├── models.py                       # sklearn pipelines
│   ├── evaluation.py                   # Metrics, thresholds, cost function
│   ├── visualization.py                # Result charts
│   └── reporting.py                    # JSON/output helpers
└── outputs/                            # Existing result files and generated outputs
    ├── enhanced_model_results.csv
    ├── enhanced_ablation_results.csv
    ├── cost_sensitivity_results.csv
    ├── ranking_metrics_topk.csv
    ├── enhanced_monthly_stability.csv
    ├── enhanced_feature_importance_top40.csv
    └── figures/
```

## Required input files

By default the scripts look for these files in `/mnt/data`:

- `DataCoSupplyChainDataset(1).csv`
- `DescriptionDataCoSupplyChain(2).csv`
- `tokenized_access_logs(1).csv`

If your data files are somewhere else, pass the directory to the run script or set `DATA_DIR`.

## How to run

Install dependencies:

```bash
cd "Detailed Codes & Figures"
pip install -r requirements.txt
```

Run the enhanced experiment workflow:

```bash
bash run_all.sh /path/to/data outputs
```

Equivalent environment-variable form:

```bash
DATA_DIR=/path/to/data OUTPUT_DIR=outputs bash run_all.sh
```

## Main experiment output

`outputs/enhanced_model_results.csv` compares the linear baseline, linear feedback model, gradient boosting baseline, and enhanced feedback gradient boosting model under F1, F2, and FN5 cost-sensitive threshold policies.

The target is:

```text
shipment_failure = Late_delivery_risk
```

`1` means late shipment / shipment failure, and `0` means non-late shipment.

Chronological split:

- Train: first 70% by order date
- Validation: next 15%, used for threshold choice
- Test: final 15%, used for final reporting

Important leakage control:

- `Delivery Status` is not used as an input feature.
- `Days for shipping (real)` is not used directly as an ordinary predictor.
- Actual shipping delay is only used to create shifted historical feedback variables, so each row only uses prior observed outcomes.

## Extended experiment output

`outputs/enhanced_ablation_results.csv` evaluates:

| Model | Purpose |
|---|---|
| A1_Baseline_Operational | Base operational features only |
| A2_Plus_Historical_Feedback | Adds shifted expanding historical feedback memory |
| A3_Plus_Rolling_Feedback | Adds shifted rolling-window and EWMA memory |
| A4_Plus_Escalation | Adds persistence/intensity/spread/risk score |
| A5_Full_Feedback_Interactions | Uses all feedback, escalation, and interaction features |

`outputs/cost_sensitivity_results.csv` evaluates:

```text
Cost = C_FN * FN + C_FP * FP
```

with false-negative costs of 3, 5, and 10 while false-positive cost is 1.

## Result interpretation

The enhanced nonlinear feedback model improves ROC-AUC, PR-AUC, and F1 relative to the linear feedback model and GB baseline in the included chronological test split. The result should still be interpreted cautiously:

- The dataset is a general DataCo fulfillment dataset, not semiconductor-specific field data.
- The feedback loop is an offline shifted-memory approximation, not a deployed online learning system.
- Product/category access-log counts are static proxy features because the packaged tokenized logs are not timestamp-aligned to shipment prediction times.
- Cost-sensitive results are scenario analyses based on assumed false-negative/false-positive cost ratios.
- The strongest empirical claim is risk ranking and early-warning triage under the reported split, not causal explanation or automatic intervention.


# Operational Reliability Dynamics ML/AI Experiment Package

Title: Operational Reliability Dynamics in Semiconductor Supply Chains: A Feedback-Driven Learning Framework for Shipment Failure Prediction

Input files:
- DataCoSupplyChainDataset(1).csv
- DescriptionDataCoSupplyChain(2).csv
- tokenized_access_logs(1).csv

Target:
- shipment_failure = Late_delivery_risk, where 1 means late shipment / OTS failure and 0 means not late.

Chronological split:
- Train: first 70% by order date
- Validation: next 15% by order date, used only for threshold choice
- Test: final 15% by order date

Best model selected by test F1 in this run: Feedback_SGD_Adaptive

Important leakage control:
- Delivery Status and actual Days for shipping (real) were not used directly as ordinary predictors because they are post-outcome fields.
- Actual shipping days were only used in shifted historical feedback variables, meaning each row can use only prior observed outcomes.

Files included:
- run_framework_experiment.py: full reproducible code
- experiment_results.csv: model metrics
- monthly_stability.csv: monthly holdout diagnostics
- feature_importance_top30.csv: top permutation importance estimates
- modeling_feature_sample_5000.csv: sample of engineered features
- best_model.joblib: serialized best model when applicable
- model_f1_comparison.png and model_auc_comparison.png: result charts


## Additional experiments added
- ablation_study_results.csv: M1 baseline, M2 historical feedback, M3 escalation-only, M4 full framework.
- cost_sensitive_results.csv: threshold selection using cost = C_FN * FN + C_FP * FP for FN costs of 3, 5, and 10.
- ablation_f1_comparison.png, ablation_recall_comparison.png, cost_sensitive_fn5_comparison.png.
