# A-Feedback-Driven-Learning-Framework-for-Shipment-Failure-Prediction

# Feedback-Driven Supply Chain Reliability Prediction — Modular Code Package

This package reproduces the experiments for the manuscript framework:

**From Weak Signals to Shipment Failures: A Feedback-Driven Risk Accumulation Framework for Supply Chain Reliability Prediction**

The package has been refactored from a single research script into separate modules so that the framework, features, models, and evaluations are easier to inspect.

## Package structure

```text
semiconductor_framework_modular_package/
├── run_main_experiment.py              # Main model comparison experiment
├── run_extended_experiments.py         # Ablation + cost-sensitive experiments
├── requirements.txt
├── README.md
├── src/
│   ├── config.py                       # Feature lists, paths, random seed, cost settings
│   ├── data_loader.py                  # CSV loading and data dictionary export
│   ├── preprocessing.py                # Target creation, date sorting, base variables
│   ├── feedback_features.py            # Historical feedback, escalation, risk score
│   ├── models.py                       # sklearn pipelines
│   ├── evaluation.py                   # Metrics, thresholds, cost function
│   ├── visualization.py                # Result charts
│   └── reporting.py                    # JSON/zip/output helpers
├── outputs/                            # Existing result files and generated outputs
│   ├── experiment_results.csv
│   ├── ablation_study_results.csv
│   ├── cost_sensitive_results.csv
│   ├── monthly_stability.csv
│   ├── feature_importance_top30.csv
│   └── figures/
├── data/
│   └── modeling_feature_sample_5000.csv
└── legacy/                             # Original single-file scripts for reference
```

## Required input files

By default the scripts look for these files in `/mnt/data`:

- `DataCoSupplyChainDataset(1).csv`
- `DescriptionDataCoSupplyChain(2).csv`
- `tokenized_access_logs(1).csv`

If your data files are somewhere else, use `--data-dir`.

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the main experiment:

```bash
python run_main_experiment.py --data-dir /mnt/data --output-dir outputs
```

Run ablation and cost-sensitive experiments:

```bash
python run_extended_experiments.py --data-dir /mnt/data --output-dir outputs
```

## Main experiment output

`experiment_results.csv` compares:

1. `Framework_RiskScore_Rule`
2. `Baseline_SGD_Base`
3. `Feedback_SGD_Adaptive`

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

`ablation_study_results.csv` evaluates:

| Model | Purpose |
|---|---|
| M1_Baseline_Operational | Base operational features only |
| M2_Baseline_plus_Historical_Feedback | Adds historical feedback memory |
| M3_Baseline_plus_Escalation | Adds persistence/intensity/spread/risk score |
| M4_Full_Feedback_Framework | Uses all feedback and escalation features |

`cost_sensitive_results.csv` evaluates:

```text
Cost = C_FN * FN + C_FP * FP
```

with false-negative costs of 3, 5, and 10 while false-positive cost is 1.

## Result interpretation

The full feedback framework does not substantially improve conventional ranking metrics compared with the baseline. Its value is mainly operational:

- It produces a high-recall early-warning behavior.
- It substantially reduces false negatives in the ablation study.
- It achieves lower cost under cost-sensitive evaluation when missing a shipment failure is more expensive than generating a false alert.

This supports the model as an interpretable shipment-failure warning framework, not as a high-precision automatic decision model.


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
