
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
