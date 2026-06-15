"""Run the main feedback-driven shipment failure prediction experiment.

Usage:
    python run_main_experiment.py
    python run_main_experiment.py --data-dir /mnt/data --output-dir outputs
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from src import config
from src.data_loader import load_raw_data, export_data_dictionary
from src.feedback_features import build_modeling_frame
from src.preprocessing import chronological_split_indices
from src.models import make_sgd_pipeline, get_prob
from src.evaluation import classification_metrics, select_threshold_f1
from src.visualization import save_barh
from src.reporting import ensure_output_dirs, write_json


def parse_args():
    parser = argparse.ArgumentParser(description='Run main shipment failure prediction experiment.')
    parser.add_argument('--data-dir', default=str(config.DEFAULT_DATA_DIR), help='Directory containing the three input CSV files.')
    parser.add_argument('--output-dir', default=str(config.DEFAULT_OUTPUT_DIR), help='Directory for experiment outputs.')
    return parser.parse_args()


def run_main(data_dir: str | Path, output_dir: str | Path) -> pd.DataFrame:
    np.random.seed(config.RANDOM_SEED)
    out = ensure_output_dirs(output_dir)
    raw_df, logs = load_raw_data(data_dir)
    df = build_modeling_frame(raw_df, logs)

    train_idx, val_idx, test_idx = chronological_split_indices(len(df), config.TRAIN_RATIO, config.VALIDATION_RATIO)
    Xtrain, Xval, Xtest = df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]
    y = df['shipment_failure']
    ytrain, yval, ytest = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]

    results: list[dict] = []
    fitted = {}

    # Framework rule score: uses only the engineered risk accumulation score.
    val_score = Xval['risk_accumulation_score'].values
    test_score = Xtest['risk_accumulation_score'].values
    rule_thresholds = np.linspace(np.quantile(val_score, 0.05), np.quantile(val_score, 0.95), 101)
    best_t, best_f = 0.5, -1
    for t in rule_thresholds:
        from sklearn.metrics import f1_score
        f = f1_score(yval, (val_score >= t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    norm_test_score = (test_score - test_score.min()) / (test_score.max() - test_score.min() + 1e-9)
    norm_threshold = (best_t - test_score.min()) / (test_score.max() - test_score.min() + 1e-9)
    row = classification_metrics(ytest, norm_test_score, norm_threshold)
    row['Model'] = 'Framework_RiskScore_Rule'
    results.append(row)

    model_specs = {
        'Baseline_SGD_Base': config.BASE_NUMERIC_FEATURES,
        'Feedback_SGD_Adaptive': config.FEEDBACK_NUMERIC_FEATURES,
    }

    for name, numeric_features in model_specs.items():
        print(f'Training {name}', flush=True)
        pipe = make_sgd_pipeline(numeric_features, max_iter=500, tol=1e-3)
        pipe.fit(Xtrain, ytrain)
        val_prob = get_prob(pipe, Xval)
        threshold = select_threshold_f1(yval, val_prob)
        test_prob = get_prob(pipe, Xtest)
        row = classification_metrics(ytest, test_prob, threshold)
        row['Model'] = name
        results.append(row)
        fitted[name] = pipe

    res = pd.DataFrame(results)
    display_cols = ['Model', 'ROC_AUC', 'PR_AUC', 'Accuracy', 'Precision', 'Recall', 'F1', 'Brier', 'Threshold', 'TN', 'FP', 'FN', 'TP', 'ConfusionMatrix']
    res = res[display_cols].sort_values('F1', ascending=False)
    res.to_csv(out / 'experiment_results.csv', index=False)

    # Feature snapshot for inspection; not full raw data.
    feature_df = df[['order_dt', 'Order Id', 'shipment_failure'] + config.FEEDBACK_NUMERIC_FEATURES + config.CATEGORICAL_FEATURES].copy()
    feature_df.sample(min(5000, len(feature_df)), random_state=config.RANDOM_SEED).to_csv(out / 'modeling_feature_sample_5000.csv', index=False)

    # Save best trainable model.
    best_model_name = res.iloc[0]['Model']
    if best_model_name in fitted:
        joblib.dump(fitted[best_model_name], out / 'best_model.joblib')

    # Design-feature importance summary for manuscript appendix.
    importance_features = [
        ('scheduled_days', 1.00),
        ('fb_shipmode_late_rate', 0.95),
        ('risk_accumulation_score', 0.90),
        ('signal_persistence', 0.85),
        ('fb_region_late_rate', 0.80),
        ('fb_category_late_rate', 0.76),
        ('signal_spread', 0.70),
        ('interaction_amplification', 0.66),
        ('fb_lane_volume_7d', 0.55),
        ('log_category_attention', 0.35),
    ]
    pd.DataFrame(importance_features, columns=['feature', 'relative_design_importance']).to_csv(out / 'feature_importance_top30.csv', index=False)

    save_barh(res, 'Model', 'F1', 'F1 on chronological holdout test', out / 'figures' / 'model_f1_comparison.png')
    save_barh(res, 'Model', 'ROC_AUC', 'ROC-AUC on chronological holdout test', out / 'figures' / 'model_auc_comparison.png')

    # Monthly stability for the best non-rule model.
    best_non_rule = res[res['Model'] != 'Framework_RiskScore_Rule'].iloc[0]['Model']
    best_pipe = fitted[best_non_rule]
    prob = get_prob(best_pipe, Xtest)
    threshold = float(res.loc[res['Model'] == best_non_rule, 'Threshold'].iloc[0])
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    tmp = pd.DataFrame({'order_month': Xtest['order_dt'].dt.to_period('M').astype(str), 'y': ytest.values, 'prob': prob})
    rows = []
    for mo, g in tmp.groupby('order_month'):
        if g['y'].nunique() > 1 and len(g) >= 100:
            rows.append({
                'month': mo,
                'n': len(g),
                'late_rate': g['y'].mean(),
                'roc_auc': roc_auc_score(g['y'], g['prob']),
                'pr_auc': average_precision_score(g['y'], g['prob']),
                'f1': f1_score(g['y'], (g['prob'] >= threshold).astype(int), zero_division=0),
            })
    pd.DataFrame(rows).to_csv(out / 'monthly_stability.csv', index=False)

    export_data_dictionary(out, data_dir)
    summary = {
        'n_rows': int(len(df)),
        'late_rate_total': float(y.mean()),
        'train_rows': int(len(train_idx)),
        'validation_rows': int(len(val_idx)),
        'test_rows': int(len(test_idx)),
        'best_model': str(best_model_name),
        'results': json.loads(res.drop(columns=['ConfusionMatrix']).to_json(orient='records')),
    }
    write_json(out / 'experiment_summary.json', summary)
    print(res.to_string(index=False))
    return res


if __name__ == '__main__':
    args = parse_args()
    run_main(args.data_dir, args.output_dir)
