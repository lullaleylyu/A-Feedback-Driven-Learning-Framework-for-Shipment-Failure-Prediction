"""Run ablation and cost-sensitive extensions.

Usage:
    python run_extended_experiments.py
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_raw_data
from src.feedback_features import build_modeling_frame
from src.preprocessing import chronological_split_indices
from src.models import make_sgd_pipeline, get_prob
from src.evaluation import classification_metrics, select_threshold_f1, select_threshold_cost, add_cost_fields
from src.visualization import save_barh
from src.reporting import ensure_output_dirs, write_json


def parse_args():
    parser = argparse.ArgumentParser(description='Run ablation and cost-sensitive experiments.')
    parser.add_argument('--data-dir', default=str(config.DEFAULT_DATA_DIR), help='Directory containing the input CSV files.')
    parser.add_argument('--output-dir', default=str(config.DEFAULT_OUTPUT_DIR), help='Directory for experiment outputs.')
    return parser.parse_args()


def run_extended(data_dir: str | Path, output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    np.random.seed(config.RANDOM_SEED)
    out = ensure_output_dirs(output_dir)
    raw_df, logs = load_raw_data(data_dir)
    df = build_modeling_frame(raw_df, logs)

    train_idx, val_idx, test_idx = chronological_split_indices(len(df), config.TRAIN_RATIO, config.VALIDATION_RATIO)
    Xtrain, Xval, Xtest = df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]
    y = df['shipment_failure']
    ytrain, yval, ytest = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]

    ablation_rows: list[dict] = []
    cost_rows: list[dict] = []

    for model_name, numeric_features in config.FEATURE_SETS.items():
        print(f'Training {model_name}', flush=True)
        pipe = make_sgd_pipeline(numeric_features, max_iter=80, tol=1e-2)
        pipe.fit(Xtrain, ytrain)
        val_prob = get_prob(pipe, Xval)
        test_prob = get_prob(pipe, Xtest)

        t_f1 = select_threshold_f1(yval, val_prob, thresholds=np.linspace(0.02, 0.98, 97))
        row = classification_metrics(ytest, test_prob, t_f1)
        row['Model'] = model_name
        row['ThresholdPolicy'] = 'Validation_F1_Max'
        ablation_rows.append(row)

        for c_fn in config.COST_FN_VALUES:
            t_cost = select_threshold_cost(yval, val_prob, c_fn=c_fn, c_fp=config.COST_FP)
            crow = classification_metrics(ytest, test_prob, t_cost)
            crow = add_cost_fields(crow, n_shipments=len(ytest), c_fn=c_fn, c_fp=config.COST_FP)
            crow['Model'] = model_name
            crow['Cost_Setting'] = f'FN={c_fn}, FP={config.COST_FP}'
            crow['ThresholdPolicy'] = 'Validation_Cost_Min'
            cost_rows.append(crow)

    ablation = pd.DataFrame(ablation_rows)
    ablation = ablation[['Model', 'ThresholdPolicy', 'ROC_AUC', 'PR_AUC', 'Accuracy', 'Precision', 'Recall', 'F1', 'Brier', 'Threshold', 'TN', 'FP', 'FN', 'TP']]
    ablation.to_csv(out / 'ablation_study_results.csv', index=False)

    cost_df = pd.DataFrame(cost_rows)
    cost_df = cost_df[['Model', 'Cost_Setting', 'ThresholdPolicy', 'Total_Cost', 'Cost_per_1000_shipments', 'ROC_AUC', 'PR_AUC', 'Accuracy', 'Precision', 'Recall', 'F1', 'Threshold', 'TN', 'FP', 'FN', 'TP']]
    cost_df.to_csv(out / 'cost_sensitive_results.csv', index=False)

    save_barh(ablation, 'Model', 'F1', 'F1 on chronological test set', out / 'figures' / 'ablation_f1_comparison.png', 'Ablation Study: F1')
    save_barh(ablation, 'Model', 'Recall', 'Recall on chronological test set', out / 'figures' / 'ablation_recall_comparison.png', 'Ablation Study: Failure Capture')
    cost_fn5 = cost_df[cost_df['Cost_Setting'] == 'FN=5, FP=1']
    save_barh(cost_fn5, 'Model', 'Cost_per_1000_shipments', 'Cost per 1,000 shipments; FN=5, FP=1', out / 'figures' / 'cost_sensitive_fn5_comparison.png', 'Cost-Sensitive Evaluation', ascending=False)

    summary = {
        'rows': int(len(df)),
        'test_rows': int(len(ytest)),
        'ablation_results': json.loads(ablation.to_json(orient='records')),
        'cost_sensitive_results': json.loads(cost_df.to_json(orient='records')),
    }
    write_json(out / 'extended_experiment_summary.json', summary)

    print('\nABLATION')
    print(ablation.to_string(index=False))
    print('\nCOST SENSITIVE')
    print(cost_df.to_string(index=False))
    return ablation, cost_df


if __name__ == '__main__':
    args = parse_args()
    run_extended(args.data_dir, args.output_dir)
