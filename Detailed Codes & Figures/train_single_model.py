"""Train exactly one model in a fresh Python process.

This avoids repeated-fit instability in some OpenMP / sklearn environments and makes
experiments easier to reproduce one model at a time.
"""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import json
import sys
import numpy as np
import pandas as pd
import joblib

PACKAGE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT))

from src import config
from src.preprocessing import chronological_split_indices
from src.models import make_sgd_pipeline, make_hgb_pipeline, get_prob
from src.evaluation import classification_metrics, select_threshold_f1, select_threshold_fbeta, select_threshold_cost, add_cost_fields


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--frame-pkl', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--model-type', choices=['linear', 'hgb'], required=True)
    p.add_argument('--feature-key', required=True)
    p.add_argument('--threshold-policy', default='f1', choices=['f1', 'f2', 'cost_fn5', 'default'])
    p.add_argument('--save-model', action='store_true')
    return p.parse_args()


def get_feature_list(key: str):
    if key == 'base':
        return config.BASE_NUMERIC_FEATURES
    if key == 'feedback':
        return config.FEEDBACK_NUMERIC_FEATURES
    if key in config.ABLATION_FEATURE_SETS:
        return config.ABLATION_FEATURE_SETS[key]
    raise ValueError(f'Unknown feature key: {key}')


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(args.frame_pkl)
    df = df.replace([np.inf, -np.inf], np.nan)
    train_idx, val_idx, test_idx = chronological_split_indices(len(df), config.TRAIN_RATIO, config.VALIDATION_RATIO)
    y = df[config.TARGET_COL].astype(int)
    y_train, y_val, y_test = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]
    numeric_features = get_feature_list(args.feature_key)
    feature_cols = numeric_features + config.CATEGORICAL_FEATURES
    X_train = df.iloc[train_idx][feature_cols]
    X_val = df.iloc[val_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]

    if args.model_type == 'linear':
        model = make_sgd_pipeline(numeric_features)
    else:
        model = make_hgb_pipeline(numeric_features)

    model.fit(X_train, y_train)
    p_val = get_prob(model, X_val)
    p_test = get_prob(model, X_test)

    if args.threshold_policy == 'f1':
        threshold = select_threshold_f1(y_val, p_val)
    elif args.threshold_policy == 'f2':
        threshold = select_threshold_fbeta(y_val, p_val, beta=2)
    elif args.threshold_policy == 'cost_fn5':
        threshold = select_threshold_cost(y_val, p_val, c_fn=5, c_fp=1)
    else:
        threshold = 0.5

    row = classification_metrics(y_test, p_test, threshold)
    row['Model'] = args.name
    row['Model_Type'] = args.model_type
    row['Feature_Key'] = args.feature_key
    row['Threshold_Policy'] = args.threshold_policy
    row = add_cost_fields(row, n_shipments=len(y_test), c_fn=5, c_fp=1)

    # Save compact artifacts for parent aggregation.
    with open(out_dir / f'{args.name}_result.json', 'w', encoding='utf-8') as f:
        json.dump(row, f, indent=2)
    np.save(out_dir / f'{args.name}_prob_val.npy', p_val)
    np.save(out_dir / f'{args.name}_prob_test.npy', p_test)
    if args.save_model:
        joblib.dump(model, out_dir / f'{args.name}_model.joblib')
    print(json.dumps({k: row[k] for k in ['Model', 'ROC_AUC', 'PR_AUC', 'Precision', 'Recall', 'F1', 'FN', 'FP', 'Total_Cost']}, indent=2))


if __name__ == '__main__':
    main()
