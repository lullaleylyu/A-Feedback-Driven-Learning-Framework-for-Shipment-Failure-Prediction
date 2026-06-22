"""Aggregate one-model-per-process artifacts into final result tables and figures."""
from pathlib import Path
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import sys
import json
import shutil
import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT))

from src import config
from src.preprocessing import chronological_split_indices
from src.evaluation import (
    classification_metrics, select_threshold_fbeta, select_threshold_cost,
    add_cost_fields, ranking_metrics
)
from src.reporting import ensure_output_dirs, save_json, write_data_dictionary
from src.visualization import save_bar_chart


def read_result(output_dir: Path, name: str):
    with open(output_dir / '_model_runs' / f'{name}_result.json', 'r', encoding='utf-8') as f:
        return json.load(f)


def load_probs(output_dir: Path, name: str):
    run_dir = output_dir / '_model_runs'
    return np.load(run_dir / f'{name}_prob_val.npy'), np.load(run_dir / f'{name}_prob_test.npy')


def main(output_dir=config.DEFAULT_OUTPUT_DIR):
    output_dir = ensure_output_dirs(output_dir)
    work_dir = output_dir / '_work'
    run_dir = output_dir / '_model_runs'
    frame_pkl = work_dir / 'modeling_frame.pkl'
    if not frame_pkl.exists():
        raise FileNotFoundError(f'Missing modeling frame: {frame_pkl}. Run build_features.py first.')

    df = pd.read_pickle(frame_pkl)
    train_idx, val_idx, test_idx = chronological_split_indices(len(df), config.TRAIN_RATIO, config.VALIDATION_RATIO)
    y = df[config.TARGET_COL].astype(int)
    y_val = y.iloc[val_idx]
    y_test = y.iloc[test_idx]

    main_names = ['M1_Linear_Baseline', 'M2_Linear_Feedback', 'M3_GB_Baseline', 'M4_GB_Feedback_F1']
    main_rows = [read_result(output_dir, name) for name in main_names]

    p_val_m4, p_test_m4 = load_probs(output_dir, 'M4_GB_Feedback_F1')
    t_f2 = select_threshold_fbeta(y_val, p_val_m4, beta=2)
    row_f2 = classification_metrics(y_test, p_test_m4, t_f2)
    row_f2.update({'Model': 'M5_GB_Feedback_F2', 'Model_Type': 'hgb', 'Feature_Key': 'feedback', 'Threshold_Policy': 'f2'})
    row_f2 = add_cost_fields(row_f2, len(y_test), c_fn=5, c_fp=1)
    main_rows.append(row_f2)

    t_cost = select_threshold_cost(y_val, p_val_m4, c_fn=5, c_fp=1)
    row_cost = classification_metrics(y_test, p_test_m4, t_cost)
    row_cost.update({'Model': 'M6_GB_Feedback_CostOpt_FN5', 'Model_Type': 'hgb', 'Feature_Key': 'feedback', 'Threshold_Policy': 'cost_fn5'})
    row_cost = add_cost_fields(row_cost, len(y_test), c_fn=5, c_fp=1)
    main_rows.append(row_cost)

    results = pd.DataFrame(main_rows).sort_values(['F1', 'PR_AUC'], ascending=False)
    results.to_csv(output_dir / 'enhanced_model_results.csv', index=False)

    # Ranking metrics.
    rank_frames = []
    for row in main_rows:
        name = row['Model']
        if name in ['M5_GB_Feedback_F2', 'M6_GB_Feedback_CostOpt_FN5']:
            p_test = p_test_m4
        else:
            _, p_test = load_probs(output_dir, name)
        ranks = ranking_metrics(y_test, p_test, config.TOP_K_RATES)
        ranks.insert(0, 'Model', name)
        rank_frames.append(ranks)
    ranking_df = pd.concat(rank_frames, ignore_index=True)
    ranking_df.to_csv(output_dir / 'ranking_metrics_topk.csv', index=False)

    ablation_names = list(config.ABLATION_FEATURE_SETS.keys())
    ablation = pd.DataFrame([read_result(output_dir, name) for name in ablation_names])
    ablation.to_csv(output_dir / 'enhanced_ablation_results.csv', index=False)

    # Cost sensitivity curve based on M4 probabilities.
    cost_rows = []
    for c_fn in config.COST_FN_VALUES:
        t = select_threshold_cost(y_val, p_val_m4, c_fn=c_fn, c_fp=config.COST_FP)
        row = classification_metrics(y_test, p_test_m4, t)
        row.update({'Model': f'GB_Feedback_CostOpt_FN{c_fn}', 'Model_Type': 'hgb', 'Feature_Key': 'feedback', 'Threshold_Policy': f'cost_fn{c_fn}'})
        row = add_cost_fields(row, len(y_test), c_fn=c_fn, c_fp=config.COST_FP)
        cost_rows.append(row)
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(output_dir / 'cost_sensitivity_results.csv', index=False)

    # Feature importance by permutation impact on small sample.
    import joblib
    best_model = joblib.load(run_dir / 'M4_GB_Feedback_F1_model.joblib')
    feature_cols = config.FEEDBACK_NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
    sample = df.iloc[test_idx].sample(n=min(3000, len(test_idx)), random_state=config.RANDOM_SEED)
    X_sample = sample[feature_cols].copy()
    base_prob = best_model.predict_proba(X_sample)[:, 1]
    rng = np.random.default_rng(config.RANDOM_SEED)
    importances = []
    for col in config.FEEDBACK_NUMERIC_FEATURES:
        X_perm = X_sample.copy()
        X_perm[col] = rng.permutation(X_perm[col].values)
        perm_prob = best_model.predict_proba(X_perm)[:, 1]
        importances.append({'Feature': col, 'Permutation_Impact_MeanAbsProbChange': float(np.mean(np.abs(base_prob - perm_prob)))})
    importance_df = pd.DataFrame(importances).sort_values('Permutation_Impact_MeanAbsProbChange', ascending=False).head(40)
    importance_df.to_csv(output_dir / 'enhanced_feature_importance_top40.csv', index=False)

    # Monthly stability.
    monthly = df.iloc[test_idx][['order_dt', config.TARGET_COL]].copy()
    monthly['prob'] = p_test_m4
    monthly['month'] = monthly['order_dt'].dt.to_period('M').astype(str)
    monthly_rows = []
    t_m4 = results.loc[results['Model'].eq('M4_GB_Feedback_F1'), 'Threshold'].iloc[0]
    for month, g in monthly.groupby('month'):
        if g[config.TARGET_COL].nunique() < 2:
            continue
        row = classification_metrics(g[config.TARGET_COL], g['prob'], threshold=t_m4)
        row['month'] = month
        monthly_rows.append(row)
    pd.DataFrame(monthly_rows).to_csv(output_dir / 'enhanced_monthly_stability.csv', index=False)

    # Figures and exports.
    save_bar_chart(results, 'Model', 'F1', 'Enhanced Model F1 Comparison', 'F1', output_dir / 'figures' / 'enhanced_f1_comparison.png')
    save_bar_chart(results, 'Model', 'PR_AUC', 'Enhanced Model PR-AUC Comparison', 'PR-AUC', output_dir / 'figures' / 'enhanced_prauc_comparison.png')
    save_bar_chart(ablation, 'Model', 'FN', 'Ablation False Negative Comparison', 'False Negatives', output_dir / 'figures' / 'enhanced_ablation_fn.png')
    save_bar_chart(cost_df, 'Model', 'Cost_per_1000_shipments', 'Cost-Sensitive Evaluation', 'Cost per 1000 shipments', output_dir / 'figures' / 'enhanced_cost_sensitivity.png')
    save_bar_chart(importance_df.head(15), 'Feature', 'Permutation_Impact_MeanAbsProbChange', 'Top Feedback Feature Importance', 'Mean abs prob change', output_dir / 'figures' / 'enhanced_feature_importance.png', rotation=60)

    keep_cols = ['order_dt', config.TARGET_COL] + config.FEEDBACK_NUMERIC_FEATURES
    df[keep_cols].sample(n=min(5000, len(df)), random_state=config.RANDOM_SEED).to_csv(output_dir / 'enhanced_modeling_feature_sample_5000.csv', index=False)
    write_data_dictionary(output_dir / 'data_dictionary.csv')
    shutil.copy(run_dir / 'M4_GB_Feedback_F1_model.joblib', output_dir / 'best_enhanced_gb_feedback_model.joblib')

    # Build summary.
    build_summary = {}
    if (work_dir / 'build_summary.json').exists():
        with open(work_dir / 'build_summary.json', 'r', encoding='utf-8') as f:
            build_summary = json.load(f)
    summary = {
        'n_rows': int(build_summary.get('n_rows', len(df))),
        'train_rows': int(len(train_idx)),
        'validation_rows': int(len(val_idx)),
        'test_rows': int(len(test_idx)),
        'target_rate_all': float(build_summary.get('target_rate_all', y.mean())),
        'best_by_f1': results.iloc[0].to_dict(),
        'best_cost_fn5': cost_df.loc[cost_df['Threshold_Policy'].eq('cost_fn5')].iloc[0].to_dict(),
        'lowest_cost_scenario': cost_df.sort_values('Total_Cost').iloc[0].to_dict(),
        'raw_data_note': 'Raw DataCo and access-log files are not included in this zip because of file size. Place them in /mnt/data or provide a data directory containing the expected filenames.'
    }
    save_json(summary, output_dir / 'enhanced_experiment_summary.json')
    shutil.copy(__file__, output_dir / 'aggregate_results_copy.py')

    # Remove large temporary full modeling frame before packaging.
    try:
        frame_pkl.unlink()
    except FileNotFoundError:
        pass

    print('\nMain enhanced results:')
    print(results[['Model', 'Threshold_Policy', 'ROC_AUC', 'PR_AUC', 'Precision', 'Recall', 'F1', 'FN', 'FP', 'Total_Cost']].to_string(index=False))
    print(f'\nOutputs written to: {output_dir}')


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else config.DEFAULT_OUTPUT_DIR)
