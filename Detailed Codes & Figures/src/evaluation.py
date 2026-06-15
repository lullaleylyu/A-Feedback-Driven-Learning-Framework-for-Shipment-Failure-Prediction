"""Evaluation utilities for classification, ranking, ablation, and cost-sensitive experiments."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, fbeta_score, precision_score, recall_score, roc_auc_score,
)


def classification_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        'ROC_AUC': roc_auc_score(y_true, prob),
        'PR_AUC': average_precision_score(y_true, prob),
        'Accuracy': accuracy_score(y_true, pred),
        'Precision': precision_score(y_true, pred, zero_division=0),
        'Recall': recall_score(y_true, pred, zero_division=0),
        'F1': f1_score(y_true, pred, zero_division=0),
        'F2': fbeta_score(y_true, pred, beta=2, zero_division=0),
        'Brier': brier_score_loss(y_true, np.clip(prob, 0, 1)),
        'Threshold': float(threshold),
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
        'ConfusionMatrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def select_threshold_f1(y_val, prob_val, thresholds=None) -> float:
    thresholds = thresholds if thresholds is not None else np.linspace(0.05, 0.95, 181)
    best_t, best_f = 0.5, -1
    for t in thresholds:
        f = f1_score(y_val, (prob_val >= t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def select_threshold_fbeta(y_val, prob_val, beta: float = 2.0, thresholds=None) -> float:
    thresholds = thresholds if thresholds is not None else np.linspace(0.02, 0.98, 193)
    best_t, best_score = 0.5, -1
    for t in thresholds:
        score = fbeta_score(y_val, (prob_val >= t).astype(int), beta=beta, zero_division=0)
        if score > best_score:
            best_t, best_score = float(t), score
    return best_t


def select_threshold_cost(y_val, prob_val, c_fn: int = 5, c_fp: int = 1, thresholds=None) -> float:
    thresholds = thresholds if thresholds is not None else np.linspace(0.02, 0.98, 193)
    best_t, best_cost = 0.5, float('inf')
    for t in thresholds:
        tn, fp, fn, tp = confusion_matrix(y_val, (prob_val >= t).astype(int)).ravel()
        cost = c_fn * fn + c_fp * fp
        if cost < best_cost:
            best_t, best_cost = float(t), cost
    return best_t


def add_cost_fields(row: dict, n_shipments: int, c_fn: int, c_fp: int = 1) -> dict:
    row = dict(row)
    row['Cost_FN'] = c_fn
    row['Cost_FP'] = c_fp
    row['Total_Cost'] = c_fn * row['FN'] + c_fp * row['FP']
    row['Cost_per_1000_shipments'] = 1000 * row['Total_Cost'] / n_shipments
    return row


def ranking_metrics(y_true, prob, top_rates=(0.05, 0.10, 0.20)) -> pd.DataFrame:
    """Evaluate risk-ranking value at top-k percent highest-risk shipments."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    n = len(y_true)
    total_pos = y_true.sum()
    base_rate = total_pos / n
    order = np.argsort(-prob)
    rows = []
    for rate in top_rates:
        k = max(1, int(np.ceil(rate * n)))
        selected = order[:k]
        captured = y_true[selected].sum()
        precision_at_k = captured / k
        recall_at_k = captured / total_pos if total_pos else 0
        lift = precision_at_k / base_rate if base_rate else 0
        rows.append({
            'Top_Rate': rate,
            'Top_N': k,
            'Failures_Captured': int(captured),
            'Precision_at_TopK': precision_at_k,
            'Recall_at_TopK': recall_at_k,
            'Lift_at_TopK': lift,
        })
    return pd.DataFrame(rows)
