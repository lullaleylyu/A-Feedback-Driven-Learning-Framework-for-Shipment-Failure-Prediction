import math
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier


def chronological_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    df = df.sort_values(["STARTDATE", "LOT"]).reset_index(drop=True)
    n = len(df)
    train_end = int(train_frac * n)
    val_end = int((train_frac + val_frac) * n)
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def build_linear_model(categorical_cols, numeric_cols):
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical_cols),
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler(with_mean=False))]), numeric_cols),
    ])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def build_lgbm_model(categorical_cols, numeric_cols):
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical_cols),
        ("num", SimpleImputer(strategy="median"), numeric_cols),
    ])
    clf = LGBMClassifier(
        n_estimators=80,
        learning_rate=0.08,
        num_leaves=15,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
        n_jobs=2,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def select_threshold_by_fbeta(y_true, y_prob, beta=1.0):
    best_threshold, best_score = 0.5, -1
    beta2 = beta ** 2
    for threshold in np.linspace(0.01, 0.99, 99):
        y_pred = (y_prob >= threshold).astype(int)
        precision, recall, _, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        score = (1 + beta2) * precision * recall / (beta2 * precision + recall + 1e-12) if precision + recall > 0 else 0
        if score > best_score:
            best_threshold, best_score = threshold, score
    return best_threshold, best_score


def select_threshold_by_cost(y_true, y_prob, c_fn=5, c_fp=1):
    best_threshold, best_cost = 0.5, np.inf
    for threshold in np.linspace(0.01, 0.99, 99):
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost = c_fn * fn + c_fp * fp
        if cost < best_cost:
            best_threshold, best_cost = threshold, cost
    return best_threshold, best_cost


def evaluate_predictions(y_true, y_prob, threshold, c_fn=5, c_fp=1):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "FN": int(fn),
        "FP": int(fp),
        "Cost": int(c_fn * fn + c_fp * fp),
    }


def ranking_evaluation(y_true, y_prob, capacities=(0.05, 0.10, 0.20, 0.30)):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    order = np.argsort(-y_prob)
    total_failures = y_true.sum()
    base_rate = y_true.mean()
    rows = []
    for cap in capacities:
        k = int(math.ceil(cap * len(y_true)))
        idx = order[:k]
        captured = y_true[idx].sum()
        precision = captured / k if k else np.nan
        rows.append({
            "ReviewCapacity": cap,
            "FailureCapture": captured / total_failures if total_failures else np.nan,
            "Precision": precision,
            "Lift": precision / base_rate if base_rate else np.nan,
        })
    return pd.DataFrame(rows)
