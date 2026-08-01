import argparse
import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from src.smt2020_parser import extract_smt2020_zip, find_autosched_model_dir, parse_lot_report, add_route_features
from src.feedback_features import add_feedback_risk_features
from src.modeling import (
    build_lgbm_model,
    build_linear_model,
    chronological_split,
    evaluate_predictions,
    ranking_evaluation,
    select_threshold_by_cost,
    select_threshold_by_fbeta,
)

warnings.filterwarnings("ignore", category=UserWarning)


def make_dirs(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def plot_bar(df, x, y, title, out_path):
    fig = plt.figure(figsize=(8, 4.5))
    plt.bar(df[x].astype(str), df[y])
    plt.title(title)
    plt.ylabel(y)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", default="SMT2020.zip", help="Path to SMT2020.zip")
    parser.add_argument("--dataset", type=int, default=4, help="SMT2020 AutoSched dataset number: 1, 2, 3, or 4")
    parser.add_argument("--out", default="output", help="Output directory")
    parser.add_argument("--work", default="_work", help="Temporary extraction directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    make_dirs(out_dir)
    make_dirs(args.work)

    extract_dir = extract_smt2020_zip(args.zip, args.work)
    model_dir = find_autosched_model_dir(extract_dir, args.dataset)

    lots = parse_lot_report(model_dir, exclude_initial_wip=True)
    lots = add_route_features(lots, model_dir)
    lots = add_feedback_risk_features(lots)

    train, val, test = chronological_split(lots)

    categorical_cols = ["PART", "route_id", "product_family", "part_group", "lot_type", "first_area"]
    base_numeric_cols = [
        "priority_class",
        "due_slack_days",
        "start_day_index",
        "start_week",
        "start_month",
        "route_steps",
        "route_planned_proc_min",
        "route_unique_stnfam",
        "route_unique_area",
        "route_batch_steps",
        "route_cqt_steps",
        "planned_daily_part_releases",
    ]
    feedback_numeric_cols = base_numeric_cols + [
        "Persistence",
        "Intensity",
        "Spread",
        "Amplification",
        "RiskScore",
        "RiskScore_x_slack",
        "Persistence_x_Intensity",
    ]

    model_specs = [
        ("Linear Base", build_linear_model(categorical_cols, base_numeric_cols), categorical_cols + base_numeric_cols, "f1"),
        ("Linear Feedback", build_linear_model(categorical_cols, feedback_numeric_cols), categorical_cols + feedback_numeric_cols, "f1"),
        ("GB Base", build_lgbm_model(categorical_cols, base_numeric_cols), categorical_cols + base_numeric_cols, "f1"),
        ("GB Feedback F1", build_lgbm_model(categorical_cols, feedback_numeric_cols), categorical_cols + feedback_numeric_cols, "f1"),
    ]

    rows = []
    probabilities = {}
    for name, model, columns, objective in model_specs:
        model.fit(train[columns], train["tardy_lot"])
        val_prob = model.predict_proba(val[columns])[:, 1]
        test_prob = model.predict_proba(test[columns])[:, 1]
        probabilities[name] = test_prob
        threshold, _ = select_threshold_by_fbeta(val["tardy_lot"], val_prob, beta=1)
        metric = evaluate_predictions(test["tardy_lot"], test_prob, threshold, c_fn=5, c_fp=1)
        metric.update({"Model": name, "Threshold": threshold})
        rows.append(metric)

    # Cost-sensitive and F2 variants for the feedback GB probability score.
    fb_prob_val_model = build_lgbm_model(categorical_cols, feedback_numeric_cols)
    fb_prob_val_model.fit(train[categorical_cols + feedback_numeric_cols], train["tardy_lot"])
    val_fb_prob = fb_prob_val_model.predict_proba(val[categorical_cols + feedback_numeric_cols])[:, 1]
    test_fb_prob = fb_prob_val_model.predict_proba(test[categorical_cols + feedback_numeric_cols])[:, 1]
    probabilities["GB Feedback"] = test_fb_prob

    for label, threshold in [
        ("GB Feedback F2", select_threshold_by_fbeta(val["tardy_lot"], val_fb_prob, beta=2)[0]),
        ("GB Feedback CostOpt", select_threshold_by_cost(val["tardy_lot"], val_fb_prob, c_fn=5, c_fp=1)[0]),
    ]:
        metric = evaluate_predictions(test["tardy_lot"], test_fb_prob, threshold, c_fn=5, c_fp=1)
        metric.update({"Model": label, "Threshold": threshold})
        rows.append(metric)

    results = pd.DataFrame(rows)[["Model", "Threshold", "ROC_AUC", "PR_AUC", "Precision", "Recall", "F1", "FN", "FP", "Cost"]]
    results.to_csv(out_dir / "model_results.csv", index=False)

    ranking = ranking_evaluation(test["tardy_lot"], probabilities["GB Feedback"])
    ranking.to_csv(out_dir / "ranking_results.csv", index=False)

    cost_rows = []
    for label, c_fn in [("FN3", 3), ("FN5", 5), ("FN10", 10)]:
        threshold, _ = select_threshold_by_cost(val["tardy_lot"], val_fb_prob, c_fn=c_fn, c_fp=1)
        metric = evaluate_predictions(test["tardy_lot"], test_fb_prob, threshold, c_fn=c_fn, c_fp=1)
        metric.update({"Scenario": label, "C_FN": c_fn, "C_FP": 1, "Threshold": threshold, "CostPer1k": metric["Cost"] / len(test) * 1000})
        cost_rows.append(metric)
    cost_results = pd.DataFrame(cost_rows)[["Scenario", "C_FN", "C_FP", "Threshold", "Precision", "Recall", "F1", "FN", "FP", "Cost", "CostPer1k"]]
    cost_results.to_csv(out_dir / "cost_sensitive_results.csv", index=False)

    # Linear ablation to test feature-layer contribution without nonlinear interactions.
    ablation_specs = [
        ("A1 Static", base_numeric_cols),
        ("A2 + Historical", base_numeric_cols + ["Persistence"]),
        ("A3 + Intensity", base_numeric_cols + ["Persistence", "Intensity"]),
        ("A4 + Escalation", base_numeric_cols + ["Persistence", "Intensity", "Spread", "Amplification"]),
        ("A5 Full", feedback_numeric_cols),
    ]
    ab_rows = []
    for label, numeric_cols in ablation_specs:
        columns = categorical_cols + numeric_cols
        model = build_linear_model(categorical_cols, numeric_cols)
        model.fit(train[columns], train["tardy_lot"])
        val_prob = model.predict_proba(val[columns])[:, 1]
        test_prob = model.predict_proba(test[columns])[:, 1]
        threshold, _ = select_threshold_by_fbeta(val["tardy_lot"], val_prob, beta=1)
        metric = evaluate_predictions(test["tardy_lot"], test_prob, threshold, c_fn=5, c_fp=1)
        metric.update({"Layer": label, "Threshold": threshold})
        ab_rows.append(metric)
    ablation = pd.DataFrame(ab_rows)[["Layer", "Threshold", "ROC_AUC", "PR_AUC", "Precision", "Recall", "F1", "FN", "FP", "Cost"]]
    ablation.to_csv(out_dir / "ablation_results.csv", index=False)

    sample_cols = [
        "PART", "LOT", "STARTDATE", "DUEDATE", "COMPDATE", "lot_type", "route_id", "first_area", "due_slack_days",
        "cycle_time_min", "tardy_lot", "Persistence", "Intensity", "Spread", "Amplification", "RiskScore",
    ]
    lots[sample_cols].head(500).to_csv(out_dir / "smt2020_lot_features_sample.csv", index=False)

    # Dataset summary
    summary = pd.DataFrame([{
        "Dataset": f"SMT2020 dataset {args.dataset}",
        "ModelDir": str(model_dir),
        "LotsUsed": len(lots),
        "TrainLots": len(train),
        "ValidationLots": len(val),
        "TestLots": len(test),
        "OverallTardyRate": lots["tardy_lot"].mean(),
        "TestTardyRate": test["tardy_lot"].mean(),
        "StartDateMin": lots["STARTDATE"].min(),
        "StartDateMax": lots["STARTDATE"].max(),
    }])
    summary.to_csv(out_dir / "dataset_summary.csv", index=False)

    plot_bar(results, "Model", "F1", "SMT2020 Model F1 Comparison", out_dir / "figure_model_f1.png")
    plot_bar(ranking, "ReviewCapacity", "FailureCapture", "Top-Risk Lot Failure Capture", out_dir / "figure_ranking_capture.png")
    plot_bar(cost_results, "Scenario", "CostPer1k", "Cost per 1,000 Lots Under FN Cost Ratios", out_dir / "figure_cost_sensitive.png")
    plot_bar(ablation, "Layer", "F1", "Ablation: Feedback Feature Layers", out_dir / "figure_ablation_f1.png")

    print("Dataset summary:")
    print(summary.to_string(index=False))
    print("\nModel results:")
    print(results.to_string(index=False))
    print("\nRanking results:")
    print(ranking.to_string(index=False))
    print("\nCost-sensitive results:")
    print(cost_results.to_string(index=False))


if __name__ == "__main__":
    main()
