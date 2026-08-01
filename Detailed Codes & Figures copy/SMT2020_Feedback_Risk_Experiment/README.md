# SMT2020 / PySCFabSim Feedback-Risk Accumulation Experiment

This package connects the manuscript's feedback-driven risk accumulation logic to SMT2020 semiconductor fab data. It reads the SMT2020 AutoSched package, extracts lot-level simulation outcomes from `lot.rep`, constructs leakage-controlled historical memory features, and evaluates lot tardiness / due-date miss prediction.

## Main idea

The DataCo manuscript predicts shipment failure. This SMT2020 extension predicts fab lot tardiness:

- Unit: shipment/order record -> fab lot record
- Target: late delivery risk -> due-date miss / lot tardiness
- Context channels: region/mode/category -> part, route, lot type, priority, first route area
- Feedback memory: historical late rate -> historical tardy rate
- Rolling windows: 7/14/30-day late-risk memory -> 7/14/30-day tardy-risk memory
- Same formulas: Persistence, Intensity, Spread, Amplification, RiskScore

## Required input

Place `SMT2020.zip` in the package root or pass its path with `--zip`.

The uploaded SMT2020 file used for this run contains AutoSched reports and General Data files. The default experiment uses dataset 4 (`LVHM_E_Model`) because it provides a large low-mix/high-volume semiconductor fab scenario with engineering lots and lot-level due-date outcomes.

## Run

```bash
pip install -r requirements.txt
python run_experiment.py --zip SMT2020.zip --dataset 4 --out output
```

## Outputs

- `model_results.csv`: model comparison table
- `ranking_results.csv`: top-risk lot prioritization table
- `cost_sensitive_results.csv`: false-negative cost threshold results
- `ablation_results.csv`: feature-layer ablation results
- `smt2020_lot_features_sample.csv`: first 500 engineered lot records for inspection
- PNG figures for model F1, ranking capture, cost sensitivity, and ablation

## Important interpretation note

This is a supplementary semiconductor-specific simulation extension, not a replacement for the DataCo shipment-level experiment. It uses SMT2020 AutoSched simulation outputs rather than a real company fab database. Results should be interpreted as proxy evidence that the same feedback-risk accumulation pipeline can be instantiated at fab-lot level.
