# Revised Outcome-Availability-Safe IEOM Code Package

This package implements the August 2026 focused revision. It addresses:

1. **Outcome-availability-safe feedback memory**
   - DataCo: outcome-based memory uses only records with `ship_dt < focal order_dt`.
   - SMT2020: outcome-based memory uses only completed lots with `COMPDATE < focal STARTDATE`.
2. **Entity-safe DataCo split**
   - All rows sharing one `Order Id` remain in the same train/validation/test partition.
3. **Matched decision policies**
   - F1/F2/FN5 thresholds are selected on validation and evaluated once on held-out test.
   - Ranking compares models at matched 5%, 10%, 20%, and 30% review capacities.
4. **Two-study design**
   - Study 1: DataCo fulfillment evaluation.
   - Study 2: SMT2020 cross-context semiconductor fab-lot simulation.

## How to rerun

```bash
pip install -r requirements.txt
python run_all.py \
  --dataco-csv /path/to/DataCoSupplyChainDataset.csv \
  --smt-model-dir /path/to/SMT_2020/AutoSched/dataset\ 4/LVHM_E_Model \
  --out outputs
```

The supplied `outputs/` folder contains the regenerated result CSVs and figures used in the highlighted manuscript.
