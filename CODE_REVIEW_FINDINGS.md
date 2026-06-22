# Code Review Findings and Fixes

This pass reviewed every source and documentation file in the repository, with emphasis on the Python experiment pipeline under `Detailed Codes & Figures/`.

## Files Reviewed

- `Detailed Codes & Figures/build_features.py`
- `Detailed Codes & Figures/train_single_model.py`
- `Detailed Codes & Figures/aggregate_results.py`
- `Detailed Codes & Figures/run_enhanced_experiment.py`
- `Detailed Codes & Figures/run_all.sh`
- `Detailed Codes & Figures/src/config.py`
- `Detailed Codes & Figures/src/data_loader.py`
- `Detailed Codes & Figures/src/preprocessing.py`
- `Detailed Codes & Figures/src/feedback_features.py`
- `Detailed Codes & Figures/src/models.py`
- `Detailed Codes & Figures/src/evaluation.py`
- `Detailed Codes & Figures/src/visualization.py`
- `Detailed Codes & Figures/src/reporting.py`
- Top-level and package READMEs, JSON/CSV output summaries, and manuscript/audit notes.

## P1: Cold-start feedback priors used the full-sample target mean

- Location: `Detailed Codes & Figures/src/feedback_features.py`, prior fill logic for historical, rolling, EWMA, and spread-comparison feedback features.
- Concern: When a group had no prior observations, the code initialized missing prior values with `out['shipment_failure'].mean()`, which uses the full dataset, including future test labels. This is a conceptually real leakage path even if the practical effect may be small.
- Fix: Added `DEFAULT_PRIOR_RATE = 0.5` and `_prior_series(...)`, then replaced full-sample mean initialization and full-sample spread thresholds with row-wise priors plus a fixed cold-start prior. Future reruns will no longer use future labels for cold-start feedback values.
- Residual action: Raw data are not included in this repository, so the existing packaged metrics were not regenerated after this code repair. Before journal submission, rerun `run_all.sh` with the raw files and refresh the manuscript numbers if they change.

## P1: Reported outputs are historical artifacts after source-code repair

- Location: `Detailed Codes & Figures/outputs/*.csv`, `Detailed Codes & Figures/outputs/*.json`, and manuscript metric tables.
- Concern: The packaged outputs were generated before the cold-start-prior leakage guard above. They remain useful as the currently supplied run artifacts but should not be treated as regenerated under the corrected code.
- Fix: Added this finding explicitly. The source is safer for the next rerun; metrics should be refreshed from raw data before final submission.

## P2: Access-log features are static global proxies

- Location: `Detailed Codes & Figures/src/preprocessing.py`, `add_access_log_attention`.
- Concern: Product/category access counts are aggregated over the full tokenized access-log file. Because no aligned event timestamp is used, these are static catalog-level attention proxies rather than leakage-controlled temporal behavior features.
- Fix: Added an explicit docstring warning. The manuscript was already revised to avoid causal or manager-behavior claims based on these features.

## P2: Run scripts were less configurable than the README implied

- Location: `Detailed Codes & Figures/build_features.py`, `run_all.sh`, and `run_enhanced_experiment.py`.
- Concern: The README said users could provide another data directory, but `build_features.py` had no CLI and `run_all.sh` always used the default config path.
- Fix: Added `--data-dir` and `--output-dir` to `build_features.py`; updated `run_all.sh` to accept positional arguments or `DATA_DIR`/`OUTPUT_DIR`; updated `run_enhanced_experiment.py` to pass through arguments.

## P2: Cost-summary JSON mislabeled FN3 as FN5

- Location: `Detailed Codes & Figures/aggregate_results.py`, `outputs/aggregate_results_copy.py`, and `outputs/enhanced_experiment_summary.json`.
- Concern: `best_cost_fn5` previously selected the globally lowest-cost row, which was FN3, not FN5.
- Fix: `best_cost_fn5` now selects the FN5 row, and `lowest_cost_scenario` separately records the overall lowest-cost assumption.

## P3: Missing ignore rules for generated Python/render artifacts

- Location: repository root.
- Concern: Syntax checks and DOCX rendering generated local bytecode/render folders that appeared as untracked files.
- Fix: Added `.gitignore` entries for Python caches, pytest cache, and DOCX render output.

## Remaining Code Risks

- `Order Status` remains in `CATEGORICAL_FEATURES` and in `fb_orderstatus_late_rate`. It is not the same as `Delivery Status`, but production use still requires timestamp verification. A strong robustness rerun should exclude status fields and compare results.
- The HistGradientBoosting pipeline ordinal-encodes categorical features. This is reproducible, but it imposes an artificial ordering unless the installed scikit-learn version supports categorical handling configured explicitly. A robustness rerun with one-hot encoded tree models or native categorical configuration would strengthen the paper.
- The repository does not include raw DataCo/access-log files, so full end-to-end reproduction could not be executed in this pass.
