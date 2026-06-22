# Journal Reviewer Audit and Fix Summary

This note records the skeptical review pass applied on branch `codex/journal-rubric-review-niw`. Because no separate rubric text was included in the request, I used a strict empirical supply-chain journal rubric: contribution framing, data provenance, leakage control, feature validity, model comparison, metric interpretation, cost assumptions, robustness, reproducibility, references, and NIW-style evidence claims.

## 1. Contribution and Scope

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, Abstract.
- Concern: The original abstract said the model "substantially improves" prediction and is a "practical machine learning approach" for early warning. That was too strong for an offline proxy-data experiment.
- Fix: Reframed the contribution as improved F1/ranking-oriented performance in the chronological test split, with direct semiconductor validation, calibrated costs, and real-time deployment identified as future work.

## 2. Semiconductor Evidence Boundary

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, Abstract, Introduction paragraphs 4-5, and Limitations.
- Concern: The manuscript is part of an NIW evidence portfolio, but the empirical data are not semiconductor-specific. A reviewer could read some language as implying semiconductor validation.
- Fix: Preserved the semiconductor-inspired motivation while making the empirical boundary explicit: DataCo is a general fulfillment proxy simulation environment, not direct semiconductor manufacturing or semiconductor logistics evidence.

## 3. Adaptive Feedback Loop

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, Section 2, paragraphs beginning "This study proposes..." and "The bottom part of the framework..."
- Concern: The framework language implied a deployed online adaptive system that updates thresholds, parameters, features, and drift behavior. The experiment actually uses offline shifted historical, rolling-window, and EWMA features.
- Fix: Rewrote the relevant passages to describe the online loop as a future deployable system and the present implementation as an offline shifted-memory approximation.

## 4. Data Provenance and Access-Log Interpretation

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, Section 3, paragraph beginning "The empirical experiment uses..."
- Concern: The tokenized access logs were described as behavioral signals that may reflect operational information demand. That can sound causal or manager-specific without evidence.
- Fix: Reworded access logs as supplementary product/category attention proxies only, with no causal interpretation.

## 5. Leakage Control

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, Section 3, paragraph beginning "Data leakage control is..."
- Concern: The manuscript excluded direct outcome variables but did not discuss the timestamp risk around status fields. Code also uses shifted delay-gap features derived from real shipping duration for prior records, which is acceptable only if framed carefully.
- Fix: Clarified that same-record real shipping duration is excluded, real duration is used only for shifted historical features, and any deployment would need to verify that status features are timestamped before prediction time or exclude them.

## 6. Equation-to-Code Consistency

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, Section 3 equation table and paragraph beginning "The weights in the risk score..."
- Concern: The manuscript's RiskScore equation did not match the implemented code. The paper listed weights `0.40/0.25/0.20/0.15` and omitted EWMA, while `Detailed Codes & Figures/src/feedback_features.py` uses `0.35/0.20/0.20/0.15/0.10` with an EWMA component.
- Fix: Updated the DOCX equation table and explanatory text to match the implemented experiment.

## 7. Model Claim Strength

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, Section 4, paragraphs beginning "The comparison between the gradient boosting baseline..." and "Overall, the main model results..."
- Concern: The original text could be read as stronger than the evidence, especially around mechanisms and operational effectiveness.
- Fix: Reframed the results as empirical association in one chronological split, not causal proof of individual mechanisms.

## 8. Cost-Sensitive Claims

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, Section 4 threshold paragraph and Section 6 conclusion.
- Concern: The paper correctly disclosed assumed cost ratios, but some language still sounded deployment-ready.
- Fix: Added scenario-analysis language and clarified that organization-specific cost calibration and human review are still required.

## 9. Ranking Metrics

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, Section 5, paragraph beginning "Ranking evaluation further supports..."
- Concern: Precision@top20% = 0.9836 is impressive, but the base failure rate is high at 54.83%. A reviewer may object if this is presented without recall/lift context.
- Fix: Added a caution that precision@top-k should be interpreted with recall@top-k and lift, not as a universal future-alert correctness rate.

## 10. Reporting Script and Summary JSON

- Location: `Detailed Codes & Figures/aggregate_results.py`, `Detailed Codes & Figures/outputs/aggregate_results_copy.py`, and `Detailed Codes & Figures/outputs/enhanced_experiment_summary.json`.
- Concern: The JSON field `best_cost_fn5` actually stored the lowest-cost row from the cost-sensitivity table, which is FN3, not FN5. The manuscript's FN5 numbers were correct, but the machine-readable summary was mislabeled.
- Fix: Updated the script and copied script so `best_cost_fn5` selects the `cost_fn5` row. Added `lowest_cost_scenario` for the overall lowest-cost scenario. Updated the existing JSON accordingly.

## 11. README Consistency

- Location: `README.md` and `Detailed Codes & Figures/README.md`.
- Concern: The top-level README still described older script names and output filenames, and it contained contradictory interpretation language from an earlier model version.
- Fix: Updated the package structure, run instructions, output filenames, ablation labels, and interpretation caveats to match the enhanced experiment.

## 12. Reference Check

- Location: `8page_Feedback_Risk_Accumulation_Manuscript.docx`, References.
- Concern: Recent references are a common journal-review vulnerability. I spot-checked the high-risk 2025 and dataset citations.
- Fix: No manuscript citation deletions were made. The checked references were findable: DataCo Mendeley dataset, Baryannis et al. 2019, Sultana et al. 2025, Ülkü Küp et al. SSRN preprint, Wyrembek et al. 2025, Xiong et al. 2025, Pan et al. 2025, and Roman et al. 2025. Authors may still want to adapt citation style and include DOIs depending on journal requirements.

## Residual Reviewer Risks

- Raw input data are not included in the repository, so I did not rerun the full experiment from raw files.
- A follow-up code review found and fixed a cold-start prior issue in which missing historical/rolling feedback priors used the full-sample target mean. The packaged outputs were not regenerated because raw data are unavailable in the repository, so rerun the corrected pipeline before journal submission and refresh manuscript numbers if needed.
- `Order Status` remains in the configured categorical feature list. The manuscript now discloses that production use requires timestamp verification or exclusion, but the strongest future robustness test would rerun the model without status fields.
- Cost-sensitive results remain scenario-based because no actual expediting, SLA, customer-loss, or review-capacity costs are available.
- The paper remains an offline proxy-data validation, not direct semiconductor field validation.
