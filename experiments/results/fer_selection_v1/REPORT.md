# FER — Model selection on development data

- **Motivation/Background**: Diagnose class collapse and compare traditional pipelines.
- **Purpose**: Select using validation, without tuning on test.
- **Overview Pipeline**: Deduplicate train → frozen split → 10 fits → selection → optional refit.
- **Detailed Plan**: See protocol.json, per-fit predictions and checkpoints.
- **References**: [Protocol](protocol.json), [metrics](metrics.csv), [summary](summary.json).
- **Created**: 2026-11-25T18:33:40.061402+00:00
- **Last Updated**: 2026-11-25T19:39:10.366821+00:00

> **5W1H**: What: Accuracy/Macro F1 on 2000 validation images; Why: compare candidates; When: 2026-11-25T19:39:10.366821+00:00; Where: this run, CPU; Who: FER project; How: 8000 train, seed 42, fixed stratified split, exact duplicate/conflicting-label removal before splitting. No test used.

| Variant | Accuracy | Macro F1 | Fit seconds |
|---|---:|---:|---:|
| lbp_C1 | 45.3500% | 42.3847% | 282.33 |
| lbp_C10 | 47.6500% | 44.0060% | 339.59 |
| lbp_C100 | 47.6000% | 43.9048% | 338.49 |
| lbp_gamma05_C1 | 44.8000% | 41.5865% | 279.32 |
| lbp_gamma05_C10 | 47.4000% | 43.8162% | 340.32 |
| lbp_gamma05_C100 | 47.3000% | 43.7496% | 340.84 |
| lbp_raw_C1 | 46.3500% | 43.7650% | 291.80 |
| lbp_raw_C10 | 47.0500% | 43.5564% | 345.45 |
| lbp_raw_C100 | 46.9000% | 43.4857% | 352.86 |
| hog_C10 | 49.9500% | 45.9714% | 153.60 |

Selection: **No qualifying improvement; keep existing model**.

Each result checkpoint includes per-class F1, confusion matrix (EMOTIONS order), predicted-label counts and heuristic illumination tiers. These tiers are not physical lighting labels.

One development split, no significance claim, no verified subject separation. Do not compare these validation scores directly to earlier full-test scores. FER2013 test has already been inspected; a later test run is not a new untouched holdout. No claim about accuracy on internet images or webcams. Original models/results are preserved.

Feature caches are versioned and checksummed. Completed fits resume; an interrupted SVC.fit must restart. Optional --refit saves candidate_full_train.joblib and refit.json, never models/fer.joblib.
