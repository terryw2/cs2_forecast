# Final Test Plan (fixed before looking at the test split)

Written 2026-11-22, after tuning with rolling CV (`src/tune.py`, `src/cv_compare.py`).
The test split (11 events ending after 2026-06-30, 314 matches) has not been used.

## Procedure

1. Refit every model on **all matches from events ending on or before 2026-06-30**
   (train + validation), with the configuration in `results/final_configs.json`.
2. Predict the 314 test matches once. No changes to models or features afterwards.
3. Report accuracy, Brier score, log loss, calibration plot, and the tests below.

## Models evaluated on test

| Model | Configuration (chosen by pooled CV log loss) |
|---|---|
| Higher HLTV rank | rule |
| Rank logistic | logistic regression on log rank ratio |
| Elo (tuned) | per-map updates, K = 12, rank-based start (c = 50), margin of victory |
| LR, no momentum | C = 0.01, static + context features |
| LR, with momentum | C = 0.01, + momentum features (14/60-day windows) |
| RF, no momentum | depth 4, min leaf 50, sqrt features, trained on matches with >= 5 prior games |
| RF, with momentum | depth 4, min leaf 50, 50% features, 30/90-day windows, >= 5 prior games |

Gradient boosting was dropped: it was the worst learned model in CV (log loss 0.625).

## Primary hypotheses (paired tests on the 314 test matches)

| # | Question | Comparison | Test |
|---|---|---|---|
| H1 | Does ML beat the ranking? | LR, no momentum vs Rank logistic | paired bootstrap on Brier; McNemar on accuracy |
| H2 | Does momentum add value? | LR, with momentum vs LR, no momentum (and the same for RF) | same |
| H3 | Does ML beat a match-by-match rating? | LR, no momentum vs Elo (tuned) | same |

Significance level 0.05. Because several comparisons are made, results with p between
0.01 and 0.05 are reported as weak evidence (Bonferroni over 4 primary tests: 0.0125).

## Evidence before test (rolling CV, 871 matches, 2025 Q3 – 2026 Q2)

- H1: LR (no momentum) Brier 0.2151 vs 0.2192 for rank logistic, p = 0.04; accuracy +2.1 pts, p = 0.07
- H2: momentum raises accuracy (+1.4 pts LR, p = 0.13) but not Brier (+0.001, p = 0.37): not significant
- H3: LR vs tuned Elo: no difference (Brier diff 0.0003, p = 0.86)
