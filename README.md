# CS2 Forecast

CS 441 (Fall 2026) final project. Predicts the outcome of professional Counter-Strike 2 matches
from data I collected from HLTV, and uses the match model to forecast tournaments.

- **Core task:** pre-match probability that team A beats team B (binary classification, scored by accuracy and Brier score).
- **Extensions:** title odds for knockout brackets; Swiss-stage forecasts and Pick'em picks for a Major.
- The annual HLTV Top 20 task from the proposal was dropped (20 positives per year is too noisy; see the report).

## Results (held-out test set: 314 matches, Jul–Nov 2026)

| Model | Accuracy | Brier |
|---|---|---|
| Higher HLTV rank | 64.3% | – |
| Rank logistic | 64.6% | 0.2278 |
| Elo (tuned) | 64.0% | 0.2205 |
| **LR, no momentum (final)** | 63.4% | **0.2199** |
| LR, with momentum | 63.4% | 0.2202 |
| RF, no momentum | 63.7% | 0.2194 |
| RF, with momentum | 64.3% | 0.2211 |

- LR vs rank logistic: Brier better (p = 0.028), not significant after Bonferroni (0.0125). Momentum features did not help.
- Ablation (rolling CV, n = 871): Elo and player rating are the features that matter; removing either hurts significantly (p < 0.05).
- Championship odds (11 test brackets): multiclass Brier LR 0.651 vs rank 0.689 vs uniform 0.787.
- Live check, PGL Major Singapore Stage 2 (forecast frozen before the event, 33 matches): LR Brier 0.226 vs rank 0.238 vs Elo 0.242; Pick'em 4/10 vs 2/10 for rank-only picks.

## Layout

```
src/               collection, cleaning, features, models, evaluation, applications
data/processed/    collected and cleaned tables (data/raw/ HTML cache is not uploaded)
results/           tables, tuning logs, test results, figures/
notebooks/demo.ipynb   demo: match prediction, bracket odds, test results
web/index.html     offline web page that runs the final model in the browser
```

## Using the model

```
py -m pip install -r requirements.txt
py src/predict.py --list
py src/predict.py Vitality FURIA --format bo5
py src/predict.py --bracket "Vitality,Aurora,MOUZ,FUT,FURIA,Natus Vincere,Spirit,Falcons" --formats bo3,bo3,bo5
```

Or open `web/index.html` in a browser (no install needed).

## Reproducing the results

```
py src/events.py 2025                     # event archive
py src/collect.py data/processed/events_selected_2025.csv 2025
py src/collect.py data/processed/events_selected_2026.csv 2026
py src/clean.py                           # merge, clean, split
py src/baselines.py                       # rank and Elo baselines
py src/features.py                        # features
py src/check_features.py                  # leakage test
py src/models.py                          # first model comparison on validation
py src/tune.py                            # rolling CV tuning -> results/final_configs.json
py src/cv_compare.py                      # CV comparison and significance
py src/final_test.py                      # one-time held-out test (plan: results/TEST_PLAN.md)
py src/ablation.py                        # feature ablation
py src/error_analysis.py                  # error analysis on the test set
py src/learning_curve.py                  # learning curve and power analysis
py src/simulate.py                        # championship extension
py src/major_effect.py FaZe               # "big-stage team" analysis
py src/bigstage.py                        # big-stage feature CV experiment
py src/clean.py --tags 2025 2026 live --out clean_live
py src/swiss.py /events/9304/pgl-major-singapore-2026-stage-2 --round1 "FUT vs FlyQuest; ..."
py src/live_eval.py                       # score the Stage 2 forecast against real results
py src/overview_figure.py                 # summary Brier figure for the report
```

Collection uses public HLTV pages with rate-limited, cached requests; see `DATA.md` for sources,
cleaning steps, splits and feature definitions.
