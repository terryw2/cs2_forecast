# CS 441 Final Project: CS2 Forecast — Predicting Professional Counter-Strike 2 Matches

| Group Member Names | NetIDs |
|---|---|
| Terry Wang | `<your NetID>` |

---

## Problem Description

**Motivation.**
Professional Counter-Strike 2 (CS2) has dozens of tier-1 tournaments a year, and fans, analysts and fantasy/Pick'em players constantly ask "who will win this match?". The usual answer is the HLTV world ranking, which is updated only weekly and ignores map-level results, player form and roster changes. This project builds a model that gives a calibrated pre-match win probability for any two teams, and uses it to forecast whole tournaments (knockout brackets and Major Swiss stages).

**Use case.**
The intended users are viewers, content creators and analysts who preview upcoming matches, and players of the official Major Pick'em challenge who must choose which teams go 3-0, advance or go 0-3. A user picks two teams and a format (BO1/BO3/BO5) in a web page or command line tool and gets a win probability together with the Elo-only and rank-only estimates and a side-by-side team comparison; for a bracket or Swiss stage they get each team's title or advancement probability. The benefit is an honest, calibrated probability ("60% means this side wins about 6 in 10 times") instead of a single ranking number.

**Formalize the machine learning problem.**
Raw inputs are the historical records of both teams before the match: every earlier match result, per-map round scores, per-player statistics (Rating 3.0, K/D, ADR, KAST), weekly HLTV ranks, and the five announced players. These are turned into 16 numeric features (team A minus team B), and the model predicts P(team A wins the match) — a binary classification problem with probabilistic output, evaluated by accuracy, Brier score and log loss. Tournament forecasts are derived from the pairwise probabilities by exact recursion (brackets) or Monte Carlo simulation (Swiss stage).

*Example input/output:* Vitality vs FURIA, BO3, data up to 2026-11-15 → features include HLTV rank #3 vs #2, Elo 1745 vs 1699, lineup rating 1.178 vs 1.118 → **LR: Vitality 56.5%** (Elo only 59.8%, rank only 41.3%).

---

## ML Approach

**Approach design.**

*Baseline 1 — Higher HLTV rank wins.* (1) A rule with one input, the HLTV rank snapshot from the week before the match. (2) It is what most fans use, so any model must beat it to be useful. (3)–(4) No training or hyperparameters; it gives hard 0/1 predictions, so only accuracy is reported.

*Baseline 2 — Rank logistic regression.* (1) Logistic regression on one feature, log(rank B / rank A). (2) It turns the ranking into a calibrated probability, so the ML models can be compared on Brier score and log loss, not just accuracy. (3) Fit by maximum likelihood on the training matches. (4) No hyperparameters.

*Baseline 3 — Elo rating.* (1) A team rating updated after every map, with the series win probability computed from the per-map probability (P(win 2 of 3 maps) for BO3, etc.). (2) Elo is the standard rating system for head-to-head games and reacts to results immediately, unlike a weekly ranking; the TA also suggested it as a reference. (3) Ratings are updated sequentially through time, so each match is predicted only from earlier results. (4) Tuned: K ∈ {8, 12, 16, 24} (map mode) or {16–40} (match mode), per-map vs per-match updates, rank-based starting rating c ∈ {0, 50, 100, 150, 200}, and margin-of-victory scaling on/off (60 settings). Best: per-map, K = 12, c = 50, margin of victory on.

*Proposed 1 — Logistic regression (LR) on engineered features (final model).* (1) Features (all A − B): HLTV rank, Elo, match and map win rates, mean career rating and experience of the five current players, number of new players, and format indicators; optionally 7 "momentum" features (last-30-day rating and win rate, their trends vs the previous 60 days, form relative to Elo expectation, Elo and rank change). (2) The signals are roughly additive and the data is small (~1,300 training matches), so a strongly regularized linear model is a good fit and gives calibrated probabilities. (3) Trained with symmetric augmentation (see below) and L2 penalty, with standardized features. (4) C ∈ {0.003 … 1}, momentum window (14/60, 30/90, 60/120 days), with/without momentum, minimum team history (0 or 5 prior matches). Chosen: C = 0.01, no momentum.

*Proposed 2 — Random forest (RF), and gradient boosting.* (1) Same features. (2) Tree ensembles can capture interactions (e.g., rank matters less for new rosters) that LR cannot. (3) Same symmetric training. (4) RF: depth {4, 6, None}, min leaf {20, 50}, max features {sqrt, 0.5}; gradient boosting: learning rate, depth, iterations, L2 (16 settings). Gradient boosting was the weakest model in CV and was dropped before testing.

All hyperparameters were chosen by pooled log loss over a 4-fold rolling-origin time-series CV (272 model settings + 60 Elo settings), never using the test set.

**Approach innovation.**
- *Symmetric training and prediction.* Team order on HLTV is not random (the higher seed is listed first and wins 54%). I randomize the order, and also train on every match twice (teams swapped, difference features negated, label flipped) and average predictions over both orders. This guarantees P(A beats B) = 1 − P(B beats A) and removes any "listed first" bias.
- *Elo designed for CS2.* Per-map updates (a 2-1 series is three pieces of evidence, not one), round-margin scaling (13-2 moves ratings more than 13-11), a starting rating derived from the team's HLTV rank (new teams don't all start at 1500), and an exact conversion from map to BO1/BO3/BO5 series probability. Tuning these improved Elo's CV log loss from 0.631 to 0.620.
- *Lineup-based player features.* Player ratings are averaged over the five players actually announced for the match, so a roster change immediately changes the team's features; small samples are shrunk toward neutral values (4 pseudo-games for win rates, 5 pseudo-matches for ratings), so there are no missing values even for new teams.
- *Applications built on the model.* Exact title probabilities for knockout brackets (recursion over the bracket), and a Swiss-stage simulator (Buchholz pairing, BO1/BO3 rules) with Pick'em picks chosen by solving an assignment problem that maximizes the expected number of correct picks. An offline web page re-implements the model in JavaScript and checks itself against Python on load (max difference 2e-16).

---

## Data

**Data design.**
*Sources.* All data was collected by me from public HLTV.org pages (event archive, event result lists, and individual match pages). No ML dataset, benchmark or Kaggle data is used; I defined the scope, labels and splits.

*Collection.* A scraper (`src/hltv_client.py`, `src/collect.py`) downloads each page once with 4–6 s random delays, caches it locally, respects robots.txt, and stops immediately if blocked. Parsers (`src/parse.py`) extract per match: date, event, format, winner, both teams' HLTV ranks, the five players per team; per map: map name, round scores, pick; per player per map and per match: kills, deaths, ADR, KAST, Rating 3.0. A one-event pilot was run first to check feasibility.

*Scope.* Tier-1 offline events of 2025–2026: International LAN or Major events with prize pool ≥ $500k, plus their preliminary stages (Major Stage 1/2, IEM Play-in, ESL Pro League Stage 1). 55 events, 1,604 matches.

*Curation.* Removed 3 forfeits (1,601 matches), deduplicated lineups (each player is linked twice on the page), verified that every team has exactly 5 players, no team renames, no missing ranks. Team A/B order is randomized with a fixed seed. Output tables: 1,601 matches, 7,220 team-map rows, 52,110 player-stat rows, 79 teams.

*Splits (chronological, by event end date, so one event is never split).*

| Split | Events ending | Events | Matches |
|---|---|---|---|
| Train | ≤ 2025-12-31 | 29 | 863 |
| Validation | 2026-01-01 – 2026-06-30 | 15 | 424 |
| Test | 2026-07-01 – 2026-11-15 | 11 | 314 |
| Live test | PGL Major Singapore 2026 Stage 2 (Nov 28 – Dec 1) | 1 | 33 |

For tuning, train + validation were re-used as a rolling-origin CV: four quarters (2025 Q3 – 2026 Q2, 871 matches), each predicted by a model trained only on events that ended before it. The test split was used once, under a pre-registered plan. Features for any match use only matches that started strictly earlier (history from earlier splits is allowed).

**Data innovation/effort.**
- *Building the dataset from scratch.* About 1,700 pages (975 MB of HTML) were scraped and parsed into four relational tables; the scraper had to be slow and polite because HLTV limits automated access, so collection was designed around caching and resumable runs.
- *Finding and removing a leak.* Match pages show two rankings. Checking their snapshot dates against match dates showed that the HLTV ranking is 0–7 days *before* the match, but the Valve Regional Standings (VRS) snapshot is dated the *same day or the day after*, so it can already contain the result being predicted. "Higher VRS rank wins" scored 74.1% on validation vs 66.0% for HLTV rank — a red flag. VRS was removed from all models.
- *Automated leakage test.* I scramble all results and player statistics at or after a cutoff time, rebuild every feature, and check that features of the cutoff matches do not change (max change 0 at 6 cutoffs), while 88–99% of later matches do change (control). PASS.
- *A truly live test.* After the main study I collected the PGL Major Singapore Stage 1 (33 matches) to update team histories, froze a forecast for Stage 2 on 2026-11-27 before it started, and collected the 33 real Stage 2 results afterwards.

---

## Experiments & Analysis

**Experiments.**
*Metrics.* Accuracy (pick the side with p ≥ 0.5), Brier score (mean squared error of the probability; lower is better), and log loss. Brier is the primary metric because the application delivers probabilities. Significance: McNemar test for accuracy and a paired bootstrap (5,000 resamples) for Brier differences; with 4 pre-registered hypotheses, the Bonferroni threshold is 0.0125.

*Validation — rolling CV, 871 matches (selection of all settings).*

| Model | Accuracy | Brier | Log loss |
|---|---|---|---|
| Higher HLTV rank | 64.6% | – | – |
| Rank logistic | 63.8% | 0.2192 | 0.6285 |
| Elo (tuned) | 66.0% | 0.2148 | 0.6198 |
| **LR, no momentum** | 65.9% | 0.2151 | 0.6194 |
| LR, with momentum | 67.3% | 0.2161 | 0.6219 |
| RF, no momentum | 65.9% | 0.2151 | 0.6187 |
| RF, with momentum | 66.5% | 0.2158 | 0.6204 |
| Gradient boosting (best) | 64.9% | 0.2175 | 0.6249 |

CV tests: LR vs rank logistic Brier −0.0041, p = 0.04 (accuracy +2.1 pts, p = 0.07); LR with momentum vs rank logistic accuracy +3.4 pts, p = 0.006; momentum vs no momentum not significant for LR (p = 0.37) or RF (p = 0.52); LR vs tuned Elo no difference (p = 0.86).

*Feature ablation (LR, rolling CV, n = 871; `results/figures/ablation.png`).*

| Features | CV accuracy | CV Brier |
|---|---|---|
| HLTV rank only | 64.6% | 0.2210 |
| + Elo | 65.0% | 0.2154 |
| + win rates | 65.1% | 0.2154 |
| + player rating | 65.6% | **0.2145** |
| + experience, roster, format (final) | 65.9% | 0.2151 |
| + momentum | 66.8% | 0.2162 |

Removing Elo (Brier +0.0019, p = 0.045) or player rating (+0.0009, p = 0.035) from the final set hurts; removing HLTV rank, win rates or the context group does not (p ≥ 0.19).

*Final test — 314 held-out matches, run once (`results/figures/test_results.png`, `test_calibration.png`).*

| Model | Accuracy | Brier | Log loss |
|---|---|---|---|
| Higher HLTV rank | 64.3% | – | – |
| Rank logistic | 64.6% | 0.2278 | 0.6520 |
| Elo (tuned) | 64.0% | 0.2205 | 0.6381 |
| **LR, no momentum** | 63.4% | 0.2199 | 0.6343 |
| LR, with momentum | 63.4% | 0.2202 | 0.6354 |
| RF, no momentum | 63.7% | **0.2194** | **0.6300** |
| RF, with momentum | 64.3% | 0.2211 | 0.6346 |

| Pre-registered hypothesis | Brier diff [95% CI] | Bootstrap p | McNemar p |
|---|---|---|---|
| H1: LR vs rank logistic | −0.0079 [−0.0145, −0.0009] | 0.028 | 0.56 |
| H2: LR with vs without momentum | +0.0003 [−0.0013, 0.0019] | 0.73 | 1.00 |
| H2: RF with vs without momentum | +0.0017 [−0.0004, 0.0038] | 0.12 | 0.63 |
| H3: LR vs tuned Elo | −0.0006 [−0.0058, 0.0046] | 0.85 | 0.77 |

*Accuracy by model confidence (LR, test).* 50–60%: 42.5% (n = 80); 60–70%: 67.6% (n = 102); 70–80%: 70.0% (n = 80); 80%+: 76.9% (n = 52).

*Championship extension — 11 test knockout brackets, inputs frozen at the first knockout match.* Mean multiclass Brier of the title distribution: LR 0.651, RF 0.662, Elo 0.668, rank logistic 0.689, uniform 0.787. The LR favourite won 6 of 11 events (rank logistic: 3 of 11).

*Live Major test — PGL Major Singapore 2026 Stage 2, forecast frozen before the event (33 matches; `results/figures/overview_brier.png`).*

| Model | Accuracy | Brier |
|---|---|---|
| **LR (final)** | 57.6% | **0.226** |
| Elo (tuned) | 57.6% | 0.242 |
| Rank logistic | 66.7% | 0.238 |
| Higher HLTV rank | 66.7% | – |

Pick'em: the model's 10 picks scored 4 correct (its own expectation before the event was 4.0), vs 2 for picks made from HLTV rank alone; the Brier score of the 16 advancement probabilities was 0.208 (coin flip 0.250). None of the Stage 2 differences is significant (n = 33; p = 0.08–0.25).

*Additional analyses.* Learning curve: training on 2 → 12 months of data changes validation Brier only from 0.2106 to 0.2079 (`learning_curve.png`). Power analysis: detecting the observed LR-vs-rank Brier gap with 80% power needs about 1,700 test matches (1,850 for accuracy); the 95% CI of a single accuracy on 314 matches is ±5.3 points. "Big-stage teams": FaZe wins 3.2 more Major matches than Elo expects (permutation p = 0.047), but only 1 of 34 teams reaches p < 0.05 when 1.7 are expected by chance, and adding a big-stage feature did not help in CV (Brier +0.0002, p = 0.53). The 8 biggest test errors were 83–93%-confidence favourites (e.g., Spirit, rank #1, losing to 1win, #33) with large Elo edges and no roster changes.

**Conclusions.**
1. *The learned model gives better probabilities than the ranking, but not better picks.* Across all three evaluations the LR has a lower Brier score than rank logistic (CV 0.2151 vs 0.2192, test 0.2199 vs 0.2278, live 0.226 vs 0.238). On test this is weak evidence (p = 0.028, below 0.05 but above the Bonferroni threshold 0.0125). Accuracy is not better (63.4% vs 64.3–64.6% on test), so the gain is in calibration: the ranking is over-confident, while the LR knows when a match is close.
2. *Elo carries most of the gain.* The ablation shows the largest improvement comes from adding Elo to the ranking, and LR and tuned Elo are statistically indistinguishable (H3). Player ratings add a small significant amount; the HLTV rank becomes redundant once Elo is present.
3. *Momentum does not help.* Recent-form features raised CV accuracy slightly but never improved Brier in CV, test or ablation (H2 not significant), so the simpler model without momentum was chosen. Likewise, the "FaZe at Majors" effect is consistent with chance.
4. *The limit is the noise in the matches, not the amount of data or the model family.* The learning curve is flat, LR and RF perform the same, gradient boosting is worse, and the worst errors are big favourites losing without any visible cause in the data. Accuracy around 64–66% appears close to the ceiling for pre-match information; confirming a 0.4–0.8-point Brier gain would need ~1,700 test matches.
5. *The probabilities are useful for tournaments.* For title odds, LR was the best model (Brier 0.651 vs 0.689 for rank), and at the live Major the Pick'em result matched the model's own expectation.
I chose the LR without momentum as the final model: it tied with the RF in CV (Brier 0.2151 for both) and on test (0.2199 vs 0.2194, not different), it is simpler and interpretable (standardized coefficients show rank, player rating and Elo carry the weight), and it can run in a browser.

**Experimental Thoroughness and Innovation.**
- *No test-set tuning.* All 332 settings were chosen on a 4-fold rolling-origin CV that respects time; the 314-match test was run once after writing a pre-registered test plan (`results/TEST_PLAN.md`) with fixed hypotheses and a multiple-comparison correction.
- *Three independent evaluations:* CV, held-out test, and a live Major forecast that was frozen before the event and scored afterwards.
- *Beyond accuracy:* Brier, log loss, calibration plots, paired significance tests, accuracy by confidence, a power analysis that says how much data a conclusive result would need, a learning curve, feature ablation, and error analysis.
- *Leakage auditing:* found the VRS leak by checking snapshot dates, and verified all features with an automated future-tamper test.
- *Testing a popular hypothesis:* "some teams perform better at Majors" was tested with a per-team permutation test and as a feature; the result is negative and reported as such.

---

## Video

`<YouTube / Google Drive link — set to "anyone with the link can view">`

---

## Acknowledgments / Attribution

**Link to your code (required!!)**
`<https://github.com/<username>/<repo>>`

**Link to your data.**
Processed data is in the same repository under `data/processed/` (collected and cleaned tables, features), documented in `DATA.md` (sources, scope, cleaning, splits, feature definitions, leakage checks). The raw HTML cache (975 MB) is not uploaded; it can be re-created with `src/collect.py`.

**External citations or resources**
- Match, map, player and ranking data: HLTV.org public pages (collected by me, rate-limited, robots.txt respected).
- Libraries: Python, pandas, NumPy, scikit-learn, statsmodels, SciPy, matplotlib, requests, Beautiful Soup, Jupyter.
- Elo rating system (A. Elo, *The Rating of Chessplayers, Past and Present*, 1978); Brier score (G. Brier, 1950); McNemar's test; Buchholz tie-break used in Valve's Major Swiss format.
- `<If required by the course policy: "An AI coding assistant (Claude Code) was used to help write and debug code; the project design, decisions and analysis are my own.">`

**Group member contributions**
Individual project: Terry Wang did all of the work (proposal, data collection, modeling, evaluation, applications, report and video).

**Did group members contribute roughly equally or unequally?**
Not applicable (single-member project).
