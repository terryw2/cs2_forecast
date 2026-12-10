# Data Collection and Splits

Fixed on 2026-11-22, before any model training. Do not change after modelling starts.

## Source and collection

- Source: public HLTV.org pages (event archive, event results, match pages).
- Collected 2026-11-22 with `src/collect.py`: 4–6 s between requests, every page cached
  locally, paths disallowed by robots.txt refused. No blocks encountered.
- No existing ML dataset or benchmark is used; all tables are parsed by `src/parse.py`.

## Event scope

Tier-1 offline events only:

- Event type is International LAN or Major, **and** prize pool >= $500,000
- Plus the preliminary stages of those events (Major Stage 1/2, IEM Play-in / Stage 1,
  ESL Pro League Stage 1), which feature the same top teams
- Excluded: online events, local/regional LANs, qualifiers, smaller international LANs

Event lists: `data/processed/events_selected_2025.csv` (29 events),
`data/processed/events_selected_2026.csv` (26 events).

## Cleaning (`src/clean.py`)

| Step | Result |
|---|---|
| Raw matches collected | 1,604 |
| Forfeits removed (map recorded as "Default", no player stats) | 3 (IDs 2385936, 2393010, 2393018) |
| **Clean matches** | **1,601** |
| Lineups | every team has exactly 5 players |
| Team renames (same team ID, different name) | none in the period |
| Pre-match HLTV / VRS ranking missing | 0 |

Team order on HLTV is not random (the higher seed is usually listed first, winning 54%).
Each match is therefore re-oriented at random into team A / team B with a fixed seed (441).
The label is `a_wins`.

## Chronological split (by event)

Each event is assigned to exactly one split by its end date, so matches from the same
event never appear in two splits.

| Split | Rule (event end date) | Events | Matches | Period |
|---|---|---|---|---|
| Train | <= 2025-12-31 | 29 | 863 | 2025-01-23 – 2025-12-14 |
| Validation | 2026-01-01 – 2026-06-30 | 15 | 424 | 2026-01-22 – 2026-06-21 |
| **Test** | >= 2026-07-01 | 11 | 314 | 2026-07-01 – 2026-11-15 |

- All tuning and feature selection use train + validation only.
- The test split is evaluated once, after the final models are chosen.
- Features for any match may use only matches played **before** it (any split), so
  history from earlier splits is allowed as context, never future results.

Reference: "higher HLTV rank wins" accuracy is 64.5% (train), 66.0% (val), 64.3% (test).

## Leakage check: rankings

Match pages show two rankings. Their snapshot dates were compared with each match date:

| Ranking | Snapshot date relative to match | Used? |
|---|---|---|
| HLTV world ranking | 0–7 days **before** (median 4; weekly Monday snapshot) | Yes |
| Valve Regional Standings (VRS) | **same day** for 1,581 matches, **day after** for 20 | **No** |

The VRS snapshot can already include results from the same event, possibly the match being
predicted. On validation, "higher VRS rank wins" reached 74.1% vs 66.0% for HLTV rank,
consistent with leakage. VRS rank is therefore excluded from all baselines and features.

## Features (`src/features.py` -> `data/processed/features.csv`)

All features are team A minus team B, computed only from matches that started strictly
earlier. Small samples are shrunk toward neutral values (win rate toward 0.5 with 4 pseudo
games; player rating toward 1.0 with 5 pseudo matches), so there are no missing values.

| Group | Feature | Definition |
|---|---|---|
| Static | `rank_logdiff` | log(HLTV rank B) - log(HLTV rank A), weekly snapshot before the match |
| Static | `elo_diff` | pre-match Elo difference (per-map updates, K = 12) |
| Static | `winrate_diff`, `map_winrate_diff` | all-history match / map win rate |
| Static | `player_rating_diff` | mean all-history Rating 3.0 of the 5 announced players |
| Static | `experience_diff` | log(1 + mean prior matches of the 5 players) |
| Momentum | `rating30_diff` | lineup mean rating over the last 30 days |
| Momentum | `rating_trend_diff` | last-30-day rating minus days 31–90 rating |
| Momentum | `winrate30_diff`, `winrate_trend_diff` | same idea for match win rate |
| Momentum | `form_resid30_diff` | last-30-day mean of (result - Elo-expected result): opponent-adjusted form |
| Momentum | `elo_change30_diff` | Elo now minus Elo at the start of the last 30 days |
| Momentum | `rank_change_diff` | change in log HLTV rank vs 30–90 days earlier (positive = A improved more) |
| Context | `lineup_change_diff` | players not in the team's previous lineup |
| Context | `fmt_bo1`, `fmt_bo5` | match format indicators (bo3 is the reference) |

Leakage test (`src/check_features.py`): all results and player stats at or after a cutoff
were scrambled and features rebuilt; features of the cutoff match were unchanged (max
change 0) at 6 cutoffs, while 88–99% of later matches changed (control). PASS.

## Output tables (`data/processed/clean/`)

| File | Rows | Content |
|---|---|---|
| `matches.csv` | 1,601 | one row per match: date, split, event, format, team A/B ids, names, ranks, lineups, `a_wins` |
| `maps_long.csv` | 7,220 | one row per team per map: rounds for/against, won, picked |
| `player_stats.csv` | 52,110 | per player per match (`scope = all`) and per map (`scope = mapstatsid`): K, D, Swing, ADR, KAST, Rating 3.0 |
| `teams.csv` | 79 | team ID and names seen |

## Live data (after the main collection)

Collected later with the same scraper, and kept separate from the main dataset (used only by `swiss.py` / `live_eval.py`):

| Tag | Event | Matches | Use |
|---|---|---|---|
| `live` | PGL Major Singapore 2026 Stage 1 (Nov 24–27) | 33 | team histories before Stage 2 (`data/processed/clean_live/`) |
| `stage2` | PGL Major Singapore 2026 Stage 2 (Nov 28–Dec 1) | 33 | ground truth for the pre-event Stage 2 forecast |
