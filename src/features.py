"""Pre-match features (team A minus team B), computed only from matches that started earlier.
Usage: py src/features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import run_elo

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean"
OUT = ROOT / "data" / "processed" / "features.csv"

ELO_K, ELO_MODE = 12, "map"
RECENT, PRIOR = 30, 90
PSEUDO_GAMES = 4
PSEUDO_RATING_N = 5

STATIC = ["rank_logdiff", "elo_diff", "winrate_diff", "map_winrate_diff",
          "player_rating_diff", "experience_diff"]
MOMENTUM = ["rating30_diff", "rating_trend_diff", "winrate30_diff", "winrate_trend_diff",
            "form_resid30_diff", "elo_change30_diff", "rank_change_diff"]
CONTEXT = ["lineup_change_diff", "fmt_bo1", "fmt_bo5"]


def shrunk_rate(wins: float, n: float) -> float:
    return (wins + PSEUDO_GAMES / 2) / (n + PSEUDO_GAMES)


def shrunk_mean(values: pd.Series, prior: float = 1.0) -> float:
    return (values.sum() + prior * PSEUDO_RATING_N) / (len(values) + PSEUDO_RATING_N)


def load_clean(clean_dir: Path = CLEAN) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(clean_dir / "matches.csv", parse_dates=["date"])
    maps_long = pd.read_csv(clean_dir / "maps_long.csv", parse_dates=["date"])
    ps = pd.read_csv(clean_dir / "player_stats.csv", parse_dates=["date"])
    return m, maps_long, ps


def pair_features(fa: dict, fb: dict, fmt: str) -> dict:
    """Difference features for team A vs team B from two team_features() dicts."""
    row = {}
    row["rank_logdiff"] = fb["log_rank"] - fa["log_rank"]
    row["rank_change_diff"] = fb["rank_change"] - fa["rank_change"]
    for k in ("elo", "winrate", "map_winrate", "player_rating", "experience", "rating30",
              "rating_trend", "winrate30", "winrate_trend", "form_resid30", "elo_change30"):
        row[f"{k}_diff"] = fa[k] - fb[k]
    row["lineup_change_diff"] = fa["lineup_change"] - fb["lineup_change"]
    row["fmt_bo1"] = int(fmt == "bo1")
    row["fmt_bo5"] = int(fmt == "bo5")
    return row


def build(m: pd.DataFrame, maps_long: pd.DataFrame, ps: pd.DataFrame, verbose: bool = True,
          recent: int = RECENT, prior_end: int = PRIOR, elo_kwargs: dict | None = None) -> pd.DataFrame:
    """recent / prior_end: momentum windows in days ("last `recent` days" vs "days recent+1..prior_end")."""
    m, team_features = make_featurizer(m, maps_long, ps, recent, prior_end, elo_kwargs)
    rows = []
    for i, r in enumerate(m.itertuples(), 1):
        fa = team_features(r.a_team_id, r.a_team_lineup, r.a_team_hltv_rank, r.elo_a, r.date)
        fb = team_features(r.b_team_id, r.b_team_lineup, r.b_team_hltv_rank, r.elo_b, r.date)
        row = {"match_id": r.match_id, "date": r.date, "split": r.split, "a_wins": r.a_wins,
               "format": r.format, "event_name": r.event_name, "a_team": r.a_team, "b_team": r.b_team,
               "a_n_prior": fa["n_prior_matches"], "b_n_prior": fb["n_prior_matches"], "p_elo": r.p_elo}
        row.update(pair_features(fa, fb, r.format))
        rows.append(row)
        if verbose and i % 400 == 0:
            print(f"  {i}/{len(m)} matches", flush=True)
    return pd.DataFrame(rows)


def make_featurizer(m: pd.DataFrame, maps_long: pd.DataFrame, ps: pd.DataFrame,
                    recent: int = RECENT, prior_end: int = PRIOR, elo_kwargs: dict | None = None):
    """Return (matches with pre-match Elo, team_features function usable for any team at any time)."""
    RECENT, PRIOR = recent, prior_end
    m = m.sort_values(["date", "match_id"]).reset_index(drop=True)
    ps = ps[ps.scope == "all"][["match_id", "date", "player_id", "team_id", "rating"]]

    # Pre-match Elo for every match (computed sequentially, so no leakage)
    elo = run_elo(m, maps_long, **(elo_kwargs or {"k": ELO_K, "mode": ELO_MODE}))
    m = m.merge(elo, on="match_id")

    hist = pd.concat([
        pd.DataFrame({"match_id": m.match_id, "date": m.date, "team_id": m.a_team_id, "won": m.a_wins,
                      "elo_pre": m.elo_a, "p_win": m.p_elo, "rank": m.a_team_hltv_rank,
                      "lineup": m.a_team_lineup}),
        pd.DataFrame({"match_id": m.match_id, "date": m.date, "team_id": m.b_team_id, "won": 1 - m.a_wins,
                      "elo_pre": m.elo_b, "p_win": 1 - m.p_elo, "rank": m.b_team_hltv_rank,
                      "lineup": m.b_team_lineup}),
    ]).sort_values("date")
    hist["resid"] = hist.won - hist.p_win
    team_hist = {t: g.reset_index(drop=True) for t, g in hist.groupby("team_id")}
    map_hist = {t: g for t, g in maps_long.groupby("team_id")}
    player_hist = {p: g for p, g in ps.groupby("player_id")}

    def team_features(team_id, lineup: str, rank: float, elo_now: float, t: pd.Timestamp) -> dict:
        th = team_hist[team_id]
        th = th[th.date < t]
        mh = map_hist.get(team_id)
        mh = mh[mh.date < t] if mh is not None else mh
        recent = th[th.date >= t - pd.Timedelta(days=RECENT)]
        prior = th[(th.date < t - pd.Timedelta(days=RECENT)) & (th.date >= t - pd.Timedelta(days=PRIOR))]

        players = [int(p) for p in str(lineup).split(";") if p and p != "nan"]
        r_all, r_30, r_prior, exp = [], [], [], []
        for p in players:
            h = player_hist.get(p)
            h = h[h.date < t] if h is not None else pd.DataFrame(columns=["date", "rating"])
            exp.append(len(h))
            r_all.append(shrunk_mean(h.rating))
            r_30.append(shrunk_mean(h.rating[h.date >= t - pd.Timedelta(days=RECENT)]))
            r_prior.append(shrunk_mean(h.rating[(h.date < t - pd.Timedelta(days=RECENT)) &
                                                (h.date >= t - pd.Timedelta(days=PRIOR))]))

        rank_change = 0.0
        if len(prior):
            rank_change = np.log(rank) - np.log(prior["rank"].iloc[0])

        if len(th):
            prev = set(str(th.lineup.iloc[-1]).split(";"))
            lineup_change = len(set(map(str, players)) - prev)
        else:
            lineup_change = 0

        wr30 = shrunk_rate(recent.won.sum(), len(recent))
        wr_prior = shrunk_rate(prior.won.sum(), len(prior))
        return {
            "log_rank": np.log(rank),
            "elo": elo_now,
            "winrate": shrunk_rate(th.won.sum(), len(th)),
            "map_winrate": shrunk_rate(mh.won.sum(), len(mh)) if mh is not None else 0.5,
            "player_rating": np.mean(r_all),
            "experience": np.log1p(np.mean(exp)),
            "rating30": np.mean(r_30),
            "rating_trend": np.mean(r_30) - np.mean(r_prior),
            "winrate30": wr30,
            "winrate_trend": wr30 - wr_prior,
            "form_resid30": recent.resid.sum() / (len(recent) + 2),
            "elo_change30": elo_now - recent.elo_pre.iloc[0] if len(recent) else 0.0,
            "rank_change": rank_change,
            "lineup_change": lineup_change,
            "n_prior_matches": len(th),
        }

    return m, team_features


def main() -> None:
    f = build(*load_clean())
    f.to_csv(OUT, index=False)
    print(f"Saved {len(f)} rows x {len(STATIC + MOMENTUM + CONTEXT)} features -> {OUT}")


if __name__ == "__main__":
    main()
