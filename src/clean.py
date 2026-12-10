"""Merge the collected years, drop forfeits and duplicates, randomise team order, and assign chronological splits.
Usage: py src/clean.py [--tags 2025 2026 live --out clean_live]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT = P / "clean"
SEED = 441

# Chronological split, assigned per EVENT so one event never spans two splits.
TRAIN_END = pd.Timestamp("2025-12-31")
VAL_END = pd.Timestamp("2026-06-30")


TAGS = ["2025", "2026"]


def load(kind: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(P / f"{kind}_{y}.csv") for y in TAGS], ignore_index=True)


def main() -> None:
    m, mp, ps = load("matches"), load("maps"), load("player_stats")
    events = pd.concat([pd.read_csv(P / f"events_selected_{y}.csv") for y in TAGS])
    events = events[["event_id", "name", "start", "end"]].rename(
        columns={"event_id": "event_list_id", "name": "event_list_name",
                 "start": "event_start", "end": "event_end"})
    n0 = len(m)

    m = m.drop_duplicates("match_id")
    forfeit_ids = set(mp.loc[mp.map_name.eq("Default"), "match_id"])
    no_stats = set(m.match_id) - set(ps.loc[ps.scope.eq("all"), "match_id"])
    drop = forfeit_ids | no_stats
    m = m[~m.match_id.isin(drop)]
    mp = mp[mp.match_id.isin(m.match_id)]
    ps = ps[ps.match_id.isin(m.match_id)]
    print(f"matches: {n0} -> {len(m)} (dropped {len(drop)} forfeits/no-stats: {sorted(drop)})")

    assert m.winner.isin([1, 2]).all(), "unexpected draw / missing winner"
    for c in ("team1_lineup", "team2_lineup"):
        m[c] = m[c].astype(str).str.split(";").apply(lambda x: ";".join(dict.fromkeys(x)))
    sizes = pd.concat([m.team1_lineup, m.team2_lineup]).str.count(";") + 1
    print("lineup sizes:", sizes.value_counts().to_dict())

    names = pd.concat([m[["team1_id", "team1"]].set_axis(["team_id", "name"], axis=1),
                       m[["team2_id", "team2"]].set_axis(["team_id", "name"], axis=1)])
    teams = names.groupby("team_id")["name"].agg(lambda s: " | ".join(sorted(set(s)))).reset_index()
    teams["n_names"] = teams["name"].str.count(r"\|") + 1
    renamed = teams[teams.n_names > 1]
    print(f"teams: {len(teams)}, with >1 name: {len(renamed)}")
    if len(renamed):
        print(renamed.to_string(index=False))
    dup_names = names.drop_duplicates().groupby("name")["team_id"].nunique()
    print("names used by >1 team_id:", dup_names[dup_names > 1].to_dict() or "none")

    m = m.merge(events, on="event_list_id", how="left")
    m["date"] = pd.to_datetime(m["date_utc"], utc=True).dt.tz_convert(None)
    m["event_end"] = pd.to_datetime(m["event_end"])
    m["split"] = np.where(m.event_end <= TRAIN_END, "train",
                          np.where(m.event_end <= VAL_END, "val", "test"))

    rng = np.random.default_rng(SEED)
    m["a_is_team1"] = rng.random(len(m)) < 0.5
    out = m[["match_id", "date", "split", "event_list_id", "event_list_name", "event_id", "event_name",
             "event_type", "event_prize_usd", "format", "stars", "a_is_team1"]].copy()
    for side, t1, t2 in (("a", "team1", "team2"), ("b", "team2", "team1")):
        for col in ("id", "", "score", "hltv_rank", "vrs_rank", "lineup"):
            src1 = f"{t1}_{col}" if col else t1
            src2 = f"{t2}_{col}" if col else t2
            name = f"{side}_team_{col}".rstrip("_") if col != "id" else f"{side}_team_id"
            if col == "":
                name = f"{side}_team"
            out[name] = np.where(m.a_is_team1, m[src1], m[src2])
    out["a_wins"] = np.where(m.a_is_team1, m.winner == 1, m.winner == 2).astype(int)
    out = out.sort_values("date").reset_index(drop=True)

    t = m.set_index("match_id")[["team1_id", "team2_id", "date"]]
    mp = mp.join(t, on="match_id")
    long1 = mp.assign(team_id=mp.team1_id, opp_id=mp.team2_id,
                      rounds_for=mp.team1_rounds, rounds_against=mp.team2_rounds,
                      picked=mp.picked_by.eq(1))
    long2 = mp.assign(team_id=mp.team2_id, opp_id=mp.team1_id,
                      rounds_for=mp.team2_rounds, rounds_against=mp.team1_rounds,
                      picked=mp.picked_by.eq(2))
    maps_long = pd.concat([long1, long2])[["match_id", "date", "map_number", "mapstatsid", "map_name",
                                           "team_id", "opp_id", "rounds_for", "rounds_against", "picked"]]
    maps_long["won"] = (maps_long.rounds_for > maps_long.rounds_against).astype(int)
    maps_long = maps_long.sort_values(["date", "match_id", "map_number"])

    ps = ps.join(t[["date"]], on="match_id").sort_values(["date", "match_id"])

    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "matches.csv", index=False)
    maps_long.to_csv(OUT / "maps_long.csv", index=False)
    ps.to_csv(OUT / "player_stats.csv", index=False)
    teams.to_csv(OUT / "teams.csv", index=False)

    print("\n===== SPLITS =====")
    g = out.groupby("split").agg(matches=("match_id", "size"), events=("event_list_id", "nunique"),
                                 first=("date", "min"), last=("date", "max"),
                                 a_win_rate=("a_wins", "mean"))
    print(g.loc[["train", "val", "test"]].to_string())
    spans = out.groupby("event_list_id")["split"].nunique()
    print("events spanning >1 split:", int((spans > 1).sum()))
    print("overall team-A win rate:", round(out.a_wins.mean(), 3))
    hr = out.dropna(subset=["a_team_hltv_rank", "b_team_hltv_rank"])
    rank_acc = ((hr.a_team_hltv_rank < hr.b_team_hltv_rank) == hr.a_wins.astype(bool)).groupby(hr.split).mean()
    print("higher-HLTV-rank-wins accuracy by split:", rank_acc.round(3).to_dict())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=TAGS)
    ap.add_argument("--out", default="clean")
    a = ap.parse_args()
    TAGS[:] = a.tags
    OUT = P / a.out
    main()
