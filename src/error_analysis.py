"""Error analysis of the final LR on the test set: accuracy by confidence, format, history and event, plus the worst upsets.
Usage: py src/error_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
P = "p_LR, no momentum"


def main() -> None:
    d = pd.read_csv(RES / "predictions_test.csv")
    f = pd.read_csv(ROOT / "data" / "processed" / "features_w30_90.csv").set_index("match_id")
    m = pd.read_csv(ROOT / "data" / "processed" / "clean" / "matches.csv").set_index("match_id")
    d = d.join(f[["a_n_prior", "b_n_prior", "lineup_change_diff", "elo_diff"]], on="match_id")
    d = d.join(m[["a_team_hltv_rank", "b_team_hltv_rank"]], on="match_id")

    d["fav_p"] = np.maximum(d[P], 1 - d[P])
    d["correct"] = (d[P] >= 0.5) == d.a_wins.astype(bool)
    d["rank_correct"] = (d["p_Higher HLTV rank"] >= 0.5) == d.a_wins.astype(bool)
    d["conf"] = pd.cut(d.fav_p, [0.5, 0.6, 0.7, 0.8, 1.0], labels=["50-60%", "60-70%", "70-80%", "80%+"], include_lowest=True)
    d["new_team"] = d[["a_n_prior", "b_n_prior"]].min(axis=1) < 5
    d["roster_change"] = d.lineup_change_diff != 0

    pd.set_option("display.width", 220)
    tabs = {}
    for col in ("conf", "format", "new_team", "roster_change"):
        tabs[col] = d.groupby(col, observed=True).agg(n=("correct", "size"), lr_accuracy=("correct", "mean"),
                                                      rank_accuracy=("rank_correct", "mean"), mean_conf=("fav_p", "mean"))
        print(f"\nBy {col}:\n" + tabs[col].round(3).to_string())

    ev = d.groupby("event_name").agg(n=("correct", "size"), lr_accuracy=("correct", "mean")).sort_values("lr_accuracy")
    print("\nBy event (worst first):\n" + ev.round(3).to_string())

    d["fav"] = np.where(d[P] >= 0.5, d.a_team, d.b_team)
    d["dog"] = np.where(d[P] >= 0.5, d.b_team, d.a_team)
    a_fav = d[P] >= 0.5
    d["fav_rank"] = np.where(a_fav, d.a_team_hltv_rank, d.b_team_hltv_rank)
    d["dog_rank"] = np.where(a_fav, d.b_team_hltv_rank, d.a_team_hltv_rank)
    d["fav_elo_edge"] = np.where(a_fav, d.elo_diff, -d.elo_diff).round(0)
    d["fav_minus_dog_new_players"] = np.where(a_fav, d.lineup_change_diff, -d.lineup_change_diff)
    upsets = d[~d.correct].sort_values("fav_p", ascending=False).head(8)
    cols = ["date", "event_name", "format", "fav", "fav_rank", "dog", "dog_rank", "fav_p", "fav_elo_edge",
            "fav_minus_dog_new_players"]
    upsets = upsets[cols].assign(date=upsets.date.str[:10])
    print("\nBiggest upsets (model's favourite lost):\n" + upsets.to_string(index=False, float_format="%.2f"))

    out = pd.concat({k: v.reset_index().rename(columns={k: "group"}) for k, v in tabs.items()}, names=["by"])
    out.to_csv(RES / "error_by_group.csv")
    upsets.to_csv(RES / "error_upsets.csv", index=False)
    print("\nSaved results/error_by_group.csv, results/error_upsets.csv")


if __name__ == "__main__":
    main()
