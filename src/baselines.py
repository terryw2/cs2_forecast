"""Baselines on the validation split: higher HLTV rank, rank logistic regression, and an Elo grid.
Usage: py src/baselines.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import run_elo
from evaluate import calibration_plot, mcnemar_test, metrics, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "clean"
RES = ROOT / "results"


def main() -> None:
    m = pd.read_csv(CLEAN / "matches.csv", parse_dates=["date"])
    maps_long = pd.read_csv(CLEAN / "maps_long.csv", parse_dates=["date"])
    pred = m[["match_id", "date", "split", "format", "a_wins"]].copy()

    pred["p_rank_hltv"] = (m.a_team_hltv_rank < m.b_team_hltv_rank).astype(float)
    # NOTE: VRS rank is NOT used. HLTV's VRS snapshot on match pages is dated the match day
    # (sometimes the day after), so it can already include the result being predicted.

    x = np.log(m.b_team_hltv_rank / m.a_team_hltv_rank).to_numpy().reshape(-1, 1)
    tr = (m.split == "train").to_numpy()
    lr = LogisticRegression().fit(x[tr], m.a_wins[tr])
    pred["p_rank_logit"] = lr.predict_proba(x)[:, 1]

    val = (pred.split == "val").to_numpy()
    grid = []
    for mode in ("match", "map"):
        for k in (8, 12, 16, 20, 24, 32, 40, 48, 64):
            e = run_elo(m, maps_long, k=k, mode=mode)
            p = pred[["match_id"]].merge(e, on="match_id")["p_elo"].to_numpy()
            r = metrics(pred.a_wins[val], p[val])
            grid.append({"mode": mode, "k": k, **{f"val_{c}": v for c, v in r.items() if c != "n"}})
    grid = pd.DataFrame(grid).sort_values("val_log_loss")
    print("Elo grid (validation, sorted by log loss):")
    print(grid.head(8).round(4).to_string(index=False))
    best = grid.iloc[0]
    e = run_elo(m, maps_long, k=float(best.k), mode=best["mode"])
    pred = pred.merge(e, on="match_id")
    pred = pred.rename(columns={"p_elo": "p_elo"})
    print(f"\nChosen Elo: mode={best['mode']}, K={best.k:g}")

    rows = []
    for name, col in [("Higher HLTV rank", "p_rank_hltv"),
                      ("Rank logistic", "p_rank_logit"), (f"Elo ({best['mode']}, K={best.k:g})", "p_elo")]:
        r = metrics(pred.a_wins[val], pred[col][val])
        if col == "p_rank_hltv":
            r["brier"] = r["log_loss"] = np.nan  # hard 0/1 predictions have no meaningful probability
        rows.append({"model": name, **r})
    table = pd.DataFrame(rows)
    print("\n===== VALIDATION RESULTS (2026 Jan–Jun, n=%d) =====" % val.sum())
    print(table.round(4).to_string(index=False))

    yv = pred.a_wins[val].to_numpy()
    mc = mcnemar_test(yv, pred.p_elo[val], pred.p_rank_hltv[val])
    bs = paired_bootstrap(yv, pred.p_elo[val], pred.p_rank_logit[val], "brier")
    print("\nElo vs higher-HLTV-rank (accuracy, McNemar):", {k: round(v, 4) if isinstance(v, float) else v for k, v in mc.items()})
    print("Elo vs rank-logistic (Brier, paired bootstrap):", {k: round(v, 4) if isinstance(v, float) else v for k, v in bs.items()})

    warm = val & (pred.games_a >= 10).to_numpy() & (pred.games_b >= 10).to_numpy()
    print(f"\nElo on val matches where both teams have >=10 prior games (n={warm.sum()}):",
          {k: round(v, 4) for k, v in metrics(pred.a_wins[warm], pred.p_elo[warm]).items() if k != "n"})

    RES.mkdir(exist_ok=True)
    pred.to_csv(RES / "predictions_baselines.csv", index=False)
    grid.to_csv(RES / "elo_grid_val.csv", index=False)
    table.to_csv(RES / "baselines_val.csv", index=False)
    calibration_plot(yv, {"Rank logistic": pred.p_rank_logit[val], "Elo": pred.p_elo[val]},
                     RES / "figures" / "calibration_baselines_val.png", "Calibration on validation (2026 H1)")
    print("\nSaved results/predictions_baselines.csv, baselines_val.csv, elo_grid_val.csv, "
          "figures/calibration_baselines_val.png")


if __name__ == "__main__":
    main()
