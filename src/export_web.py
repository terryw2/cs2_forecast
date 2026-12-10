"""Build web/index.html, a self-contained page that runs the final LR in the browser and checks itself against Python.
Usage: py src/export_web.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import STALE_DAYS, Forecaster

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def main() -> None:
    fc = Forecaster(model="lr_no_momentum", fit_on="all")
    cols = fc.cfg["features"]
    scaler = fc.model.named_steps["standardscaler"]
    lr = fc.model.named_steps["logisticregression"]

    teams = []
    for tid, t in fc.teams.iterrows():
        s = fc._state(tid)
        teams.append({
            "id": int(tid), "name": t["name"], "rank": float(t["rank"]), "elo": float(t.elo),
            "matches": int(t.matches), "last": str(t.date)[:10],
            "stale": bool(fc.as_of - t.date > pd.Timedelta(days=STALE_DAYS)),
            "lineup": [str(fc.nick.get(int(x), x)) for x in str(t.lineup).split(";")],
            "s": {k: float(s[k]) for k in ("log_rank", "elo", "winrate", "map_winrate", "player_rating",
                                           "experience", "lineup_change", "rating30")},
        })

    rng = np.random.default_rng(0)
    ids = fc.teams.index.to_numpy()
    checks = []
    for _ in range(60):
        a, b = rng.choice(ids, 2, replace=False)
        fmt = ["bo1", "bo3", "bo5"][rng.integers(3)]
        r = fc.predict(fc.teams.loc[a, "name"], fc.teams.loc[b, "name"], fmt)
        checks.append({"a": int(a), "b": int(b), "fmt": fmt, "p": r["p_a_wins"],
                       "elo": r["elo_p_a_wins"], "rank": r["rank_p_a_wins"]})
    bracket_check = fc.title_odds(["Vitality", "Aurora", "MOUZ", "FUT", "FURIA", "Natus Vincere", "Spirit", "Falcons"],
                                  ["bo3", "bo3", "bo5"])

    test = pd.read_csv(ROOT / "results" / "test_results.csv").set_index("model")
    data = {
        "as_of": str(fc.as_of)[:10],
        "stale_days": STALE_DAYS,
        "features": cols,
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "coef": lr.coef_[0].tolist(),
        "non_diff": ["fmt_bo1", "fmt_bo5"],
        "rank_lr": {"coef": float(fc.rank_lr.coef_[0, 0]), "intercept": float(fc.rank_lr.intercept_[0])},
        "teams": teams,
        "checks": checks,
        "bracket_check": {"teams": ["Vitality", "Aurora", "MOUZ", "FUT", "FURIA", "Natus Vincere", "Spirit", "Falcons"],
                          "formats": ["bo3", "bo3", "bo5"], "odds": bracket_check.to_dict()},
        "test": {m: {"accuracy": float(test.loc[m, "accuracy"]),
                     "brier": None if pd.isna(test.loc[m, "brier"]) else float(test.loc[m, "brier"])}
                 for m in test.index},
    }
    html = (WEB / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    (WEB / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote {WEB / 'index.html'}  ({len(teams)} teams, data as of {data['as_of']})")


if __name__ == "__main__":
    main()
