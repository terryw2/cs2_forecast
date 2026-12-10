"""Do some teams over-perform at Majors? Per-team wins above Elo expectation, with a permutation test.
Usage: py src/major_effect.py [team name]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_PERM = 20_000


def team_rows() -> pd.DataFrame:
    f = pd.read_csv(ROOT / "data" / "processed" / "features_w30_90.csv")
    m = pd.read_csv(ROOT / "data" / "processed" / "clean" / "matches.csv").set_index("match_id").loc[f.match_id].reset_index()
    major = m.event_type.eq("Major").to_numpy()
    p = f.p_elo.to_numpy()
    rows = pd.concat([
        pd.DataFrame({"team": m.a_team, "won": m.a_wins, "p": p, "major": major, "event": m.event_list_name}),
        pd.DataFrame({"team": m.b_team, "won": 1 - m.a_wins, "p": 1 - p, "major": major, "event": m.event_list_name}),
    ])
    rows["resid"] = rows.won - rows.p
    return rows


def perm_p(r: np.ndarray, major: np.ndarray, rng) -> float:
    obs = r[major].mean() - r[~major].mean()
    sims = np.empty(N_PERM)
    for i in range(N_PERM):
        s = rng.permutation(major)
        sims[i] = r[s].mean() - r[~s].mean()
    return float((np.abs(sims) >= abs(obs)).mean())


def main(focus: str) -> None:
    rows = team_rows()
    rng = np.random.default_rng(441)
    print(f"Majors in data: {sorted(rows[rows.major].event.unique())}")
    print(f"Matches at Majors: {rows.major.sum() // 2}, elsewhere: {(~rows.major).sum() // 2}\n")

    t = rows[rows.team.str.lower() == focus.lower()]
    for lab, g in (("Majors", t[t.major]), ("other events", t[~t.major])):
        print(f"{focus} at {lab:13s}: {len(g):3d} matches, won {g.won.sum():3.0f}, expected {g.p.sum():5.1f} "
              f"-> {g.won.sum() - g.p.sum():+5.1f} wins ({g.resid.mean():+.3f} per match)")
    if t.major.sum() >= 3:
        print(f"Permutation test (Major vs other over-performance): p = {perm_p(t.resid.to_numpy(), t.major.to_numpy(), rng):.3f}")
    print(f"{focus} Major results by event:")
    print(t[t.major].groupby("event").agg(matches=("won", "size"), won=("won", "sum"), expected=("p", "sum")).round(1).to_string())

    out = []
    for team, g in rows.groupby("team"):
        n_major = int(g.major.sum())
        if n_major < 8 or (~g.major).sum() < 8:
            continue
        diff = g.resid[g.major].mean() - g.resid[~g.major].mean()
        out.append({"team": team, "major_matches": n_major, "other_matches": int((~g.major).sum()),
                    "overperf_major": g.resid[g.major].mean(), "overperf_other": g.resid[~g.major].mean(),
                    "difference": diff, "perm_p": perm_p(g.resid.to_numpy(), g.major.to_numpy(), rng)})
    out = pd.DataFrame(out).sort_values("difference", ascending=False)
    print(f"\nAll teams with >= 8 Major matches ({len(out)} teams); difference = extra wins per match at Majors:")
    print(out.round(3).to_string(index=False))
    k = (out.perm_p < 0.05).sum()
    print(f"\nTeams with p < 0.05: {k} of {len(out)} (about {0.05 * len(out):.1f} expected by chance alone)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "FaZe")
