"""Forecast a 16-team Major Swiss stage by Monte Carlo and choose Pick'em picks.
Usage: py src/swiss.py <event path> --round1 "A vs B; C vs D; ..."
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import pair_features
from hltv_client import HLTVClient
from models import predict
from predict import Forecaster

ROOT = Path(__file__).resolve().parents[1]
N_SIMS = 20_000
SEED = 441


def read_event(path: str) -> pd.DataFrame:
    soup = BeautifulSoup(HLTVClient().get(path), "html.parser")
    rows = []
    for seed, box in enumerate(soup.select(".teams-attending .team-box"), 1):
        a = box.select_one("a[href*='/team/']")
        tid = int(re.search(r"/team/(\d+)", a["href"]).group(1))
        ranks = [int(x) for x in re.findall(r"#(\d+)", box.get_text(" ", strip=True))]
        players = list(dict.fromkeys(int(re.search(r"/player/(\d+)", p["href"]).group(1))
                                     for p in box.select("a[href*='/player/']")))[:5]
        rows.append({"seed": seed, "team_id": tid, "hltv_rank": ranks[0] if ranks else np.nan,
                     "lineup": ";".join(map(str, players))})
    return pd.DataFrame(rows)


def simulate(n: int, p: dict, rng, first_pairs: list[tuple[int, int]] | None = None) -> list[tuple[int, int]]:
    """Simulate one Swiss stage and return the final (wins, losses) of every team."""
    wins, losses = [0] * n, [0] * n
    opp = defaultdict(set)
    pairs = list(first_pairs) if first_pairs else [(i, i + n // 2) for i in range(n // 2)]
    while True:
        for a, b in pairs:
            fmt = "bo3" if (wins[a] == 2 or losses[a] == 2) else "bo1"
            a_wins = rng.random() < p[(a, b, fmt)]
            w, l = (a, b) if a_wins else (b, a)
            wins[w] += 1
            losses[l] += 1
            opp[a].add(b)
            opp[b].add(a)
        active = [i for i in range(n) if wins[i] < 3 and losses[i] < 3]
        if not active:
            return list(zip(wins, losses))
        groups = defaultdict(list)
        for i in active:
            groups[(wins[i], losses[i])].append(i)
        pairs = []
        for g in groups.values():
            g.sort(key=lambda i: (-sum(wins[o] - losses[o] for o in opp[i]), i))
            while g:
                a = g.pop(0)
                partner = next((b for b in reversed(g) if b not in opp[a]), g[-1])
                g.remove(partner)
                pairs.append((a, partner))


def main(event_path: str, round1: str | None = None) -> None:
    ev = read_event(event_path)
    fc = Forecaster(clean_dir=ROOT / "data" / "processed" / "clean_live")
    names = fc.teams.name
    ev["team"] = ev.team_id.map(names)
    missing = ev[ev.team.isna()]
    if len(missing):
        raise SystemExit(f"Teams with no data: {missing.team_id.tolist()}")
    ev["last_match"] = ev.team_id.map(fc.teams.date).astype(str).str[:10]
    ev["elo"] = ev.team_id.map(pd.Series(fc.elo)).round(0)

    states = [fc._team_features(r.team_id, r.lineup, r.hltv_rank, fc.elo[r.team_id], fc.as_of) for r in ev.itertuples()]
    n = len(ev)
    cols = fc.cfg["features"]
    p = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                for fmt in ("bo1", "bo3"):
                    X = pd.DataFrame([pair_features(states[i], states[j], fmt)])[cols]
                    p[(i, j, fmt)] = float(predict(fc.model, X)[0])

    first_pairs = None
    if round1:
        idx = {t.lower(): i for i, t in enumerate(ev.team)}
        first_pairs = []
        for pair in round1.split(";"):
            a, b = [x.strip().lower() for x in re.split(r"\s+vs\s+", pair.strip(), flags=re.I)]
            first_pairs.append((idx[a], idx[b]))
        assert sorted(i for pr in first_pairs for i in pr) == list(range(n)), "round 1 must use every team once"
    pairs1 = first_pairs or [(i, i + n // 2) for i in range(n // 2)]

    rng = np.random.default_rng(SEED)
    counts = np.zeros((n, 4))
    for _ in range(N_SIMS):
        for i, (w, l) in enumerate(simulate(n, p, rng, first_pairs)):
            counts[i, 0 if (w == 3 and l == 0) else 1 if w == 3 else 2 if (w == 0 and l == 3) else 3] += 1
    prob = counts / N_SIMS
    ev["P(3-0)"], ev["P(3-1/3-2)"], ev["P(0-3)"] = prob[:, 0], prob[:, 1], prob[:, 2]
    ev["P(advance)"] = prob[:, 0] + prob[:, 1]

    # Pick'em: assign 2 x "3-0", 6 x "advance (3-1/3-2)", 2 x "0-3" to maximise expected correct picks
    slots = ["3-0"] * 2 + ["advance"] * 6 + ["0-3"] * 2 + ["-"] * (n - 10)
    col = {"3-0": "P(3-0)", "advance": "P(3-1/3-2)", "0-3": "P(0-3)"}
    gain = np.array([[ev[col[s]].iloc[i] if s != "-" else 0.0 for s in slots] for i in range(n)])
    r_idx, c_idx = linear_sum_assignment(-gain)
    ev["pick"] = ""
    for i, c in zip(r_idx, c_idx):
        ev.loc[ev.index[i], "pick"] = slots[c]
    expected = gain[r_idx, c_idx].sum()

    show = ev[["seed", "team", "hltv_rank", "elo", "last_match", "P(3-0)", "P(advance)", "P(0-3)", "pick"]] \
        .sort_values("P(advance)", ascending=False)
    pd.set_option("display.width", 200)
    print(f"Swiss stage forecast ({N_SIMS:,} simulations), data up to {fc.as_of:%Y-%m-%d}:")
    print(show.to_string(index=False, formatters={c: "{:.1%}".format for c in ("P(3-0)", "P(advance)", "P(0-3)")}))
    print("\nPick'em:")
    for s in ("3-0", "advance", "0-3"):
        picked = ev[ev.pick == s].sort_values(col[s], ascending=False)
        print(f"  {s:8s}: " + ", ".join(f"{r.team} ({r[col[s]]:.0%})" for _, r in picked.iterrows()))
    print(f"Expected correct picks: {expected:.1f} of 10")
    print("\nRound 1 (BO1)" + (" — official draw:" if first_pairs else " — assumed seed i vs i+8:"))
    for i, j in pairs1:
        print(f"  {ev.team.iloc[i]:18s} {p[(i, j, 'bo1')]:5.1%}  vs  {1 - p[(i, j, 'bo1')]:5.1%}  {ev.team.iloc[j]}")

    out = ROOT / "results" / "live"
    out.mkdir(parents=True, exist_ok=True)
    name = event_path.rstrip("/").split("/")[-1]
    ev.to_csv(out / f"{name}_swiss.csv", index=False)
    print(f"\nSaved results/live/{name}_swiss.csv")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("event", nargs="?", default="/events/9304/pgl-major-singapore-2026-stage-2")
    ap.add_argument("--round1", help='official draw, e.g. "FUT vs FlyQuest; G2 vs Liquid; ..."')
    a = ap.parse_args()
    main(a.event, a.round1)
