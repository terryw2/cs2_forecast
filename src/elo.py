"""Elo ratings updated per match or per map, with rank-based starting ratings and margin of victory.
A match is always predicted from ratings computed before it.
"""
from __future__ import annotations

from collections import defaultdict
from math import comb, log

import numpy as np
import pandas as pd


def expected(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


def series_prob(p_map: float, fmt: str) -> float:
    """P(win a best-of-n series) given an independent per-map win probability."""
    n = {"bo1": 1, "bo3": 3, "bo5": 5}.get(fmt, 3)
    need = n // 2 + 1
    q = 1 - p_map
    return sum(comb(need - 1 + k, k) * p_map ** need * q ** k for k in range(need))


def run_elo(matches: pd.DataFrame, maps_long: pd.DataFrame | None = None, k: float = 32,
            mode: str = "match", init: float = 1500.0, init_c: float = 0.0, mov: bool = False,
            return_ratings: bool = False):
    """Return a frame with match_id, elo_a, elo_b (pre-match) and p_elo (P(A wins))."""
    rating: dict = {}
    games = defaultdict(int)
    if mode == "map":
        mp = maps_long.set_index("match_id")
    out = []
    for r in matches.sort_values(["date", "match_id"]).itertuples():
        a, b = r.a_team_id, r.b_team_id
        # first appearance: start from a rating implied by the HLTV rank known before the match
        if a not in rating:
            rating[a] = init + init_c * (log(16) - log(r.a_team_hltv_rank))
        if b not in rating:
            rating[b] = init + init_c * (log(16) - log(r.b_team_hltv_rank))
        ra, rb = rating[a], rating[b]
        pe = expected(ra, rb)
        p = pe if mode == "match" else series_prob(pe, r.format)
        out.append((r.match_id, ra, rb, games[a], games[b], p))

        if mode == "match":
            delta = k * (r.a_wins - pe)
            rating[a] += delta
            rating[b] -= delta
        else:
            rows = mp.loc[[r.match_id]]
            for m in rows[rows.team_id == a].itertuples():
                e = expected(rating[a], rating[b])
                scale = log(1 + abs(m.rounds_for - m.rounds_against)) / log(7) if mov else 1.0
                delta = k * scale * (m.won - e)
                rating[a] += delta
                rating[b] -= delta
        games[a] += 1
        games[b] += 1
    df = pd.DataFrame(out, columns=["match_id", "elo_a", "elo_b", "games_a", "games_b", "p_elo"])
    return (df, dict(rating)) if return_ratings else df
