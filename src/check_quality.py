"""Data-quality report for one collected year.
Usage: py src/check_quality.py 2026
"""
import sys
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parents[1] / "data" / "processed"
tag = sys.argv[1] if len(sys.argv) > 1 else "2026"
m = pd.read_csv(P / f"matches_{tag}.csv")
mp = pd.read_csv(P / f"maps_{tag}.csv")
ps = pd.read_csv(P / f"player_stats_{tag}.csv")

print(f"===== {tag} =====")
print(f"matches {len(m)}  unique {m.match_id.nunique()}  maps {len(mp)}  player rows {len(ps)}")
print(f"date range: {m.date_utc.min()[:10]} -> {m.date_utc.max()[:10]}")
print("format:", m.format.value_counts().to_dict())
print("winner:", m.winner.value_counts(dropna=False).to_dict())

print("\nmissing values in matches (non-zero only):")
na = m.isna().sum()
print(na[na > 0].to_string() if (na > 0).any() else "  none")

allp = ps[ps.scope == "all"].groupby("match_id").size()
print("\nplayers per match:", allp.value_counts().to_dict())
print("matches with no player stats:", len(set(m.match_id) - set(allp.index)))
print("matches with no maps:", len(set(m.match_id) - set(mp.match_id)))

won = mp.assign(w1=mp.team1_rounds > mp.team2_rounds, w2=mp.team2_rounds > mp.team1_rounds) \
        .groupby("match_id")[["w1", "w2"]].sum()
j = m.set_index("match_id").join(won, how="inner")
multi = j[j.format != "bo1"]
bad = multi[(multi.team1_score != multi.w1) | (multi.team2_score != multi.w2)]
print(f"bo3/bo5 series score != maps won: {len(bad)} of {len(multi)}")

print("\nunranked team appearances (HLTV rank missing):",
      int(m.team1_hltv_rank.isna().sum() + m.team2_hltv_rank.isna().sum()))
print("unique teams:", pd.concat([m.team1_id, m.team2_id]).nunique(),
      " unique players:", ps.player_id.nunique())
print("\nmatches per event:")
print(m.groupby("event_name").size().sort_values(ascending=False).to_string())
