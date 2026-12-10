"""Collection pilot: scrape one event and report what we get.
Usage: py src/pilot.py [event_id]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hltv_client import HLTVClient, BlockedError
from parse import parse_match_page, parse_results_page

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "pilot"


def main(event_id: int) -> None:
    client = HLTVClient()
    t0 = time.time()

    results = []
    offset = 0
    while True:
        path = f"/results?event={event_id}" + (f"&offset={offset}" if offset else "")
        page = parse_results_page(client.get(path))
        results += page
        if len(page) < 100:
            break
        offset += 100
    print(f"Event {event_id}: {len(results)} matches listed")

    matches, maps, players = [], [], []
    for i, r in enumerate(results, 1):
        try:
            m, mp, pl = parse_match_page(client.get(r["url"]), r["match_id"])
        except BlockedError as e:
            print("BLOCKED:", e)
            break
        except Exception as e:
            print(f"  parse error on {r['url']}: {e!r}")
            continue
        m["format"], m["stars"] = r["format"], r["stars"]
        matches.append(m)
        maps += mp
        players += pl
        print(f"  [{i}/{len(results)}] {m['team1']} {m['team1_score']:.0f}-{m['team2_score']:.0f} {m['team2']}")

    OUT.mkdir(parents=True, exist_ok=True)
    dm, dp, ds = pd.DataFrame(matches), pd.DataFrame(maps), pd.DataFrame(players)
    dm.to_csv(OUT / f"matches_{event_id}.csv", index=False)
    dp.to_csv(OUT / f"maps_{event_id}.csv", index=False)
    ds.to_csv(OUT / f"player_stats_{event_id}.csv", index=False)

    elapsed = time.time() - t0
    print("\n===== PILOT SUMMARY =====")
    print(f"matches: {len(dm)}   maps: {len(dp)}   player-stat rows: {len(ds)}")
    print(f"network requests: {client.n_network}   cache hits: {client.n_cached}   time: {elapsed:.0f}s")
    if client.n_network:
        print(f"avg seconds per network request: {elapsed / client.n_network:.1f}")
    print("\nmissing values in matches:")
    print(dm.isna().sum()[dm.isna().sum() > 0].to_string() or "  none")
    print("\nmissing values in player stats:")
    print(ds.isna().sum()[ds.isna().sum() > 0].to_string() or "  none")
    print("\nformat counts:", dm["format"].value_counts().to_dict())
    all_rows = ds[ds["scope"] == "all"]
    print("players per match (should be 10):", all_rows.groupby("match_id").size().value_counts().to_dict())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8245)
