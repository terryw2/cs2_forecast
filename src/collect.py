"""Scrape every match (results, maps, player stats) for a list of events; cached pages make it resumable.
Usage: py src/collect.py data/processed/events_selected_2026.csv 2026
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hltv_client import BlockedError, HLTVClient
from parse import parse_match_page, parse_results_page

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def event_results(client: HLTVClient, event_id: int) -> list[dict]:
    rows, offset = [], 0
    while True:
        path = f"/results?event={event_id}" + (f"&offset={offset}" if offset else "")
        page = parse_results_page(client.get(path))
        rows += page
        if len(page) < 100:
            return rows
        offset += 100


def main(events_csv: str, tag: str) -> None:
    events = pd.read_csv(events_csv)
    client = HLTVClient()
    t0 = time.time()
    matches, maps, players, errors = [], [], [], []
    blocked = False

    for ei, ev in enumerate(events.itertuples(), 1):
        results = event_results(client, int(ev.event_id))
        print(f"[{ei}/{len(events)}] {ev.name}: {len(results)} matches "
              f"(elapsed {time.time() - t0:.0f}s, network {client.n_network})", flush=True)
        for r in results:
            try:
                m, mp, pl = parse_match_page(client.get(r["url"]), r["match_id"])
            except BlockedError as e:
                print("BLOCKED, stopping:", e, flush=True)
                blocked = True
                break
            except Exception as e:
                errors.append({"event_id": ev.event_id, "match_id": r["match_id"], "url": r["url"], "error": repr(e)})
                continue
            m.update(format=r["format"], stars=r["stars"],
                     event_type=ev.type, event_prize_usd=ev.prize_usd, event_list_id=ev.event_id)
            matches.append(m)
            maps.extend(mp)
            players.extend(pl)
        if blocked:
            break

    PROCESSED.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matches).to_csv(PROCESSED / f"matches_{tag}.csv", index=False)
    pd.DataFrame(maps).to_csv(PROCESSED / f"maps_{tag}.csv", index=False)
    pd.DataFrame(players).to_csv(PROCESSED / f"player_stats_{tag}.csv", index=False)
    pd.DataFrame(errors, columns=["event_id", "match_id", "url", "error"]).to_csv(
        PROCESSED / f"collect_errors_{tag}.csv", index=False)

    print("\n===== DONE =====" if not blocked else "\n===== STOPPED EARLY (blocked) =====")
    print(f"matches {len(matches)}, maps {len(maps)}, player rows {len(players)}, errors {len(errors)}")
    print(f"network {client.n_network}, cache {client.n_cached}, time {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
