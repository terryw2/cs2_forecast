"""Scrape the HLTV events archive back to a given year.
Usage: py src/events.py [since_year]
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hltv_client import HLTVClient

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "events_archive.csv"


def parse_archive_page(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for a in soup.select(".events-month a.small-event"):
        m = re.search(r"/events/(\d+)/", a["href"])
        cols = a.select("tr:first-child td.col-value")
        prize_raw = cols[2].get_text(strip=True) if len(cols) > 2 else ""
        prize_digits = re.sub(r"[^\d]", "", prize_raw)
        unixes = [int(x["data-unix"]) for x in a.select(".eventDetails [data-unix]")]
        loc = a.select_one(".eventDetails .smallCountry .col-desc")
        rows.append({
            "event_id": int(m.group(1)),
            "name": cols[0].get_text(strip=True) if cols else None,
            "teams": cols[1].get_text(strip=True) if len(cols) > 1 else None,
            "prize_usd": int(prize_digits) if prize_digits and prize_raw.startswith("$") else None,
            "prize_raw": prize_raw,
            "type": cols[3].get_text(strip=True) if len(cols) > 3 else None,
            "location": loc.get_text(strip=True).rstrip("| ").strip() if loc else None,
            "start": datetime.fromtimestamp(min(unixes) / 1000, tz=timezone.utc).date() if unixes else None,
            "end": datetime.fromtimestamp(max(unixes) / 1000, tz=timezone.utc).date() if unixes else None,
            "url": a["href"],
        })
    return rows


def main(since_year: int) -> None:
    client = HLTVClient()
    events, offset = [], 0
    while True:
        path = "/events/archive" + (f"?offset={offset}" if offset else "")
        page = parse_archive_page(client.get(path))
        if not page:
            break
        events += page
        last = page[-1]["end"] or page[-1]["start"]
        print(f"offset {offset}: {len(page)} events, oldest on page ends {last}")
        if last and last.year < since_year:
            break
        offset += 50
    df = pd.DataFrame(events).drop_duplicates("event_id")
    df = df[pd.to_datetime(df["end"]).dt.year >= since_year]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} events since {since_year} -> {OUT}")
    print(f"network requests: {client.n_network}, cache hits: {client.n_cached}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2026)
