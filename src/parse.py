"""Parsers that turn cached HLTV HTML into plain Python records.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

from bs4 import BeautifulSoup


def _id_from_href(href: str | None, kind: str) -> int | None:
    m = re.search(rf"/{kind}/(\d+)", href or "")
    return int(m.group(1)) if m else None


def _num(text: str | None) -> float | None:
    if text is None:
        return None
    t = text.strip().replace("%", "").replace("+", "")
    try:
        return float(t)
    except ValueError:
        return None


def parse_results_page(html: str) -> list[dict]:
    """Rows of a /results?event=... page: one dict per match."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for con in soup.select(".result-con"):
        a = con.select_one("a[href^='/matches/']")
        if a is None:
            continue
        fmt_text = (con.select_one(".map-text") or con.select_one(".map")).get_text(strip=True)
        rows.append({
            "match_id": _id_from_href(a["href"], "matches"),
            "url": a["href"],
            "unix_ms": int(con.get("data-zonedgrouping-entry-unix", 0)) or None,
            "format": fmt_text if fmt_text.startswith("bo") else "bo1",
            "stars": len(con.select(".stars .star")),
        })
    return rows


def parse_match_page(html: str, match_id: int) -> tuple[dict, list[dict], list[dict]]:
    """Return (match record, list of map records, list of player-stat records)."""
    soup = BeautifulSoup(html, "html.parser")
    box = soup.select_one(".teamsBox")

    teams = []
    for side in ("team1-gradient", "team2-gradient"):
        g = box.select_one(f".{side}")
        a = g.select_one("a[href^='/team/']")
        score_el = g.select_one(".won, .lost, .tie")
        teams.append({
            "id": _id_from_href(a["href"] if a else None, "team"),
            "name": g.select_one(".teamName").get_text(strip=True),
            "score": _num(score_el.get_text()) if score_el else None,
        })

    date_el = box.select_one(".timeAndEvent .date[data-unix]")
    unix_ms = int(date_el["data-unix"]) if date_el else None
    event_a = box.select_one(".timeAndEvent .event a")

    ranks = {}
    for lu in soup.select(".lineups .lineup"):
        tid = _id_from_href((lu.select_one(".box-headline a[href^='/team/']") or {}).get("href"), "team")
        hltv = lu.select_one(".hltv-ranking")
        vrs = lu.select_one(".vrs-ranking")
        ranks[tid] = {
            "hltv": _num(re.sub(r"[^\d]", "", hltv.get_text())) if hltv else None,
            "vrs": _num(re.sub(r"[^\d]", "", vrs.get_text())) if vrs else None,
            "players": list(dict.fromkeys(
                _id_from_href(p["href"], "player") for p in lu.select(".players a[href^='/player/']"))),
        }

    s1, s2 = teams[0]["score"], teams[1]["score"]
    match = {
        "match_id": match_id,
        "unix_ms": unix_ms,
        "date_utc": datetime.fromtimestamp(unix_ms / 1000, tz=timezone.utc).isoformat() if unix_ms else None,
        "event_id": _id_from_href(event_a["href"] if event_a else None, "events"),
        "event_name": event_a.get_text(strip=True) if event_a else None,
        "team1_id": teams[0]["id"], "team1": teams[0]["name"], "team1_score": s1,
        "team2_id": teams[1]["id"], "team2": teams[1]["name"], "team2_score": s2,
        "winner": (1 if s1 > s2 else 2 if s2 > s1 else 0) if s1 is not None and s2 is not None else None,
    }
    for k, t in (("team1", teams[0]), ("team2", teams[1])):
        r = ranks.get(t["id"], {})
        match[f"{k}_hltv_rank"] = r.get("hltv")
        match[f"{k}_vrs_rank"] = r.get("vrs")
        match[f"{k}_lineup"] = ";".join(str(p) for p in r.get("players", []))

    maps = []
    for i, mh in enumerate(soup.select(".mapholder"), start=1):
        left, right = mh.select_one(".results-left"), mh.select_one(".results-right")
        if left is None or right is None:
            continue
        sc1 = _num(left.select_one(".results-team-score").get_text())
        sc2 = _num(right.select_one(".results-team-score").get_text())
        if sc1 is None or sc2 is None:
            continue
        stats_a = mh.select_one("a.results-stats")
        picked = 1 if "pick" in left.get("class", []) else 2 if "pick" in right.get("class", []) else 0
        maps.append({
            "match_id": match_id,
            "map_number": i,
            "mapstatsid": _id_from_href(stats_a["href"] if stats_a else None, "mapstatsid"),
            "map_name": mh.select_one(".mapname").get_text(strip=True),
            "team1_rounds": sc1, "team2_rounds": sc2,
            "picked_by": picked,
        })

    players = []
    for content in soup.select(".stats-content"):
        cid = (content.get("id") or "").replace("-content", "")
        scope = "all" if cid == "all" else cid
        for table in content.select("table.totalstats"):
            team_a = table.select_one("a.teamName")
            team_id = _id_from_href(team_a["href"] if team_a else None, "team")
            for tr in table.select("tr")[1:]:
                pa = tr.select_one("a[href^='/player/']")
                if pa is None:
                    continue
                kd = tr.select_one("td.kd.traditional-data")
                k, d = (kd.get_text(strip=True).split("-") + [None])[:2] if kd else (None, None)
                nick_el = pa.select_one(".player-nick")
                players.append({
                    "match_id": match_id,
                    "scope": scope,
                    "team_id": team_id,
                    "player_id": _id_from_href(pa["href"], "player"),
                    "nick": nick_el.get_text(strip=True) if nick_el else pa.get_text(strip=True),
                    "kills": _num(k), "deaths": _num(d),
                    "swing": _num((tr.select_one("td.roundSwing") or {}).get_text() if tr.select_one("td.roundSwing") else None),
                    "adr": _num(tr.select_one("td.adr.traditional-data").get_text()) if tr.select_one("td.adr.traditional-data") else None,
                    "kast": _num(tr.select_one("td.kast.traditional-data").get_text()) if tr.select_one("td.kast.traditional-data") else None,
                    "rating": _num(tr.select_one("td.rating").get_text()) if tr.select_one("td.rating") else None,
                })
    return match, maps, players
