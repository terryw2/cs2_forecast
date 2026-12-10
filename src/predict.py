"""Use the model: predict any match, or title odds for a bracket, from each team's latest state.
Usage: py src/predict.py Vitality FURIA --format bo3 | --list | --bracket "A,B,C,D" --formats bo3,bo5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import expected, run_elo, series_prob
from features import load_clean, make_featurizer, pair_features
from models import fit, predict

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
STALE_DAYS = 90


class Forecaster:
    def __init__(self, model: str = "lr_no_momentum", fit_on: str = "all", clean_dir: Path | None = None):
        """clean_dir only changes where team histories come from; the model is always fit on the original data."""
        cfg = json.loads((RES / "final_configs.json").read_text())
        self.cfg = cfg["models"][model]
        m, maps_long, ps = load_clean(clean_dir) if clean_dir else load_clean()
        m = m.sort_values(["date", "match_id"])
        _, self._team_features = make_featurizer(m, maps_long, ps, 30, 90, cfg["elo"])
        _, self.elo = run_elo(m, maps_long, **cfg["elo"], return_ratings=True)
        self.as_of = pd.Timestamp(m.date.max()) + pd.Timedelta(hours=1)

        side = []
        for s in ("a", "b"):
            side.append(m[["date", f"{s}_team_id", f"{s}_team", f"{s}_team_hltv_rank", f"{s}_team_lineup"]]
                        .set_axis(["date", "team_id", "name", "rank", "lineup"], axis=1))
        latest = pd.concat(side).sort_values("date").groupby("team_id").last()
        latest["matches"] = pd.concat(side).groupby("team_id").size()
        latest["elo"] = pd.Series(self.elo)
        self.teams = latest.sort_values("rank")
        self.nick = ps.drop_duplicates("player_id", keep="last").set_index("player_id").nick

        f = pd.read_csv(ROOT / "data" / "processed" / f"features_w{self.cfg['window'].replace('/', '_')}.csv")
        rows = f.split.isin(["train", "val"]) if fit_on == "trainval" else pd.Series(True, index=f.index)
        rows &= f[["a_n_prior", "b_n_prior"]].min(axis=1) >= self.cfg["min_history"]
        self.model = fit(self.cfg["kind"], self.cfg["params"], f.loc[rows, self.cfg["features"]], f.a_wins[rows])
        mm = m.set_index("match_id").loc[f.match_id]
        x = np.log(mm.b_team_hltv_rank / mm.a_team_hltv_rank).to_numpy().reshape(-1, 1)
        self.rank_lr = LogisticRegression().fit(x, f.a_wins)
        self._cache: dict = {}

    def team_id(self, name: str) -> int:
        n = name.strip().lower()
        exact = self.teams[self.teams.name.str.lower() == n]
        if len(exact):
            return int(exact.index[0])
        part = self.teams[self.teams.name.str.lower().str.contains(n, regex=False)]
        if len(part) == 1:
            return int(part.index[0])
        options = ", ".join(part.name.head(8)) if len(part) else "none - see --list"
        raise ValueError(f"Team '{name}' not found uniquely. Matches: {options}")

    def _state(self, tid: int) -> dict:
        if tid not in self._cache:
            t = self.teams.loc[tid]
            self._cache[tid] = self._team_features(tid, t.lineup, t["rank"], t.elo, self.as_of)
        return self._cache[tid]

    def _p(self, a: int, b: int, fmt: str) -> float:
        X = pd.DataFrame([pair_features(self._state(a), self._state(b), fmt)])[self.cfg["features"]]
        return float(predict(self.model, X)[0])

    def predict(self, team_a: str, team_b: str, fmt: str = "bo3") -> dict:
        a, b = self.team_id(team_a), self.team_id(team_b)
        ta, tb = self.teams.loc[a], self.teams.loc[b]
        sa, sb = self._state(a), self._state(b)
        p = self._p(a, b, fmt)
        comp = pd.DataFrame({
            ta["name"]: [f"#{ta['rank']:.0f}", f"{ta.elo:.0f}", f"{sa['winrate']:.0%}", f"{sa['map_winrate']:.0%}",
                         f"{sa['player_rating']:.3f}", f"{sa['rating30']:.3f}", int(ta.matches), str(ta.date)[:10],
                         ", ".join(self.nick.get(int(x), x) for x in str(ta.lineup).split(";"))],
            tb["name"]: [f"#{tb['rank']:.0f}", f"{tb.elo:.0f}", f"{sb['winrate']:.0%}", f"{sb['map_winrate']:.0%}",
                         f"{sb['player_rating']:.3f}", f"{sb['rating30']:.3f}", int(tb.matches), str(tb.date)[:10],
                         ", ".join(self.nick.get(int(x), x) for x in str(tb.lineup).split(";"))],
        }, index=["HLTV rank (last seen)", "Elo", "Match win rate", "Map win rate", "Lineup avg rating",
                  "Lineup rating, last 30 days", "Tier-1 matches in data", "Last match", "Lineup"])
        warnings = [f"{t['name']} last played a tier-1 match on {str(t.date)[:10]}; its rank, lineup and "
                    f"form may be out of date" for t in (ta, tb) if self.as_of - t.date > pd.Timedelta(days=STALE_DAYS)]
        return {
            "team_a": ta["name"], "team_b": tb["name"], "format": fmt, "warnings": warnings,
            "p_a_wins": p,
            "elo_p_a_wins": series_prob(expected(ta.elo, tb.elo), fmt),
            "rank_p_a_wins": float(self.rank_lr.predict_proba([[np.log(tb["rank"] / ta["rank"])]])[0, 1]),
            "comparison": comp,
        }

    def title_odds(self, teams: list[str], formats: list[str]) -> pd.Series:
        """Single-elimination bracket: teams in bracket order (1v2, 3v4, ...), one format per round."""
        ids = [self.team_id(t) for t in teams]
        n = len(ids)
        if n & (n - 1) or n < 2:
            raise ValueError("bracket size must be 2, 4, 8 or 16")
        if len(formats) != int(np.log2(n)):
            raise ValueError(f"{n} teams need {int(np.log2(n))} round formats")
        dists = [{t: 1.0} for t in ids]
        for fmt in formats:
            nxt = []
            for L, R in zip(dists[::2], dists[1::2]):
                d = {}
                for t, pt in L.items():
                    d[t] = pt * sum(pu * self._p(t, u, fmt) for u, pu in R.items())
                for u, pu in R.items():
                    d[u] = pu * sum(pt * (1 - self._p(t, u, fmt)) for t, pt in L.items())
                nxt.append(d)
            dists = nxt
        out = pd.Series(dists[0]).rename(index=lambda t: self.teams.loc[t, "name"]).sort_values(ascending=False)
        return out.rename("title probability")


def _print_prediction(r: dict) -> None:
    a, b, p = r["team_a"], r["team_b"], r["p_a_wins"]
    print(f"\n{a} vs {b}  ({r['format']})")
    print("-" * 60)
    print(f"Model (LR):      {a} {p:6.1%}   |   {b} {1 - p:6.1%}")
    print(f"Elo only:        {a} {r['elo_p_a_wins']:6.1%}   |   {b} {1 - r['elo_p_a_wins']:6.1%}")
    print(f"HLTV rank only:  {a} {r['rank_p_a_wins']:6.1%}   |   {b} {1 - r['rank_p_a_wins']:6.1%}")
    fav, pf = (a, p) if p >= 0.5 else (b, 1 - p)
    if pf < 0.6:
        print(f"Prediction: too close to call (slight edge {fav})")
    else:
        label, hist = ("slight favourite", "68%") if pf < 0.7 else ("clear favourite", "70%") if pf < 0.8 \
            else ("strong favourite", "77%")
        print(f"Prediction: {fav} ({label}; on the held-out test set, picks this confident were right {hist} of the time)")
    for w in r["warnings"]:
        print("WARNING:", w)
    print("\n" + r["comparison"].to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description="CS2 match / bracket forecaster")
    ap.add_argument("teams", nargs="*", help="two team names")
    ap.add_argument("--format", default="bo3", choices=["bo1", "bo3", "bo5"])
    ap.add_argument("--list", action="store_true", help="list known teams")
    ap.add_argument("--bracket", help="comma-separated teams in bracket order")
    ap.add_argument("--formats", help="comma-separated format per round, e.g. bo3,bo3,bo5")
    ap.add_argument("--fit-on", default="all", choices=["all", "trainval"])
    args = ap.parse_args()

    fc = Forecaster(fit_on=args.fit_on)
    print(f"(data up to {fc.as_of:%Y-%m-%d}; model fit on {args.fit_on} matches)")
    if args.list:
        t = fc.teams[["name", "rank", "elo", "matches", "date"]].copy()
        active = fc.as_of - t.date <= pd.Timedelta(days=STALE_DAYS)
        t["elo"] = t.elo.round(0).astype(int)
        t["date"] = t.date.astype(str).str[:10]
        print(f"Active teams (a tier-1 match in the last {STALE_DAYS} days), best last-seen HLTV rank first:")
        print(t[active].rename(columns={"rank": "last HLTV rank", "date": "last match"}).to_string(index=False))
        print(f"\n{(~active).sum()} inactive teams hidden (still usable, with a warning).")
    elif args.bracket:
        teams = [x.strip() for x in args.bracket.split(",")]
        fmts = [x.strip() for x in (args.formats or ",".join(["bo3"] * int(np.log2(len(teams))))).split(",")]
        odds = fc.title_odds(teams, fmts)
        print("\nTitle odds:")
        for team, p in odds.items():
            print(f"  {team:20s} {p:6.1%}  " + "#" * int(round(p * 50)))
    elif len(args.teams) == 2:
        _print_prediction(fc.predict(args.teams[0], args.teams[1], args.format))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
