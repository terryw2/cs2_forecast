"""Score the pre-event PGL Major Singapore Stage 2 forecast (made 2026-11-27) against the real results.
Usage: py src/live_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import expected, series_prob
from evaluate import mcnemar_test, metrics, paired_bootstrap
from features import pair_features
from models import predict
from predict import Forecaster
from swiss import read_event

ROOT = Path(__file__).resolve().parents[1]
EVENT = "/events/9304/pgl-major-singapore-2026-stage-2"
OUT = ROOT / "results" / "live"


def record(m: pd.DataFrame) -> dict:
    w, l = {}, {}
    for r in m.itertuples():
        win, lose = (r.team1_id, r.team2_id) if r.winner == 1 else (r.team2_id, r.team1_id)
        w[win] = w.get(win, 0) + 1
        l[lose] = l.get(lose, 0) + 1
    return {t: (w.get(t, 0), l.get(t, 0)) for t in set(w) | set(l)}


def outcome(wl: tuple[int, int]) -> str:
    w, l = wl
    return "3-0" if (w, l) == (3, 0) else "advance" if w == 3 else "0-3" if (w, l) == (0, 3) else "out"


def pickem_score(picks: pd.Series, actual: pd.Series) -> int:
    return int((picks[picks != "-"] == actual[picks != "-"]).sum())


def main() -> None:
    m = pd.read_csv(ROOT / "data" / "processed" / "matches_stage2.csv").sort_values("unix_ms")
    ev = read_event(EVENT).set_index("team_id")
    fc = Forecaster(clean_dir=ROOT / "data" / "processed" / "clean_live")
    states = {t: fc._team_features(t, r.lineup, r.hltv_rank, fc.elo[t], fc.as_of) for t, r in ev.iterrows()}
    cols = fc.cfg["features"]

    rows = []
    for r in m.itertuples():
        a, b = r.team1_id, r.team2_id
        X = pd.DataFrame([pair_features(states[a], states[b], r.format)])[cols]
        ra, rb = ev.loc[a, "hltv_rank"], ev.loc[b, "hltv_rank"]
        rows.append({
            "date": r.date_utc[:10], "team1": r.team1, "team2": r.team2, "format": r.format,
            "score": f"{r.team1_score:.0f}-{r.team2_score:.0f}", "team1_won": int(r.winner == 1),
            "LR (final model)": float(predict(fc.model, X)[0]),
            "Elo (tuned)": series_prob(expected(fc.elo[a], fc.elo[b]), r.format),
            "Rank logistic": float(fc.rank_lr.predict_proba([[np.log(rb / ra)]])[0, 1]),
            "Higher HLTV rank": float(ra < rb),
        })
    d = pd.DataFrame(rows)
    y = d.team1_won.to_numpy()
    models = ["LR (final model)", "Elo (tuned)", "Rank logistic", "Higher HLTV rank"]

    table = []
    for k in models:
        r = metrics(y, d[k].to_numpy())
        if k == "Higher HLTV rank":
            r["brier"] = r["log_loss"] = np.nan
        table.append({"model": k, "n": len(d), **r})
    table = pd.DataFrame(table)

    sig = []
    for k in models[1:]:
        mc = mcnemar_test(y, d["LR (final model)"].to_numpy(), d[k].to_numpy())
        row = {"comparison": f"LR vs {k}", "acc_diff": mc["acc_diff"], "mcnemar_p": mc["p_value"]}
        if k != "Higher HLTV rank":
            bs = paired_bootstrap(y, d["LR (final model)"].to_numpy(), d[k].to_numpy(), "brier")
            row.update(brier_diff=bs["diff"], ci_low=bs["ci_low"], ci_high=bs["ci_high"], bootstrap_p=bs["p_value"])
        sig.append(row)
    sig = pd.DataFrame(sig)

    fcst = pd.read_csv(OUT / "pgl-major-singapore-2026-stage-2_swiss.csv").set_index("team_id")
    rec = record(m)
    fcst["record"] = [f"{rec[t][0]}-{rec[t][1]}" for t in fcst.index]
    fcst["actual"] = [outcome(rec[t]) for t in fcst.index]
    by_rank = fcst.hltv_rank.rank(method="first").astype(int)
    fcst["rank_pick"] = np.select([by_rank <= 2, by_rank <= 8, by_rank >= 15], ["3-0", "advance", "0-3"], "-")
    adv = fcst.actual.isin(["3-0", "advance"])
    top8_model = fcst["P(advance)"].rank(ascending=False, method="first") <= 8
    top8_rank = by_rank <= 8

    pd.set_option("display.width", 200)
    print(f"PGL Major Singapore 2026 Stage 2: {len(d)} matches, forecast frozen at {fc.as_of:%Y-%m-%d}\n")
    print(table.to_string(index=False, float_format="%.3f"))
    print("\nLR vs each baseline (n is small, so tests have little power):")
    print(sig.to_string(index=False, float_format="%.3f"))
    print("\nTeams:")
    print(fcst[["team", "hltv_rank", "P(advance)", "pick", "rank_pick", "record", "actual"]]
          .sort_values("P(advance)", ascending=False).to_string(index=False, float_format="%.2f"))
    print(f"\nPick'em correct (of 10): model {pickem_score(fcst.pick, fcst.actual)}, "
          f"rank-only {pickem_score(fcst.rank_pick, fcst.actual)}  "
          f"(model expected {sum(fcst.loc[fcst.pick == s, c].sum() for s, c in [('3-0', 'P(3-0)'), ('advance', 'P(3-1/3-2)'), ('0-3', 'P(0-3)')]):.1f})")
    print(f"Advancing teams found in top 8: model {(adv & top8_model).sum()}/8, rank-only {(adv & top8_rank).sum()}/8")
    print(f"Brier of P(advance) over 16 teams: model {np.mean((fcst['P(advance)'] - adv) ** 2):.3f}, "
          f"coin flip 0.250")

    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "stage2_match_predictions.csv", index=False)
    table.to_csv(OUT / "stage2_results.csv", index=False)
    sig.to_csv(OUT / "stage2_significance.csv", index=False)
    fcst.to_csv(OUT / "stage2_pickem.csv")


if __name__ == "__main__":
    main()
