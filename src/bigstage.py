"""Exploratory CV test of a "big-stage" feature (Major over-performance relative to Elo).
Usage: py src/bigstage.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import mcnemar_test, metrics, paired_bootstrap
from models import fit, predict
from tune import event_end_dates, fold_masks

ROOT = Path(__file__).resolve().parents[1]
K = 10


def add_feature(f: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    f["is_major"] = m.event_type.eq("Major").to_numpy()
    hist = pd.concat([
        pd.DataFrame({"date": f.date, "team": m.a_team_id.to_numpy(), "resid": f.a_wins - f.p_elo, "major": f.is_major}),
        pd.DataFrame({"date": f.date, "team": m.b_team_id.to_numpy(), "resid": (1 - f.a_wins) - (1 - f.p_elo), "major": f.is_major}),
    ])
    by_team = {t: g for t, g in hist.groupby("team")}

    def boost(team, t):
        g = by_team[team]
        g = g[g.date < t]
        mj, other = g.resid[g.major], g.resid[~g.major]
        return mj.sum() / (len(mj) + K) - other.sum() / (len(other) + K), len(mj)

    vals, n_prior = [], []
    for i, r in enumerate(f.itertuples()):
        if not r.is_major:
            vals.append(0.0)
            n_prior.append(0)
            continue
        ba, na = boost(m.a_team_id.iloc[i], r.date)
        bb, nb = boost(m.b_team_id.iloc[i], r.date)
        vals.append(ba - bb)
        n_prior.append(min(na, nb))
    f["bigstage_diff"] = vals
    f["major_prior_min"] = n_prior
    return f


def main() -> None:
    cfg = json.loads((ROOT / "results" / "final_configs.json").read_text())["models"]["lr_no_momentum"]
    f = pd.read_csv(ROOT / "data" / "processed" / "features_w30_90.csv", parse_dates=["date"])
    m = pd.read_csv(ROOT / "data" / "processed" / "clean" / "matches.csv").set_index("match_id").loc[f.match_id]
    f = add_feature(f, m)
    masks = list(fold_masks(f.match_id, event_end_dates()))
    y = f.a_wins.to_numpy()

    print("Majors per fold and how much earlier-Major history they have:")
    for i, (tr, te) in enumerate(masks, 1):
        mj = te & f.is_major.to_numpy()
        trm = tr & f.is_major.to_numpy() & (f.bigstage_diff != 0).to_numpy()
        print(f"  fold {i}: {mj.sum():3d} Major matches to predict; "
              f"{trm.sum():3d} training Major matches with a non-zero feature")

    base_cols = cfg["features"]
    preds = {}
    coefs = []
    for name, cols in (("LR", base_cols), ("LR + big-stage", base_cols + ["bigstage_diff"])):
        p = np.full(len(f), np.nan)
        for tr, te in masks:
            model = fit("lr", cfg["params"], f.loc[tr, cols], f.a_wins[tr])
            p[te] = predict(model, f.loc[te, cols])
            if "bigstage_diff" in cols:
                coefs.append(model.named_steps["logisticregression"].coef_[0][-1])
        preds[name] = p

    idx = np.concatenate([np.where(te)[0] for _, te in masks])
    major_idx = idx[f.is_major.to_numpy()[idx]]
    for label, ix in (("All CV matches", idx), ("Major matches only", major_idx)):
        print(f"\n===== {label} (n={len(ix)}) =====")
        for name, p in preds.items():
            r = metrics(y[ix], p[ix])
            print(f"  {name:15s} accuracy {r['accuracy']:.4f}  Brier {r['brier']:.4f}  log loss {r['log_loss']:.4f}")
        bs = paired_bootstrap(y[ix], preds["LR + big-stage"][ix], preds["LR"][ix], "brier")
        mc = mcnemar_test(y[ix], preds["LR + big-stage"][ix], preds["LR"][ix])
        print(f"  big-stage vs base: Brier diff {bs['diff']:+.4f} [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}], "
              f"p = {bs['p_value']:.3f}; accuracy diff {mc['acc_diff']:+.4f}, McNemar p = {mc['p_value']:.3f}")
    print(f"\nStandardized coefficient of bigstage_diff per fold: {np.round(coefs, 3).tolist()} "
          f"(0 means the model ignored it)")


if __name__ == "__main__":
    main()
