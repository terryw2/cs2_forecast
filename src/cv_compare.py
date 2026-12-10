"""Compare tuned models and baselines on the same rolling CV folds, with significance tests.
Usage: py src/cv_compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import mcnemar_test, metrics, paired_bootstrap
from models import fit, predict
from tune import fold_masks, event_end_dates

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main() -> None:
    cfg = json.loads((RES / "final_configs.json").read_text())
    ends = event_end_dates()
    frames = {w: pd.read_csv(ROOT / "data" / "processed" / f"features_w{w.replace('/', '_')}.csv")
              for w in {c["window"] for c in cfg["models"].values()} | {"30/90"}}
    ref = frames["30/90"]
    masks = list(fold_masks(ref.match_id, ends))
    test_idx = np.concatenate([np.where(te)[0] for _, te in masks])
    y = ref.a_wins.to_numpy()
    preds = {}

    m = pd.read_csv(ROOT / "data" / "processed" / "clean" / "matches.csv").set_index("match_id").loc[ref.match_id]
    preds["Higher HLTV rank"] = (m.a_team_hltv_rank < m.b_team_hltv_rank).astype(float).to_numpy()
    x = np.log(m.b_team_hltv_rank / m.a_team_hltv_rank).to_numpy().reshape(-1, 1)
    p = np.full(len(ref), np.nan)
    for tr, te in masks:
        p[te] = LogisticRegression().fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    preds["Rank logistic"] = p
    preds["Elo (tuned)"] = ref.p_elo.to_numpy()

    for name, c in cfg["models"].items():
        f = frames[c["window"]].set_index("match_id").loc[ref.match_id].reset_index()
        min_prior = f[["a_n_prior", "b_n_prior"]].min(axis=1).to_numpy()
        p = np.full(len(f), np.nan)
        for tr, te in masks:
            trm = tr & (min_prior >= c["min_history"])
            p[te] = predict(fit(c["kind"], c["params"], f.loc[trm, c["features"]], f.a_wins[trm]), f.loc[te, c["features"]])
        preds[name] = p

    yt = y[test_idx]
    rows = []
    for name, p in preds.items():
        r = metrics(yt, p[test_idx])
        if name == "Higher HLTV rank":
            r["brier"] = r["log_loss"] = np.nan
        rows.append({"model": name, **r})
    table = pd.DataFrame(rows)
    print(f"===== Rolling CV, 4 quarters 2025Q3-2026Q2 (n={len(yt)}) =====")
    print(table.round(4).to_string(index=False))

    pairs = [("rf_no_momentum", "Rank logistic"), ("lr_no_momentum", "Rank logistic"),
             ("rf_with_momentum", "Rank logistic"), ("lr_with_momentum", "Rank logistic"),
             ("lr_no_momentum", "Elo (tuned)"), ("Elo (tuned)", "Rank logistic"),
             ("lr_with_momentum", "lr_no_momentum"), ("rf_with_momentum", "rf_no_momentum"),
             ("hgb_with_momentum", "hgb_no_momentum"), ("rf_no_momentum", "lr_no_momentum")]
    tests = []
    for a, b in pairs:
        mc = mcnemar_test(yt, preds[a][test_idx], preds[b][test_idx])
        bs = paired_bootstrap(yt, preds[a][test_idx], preds[b][test_idx], "brier")
        tests.append({"comparison": f"{a} vs {b}", "acc_diff": mc["acc_diff"], "mcnemar_p": mc["p_value"],
                      "brier_diff": bs["diff"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"],
                      "bootstrap_p": bs["p_value"]})
    tests = pd.DataFrame(tests)
    print("\nPaired tests (brier_diff < 0 means the first model is better):")
    print(tests.round(4).to_string(index=False))
    table.to_csv(RES / "tuning" / "cv_comparison.csv", index=False)
    tests.to_csv(RES / "tuning" / "cv_significance.csv", index=False)


if __name__ == "__main__":
    main()
