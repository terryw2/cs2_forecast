"""Feature ablation for the final LR: add feature groups one at a time, then drop each group.
Usage: py src/ablation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import metrics, paired_bootstrap
from features import MOMENTUM
from models import fit, predict
from tune import event_end_dates, fold_masks

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

GROUPS = {
    "HLTV rank": ["rank_logdiff"],
    "Elo": ["elo_diff"],
    "Win rates": ["winrate_diff", "map_winrate_diff"],
    "Player rating": ["player_rating_diff"],
    "Experience + roster + format": ["experience_diff", "lineup_change_diff", "fmt_bo1", "fmt_bo5"],
    "Momentum": MOMENTUM,
}


def score(f: pd.DataFrame, cols: list[str], masks, params: dict) -> tuple[np.ndarray, np.ndarray]:
    p = np.full(len(f), np.nan)
    for tr, te in masks:
        p[te] = predict(fit("lr", params, f.loc[tr, cols], f.a_wins[tr]), f.loc[te, cols])
    test = f.split == "test"
    trval = ~test
    p_test = predict(fit("lr", params, f.loc[trval, cols], f.a_wins[trval]), f.loc[test, cols])
    return p, p_test


def main() -> None:
    params = json.loads((RES / "final_configs.json").read_text())["models"]["lr_no_momentum"]["params"]
    f = pd.read_csv(ROOT / "data" / "processed" / "features_w30_90.csv")
    masks = list(fold_masks(f.match_id, event_end_dates()))
    idx = np.concatenate([np.where(te)[0] for _, te in masks])
    y, y_test = f.a_wins.to_numpy()[idx], f.a_wins[f.split == "test"].to_numpy()

    runs, cols = [], []
    for name, g in GROUPS.items():
        cols = cols + g
        runs.append(("+ " + name, list(cols)))
    final = [c for c in cols if c not in MOMENTUM]
    for name, g in list(GROUPS.items())[:-1]:
        runs.append(("final minus " + name, [c for c in final if c not in g]))

    preds, rows = {}, []
    for name, c in runs:
        p, p_test = score(f, c, masks, params)
        preds[name] = p[idx]
        cv, te = metrics(y, p[idx]), metrics(y_test, p_test)
        rows.append({"setting": name, "n_features": len(c), "cv_accuracy": cv["accuracy"], "cv_brier": cv["brier"],
                     "cv_log_loss": cv["log_loss"], "test_accuracy": te["accuracy"], "test_brier": te["brier"]})
        print(f"{name:40s} done", flush=True)
    t = pd.DataFrame(rows)

    base = preds["+ Experience + roster + format"]
    t["cv_brier_vs_final"] = [paired_bootstrap(y, preds[s], base, "brier")["diff"] for s in t.setting]
    t["bootstrap_p_vs_final"] = [np.nan if s == "+ Experience + roster + format"
                                 else paired_bootstrap(y, preds[s], base, "brier")["p_value"] for s in t.setting]
    t["cv_brier_vs_rank_only"] = [paired_bootstrap(y, preds[s], preds["+ HLTV rank"], "brier")["diff"] for s in t.setting]

    pd.set_option("display.width", 220)
    print(f"\nRolling CV n={len(y)}, test n={len(y_test)} (final LR = '+ Experience + roster + format')")
    print(t.to_string(index=False, float_format="%.4f"))
    t.to_csv(RES / "ablation.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    add = t[t.setting.str.startswith("+")]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(range(len(add)), add.cv_brier, marker="o", label="rolling CV (n=%d)" % len(y))
    ax.plot(range(len(add)), add.test_brier, marker="s", ls="--", label="test (n=%d, exploratory)" % len(y_test))
    ax.set_xticks(range(len(add)), [s[2:] for s in add.setting], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("LR: adding feature groups one at a time")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "figures" / "ablation.png", dpi=150)
    print("Saved results/ablation.csv, results/figures/ablation.png")


if __name__ == "__main__":
    main()
