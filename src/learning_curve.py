"""Learning curve and power analysis: would more data help, and how many test matches would a significant result need?
Usage: py src/learning_curve.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import metrics
from models import fit, predict

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 441


def main() -> None:
    cfg = json.loads((RES / "final_configs.json").read_text())["models"]
    f = pd.read_csv(ROOT / "data" / "processed" / "features_w30_90.csv", parse_dates=["date"])
    m = pd.read_csv(ROOT / "data" / "processed" / "clean" / "matches.csv").set_index("match_id").loc[f.match_id]
    f["rank_x"] = np.log(m.b_team_hltv_rank.to_numpy() / m.a_team_hltv_rank.to_numpy())
    tr_all, va = f[f.split == "train"], f[f.split == "val"]
    yv = va.a_wins

    def score(train: pd.DataFrame) -> dict:
        out = {"n_train": len(train)}
        for key in ("lr_no_momentum", "rf_no_momentum"):
            c = cfg[key]
            t = train[train[["a_n_prior", "b_n_prior"]].min(axis=1) >= c["min_history"]]
            r = metrics(yv, predict(fit(c["kind"], c["params"], t[c["features"]], t.a_wins), va[c["features"]]))
            out[f"{key}_acc"], out[f"{key}_brier"] = r["accuracy"], r["brier"]
        lr = LogisticRegression().fit(train[["rank_x"]], train.a_wins)
        r = metrics(yv, lr.predict_proba(va[["rank_x"]])[:, 1])
        out["rank_acc"], out["rank_brier"] = r["accuracy"], r["brier"]
        return out

    rows = []
    end = tr_all.date.max()
    for months in (2, 4, 6, 9, 12):
        t = tr_all[tr_all.date > end - pd.DateOffset(months=months)]
        rows.append({"scheme": f"last {months} months", **score(t)})
    rng = np.random.default_rng(SEED)
    for frac in (0.25, 0.5, 0.75, 1.0):
        reps = [score(tr_all.sample(frac=frac, random_state=int(rng.integers(1e9)))) for _ in range(5 if frac < 1 else 1)]
        rows.append({"scheme": f"random {int(frac * 100)}% of 2025", **pd.DataFrame(reps).mean().to_dict()})
    lc = pd.DataFrame(rows)
    print("===== Learning curve: train on 2025 subsets, evaluate on 2026 H1 (n=424) =====")
    print(lc.round(4).to_string(index=False))
    lc.to_csv(RES / "learning_curve.csv", index=False)

    from tune import event_end_dates, fold_masks
    ends = event_end_dates()
    masks = list(fold_masks(f.match_id, ends))
    idx = np.concatenate([np.where(te)[0] for _, te in masks])
    y = f.a_wins.to_numpy()
    p_lr = np.full(len(f), np.nan)
    p_rank = np.full(len(f), np.nan)
    c = cfg["lr_no_momentum"]
    for tr, te in masks:
        p_lr[te] = predict(fit(c["kind"], c["params"], f.loc[tr, c["features"]], f.a_wins[tr]), f.loc[te, c["features"]])
        p_rank[te] = LogisticRegression().fit(f.loc[tr, ["rank_x"]], f.a_wins[tr]).predict_proba(f.loc[te, ["rank_x"]])[:, 1]
    d_brier = (p_lr[idx] - y[idx]) ** 2 - (p_rank[idx] - y[idx]) ** 2
    c_lr = (p_lr[idx] >= .5) == y[idx]
    c_rk = (p_rank[idx] >= .5) == y[idx]
    d_acc = c_lr.astype(float) - c_rk.astype(float)
    z = 1.96 + 0.84
    print("\n===== Sample size for a significant LR-vs-rank difference (alpha .05, power .8) =====")
    for name, d in (("Brier", d_brier), ("accuracy", d_acc)):
        need = int(np.ceil((z * d.std(ddof=1) / abs(d.mean())) ** 2))
        print(f"{name:9s}: observed diff {d.mean():+.4f} per match (sd {d.std(ddof=1):.3f}) "
              f"-> about {need:,} test matches needed (we have 314 test, 871 CV)")
    acc_se = np.sqrt(0.64 * 0.36 / 314)
    print(f"\n95% CI half-width of a single accuracy on 314 test matches: +/-{1.96 * acc_se:.1%}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rnd = lc[lc.scheme.str.startswith("random")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for col, lab in (("lr_no_momentum", "LR"), ("rf_no_momentum", "RF"), ("rank", "Rank logistic")):
        ax[0].plot(rnd.n_train, rnd[f"{col}_acc"] * 100, marker="o", label=lab)
        ax[1].plot(rnd.n_train, rnd[f"{col}_brier"], marker="o", label=lab)
    ax[0].set_ylabel("Validation accuracy (%)")
    ax[1].set_ylabel("Validation Brier (lower is better)")
    for a in ax:
        a.set_xlabel("Training matches (random subsets of 2025)")
        a.legend()
    fig.suptitle("Learning curve (evaluated on 2026 Jan–Jun)")
    fig.tight_layout()
    fig.savefig(RES / "figures" / "learning_curve.png", dpi=150)
    print("\nSaved results/learning_curve.csv, figures/learning_curve.png")


if __name__ == "__main__":
    main()
