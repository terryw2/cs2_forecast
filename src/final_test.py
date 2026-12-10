"""One-time evaluation on the held-out test split, following results/TEST_PLAN.md.
Usage: py src/final_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import calibration_plot, mcnemar_test, metrics, paired_bootstrap
from models import fit, predict

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

LABELS = {"lr_no_momentum": "LR, no momentum", "lr_with_momentum": "LR, with momentum",
          "rf_no_momentum": "RF, no momentum", "rf_with_momentum": "RF, with momentum"}


def main() -> None:
    cfg = json.loads((RES / "final_configs.json").read_text())
    frames = {w: pd.read_csv(ROOT / "data" / "processed" / f"features_w{w.replace('/', '_')}.csv")
              for w in ("14/60", "30/90", "60/120")}
    ref = frames["30/90"]
    fit_mask = ref.split.isin(["train", "val"]).to_numpy()
    test_mask = (ref.split == "test").to_numpy()
    y = ref.a_wins.to_numpy()
    yt = y[test_mask]
    print(f"Refit on {fit_mask.sum()} matches (train + val); test on {test_mask.sum()} matches")

    m = pd.read_csv(ROOT / "data" / "processed" / "clean" / "matches.csv").set_index("match_id").loc[ref.match_id]
    preds = {}
    preds["Higher HLTV rank"] = (m.a_team_hltv_rank < m.b_team_hltv_rank).astype(float).to_numpy()
    x = np.log(m.b_team_hltv_rank / m.a_team_hltv_rank).to_numpy().reshape(-1, 1)
    preds["Rank logistic"] = LogisticRegression().fit(x[fit_mask], y[fit_mask]).predict_proba(x)[:, 1]
    preds["Elo (tuned)"] = ref.p_elo.to_numpy()

    for key in ("lr_no_momentum", "lr_with_momentum", "rf_no_momentum", "rf_with_momentum"):
        c = cfg["models"][key]
        f = frames[c["window"]].set_index("match_id").loc[ref.match_id].reset_index()
        min_prior = f[["a_n_prior", "b_n_prior"]].min(axis=1).to_numpy()
        trm = fit_mask & (min_prior >= c["min_history"])
        model = fit(c["kind"], c["params"], f.loc[trm, c["features"]], f.a_wins[trm])
        preds[LABELS[key]] = predict(model, f[c["features"]])

    rows = []
    for name, p in preds.items():
        r = metrics(yt, p[test_mask])
        if name == "Higher HLTV rank":
            r["brier"] = r["log_loss"] = np.nan
        rows.append({"model": name, **r})
    table = pd.DataFrame(rows)
    print(f"\n===== FINAL TEST RESULTS (2026 Jul–Nov, n={len(yt)}) =====")
    print(table.round(4).to_string(index=False))

    pairs = [("H1", "LR, no momentum", "Rank logistic"),
             ("H2", "LR, with momentum", "LR, no momentum"),
             ("H2", "RF, with momentum", "RF, no momentum"),
             ("H3", "LR, no momentum", "Elo (tuned)"),
             ("extra", "RF, no momentum", "Rank logistic"),
             ("extra", "Elo (tuned)", "Rank logistic"),
             ("extra", "LR, no momentum", "Higher HLTV rank")]
    tests = []
    for h, a, b in pairs:
        mc = mcnemar_test(yt, preds[a][test_mask], preds[b][test_mask])
        row = {"hypothesis": h, "comparison": f"{a} vs {b}", "acc_diff": mc["acc_diff"],
               "mcnemar_p": mc["p_value"], "a_only_correct": mc["m1_only"], "b_only_correct": mc["m2_only"]}
        if b != "Higher HLTV rank":
            bs = paired_bootstrap(yt, preds[a][test_mask], preds[b][test_mask], "brier")
            row.update(brier_diff=bs["diff"], ci_low=bs["ci_low"], ci_high=bs["ci_high"], bootstrap_p=bs["p_value"])
        tests.append(row)
    tests = pd.DataFrame(tests)
    print("\nPre-registered tests (brier_diff < 0 means the first model is better; Bonferroni level 0.0125):")
    print(tests.round(4).to_string(index=False))

    out = ref.loc[test_mask, ["match_id", "date", "event_name", "format", "a_team", "b_team", "a_wins"]].copy()
    for name, p in preds.items():
        out[f"p_{name}"] = p[test_mask]
    print("\nAccuracy by format (test):")
    print(out.groupby("format").apply(lambda g: pd.Series(
        {"n": len(g), **{n: ((g[f"p_{n}"] >= 0.5) == g.a_wins).mean() for n in
                         ("Higher HLTV rank", "Elo (tuned)", "LR, no momentum", "LR, with momentum")}}),
        include_groups=False).round(3).to_string())
    best = out["p_LR, no momentum"]
    conf = np.maximum(best, 1 - best)
    print("\nLR (no momentum) accuracy by confidence (test):")
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
        s = (conf >= lo) & (conf < hi)
        print(f"  {lo:.0%}-{min(hi, 1):.0%}: n={s.sum():3d}  accuracy {((best[s] >= 0.5) == out.a_wins[s]).mean():.3f}")

    table.to_csv(RES / "test_results.csv", index=False)
    tests.to_csv(RES / "test_significance.csv", index=False)
    out.to_csv(RES / "predictions_test.csv", index=False)
    calibration_plot(yt, {"Rank logistic": preds["Rank logistic"][test_mask], "Elo (tuned)": preds["Elo (tuned)"][test_mask],
                          "LR, no momentum": preds["LR, no momentum"][test_mask]},
                     FIG / "test_calibration.png", "Calibration on test (2026 Jul–Nov)", n_bins=8)
    _bars(table, FIG / "test_results.png")
    print("\nSaved results/test_results.csv, test_significance.csv, predictions_test.csv, figures/test_*.png")


def _bars(table: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = table.iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].barh(t.model, t.accuracy * 100, color="#4C72B0")
    axes[0].set_xlim(50, max(75, t.accuracy.max() * 100 + 2))
    axes[0].set_xlabel("Accuracy (%)")
    for i, v in enumerate(t.accuracy):
        axes[0].text(v * 100 + 0.3, i, f"{v * 100:.1f}", va="center", fontsize=8)
    t2 = t.dropna(subset=["brier"])
    axes[1].barh(t2.model, t2.brier, color="#DD8452")
    axes[1].set_xlim(t2.brier.min() - 0.01, t2.brier.max() + 0.005)
    axes[1].set_xlabel("Brier score (lower is better)")
    for i, v in enumerate(t2.brier):
        axes[1].text(v + 0.0005, i, f"{v:.3f}", va="center", fontsize=8)
    fig.suptitle(f"Held-out test results (2026 Jul–Nov, n={int(table.n.iloc[0])})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
