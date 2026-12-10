"""Logistic regression and random forest with symmetric training, tuned on the validation split.
Usage: py src/models.py
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import calibration_plot, mcnemar_test, metrics, paired_bootstrap
from features import CONTEXT, MOMENTUM, OUT as FEATURES_CSV, STATIC

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 441
NON_DIFF = ["fmt_bo1", "fmt_bo5"]          # not negated when teams are swapped

FEATURE_SETS = {
    "no_momentum": STATIC + CONTEXT,
    "with_momentum": STATIC + MOMENTUM + CONTEXT,
}
LR_GRID = [{"C": c} for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
RF_GRID = [{"max_depth": d, "min_samples_leaf": l, "max_features": f}
           for d, l, f in product((3, 5, 8, None), (5, 20, 50), ("sqrt", 0.5))]


def swap(X: pd.DataFrame) -> pd.DataFrame:
    Xs = -X.copy()
    for c in NON_DIFF:
        if c in Xs:
            Xs[c] = X[c]
    return Xs


def make_model(kind: str, params: dict):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], fit_intercept=False, max_iter=5000))
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(random_state=SEED, early_stopping=False, **params)
    return RandomForestClassifier(n_estimators=params.get("n_estimators", 500), random_state=SEED, n_jobs=-1,
                                  **{k: v for k, v in params.items() if k != "n_estimators"})


def fit(kind: str, params: dict, X: pd.DataFrame, y: pd.Series):
    Xa = pd.concat([X, swap(X)], ignore_index=True)
    ya = pd.concat([y, 1 - y], ignore_index=True)
    return make_model(kind, params).fit(Xa, ya)


def predict(model, X: pd.DataFrame) -> np.ndarray:
    return 0.5 * (model.predict_proba(X)[:, 1] + 1 - model.predict_proba(swap(X))[:, 1])


def main() -> None:
    f = pd.read_csv(FEATURES_CSV, parse_dates=["date"])
    base = pd.read_csv(RES / "predictions_baselines.csv")[["match_id", "p_rank_hltv", "p_rank_logit", "p_elo"]]
    f = f.drop(columns=["p_elo"]).merge(base, on="match_id")
    tr, va = f[f.split == "train"], f[f.split == "val"]
    y_tr, y_va = tr.a_wins, va.a_wins

    configs, preds, rows = {}, va[["match_id", "a_wins", "p_rank_hltv", "p_rank_logit", "p_elo"]].copy(), []
    for kind, grid in (("lr", LR_GRID), ("rf", RF_GRID)):
        for fs, cols in FEATURE_SETS.items():
            name = f"{kind}_{fs}"
            search = []
            for params in grid:
                p = predict(fit(kind, params, tr[cols], y_tr), va[cols])
                search.append({"params": params, **metrics(y_va, p)})
            best = min(search, key=lambda r: r["log_loss"])
            configs[name] = {"kind": kind, "features": cols, "params": best["params"]}
            model = fit(kind, best["params"], tr[cols], y_tr)
            preds[f"p_{name}"] = predict(model, va[cols])
            print(f"{name:22s} best {best['params']}  val acc {best['accuracy']:.4f}  "
                  f"brier {best['brier']:.4f}  logloss {best['log_loss']:.4f}", flush=True)
            if name == "lr_with_momentum":
                lr = model.named_steps["logisticregression"]
                coef = pd.DataFrame({"feature": cols, "coef_std": lr.coef_[0]}).sort_values("coef_std", key=abs, ascending=False)
            if name == "rf_with_momentum":
                pi = permutation_importance(model, va[cols], y_va, scoring="neg_log_loss", n_repeats=20, random_state=SEED)
                imp = pd.DataFrame({"feature": cols, "importance": pi.importances_mean, "std": pi.importances_std}) \
                        .sort_values("importance", ascending=False)

    models = [("Higher HLTV rank", "p_rank_hltv"), ("Rank logistic", "p_rank_logit"), ("Elo", "p_elo"),
              ("LR, no momentum", "p_lr_no_momentum"), ("LR, with momentum", "p_lr_with_momentum"),
              ("RF, no momentum", "p_rf_no_momentum"), ("RF, with momentum", "p_rf_with_momentum")]
    for label, col in models:
        r = metrics(preds.a_wins, preds[col])
        if col == "p_rank_hltv":
            r["brier"] = r["log_loss"] = np.nan
        rows.append({"model": label, **r})
    table = pd.DataFrame(rows)
    print(f"\n===== VALIDATION (n={len(va)}) — hyperparameters chosen on this split, so slightly optimistic =====")
    print(table.round(4).to_string(index=False))

    y = preds.a_wins.to_numpy()
    tests = []
    pairs = [("LR, with momentum", "LR, no momentum"), ("RF, with momentum", "RF, no momentum"),
             ("LR, no momentum", "Rank logistic"), ("LR, with momentum", "Rank logistic"),
             ("RF, no momentum", "Rank logistic"), ("RF, with momentum", "Rank logistic"),
             ("LR, no momentum", "Elo"), ("LR, no momentum", "RF, no momentum")]
    lookup = dict(models)
    for a, b in pairs:
        pa, pb = preds[lookup[a]], preds[lookup[b]]
        mc = mcnemar_test(y, pa, pb)
        bs = paired_bootstrap(y, pa, pb, "brier")
        tests.append({"comparison": f"{a} vs {b}", "acc_diff": mc["acc_diff"], "mcnemar_p": mc["p_value"],
                      "brier_diff": bs["diff"], "brier_ci_low": bs["ci_low"], "brier_ci_high": bs["ci_high"],
                      "bootstrap_p": bs["p_value"]})
    tests = pd.DataFrame(tests)
    print("\nPaired tests on validation (brier_diff < 0 means the first model is better):")
    print(tests.round(4).to_string(index=False))

    print("\nLR (with momentum) standardized coefficients:")
    print(coef.round(3).to_string(index=False))
    print("\nRF (with momentum) permutation importance on validation (drop in -log loss):")
    print(imp.round(4).to_string(index=False))

    RES.mkdir(exist_ok=True)
    table.to_csv(RES / "models_val.csv", index=False)
    tests.to_csv(RES / "significance_val.csv", index=False)
    preds.to_csv(RES / "predictions_val_models.csv", index=False)
    coef.to_csv(RES / "lr_coefficients.csv", index=False)
    imp.to_csv(RES / "rf_importance.csv", index=False)
    (RES / "model_configs.json").write_text(json.dumps(configs, indent=2, default=str))
    calibration_plot(y, {"Rank logistic": preds.p_rank_logit, "LR (no momentum)": preds.p_lr_no_momentum,
                         "RF (no momentum)": preds.p_rf_no_momentum},
                     RES / "figures" / "calibration_models_val.png", "Calibration on validation (2026 H1)")
    _bar_chart(table, RES / "figures" / "models_val.png")
    print("\nSaved results/models_val.csv, significance_val.csv, model_configs.json, figures/")


def _bar_chart(table: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    t = table.iloc[::-1]
    axes[0].barh(t.model, t.accuracy * 100, color="#4C72B0")
    axes[0].set_xlim(55, 72)
    axes[0].set_xlabel("Accuracy (%)")
    t2 = t.dropna(subset=["brier"])
    axes[1].barh(t2.model, t2.brier, color="#DD8452")
    axes[1].set_xlim(0.20, 0.23)
    axes[1].set_xlabel("Brier score (lower is better)")
    fig.suptitle("Validation results (2026 Jan–Jun)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
