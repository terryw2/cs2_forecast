"""Metrics, significance tests (McNemar, paired bootstrap) and calibration plots shared by all scripts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from statsmodels.stats.contingency_tables import mcnemar

EPS = 1e-6


def metrics(y, p) -> dict:
    """Accuracy, Brier score, and log loss for probabilities p that team A wins."""
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return {
        "n": len(y),
        "accuracy": accuracy_score(y, p >= 0.5),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
    }


def mcnemar_test(y, p1, p2) -> dict:
    """McNemar test on paired correctness of two models (accuracy comparison)."""
    y = np.asarray(y).astype(bool)
    c1 = (np.asarray(p1) >= 0.5) == y
    c2 = (np.asarray(p2) >= 0.5) == y
    b = int((c1 & ~c2).sum())
    c = int((~c1 & c2).sum())
    res = mcnemar([[0, b], [c, 0]], exact=(b + c) < 25, correction=True)
    return {"acc_diff": c1.mean() - c2.mean(), "m1_only": b, "m2_only": c, "p_value": float(res.pvalue)}


def paired_bootstrap(y, p1, p2, metric: str = "brier", n_boot: int = 5000, seed: int = 0) -> dict:
    """Bootstrap the difference metric(p1) - metric(p2) over matches."""
    y = np.asarray(y)
    p1 = np.clip(np.asarray(p1, dtype=float), EPS, 1 - EPS)
    p2 = np.clip(np.asarray(p2, dtype=float), EPS, 1 - EPS)

    def per_match(p):
        if metric == "brier":
            return (p - y) ** 2
        if metric == "log_loss":
            return -(y * np.log(p) + (1 - y) * np.log(1 - p))
        if metric == "accuracy":
            return ((p >= 0.5) == y).astype(float)
        raise ValueError(metric)

    d = per_match(p1) - per_match(p2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_val = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"metric": metric, "diff": d.mean(), "ci_low": lo, "ci_high": hi, "p_value": min(1.0, p_val)}


def calibration_plot(y, probs: dict, path: Path, title: str, n_bins: int = 10) -> None:
    """Reliability diagram: predicted probability vs observed win rate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="perfect calibration")
    bins = np.linspace(0, 1, n_bins + 1)
    for name, p in probs.items():
        p = np.asarray(p)
        which = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
        df = pd.DataFrame({"b": which, "p": p, "y": y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        df = df[df.n >= 5]
        ax.plot(df.p, df.y, marker="o", label=name)
    ax.set_xlabel("Predicted P(team A wins)")
    ax.set_ylabel("Observed win rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
