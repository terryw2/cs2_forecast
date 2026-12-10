"""Leakage and sanity checks: future-tamper test, missing values, and single-feature AUCs on train.
Usage: py src/check_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CONTEXT, MOMENTUM, OUT, STATIC, build, load_clean

FEATS = STATIC + MOMENTUM + CONTEXT


def tamper_test(n_cutoffs: int = 6, seed: int = 0) -> None:
    m, maps_long, ps = load_clean()
    base = build(m, maps_long, ps, verbose=False).set_index("match_id")
    rng = np.random.default_rng(seed)
    cutoffs = m.sort_values("date").date.iloc[np.linspace(300, len(m) - 50, n_cutoffs).astype(int)]
    total, worst = 0, 0.0
    for t in cutoffs:
        m2, mp2, ps2 = m.copy(), maps_long.copy(), ps.copy()
        fut = m2.date >= t
        m2.loc[fut, "a_wins"] = rng.integers(0, 2, fut.sum())
        fm = mp2.date >= t
        mp2.loc[fm, "won"] = rng.integers(0, 2, fm.sum())
        fp = ps2.date >= t
        ps2.loc[fp, "rating"] = rng.uniform(0.3, 2.0, fp.sum())
        new = build(m2, mp2, ps2, verbose=False).set_index("match_id")
        ids = m.loc[m.date == t, "match_id"]
        diff = (new.loc[ids, FEATS] - base.loc[ids, FEATS]).abs().to_numpy().max()
        # Control: matches strictly after the cutoff SHOULD change (proves the test has power)
        later = m.loc[m.date > t, "match_id"]
        changed = ((new.loc[later, FEATS] - base.loc[later, FEATS]).abs().max(axis=1) > 1e-9).mean()
        total += len(ids)
        worst = max(worst, diff)
        print(f"  cutoff {t}: {len(ids)} match(es) at cutoff, max feature change {diff:.2e}; "
              f"{changed:.0%} of later matches changed (control)")
    print(f"  => {total} matches checked, max change {worst:.2e}  ->", "PASS" if worst < 1e-9 else "FAIL (LEAKAGE)")


def main() -> None:
    f = pd.read_csv(OUT, parse_dates=["date"])
    print("1) Future-tamper leakage test")
    tamper_test()

    print("\n2) Missing / infinite values:", int(f[FEATS].isna().sum().sum()),
          "/", int(np.isinf(f[FEATS].to_numpy()).sum()))

    tr = f[f.split == "train"]
    print("\n3) Matches by amount of history (min prior matches of the two teams):")
    mn = f[["a_n_prior", "b_n_prior"]].min(axis=1)
    print(pd.crosstab(f.split, pd.cut(mn, [-1, 0, 4, 9, 1000], labels=["0", "1-4", "5-9", "10+"])).to_string())

    print("\n4) Single-feature strength on TRAIN only (AUC of feature alone; 0.5 = useless)")
    rows = []
    for c in FEATS:
        if tr[c].nunique() < 2:
            continue
        auc = roc_auc_score(tr.a_wins, tr[c])
        grp = "static" if c in STATIC else "momentum" if c in MOMENTUM else "context"
        rows.append({"feature": c, "group": grp, "train_auc": auc, "corr_with_elo_diff": tr[c].corr(tr.elo_diff)})
    print(pd.DataFrame(rows).sort_values("train_auc", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
