"""Rolling-origin CV (2025Q3-2026Q2) to tune Elo, momentum windows and models; writes results/final_configs.json.
Usage: py src/tune.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import run_elo
from evaluate import metrics
from features import CONTEXT, MOMENTUM, STATIC, build, load_clean
from models import fit, predict

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TUNE = RES / "tuning"
FOLDS = [("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31"),
         ("2026-01-01", "2026-03-31"), ("2026-04-01", "2026-06-30")]
WINDOWS = [(14, 60), (30, 90), (60, 120)]

LR_GRID = [{"C": c} for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]
RF_GRID = [{"n_estimators": 300, "max_depth": d, "min_samples_leaf": l, "max_features": f}
           for d, l, f in product((4, 6, None), (20, 50), ("sqrt", 0.5))]
HGB_GRID = [{"learning_rate": lr, "max_depth": d, "max_iter": it, "l2_regularization": l2, "min_samples_leaf": 40}
            for lr, d, it, l2 in product((0.03, 0.1), (2, 3), (100, 300), (0.0, 1.0))]
GRIDS = {"lr": LR_GRID, "rf": RF_GRID, "hgb": HGB_GRID}
MIN_HISTORY = (0, 5)


def event_end_dates() -> pd.Series:
    m = pd.read_csv(ROOT / "data" / "processed" / "clean" / "matches.csv")
    ev = pd.concat([pd.read_csv(ROOT / "data" / "processed" / f"events_selected_{y}.csv") for y in (2025, 2026)])
    end = m.merge(ev[["event_id", "end"]].rename(columns={"event_id": "event_list_id"}), on="event_list_id")
    return end.set_index("match_id")["end"].pipe(pd.to_datetime)


def fold_masks(match_ids: pd.Series, ends: pd.Series):
    e = ends.loc[match_ids].to_numpy()
    for lo, hi in FOLDS:
        lo, hi = np.datetime64(lo), np.datetime64(hi)
        yield e < lo, (e >= lo) & (e <= hi)


def cv_score_probs(y: np.ndarray, p: np.ndarray, masks) -> dict:
    idx = np.concatenate([np.where(te)[0] for _, te in masks])
    return metrics(y[idx], p[idx])


def stage_elo(m, maps_long, ends) -> dict:
    print("=== Stage 1: Elo ===", flush=True)
    masks = list(fold_masks(m.match_id, ends))
    y = m.a_wins.to_numpy()
    rows = []
    grid = [dict(mode="map", k=k, init_c=c, mov=mv) for k, c, mv in product((8, 12, 16, 24), (0, 50, 100, 150, 200), (False, True))]
    grid += [dict(mode="match", k=k, init_c=c, mov=False) for k, c in product((16, 24, 32, 40), (0, 50, 100, 150, 200))]
    for g in grid:
        e = run_elo(m, maps_long, **g).set_index("match_id").loc[m.match_id]
        rows.append({**g, **cv_score_probs(y, e.p_elo.to_numpy(), masks)})
    df = pd.DataFrame(rows).sort_values("log_loss")
    df.to_csv(TUNE / "elo_cv.csv", index=False)
    base = df[(df["mode"] == "map") & (df.k == 12) & (df.init_c == 0) & (~df.mov)].iloc[0]
    print(df.head(6).round(4).to_string(index=False))
    print(f"(step-3 Elo, map K=12 start 1500: CV acc {base.accuracy:.4f}, log loss {base.log_loss:.4f})")
    best = df.iloc[0]
    return {"mode": best["mode"], "k": float(best.k), "init_c": float(best.init_c), "mov": bool(best.mov)}


def stage_models(feature_frames: dict, ends) -> pd.DataFrame:
    print("\n=== Stages 2-3: momentum windows x models x cold-start filter ===", flush=True)
    rows = []
    for (w, f) in feature_frames.items():
        y = f.a_wins.to_numpy()
        masks = list(fold_masks(f.match_id, ends))
        min_prior = f[["a_n_prior", "b_n_prior"]].min(axis=1).to_numpy()
        for fs, cols in (("no_momentum", STATIC + CONTEXT), ("with_momentum", STATIC + MOMENTUM + CONTEXT)):
            if fs == "no_momentum" and w != WINDOWS[1]:
                continue
            for kind, grid in GRIDS.items():
                for mh, params in product(MIN_HISTORY, grid):
                    t0 = time.time()
                    p = np.full(len(f), np.nan)
                    for tr, te in masks:
                        trm = tr & (min_prior >= mh)
                        model = fit(kind, params, f.loc[trm, cols], f.a_wins[trm])
                        p[te] = predict(model, f.loc[te, cols])
                    s = cv_score_probs(y, p, masks)
                    per_fold = [metrics(y[te], p[te])["log_loss"] for _, te in masks]
                    rows.append({"model": kind, "features": fs, "window": f"{w[0]}/{w[1]}", "min_history": mh,
                                 "params": json.dumps(params), **s,
                                 **{f"fold{i + 1}_log_loss": v for i, v in enumerate(per_fold)}})
                print(f"  window {w}, {fs:13s}: {len(rows)} configs scored", flush=True)
    return pd.DataFrame(rows).sort_values("log_loss")


def main() -> None:
    TUNE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, maps_long, ps = load_clean()
    m = m.sort_values(["date", "match_id"]).reset_index(drop=True)
    ends = event_end_dates()

    elo_cfg = stage_elo(m, maps_long, ends)
    print("Best Elo:", elo_cfg, flush=True)

    frames = {}
    for w in WINDOWS:
        f = build(m, maps_long, ps, verbose=False, recent=w[0], prior_end=w[1], elo_kwargs=elo_cfg)
        f.to_csv(ROOT / "data" / "processed" / f"features_w{w[0]}_{w[1]}.csv", index=False)
        frames[w] = f
        print(f"built features for window {w}", flush=True)

    res = stage_models(frames, ends)
    res.to_csv(TUNE / "models_cv.csv", index=False)

    best = res.groupby(["model", "features"], as_index=False).first().sort_values("log_loss")
    print("\n===== BEST PER MODEL x FEATURE SET (pooled CV over 4 quarters, n = %d) =====" % best.n.iloc[0])
    print(best[["model", "features", "window", "min_history", "params", "accuracy", "brier", "log_loss"]]
          .round(4).to_string(index=False))
    best.to_csv(TUNE / "best_per_model.csv", index=False)

    final = {"elo": elo_cfg, "models": {}}
    for r in best.itertuples():
        final["models"][f"{r.model}_{r.features}"] = {
            "kind": r.model, "features": STATIC + CONTEXT if r.features == "no_momentum" else STATIC + MOMENTUM + CONTEXT,
            "window": r.window, "min_history": int(r.min_history), "params": json.loads(r.params)}
    (RES / "final_configs.json").write_text(json.dumps(final, indent=2))
    print(f"\nSaved results/final_configs.json  (total {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
