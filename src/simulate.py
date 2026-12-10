"""Championship extension: exact title probabilities for the knockout brackets of the test events.
Usage: py src/simulate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import expected, series_prob
from features import load_clean, make_featurizer, pair_features
from models import fit, predict

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MAX_ROUNDS = 3
N_SIMS = 20_000


def third_place_ids(ev: pd.DataFrame) -> set:
    """Third-place deciders: not the final, both teams lost their previous match, neither plays again."""
    ev = ev.sort_values("date")
    final_id = ev.match_id.iloc[-1]
    out = set()
    for r in ev.itertuples():
        if r.match_id == final_id:
            continue
        ok = True
        for t in (r.a_team_id, r.b_team_id):
            tm = ev[(ev.a_team_id == t) | (ev.b_team_id == t)]
            before, after = tm[tm.date < r.date], tm[tm.date > r.date]
            if len(after) or not len(before):
                ok = False
                break
            p = before.iloc[-1]
            if (p.a_team_id == t) == bool(p.a_wins):
                ok = False
                break
        if ok:
            out.add(r.match_id)
    return out


def build_bracket(ev: pd.DataFrame) -> dict:
    ev = ev.sort_values("date")
    ev = ev[~ev.match_id.isin(third_place_ids(ev))]
    last_date = pd.concat([ev[["a_team_id", "date"]].set_axis(["team", "date"], axis=1),
                           ev[["b_team_id", "date"]].set_axis(["team", "date"], axis=1)]).groupby("team").date.max()

    def winner_loser(r):
        return (r.a_team_id, r.b_team_id) if r.a_wins else (r.b_team_id, r.a_team_id)

    def node(r, depth):
        kids = []
        for team in (r.a_team_id, r.b_team_id):
            before = ev[((ev.a_team_id == team) | (ev.b_team_id == team)) & (ev.date < r.date)]
            child = None
            if len(before) and depth < MAX_ROUNDS:
                prev = before.iloc[-1]
                w, l = winner_loser(prev)
                if w == team and last_date[l] == prev.date:
                    child = node(prev, depth + 1)
            kids.append(child if child else {"leaf": team})
        return {"match_id": r.match_id, "format": r.format, "date": r.date, "kids": kids}

    return node(ev.iloc[-1], 1)


def leaves(n):
    return [n["leaf"]] if "leaf" in n else leaves(n["kids"][0]) + leaves(n["kids"][1])


def matches_in(n):
    return [] if "leaf" in n else [n] + matches_in(n["kids"][0]) + matches_in(n["kids"][1])


def first_match_of(n, team):
    """Earliest bracket match the team plays (its entry point)."""
    ms = [x for x in matches_in(n) if team in leaves_direct(x)]
    return min(ms, key=lambda x: x["date"])


def leaves_direct(n):
    return set(leaves(n))


def title_probs(n, p_beats) -> dict:
    if "leaf" in n:
        return {n["leaf"]: 1.0}
    L, R = title_probs(n["kids"][0], p_beats), title_probs(n["kids"][1], p_beats)
    out = {}
    for t, pt in L.items():
        out[t] = pt * sum(pu * p_beats(t, u, n["format"]) for u, pu in R.items())
    for u, pu in R.items():
        out[u] = pu * sum(pt * (1 - p_beats(t, u, n["format"])) for t, pt in L.items())
    return out


def monte_carlo(n, p_beats, rng) -> str:
    if "leaf" in n:
        return n["leaf"]
    a, b = monte_carlo(n["kids"][0], p_beats, rng), monte_carlo(n["kids"][1], p_beats, rng)
    return a if rng.random() < p_beats(a, b, n["format"]) else b


def main() -> None:
    cfg = json.loads((RES / "final_configs.json").read_text())
    m, maps_long, ps = load_clean()
    mE, team_features = make_featurizer(m, maps_long, ps, 30, 90, cfg["elo"])
    mE = mE.set_index("match_id")
    names = pd.concat([m[["a_team_id", "a_team"]].set_axis(["id", "name"], axis=1),
                       m[["b_team_id", "b_team"]].set_axis(["id", "name"], axis=1)]).drop_duplicates("id").set_index("id").name

    feats = pd.read_csv(ROOT / "data" / "processed" / "features_w30_90.csv")
    fitm = feats.split.isin(["train", "val"])
    models = {}
    for key in ("lr_no_momentum", "rf_no_momentum"):
        c = cfg["models"][key]
        min_prior = feats[["a_n_prior", "b_n_prior"]].min(axis=1)
        trm = fitm & (min_prior >= c["min_history"])
        models[key] = (fit(c["kind"], c["params"], feats.loc[trm, c["features"]], feats.a_wins[trm]), c["features"])
    mm = m.set_index("match_id").loc[feats.match_id]
    x = np.log(mm.b_team_hltv_rank / mm.a_team_hltv_rank).to_numpy().reshape(-1, 1)
    rank_lr = LogisticRegression().fit(x[fitm.to_numpy()], feats.a_wins[fitm])

    rows, prob_rows, showcase = [], [], None
    test_events = m[m.split == "test"].groupby("event_list_id").date.min().sort_values().index
    for eid in test_events:
        ev = m[m.event_list_id == eid]
        tree = build_bracket(ev)
        teams = leaves(tree)
        champ = tree_winner = (lambda r: r.a_team_id if r.a_wins else r.b_team_id)(ev.sort_values("date").iloc[-1])
        t0 = min(x["date"] for x in matches_in(tree))
        rounds = len({x["match_id"] for x in matches_in(tree)})

        info = {}
        for t in teams:
            fm = mE.loc[first_match_of(tree, t)["match_id"]]
            side = "a" if fm.a_team_id == t else "b"
            info[t] = {"lineup": fm[f"{side}_team_lineup"], "rank": fm[f"{side}_team_hltv_rank"],
                       "elo": fm[f"elo_{side}"]}
            info[t]["feat"] = team_features(t, info[t]["lineup"], info[t]["rank"], info[t]["elo"], t0)

        cache = {}

        def p_model(key):
            model, cols = models[key]

            def p(t, u, fmt):
                k = (key, t, u, fmt)
                if k not in cache:
                    X = pd.DataFrame([pair_features(info[t]["feat"], info[u]["feat"], fmt)])[cols]
                    cache[k] = float(predict(model, X)[0])
                return cache[k]
            return p

        p_fns = {
            "Uniform": lambda t, u, fmt: 0.5,
            "Rank logistic": lambda t, u, fmt: float(rank_lr.predict_proba([[np.log(info[u]["rank"] / info[t]["rank"])]])[0, 1]),
            "Elo (tuned)": lambda t, u, fmt: series_prob(expected(info[t]["elo"], info[u]["elo"]), fmt),
            "LR, no momentum": p_model("lr_no_momentum"),
            "RF, no momentum": p_model("rf_no_momentum"),
        }
        ev_name = ev.event_list_name.iloc[0]
        for model_name, pf in p_fns.items():
            probs = title_probs(tree, pf)
            assert abs(sum(probs.values()) - 1) < 1e-9
            y = {t: float(t == champ) for t in teams}
            fav = max(probs, key=probs.get)
            rows.append({"event": ev_name, "model": model_name, "teams": len(teams), "matches": rounds,
                         "champion": names[champ], "p_champion": probs[champ],
                         "brier": sum((probs[t] - y[t]) ** 2 for t in teams),
                         "log_loss": -np.log(max(probs[champ], 1e-6)),
                         "favourite": names[fav], "favourite_won": fav == champ})
            for t in teams:
                prob_rows.append({"event": ev_name, "model": model_name, "team": names[t],
                                  "hltv_rank": info[t]["rank"], "p_title": probs[t], "won": t == champ})
        if showcase is None or len(teams) >= showcase[1]:
            showcase = (ev_name, len(teams))

    res = pd.DataFrame(rows)
    probs_df = pd.DataFrame(prob_rows)
    print("Reconstructed knockout brackets (test events):")
    print(res[res.model == "Uniform"][["event", "teams", "matches", "champion"]].to_string(index=False))

    summary = res.groupby("model").agg(events=("event", "size"), mean_brier=("brier", "mean"),
                                       mean_log_loss=("log_loss", "mean"), mean_p_champion=("p_champion", "mean"),
                                       favourite_won=("favourite_won", "sum")).sort_values("mean_brier")
    print(f"\n===== Championship prediction on {summary.events.iloc[0]} held-out tournaments =====")
    print(summary.round(4).to_string())

    piv = res.pivot(index="event", columns="model", values="brier")
    for a, b in (("LR, no momentum", "Rank logistic"), ("LR, no momentum", "Uniform"), ("Elo (tuned)", "Rank logistic")):
        d = piv[a] - piv[b]
        print(f"{a} vs {b}: better in {(d < 0).sum()}/{len(d)} events, mean Brier diff {d.mean():+.4f}")

    ev_name = showcase[0]
    ev = m[m.event_list_name == ev_name]
    print(f"\nMonte Carlo check ({N_SIMS:,} runs) on {ev_name}: max |MC - exact| = ", end="")
    tree = build_bracket(ev)
    exact = probs_df[(probs_df.event == ev_name) & (probs_df.model == "LR, no momentum")].set_index("team").p_title
    teams = leaves(tree)
    t0 = min(x["date"] for x in matches_in(tree))
    info = {}
    for t in teams:
        fm = mE.loc[first_match_of(tree, t)["match_id"]]
        side = "a" if fm.a_team_id == t else "b"
        info[t] = team_features(t, fm[f"{side}_team_lineup"], fm[f"{side}_team_hltv_rank"], fm[f"elo_{side}"], t0)
    model, cols = models["lr_no_momentum"]
    pc = {}

    def p_lr(t, u, fmt):
        if (t, u, fmt) not in pc:
            pc[(t, u, fmt)] = float(predict(model, pd.DataFrame([pair_features(info[t], info[u], fmt)])[cols])[0])
        return pc[(t, u, fmt)]
    rng = np.random.default_rng(441)
    wins = pd.Series([names[monte_carlo(tree, p_lr, rng)] for _ in range(N_SIMS)]).value_counts(normalize=True)
    print(f"{(wins.reindex(exact.index).fillna(0) - exact).abs().max():.4f}")

    print(f"\nTitle odds at the start of the {ev_name} knockout stage:")
    show = probs_df[probs_df.event == ev_name].pivot(index="team", columns="model", values="p_title")
    show["HLTV rank"] = probs_df[probs_df.event == ev_name].groupby("team").hltv_rank.first()
    show["won"] = probs_df[probs_df.event == ev_name].groupby("team").won.first()
    print(show.sort_values("LR, no momentum", ascending=False).round(3).to_string())

    res.to_csv(RES / "championship_test.csv", index=False)
    probs_df.to_csv(RES / "championship_probs.csv", index=False)
    _plot(show, ev_name, RES / "figures" / "title_odds_showcase.png")
    print("\nSaved results/championship_test.csv, championship_probs.csv, figures/title_odds_showcase.png")


def _plot(show: pd.DataFrame, ev_name: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = show.sort_values("LR, no momentum")
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(s) + 1.5))
    y = np.arange(len(s))
    ax.barh(y + 0.2, s["LR, no momentum"] * 100, height=0.4, label="LR model", color="#4C72B0")
    ax.barh(y - 0.2, s["Rank logistic"] * 100, height=0.4, label="Rank only", color="#BBBBBB")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{t}{'  (champion)' if w else ''}" for t, w in zip(s.index, s.won)])
    for i, v in enumerate(s["LR, no momentum"]):
        ax.text(v * 100 + 0.5, i + 0.2, f"{v * 100:.0f}%", va="center", fontsize=8)
    ax.set_xlabel("Title probability at start of knockout stage (%)")
    ax.set_title(f"{ev_name}: predicted title odds")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
