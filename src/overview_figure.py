"""Summary figure for the report: Brier score of the baselines and the final LR in rolling CV, on the test set, and at the live Major.
Usage: py src/overview_figure.py
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"

cv = pd.read_csv(RES / "tuning" / "cv_comparison.csv").set_index("model").brier
test = pd.read_csv(RES / "test_results.csv").set_index("model").brier
live = pd.read_csv(RES / "live" / "stage2_results.csv").set_index("model").brier
rows = {
    "Rank logistic": [cv["Rank logistic"], test["Rank logistic"], live["Rank logistic"]],
    "Elo (tuned)": [cv["Elo (tuned)"], test["Elo (tuned)"], live["Elo (tuned)"]],
    "LR (final)": [cv["lr_no_momentum"], test["LR, no momentum"], live["LR (final model)"]],
}
sets = ["Rolling CV\n(n=871)", "Test\n(n=314)", "Live Major Stage 2\n(n=33)"]

fig, ax = plt.subplots(figsize=(7, 3.8))
w = 0.26
for i, (name, vals) in enumerate(rows.items()):
    xs = [j + (i - 1) * w for j in range(3)]
    bars = ax.bar(xs, vals, w, label=name)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.0008, f"{v:.3f}", ha="center", fontsize=7)
ax.set_xticks(range(3), sets)
ax.set_ylim(0.20, 0.25)
ax.set_ylabel("Brier score (lower is better)")
ax.set_title("Probability quality of the final LR vs baselines")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(RES / "figures" / "overview_brier.png", dpi=150)
print("Saved results/figures/overview_brier.png")
