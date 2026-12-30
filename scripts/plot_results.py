"""Pair the two feature sets within each test split."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
scores = pd.read_csv(root / "results/validation.csv").pivot(
    index="split", columns="model", values="f1")
scores = scores.loc[["Random", "New athletes", "2012–2016"]]

fig, ax = plt.subplots(figsize=(8.8, 3.95), layout="constrained")
y = [2, 1, 0]
ax.hlines(y, scores.Athlete, scores.Context, color=".72", lw=2, zorder=1)
for values, label, color, marker, dx in [
    (scores.Athlete, "Athlete traits", "#a54427", "o", -11),
    (scores.Context, "Competition context", "#245797", "D", 11),
]:
    ax.scatter(values, y, s=75, label=label, color=color, marker=marker, zorder=2)
    for pos, value in zip(y, values):
        ax.annotate(f"{value:.3f}", (value, pos), xytext=(dx, 0),
                    textcoords="offset points", va="center", fontsize=11,
                    ha="right" if dx < 0 else "left", color=color)
ax.set_yticks(y, ["Random split", "New athletes", "2012–2016 Games"])
ax.set(xlim=(.19, .51), ylim=(-.5, 3), xlabel="Medal F1 score")
ax.set_xticks([.20, .25, .30, .35, .40, .45, .50])
ax.set_title("Medal prediction across three test sets", loc="left", pad=12, fontsize=16)
ax.legend(frameon=False, ncol=2, loc="upper left", handletextpad=.4)
ax.grid(axis="x", ls=":", color=".82")
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0, pad=9)
ax.spines[["top", "left", "right"]].set_visible(False)

mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "results"})
target = root / "images/results.svg"
target.parent.mkdir(exist_ok=True)
fig.savefig(target, bbox_inches="tight", pad_inches=.22, metadata={"Date": None})
