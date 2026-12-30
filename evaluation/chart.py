"""Draw the precision and recall chart."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Write to a file, do not open a window.
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from evaluation.scoring import Score

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PRECISION, RECALL = "#257de0", "#f47230"


def draw_threshold_chart(
    quora: list[Score], paws: list[Score], chosen: float, path: Path
) -> None:
    plt.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    panels = [
        (axes[0], "Everyday questions (Quora, held-out half)", quora),
        (axes[1], "Tricky sentences (PAWS)", paws),
    ]
    for axis, title, scores in panels:
        x = [s.threshold for s in scores]
        axis.plot(
            x, [s.precision for s in scores], color=PRECISION, lw=2, label="Precision"
        )
        axis.plot(x, [s.recall for s in scores], color=RECALL, lw=2, label="Recall")
        axis.axvline(chosen, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
        axis.annotate(
            f"Chosen: {chosen:.3f}",
            (chosen, 1.0),
            xytext=(-6, 4),
            textcoords="offset points",
            ha="right",
            va="bottom",
            color=MUTED,
            fontsize=9,
        )
        axis.set_title(title, loc="left", color=INK, fontsize=11, pad=22)
        axis.set_xlabel("Similarity threshold", color=MUTED)
        axis.set_xlim(0.80, 1.0)
        axis.set_ylim(0, 1.0)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(axis="y", color=GRID, lw=1)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    figure.suptitle(
        "A higher threshold gives fewer wrong answers, but loses most of the hits",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=14,
        fontweight="bold",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper right",
        ncols=2,
        frameon=False,
        labelcolor=INK,
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
