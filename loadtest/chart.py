"""Draw the comparison of the four versions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
# Same meaning, same colour as in the Grafana dashboard. The LLM is grey: it is the rest.
PARTS = {
    "Exact hit": ("#338ced", ["exact_hit"]),
    "Semantic hit": ("#e76624", ["semantic_hit"]),
    "Shared a running call": ("#00a888", ["coalesced"]),
    "LLM call": ("#c9c9c9", ["miss", "bypass"]),
}


KINDS = {
    "own_words": "People use their own words",
    "repeated": "People repeat the same text",
}


def draw_comparison(report: dict, path: Path) -> None:
    plt.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    total = report["setup"]["requests"]
    figure, axes = plt.subplots(
        2, 2, figsize=(12, 6.6), sharex="col", width_ratios=[2.2, 1]
    )
    for (left, right), (kind, title) in zip(axes, KINDS.items(), strict=True):
        versions = report["versions"][kind]
        rows = range(len(versions))
        start = [0.0] * len(versions)
        for label, (colour, statuses) in PARTS.items():
            share = [100 * sum(v["status"].get(s, 0) for s in statuses) / total
                     for v in versions.values()]  # fmt: skip
            left.barh(rows, share, left=start, height=0.62, color=colour, label=label,
                      edgecolor=SURFACE, linewidth=1.5)  # fmt: skip
            for row, (begin, width) in enumerate(zip(start, share, strict=True)):
                if width >= 5:
                    left.text(begin + width / 2, row, f"{width:.0f}%", ha="center",
                              va="center", color=INK, fontsize=10)  # fmt: skip
            start = [a + b for a, b in zip(start, share, strict=True)]
        left.set_xlim(0, 100)
        left.set_title(f"{title}: how requests were answered", loc="left", color=INK,
                       fontsize=11)  # fmt: skip

        mean = [v["latency_ms"]["mean"] for v in versions.values()]
        right.barh(rows, mean, height=0.62, color="#7a7a7a")
        for row, value in enumerate(mean):
            right.text(
                value + 12, row, f"{value:.0f} ms", va="center", color=INK, fontsize=10
            )
        right.set_xlim(0, 1050)
        right.set_title("Average waiting time", loc="left", color=INK, fontsize=11)

        left.set_yticks(list(rows), list(versions), color=INK, fontsize=10.5)
        right.set_yticks([])
        for axis in (left, right):
            axis.invert_yaxis()
            axis.set_xticks([])
            axis.tick_params(length=0)
            for side in axis.spines.values():
                side.set_visible(False)

    figure.suptitle(
        "What each cache layer adds", x=0.01, ha="left", color=INK, fontsize=15,
        fontweight="bold",
    )  # fmt: skip
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", ncols=4, frameon=False, labelcolor=INK,
                  fontsize=9.5, handlelength=1, handleheight=1)  # fmt: skip
    figure.text(
        0.01, 0.015,
        f"{total:,} real Quora questions per bar, simulated popularity (Zipf 1.0), "
        f"{report['setup']['users']} users at once, simulated LLM "
        f"({report['setup']['llm_seconds']} s per call).",
        color=MUTED, fontsize=9,
    )  # fmt: skip
    figure.tight_layout(rect=(0, 0.04, 1, 0.99), h_pad=2)
    figure.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(figure)
