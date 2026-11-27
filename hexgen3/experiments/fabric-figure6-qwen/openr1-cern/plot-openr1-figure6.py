"""Render the paired OpenR1-Math panel in Figure 6's cost-normalized format."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


METHODS = ("hexgen3", "hexgen2")
STYLES = (("#26aaa2", "///"), ("#9ba8b4", "xxx"))
EDGE_COLOR = "#263139"


def plot(summary, output):
    with summary.open(newline="") as stream:
        primary = {
            row["method"]: row for row in csv.DictReader(stream)
            if float(row["load_multiplier"]) == 0.85
        }
    if set(primary) != set(METHODS) or any(int(row["paired_seeds"]) != 3 for row in primary.values()):
        raise ValueError("Expected three paired primary OpenR1-Math replays")
    if primary["hexgen2"]["offered"] != primary["hexgen3"]["offered"]:
        raise ValueError("The two methods have different offered request counts")

    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 11}):
        fig, axes = plt.subplots(2, 1, figsize=(5.1, 5.45))
        fig.subplots_adjust(left=0.235, right=0.95, top=0.795, bottom=0.154, hspace=0.44)
        for ax, metric, label in zip(
            axes,
            ("requests_per_second", "p99_seconds"),
            ("Requests per dollar\n(relative)", "P99 latency cost\n(relative)"),
        ):
            baseline = float(primary["hexgen2"][metric])
            if baseline <= 0:
                raise ValueError(f"Missing positive HexGen-2 baseline for {metric}")
            values = [float(primary[method][metric]) / baseline for method in METHODS]
            ax.axhline(1, color="#8b9399", linewidth=0.9, linestyle="--", zorder=0)
            for x, (value, (color, hatch)) in enumerate(zip(values, STYLES)):
                bar = ax.bar(x, value, width=0.62, color=color, hatch=hatch,
                             edgecolor=EDGE_COLOR, linewidth=1.2, zorder=2)
                ax.bar_label(bar, labels=[f"{value:.2f}×"], padding=4, fontweight="bold")
            ax.set(xlim=(-0.58, 1.58), ylim=(0, max(values) * 1.27), xticks=[], ylabel=label)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y", color="#e1e5e8", linewidth=0.7)
            ax.set_axisbelow(True)

        legend = [
            Patch(facecolor=color, edgecolor=EDGE_COLOR, hatch=hatch, label=label)
            for (color, hatch), label in zip(STYLES, ("HexGen-3", "HexGen-2 (fixed)"))
        ]
        fig.suptitle("OpenR1-Math", y=0.956, fontsize=19, fontweight="bold")
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.900),
                   ncol=2, frameon=False)
        count = primary["hexgen2"]["offered"]
        fig.text(
            0.5, 0.062,
            f"Relative to fixed HexGen-2 on the same GPU pool\n"
            f"BF16 Qwen1.5-MoE · 1 A40 + 2 A30s\n"
            f"3 × 480 s · {count} requests per system",
            ha="center", va="center", fontsize=9, color="#374651",
        )
        fig.savefig(output, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.summary, args.output)
