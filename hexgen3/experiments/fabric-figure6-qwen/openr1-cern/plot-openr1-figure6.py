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


def plot(summary, output, load_multiplier=0.85):
    with summary.open(newline="") as stream:
        pair = {
            row["method"]: row for row in csv.DictReader(stream)
            if float(row["load_multiplier"]) == load_multiplier
        }
    if set(pair) != set(METHODS):
        raise ValueError("Expected a matched HexGen-2 and HexGen-3 result at the selected load")
    baseline_row = pair["hexgen2"]
    repeats = int(baseline_row["paired_seeds"])
    if repeats < 1 or pair["hexgen3"]["paired_seeds"] != baseline_row["paired_seeds"]:
        raise ValueError("Expected the same number of replay windows for both systems")
    if load_multiplier == 0.85 and repeats != 3:
        raise ValueError("Expected three paired primary OpenR1-Math replays")
    if baseline_row["offered"] != pair["hexgen3"]["offered"]:
        raise ValueError("The two methods have different offered request counts")

    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 11}):
        fig, axes = plt.subplots(2, 1, figsize=(5.1, 5.45))
        fig.subplots_adjust(left=0.235, right=0.95, top=0.795, bottom=0.154, hspace=0.44)
        for ax, metric, label in zip(
            axes,
            ("requests_per_second", "p99_seconds"),
            ("Requests per dollar\n(relative)", "P99 latency cost\n(relative)"),
        ):
            baseline = float(baseline_row[metric])
            if baseline <= 0:
                raise ValueError(f"Missing positive HexGen-2 baseline for {metric}")
            values = [float(pair[method][metric]) / baseline for method in METHODS]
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
        count = int(baseline_row["offered"])
        # The analysis CSV reports in-window completions divided by total window time.
        window = round(int(baseline_row["in_window"]) / float(baseline_row["requests_per_second"]) / repeats)
        duration = f"{repeats} × {window} s" if repeats > 1 else f"{window} s"
        replay = f"{duration} · {count} requests per system"
        if load_multiplier != 0.85:
            replay = f"{60 * count / (repeats * window):g} arrivals/min · {replay}"
        fig.text(
            0.5, 0.062,
            "\n".join(("Relative to fixed HexGen-2 on the same GPU pool",
                       "BF16 Qwen1.5-MoE · 1 A40 + 2 A30s", replay)),
            ha="center", va="center", fontsize=9, color="#374651",
        )
        fig.savefig(output, dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--load-multiplier", type=float, default=0.85)
    args = parser.parse_args()
    plot(args.summary, args.output, args.load_multiplier)
