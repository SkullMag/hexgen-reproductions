"""Plot the four measured Figure 6 workload panels at the primary offered load."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


WORKLOADS = ("WildGPT", "OpenThoughts", "OpenR1-Math", "NuminaMath")
METHODS = ("hexgen3", "hexgen2")
STYLES = (("#26aaa2", "///"), ("#9ba8b4", "xxx"))


def load_panel(path):
    with path.open(newline="") as stream:
        primary = {row["method"]: row for row in csv.DictReader(stream)
                   if float(row["load_multiplier"]) == 0.85}
    if set(primary) != set(METHODS) or any(int(row["paired_seeds"]) != 3 for row in primary.values()):
        raise ValueError(f"{path} must contain three verified primary pairs")
    if primary["hexgen2"]["offered"] != primary["hexgen3"]["offered"]:
        raise ValueError(f"{path} has unmatched offered counts")
    return primary


def plot(paths, output, *, relative_to_fixed_baseline=False):
    panels = [load_panel(path) for path in paths]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.15))
    fig.subplots_adjust(left=0.09, right=0.987, top=0.79, bottom=0.16, hspace=0.5, wspace=0.38)
    for column, (label, results) in enumerate(zip(WORKLOADS, panels)):
        axes[0, column].set_title(label, fontsize=12, fontweight="bold", pad=7)
        values = (
            [60 * float(results[method]["requests_per_second"]) for method in METHODS],
            [float(results[method]["p99_seconds"]) if results[method]["p99_seconds"] else None
             for method in METHODS],
        )
        for row, (ax, metric) in enumerate(zip(axes[:, column], values)):
            if relative_to_fixed_baseline:
                baseline = metric[METHODS.index("hexgen2")]
                if baseline is None or baseline <= 0:
                    raise ValueError(f"{label} needs a positive HexGen-2 baseline in row {row + 1}")
                metric = [None if value is None else value / baseline for value in metric]
                ax.axhline(1, color="#8b9399", linewidth=0.8, linestyle="--", zorder=1)
            for position, (value, style) in enumerate(zip(metric, STYLES)):
                if value is None:
                    ax.annotate("N/A", (position, 0), xytext=(0, 3), textcoords="offset points", ha="center")
                    continue
                color, hatch = style
                bar = ax.bar(position, value, width=0.61, color=color, hatch=hatch,
                             edgecolor="#202932", linewidth=0.8)
                fmt = "%.2f×" if relative_to_fixed_baseline else ("%.2f" if row == 0 else "%.1f")
                ax.bar_label(bar, fmt=fmt, padding=3, fontsize=9)
            ax.set_xlim(-0.55, 1.55)
            ax.set_ylim(0, (max((value for value in metric if value is not None), default=0) or 1) * 1.26)
            ax.set_xticks([])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(axis="y", labelsize=9)
            ax.grid(axis="y", color="#d9dfe3", linewidth=0.7)
            ax.set_axisbelow(True)
        count = results["hexgen2"]["offered"]
        failures = [results[method]["failures"] for method in METHODS]
        caption = f"{count} requests per system"
        if failures != ["0", "0"]:
            caption += f"\nFailures (H3 / H2) {failures[0]} / {failures[1]}"
        axes[1, column].set_xlabel(caption, fontsize=9, labelpad=8)
    if relative_to_fixed_baseline:
        axes[0, 0].set_ylabel("Requests per dollar\n(relative)", fontsize=10)
        axes[1, 0].set_ylabel("P99 latency cost\n(relative)", fontsize=10)
        baseline_label = "HexGen-2 (fixed)"
        footer = (
            "Relative to fixed HexGen-2 in each panel · BF16 Qwen1.5-MoE · 1 A40 and 2 A30s\n"
            "Three 480 s replays per workload · 0.85× each original HexGen-2 pilot rate"
        )
    else:
        axes[0, 0].set_ylabel("Completed requests/min", fontsize=10)
        axes[1, 0].set_ylabel("P99 latency (s)", fontsize=10)
        baseline_label = "HexGen-2"
        footer = "BF16 Qwen1.5-MoE · 1 A40 and 2 A30s · 0.85× each workload’s HexGen-2 pilot rate"
    legend = [Patch(facecolor=color, hatch=hatch, edgecolor="#202932", label=label)
              for (color, hatch), label in zip(STYLES, ("HexGen-3", baseline_label))]
    fig.suptitle("Figure 6-style comparison on CERN FABRIC", y=0.977, fontsize=15, fontweight="bold")
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.924),
               ncol=2, frameon=False)
    fig.text(0.5, 0.040, footer,
             ha="center", fontsize=9, color="#344550")
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wildgpt", type=Path)
    parser.add_argument("openthoughts", type=Path)
    parser.add_argument("openr1", type=Path)
    parser.add_argument("numinamath", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--relative-to-fixed-baseline", action="store_true",
                        help="Show requests per dollar and P99 cost relative to fixed HexGen-2")
    args = parser.parse_args()
    plot((args.wildgpt, args.openthoughts, args.openr1, args.numinamath), args.output,
         relative_to_fixed_baseline=args.relative_to_fixed_baseline)
