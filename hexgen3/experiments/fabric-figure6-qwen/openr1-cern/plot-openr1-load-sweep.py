"""Render the matched higher-load OpenR1-Math replays."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def arrivals_per_minute(row):
    return 60 * int(row["offered"]) / float(row["window_seconds"])


def plot(paired_results, output):
    with paired_results.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    arms = {
        method: sorted((row for row in rows if row["method"] == method), key=arrivals_per_minute)
        for method in ("hexgen2", "hexgen3")
    }
    if not arms["hexgen2"] or [r["run"] for r in arms["hexgen2"]] != [r["run"] for r in arms["hexgen3"]]:
        raise ValueError("Expected paired HexGen-2 and HexGen-3 replays at each load")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.987, top=0.74, bottom=0.24, wspace=0.38)
    arrivals = [arrivals_per_minute(row) for row in arms["hexgen2"]]
    axes[0].plot(arrivals, arrivals, linestyle=":", color="#929ba3", linewidth=1.1, label="Arrivals")
    styles = {
        "hexgen2": ("HexGen-2 (fixed)", "#4f6276", "o"),
        "hexgen3": ("HexGen-3", "#008c83", "s"),
    }
    for method, (label, color, marker) in styles.items():
        source = arms[method]
        metrics = (
            [60 * float(row["requests_per_second"]) for row in source],
            [float(row["p99_seconds"]) if row["p99_seconds"] else None for row in source],
            [100 * int(row["failures"]) / int(row["offered"]) for row in source],
        )
        for ax, values in zip(axes, metrics):
            ax.plot(arrivals, values, color=color, marker=marker, linewidth=2, label=label)
    for ax, label in zip(axes, ("Completed inside window / min", "P99 of successes (s)", "Failed requests (%)")):
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.set_xticks(arrivals, labels=[f"{x:.1f}".removesuffix(".0") for x in arrivals])
        ax.grid(axis="y", color="#e0e5e9", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("OpenR1-Math at higher arrival rates", y=0.96, fontsize=15, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncols=3, frameon=False)
    fig.text(0.5, 0.123, "Scheduled arrivals per minute", ha="center", fontsize=11)
    fig.text(0.5, 0.049,
             "One 180 s replay per point and system · 180 s request timeout · BF16 Qwen1.5-MoE · 1 A40 + 2 A30s",
             ha="center", fontsize=9, color="#42515c")
    fig.savefig(output, dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.paired_results, args.output)
