"""Plot the four measured Figure 6 workload panels at a selected offered load."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


WORKLOADS = ("WildGPT", "OpenThoughts", "OpenR1-Math", "NuminaMath")
METHODS = ("hexgen3", "hexgen2")
STYLES = {"hexgen3": ("#26aaa2", "///"), "hexgen2": ("#9ba8b4", "xxx"),
          "hexgen": ("#e8b260", "..."), "hexgen_homogeneous": ("#b8a5db", "\\\\\\")}
SHORT_LABELS = {"hexgen3": "H3", "hexgen2": "H2", "hexgen": "H1"}


def load_panel(path, load_multiplier=0.85, methods=METHODS):
    with path.open(newline="") as stream:
        results = {row["method"]: row for row in csv.DictReader(stream)
                   if float(row["load_multiplier"]) == load_multiplier}
    if set(results) != set(methods):
        raise ValueError(f"{path} needs {', '.join(methods)} at the selected load")
    repeats = int(results["hexgen2"]["paired_seeds"])
    if repeats < 1 or any(int(row["paired_seeds"]) != repeats for row in results.values()):
        raise ValueError(f"{path} has unmatched replay counts")
    if load_multiplier == 0.85 and repeats != 3:
        raise ValueError(f"{path} must contain three verified primary pairs")
    if len({row["offered"] for row in results.values()}) != 1:
        raise ValueError(f"{path} has unmatched offered counts")
    return results


def plot(paths, output, *, relative_to_fixed_baseline=False, load_multiplier=0.85,
         include_hexgen1=False, homogeneous_costs=None):
    methods = (*METHODS, "hexgen") if include_hexgen1 else METHODS
    homogeneous_deployment = "4 A30s"
    homogeneous_label = "HexGen-1 (2 × 2 A30s)"
    if homogeneous_costs is not None:
        if not include_hexgen1 or not relative_to_fixed_baseline:
            raise ValueError("The homogeneous arm requires both HexGen-1 and cost-normalized axes")
        methods = (*methods, "hexgen_homogeneous")
        mixed, homogeneous = (homogeneous_costs[key] for key in ("mixed_usd_per_hour", "homogeneous_usd_per_hour"))
        if not all(math.isfinite(rate) and rate > 0 for rate in (mixed, homogeneous)):
            raise ValueError("Both hourly GPU costs must be positive and finite")
        cost_ratios = [homogeneous / mixed if method == "hexgen_homogeneous" else 1 for method in methods]
        homogeneous_deployment = homogeneous_costs.get("deployment", homogeneous_deployment)
        homogeneous_label = homogeneous_costs.get("legend_label", homogeneous_label)
    else:
        cost_ratios = [1] * len(methods)
    panels = [load_panel(path, load_multiplier, methods) for path in paths]
    if load_multiplier == 0.85:
        replay_label = "Three 480 s replays per workload · 0.85× each original HexGen-2 pilot rate"
        raw_replay_label = "0.85× each workload’s HexGen-2 pilot rate"
    else:
        replay_shapes = set()
        for panel in panels:
            baseline = panel["hexgen2"]
            throughput = float(baseline["requests_per_second"])
            if throughput <= 0:
                raise ValueError("Expected a positive HexGen-2 throughput to recover window time")
            # The summary divides in-window completions by total measurement time.
            total_seconds = round(int(baseline["in_window"]) / throughput)
            replay_shapes.add((int(baseline["offered"]), total_seconds, int(baseline["paired_seeds"])))
        if len(replay_shapes) != 1:
            raise ValueError("Expected the same scheduled load and window across the four panels")
        (offered, seconds, repeats), = replay_shapes
        raw_replay_label = f"{60 * offered / seconds:g} scheduled arrivals/min"
        window = seconds / repeats
        replays = f"{repeats} × {window:g} s replays" if repeats > 1 else f"One {window:g} s replay"
        replay_label = f"{raw_replay_label} · {replays} per workload"
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.15))
    bottom = 0.16 if load_multiplier == 0.85 else 0.185
    fig.subplots_adjust(left=0.09, right=0.987, top=0.79, bottom=bottom, hspace=0.5, wspace=0.38)
    for column, (label, results) in enumerate(zip(WORKLOADS, panels)):
        axes[0, column].set_title(label, fontsize=12, fontweight="bold", pad=7)
        values = (
            [60 * float(results[method]["requests_per_second"]) for method in methods],
            [float(results[method]["p99_seconds"]) if results[method]["p99_seconds"] else None
             for method in methods],
        )
        for row, (ax, metric) in enumerate(zip(axes[:, column], values)):
            if relative_to_fixed_baseline:
                baseline = metric[methods.index("hexgen2")]
                if baseline is None or baseline <= 0:
                    raise ValueError(f"{label} needs a positive HexGen-2 baseline in row {row + 1}")
                metric = [None if value is None else value / baseline * (cost if row else 1 / cost)
                          for value, cost in zip(metric, cost_ratios)]
                ax.axhline(1, color="#8b9399", linewidth=0.8, linestyle="--", zorder=1)
            for position, (method, value) in enumerate(zip(methods, metric)):
                if value is None:
                    ax.annotate("N/A", (position, 0), xytext=(0, 3), textcoords="offset points", ha="center")
                    continue
                color, hatch = STYLES[method]
                bar = ax.bar(position, value, width=0.61, color=color, hatch=hatch,
                             edgecolor="#202932", linewidth=0.8)
                fmt = "%.2f×" if relative_to_fixed_baseline else ("%.2f" if row == 0 else "%.1f")
                ax.bar_label(bar, fmt=fmt, padding=3, fontsize=9)
            ax.set_xlim(-0.55, len(methods) - 0.45)
            ax.set_ylim(0, (max((value for value in metric if value is not None), default=0) or 1) * 1.26)
            ax.set_xticks([])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(axis="y", labelsize=9)
            ax.grid(axis="y", color="#d9dfe3", linewidth=0.7)
            ax.set_axisbelow(True)
        count = results["hexgen2"]["offered"]
        failures = [results[method]["failures"] for method in methods]
        caption = f"{count} requests per system"
        if any(failure != "0" for failure in failures):
            if homogeneous_costs is None:
                labels = " / ".join(SHORT_LABELS[method] for method in methods)
                caption += f"\nFailures ({labels}) {' / '.join(failures)}"
            else:
                caption += f"\nFailures (bar order) {' / '.join(failures)}"
        axes[1, column].set_xlabel(caption, fontsize=9, labelpad=8)
    if relative_to_fixed_baseline:
        axes[0, 0].set_ylabel("Requests per dollar\n(relative)", fontsize=10)
        axes[1, 0].set_ylabel("P99 latency cost\n(relative)", fontsize=10)
        baseline_label = "HexGen-2 (fixed)"
        footer = (
            "Relative to fixed HexGen-2 in each panel · BF16 Qwen1.5-MoE · 1 A40 and 2 A30s\n"
            f"{replay_label}"
        )
        if homogeneous_costs is not None:
            footer = (
                f"Relative to fixed HexGen-2 · BF16 Qwen1.5-MoE · {replay_label}\n"
                f"GPU cost proxy ({homogeneous_costs['provider']}) · "
                f"1 A40 + 2 A30s = {mixed:.2f} USD/hr · {homogeneous_deployment} = {homogeneous:.2f} USD/hr"
            )
    else:
        axes[0, 0].set_ylabel("Completed requests/min", fontsize=10)
        axes[1, 0].set_ylabel("P99 latency (s)", fontsize=10)
        baseline_label = "HexGen-2"
        footer = f"BF16 Qwen1.5-MoE · 1 A40 and 2 A30s · {raw_replay_label}"
    legend_labels = {"hexgen3": "HexGen-3", "hexgen2": baseline_label, "hexgen": "HexGen-1 (Qwen port)",
                     "hexgen_homogeneous": homogeneous_label}
    if homogeneous_costs is not None:
        legend_labels["hexgen"] = "HexGen-1 (mixed GPUs)"
    legend = [Patch(facecolor=STYLES[method][0], hatch=STYLES[method][1],
                    edgecolor="#202932", label=legend_labels[method]) for method in methods]
    location = "FABRIC" if homogeneous_costs is not None else "CERN FABRIC"
    fig.suptitle(f"Figure 6-style comparison on {location}", y=0.977, fontsize=15, fontweight="bold")
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.924),
               ncol=len(methods), frameon=False)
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
    parser.add_argument("--load-multiplier", type=float, default=0.85,
                        help="Select the replay load recorded in the summary CSVs")
    parser.add_argument("--include-hexgen1", action="store_true",
                        help="Include the measured HexGen-1 Qwen arm")
    parser.add_argument("--homogeneous-costs", type=Path,
                        help="Include the measured homogeneous arm using the given hourly GPU cost proxy")
    args = parser.parse_args()
    costs = json.loads(args.homogeneous_costs.read_text()) if args.homogeneous_costs else None
    plot((args.wildgpt, args.openthoughts, args.openr1, args.numinamath), args.output,
         relative_to_fixed_baseline=args.relative_to_fixed_baseline, load_multiplier=args.load_multiplier,
         include_hexgen1=args.include_hexgen1, homogeneous_costs=costs)
