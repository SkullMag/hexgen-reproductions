"""Render the archived Figure 6 or regenerate it from fresh FABRIC captures."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from controller import ARCHIVED, CERN, input_hashes, read_json, validate_inputs


WORKLOADS = ("wildgpt", "openthoughts", "openr1", "numinamath")


def invoke(script, *args):
    subprocess.run([sys.executable, str(CERN / script), *map(str, args)], check=True)


def summarize(mixed, homogeneous, output):
    mixed_placement = read_json(mixed / "placement.json")
    homogeneous_placement = read_json(homogeneous / "placement.json")
    if (mixed_placement["profile"], homogeneous_placement["profile"]) != ("mixed", "homogeneous"):
        raise ValueError("Pass one A40/A30/A30 run and one A30/A30/A30 run in that order")
    if mixed_placement["slice_id"] == homogeneous_placement["slice_id"]:
        raise ValueError("The heterogeneous and homogeneous fleets need independent captures")
    plan = {pair["run"]: pair for pair in validate_inputs(mixed / "inputs")}
    if validate_inputs(homogeneous / "inputs") != list(plan.values()):
        raise ValueError("Both fleets must use the same four-workload plan")
    expected = input_hashes()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "captures").symlink_to(mixed / "captures", target_is_directory=True)
        for workload in WORKLOADS:
            name = f"{workload}-r1200-s061"
            pair = plan[name]
            schedule = f"schedules/{name}.json"
            trace = pair["trace"]
            for run in (mixed, homogeneous):
                methods = ("hexgen2", "hexgen3", "hexgen") if run == mixed else ("hexgen",)
                for method in methods:
                    path = run / "captures" / f"{name}-{method}.tgz"
                    if not path.is_file():
                        raise FileNotFoundError(path)
            layout = work if workload == "openr1" else work / workload
            layout.mkdir(exist_ok=True)
            shutil.copyfile(mixed / "inputs" / schedule, layout / f"{name}.json")
            (layout / "plan.json").write_text(json.dumps([pair]))
            (layout / "trace.json").write_text(json.dumps([{"seed": pair["seed"], "sha256": expected[trace]}]))
            invoke("analyze-openr1.py", layout / "plan.json", mixed / "captures", layout / "analysis",
                   "--seed-traces", layout / "trace.json")
        invoke("summarize-hexgen1.py", mixed / "captures", work, work, output,
               "--homogeneous-captures", homogeneous / "captures", "--homogeneous-replicas", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="PNG path")
    parser.add_argument("--mixed-run", type=Path)
    parser.add_argument("--homogeneous-run", type=Path)
    parser.add_argument("--costs", type=Path, default=ARCHIVED / "gpu-costs.json")
    args = parser.parse_args()
    if bool(args.mixed_run) != bool(args.homogeneous_run):
        parser.error("Provide both recorded run directories or neither to render the archived CSVs")
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    base = ARCHIVED
    if args.mixed_run:
        base = args.output.parent / (args.output.stem + "-tables")
        base.mkdir(parents=True, exist_ok=False)
        summarize(args.mixed_run.resolve(), args.homogeneous_run.resolve(), base)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    invoke("plot-figure6.py", *(base / workload / "rate-summary.csv" for workload in WORKLOADS),
           args.output, "--relative-to-fixed-baseline", "--load-multiplier", 12, "--include-hexgen1",
           "--homogeneous-costs", args.costs)


if __name__ == "__main__":
    main()
