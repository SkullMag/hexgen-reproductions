"""Bound UTC offset to the load generator via a common SSH controller."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import shlex
import subprocess
import time

from common import VERSION, dump


def sample(args, node, destination):
    clock = "import time; print(time.time_ns(), time.monotonic_ns(), flush=True)"
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if args.ssh_config:
        command.extend(["-F", str(args.ssh_config)])
    if args.ssh_key:
        command.extend(["-i", str(args.ssh_key)])
    command.extend([destination, "python3 -c " + shlex.quote(clock)])
    probes = []
    for _ in range(args.repetitions):
        start_mono = time.monotonic_ns()
        start = time.time_ns()
        proc = subprocess.run(command, capture_output=True, text=True, timeout=40, check=True)
        end = time.time_ns()
        end_mono = time.monotonic_ns()
        utc, mono = map(int, proc.stdout.strip().split())
        if end < start or abs((end - start) - (end_mono - start_mono)) > 1_000_000:
            raise ValueError("Controller wall clock stepped during probe")
        probes.append({"controller_utc_start_ns": start, "controller_utc_end_ns": end,
                       "guest_utc_ns": utc, "guest_monotonic_ns": mono,
                       "guest_minus_controller_lower_ns": utc - end,
                       "guest_minus_controller_upper_ns": utc - start, "rtt_ns": end_mono - start_mono})
    return node, probes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--node", action="append", required=True, help="role=user@guest management address (or SSH alias)")
    p.add_argument("--loadgen", required=True, help="Exact --node role of client clock")
    p.add_argument("--ssh-config", type=Path)
    p.add_argument("--ssh-key", type=Path)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--attempt-id", required=True)
    args = p.parse_args()
    if args.output.exists() or args.repetitions < 1:
        p.error("Choose a new output and positive probe count")
    nodes = dict(pair.split("=", 1) for pair in args.node)
    if len(nodes) != len(args.node) or args.loadgen not in nodes:
        p.error("Supply unique node roles including the load generator")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        evidence = dict(pool.map(lambda pair: sample(args, *pair), nodes.items()))
    best = {node: min(probes, key=lambda r: r["rtt_ns"]) for node, probes in evidence.items()}
    loadgen = best[args.loadgen]
    bounds = {}
    for node, row in best.items():
        if node == args.loadgen:
            bounds[node] = 0
        else:
            lower = row["guest_minus_controller_lower_ns"] - loadgen["guest_minus_controller_upper_ns"]
            upper = row["guest_minus_controller_upper_ns"] - loadgen["guest_minus_controller_lower_ns"]
            bounds[node] = max(abs(lower), abs(upper))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump(args.output, {"schema_version": VERSION, "run_id": args.run_id, "attempt_id": args.attempt_id,
                       "method": "Shortest whole SSH request interval per node; worst-case absolute guest-to-client UTC offset using independent interval bounds",
                       "loadgen": args.loadgen, "probe_observations": evidence, "clock_uncertainty_ns": bounds})


if __name__ == "__main__":
    main()
