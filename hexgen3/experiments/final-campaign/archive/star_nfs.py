"""Bound Linux NFS checkpoint bytes during each recorded STAR client window."""

import argparse
import collections
import json
import math
from pathlib import Path

from star_pack import check_seal, digest, put, require, stream_members
from star_verify import read

FIELDS = ("server_read_bytes", "server_write_bytes")
NODES = ("decode-1", "decode-2")


def bounds(samples, start, end, uncertainty_ns):
    valid = []
    reasons = collections.Counter()
    for timestamp, duration, values, reason in samples:
        if not isinstance(values, dict) or any(
            type(values.get(k)) is not int or values[k] < 0 for k in FIELDS
        ):
            reasons[reason or "Missing cumulative checkpoint NFS counters"] += 1
        else:
            valid.append(
                {
                    "utc_ns": timestamp,
                    "duration_ns": duration,
                    "earliest_utc_ns": timestamp - uncertainty_ns,
                    "latest_utc_ns": timestamp + duration + uncertainty_ns,
                    **{k: values[k] for k in FIELDS},
                }
            )
    valid.sort(key=lambda r: r["utc_ns"])

    def bracket(t):
        before = next((r for r in reversed(valid) if r["latest_utc_ns"] <= t), None)
        after = next((r for r in valid if r["earliest_utc_ns"] >= t), None)
        return before, after

    before_start, after_start = bracket(start)
    before_end, after_end = bracket(end)
    report = {
        "valid_samples": len(valid),
        "missing_counters": dict(reasons),
        "start_utc_ns": start,
        "end_utc_ns": end,
        "clock_uncertainty_ns": uncertainty_ns,
        "boundary_witnesses": {
            "before_start": before_start,
            "after_start": after_start,
            "before_end": before_end,
            "after_end": after_end,
        },
    }
    for k in FIELDS:
        touched = [
            r
            for r in valid
            if (before_start is None or r["utc_ns"] >= before_start["utc_ns"])
            and (after_end is None or r["utc_ns"] <= after_end["utc_ns"])
        ]
        reset = any(b[k] < a[k] for a, b in zip(touched, touched[1:]))
        lo = max(0, before_end[k] - after_start[k]) if before_end and after_start and not reset else None
        hi = after_end[k] - before_start[k] if after_end and before_start and not reset else None
        report[k] = {
            "minimum_bytes": lo,
            "maximum_bytes": hi,
            "exact_bytes": lo if hi is not None and hi == lo else None,
            "counter_reset": reset,
            "reason": "Cumulative counter reset within the boundary observations"
            if reset
            else "One or more clock-bounded sampler endpoints are missing"
            if None in (lo, hi)
            else None,
        }
    return report


def evaluate(raw, receipt):
    readings = collections.defaultdict(list)

    def rows(name):
        node = next((n for n in NODES if name == f"telemetry/{n}.jsonl"), None)
        if node is None:
            return None

        def sample(r):
            require(
                r["attempt_id"] == receipt["attempt_id"] and r["node"] == node,
                "Telemetry identity differs from receipt",
            )
            readings[node].append(
                (
                    r["utc_ns"],
                    math.ceil(r["sample_duration_s"] * 1e9),
                    r.get("checkpoint_nfs"),
                    r.get("unavailable", {}).get("checkpoint_nfs"),
                )
            )

        return sample

    sums, values, _ = stream_members(
        raw,
        ("client/clock.json", "client/finished.json", "lifecycle/clocks.json", "lifecycle/clocks-after.json"),
        rows,
    )
    check_seal(sums, values, receipt["sha256sums_digest"])
    start = values["client/clock.json"]["origin_utc_ns"]
    end = start + round(values["client/finished.json"]["final_offset_s"] * 1e9)
    duration = values["client/clock.json"]["arrival_window_s"]
    metrics = {}
    for node in NODES:
        u = max(
            values[f"lifecycle/{p}.json"]["clock_uncertainty_ns"][node] for p in ("clocks", "clocks-after")
        )
        metrics[node] = {
            k: bounds(readings[node], start, b, u)
            for k, b in [("arrival_window", start + round(duration * 1e9)), ("through_client_drain", end)]
        }
    return {
        "schema_version": 1,
        "attempt_id": receipt["attempt_id"],
        "run_id": receipt["run_id"],
        "archive": receipt["archive"],
        "archive_sha256": receipt["archive_sha256"],
        "physical_assignment": receipt["assignment"],
        "nodes": metrics,
        "measurement": "Cumulative Linux NFS client server bytes for the pinned checkpoint mount; node UTC uncertainty and each sampling call's full duration bound endpoint attribution. Zero requires matching lower and upper bounds. Other serving traffic and page-cache hits are outside these server byte counters.",
    }


def publish(durable, rebuild=False):
    index = read(durable / "reports/current/archive-index.json")
    dest = durable / "reports/checkpoint-nfs"
    summaries = []
    for r in index["verified_measured_attempts"]:
        output = dest / (r["attempt_id"] + ".json")
        if rebuild or not output.is_file():
            s = evaluate(durable / r["archive"], r)
            put(output, s)
        else:
            s = read(output)
        require(
            s["archive_sha256"] == r["archive_sha256"], "Checkpoint NFS sidecar differs from archived capture"
        )
        summaries.append(
            {
                "attempt_id": r["attempt_id"],
                "report": output.relative_to(durable).as_posix(),
                "report_sha256": digest(output),
                "archive_sha256": r["archive_sha256"],
                "arrival_window": {
                    node: {f: s["nodes"][node]["arrival_window"][f] for f in FIELDS} for node in NODES
                },
            }
        )
    put(dest / "index.json", {"schema_version": 1, "attempts": summaries})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--durable", type=Path, required=True)
    p.add_argument("--rebuild", action="store_true")
    a = p.parse_args()
    publish(a.durable.resolve(), a.rebuild)
