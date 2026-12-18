"""Verify an immutable attempt and regenerate per-seed metrics solely from raw files."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from common import DRAIN_S, TIMEOUT_S, VERSION, digest, dump, iter_records, load_case, nonmeasured_event, record, records
from client_delivery import delivery

OUTCOMES = {"success", "error", "rejected", "timeout", "unsubmitted", "drain_timeout", "interrupted"}
DEADLINES = (30, 60, 120)


def hashes(root):
    paths = sorted(root.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("Archive contains a symlink")
    return {p.relative_to(root).as_posix(): digest(p) for p in paths if p.is_file() and p != root / "SHA256SUMS"}


def verify_hashes(root):
    expected = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        hash_value, path = line.split("  ", 1)
        if path in expected:
            raise ValueError(f"Duplicate checksum entry {path}")
        expected[path] = hash_value
    actual = hashes(root)
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))}")


def slowest_success(rows):
    """Select the longest scheduled-to-terminal client success, breaking ties by frozen ordinal."""
    successes = (r for r in rows if r["outcome"] == "success")
    return max(successes, default=None,
               key=lambda r: (r["terminal_offset_s"] - r["scheduled_offset_s"], -r["index"]))


def quantiles(values):
    values = sorted(values)
    return {"n": len(values), **{f"p{q}": values[math.ceil(len(values) * q / 100) - 1] if values else None
                                  for q in (50, 95, 99)}}


def consistent(record_, manifest):
    if any(record_.get(k) != manifest[k] for k in ("schema_version", "run_id", "attempt_id")):
        raise ValueError("Foreign schema, run or attempt ID")


def summarize(root, manifest, case, trace, offsets, with_delivery=False):
    client = root / "client"
    window_s = case["window_s"]
    if manifest.get("window_s", window_s) != window_s:
        raise ValueError("Manifest arrival window differs from the frozen case")
    clock = json.loads((client / "clock.json").read_text())
    finished = json.loads((client / "finished.json").read_text())
    for row in (clock, finished):
        consistent(row, manifest)
    if (clock["timeout_from_scheduled_s"] != TIMEOUT_S or clock["max_drain_after_window_s"] != DRAIN_S
            or finished["interrupted"] or finished["final_offset_s"] < window_s):
        raise ValueError("Wrong timeout/drain policy or interrupted client")
    expected = {row["request_id"]: (row, offset) for row, offset in zip(trace, offsets)}
    rows = records(client / "requests.jsonl")
    counts = Counter(row["request_id"] for row in rows)
    if counts != Counter(expected.keys()) or len(rows) != finished["terminal_rows"]:
        raise ValueError("Missing, duplicate or unscheduled terminal outcome")
    timestamps = ("scheduled_offset_s", "submitted_offset_s", "headers_received_offset_s", "first_body_byte_offset_s",
                  "first_token_offset_s", "last_stream_token_offset_s", "terminal_offset_s")
    clients = defaultdict(list)
    for event in records(client / "client-events.jsonl"):
        consistent(event, manifest)
        rid = event["request_id"]
        if rid not in expected or not math.isfinite(event["offset_s"]):
            raise ValueError("Unscheduled or invalid client event")
        clients[rid].append(event)
    observed_delivery = delivery(rows, (event for events in clients.values() for event in events), clock["stream_requested"], window_s=window_s)
    for row in rows:
        consistent(row, manifest)
        rid = row["request_id"]
        prompt, offset = expected[rid]
        sequence = [row[key] for key in timestamps if row[key] is not None]
        if (any(not math.isfinite(t) for t in sequence) or sequence != sorted(sequence)
                or row["terminal_offset_s"] > finished["final_offset_s"]
                or row["scheduled_offset_s"] != offset or row["outcome"] not in OUTCOMES
                or row["input_tokens"] != len(prompt["input_ids"]) or row["prompt_id"] != prompt["id"]
                or row["requested_output_tokens"] != prompt["max_new_tokens"]
                or row["actual_output_tokens"] != len(row["generated_token_ids"])):
            raise ValueError(f"Invalid outcome {rid}")
        submitted = [e for e in clients[rid] if e["event"] == "submit"]
        if [e["offset_s"] for e in submitted] != ([row["submitted_offset_s"]] if row["submitted_offset_s"] is not None else []):
            raise ValueError(f"Submission accounting mismatch for {rid}")
        if row["outcome"] == "success":
            response = row["final_response"]
            if (row["actual_output_tokens"] != prompt["max_new_tokens"] or row["http_status"] != 200
                    or row["submitted_offset_s"] is None or row["first_body_byte_offset_s"] is None
                    or not all(type(t) is int and t >= 0 for t in row["generated_token_ids"])
                    or not isinstance(response, dict)
                    or response.get("output_ids", response.get("token_ids")) != row["generated_token_ids"]):
                raise ValueError(f"Invalid successful terminal {rid}")
    successful = [r for r in rows if r["outcome"] == "success"]
    within = [r for r in successful if r["terminal_offset_s"] <= window_s]
    latency = sorted(r["terminal_offset_s"] - r["scheduled_offset_s"] for r in successful)
    ttft = [r["first_token_offset_s"] - r["scheduled_offset_s"] for r in rows if r["first_token_offset_s"] is not None]
    tpot = [(r["last_stream_token_offset_s"] - r["first_token_offset_s"]) /
            (r["actual_output_tokens"] - r["first_chunk_token_count"]) for r in successful
            if r["first_token_offset_s"] is not None and r["actual_output_tokens"] > r["first_chunk_token_count"]]
    deadline_hits = {str(d): sum(t <= d for t in latency) for d in DEADLINES}
    result = {k: manifest[k] for k in ("schema_version", "run_id", "attempt_id", "fleet", "engine", "workload", "rate_rpm", "seed")}
    result.update(offered=len(rows), submitted=sum(r["submitted_offset_s"] is not None for r in rows),
                  successful=len(successful), failures=len(rows) - len(successful),
                  outcome_counts=dict(Counter(r["outcome"] for r in rows)),
                  in_window_successful=len(within), in_window_output_tokens=sum(r["actual_output_tokens"] for r in within),
                  in_window_request_throughput_per_s=len(within) / window_s,
                  in_window_output_token_throughput_per_s=sum(r["actual_output_tokens"] for r in within) / window_s,
                  drain_duration_s=max(0, max(r["terminal_offset_s"] for r in rows) - window_s),
                  on_time_count=deadline_hits, on_time_fraction={k: v / len(rows) for k, v in deadline_hits.items()},
                  submit_lag_s=quantiles([r["submitted_offset_s"] - r["scheduled_offset_s"] for r in rows if r["submitted_offset_s"] is not None]),
                  scheduled_latency_successful_s=quantiles(latency),
                  submit_latency_successful_s=quantiles([r["terminal_offset_s"] - r["submitted_offset_s"] for r in successful]),
                  observable_scheduled_ttft_s=quantiles(ttft), successful_stream_decode_s_per_token=quantiles(tpot),
                  case_sha256=digest(client / "case.json"), input_sha256=case["sha256"])
    if with_delivery:
        result["client_observed_delivery"] = observed_delivery
        ranks = {f"p{q}": math.ceil(len(rows) * q / 100) for q in (50, 95, 99)}
        result["scheduled_success_latency_all_offered_s"] = {"offered_n": len(rows), "successful_n": len(latency),
            **{name: latency[k - 1] if k <= len(latency) else None for name, k in ranks.items()},
            "definition": "Time by which that fraction of all scheduled requests completed successfully. Null when the successful fraction never reaches the requested quantile."}
    return result, latency, clock, finished, rows


def lifecycle_evidence(root, manifest, clock, finished):
    folder = root / "lifecycle"
    observed = records(folder / "guest-events.jsonl")
    for row in observed:
        consistent(row, manifest)
    started = next(row for row in observed if row["event"] == "guest_start")
    if digest(folder / "warmup-trace.jsonl") != started["warmup_trace_sha256"] or digest(folder / "warmup-reference.json") != started["reference_sha256"]:
        raise ValueError("Warmup trace or reference hash mismatch")
    warmup = records(folder / "warmup-trace.jsonl")
    reference = json.loads((folder / "warmup-reference.json").read_text())
    expected = {"warmup-" + r["id"]: reference[r["id"]] for r in warmup}
    if len(expected) != 3:
        raise ValueError("Missing three distinct warmup IDs")
    submissions = [row for row in observed if row["event"] == "warmup_submit"]
    replies = [row for row in observed if row["event"] == "warmup_response"]
    if (Counter(r["request_id"] for r in submissions) != Counter(expected.keys()) or
            Counter(r["request_id"] for r in replies) != Counter(expected.keys())):
        raise ValueError("Incomplete warmup request accounting")
    for row in replies:
        actual = row["response"].get("token_ids", row["response"].get("output_ids"))
        if row["http_status"] != 200 or actual != expected[row["request_id"]]:
            raise ValueError("Warmup token parity mismatch")
    ready = json.loads((folder / "ready-for-gate.json").read_text())
    drained = json.loads((folder / "server-drain.json").read_text())
    guest = json.loads((folder / "guest-finished.json").read_text())
    for row in (ready, drained, guest):
        consistent(row, manifest)
    if ready["warmup_start_utc_ns"] != manifest["warmup_start_utc_ns"] or guest["status"] != "success":
        raise ValueError("Incomplete guest lifecycle or warmup anchor mismatch")
    empty = {}
    for r in observed:
        if r["event"] == "queue_probe" and r["all_empty"] and r["statuses"] and all(v["empty"] is True for v in r["statuses"]):
            empty[r["phase"]] = r["utc_ns"]
    if (not empty.get("post_warmup", 0) <= ready["utc_ns"] or
            not ready["utc_ns"] <= empty.get("immediately_before_replay", 0) <= clock["origin_utc_ns"] or
            drained["phase"] != "post_client_server_drain" or drained["utc_ns"] < finished["final_utc_ns"]
            or "post_warmup" not in empty):
        raise ValueError("Missing empty-queue witness before timing or unobserved post-client queue status")
    return set(expected), drained


def received_input(event, prompt):
    checks = {}
    for field in ("input_ids", "max_new_tokens"):
        observed = event.get(field)
        if observed is not None and observed != prompt[field]:
            raise ValueError(f"Server {field} differs from frozen request {prompt['request_id']}")
        checks[field] = "exact_match" if observed is not None else "unavailable"
    return checks


def inspect_server(root, manifest, clock, finished, rows, trace):
    ids = {r["request_id"] for r in rows}
    prompts = {r["request_id"]: r for r in trace}
    successes = {r["request_id"] for r in rows if r["outcome"] == "success"}
    warmup_ids, observed_drain = lifecycle_evidence(root, manifest, clock, finished)
    server_drained_utc_ns = observed_drain["utc_ns"]
    seen, eventual, event_counts = set(), set(), Counter()
    for path in sorted((root / "events").glob("*.jsonl")):
        for row in iter_records(path):
            consistent(row, manifest)
            if nonmeasured_event(row):
                continue
            if not row.get("role") or not isinstance(row.get("utc_ns"), int) or not isinstance(row.get("monotonic_ns"), int):
                raise ValueError(f"Unscoped/untimed engine event in {path}")
            members = row.get("request_ids", [row["request_id"]] if row.get("request_id") else [])
            if isinstance(members, list) and members and set(members) <= warmup_ids:
                continue  # raw journals retain all warmup events under their exact wire IDs
            if isinstance(members, list) and members and not set(members) & ids:
                # Pinned SGLang may issue internal startup RPCs before the workload begins.
                if row["utc_ns"] + max(manifest["clock_uncertainty_ns"].values()) < clock["origin_utc_ns"]:
                    continue
            if not isinstance(members, list) or set(members) - ids:
                raise ValueError(f"Unknown engine request in {path}")
            if row["event"] == "request_received" and row.get("request_id") in prompts:
                received_input(row, prompts[row["request_id"]])
            if row["event"] == "batch_membership":
                if not members or not (row.get("batch_id") is not None or row.get("microbatch_id") is not None):
                    raise ValueError(f"Unjoinable batch in {path}")
                seen.update(members)
            if row["event"] == "server_completion":
                eventual.update(members)
            event_counts[row["event"]] += 1
    if not event_counts or successes - seen:
        raise ValueError(f"No measured engine events or {len(successes - seen)} successful requests lack batch membership")
    nodes = manifest["telemetry_nodes"]
    if not nodes or len(nodes) != len(set(nodes)):
        raise ValueError("Empty or duplicate telemetry node list")
    telemetry = {}
    for node in nodes:
        samples = records(root / "telemetry" / f"{node}.jsonl")
        if len(samples) < 2:
            raise ValueError(f"Incomplete telemetry on {node}")
        for row in samples:
            consistent(row, manifest)
            if row["node"] != node:
                raise ValueError(f"Foreign telemetry node in {node}")
        bounds = manifest["clock_uncertainty_ns"].get(node)
        if type(bounds) not in (int, float) or not 0 <= bounds < float("inf"):
            raise ValueError(f"Missing measured clock uncertainty for {node}")
        gaps = [(b["monotonic_ns"] - a["monotonic_ns"]) / 1e9 for a, b in zip(samples, samples[1:])]
        if min(gaps) <= 0:
            raise ValueError(f"Non-monotonic telemetry on {node}")
        # All wall times expressed relative to client UTC. Bounds include the node/client offset.
        first = samples[0]["utc_ns"]
        last = samples[-1]["utc_ns"]
        if first + bounds > manifest["warmup_start_utc_ns"] or last - bounds < server_drained_utc_ns:
            raise ValueError(f"Telemetry does not bracket warmup through drain on {node}")
        # Samples must span the full interval, with 1 Hz coverage. Short gaps remain in the report.
        seconds = {r["utc_ns"] // 1_000_000_000 for r in samples}
        begin_sec = manifest["warmup_start_utc_ns"] // 1_000_000_000
        end_sec = server_drained_utc_ns // 1_000_000_000
        in_range = range(begin_sec, end_sec + 1)
        coverage = sum(s in seconds for s in in_range) / len(in_range)
        telemetry[node] = {"coverage_fraction": coverage, "n": len(samples), "max_gap_s": max(gaps), "gaps_over_1_5s": sum(g > 1.5 for g in gaps),
                           "unavailable": dict(Counter(key for row in samples for key in row["unavailable"]))}
    submitted = {r["request_id"] for r in rows if r["submitted_offset_s"] is not None}
    shutdown = root / "lifecycle/pre-shutdown.json"
    shutdown_status = json.loads(shutdown.read_text()) if shutdown.exists() else None
    if shutdown_status:
        consistent(shutdown_status, manifest)
    return {"post_client_server_status": observed_drain, "pre_shutdown_status": shutdown_status,
            "server_completion_ids_observed": sorted(eventual),
            "submitted_ids_without_recorded_server_completion": sorted(submitted - eventual),
            "engine_event_counts": dict(event_counts), "requests_with_batch_membership": len(seen),
            "requests_with_server_completion": len(eventual), "telemetry": telemetry}


def audit(root, index_path, with_delivery=False):
    verify_hashes(root)
    manifest = json.loads((root / "manifest.json").read_text())
    required_keys = ("run_id", "attempt_id", "fleet", "engine", "workload", "rate_rpm", "seed", "precision",
                     "warmup_start_utc_ns", "clock_uncertainty_ns", "telemetry_nodes")
    if any(key not in manifest for key in required_keys) or manifest["schema_version"] != VERSION:
        raise ValueError("Incomplete run manifest")
    if manifest["fleet"] not in ("A", "B", "C", "D", "STAR") or manifest["engine"] not in ("H1", "H2", "H3") or manifest["precision"].lower() != "fp16":
        raise ValueError("Unexpected fleet, engine, or precision")
    if not json.loads((root / "placement.json").read_text()):
        raise ValueError("Missing placement")
    for folder in ("qualifications", "lifecycle"):
        if not any(p.is_file() and p.stat().st_size for p in (root / folder).rglob("*")):
            raise ValueError(f"Missing {folder} evidence")
    case, trace, offsets = load_case(root / "client")
    if any(case[k] != manifest[k] for k in ("workload", "rate_rpm", "seed")):
        raise ValueError("Run references wrong frozen case")
    index = json.loads(index_path.read_text())
    entries = [c for c in index["cases"] if c["case_id"] == case["case_id"]]
    if len(entries) != 1 or entries[0]["case_sha256"] != digest(root / "client/case.json"):
        raise ValueError("Case differs from trusted frozen index")
    summary, latencies, clock, finished, rows = summarize(root, manifest, case, trace, offsets, with_delivery)
    summary.update(inspect_server(root, manifest, clock, finished, rows, trace))
    summary["archive_sha256sums_digest"] = digest(root / "SHA256SUMS")
    return summary, latencies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attempt", type=Path)
    p.add_argument("--frozen-index", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--seal", action="store_true", help="Generate SHA256SUMS in the finished source attempt before copying")
    args = p.parse_args()
    if args.seal:
        values = hashes(args.attempt)
        with (args.attempt / "SHA256SUMS").open("x") as stream:
            stream.writelines(f"{sha}  {name}\n" for name, sha in values.items())
        return
    if not args.frozen_index or not args.output:
        p.error("Audit requires --frozen-index and a new --output outside the archive")
    if args.output.resolve().is_relative_to(args.attempt.resolve()):
        p.error("--output must be outside the sealed archive")
    summary, latencies = audit(args.attempt, args.frozen_index)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "summary.json", summary)
    with (args.output / "ecdf.jsonl").open("x") as stream:
        for i, t in enumerate(latencies, 1):
            record(stream, {"latency_s": t, "fraction_of_successes": i / len(latencies),
                            "fraction_of_scheduled": i / summary["offered"]})


if __name__ == "__main__":
    main()
