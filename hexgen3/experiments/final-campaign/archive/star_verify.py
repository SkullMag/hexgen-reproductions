"""Independent parallel raw readback. Parses JSONL streams directly from compressed evidence."""

import collections
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from star_pack import check_seal, digest, require, stream_members

INDEX_SHA = "9a71c76e247cde8eeefa44fce7d9de870d2d4ea3d59412fc13255d53c85bc73c"
# The guest and local verifier read the same pinned profile from the campaign.
import os
PROFILE = os.environ.get("HEXGEN_PROFILE", "ncsa-gt")
PROFILES = {
    "ncsa-gt": ("NCSA-GATECH", "5a1e8ba86e3f8343c8a2fed1cc1e382fd78387a4cedf20ee95bf57e4c4d620c8",
                ("ncsa-w3", "ncsa-w3", "gatech-w1", "gatech-w5", "gatech-w3"),
                ("Tesla T4", "Tesla T4", "A30", "A30"), "NCSA  ·  2 × T4    /    Georgia Tech  ·  2 × A30"),
    "fiu-mixed": ("FIU-MIXED", "326b6a71095b86b91b39f85ced617fe1415b89dd59e908e76083ffb920a64dc4",
                  ("fiu-w4", "fiu-w4", "fiu-w5", "fiu-w1", "fiu-w3"),
                  ("Tesla T4", "Tesla T4", "Tesla T4", "Quadro RTX 6000"), "FIU  ·  3 × T4 + Quadro RTX 6000"),
}
PLAN = PROFILE
FLEET, QUEUE_SHA, HOSTS, MODELS, LABEL = PROFILES[PROFILE]
def site_hosts(profile, names):
    """Expand four private-network VMs into five logical ranks."""
    require(len(names)==len(set(names))==4, "Four distinct physical hosts required")
    hosts=(names[0],*names)
    for expected, observed in zip(PROFILES[profile][2], hosts, strict=True):
        require(re.fullmatch(expected.split("-")[0]+r"-w[0-9]+", observed), "Unexpected site or invalid host name")
    return hosts


if os.environ.get("HEXGEN_HOSTS"):
    HOSTS=site_hosts(PROFILE, os.environ["HEXGEN_HOSTS"].split(","))
    if HOSTS!=PROFILES[PROFILE][2]:
        LABEL+="  ·  alternate hosts"

REVISION = "ec052fda178e241c7c443468d2fa1db6618996be"
NODES = ("prefill-1", "prefill-2", "decode-1", "decode-2", "loadgen")
SHARED_HOST_SAMPLERS = {"prefill-1", "decode-1", "decode-2", "loadgen"}
JSON_NAMES = (
    "manifest.json",
    "placement.json",
    "qualifications/deployment.json",
    "qualifications/evidence-index.json",
    "lifecycle/ready-for-gate.json",
    "lifecycle/server-drain.json",
    "lifecycle/collection.json",
    "lifecycle/clocks.json",
    "lifecycle/clocks-after.json",
    "client/arrivals.json",
    "client/case.json",
    "client/clock.json",
    "client/finished.json",
)


def read(path):
    return json.loads(path.read_bytes())


def enrolled(durable):
    index, queue = durable / "frozen/index.json", durable / "campaign/queue.json"
    require(digest(index) == INDEX_SHA and digest(queue) == QUEUE_SHA, "parallel campaign frozen index or queue changed")
    cells = read(queue)["cells"]
    require(len({x["run_id"] for x in cells}) == len(cells) == 39, "Unexpected parallel enrollment")
    return cells


def history_percentile(sorted_success, n, p):
    pos = math.ceil(n * p / 100) - 1
    return sorted_success[pos] if pos < len(sorted_success) else None


def result_rows(terminals, trace, offsets, cell):
    require(
        len(set(terminals)) == len(trace) == len(offsets) == cell["offered"],
        "Missing terminal IDs or offsets",
    )
    rows = []
    for index, (prompt, offset) in enumerate(zip(trace, offsets)):
        rid = prompt["request_id"]
        row = terminals[rid]
        submitted = row["submitted_offset_s"]
        terminal = row["terminal_offset_s"]
        tokens = row["generated_token_ids"]
        require(
            row["index"] == index
            and row["prompt_id"] == prompt["id"]
            and row["scheduled_offset_s"] == offset
            and row["input_tokens"] == len(prompt["input_ids"]) == cell["input_tokens"]
            and row["requested_output_tokens"] == prompt["max_new_tokens"] == cell["output_tokens"],
            f"Frozen schedule, token lengths or request mismatch: {rid}",
        )
        require(
            isinstance(tokens, list)
            and len(tokens) == row["actual_output_tokens"]
            and all(type(token) is int and token >= 0 for token in tokens),
            f"Unaccounted output tokens {rid}",
        )
        require(
            math.isfinite(terminal) and (submitted is None or math.isfinite(submitted)),
            f"Invalid timestamp {rid}",
        )
        if submitted is not None:
            require(
                terminal >= submitted and submitted >= offset - 0.001,
                f"Invalid submission or terminal order {rid}",
            )
        full = row["outcome"] == "success" and len(tokens) == cell["output_tokens"]
        latency = terminal - offset
        require(not full or latency >= 0 and submitted is not None, f"Unsubmitted success {rid}")
        rows.append(
            {
                "request_id": rid,
                "outcome": row["outcome"],
                "http_status": row.get("http_status"),
                "error": row.get("error"),
                "scheduled_offset_s": offset,
                "submitted_offset_s": submitted,
                "terminal_offset_s": terminal,
                "submission_lag_s": None if submitted is None else submitted - offset,
                "first_token_offset_s": row.get("first_token_offset_s"),
                "actual_output_tokens": len(tokens),
                "full_response": full,
                "full_latency_s": latency if full else None,
                "output_token_ids_sha256": hashlib.sha256(
                    json.dumps(tokens, separators=(",", ":")).encode()
                ).hexdigest(),
            }
        )
    return rows


def validate_physical(placement, telemetry, assignment):
    nodes = placement["nodes"]
    require(
        set(nodes) == set(NODES) and all(
            n["site"].upper() == HOSTS[NODES.index(role)].split("-")[0].upper()
            for role, n in nodes.items()
        ),
        "parallel campaign site or allocation mismatched",
    )
    roles = {}
    require(set(telemetry) in (SHARED_HOST_SAMPLERS, set(NODES)), "Missing physical host sampler")
    shared = "prefill-2" not in telemetry
    if shared:
        require(
            nodes["prefill-1"]["host"] == nodes["prefill-2"]["host"]
            and nodes["prefill-1"]["nic_pci"] == nodes["prefill-2"]["nic_pci"]
            and nodes["prefill-1"]["address"] == nodes["prefill-2"]["address"],
            "A shared prefill sampler requires the same physical host, NIC and data address",
        )
    for node in NODES:
        collector = "prefill-1" if shared and node == "prefill-2" else node
        t = telemetry[collector]
        expected = 0 if node == "loadgen" else 2 if shared and node.startswith("prefill-") else 1
        require(
            t["samples"] >= 2 and len(t["gpus"]) == expected,
            f"Incomplete GPU or host sampling at {collector}",
        )
        if expected:
            gpu_index = int(nodes[node].get("gpu_index", 0))
            identity = t["gpus"][gpu_index if expected > 1 else 0]
        else:
            identity = None, None, None
        roles[node] = dict(
            host=nodes[node]["host"],
            site=nodes[node]["site"],
            nic_pci=nodes[node]["nic_pci"],
            gpu_uuid=identity[0],
            gpu_model=identity[1],
            gpu_pci=identity[2],
            telemetry_sampler=collector,
        )
        require(roles[node]["host"] and roles[node]["nic_pci"], f"Missing host or NIC binding for {node}")
    require(len({roles[n]["gpu_uuid"] for n in NODES if n != "loadgen"}) == 4, "Repeated physical GPU")
    require(assignment == "A", "Only the parallel campaign assignment is enrolled")
    for node, host in zip(NODES, HOSTS):
        require(roles[node]["host"].split(".")[0] == host, f"Unexpected {assignment} binding at {node}")
    for node, expected in zip(NODES, MODELS):
        model = roles[node]["gpu_model"].lower().removeprefix("nvidia ")
        require(
            model == expected.lower(),
            f"Wrong observed GPU model at {node}",
        )
    return roles


def audit(durable, raw, aid, cell, expected_seal=None):
    require(re.fullmatch(re.escape(cell["run_id"]) + r"-m\d+", aid), "Attempt ID outside enrollment")
    run = cell["run_id"]
    frozen = durable / "frozen" / cell["case_id"]
    pinned = {
        "case.json": cell["frozen_case_sha256"],
        "trace.jsonl": cell["trace_sha256"],
        "arrivals.json": cell["arrivals_sha256"],
    }
    require(all(digest(frozen / k) == v for k, v in pinned.items()), "Durable frozen input changed")
    with (frozen / "trace.jsonl").open() as trace_file:
        trace = [json.loads(line) for line in trace_file]
    ids = {p["request_id"] for p in trace}
    require(len(ids) == cell["offered"], "Duplicate frozen IDs")
    terminals, stage_counts, batches, transfers = {}, collections.Counter(), set(), set()
    lifecycle, submitted = collections.Counter(), collections.Counter()
    ranks = set()
    samples = collections.defaultdict(
        lambda: dict(samples=0, first_utc_ns=None, last_utc_ns=None, max_gap_s=0.0, gpus=())
    )

    def handler(name):
        is_event = name.startswith("events/") and name.endswith(".jsonl")
        is_telem = name.startswith("telemetry/") and name.endswith(".jsonl")
        if (
            not is_event
            and not is_telem
            and name
            not in ("lifecycle/guest-events.jsonl", "client/requests.jsonl", "client/client-events.jsonl")
        ):
            return None

        def row(r):
            require(
                r.get("run_id") == run and r.get("attempt_id") == aid and r.get("schema_version") == 1,
                f"Wrong run/attempt/schema in {name}",
            )
            if is_telem:
                node = r["node"]
                require(
                    node in NODES and name == f"telemetry/{node}.jsonl", "Telemetry node filename disagrees"
                )
                t = samples[node]
                now = r["utc_ns"]
                if t["first_utc_ns"] is None:
                    t["first_utc_ns"] = now
                t["last_utc_ns"] = now
                t["max_gap_s"] = max(t["max_gap_s"], r.get("gap_s") or 0.0)
                t["samples"] += 1
                if r["gpus"] is None:
                    gaps = t.setdefault(
                        "gpu_counter_unavailable",
                        {"samples": 0, "first_utc_ns": now, "last_utc_ns": now, "reasons": {}},
                    )
                    reason = (
                        r.get("unavailable", {}).get("gpu")
                        or r.get("unavailable", {}).get("gpus")
                        or "GPU sampler returned null"
                    )
                    gaps["samples"] += 1
                    gaps["last_utc_ns"] = now
                    gaps["reasons"][reason] = gaps["reasons"].get(reason, 0) + 1
                else:
                    devices = tuple((g["uuid"], g["model"], g["pci_bus_id"]) for g in r["gpus"])
                    if devices:
                        require(
                            not t["gpus"] or t["gpus"] == devices, f"GPU ordering or UUID changed on {node}"
                        )
                        t["gpus"] = devices
            elif is_event:
                event = r["event"]
                ranks.add((name.split("/")[1], r.get("rank"), r.get("role")))
                stage_counts[event] += 1
                if event in ("batch_membership", "microbatch_membership"):
                    batches.update(ids.intersection(r.get("request_ids") or []))
                if r.get("transfer_id"):
                    transfers.add((r["transfer_id"], r.get("rank"), event))
            elif name == "client/requests.jsonl":
                rid = r["request_id"]
                require(rid in ids and rid not in terminals, f"Unexpected or repeated terminal ID {rid}")
                terminals[rid] = r
            elif name == "client/client-events.jsonl":
                require(r["request_id"] in ids, "Foreign measured client event")
                if r["event"] == "submit":
                    submitted[r["request_id"]] += 1
            else:
                lifecycle[r["event"]] += 1

        return row

    sums, js, sizes = stream_members(raw, JSON_NAMES, handler)
    seal_sha = check_seal(sums, js, expected_seal)
    m, clock, finish = (js[k] for k in ("manifest.json", "client/clock.json", "client/finished.json"))
    engine = cell["engine"]
    require(
        all(
            m.get(k) == v
            for k, v in {
                "fleet": "STAR",
                "star_assignment": cell["assignment"],
                "run_id": run,
                "attempt_id": aid,
                "experiment_purpose": "star_factors",
                "window_s": 300,
                "offered": cell["offered"],
                "seed": 20261202,
                "rate_rpm": cell["rate_rpm"],
                "timeout_from_scheduled_s": 180,
                "max_drain_after_window_s": 240,
                "telemetry_interval_s": 1,
                "model_revision": REVISION,
                "engine": "H3" if engine == "H3fixed" else engine,
            }.items()
        )
        and m["precision"].lower() == "fp16"
        and not m.get("detailed")
        and not m.get("profile_request_id"),
        "Run manifest differs from enrollment",
    )
    require(
        all(sums[f"client/{k}"] == sha for k, sha in pinned.items())
        and m["case_sha256"] == pinned["case.json"]
        and m["sha256"] == {k: v for k, v in pinned.items() if k != "case.json"},
        "Archived case or manifest is unpaired",
    )
    require(
        all(
            clock.get(k) == v
            for k, v in {
                "arrival_window_s": 300,
                "timeout_from_scheduled_s": 180,
                "max_drain_after_window_s": 240,
            }.items()
        )
        and not finish["interrupted"]
        and finish["terminal_rows"] == cell["offered"],
        "Client window, drain or terminal accounting is incomplete",
    )
    qual = js["qualifications/deployment.json"]
    require(
        qual["status"] == "qualified"
        and all(qual[k] == m[k] for k in ("engine", "fleet", "model_revision", "precision", "slice_id")),
        "Run lacks matching successful deployment qualification",
    )
    require(
        qual.get("star_assignment") == cell["assignment"]
        and cell["input_tokens"] <= qual.get("qualification_length_cap", 1024)
        and cell["output_tokens"] <= qual["qualification_output_cap"]
        and qual["evidence"]["placement"]["sha256"] == sums["placement.json"],
        "Qualification caps or parallel campaign assignment differ",
    )
    for item in js["qualifications/evidence-index.json"].values():
        require(
            item["archive_path"].startswith("qualifications/files/")
            and sums[item["archive_path"]] == item["sha256"],
            "Detached qualification evidence",
        )
    if engine == "H3fixed":
        require(
            clock["stream_requested"]
            and m.get("engine_version") == "H3-fixed-stream-v1"
            and m.get("response_path_variant") == "hold_prefill_response"
            and not m.get("buffered_response")
            and m["router_source_sha256"]
            == "d71be8cef0481f828b5a0106332cffa697e1fb3b4f527546b98e7fc066dca758"
            and m["router_patch_sha256"] == "6085e50cad904be5c00de81f86ee8e06988c64ecefcae722b4e1366d2ac99645"
            and m["h3_role_seeds"]["sha256"] == sums["qualifications/h3-role-seeds.json"],
            "Missing fixed streaming H3 control",
        )
    place = js["placement.json"]
    require(place["slice_id"] == m["slice_id"], "Placement slice mismatches run")
    bookings = [read(path) for path in (durable / "campaign/booking").glob("*/reservation.json")]
    require(
        any(
            (b["name"], b["slice_id"], b["plan_sha256"]) == (place["name"], m["slice_id"], place["plan_sha256"])
            for b in bookings
        )
        and place.get("star_plan_fleet") == PLAN
        and place.get("star_assignment") == cell["assignment"]
        and place.get("fleet") == "STAR",
        "Captured allocation and assignment do not match a retained parallel campaign reservation",
    )
    roles = validate_physical(place, samples, cell["assignment"])
    gate, drain = js["lifecycle/ready-for-gate.json"], js["lifecycle/server-drain.json"]
    require(
        gate["saw_empty"]
        and gate["warmup_count"] > 0
        and gate["utc_ns"] <= clock["origin_utc_ns"]
        and not js["lifecycle/collection.json"]["errors"]
        and lifecycle["gate_opened"] == lifecycle["measured_start"] == lifecycle["measured_finished"] == 1,
        "Warm/empty-gate, collection or lifecycle evidence incomplete",
    )
    summaries = {}
    require(set(m["telemetry_nodes"]) == set(samples), "Manifest and raw sampler names differ")
    for node in m["telemetry_nodes"]:
        t = samples[node]
        tolerance = max(
            js[f"lifecycle/{key}.json"]["clock_uncertainty_ns"][node] for key in ("clocks", "clocks-after")
        )
        # Allow one nominal sample period at the endpoints in addition to the measured clock bound.
        starts = (t["first_utc_ns"] - gate["warmup_start_utc_ns"]) / 1e9
        ends = (t["last_utc_ns"] - max(finish["final_utc_ns"], drain["utc_ns"])) / 1e9
        require(
            starts <= 1 + tolerance / 1e9 and ends >= -1 - tolerance / 1e9,
            f"Telemetry misses warmup/drain on {node}",
        )
        require(f"lifecycle/{node}-effective.json" in sums, f"Missing runtime snapshot for {node}")
        summaries[node] = {k: v for k, v in t.items() if k != "gpus"} | {
            "clock_uncertainty_ns": tolerance,
            "start_minus_warmup_s": starts,
            "end_minus_drain_s": ends,
        }
    require(
        stage_counts
        and set(samples) - {"loadgen"}
        <= {next((n for n in NODES if path.startswith(n + "-")), None) for path, _, _ in ranks},
        "Missing GPU role event journals",
    )
    rows = result_rows(terminals, trace, js["client/arrivals.json"]["offsets_s"], cell)
    require(
        submitted
        == collections.Counter(r["request_id"] for r in rows if r["submitted_offset_s"] is not None),
        "Submit events and terminal records disagree",
    )
    full = [r for r in rows if r["full_response"]]
    require(all(r["request_id"] in batches for r in full), "A full response has no joined batch")
    ordered = sorted(r["full_latency_s"] for r in full)
    ontime = {str(d): sum(x <= d for x in ordered) for d in (30, 60, 120)}
    return {
        "schema_version": 1,
        "attempt_id": aid,
        "run_id": run,
        "archive_sha256": digest(raw),
        "sha256sums_digest": seal_sha,
        "compressed_bytes": raw.stat().st_size,
        "logical_bytes": sum(sizes.values()),
        "regular_files": len(sums),
        "slice_id": m["slice_id"],
        "physical_assignment": roles,
        "case_sha256": pinned["case.json"],
        "trace_sha256": pinned["trace.jsonl"],
        "arrivals_sha256": pinned["arrivals.json"],
        "engine": engine,
        "assignment": cell["assignment"],
        "input_tokens": cell["input_tokens"],
        "output_tokens": cell["output_tokens"],
        "nominal_rpm": cell["rate_rpm"],
        "offered": len(rows),
        "realized_arrivals_per_min": len(rows) / 5,
        "full_responses": len(full),
        "outcome_counts": dict(collections.Counter(r["outcome"] for r in rows)),
        "completed_within_s": ontime,
        "attainment_60s": ontime["60"] / len(rows),
        "p50_s": history_percentile(ordered, len(rows), 50),
        "p95_s": history_percentile(ordered, len(rows), 95),
        "p99_s": history_percentile(ordered, len(rows), 99),
        "percentile_policy": "Nearest rank over every scheduled ID. Incomplete or failed responses have infinite latency. Null means unattained.",
        "mean_successful_s": statistics.mean(ordered) if ordered else None,
        "full_in_300s": sum(r["terminal_offset_s"] <= 300 for r in full),
        "client_drain_s": max(0, finish["final_offset_s"] - 300),
        "telemetry": summaries,
        "joined_batch_ids_request_count": len(batches),
        "event_counts": dict(stage_counts),
        "rank_event_transfer_keys": len(transfers),
        "server_drain_observed_empty": drain["all_empty"],
        "manifest_unavailable": m.get("unavailable"),
    }, rows
