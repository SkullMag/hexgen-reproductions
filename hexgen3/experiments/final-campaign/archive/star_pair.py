"""Verified first H2 and H1 pair. Read only canonical local receipts."""

import json
from star_pack import digest, put, require
from star_verify import read


def publish(durable):
    index = read(durable / "reports/current/archive-index.json")
    ids = [f"StarA-{engine}-W1-r12-s20261202" for engine in ("H2", "H1")]
    byid = {r["run_id"]: r for r in index["verified_measured_attempts"]}
    if any(k not in byid for k in ids):
        return None
    arms = []
    cohorts = []
    rows = []
    for rid in ids:
        r = byid[rid]
        s = read(durable / r["summary"])
        with (durable / r["outcomes"]).open() as outcome_file:
            outcomes = [json.loads(line) for line in outcome_file]
        require(
            digest(durable / r["outcomes"]) == r["outcomes_sha256"]
            and digest(durable / r["summary"]) == r["summary_sha256"],
            f"First-pair source changed after independent readback {rid}",
        )
        require(
            s["offered"] == len(outcomes) == 87 and s["input_tokens"] == 128 and s["output_tokens"] == 64,
            "Wrong five-minute anchor case",
        )
        rows.append(outcomes)
        cohorts.append(s)
        arms.append(
            {
                k: s[k]
                for k in (
                    "assignment",
                    "attempt_id",
                    "run_id",
                    "slice_id",
                    "offered",
                    "full_responses",
                    "outcome_counts",
                    "completed_within_s",
                    "p50_s",
                    "p95_s",
                    "p99_s",
                    "physical_assignment",
                )
            }
            | {
                "archive": r["archive"],
                "archive_sha256": r["archive_sha256"],
                "receipt": r["receipt"],
                "receipt_sha256": digest(durable / r["receipt"]),
                "summary_sha256": r["summary_sha256"],
                "outcomes_sha256": r["outcomes_sha256"],
            }
        )
    a, b = cohorts
    require(
        all(a[k] == b[k] for k in ("slice_id", "trace_sha256", "arrivals_sha256", "case_sha256")),
        "First pair differs in inputs or allocation",
    )
    ra, rb = rows
    require(
        [(x["request_id"], x["scheduled_offset_s"]) for x in ra]
        == [(x["request_id"], x["scheduled_offset_s"]) for x in rb],
        "Anchor pair has different literal scheduled IDs or offsets",
    )
    pa, pb = a["physical_assignment"], b["physical_assignment"]
    require(pa == pb, "Anchor pair changed GPU, NIC or load generator binding")
    jointly = [(x, y) for x, y in zip(ra, rb) if x["full_response"] and y["full_response"]]
    report = {
        "schema_version": 1,
        "status": "verified",
        "scheduled": 87,
        "case_sha256": a["case_sha256"],
        "trace_sha256": a["trace_sha256"],
        "arrivals_sha256": a["arrivals_sha256"],
        "identical_scheduled_ids_and_offsets": True,
        "identical_prefill_and_loadgen": True,
        "identical_decode_gpu_nic": True,
        "jointly_full_64_token_responses": len(jointly),
        "exact_64_token_sequence_agreement": sum(
            x["output_token_ids_sha256"] == y["output_token_ids_sha256"] for x, y in jointly
        ),
        "arms": arms,
    }
    outfile = durable / "campaign/archive-watcher/first-anchor-pair.json"
    put(outfile, report)
    return report
