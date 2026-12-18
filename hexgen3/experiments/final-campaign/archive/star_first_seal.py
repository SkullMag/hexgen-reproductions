"""Recheck the first local receipt against its initial host hardware inventory."""

import argparse
import json
import re
import subprocess
import tarfile
from pathlib import Path

from star_pack import digest, put, require, stream_members
from star_rank_joins import join_attempt
from star_verify import audit, enrolled, read


def hardware_inventory(durable, slice_id):
    base = durable / "qualification/initial-hardware"
    hardware = base / "raw.tar.zst"
    receipt = read(base / "capsule-receipt.json")
    require(receipt["archive_sha256"] == digest(hardware), "Hardware SHA mismatch")
    hashes, metadata, _ = stream_members(hardware, ["identity.json"])
    require(hashes == read(base / "member-hashes.json"), "Inventory seal mismatch")
    require(metadata["identity.json"]["slice_id"] == slice_id, "Inventory slice changed")
    expected = {}
    with subprocess.Popen(["zstd", "-dc", hardware], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for entry in tf:
                for line in tf.extractfile(entry).read().decode().splitlines():
                    if not re.match(r"^\d+, GPU-", line):
                        continue
                    idx, uuid, model, pci, _, _ = line.split(", ")
                    role = entry.name.removesuffix(".txt")
                    if role == "prefill-1":
                        role = "prefill-" + str(int(idx) + 1)
                    require(role not in expected, f"Repeated GPU identity in {entry.name}")
                    expected[role] = (uuid, model, pci)
        proc.stdout.read()
        require(proc.wait() == 0, "Hardware decompression failed")
    require(set(expected) == {"prefill-1", "prefill-2", "decode-1", "decode-2"}, "Wrong hardware roles")
    return expected, receipt["archive_sha256"]


def recheck(durable):
    index = read(durable / "reports/current/archive-index.json")
    row = min(index["verified_measured_attempts"], key=lambda x: x["verified_utc"])
    cell = next(c for c in enrolled(durable) if c["run_id"] == row["run_id"])
    raw = durable / row["archive"]
    require(digest(raw) == row["archive_sha256"], "Pack digest mismatch")
    require(digest(durable / row["source_audit"]) == row["source_audit_sha256"], "Source audit changed")
    seal = read(durable / row["source_audit"])
    s, outcomes = audit(durable, raw, row["attempt_id"], cell, seal["archive_sha256sums_digest"])
    require(s == read(durable / row["summary"]), "Summary differs")
    require(outcomes == [json.loads(line) for line in (durable / row["outcomes"]).read_bytes().splitlines()],
            "Request table differs")
    require(s["outcome_counts"] == seal["outcome_counts"], "Engine outcome counts mismatch")
    joins = join_attempt(durable, row)
    expected, hardware_sha = hardware_inventory(durable, s["slice_id"])
    for role, data in expected.items():
        t = s["physical_assignment"][role]
        require((t["gpu_uuid"], t["gpu_model"], t["gpu_pci"]) == data, f"Physical device differs: {role}")
    result = {k: s[k] for k in ("attempt_id", "slice_id", "archive_sha256", "regular_files",
                                "full_responses", "offered", "mean_successful_s", "outcome_counts",
                                "joined_batch_ids_request_count", "rank_event_transfer_keys",
                                "server_drain_observed_empty")}
    result.update(hardware_sha256=hardware_sha, all_physical_gpus_match_initial_inventory=True,
                  matched_client_outcomes=len(outcomes), full_with_exact_server_tokens=joins["full_with_exact_server_tokens"],
                  full_with_every_batch_role=joins["full_with_every_batch_role"],
                  max_sampler_gap_s=max(t["max_gap_s"] for t in s["telemetry"].values()))
    path = durable / "campaign/archive-watcher/first-seal-recheck.json"
    if path.exists():
        require(read(path) == result, "First receipt recheck changed")
    else:
        put(path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("durable", type=Path)
    print(json.dumps(recheck(parser.parse_args().durable.resolve()), indent=2))
