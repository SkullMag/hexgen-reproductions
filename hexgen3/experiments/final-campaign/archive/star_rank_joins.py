"""Join each scheduled STAR request to per-role batches and server completion on the same arm."""

import argparse
import collections
from pathlib import Path

from star_pack import check_seal, digest, put, require, stream_members
from star_verify import read


def join_attempt(durable, receipt):
    raw = durable / receipt["archive"]
    require(digest(raw) == receipt["archive_sha256"], "Archive SHA-256 changed")
    clients = {}
    batches = collections.defaultdict(lambda: collections.defaultdict(set))
    completions = collections.defaultdict(list)
    measured = set()

    def make_handler(name):
        if name == "client/trace.jsonl":
            return lambda row: measured.add(row["request_id"])
        if not (name == "client/requests.jsonl" or name.startswith("events/") and name.endswith(".jsonl")):
            return None

        def accept(row):
            require(row["attempt_id"] == receipt["attempt_id"] and row["run_id"] == receipt["run_id"],
                    "Event outside the measured attempt")
            if name == "client/requests.jsonl":
                rid = row["request_id"]
                require(rid not in clients, "Repeated client ID")
                clients[rid] = row
            elif row["event"] in ("batch_membership", "microbatch_membership"):
                for rid in row["request_ids"]:
                    batches[rid][row["role"]].add(row["batch_id"])
            elif row["event"] == "server_completion":
                completions[row["request_id"]].append(row)

        return accept

    sums, values, _ = stream_members(raw, rows=make_handler)
    check_seal(sums, values, receipt["sha256sums_digest"])
    require(set(clients) == measured and len(measured) == receipt["offered"], "Missing scheduled IDs")
    expected = (["prefill-0", "prefill-1", "attn", "ffn-0", "ffn-1"] if receipt["engine"] == "H3fixed"
                else [f"rank-{n}" for n in range(4)])
    requests = []
    for rid in sorted(measured):
        client = clients[rid]
        out = client["generated_token_ids"]
        full = client["outcome"] == "success" and len(out) == client["requested_output_tokens"]
        server = completions[rid]
        end = server[0] if len(server) == 1 else {}
        tokens = end.get("output_ids", end.get("token_ids"))
        reason = end.get("finish_reason") or end.get("status")
        if isinstance(reason, dict):
            reason = reason.get("type")
        requests.append({
            "request_id": rid,
            "batch_counts": {k: len(v) for k, v in sorted(batches[rid].items())},
            "missing_batch_roles": sorted(set(expected) - set(batches[rid])),
            "client_outcome": client["outcome"],
            "client_full": full,
            "client_tokens": len(out),
            "server_completion_events": len(server),
            "server_status": reason,
            "server_tokens": None if tokens is None else len(tokens),
            "exact_token_match": None if tokens is None else tokens == out,
            "client_matches_server_prefix": None if tokens is None or not out else out == tokens[:len(out)],
        })
    full = [r for r in requests if r["client_full"]]
    require(len(full) == receipt["full_responses"], "Full-response count changed")
    return {
        "schema_version": 1,
        "attempt_id": receipt["attempt_id"],
        "archive_sha256": receipt["archive_sha256"],
        "scheduled": len(measured),
        "full_client_responses": len(full),
        "batch_joined_ids_by_role": {role: sum(role in r["batch_counts"] for r in requests) for role in expected},
        "full_with_every_batch_role": sum(not r["missing_batch_roles"] for r in full),
        "full_with_exact_server_tokens": sum(r["exact_token_match"] is True for r in full),
        "server_observation_counts": dict(collections.Counter(
            r["server_status"] or "unobserved_or_ambiguous" for r in requests)),
        "requests": requests,
    }


def publish(durable, rebuild=False):
    base = durable / "reports/rank-joins"
    index = read(durable / "reports/current/archive-index.json")
    attempts = []
    for receipt in index["verified_measured_attempts"]:
        dest = base / (receipt["attempt_id"] + ".json")
        if rebuild or not dest.is_file():
            put(dest, join_attempt(durable, receipt))
        info = read(dest)
        require(info["archive_sha256"] == receipt["archive_sha256"], "Rank join bound to a different capture")
        attempts.append({k: v for k, v in info.items() if k != "requests"} |
                        {"report": str(dest.relative_to(durable)), "report_sha256": digest(dest)})
    put(base / "index.json", {"schema_version": 1, "attempts": attempts})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--durable", type=Path, required=True)
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    publish(args.durable.resolve(), args.rebuild)
