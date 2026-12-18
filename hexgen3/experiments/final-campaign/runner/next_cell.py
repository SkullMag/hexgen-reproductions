"""Print the earliest eligible pending STAR cell without modifying dispatcher state."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "archive"))
from common import digest, load_case

TERMINAL = {"measured", "failed qualification", "unsupported", "unavailable", "failed"}


def pending(durable, eligible):
    campaign = durable / "campaign"
    queue = json.loads((campaign / "queue.json").read_bytes())
    valid = json.loads((campaign / "workload-validation.json").read_bytes())
    if (
        digest(campaign / "queue.json") != valid["queue_sha256"]
        or digest(durable / "frozen/index.json") != queue["frozen_index_sha256"]
    ):
        raise ValueError("Enrollment or inventory changed after freeze")
    idx = durable / "reports/current/archive-index.json"
    already = set()
    if idx.is_file():
        summary = json.loads(idx.read_bytes())
        already.update(entry["run_id"] for entry in summary.get("verified_measured_attempts", []))
        already.update(
            entry["run_id"]
            for entry in summary.get("coverage", [])
            if entry.get("status") in TERMINAL and "run_id" in entry
        )
    for cell in queue["cells"]:
        if cell["run_id"] in already or (cell["assignment"], cell["engine"]) not in eligible:
            continue
        folder = durable / "frozen" / cell["case_id"]
        case, _, _ = load_case(folder)
        if digest(folder / "case.json") != cell["frozen_case_sha256"] or case["sha256"] != {
            "trace.jsonl": cell["trace_sha256"],
            "arrivals.json": cell["arrivals_sha256"],
        }:
            raise ValueError(f"Queue and frozen workload disagree on {cell['run_id']}")
        yield cell


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("durable", type=Path)
    p.add_argument(
        "--eligible",
        nargs="+",
        required=True,
        choices=[f"{a}:{e}" for a in ("A", "B") for e in ("H1", "H2", "H3fixed")],
        help="Assignments and engine builds with current qualification and headroom",
    )
    p.add_argument("--limit", type=int, default=1)
    a = p.parse_args()
    if a.limit <= 0:
        p.error("limit must be positive")
    from itertools import islice

    print(
        json.dumps(
            list(islice(pending(a.durable, {tuple(pair.split(":")) for pair in a.eligible}), a.limit)),
            indent=2,
        )
    )
