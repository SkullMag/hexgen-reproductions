"""Select one request from a verified local replay. Requires Python 3.11+ and zstd."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def trace(root, placement, run_id, request_id, out, telemetry=False):
    with (root / "run-ledger.csv").open() as f:
        (row,) = (
            r
            for r in csv.DictReader(f)
            if r["placement"] == placement and r["run_id"] == run_id and r["state"] == "measured"
        )
    pack = (root / row["archive"]).resolve()
    if not pack.is_relative_to(root):
        raise ValueError("Invalid archive path")
    with pack.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("Archive changed")
    join = root / "archive/reports/rank-joins" / (row["attempt"] + ".json")
    ranks = json.loads(join.read_bytes())
    if ranks["archive_sha256"] != row["sha256"]:
        raise ValueError("Rank join belongs to a different archive")
    (req,) = (j for j in ranks["requests"] if j["request_id"] == request_id)
    out.mkdir(exist_ok=False, mode=0o700)
    (out / "selection.json").write_text(json.dumps(dict(run=row, request=req), indent=2))
    count = {}
    # Keep each role's log order. Client offsets and worker clocks have distinct origins.
    with subprocess.Popen(["zstd", "-dc", "--", pack], stdout=subprocess.PIPE) as p:
        with tarfile.open(fileobj=p.stdout, mode="r|") as archive:
            for m in archive:
                key = Path(m.name)
                if (
                    not m.isfile()
                    or len(key.parts) != 2
                    or key.parts[0] not in {"events", "telemetry", "lifecycle", "client"}
                ):
                    continue
                copy = key.as_posix() in {
                    "client/clock.json",
                    "client/case.json",
                    "lifecycle/clocks.json",
                    "lifecycle/clocks-after.json",
                } or (telemetry and key.parent.name == "telemetry" and key.suffix == ".jsonl")
                match = key.parent.name in ("client", "events") and key.suffix == ".jsonl"
                if not (copy or match):
                    continue
                target = out / key
                target.parent.mkdir(exist_ok=True)
                with archive.extractfile(m) as src, target.open("xb") as dest:
                    n = 0
                    for raw in src:
                        if not copy:
                            if request_id.encode() not in raw:
                                continue
                            event = json.loads(raw)
                            if (
                                event.get("request_id") != request_id
                                and event.get("id") != request_id
                                and request_id not in (event.get("request_ids") or [])
                                and request_id not in (event.get("ids") or [])
                            ):
                                continue
                        dest.write(raw)
                        n += 1
                if match:
                    count[m.name] = n
        p.stdout.read()
        if p.wait() or count.get("client/requests.jsonl") != 1:
            raise ValueError("Could not recover exactly one client outcome")
    print(json.dumps(count, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "placement", "run_id", "request_id", "out"):
        parser.add_argument(arg)
    parser.add_argument(
        "--telemetry", action="store_true", help="Include all host and GPU samples for the run"
    )
    a = parser.parse_args()
    trace(Path(a.root).resolve(), a.placement, a.run_id, a.request_id, Path(a.out), a.telemetry)
