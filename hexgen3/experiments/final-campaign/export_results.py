"""Export the public latency data from one or more verified campaign archives."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

COLUMNS = "placement run_id attempt_id engine rate_rpm input_tokens output_tokens seed scheduled complete timeouts mean_penalized_latency_s case_sha256 archive_sha256".split()
OUTCOMES = "placement run_id request_id scheduled_s terminal_s outcome actual_tokens".split()
PROFILES = ("ncsa-gt", "fiu-mixed", "toky-hawi")


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, columns, rows):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(archives, dest):
    profiles = {}
    runs = []
    outcomes = []
    for root in archives:
        manifest = root / "campaign/placement-manifest.json"
        meta = json.loads(manifest.read_bytes())
        profile = meta["placement"]
        if profile not in PROFILES or profile in profiles:
            raise ValueError("Use one archive per placement")
        profiles[profile] = manifest
        idx_path = root / "reports/current/archive-index.json"
        receipt = json.loads((root / "campaign/archive-release-receipt.json").read_bytes())
        idx = json.loads(idx_path.read_bytes())
        verified = {r["run_id"]: r for r in idx["verified_measured_attempts"]}
        if (
            receipt["status"] != "archive_verified"
            or receipt["archive_index_sha256"] != digest(idx_path)
            or idx["verification_errors"]
            or len(verified) != 39
            or meta["queue_sha256"] != idx["queue_sha256"]
        ):
            raise ValueError("Incomplete archive or stale release receipt")
        with (root / "reports/penalized-latency/all-runs.csv").open() as stream:
            for row in csv.DictReader(stream):
                run = row["run_id"]
                r = verified.pop(run)
                if (
                    not r["verified"]
                    or r["slice_id"] != meta["slice_id"]
                    or r["attempt_id"] != row["attempt_id"]
                    or r["archive_sha256"] != row["archive_sha256"]
                    or r["archive_sha256"] != digest(root / r["archive"])
                    or r["outcomes_sha256"] != digest(root / r["outcomes"])
                ):
                    raise ValueError("Changed evidence for " + run)
                runs.append(dict(placement=profile, **{k: row[k] for k in COLUMNS[1:]}))
                clients = [json.loads(line) for line in (root / r["outcomes"]).read_bytes().splitlines()]
                if len({o["request_id"] for o in clients}) != len(clients) or len(clients) != int(
                    row["scheduled"]
                ):
                    raise ValueError("Incomplete outcomes for " + run)
                for o in clients:
                    outcomes.append(
                        dict(
                            placement=profile,
                            run_id=run,
                            request_id=o["request_id"],
                            scheduled_s=o["scheduled_offset_s"],
                            terminal_s=o["terminal_offset_s"],
                            outcome=o["outcome"],
                            actual_tokens=o["actual_output_tokens"],
                        )
                    )
        if verified:
            raise ValueError("Omitted verified runs")
    dest.mkdir(parents=True, exist_ok=False)
    for profile, manifest in profiles.items():
        (dest / (profile + ".json")).write_bytes(manifest.read_bytes())
    write(
        dest / "runs.csv", COLUMNS, sorted(runs, key=lambda x: (PROFILES.index(x["placement"]), x["run_id"]))
    )
    write(
        dest / "outcomes.csv",
        OUTCOMES,
        sorted(outcomes, key=lambda x: (x["placement"], x["run_id"], x["request_id"])),
    )
    checksums = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(dest.iterdir()))
    (dest / "SHA256SUMS").write_text(checksums)
    print(f"Exported {len(runs)} runs and {len(outcomes)} scheduled requests to {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("archive", type=Path, nargs="+")
    args = p.parse_args()
    export(args.archive, args.destination)
