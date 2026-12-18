"""Submit, inspect or release one recorded campaign reservation. Store receipts off Git."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

from fabrictestbed_extensions.fablib.fablib import FablibManager


PROVISION = Path(__file__).resolve().parents[4] / "hexgen1/source/deploy/fabric/reproducibility"
sys.path.insert(0, str(PROVISION))
import provision


def utc():
    return datetime.datetime.now(datetime.UTC).isoformat()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["submit", "inspect", "extend", "release"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--token", required=True, type=Path)
    parser.add_argument("--hours", type=int, default=12)
    parser.add_argument(
        "--start", type=datetime.datetime.fromisoformat, help="Timezone-aware start for a future reservation"
    )
    parser.add_argument("--archive-receipt", type=Path)
    parser.add_argument(
        "--until", type=datetime.datetime.fromisoformat, help="Exact timezone-aware end for extension"
    )
    args = parser.parse_args()
    if args.hours <= 0 or (args.start and (args.start.tzinfo is None or args.action != "submit")):
        parser.error("Use positive lease hours and a timezone-aware advance start on submit only")
    if (args.action == "extend") != bool(args.until) or (args.until and args.until.tzinfo is None):
        parser.error("Supply --until with an explicit timezone when extending a campaign slice")
    os.umask(0o077)
    run = args.directory.resolve()
    plan = provision.validate(json.loads((run / "plan.json").read_text()))
    record_path = run / "reservation.json"
    record = json.loads(record_path.read_text()) if record_path.is_file() else {}
    name = plan["slice_name"]
    if not name.startswith("hexgen-final-") or record.get("name", name) != name:
        raise ValueError("Campaign reservation name mismatch")
    fab = FablibManager(
        fabric_rc=str(args.config),
        id_token=json.loads(args.token.read_text())["id_token"],
        no_ssh=True,
        validate_config=False,
        auto_token_refresh=False,
        data_dir=str(run),
        log_file=str(run / "fablib.log"),
        log_level="ERROR",
    )
    if args.action == "submit":
        if record or fab.get_slices(slice_name=name):
            raise ValueError("Existing reservation or receipt; inspect before retrying")
        sl, _ = provision.build(fab, plan, name)
        lease = {"lease_in_hours": args.hours}
        if args.start:
            start = args.start.astimezone(datetime.UTC)
            if start <= datetime.datetime.now(datetime.UTC):
                raise ValueError("Advance start is in the past")
            lease.update(
                lease_start_time=start, lease_end_time=start + datetime.timedelta(hours=args.hours, minutes=2)
            )
        record = {
            "schema_version": 1,
            "name": name,
            "owner": plan["owner"],
            "hours": args.hours,
            "advance_start": args.start.isoformat() if args.start else None,
            "requested_utc": utc(),
            "plan_sha256": hashlib.sha256((run / "plan.json").read_bytes()).hexdigest(),
        }
        with record_path.open("x") as f:
            json.dump(record, f, indent=2)
        record["slice_id"] = sl.submit(wait=False, post_boot_config=False, **lease)
        save(record_path, record)
        print(name, record["slice_id"], flush=True)
        return
    if not record or record["plan_sha256"] != hashlib.sha256((run / "plan.json").read_bytes()).hexdigest():
        raise ValueError("Missing recorded submission or plan changed")
    if args.action != "inspect" and not record.get("slice_id"):
        raise ValueError("Inspect the recorded submission first")
    slices = fab.get_slices(slice_id=record.get("slice_id"), slice_name=name, excludes=[])
    if len(slices) != 1 or slices[0].get_name() != name:
        raise ValueError("Unable to resolve the recorded slice uniquely")
    (sl,) = slices
    if record.get("slice_id") and sl.get_slice_id() != record["slice_id"]:
        raise ValueError("Slice ID mismatch")
    record["slice_id"] = sl.get_slice_id()
    save(record_path, record)
    if args.action == "extend":
        end = args.until.astimezone(datetime.UTC)
        current = datetime.datetime.strptime(sl.get_lease_end(), "%Y-%m-%d %H:%M:%S %z")
        if end <= current:
            raise ValueError("Lease extension must increase the existing end")
        event = {
            "utc": utc(),
            "slice_id": sl.get_slice_id(),
            "old_end": current.isoformat(),
            "requested_end": end.isoformat(),
        }
        with (run / "extensions.jsonl").open("a") as stream:
            print(json.dumps(event | {"event": "request"}), file=stream, flush=True)
            fab.get_manager().renew_slice(
                slice_id=sl.get_slice_id(), lease_end_time=end.strftime("%Y-%m-%d %H:%M:%S %z")
            )
            print(json.dumps(event | {"event": "submitted"}), file=stream, flush=True)
        print("extension submitted", name, end.isoformat())
        return
    if args.action == "release":
        if args.archive_receipt is None:
            raise ValueError("Provide the verified durable archive receipt")
        root = run.parent / "archive"
        if args.archive_receipt.resolve() != root / "campaign/archive-release-receipt.json":
            raise ValueError("Expected the local campaign release receipt")
        proof = json.loads(args.archive_receipt.read_bytes())
        index = root / "reports/current/archive-index.json"
        if not (
            proof["status"] == "archive_verified"
            and proof["verified_count"] == 39
            and proof["final_guest_handoff"]["status"] == "verified"
            and not proof["pending_run_ids"]
            and proof["slice_ids"] == [sl.get_slice_id()]
            and hashlib.sha256(index.read_bytes()).hexdigest() == proof["archive_index_sha256"]
            and {n.get_name(): n.get_host() for n in sl.get_nodes()}
            == {n["name"]: n["host"] for n in plan["nodes"]}
        ):
            raise ValueError("Archive or allocation does not match the completed run")
        sl.delete()
        print("release requested", name)
        return
    state = sl.get_state()
    if state in ("Dead", "Closed"):
        save(run / "closed.json", dict(name=name, slice_id=sl.get_slice_id(), state=state, utc=utc()))
        print(name, state)
        return
    details = {}
    for node in sl.get_nodes() if state == "StableOK" else ():
        details[node.get_name()] = {
            "host": node.get_host(),
            "site": node.get_site(),
            "management_ip": str(node.get_management_ip()),
            "username": node.get_username(),
            "nic_pci": node.get_component("qwen-data").get_pci_addr(),
        }
    value = {
        "schema_version": 1,
        "utc": utc(),
        "slice_id": sl.get_slice_id(),
        "state": state,
        "nodes": details,
    }
    history = run / "states.jsonl"
    with history.open("a") as f:
        print(json.dumps(value, default=str), file=f)
    print(name, state, list(details))
    if state == "StableOK":
        specs = {n["name"]: n for n in plan["nodes"]}
        for member in plan["networks"][0]["members"]:
            role = member["node"]
            row = details[role]
            if row["host"] != specs[role]["host"] or row["site"] != specs[role]["site"]:
                raise ValueError(f"Unplanned host allocation for {role}")
            row["address"] = member["address"]
            devices = specs[role].get("components", [])
            row["gpu"] = devices[0]["model"].removeprefix("GPU_") if devices else None
            if isinstance(row["nic_pci"], list):
                (row["nic_pci"],) = row["nic_pci"]
        if plan.get("rank_aliases"):
            aliases = {
                role: dict(details[vm], vm=vm, gpu_index=index)
                for role, (vm, index) in plan["rank_aliases"].items()
            }
            value["nodes"] = {**aliases, "loadgen": details["loadgen"]}
        value.update(
            name=name,
            fleet=plan["fleet"],
            profile=plan["fleet"],
            ssh_config=str(fab.get_bastion_ssh_config_file()),
            ssh_key=str(fab.get_default_slice_private_key_file()),
        )
        dest = run / "placement.json"
        if dest.exists():
            previous = json.loads(dest.read_bytes())
            value["utc"] = previous["utc"]
            if value != previous:
                raise ValueError("Live placement changed. Investigate before continuing")
        else:
            save(dest, value)


if __name__ == "__main__":
    main()
