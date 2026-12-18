"""Stage the two-T4 prefill VM and both dedicated decode VMs."""

import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
FAB = HERE.parents[1] / "fabric-figure6-qwen/fabric"
FOUR = FAB / "four-gpu"
sys.path.insert(0, str(FOUR))
from controller import validate, base

sys.path.append(str(HERE.parent / "archive"))
from star_verify import PROFILE, NODES, HOSTS as PINNED_HOSTS

HOSTS = dict(zip(NODES, PINNED_HOSTS))


def read(p):
    return json.loads(p.read_bytes())


def save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if read(p) != data:
            raise ValueError(f"Changed evidence: {p}")
    else:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(p)


def placements(reservation, sid):
    ticket = read(reservation / "reservation.json")
    p = read(reservation / "placement.json")
    plan = read(reservation / "plan.json")
    if not (
        ticket["slice_id"] == p["slice_id"] == sid
        and ticket["name"] == p["name"] == plan["slice_name"]
        and ticket["plan_sha256"] == base.digest(reservation / "plan.json")
        and p["state"] == "StableOK"
        and set(p["nodes"]) == set(HOSTS)
    ):
        raise ValueError("Expected a bound profile allocation")
    expected = read(HERE.parent / "inputs" / PROFILE / "plan.json")
    for spec, host in zip(expected["nodes"], list(HOSTS.values())[1:], strict=True):
        spec["host"] = host + ".fabric-testbed.net"
    if plan != dict(expected, slice_name=ticket["name"]):
        raise ValueError("Allocation differs from the pinned plan")
    phys = {n["name"]: n for n in plan["nodes"]}
    for name, n in p["nodes"].items():
        spec = phys["prefill" if name.startswith("prefill-") else name]
        if n["site"] != spec["site"] or n["host"] != spec["host"] or n["host"].split(".")[0] != HOSTS[name]:
            raise ValueError(name + " placed on unexpected host")

    # STAR is the legacy launcher code for this 2+1+1 rank layout.
    a = deepcopy(p)
    a.update(
        fleet="STAR", star_assignment="A", plan_sha256=ticket["plan_sha256"], star_plan_fleet=plan["fleet"]
    )
    for i, role in enumerate(("prefill-1", "prefill-2")):
        if a["nodes"][role].get("gpu_index") != i:
            raise ValueError("Wrong prefill GPU index")
    if a["star_plan_fleet"] != PROFILE:
        raise ValueError("Unexpected GPU mix")
    validate(a, "STAR")
    return (a,)


def stage(args):
    root = args.workspace
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "stage-owner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while not (args.reservation / "placement.json").exists():
        time.sleep(5)
    for placement in placements(args.reservation, args.sid):
        save(root / f"stage-{placement['star_assignment']}" / "placement.json", placement)
    stage = root / "stage-A"
    finished = root / "native-stage.json"
    if finished.exists():
        req = read(finished)
        if (
            req["slice_id"] != args.sid
            or not Path(req["result"]).is_file()
            or base.digest(Path(req["result"])) != req["result_sha256"]
        ):
            raise ValueError("Changed completed stage")
        return
    for retry in range(3):
        stamp = time.time_ns()
        cmd = [
            sys.executable,
            str(FOUR / "controller.py"),
            "--run-dir",
            str(stage),
            "--fleet",
            "STAR",
            "--part",
            "native",
            "--range-prefetch-dir",
            str(args.range_code),
            "--archive-code",
            str(HERE.parent / "archive"),
        ]
        with (root / f"stage-native-{stamp}.log").open("xb") as out:
            cp = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
        if cp.returncode == 0:
            path = max(stage.glob("stage-native-*/staged.json"), key=lambda v: v.parent.name)
            if read(path)["slice_id"] != args.sid or read(path)["partial"]:
                raise ValueError("Incomplete native staging")
            save(
                finished,
                dict(
                    schema_version=1,
                    slice_id=args.sid,
                    result=str(path),
                    result_sha256=base.digest(path),
                    utc_ns=time.time_ns(),
                ),
            )
            break
        if retry == 2:
            raise RuntimeError("All three native stage attempts failed")
        time.sleep(10 * (retry + 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "reservation", "range-code"):
        p.add_argument("--" + name, required=True, type=lambda n: Path(n).resolve())
    p.add_argument("--sid", required=True)
    stage(p.parse_args())
