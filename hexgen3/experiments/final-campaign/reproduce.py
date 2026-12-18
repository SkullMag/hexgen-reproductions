#!/usr/bin/env python3
"""Reproduce the FP16 HexGen comparisons on a fresh FABRIC slice."""

import argparse
from collections import Counter
import csv
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FAB = HERE.parent / "fabric-figure6-qwen/fabric"
INPUT = HERE / "inputs"
PROFILES = ("ncsa-gt", "fiu-mixed")
sys.path[:0] = [
    str(HERE / "runner"),
    str(HERE / "archive"),
    str(REPO / "hexgen1/source/deploy/fabric/reproducibility"),
]
import provision
from common import load_case, REVISION
from star_pack import digest, put, require


def read(p):
    return json.loads(p.read_bytes())


def check(data, profile):
    from star_verify import INDEX_SHA, PROFILES as constants
    from star_pull import CONTROLLER_SHA

    index = data / "frozen/index.json"
    queue = data / "campaign/queue.json"
    require(digest(index) == INDEX_SHA and digest(queue) == constants[profile][1], "Untrusted inputs")
    validation = read(data / "campaign/workload-validation.json")
    require(
        validation["queue_sha256"] == digest(queue) and validation["frozen_index_sha256"] == digest(index),
        "Enrollment changed",
    )
    require(digest(FAB / "controller.py") == CONTROLLER_SHA, "SSH helper changed")
    for name, sha in read(index)["pilot_sha256"].items():
        require(digest(data / "frozen" / name) == sha, "Pilot changed")
    cells = read(queue)["cells"]
    require(len(cells) == 39 and sum(c["offered"] for c in cells) == 3324, "Incomplete matrix")
    for cell in cells:
        p = data / "frozen" / cell["case_id"]
        case, rows, offsets = load_case(p)
        require(
            digest(p / "case.json") == cell["frozen_case_sha256"]
            and case["model_revision"] == REVISION
            and digest(p / "trace.jsonl") == cell["trace_sha256"]
            and digest(p / "arrivals.json") == cell["arrivals_sha256"],
            "Frozen case mismatch",
        )
        require(
            len({r["request_id"] for r in rows}) == len(rows) == cell["offered"]
            and all(
                len(r["input_ids"]) == cell["input_tokens"] and r["max_new_tokens"] == cell["output_tokens"]
                for r in rows
            ),
            "Request IDs or lengths differ",
        )
        rng = random.Random(cell["seed"])
        t = 0.0
        schedule = []
        while (t := t + rng.expovariate(cell["rate_rpm"] / 60)) < 300:
            schedule.append(t)
        require(schedule == offsets, "Poisson offsets differ")
    expected = read(FAB / "checkpoint-sha256.json")
    shards = read(INPUT / "range-code/range-input.json")
    require(
        {k: v["sha256"] for k, v in shards.items()}
        == {k: v for k, v in expected.items() if k.endswith(".safetensors")},
        "Checkpoint inputs differ",
    )
    for line in (INPUT / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        require(digest(INPUT / name) == sha, "Changed deployment input: " + name)
    from fixed_router import PATCH_SHA

    require(digest(HERE / "engine/h3-stream-prefill-lifetime.patch") == PATCH_SHA, "Router patch changed")
    require(shutil.which("zstd") and shutil.which("ssh"), "Install zstd and OpenSSH")
    return cells


def profile_plan(profile, name, hosts):
    from star_verify import site_hosts

    template = read(INPUT / profile / "plan.json")
    if hosts:
        short = site_hosts(profile, hosts)[1:]
        for node, host in zip(template["nodes"], short, strict=True):
            node["host"] = host + ".fabric-testbed.net"
    return provision.validate(dict(template, slice_name=name))


def prepare(root, name, profile, hosts=None):
    require(
        re.fullmatch(r"hexgen-final-[a-z0-9][a-z0-9-]{1,55}", name),
        "Use hexgen-final- followed by a unique short slug",
    )
    plan = profile_plan(profile, name, hosts)
    root.mkdir(parents=True, exist_ok=False)
    archive = root / "archive"
    put(root / "reservation/plan.json", plan)
    from prepare_workloads import generate

    generate(archive / "frozen")
    (archive / "campaign").mkdir()
    for name in ("queue.json", "workload-validation.json"):
        shutil.copyfile(INPUT / profile / name, archive / "campaign" / name)
    for path in (HERE / "archive").glob("star_*.py"):
        target = archive / "source/archive" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    put(root / "pull.json", dict(controller=str(FAB / "controller.py"), stage=str(root / "engine/stage-A")))
    cells = check(archive, profile)
    print(
        profile,
        len(cells),
        "runs,",
        sum(c["offered"] for c in cells),
        "scheduled requests. No slice submitted.",
    )
    print(root / "reservation/plan.json")


def inventory(plan, hours):
    start = datetime.now(UTC).replace(microsecond=0) + timedelta(minutes=5)
    fmt = "%Y-%m-%d %H:%M:%S %z"
    params = dict(
        level=2,
        force_refresh="true",
        start_date=start.strftime(fmt),
        end_date=(start + timedelta(hours=hours, minutes=2)).strftime(fmt),
    )
    url = "https://orchestrator.fabric-testbed.net/portalresources/summary?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=60) as response:
        data = json.load(response)["data"][0]
    hosts = {v["name"]: v for v in data["hosts"]}
    sites = {v["name"]: v for v in data["sites"]}
    issues = []
    for node in plan["nodes"]:
        host = hosts[node["host"]]
        bad = []
        if any(p["state"] != "Active" or p.get("in_maintenance") for p in (host, sites[node["site"]])):
            bad.append("maintenance")
        for k in ("cores", "ram", "disk"):
            if (host.get(k + "_available") or 0) < node[k]:
                bad.append(k)
        devices = host["components"]
        if not any(k.startswith("SharedNIC-") and (v["available"] or 0) > 0 for k, v in devices.items()):
            bad.append("NIC")
        for model, n in Counter(g["model"] for g in node.get("components", [])).items():
            k = model.replace("_", "-").replace("TeslaT4", "Tesla T4")
            if (devices.get(k, {}).get("available") or 0) < n:
                bad.append(k)
        print(node["host"], "missing " + ", ".join(bad) if bad else "fits")
        issues.extend(bad)
    require(not issues, "Insufficient inventory. Retry later or use the other profile in a new directory.")


def fabric(args, action):
    require(args.config and args.token, "Supply --config and --token paths or FABRIC_RC and FABRIC_TOKEN")
    cmd = [
        sys.executable,
        HERE / "control/slice.py",
        action,
        args.run / "reservation",
        "--config",
        Path(args.config).expanduser().resolve(),
        "--token",
        Path(args.token).expanduser().resolve(),
        "--hours",
        str(args.hours),
    ]
    if action == "release":
        cmd += ["--archive-receipt", args.run / "archive/campaign/archive-release-receipt.json"]
    subprocess.run(cmd, check=True)


def sync(root, watch):
    archive = root / "archive"
    while True:
        subprocess.run(
            [
                sys.executable,
                HERE / "archive/star_pull.py",
                "--config",
                root / "pull.json",
                "--engine",
                root / "engine",
                "--durable",
                archive,
            ],
            check=True,
        )
        idx = read(archive / "reports/current/archive-index.json")
        require(not idx["verification_errors"], str(idx["verification_errors"]))
        n = len(idx["verified_measured_attempts"])
        print(f"{n}/39 locally verified", flush=True)
        phase = read(archive / "campaign/archive-watcher/guest-phase.json")
        if not watch or (
            n == 39
            and (archive / "qualification/final-guest-handoff.json").is_file()
            and (archive / "qualification/guest-and-qualification.tar.zst").is_file()
            and phase["unit"].get("ActiveState") == "inactive"
            and (phase.get("latest_driver_event") or {}).get("event") == "all-cells-terminal"
        ):
            break
        if phase["unit"].get("ActiveState") == "failed":
            raise RuntimeError("Guest service failed. Inspect status and preserved logs.")
        time.sleep(15 if n >= 38 else 60)


def public_manifest(plan, bound, archive):
    """Describe a validated allocation without exporting management or SSH settings."""
    queue = archive / "campaign/queue.json"
    scenario = read(queue)
    return dict(
        schema_version=1,
        placement=plan["fleet"],
        name=bound["name"],
        slice_id=bound["slice_id"],
        placement_checked_utc=bound["utc"],
        physical_hosts=[
            {k: n[k] for k in ("host", "site", "name", "cores", "ram", "disk")} for n in plan["nodes"]
        ],
        transport=plan["networks"][0]["type"],
        model="Qwen/Qwen1.5-MoE-A2.7B-Chat",
        revision=REVISION,
        precision="FP16",
        queue_sha256=digest(queue),
        cases=len(scenario["cells"]),
        scheduled=sum(c["offered"] for c in scenario["cells"]),
        seed=scenario["seed"],
        window_s=scenario["window_s"],
        timeout_s=scenario["timeout_from_scheduled_s"],
        max_drain_s=scenario["max_drain_s"],
        score_failure_s=180,
    )


def verify(root):
    from star_watch import cycle
    from star_rank_joins import publish
    from star_factors import report

    archive = root / "archive"
    check(archive, read(root / "reservation/plan.json")["fleet"])
    phase = read(archive / "campaign/archive-watcher/guest-phase.json")
    require(
        (phase.get("latest_driver_event") or {}).get("event") == "all-cells-terminal",
        "Guest still active or incomplete sync",
    )
    require(
        phase["unit"].get("ActiveState") == "inactive" and not phase.get("active"),
        "Resync after guest shutdown",
    )
    idx = cycle(root / "engine", archive, rebuild=True, closeout=True)
    records = idx["verified_measured_attempts"]
    sid = read(root / "reservation/reservation.json")["slice_id"]
    require(
        len(records) == 39 and all(r["verified"] and r["slice_id"] == sid for r in records),
        "Foreign or missing runs",
    )
    require(
        read(archive / "campaign/archive-release-receipt.json")["final_guest_handoff"]["status"]
        == "verified",
        "Missing final guest handoff",
    )
    publish(archive, rebuild=True)
    joins = read(archive / "reports/rank-joins/index.json")["attempts"]
    require(
        len(joins) == 39 and {a["attempt_id"] for a in joins} == {r["attempt_id"] for r in records},
        "Rank joins do not cover the same 39 attempts",
    )
    for a in joins:
        require(
            a["full_with_every_batch_role"]
            == a["full_client_responses"]
            == a["full_with_exact_server_tokens"],
            f"Incomplete rank joins for {a['attempt_id']}",
        )
    from star_first_seal import hardware_inventory

    hardware, _ = hardware_inventory(archive, sid)
    for r in records:
        observed = read(archive / r["summary"])["physical_assignment"]
        for role, gpu in hardware.items():
            require(
                tuple(observed[role][k] for k in ("gpu_uuid", "gpu_model", "gpu_pci")) == gpu,
                "GPU changed since the initial hardware probe",
            )
    report(archive)
    ledger = root / "run-ledger.csv"
    with ledger.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["placement", "state", "run_id", "attempt", "archive", "sha256"]
        )
        writer.writeheader()
        for r in records:
            writer.writerow(
                dict(
                    placement=read(root / "reservation/plan.json")["fleet"],
                    state="measured",
                    run_id=r["run_id"],
                    attempt=r["attempt_id"],
                    archive=archive.name + "/" + r["archive"],
                    sha256=r["archive_sha256"],
                )
            )
    print("39 replay archives verified.", archive / "reports/penalized-latency")


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "prepare",
            "check",
            "inventory",
            "submit",
            "inspect",
            "start",
            "status",
            "approve",
            "sync",
            "verify",
            "release",
        ],
    )
    p.add_argument("run", type=lambda v: Path(v).expanduser().resolve())
    p.add_argument("--profile", choices=PROFILES, default="ncsa-gt")
    p.add_argument("--name")
    p.add_argument(
        "--hosts",
        nargs=4,
        metavar=("PREFILL", "DECODE1", "DECODE2", "LOADGEN"),
        help="Override short host names at the same sites during prepare",
    )
    p.add_argument("--config", default=os.getenv("FABRIC_RC"))
    p.add_argument("--token", default=os.getenv("FABRIC_TOKEN"))
    p.add_argument("--hours", type=int, default=12)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    root = args.run
    action = args.action
    os.environ.pop("HEXGEN_HOSTS", None)
    os.environ.pop("HEXGEN_PROFILE", None)
    if action != "prepare" and args.hosts:
        p.error("--hosts is only available with prepare")
    if args.hours <= 0:
        p.error("Require positive lease hours")
    if action == "prepare":
        if not args.name:
            p.error("prepare requires --name")
        prepare(root, args.name, args.profile, args.hosts)
        return
    plan = read(root / "reservation/plan.json")
    profile = plan["fleet"]
    hosts = [node["host"].split(".")[0] for node in plan["nodes"]]
    os.environ["HEXGEN_PROFILE"] = profile
    os.environ["HEXGEN_HOSTS"] = ",".join(hosts)
    require(
        profile in PROFILES and plan == profile_plan(profile, plan["slice_name"], hosts),
        "Modified plan. Use a new run directory.",
    )
    archive = root / "archive"
    if action in ("check", "start", "submit"):
        check(archive, profile)
    if action in ("start", "submit"):
        from launch import clean_revision

        clean_revision()
    if action == "check":
        print("Frozen inputs, schedules, hashes and runtime prerequisites verified.")
        return
    if action == "inventory":
        inventory(plan, args.hours)
        return
    if action in ("submit", "inspect", "release"):
        if action == "release":
            verify(root)
        fabric(args, action)
        return
    reservation = root / "reservation/reservation.json"
    ticket = read(reservation)
    require(
        ticket["plan_sha256"] == digest(root / "reservation/plan.json") and ticket.get("slice_id"),
        "Missing reservation. Inspect first.",
    )
    if action == "verify":
        verify(root)
        return
    if action == "sync":
        sync(root, args.watch)
        return
    from launch import launch, review
    from stage import save, placements

    (bound,) = placements(root / "reservation", ticket["slice_id"])
    stage = root / "engine/stage-A"
    if action == "start":
        for name in ("reservation.json", "plan.json"):
            save(archive / "campaign/booking/reservation-01" / name, read(root / "reservation" / name))
        save(archive / "campaign/placement-manifest.json", public_manifest(plan, bound, archive))
        launch(root, ticket)
    else:
        require(bound == read(stage / "placement.json"), "The staged slice changed")
        review(stage, archive / "campaign", action == "approve")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(f"Cannot continue: {error}")
