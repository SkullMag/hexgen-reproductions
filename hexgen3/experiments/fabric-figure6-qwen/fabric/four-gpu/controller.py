"""Stage campaign guests on an already-bound campaign slice; raw files stay in --run-dir."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ipaddress
import importlib.util
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

FOUR = Path(__file__).resolve().parent
# This script shares a basename with the archived module when run via -m.
spec = importlib.util.spec_from_file_location("figure6_controller", FOUR.parent / "controller.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
# Keep the historical BF16 launchers untouched.
base.SMOKE = base.CERN = FOUR / "runtime"
ROLES = ("prefill-1", "prefill-2", "decode-1", "decode-2")
MODELS = {"A": ["TeslaT4"] * 4, "B": ["A30", "A30", "RTX6000", "RTX6000"], "C": ["A30"] * 4,
          "D": ["A40", "A30", "A30"], "STAR": ["TeslaT4","TeslaT4","TeslaT4","RTX6000"]}


def rank_roles(fleet):
    return ("prefill", "decode-1", "decode-2") if fleet == "D" else ROLES


def validate(config, fleet):
    roles = rank_roles(fleet)
    nodes = config["nodes"]
    if set(nodes) != set((*roles, "loadgen")) or not config["slice_id"]:
        raise ValueError("Expected a bound slice with the expected rank aliases and loadgen")
    expected_models = MODELS[fleet]
    if fleet=="STAR":
        if config.get("star_plan_fleet")=="ncsa-gt":
            if config.get("star_assignment")!="A":raise ValueError("Expected the sole NCSA-GATECH placement")
            expected_models=["TeslaT4","TeslaT4","A30","A30"]
        elif config.get("star_plan_fleet")=="star-dual-quadro":
            if config.get("star_assignment")!="A":raise ValueError("Expected the sole dual-Quadro placement")
            expected_models=["TeslaT4","TeslaT4","RTX6000","RTX6000"]
        elif config.get("star_assignment") not in ("A","B"):raise ValueError("Missing STAR physical assignment")
        if config["star_assignment"]=="B":expected_models=[*expected_models[:2],*reversed(expected_models[2:])]
    machines = defaultdict(list)
    for role in (*roles, "loadgen"):
        node = nodes[role]
        ipaddress.IPv4Address(node["address"])
        ipaddress.ip_address(node["management_ip"])
        if not re.fullmatch(r"[\da-fA-F]{4}:[\da-fA-F]{2}:[\da-fA-F]{2}\.[0-7]", node["nic_pci"]):
            raise ValueError(f"Invalid data NIC for {role}")
        if role in roles:
            model = node["gpu"].removeprefix("GPU_")
            if model != expected_models[roles.index(role)]:
                raise ValueError(f"Unexpected GPU for {fleet}/{role}: {model}")
            machines[node["management_ip"]].append(role)
    by_rank = [(nodes[r]["management_ip"], int(nodes[r].get("gpu_index", 0))) for r in roles]
    if len(set(by_rank)) != len(roles) or any(idx < 0 for _, idx in by_rank):
        raise ValueError("Each rank needs its own device")
    if nodes["loadgen"]["host"] in {nodes[r]["host"] for r in roles}:
        raise ValueError("Load generator shares a GPU host")
    for group in machines.values():
        if len({nodes[r]["address"] for r in group}) != 1:
            raise ValueError("Ranks sharing one VM should use the same data NIC and address")
    return list(machines.values())


def prepare_turing_driver(run, role, log):
    before = base.ssh(run, role, "cat /proc/sys/kernel/random/boot_id; nvidia-smi -L", capture_output=True, text=True, timeout=60)
    if before.returncode == 0:
        return
    if before.returncode == 255:
        raise RuntimeError(f"Management SSH failed before driver preparation on {role}")
    boot = before.stdout.splitlines()[0]
    command = ('cd "$HOME/hexgen2-qwen" && bash turing-driver.sh && '
               'sudo -n systemd-run --on-active=3s /usr/bin/systemctl reboot')
    base.ssh(run, role, command, check=True, stdout=log, stderr=log, timeout=1500)
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        time.sleep(8)
        try:
            result = base.ssh(run, role, "cat /proc/sys/kernel/random/boot_id; nvidia-smi -L",
                              capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            continue
        if result.returncode == 0 and result.stdout.splitlines()[0] != boot:
            log.write(result.stdout.encode())
            return
    raise RuntimeError(f"GPU driver failed to initialize after rebooting {role}")


def stage(args):
    run = args.run_dir
    config = base.placement(run)
    ranks = rank_roles(args.fleet)
    guests = validate(config, args.fleet)
    stage_dir = run / f"stage-{args.part}-{time.time_ns()}"
    stage_dir.mkdir()
    package = (base.REPO / "hexgen2/source/hexgen2", "hexgen2/source/hexgen2")
    roots = {"native": "hexgen2-qwen", "h3": "hexgen3-openr1"}
    if args.part == "native":
        files = [package, *((base.REPO / "hexgen1/source/hexgen" / n, f"hexgen1/source/hexgen/{n}")
                  for n in ("hexgen_core", "qwen")),
                 *((base.SMOKE / n, n) for n in ("platform.sh", "network.sh", "link-check.py")),
                 *((base.EXPERIMENT / "cern-smoke-20261123" / n,n) for n in ("runtime.sh","nccl-setup.sh")),
                 *((base.HERE / n, n) for n in ("verify-checkpoint.py", "checkpoint-sha256.json")),
                 *((base.CERN / n, n) for n in ("launch-baseline.sh", "launch-hexgen1.sh")),
                 (FOUR / "guest-native.sh", "guest-native.sh"), (FOUR / "turing-driver.sh", "turing-driver.sh"),
                 (FOUR / "ram-storage.sh", "ram-storage.sh"), (base.SMOKE/"native-constraints.txt","native-constraints.txt")]
        if args.fleet=="STAR":files.append((FOUR/"star-checkpoint.sh","star-checkpoint.sh"))
        if args.range_prefetch_dir:
            inputs = args.range_prefetch_dir
            files += [(inputs / "stage-ranges.py", "stage-ranges.py"),
                      (inputs / "range-input.json", "range-input.json"),
                      (FOUR / "prefetch-local.py", "prefetch-local.py"),
                      (FOUR / "prefetch_peers.py", "prefetch_peers.py")]
        cpu_files = [package, (base.CERN/"client-constraints.txt","client-constraints.txt"), (base.CERN / "config-cpu.sh", "config-cpu.sh")]
        if config.get("network_type") == "FABNetv4":
            route_script = (FOUR / "fabnet-guest.sh", "fabnet-guest.sh")
            files.append(route_script)
            cpu_files.append(route_script)
        if args.inputs:
            if not (args.inputs / "index.json").is_file():
                raise ValueError("Expected frozen campaign inputs/index.json")
            cpu_files.append((args.inputs, "frozen"))
        if args.archive_code:
            cpu_files.append((args.archive_code, "campaign-archive"))
        base.archive(stage_dir / "cpu.tgz", cpu_files)
    else:
        files = [(base.CERN / n, n) for n in ("launch-hexgen3.sh", "toolchain.sh", "stepmesh-build.sh")]
        files.extend((base.EXPERIMENT / "openr1-cern" / n,n) for n in ("runtime3.sh","qwen-shared-expert.patch"))
        files.extend([(FOUR / "guest-h3.sh", "guest-h3.sh"), (base.CERN/"h3-constraints.txt","h3-constraints.txt"),
                      (FOUR / "h3-turing-native-moe.patch", "h3-turing-native-moe.patch"),
                      (FOUR / "h3-unsplit-trace.patch", "h3-unsplit-trace.patch"),
                      (FOUR / "h3-wire-expert-events.patch", "h3-wire-expert-events.patch"),
                      (base.REPO / "hexgen3/experiments/final-campaign/engine/h3-trace.patch", "h3-trace.patch")])
    base.archive(stage_dir / "gpu.tgz", files)
    nodes = config["nodes"]

    def one(roles):
        node = nodes[roles[0]]
        if roles == ["loadgen"]:
            destination, filename = "openr1-controller", "cpu.tgz"
            shell = ["env", "HEXGEN_DEFER_STAGE_PING=1"] if args.fleet in ("A","STAR") else []
            command = ('sudo -n apt-get -o DPkg::Lock::Timeout=180 update && sudo -n apt-get '
                       '-o DPkg::Lock::Timeout=180 install -y python3-venv curl iputils-ping && '
                       + shlex.join([*shell, "bash", "config-cpu.sh", node["nic_pci"], node["address"],
                                     nodes[ranks[0]]["address"]]))
        else:
            destination, filename = roots[args.part], "gpu.tgz"
            if args.part == "h3":
                command = (f"HEXGEN_STEPMESH_WIRE_KEYS={int(args.fleet in ('A', 'C', 'D', 'STAR'))} "
                           f"HEXGEN_STEPMESH_SM75={int(args.fleet in ('A', 'B', 'STAR'))} bash guest-h3.sh")
            else:
                models = [f"{nodes[r].get('gpu_index', 0)}:{nodes[r]['gpu'].removeprefix('GPU_')}" for r in roles]
                command = shlex.join(["bash", "guest-native.sh", node["nic_pci"], node["address"], *models])
                if args.range_prefetch_dir:
                    command = "HEXGEN_RANGE_PREFETCH=1 " + command
                    if args.c_prefill_shard_owners and len({nodes[r]["management_ip"] for r in ranks}) == len(ranks):
                        if args.fleet != "C" or args.roles:
                            raise ValueError("Fleet C peer staging requires all four reserved roles")
                        peers = {"fleet": "C", "role": roles[0], "addresses": {r: nodes[r]["address"] for r in ranks},
                                 "attempt": stage_dir.name}
                        command = "HEXGEN_RANGE_PEERS="+shlex.quote(json.dumps(peers))+" "+command
                    if args.fleet=="STAR" and config.get("star_plan_fleet") in ("ncsa-gt","fiu-mixed"):
                        # Each physical guest keeps a verified local checkpoint. Cross-site
                        # weight distribution is completed before engine qualification.
                        if not args.roles:
                            peers={"fleet":"STAR","role":roles[0],"attempt":stage_dir.name,
                                   "addresses":{r:nodes[r]["address"] for r in ("prefill-1","decode-1","decode-2")}}
                            command="HEXGEN_RANGE_PEERS="+shlex.quote(json.dumps(peers))+" "+command
                    elif args.fleet=="STAR":
                        cfg={"STAR_WEIGHT_ROLE":roles[0],"STAR_WEIGHT_OWNER":nodes["prefill-1"]["address"],
                             "STAR_WEIGHT_DECODE1":nodes["decode-1"]["address"],"STAR_WEIGHT_DECODE2":nodes["decode-2"]["address"]}
                        command=" ".join(k+"="+shlex.quote(v) for k,v in cfg.items())+" "+command
                    assignment=run.parent/"coordinator-assignment.json"
                    if assignment.is_file():
                        grant=json.loads(assignment.read_bytes())
                        if grant.get("cohort") in ("Dlong-all-CERN","Dconfirm-all-CERN") and grant["slice_id"]==config["slice_id"]:
                            peers={"role":roles[0],"addresses":{r:nodes[r]["address"] for r in ranks},"attempt":stage_dir.name}
                            command="HEXGEN_RANGE_PEERS="+shlex.quote(json.dumps(peers))+" "+command
        if args.part == "native" and config.get("network_type") == "FABNetv4":
            prefix = int(node["prefixlen"])
            assigned = ipaddress.IPv4Network(f'{node["address"]}/{prefix}', strict=False)
            gateway = ipaddress.IPv4Address(node["gateway"])
            remote_subnets = [ipaddress.IPv4Network(n) for n in node["remote_prefixes"]]
            if gateway not in assigned or len(set(remote_subnets)) != 2 or any(assigned.overlaps(n) for n in remote_subnets):
                raise ValueError("Crosslink staging needs the assigned subnet and two distinct routed peers")
            route = ["bash", "fabnet-guest.sh", node["nic_pci"], node["address"], str(prefix),
                     str(gateway), *map(str, remote_subnets)]
            command = f"export HEXGEN_DATA_PREFIX={prefix} && " + shlex.join(route) + " && " + command
        if args.fleet=="STAR":command="export PIP_NO_CACHE_DIR=1 UV_NO_CACHE=1; "+command
        command = f'cd "$HOME/{destination}" && ' + command
        with (stage_dir / (roles[0] + ".log")).open("wb") as log:
            log.write((command + "\n").encode())
            log.flush()
            base.upload(run, roles[0], stage_dir / filename, destination, log)
            if roles[0] != "loadgen" and args.part == "native" and node["gpu"].removeprefix("GPU_") in ("RTX6000", "TeslaT4"):
                prepare_turing_driver(run, roles[0], log)
            if args.part == "native" and set(args.ram_backed or ()).intersection(roles):
                base.ssh(run, roles[0], 'bash "$HOME/hexgen2-qwen/ram-storage.sh"',
                         check=True, stdout=log, stderr=log, timeout=180)
            base.ssh(run, roles[0], command, check=True, stdout=log, stderr=log, timeout=10800)
        print(f"Staged {roles}", flush=True)

    # Retry one failed physical guest without rebuilding the others.
    selected = set(args.roles or (*ranks, "loadgen"))
    if not selected.issubset((*ranks, "loadgen")):
        raise ValueError("Requested roles do not belong to the fleet")
    if args.roles:
        guests = [group for group in guests if selected.intersection(group)]
    # The CPU script pings rank 0 after NIC assignment.
    with ThreadPoolExecutor(max_workers=max(1, len(guests))) as pool:
        list(pool.map(one, guests))
    if args.part == "native":
        if "loadgen" in selected:
            one(["loadgen"])
        hashes = {roles[0]: json.loads(base.ssh(
            run, roles[0], 'cat "$HOME/hexgen2-qwen/checkpoint.identity.json"',
            capture_output=True, text=True, check=True, timeout=30).stdout)["sha256"] for roles in guests}
        if hashes and len(set(hashes.values())) != 1:
            raise ValueError(f"Checkpoint identities differ: {hashes}")
    else:
        hashes = {}
    base.write_json(stage_dir / "staged.json", {
        "schema_version": 1, "slice_id": config["slice_id"], "fleet": args.fleet, "phase": args.part,
        "roles": sorted(selected), "partial": bool(args.roles), "checkpoint_identity": hashes, "utc_ns": time.time_ns(),
        "payload_sha256": {p.name: base.digest(p) for p in stage_dir.glob("*.tgz")}})
    print(stage_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--fleet", choices=MODELS, required=True)
    parser.add_argument("--part", choices=("native", "h3"), required=True)
    parser.add_argument("--ram-backed", nargs="+", choices=(*ROLES, "prefill"), help="Small-disk GPU guest(s) with at least 110 GiB RAM")
    parser.add_argument("--roles", choices=(*ROLES, "prefill", "loadgen"), nargs="+", help="Restage only selected VM(s)")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--archive-code", type=Path)
    parser.add_argument("--c-prefill-shard-owners", action="store_true", help="Distribute one verified checkpoint across the four fleet C guests")
    parser.add_argument("--range-prefetch-dir", type=Path,
                        help="Existing pinned range fetcher and range-input.json from a campaign staging archive")
    stage(parser.parse_args())
