"""Bind a Figure 6 FABRIC slice and stage the pinned GPU and replay runtimes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
REPO = EXPERIMENT.parents[2]
CERN = EXPERIMENT / "openr1-cern"
SMOKE = EXPERIMENT / "cern-smoke-20261123"
ARCHIVED = CERN / "figure6-suite-12-arrivals-3a30"
PAIRED = CERN / "figure6-suite-12-arrivals"
SWEEP = CERN / "results/higher-load-fixed-hexgen2"
GPU_ROLES = ("prefill", "decode-1", "decode-2")
ROLES = (*GPU_ROLES, "loadgen")
MODEL_REVISION = "ec052fda178e241c7c443468d2fa1db6618996be"
H3_REVISION = "efa3ed99e4337e5443f5fe4ee8c2fb2c29076de7"
H3_QWEN_SHA256 = "b0b44b98eaa8851fba78aa5e131781298a901ac0dceef2573a8ac921838c1c4c"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_hashes():
    checksums = {}
    for line in (ARCHIVED / "staged-input-sha256.txt").read_text().splitlines():
        checksum, name = line.split()
        checksums[name] = checksum
    return checksums


def frozen_pairs():
    pairs = {}
    for directory in (PAIRED, SWEEP):
        for pair in read_json(directory / "schedules/plan.json"):
            if pair["multiplier"] == 12:
                pairs[pair["run"]] = dict(pair, trace=pair.get("trace", "workload/measured.jsonl"))
    return pairs


def validate_inputs(inputs):
    plan = read_json(inputs / "schedules/plan.json")
    known = frozen_pairs()
    checksums = input_hashes()
    if not plan or len({pair["run"] for pair in plan}) != len(plan):
        raise ValueError("Expected a nonempty plan with distinct replay IDs")
    for pair in plan:
        if pair != known.get(pair["run"]):
            raise ValueError(f"Replay parameters differ from the archive for {pair['run']}")
        for name in (pair["trace"], f"schedules/{pair['run']}.json"):
            if digest(inputs / name) != checksums[name]:
                raise ValueError(f"Replay input has changed: {name}")
    if digest(inputs / "qualification.jsonl") != digest(EXPERIMENT / "qualification.jsonl"):
        raise ValueError("The frozen qualification requests have changed")
    return plan


def placement(run):
    return read_json(run / "placement.json")


def validate_plan(plan):
    nodes = {node["name"]: node for node in plan["nodes"]}
    networks = plan["networks"]
    if len(plan["nodes"]) != 4 or set(nodes) != set(ROLES) or len(networks) != 1:
        raise ValueError("The launchers require three GPU nodes, one loadgen and one L2Bridge")
    network, = networks
    expected_addresses = {role: f"10.86.6.{index}" for index, role in enumerate(ROLES, 11)}
    addresses = {row["node"]: row["address"] for row in network["members"]}
    if (network["name"], network["type"], network["subnet"]) != (
        "qwen-data", "L2Bridge", "10.86.6.0/24"
    ) or len(network["members"]) != 4 or addresses != expected_addresses:
        raise ValueError("Use the private addresses, NIC name and subnet in the measured plans")
    if len({node["site"] for node in nodes.values()}) != 1 or any(
        node.get("image") != "docker_ubuntu_22" for node in nodes.values()
    ):
        raise ValueError("Use one FABRIC site and docker_ubuntu_22 guests")
    gpu_models = []
    for role in GPU_ROLES:
        devices = nodes[role].get("components", [])
        if len(devices) != 1 or devices[0]["name"] != "gpu":
            raise ValueError(f"{role} needs one component named gpu")
        gpu_models.append(devices[0]["model"])
    if nodes["loadgen"].get("components") or gpu_models not in (
        ["GPU_A40", "GPU_A30", "GPU_A30"], ["GPU_A30"] * 3
    ):
        raise ValueError("Use the measured A40/A30/A30 or A30/A30/A30 GPU layout")
    return nodes, addresses, "mixed" if gpu_models[0] == "GPU_A40" else "homogeneous"


def fabric_manager(args):
    from fabrictestbed_extensions.fablib.fablib import FablibManager

    if not args.fabric_rc.is_file():
        raise ValueError(f"Missing FABRIC configuration file {args.fabric_rc}")
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    return FablibManager(fabric_rc=str(args.fabric_rc), data_dir=str(run),
                         log_file=str(run / "fablib.log"), log_level="ERROR",
                         no_ssh=True, auto_token_refresh=False)


def inventory(args):
    nodes, _, _ = validate_plan(read_json(args.plan))
    pinned = [nodes[role].get("host") for role in ROLES]
    if not all(pinned):
        raise ValueError("Pin a host on each node to check inventory for this plan")
    resources = fabric_manager(args).get_resources(update=True, force_refresh=True)
    hosts = resources.get_hosts_by_site(nodes["prefill"]["site"])
    short_hosts = {name.split(".")[0]: row for name, row in hosts.items()}
    rows = []
    for role, name in zip(ROLES, pinned, strict=True):
        host = short_hosts.get(name.split(".")[0], {})
        gpu = nodes[role]["components"][0]["model"] if role in GPU_ROLES else None
        gpu_key = re.sub(r"[^a-z0-9]", "", gpu.lower()) if gpu else None
        components = host.get("components") or {}
        free = next((item.get("available") for model, item in components.items()
                     if re.sub(r"[^a-z0-9]", "", model.lower()) == gpu_key), None)
        rows.append({"role": role, "host": name, "state": host.get("state", "unknown"),
                     "gpu": gpu, "free_gpu": free,
                     **{f"free_{key}": host.get(f"{key}_available") for key in ("cores", "ram", "disk")}})
    write_json(args.run_dir / "inventory.json", rows)
    print(json.dumps(rows, indent=2))


def attach(args):
    nodes, addresses, profile = validate_plan(read_json(args.plan))
    for path in (args.ssh_config, args.ssh_key):
        if not path.is_file():
            raise ValueError(f"Missing FABRIC configuration file {path}")
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    receipt = run / "placement.json"
    if receipt.exists() and read_json(receipt)["slice_id"] != args.slice_id:
        raise ValueError("This run directory is bound to a different slice")
    fablib = fabric_manager(args)
    slice_ = fablib.get_slice(slice_id=args.slice_id)
    if slice_.get_state() != "StableOK" or {node.get_name() for node in slice_.get_nodes()} != set(ROLES):
        raise ValueError("The active slice must be StableOK and contain exactly the four planned roles")
    details = {}
    for role in ROLES:
        spec = nodes[role]
        node = slice_.get_node(name=role)
        host = node.get_host()
        site = node.get_site()
        if site.upper() != spec["site"].upper() or (
            spec.get("host") and host.split(".")[0] != spec["host"].split(".")[0]
        ):
            raise ValueError(f"{role} was placed on an unexpected host: {site}/{host}")
        component = node.get_component("qwen-data")
        pci = component.get_pci_addr()
        if isinstance(pci, list):
            pci, = pci
        if not pci or not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", pci):
            raise ValueError(f"{role} has no usable qwen-data NIC PCI address")
        details[role] = {
            "site": site, "host": host, "nic_pci": pci,
            "address": addresses[role], "management_ip": str(ipaddress.ip_address(node.get_management_ip())),
            "username": node.get_username(),
            "gpu": spec["components"][0]["model"].removeprefix("GPU_") if role in GPU_ROLES else None,
        }
    if len({node["host"] for node in details.values()}) != 4:
        raise ValueError("Each role must use a different physical FABRIC host")
    write_json(receipt, {
        "slice_id": args.slice_id, "name": slice_.get_name(), "profile": profile,
        "nodes": details, "ssh_config": str(args.ssh_config.resolve()),
        "ssh_key": str(args.ssh_key.resolve()),
    })
    print(f"Bound {profile} slice {slice_.get_name()} to {receipt}")


def ssh(run, role, command, **kwargs):
    config = placement(run)
    node = config["nodes"][role]
    return subprocess.run(
        ["ssh", "-F", config["ssh_config"], "-i", config["ssh_key"], "-o", "BatchMode=yes",
         "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
         "-o", f"UserKnownHostsFile={run / 'known_hosts'}", "-o", "StrictHostKeyChecking=accept-new",
         f"{node['username']}@{node['management_ip']}", "bash -lc " + shlex.quote(command)],
        **kwargs,
    )


def archive(path, members):
    with tarfile.open(path, "w:gz") as stream:
        for source, destination in members:
            stream.add(source, arcname=destination,
                       filter=lambda entry: None if "__pycache__" in Path(entry.name).parts else entry)


def upload(run, role, path, destination, log):
    with path.open("rb") as stream:
        ssh(run, role, f'mkdir -p "$HOME/{destination}" && tar -xzf - -C "$HOME/{destination}"',
            stdin=stream, stdout=log, stderr=log, check=True, timeout=240)


def stage(args):
    run = args.run_dir
    config = placement(run)
    inputs = run / "inputs"
    validate_inputs(inputs)
    receipt = run / "staged.json"
    if receipt.exists():
        raise FileExistsError(f"{receipt} exists; use that staged run")
    python_package = (REPO / "hexgen2/source/hexgen2", "hexgen2/source/hexgen2")
    archive(run / "cpu.tgz", [
        (inputs, "."), python_package,
        *((CERN / name, name) for name in ("replay-openr1.sh", "config-cpu.sh")),
    ])
    archive(run / "gpu.tgz", [
        python_package,
        *((REPO / "hexgen1/source/hexgen" / name, f"hexgen1/source/hexgen/{name}")
          for name in ("hexgen_core", "qwen")),
        *((SMOKE / name, name) for name in ("platform.sh", "network.sh", "runtime.sh",
                                             "nccl-setup.sh", "qualify-rank.sh", "link-check.py")),
        *((CERN / name, name) for name in ("launch-baseline.sh", "launch-hexgen1.sh")),
        (EXPERIMENT / "qualification.jsonl", "hexgen3/experiments/fabric-figure6-qwen/qualification.jsonl"),
        *((HERE / name, name) for name in ("verify-checkpoint.py", "checkpoint-sha256.json")),
    ])
    if config["profile"] == "mixed":
        archive(run / "hexgen3.tgz", [
            (CERN / name, name) for name in ("launch-hexgen3.sh", "runtime3.sh", "toolchain.sh",
                                             "stepmesh-build.sh", "qwen-shared-expert.patch")
        ])

    def stage_role(role):
        node = config["nodes"][role]
        with (run / f"stage-{role}.log").open("wb") as log:
            if role == "loadgen":
                upload(run, role, run / "cpu.tgz", "openr1-controller", log)
                command = (
                    'set -eu; cd "$HOME/openr1-controller"; '
                    'sudo -n apt-get -o DPkg::Lock::Timeout=180 update; '
                    'sudo -n apt-get -o DPkg::Lock::Timeout=180 install -y python3-venv curl iputils-ping; '
                    f"bash config-cpu.sh {node['nic_pci']}; .venv/bin/pip freeze"
                )
            else:
                upload(run, role, run / "gpu.tgz", "hexgen2-qwen", log)
                if config["profile"] == "mixed":
                    upload(run, role, run / "hexgen3.tgz", "hexgen3-openr1", log)
                command = worker_setup(node, config["profile"])
            ssh(run, role, command, stdout=log, stderr=log, check=True, timeout=7200)
        print(f"Staged {role}; see stage-{role}.log", flush=True)

    # Bring up the GPU addresses before config-cpu.sh pings the prefill address.
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(stage_role, GPU_ROLES))
    stage_role("loadgen")
    model_ids = {}
    for role in GPU_ROLES:
        model_ids[role] = json.loads(ssh(
            run, role, 'cat "$HOME/hexgen2-qwen/checkpoint.identity.json"',
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout)["sha256"]
    if len(set(model_ids.values())) != 1:
        raise ValueError(f"Model identity differs between roles: {model_ids}")
    write_json(receipt, {
        "slice_id": config["slice_id"], "profile": config["profile"], "model_ids": model_ids,
        "repository_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=normal"], text=True
        )),
        "payload_sha256": {name: digest(run / name) for name in ("cpu.tgz", "gpu.tgz", "hexgen3.tgz")
                           if (run / name).exists()},
    })


def worker_setup(node, profile):
    setup = f'''set -euo pipefail
cd "$HOME/hexgen2-qwen"
if ! nvidia-smi --query-gpu=name --format=csv,noheader || ! command -v rdma; then
    bash platform.sh
fi
sudo -n apt-get -o DPkg::Lock::Timeout=180 update
sudo -n apt-get -o DPkg::Lock::Timeout=180 install -y python3-venv git curl
sudo -n modprobe nvidia_peermem
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA {node['gpu']}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
bash network.sh {node['nic_pci']} {node['address']}
test "$(cat /sys/class/infiniband/mlx5_0/ports/1/gid_attrs/ndevs/3)" = "$(cat rdma-iface.txt)"
grep -Fx 'RoCE v2' /sys/class/infiniband/mlx5_0/ports/1/gid_attrs/types/3
bash runtime.sh
bash nccl-setup.sh
.venv/bin/pip install einops==0.8.1
PYTHONPATH=hexgen2/source HF_HUB_DISABLE_XET=1 .venv/bin/python verify-checkpoint.py --revision {MODEL_REVISION}
.venv/bin/pip freeze | tee runtime-version.txt
'''
    if profile == "homogeneous":
        return setup
    return setup + f'''
cd "$HOME/hexgen3-openr1"
if [[ ! -d .git ]]; then
    git init -q
fi
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
    git fetch --depth 1 https://github.com/Relaxed-System-Lab/HexGen-3.git {H3_REVISION}
    git checkout --detach FETCH_HEAD
fi
test "$(git rev-parse HEAD)" = "{H3_REVISION}"
qwen_model=runtime/python/sglang/srt/models/qwen2_moe.py
if ! printf '%s  %s\\n' "{H3_QWEN_SHA256}" "$qwen_model" | sha256sum --check --status; then
    git apply --unidiff-zero qwen-shared-expert.patch
fi
printf '%s  %s\\n' "{H3_QWEN_SHA256}" "$qwen_model" | sha256sum --check
bash toolchain.sh
bash runtime3.sh
bash stepmesh-build.sh
.venv/bin/pip freeze | tee runtime-version.txt
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=lambda value: Path(value).expanduser().resolve(), required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    inspect = commands.add_parser("inventory", help="Check current inventory on the pinned hosts without submitting")
    inspect.add_argument("--plan", required=True, type=Path)
    inspect.add_argument("--fabric-rc", required=True, type=Path)
    bind = commands.add_parser("attach", help="Read placement from an active slice")
    for name in ("plan", "fabric-rc", "ssh-config", "ssh-key"):
        bind.add_argument(f"--{name}", required=True, type=Path)
    bind.add_argument("--slice-id", required=True)
    commands.add_parser("stage", help="Stage code, model and environments on the bound slice")
    remote = commands.add_parser("ssh", help="Run a command on a bound role")
    remote.add_argument("role", choices=ROLES)
    remote.add_argument("command")
    args = parser.parse_args()
    if args.action == "ssh":
        raise SystemExit(ssh(args.run_dir, args.role, args.command).returncode)
    {"inventory": inventory, "attach": attach, "stage": stage}[args.action](args)


if __name__ == "__main__":
    main()
