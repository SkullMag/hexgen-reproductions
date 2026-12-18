"""Record effective settings of processes launched by this campaign attempt on one guest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import time

import psutil


def probe(argv):
    try:
        p = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45)
        return {"argv": argv, "returncode": p.returncode, "output": p.stdout}
    except (OSError, subprocess.TimeoutExpired) as err:
        return {"argv": argv, "unavailable": str(err)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id")
    p.add_argument("attempt_id")
    p.add_argument("node")
    args = p.parse_args()
    processes = []
    for process in psutil.process_iter():
        try:
            env = process.environ()
            if env.get("HEXGEN_ATTEMPT_ID") == args.attempt_id:
                safe = {k: v for k, v in env.items() if k.startswith(("HEXGEN_", "NCCL_", "OPENR1_", "DMLC_", "STEPMESH_", "GLOO_", "AFD_"))
                        or k in ("RANK", "WORLD_SIZE", "CUDA_VISIBLE_DEVICES")}
                processes.append({"pid": process.pid, "argv": process.cmdline(), "env": safe})
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            pass
    dirs = [Path.home() / n for n in ("hexgen2-qwen", "hexgen3-openr1", "openr1-controller")]
    probes = [["lscpu"], ["lsblk", "-b"], ["lspci", "-nn"], ["ip", "-j", "-s", "link"],
              ["rdma", "link"], ["nvidia-smi", "-q"], ["nvidia-smi", "topo", "-m"], ["uname", "-a"]]
    hashes = {}
    for root in dirs:
        if not root.exists():
            continue
        for name in ("runtime-version.txt", "checkpoint.identity.json", "checkpoint/download-source.json",
                     "rdma-env.sh", "rdma-iface.txt"):
            f = root / name
            if f.is_file():
                hashes[str(f)] = {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "content": f.read_text()}
        source_paths = {
            "hexgen3-openr1": ["runtime/python/sglang/srt/" + name for name in
                               ("campaign_trace.py", "layers/afd.py", "disaggregation/mini_lb.py", "models/qwen2_moe.py",
                                "layers/moe/fused_moe_triton/layer.py")],
            "hexgen2-qwen": ["hexgen2/source/hexgen2/" + name for name in
                             ("campaign_events.py", "campaign_profile.py", "comparison_worker.py", "qwen_stage.py", "transport.py")]
                            + ["hexgen1/source/hexgen/qwen/replay_worker.py"],
        }
        for name in source_paths.get(root.name, []):
            source = root / name
            if source.is_file():
                hashes[str(source)] = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        if (root / ".git").exists():
            probes.extend([["git", "-C", str(root), "rev-parse", "HEAD"], ["git", "-C", str(root), "diff", "HEAD"]])
        if (root / ".venv/bin/python").exists():
            probes.append([str(root / ".venv/bin/python"), "-m", "pip", "freeze"])
    topology = {}
    for family in ("net", "infiniband"):
        for dev in (Path("/sys/class") / family).glob("*"):
            pci = (dev / "device").resolve()
            if (pci / "numa_node").exists():
                topology[str(dev)] = {"pci": pci.name, "numa_node": (pci / "numa_node").read_text().strip()}
    print(json.dumps({"schema_version": 1, "run_id": args.run_id, "attempt_id": args.attempt_id, "node": args.node,
                      "utc_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(), "hostname": socket.gethostname(),
                      "platform": platform.platform(), "logical_cpus": os.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
                      "probes": [probe(cmd) for cmd in probes], "effective_processes": processes,
                      "runtime_files": hashes, "nic_numa": topology}, indent=2))


if __name__ == "__main__":
    main()
