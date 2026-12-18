"""One-second, per-node Linux sampler. Start before warmup and SIGTERM after drain."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from threading import Event

import psutil
from common import VERSION, record

GPU_FIELDS = {
    "uuid": "uuid", "name": "model", "pci.bus_id": "pci_bus_id",
    "utilization.gpu": "gpu_util_pct", "utilization.memory": "memory_util_pct",
    "memory.used": "memory_used_MiB", "memory.total": "memory_total_MiB",
    "clocks.current.sm": "sm_clock_MHz", "clocks.current.memory": "memory_clock_MHz",
    "power.draw": "power_W", "temperature.gpu": "temperature_C",
    "clocks_throttle_reasons.active": "throttle_reasons_mask",
    "pcie.link.gen.current": "pcie_generation", "pcie.link.width.current": "pcie_link_width",
}


def gpu_query(fields):
    command = ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    proc = subprocess.run(command, text=True, capture_output=True, timeout=3)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f"nvidia-smi exit {proc.returncode}")
    return list(csv.reader(proc.stdout.splitlines(), skipinitialspace=True))


def gpu_fields():
    if not shutil.which("nvidia-smi"):
        return [], {"gpu": "nvidia-smi unavailable on node"}
    try:
        gpu_query(GPU_FIELDS)
        return list(GPU_FIELDS), {}
    except (RuntimeError, OSError, subprocess.TimeoutExpired):
        fields, missing = [], {}
        for field, label in GPU_FIELDS.items():
            try:
                gpu_query([field])
                fields.append(field)
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
                missing[label] = str(error)
        return fields, missing


def gpus(fields, missing):
    if not fields:
        return None
    try:
        rows = []
        for values in gpu_query(fields):
            if len(values) != len(fields):
                raise ValueError("Incomplete nvidia-smi row")
            row = {}
            for field, value in zip(fields, values):
                key = GPU_FIELDS[field]
                if value.startswith("[") or value in ("", "N/A"):
                    row[key] = None
                    missing[f"gpu.{row.get('uuid', '?')}.{key}"] = value or "empty driver response"
                elif field in ("uuid", "name", "pci.bus_id", "clocks_throttle_reasons.active"):
                    row[key] = value
                else:
                    row[key] = float(value)
            rows.append(row)
        return rows
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        missing["gpu"] = str(error)
        return None


def process_rss(roots, missing):
    processes = {}
    if not roots:
        missing["processes"] = "no serving or load-generator root PID supplied"
        return None
    for pid in roots:
        try:
            root = psutil.Process(pid)
            for process in [root, *root.children(recursive=True)]:
                try:
                    processes[process.pid] = {"pid": process.pid, "rss_bytes": process.memory_info().rss,
                                              "name": process.name(), "cpu_time_s": process.cpu_times()._asdict()}
                except psutil.Error as error:
                    missing[f"process.{process.pid}"] = str(error)
        except psutil.Error as error:
            missing[f"process.{pid}"] = str(error)
    return list(processes.values())


def checkpoint_nfs(missing):
    """Read cumulative Linux NFS client counters for the pinned checkpoint mount."""
    path = str(Path.home() / "hexgen2-qwen/checkpoint")
    labels = ("normal_read_bytes", "normal_write_bytes", "direct_read_bytes", "direct_write_bytes",
              "server_read_bytes", "server_write_bytes", "read_pages", "write_pages")
    try:
        selected = False
        for line in Path("/proc/self/mountstats").read_text().splitlines():
            if line.startswith("device "):
                selected = f" mounted on {path} with fstype nfs" in line
            elif selected and line.strip().startswith("bytes:"):
                values = list(map(int,line.split()[1:]))
                if len(values) < len(labels):
                    raise ValueError("Incomplete NFS mount bytes record")
                return dict(zip(labels, values))
        missing["checkpoint_nfs"] = "No NFS mount at the checkpoint path on this VM"
    except (OSError, ValueError) as error:
        missing["checkpoint_nfs"] = str(error)
    return None

def sample(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    fields, unavailable = gpu_fields()
    counters = list(Path("/sys/class/infiniband").glob("*/ports/*/counters/port_*"))
    if not counters:
        unavailable["rdma_counters"] = "no readable sysfs port counters found"
    previous = None
    tick = time.monotonic()
    psutil.cpu_percent()
    with args.output.open("x") as out:
        while not stop.is_set():
            missing = unavailable.copy()
            now = time.monotonic_ns()
            utc_ns = time.time_ns()
            if previous is None:
                missing["host_cpu_pct"] = "first counter interval"
            rdma = {}
            for path in counters:
                try:
                    rdma[str(path)] = int(path.read_text())
                except (OSError, ValueError) as error:
                    rdma[str(path)] = None
                    missing[str(path)] = str(error)
            nfs = {"checkpoint_nfs":checkpoint_nfs(missing)} if args.run_id.startswith(("StarA-","StarB-")) else {}
            record(out, {**nfs, "schema_version": VERSION, "run_id": args.run_id, "attempt_id": args.attempt_id,
                         "node": args.node, "utc_ns": utc_ns, "monotonic_ns": now,
                         "interval_s": 1, "gap_s": (now - previous) / 1e9 if previous is not None else None,
                         "host_cpu_pct": psutil.cpu_percent() if previous is not None else None,
                         "host_load_1m_5m_15m": os.getloadavg(), "host_ram_available_bytes": psutil.virtual_memory().available,
                         "processes": process_rss(args.pid, missing), "gpus": gpus(fields, missing),
                         "nic": {name: vals._asdict() for name, vals in psutil.net_io_counters(pernic=True).items()},
                         "rdma_counters": rdma or None, "rdma_data_counter_unit_bytes": 4,
                         "sample_duration_s": (time.monotonic_ns() - now) / 1e9,
                         "unavailable": missing})
            previous = now
            tick += 1
            if tick < time.monotonic():
                tick = time.monotonic()
            stop.wait(max(0, tick - time.monotonic()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--attempt-id", required=True)
    p.add_argument("--node", required=True)
    p.add_argument("--pid", type=int, action="append", default=[], help="Serving or load-generator root PID; include each independent process tree")
    p.add_argument("--output", type=Path, required=True)
    sample(p.parse_args())
