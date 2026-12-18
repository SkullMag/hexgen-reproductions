"""Retain STAR GPU identity and NUMA/NIC locality directly from the allocated devices."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
from stage import base, read, save


def capture(root):
    stage = root / "engine/stage-A"
    placement = read(stage / "placement.json")
    target = root / "archive/qualification/initial-hardware"
    if (target / "identity.json").exists():
        return
    tmp = target.parent / (".initial-hardware." + str(time.time_ns()))
    tmp.mkdir(parents=True)
    roles = ("prefill-1", "decode-1", "decode-2", "loadgen")

    def one(role):
        n = placement["nodes"][role]
        shell = f"""set -eu
hostname
date -u +%FT%T.%NZ
getconf _NPROCESSORS_ONLN
lscpu
df -B1 /
stat /sys/bus/pci/devices/{n["nic_pci"]}
cat /sys/bus/pci/devices/{n["nic_pci"]}/numa_node
cat /sys/bus/pci/devices/{n["nic_pci"]}/local_cpulist
ip -br address
ip -details link show "$(ls /sys/bus/pci/devices/{n["nic_pci"]}/net)"
"""
        if role != "loadgen":
            shell += """nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,memory.total,driver_version --format=csv
nvidia-smi topo -m
for pcidev in /sys/bus/pci/drivers/nvidia/????:??:??.?; do
  readlink -f "$pcidev"; cat "$pcidev/numa_node" "$pcidev/local_cpulist"
done
rdma link
"""
        cp = base.ssh(stage, role, shell, check=True, capture_output=True, timeout=60)
        path = tmp / (role + ".txt")
        path.write_bytes(cp.stdout + cp.stderr)
        return role, base.digest(path)

    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(one, roles))
    save(
        tmp / "identity.json",
        dict(schema_version=1, utc_ns=time.time_ns(), slice_id=placement["slice_id"], files_sha256=hashes),
    )
    tmp.rename(target)


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
