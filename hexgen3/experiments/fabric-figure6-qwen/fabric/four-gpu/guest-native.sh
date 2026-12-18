#!/usr/bin/env bash
# Called once per VM. Model spec strings use the order reported by nvidia-smi.
set -euo pipefail
if [[ -d /mnt/hexgen-campaign-ram/build-tmp ]]; then
    export TMPDIR=/mnt/hexgen-campaign-ram/build-tmp
fi
cd "$HOME/hexgen2-qwen"
pci="$1" address="$2"
shift 2
if ! nvidia-smi --query-gpu=name --format=csv,noheader || ! command -v rdma; then
    bash platform.sh
fi
mapfile -t names < <(nvidia-smi --query-gpu=name --format=csv,noheader)
if [[ "${#names[@]}" != "$#" ]]; then
    echo "GPU count mismatch: allocated $# but driver exposes ${#names[@]}" >&2
    lspci -nnk
    nvidia-smi -L
    exit 1
fi
for spec in "$@"; do
    index="${spec%%:*}"
    case "${spec#*:}:${names[index]}" in
        'TeslaT4:Tesla T4'|'TeslaT4:NVIDIA T4'|'RTX6000:Quadro RTX 6000'|'RTX6000:NVIDIA Quadro RTX 6000'|'A30:NVIDIA A30'|'A40:NVIDIA A40') ;;
        *) echo "GPU $index model mismatch: expected ${spec#*:}, received ${names[index]}" >&2; exit 1 ;;
    esac
done
if ! command -v git >/dev/null || ! command -v curl >/dev/null || \
        [[ $(dpkg-query -W -f='${Status}' python3-venv 2>/dev/null) != 'install ok installed' ]]; then
    sudo -n apt-get -o DPkg::Lock::Timeout=600 update
    sudo -n apt-get -o DPkg::Lock::Timeout=600 install -y python3-venv git curl
fi
sudo -n modprobe nvidia_peermem
bash network.sh "$pci" "$address"
# Select the IPv4 RoCEv2 GID belonging to this slice's data address and NIC.
python3 - "$address" <<'PY'
import ipaddress
import shlex
import sys
from pathlib import Path
nic = Path("rdma-iface.txt").read_text().strip()
address = ipaddress.IPv4Address(sys.argv[1])
for path in sorted(Path("/sys/class/infiniband").glob("*/ports/*/gids/*")):
    port = path.parents[1]
    index = path.name
    try:
        if (port / "gid_attrs/ndevs" / index).read_text().strip() != nic:
            continue
        if (port / "gid_attrs/types" / index).read_text().strip() != "RoCE v2":
            continue
        if ipaddress.IPv6Address(path.read_text().strip()).ipv4_mapped != address:
            continue
    except OSError:
        continue
    hca = port.parents[1].name
    values = {"HEXGEN_IB_DEVICE": hca, "NCCL_IB_HCA": f"={hca}:{port.name}",
              "NCCL_IB_GID_INDEX": index, "GLOO_SOCKET_IFNAME": nic}
    print(values, flush=True)
    Path("rdma-env.sh").write_text("".join(
        f"export {key}={shlex.quote(value)}\n" for key, value in values.items()
    ))
    break
else:
    sys.exit(f"No IPv4 RoCEv2 GID for {address} on {nic}")
PY
PIP_CONSTRAINT=$PWD/native-constraints.txt bash runtime.sh
bash nccl-setup.sh
.venv/bin/pip install einops==0.8.1
if [[ -n ${STAR_WEIGHT_ROLE:-} ]]; then
    bash star-checkpoint.sh "$STAR_WEIGHT_ROLE" "$STAR_WEIGHT_OWNER" "$STAR_WEIGHT_DECODE1" "$STAR_WEIGHT_DECODE2"
elif [[ ${HEXGEN_RANGE_PREFETCH:-0} == 1 ]]; then
    HF_HUB_DISABLE_XET=1 .venv/bin/python -u prefetch-local.py
fi
if [[ -z ${STAR_WEIGHT_ROLE:-} ]]; then
    PYTHONPATH=hexgen2/source HF_HUB_DISABLE_XET=1 .venv/bin/python verify-checkpoint.py \
        --revision ec052fda178e241c7c443468d2fa1db6618996be
fi
nvidia-smi -q
nvidia-smi topo -m
rdma link
.venv/bin/pip freeze | tee runtime-version.txt
