#!/usr/bin/env bash
# Keep the pinned model on the large prefill disk. Encode only the assigned data IPs in exports.
set -euo pipefail
cd "$HOME/hexgen2-qwen"
role="${1:?}" owner="${2:?}" client1="${3:?}" client2="${4:?}"
model="$PWD/checkpoint"
mkdir -p "$model"
if [[ "$role" == prefill-1 ]]; then
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=360 install -y nfs-kernel-server
    HF_HUB_DISABLE_XET=1 .venv/bin/python -u prefetch-local.py
    PYTHONPATH=hexgen2/source .venv/bin/python verify-checkpoint.py --revision ec052fda178e241c7c443468d2fa1db6618996be
    sudo -n systemctl start nfs-kernel-server
    for client in "$client1" "$client2"; do
        sudo -n exportfs -i -o ro,sync,no_subtree_check,root_squash "$client:$model"
    done
    sudo -n exportfs -v
else
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=360 install -y nfs-common
    deadline=$((SECONDS + 5400))
    until mountpoint -q "$model"; do
        if sudo -n timeout 20 mount -t nfs -o vers=4.2,ro,hard,timeo=60,retrans=2 "$owner:$model" "$model"; then break; fi
        [[ $SECONDS -lt $deadline ]] || exit 1
        sleep 8
    done
    [[ "$(findmnt -n -o SOURCE --target "$model")" == "$owner:$model" ]]
    findmnt -n -o OPTIONS --target "$model" | tr ',' '\n' | grep -Fx ro
    PYTHONPATH=hexgen2/source .venv/bin/python verify-checkpoint.py --revision ec052fda178e241c7c443468d2fa1db6618996be
fi
findmnt -T "$model"
df -B1 "$HOME" "$model"
getconf _NPROCESSORS_ONLN
