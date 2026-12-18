#!/usr/bin/env bash
# Run only on fresh, dedicated T4/Quadro guests if nouveau owns the GPU. The
# driver reads the GSP setting at module load; reboot this guest after staging.
set -euo pipefail
sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=360 update
sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=360 install -y \
  "linux-headers-$(uname -r)" nvidia-driver-580-server ibverbs-utils rdma-core perftest python3-venv
printf 'blacklist nouveau\noptions nouveau modeset=0\n' | sudo -n tee /etc/modprobe.d/hexgen-nouveau.conf
printf 'options nvidia NVreg_EnableGpuFirmware=0\n' | sudo -n tee /etc/modprobe.d/hexgen-nvidia.conf
sudo -n update-initramfs -u -k "$(uname -r)"
