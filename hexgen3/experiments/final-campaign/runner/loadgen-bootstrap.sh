#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /home/ubuntu/star-campaign
sudo -n apt-get -o DPkg::Lock::Timeout=300 update
sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y git python3-venv zstd curl iputils-ping
python3 -m venv .tool
.tool/bin/pip install --disable-pip-version-check uv==0.8.14
uv="$PWD/.tool/bin/uv"
export UV_HTTP_TIMEOUT=120
test -f .venv/bin/python || "$uv" venv --python 3.11 .venv
"$uv" pip install --python .venv/bin/python aiohttp==3.11.18 psutil==6.1.0 numpy==1.26.4 zstandard==0.23.0
test -f diagnostics-venv/bin/python || "$uv" venv --python 3.11 diagnostics-venv
"$uv" pip install --python diagnostics-venv/bin/python --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match 'torch==2.5.1+cpu' numpy==1.26.4
diagnostics-venv/bin/python -c 'import torch;print(torch.__version__)'
.venv/bin/python -V
