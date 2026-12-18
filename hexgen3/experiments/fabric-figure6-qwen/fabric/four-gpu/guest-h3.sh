#!/usr/bin/env bash
set -euo pipefail
if [[ -d /mnt/hexgen-campaign-ram/build-tmp ]]; then
    export TMPDIR=/mnt/hexgen-campaign-ram/build-tmp
fi
cd "$HOME/hexgen3-openr1"
revision=efa3ed99e4337e5443f5fe4ee8c2fb2c29076de7
model=runtime/python/sglang/srt/models/qwen2_moe.py
expected=b0b44b98eaa8851fba78aa5e131781298a901ac0dceef2573a8ac921838c1c4c
[[ -d .git ]] || git init -q
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
    git fetch --depth 1 https://github.com/Relaxed-System-Lab/HexGen-3.git "$revision"
    git checkout --detach FETCH_HEAD
fi
[[ "$(git rev-parse HEAD)" == "$revision" ]]
if ! echo "$expected  $model" | sha256sum --check --status; then
    git apply --unidiff-zero qwen-shared-expert.patch
fi
echo "$expected  $model" | sha256sum --check
# The supplement augments the base trace's new file and may already be applied.
if ! git apply --reverse --check h3-wire-expert-events.patch 2>/dev/null; then
    if ! git apply --reverse --check h3-unsplit-trace.patch 2>/dev/null; then
        if git apply --check h3-trace.patch; then
            git apply h3-trace.patch
        else
            git apply --reverse --check h3-trace.patch
        fi
        git apply h3-unsplit-trace.patch
    fi
    if [[ ${HEXGEN_STEPMESH_WIRE_KEYS:-0} == 1 ]]; then
        git apply h3-wire-expert-events.patch
    fi
fi
if [[ ${HEXGEN_STEPMESH_SM75:-0} == 1 ]]; then
    if git apply --check h3-turing-native-moe.patch; then
        git apply h3-turing-native-moe.patch
    else
        git apply --reverse --check h3-turing-native-moe.patch
    fi
fi
bash toolchain.sh
PIP_CONSTRAINT=$PWD/h3-constraints.txt UV_CONSTRAINT=$PWD/h3-constraints.txt bash runtime3.sh
bash stepmesh-build.sh
.venv/bin/pip freeze | tee runtime-version.txt
