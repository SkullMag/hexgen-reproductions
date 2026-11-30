#!/usr/bin/env bash
set -euo pipefail

run="$1"
bind="$2"
cd "$HOME/hexgen2-qwen"

export PYTHONPATH="$PWD/hexgen1/source/hexgen:$PWD/hexgen2/source"
export CUDA_VISIBLE_DEVICES=0,1
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME='=lo'
export NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
export NCCL_LAUNCH_ORDER_IMPLICIT=1 NCCL_LAUNCH_RACE_FATAL=1 CUDA_MODULE_LOADING=LAZY
export LD_PRELOAD="$PWD/nccl-runtime/nvidia/nccl/lib/libnccl.so.2"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
mkdir -p "$run"
export NCCL_DEBUG_FILE="$PWD/$run/nccl-%p.log"

exec .venv/bin/python -u -m torch.distributed.run --standalone --nproc-per-node=2 \
    --module qwen.replay_worker --model-dir "$PWD/checkpoint" \
    --partition 12 12 --bind "$bind" --output "$run"
