#!/usr/bin/env bash
set -euo pipefail
rank="$1"; run="$2"; port="$3"
cd "$HOME/hexgen2-qwen"
export PYTHONPATH="$PWD/hexgen2/source"
export RANK="$rank" WORLD_SIZE="${HEXGEN_WORLD_SIZE:-3}" LOCAL_RANK=0 CUDA_VISIBLE_DEVICES="${HEXGEN_GPU_INDEX:-0}"
export MASTER_ADDR="${HEXGEN_MASTER_ADDR:-10.86.6.11}" MASTER_PORT="$port"
export GLOO_SOCKET_IFNAME="$(cat rdma-iface.txt)"
export NCCL_SOCKET_IFNAME="=$GLOO_SOCKET_IFNAME"
export NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_IB_HCA="=mlx5_0:1" NCCL_IB_GID_INDEX=3
[[ ! -f rdma-env.sh ]] || source rdma-env.sh
export NCCL_NET_GDR_LEVEL=SYS NCCL_NET_GDR_READ=1
export NCCL_IB_PCI_RELAXED_ORDERING=0 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
export NCCL_LAUNCH_ORDER_IMPLICIT=1 NCCL_LAUNCH_RACE_FATAL=1 CUDA_MODULE_LOADING=LAZY
export LD_PRELOAD="$PWD/nccl-runtime/nvidia/nccl/lib/libnccl.so.2"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
mkdir -p "$run"
export NCCL_DEBUG_FILE="$PWD/$run/nccl-$rank.log"
phase=decode
case "$WORLD_SIZE" in
    3) flags=(--three-rank-qwen); if [[ "$rank" == 0 ]]; then phase=prefill; fi ;;
    4) flags=(); if (( rank < 2 )); then phase=prefill; fi ;;
    *) echo "Expected three or four ranks" >&2; exit 2 ;;
esac
if [[ "${4:-}" == audit ]]; then flags+=(--audit); fi
if [[ "${OPENR1_REFERENCE_QWEN_MOE:-0}" == 1 ]]; then flags+=(--reference-qwen-moe); fi
max_batch=2
if [[ "${OPENR1_BATCH_ONE:-0}" == 1 ]]; then max_batch=1; fi
exec .venv/bin/python -u -m hexgen2.comparison_worker --method hexgen2 \
  --phase "$phase" --model-dir "$PWD/checkpoint" --dtype "${OPENR1_DTYPE:-bfloat16}" --baseline-root "$PWD" --max-batch "$max_batch" \
  --batch-wait-ms 10 --bind "${HEXGEN_BIND:-10.86.6.$((11 + rank))}" --port 8210 --output "$run" "${flags[@]}"
