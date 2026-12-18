#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/hexgen2-qwen"
: "${RANK:?}" "${WORLD_SIZE:?}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}" "${HEXGEN_ATTEMPT_ID:?}"
export LOCAL_RANK=0 CUDA_VISIBLE_DEVICES="${HEXGEN_GPU_INDEX:-0}"
source rdma-env.sh
export PYTHONPATH="$PWD/hexgen2/source"
export NCCL_SOCKET_IFNAME="=$GLOO_SOCKET_IFNAME"
export NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_NET_GDR_LEVEL=SYS NCCL_NET_GDR_READ=1
export NCCL_IB_PCI_RELAXED_ORDERING=0 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
export NCCL_LAUNCH_ORDER_IMPLICIT=1 NCCL_LAUNCH_RACE_FATAL=1
export LD_PRELOAD="$PWD/nccl-runtime/nvidia/nccl/lib/libnccl.so.2"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,ENV
export NCCL_DEBUG_FILE="$PWD/$HEXGEN_ATTEMPT_ID/nccl-$RANK.log"
mkdir -p "$HEXGEN_ATTEMPT_ID"
case "$1" in
    transport)
        export HEXGEN_LINK_PROGRESS="$PWD/$HEXGEN_ATTEMPT_ID/link-progress-$RANK.jsonl"
        export OPENR1_LINK_BYTES="${OPENR1_LINK_BYTES:-8,4096,524288,4194304,67108864}"
        exec .venv/bin/python -u link-check.py ;;
    reference)
        exec .venv/bin/python -u -m hexgen2.qwen_sharded_reference --device cuda \
            --model-dir checkpoint --trace "$HEXGEN_ATTEMPT_ID/requests.jsonl" --dtype "$OPENR1_DTYPE" \
            --output "$HEXGEN_ATTEMPT_ID/reference" ;;
    *) exit 2 ;;
esac
