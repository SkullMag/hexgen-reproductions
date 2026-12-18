#!/usr/bin/env bash
set -euo pipefail
role="$1"
log_level="${2:-info}"
cd "$HOME/hexgen3-openr1"
export CUDA_VISIBLE_DEVICES="${HEXGEN_GPU_INDEX:-0}" CUDA_HOME=/usr/local/cuda-12.6
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$HOME/hexgen2-qwen/hexgen2/source${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME="$(cat "$HOME/hexgen2-qwen/rdma-iface.txt")"
export SGLANG_LOCAL_IP_NIC="$GLOO_SOCKET_IFNAME"
export NCCL_SOCKET_IFNAME="=$GLOO_SOCKET_IFNAME"
export NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_IB_HCA="=mlx5_0:1" NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=SYS NCCL_NET_GDR_READ=1 NCCL_IB_PCI_RELAXED_ORDERING=0
[[ ! -f "$HOME/hexgen2-qwen/rdma-env.sh" ]] || source "$HOME/hexgen2-qwen/rdma-env.sh"
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=700
prefill_ip="${HEXGEN_PREFILL_HEAD:-10.86.6.11}"
ffn_ip="${HEXGEN_FFN_HEAD:-10.86.6.12}"
attn_ip="${HEXGEN_ATTN_ADDR:-10.86.6.13}"
model="$HOME/hexgen2-qwen/checkpoint"
common=(--model-path "$model" --dtype "${OPENR1_DTYPE:-bfloat16}" --context-length 1792
    --chunked-prefill-size 2048 --max-prefill-tokens 2048
    --disable-overlap-schedule --disable-cuda-graph --disable-radix-cache
    --disable-custom-all-reduce --skip-server-warmup --skip-tokenizer-init
    --attention-backend triton --sampling-backend pytorch --log-level "$log_level")
if [[ -n "${OPENR1_H3_SERVER_SEED:-}" ]]; then
    common+=(--random-seed "$OPENR1_H3_SERVER_SEED")
fi
pd=(--disaggregation-transfer-backend mooncake --disaggregation-ib-device "${HEXGEN_IB_DEVICE:-mlx5_0}"
    --disaggregation-bootstrap-port 9001)
case "$role" in
    prefill|prefill-0|prefill-1)
        prefill_shards=()
        if [[ "$role" != prefill ]]; then
            prefill_shards=(--tp 2 --nnodes 2 --node-rank "${role##*-}" --dist-init-addr "$prefill_ip:29721")
        fi
        export SGLANG_HOST_IP="${HEXGEN_BIND:-$prefill_ip}"
        http_port=8301
        # SGLang starts a dummy HTTP health server on non-head nodes too.
        if [[ "$role" == prefill-1 && "$SGLANG_HOST_IP" == "$prefill_ip" ]]; then http_port=8305; fi
        exec .venv/bin/python -u -m sglang.launch_server "${common[@]}" "${pd[@]}" \
            "${prefill_shards[@]}" --host "$SGLANG_HOST_IP" --port "$http_port" --disaggregation-mode prefill \
            --mem-fraction-static 0.86 --max-total-tokens 4096
        ;;
    router)
        exec .venv/bin/python -u -m sglang.srt.disaggregation.mini_lb \
            --prefill "http://$prefill_ip:8301" --prefill-bootstrap-ports 9001 \
            --decode "http://$attn_ip:8302" --host "$prefill_ip" --port 8300
        ;;
    stepmesh-scheduler|attn|ffn-0|ffn-1|probe-attn|probe-ffn)
        export AFD_SCHED_HOST="$ffn_ip"
        export DMLC_PS_ROOT_URI="$attn_ip"
        export MLC_INTERFACE="$GLOO_SOCKET_IFNAME" DMLC_INTERFACE="$GLOO_SOCKET_IFNAME"
        export DMLC_ENABLE_RDMA=ibverbs
        export PS_VERBOSE="${PS_VERBOSE:-1}" STEPMESH_SCHEDULER_STARTED=1
        export DMLC_PS_ROOT_PORT=8123 DMLC_NUM_SERVER=1 DMLC_NUM_WORKER=1
        export DMLC_GROUP_SIZE=1 DMLC_NODE_RANK=0 STEPMESH_GPU=0
        if [[ "$role" == probe-* ]]; then
            export DMLC_NODE_HOST="${HEXGEN_BIND:?}"
            exec .venv/bin/python -u stepmesh-exchange.py "${role#probe-}"                 "${HEXGEN_ATTEMPT_ID:?}/$role.jsonl"
        fi
        if [[ "$role" == stepmesh-scheduler ]]; then
            export DMLC_NODE_HOST="$attn_ip"
            exec .venv/bin/python -u -c 'from sglang.srt.layers.afd import stepmesh_scheduler; stepmesh_scheduler()'
        fi
        if [[ "$role" == attn ]]; then
            export SGLANG_HOST_IP="$attn_ip" DMLC_NODE_HOST="$attn_ip"
            max_running_requests=16
            if [[ "${OPENR1_BATCH_ONE:-0}" == 1 ]]; then max_running_requests=1; fi
            exec .venv/bin/python -u -m sglang.launch_server "${common[@]}" "${pd[@]}" \
                --host "$SGLANG_HOST_IP" --port 8302 --disaggregation-mode decode \
                --afd-perspective attn --afd-mirco-batch "${HEXGEN_AFD_MICROBATCHES:-2}" --max-total-tokens 6144 \
                --mem-fraction-static 0.90 --max-running-requests "$max_running_requests"
        fi
        rank="${role##*-}"
        export SGLANG_HOST_IP="${HEXGEN_BIND:-10.86.6.$((12 + rank))}"
        export DMLC_NODE_HOST="$SGLANG_HOST_IP"
        http_port=8303
        if [[ "$rank" == 1 && "$SGLANG_HOST_IP" == "$ffn_ip" ]]; then http_port=8304; fi
        exec .venv/bin/python -u -m sglang.launch_server "${common[@]}" \
            --host "$SGLANG_HOST_IP" --port "$http_port" --disaggregation-mode null \
            --afd-perspective ffn --afd-mirco-batch "${HEXGEN_AFD_MICROBATCHES:-2}" --max-total-tokens 1792 \
            --mem-fraction-static 0.83 --tp 2 --nnodes 2 --node-rank "$rank" \
            --dist-init-addr "$ffn_ip:29722"
        ;;
    *)
        printf 'Unknown HexGen-3 role %s\n' "$role" >&2
        exit 2
        ;;
esac
