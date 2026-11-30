# OpenR1-Math on the CERN FABRIC slice

For a fresh four-workload replay or a local redraw, start with the [FABRIC reproduction guide](../fabric/README.md). This file records the original CERN experiments and their controls.

This is the first dataset in the scaled Figure 6 reproduction. The physical pool was one NVIDIA A40 and two NVIDIA A30s. FABRIC inventory showed both CERN A40s allocated at the start of this session. The target pool of two A40s and two A30s remains a separate run.

## Fixed inputs

- BF16 `Qwen/Qwen1.5-MoE-A2.7B-Chat` at `ec052fda178e241c7c443468d2fa1db6618996be`, using the checkpoint already verified on the three GPUs. The model file manifest identity was `5d322584d22c982c73a014afebfbc41072351fa35c837ecae667ae95310931f1`.
- OpenR1-Math-220k `default/train` at `e4e141ec9dea9f8326f4d347be56105859b2bd68`. The [workload manifest](workload-manifest.json) records the input shard hash, tokenizer hashes, and disjoint 32-request pilot and 480-request measured traces. The frozen Qwen chat token IDs and the same requested generation lengths go to both systems. Greedy generation ignores EOS so each request generates its assigned token budget. Output lengths are bounded to 64–256 tokens for the scaled run. [Dataset snapshot](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k/tree/e4e141ec9dea9f8326f4d347be56105859b2bd68)
- HexGen-2 uses the CERN Qwen port with PyTorch 2.5.1 and Transformers 4.51.3. HexGen-3 uses the release at `efa3ed99e4337e5443f5fe4ee8c2fb2c29076de7`, SGLang 0.4.9.post6, PyTorch 2.7.1, Transformers 4.54.1, Triton 3.3.1, CUDA 12.6, Mooncake 0.3.7, and the released StepMesh C++ implementation compiled with GPUDirect support. [HexGen-3 release](https://github.com/Relaxed-System-Lab/HexGen-3/tree/efa3ed99e4337e5443f5fe4ee8c2fb2c29076de7)

## Placement

Both systems ran in the `hexgen2-qwen-cern-20261123` slice. The private data plane was `qwen-data`, a CERN L2Bridge on `10.86.6.0/24`. The CPU load generator had four vCPUs and 16 GiB of memory. The GPU nodes had ConnectX-6 virtual functions at `mlx5_0:1`, RoCE v2 GID index 3, and NVIDIA driver 580.178.04.

| Host | Private IP | GPU | HexGen-2 | HexGen-3 |
| --- | --- | --- | --- | --- |
| `cern-w1` | `10.86.6.11` | A40 | Full prefill | Full prefill and HTTP router |
| `cern-w3` | `10.86.6.12` | A30 | Decode layers 0–11 | FFN tensor-parallel rank 0 |
| `cern-w6` | `10.86.6.13` | A30 | Decode layers 12–23 | Decode attention, FFN tensor-parallel rank 1, and StepMesh scheduler |
| `cern-w5` | `10.86.6.14` | CPU only | Load generator | Same load generator |

HexGen-2 caps batch size at two and uses GPUDirect NCCL for KV transfer and decoder pipeline traffic. HexGen-3 uses Mooncake/RDMA for KV transfer, StepMesh verbs for attention-to-FFN traffic across hosts, and NCCL GPUDirect for the two FFN tensor-parallel ranks. HexGen-3 uses two AFD microbatches where batch size permits, Triton attention, and eager execution with CUDA graphs, overlap scheduling, and radix caching disabled.

## Qualification

HexGen-2 passed the three frozen requests over the data plane from the CPU node and returned the same 25 tokens as the single-model reference. An unpatched HexGen-3 attempt returned the same three first tokens, then diverged during both multi-token requests. The released loader skipped the shared expert's merged gate and up projections in the FFN role. [The patch](qwen-shared-expert.patch) loads those parameters while retaining the role-specific attention loading. After applying the patch, HexGen-3 matched all 25 tokens from HexGen-2 on the same three requests. The [qualification receipt](qualification-results.json) records the matched token counts and the patched source checksum.

The StepMesh scheduler is launched externally before the model processes to provide a listening RDMA endpoint when FFN and attention initialize. The SGLang workers use `--skip-tokenizer-init` to return token IDs for the input IDs prepared on the CPU client. The qualification logs record the Mooncake interface and RoCE GID, StepMesh worker and server initialization, and FFN NCCL paths using `NET/IB/1/GDRDMA`.

## Commands

On each GPU node place the released HexGen-3 checkout in `~/hexgen3-openr1` and the baseline and pinned checkpoint in `~/hexgen2-qwen`. From the HexGen-3 checkout root, run `patch -p1 < qwen-shared-expert.patch`. Stage the launchers in their corresponding directories. Build HexGen-3 with `runtime3.sh`, `toolchain.sh`, and `stepmesh-build.sh`. Stage the replay client and traces in `~/openr1-controller` on the CPU node. The controller scripts take SSH wrapper paths. The GPU wrapper accepts one role from `prefill`, `decode-1`, or `decode-2` followed by an SSH command. The CPU wrapper accepts the SSH command.

```bash
bash switch-openr1.sh "$gpu_ssh" "$cpu_ssh" start hexgen2 h2-openr1-calibration 29667
.venv/bin/python freeze-seed-traces.py workload/measured.jsonl
bash replay-openr1.sh hexgen2 h2-opening-warmup finite --request-timeout 100
bash replay-openr1.sh hexgen2 h2-openr1-calibration offline --duration 205
PYTHONPATH=hexgen2/source .venv/bin/python freeze-schedules.py \
  runs/h2-openr1-calibration/hexgen2/summary.json schedules
bash switch-openr1.sh "$gpu_ssh" "$cpu_ssh" stop hexgen2 h2-openr1-calibration
python3 run-matrix.py schedules/plan.json captures --switch switch-openr1.sh \
  --gpu "$gpu_ssh" --cpu "$cpu_ssh"
python3 analyze-openr1.py schedules/plan.json captures analysis --seed-traces seed-traces.json
python3 plot-openr1.py analysis/rate-summary.csv analysis/openr1-figure6.png
python3 plot-openr1.py analysis/rate-summary.csv analysis/figure6-normalized-primary.png --normalized-primary
```

Run the replay and trace-freezing commands in the CPU node's experiment directory. Copy the complete `schedules/` directory to the controller that holds the SSH wrappers before running the matrix. The runner reuses a drained runtime when the same method ends one pair and starts the next. A fresh runtime receives the three frozen warmup requests before measurement starts.

All online pairs use the same trace, arrival offsets, duration, request IDs, and client clock. The analysis rejects any mismatch. The throughput metric is completed requests divided by the fixed window duration. P99 is nearest-rank elapsed time from HTTP submission to the final token, over successes including the drain. Report successes, failures, and tail sample counts alongside P99. The physical pool was held fixed across arms, so relative requests per cost use the ratio of measured requests per second at the compared operating points.

## Frozen sweep

The four-request calibration queue ran for a 205-second measurement window. The first three successful completions arrived at 68.685, 137.273, and 205.515 seconds. Two requests timed out during the drain. The calibration uses the median 68.415-second gap between those three completions, which estimates 0.01462 requests per second while the decoder stays busy. The [calibration record](schedules/calibration.json) retains the fixed-window estimate as well. The controller stopped that runtime and started a fresh HexGen-2 instance before the first measured pair.

Seeds 61, 305, and 997 each cover five offered loads with disjoint segments of the frozen measured trace. The [seed manifest](seed-traces.json) records the ranges and hashes. The primary 0.85× load has 480-second windows and the other rates have 240-second windows. The [replay manifest](schedules/plan.json) records every requested rate, duration, offered count, and arm order. Each arm has the same 450-second HTTP request timeout and 460-second drain allowance. Small request counts constrain the resolution of empirical P99.

## Decode batch size one control

`OPENR1_BATCH_ONE=1` sets HexGen-2's `--max-batch` and the HexGen-3 decode-attention worker's `--max-running-requests` to one. The replay keeps the three 0.85× schedules, their original arm order, and the client admission settings. Requests can queue at the original offered times. The cap leaves HexGen-3's separate prefill scheduler in use. A single decode request also leaves its two-way AFD microbatching inactive.

Stage the current launchers on the GPUs and run the control from a fresh replay directory on the CPU node. Use a separate capture directory and verify the observed batch size against the HexGen-2 per-request `native.batch` fields and the HexGen-3 decode-attention log.

```bash
jq '[.[] | select(.multiplier == 0.85)]' schedules/plan.json > schedules/batch-one-plan.json
OPENR1_BATCH_ONE=1 python3 run-matrix.py schedules/batch-one-plan.json captures-batch-one \
  --switch switch-openr1.sh --gpu "$gpu_ssh" --cpu "$cpu_ssh"
python3 analyze-openr1.py schedules/batch-one-plan.json captures-batch-one analysis-batch-one \
  --seed-traces seed-traces.json
```

## HexGen-2 Qwen decode dispatch A/B

The Qwen port's Transformers 4.51.3 MoE block called `torch.where` for all 60 experts in each layer, including experts with no assigned tokens. On CUDA these variable-length lookups synchronize with the host. The updated worker reads the top-k assignments once per MoE layer during single-token CUDA decode and dispatches only the selected experts. It uses the same routing weights, expert weights, shared expert, and accumulation order. The reference arm sets `OPENR1_REFERENCE_QWEN_MOE=1`.

Stage the updated HexGen-2 package and `launch-baseline.sh` on the same CERN slice for both arms, using the pinned BF16 checkpoint. Stage the existing qualification trace, per-seed traces, and schedules on the separate CPU client. Run from the controller with the same GPU and CPU SSH wrappers as the main comparison.

```bash
bash run-qwen-decode-ab.sh "$gpu_ssh" "$cpu_ssh" captures-qwen-decode
```

The runner starts fresh workers for every arm, uses the existing batch cap of two, and replays the 0.85× load for seeds 997 and 305, reversing the arm order for the second seed. Each arm also runs the first request from the frozen seed 997 trace by itself. The runner records the commands and archives the warmup, isolated request, workload, and rank logs. Verify the 25 qualification tokens and the paired workload outputs. Use the rank logs to confirm GPUDirect RDMA and to measure decode service time, and use the client captures to compare end-to-end P99 and completions inside the 480-second window.

## HexGen-1 at 12 arrivals/min

The [Qwen worker](../../../../hexgen1/source/hexgen/qwen/replay_worker.py) uses HexGen-1's GPipe forward path for both prefill and decode. One A40 and two A30s run layers 0–7, 8–15, and 16–23 respectively, with tensor-parallel degree one. Each stage owns its KV cache throughout the request. The worker shares the pinned BF16 Qwen loader, model operators, expert dispatch and HTTP replay harness with the fixed HexGen-2 adapter. Its batch cap is two and its 10 ms admission window groups requests by equal input length and output budget.

On the same CERN hosts, stage the pinned checkpoint and baseline Python/NCCL environment, install `einops==0.8.1`, and copy `hexgen1/source/hexgen` and `launch-hexgen1.sh` into the equivalent paths under `~/hexgen2-qwen` on all GPU nodes. Stage the 36-arrival schedules and frozen seed 61 traces from the 12-arrivals/min results on the CPU node. Stage the updated `replay-openr1.sh` there as well. For each workload, start fresh workers, then run the three-request smoke replay and verify all 25 tokens against the archived fixed HexGen-2 smoke before starting the measured replay.

```bash
run=openr1-r1200-s061
worker_run="matrix-$run-hexgen"
trace=workload/measured.jsonl
bash switch-openr1.sh "$gpu_ssh" "$cpu_ssh" start hexgen "$worker_run"
bash "$cpu_ssh" "bash ~/openr1-controller/replay-openr1.sh hexgen 'warm-$worker_run' finite --request-timeout 100 --drain-timeout 110"
bash "$cpu_ssh" "bash ~/openr1-controller/replay-openr1.sh hexgen '$run' online --duration 180 --arrivals 'schedules/$run.json' --trace '$trace' --request-timeout 180 --drain-timeout 190"
bash "$cpu_ssh" "tar -czf - -C ~/openr1-controller/runs/$run hexgen" > "$captures/$run-hexgen.tgz"
bash switch-openr1.sh "$gpu_ssh" "$cpu_ssh" stop hexgen "$worker_run"
```

For the other three workloads, use `workload/<workload>/measured.jsonl` and the corresponding `*-r1200-s061` run ID. Record the placement and each rank's NCCL GPUDirect logs. `summarize-hexgen1.py` checks that the archived HexGen-2 and HexGen-3 captures match the HexGen-1 trace and schedule before it combines their measured results. Render the combined summaries with `plot-figure6.py --relative-to-fixed-baseline --load-multiplier 12 --include-hexgen1`. [Four-workload results](figure6-suite-12-arrivals-hexgen1/README.md)

## Overload probes

After the first two seeds, HexGen-3 had finished every arrival inside the 1.40× windows. The [extension manifest](schedules-extension/plan.json) freezes three 180-second probes at 4×, 12×, and 24× using seed 61. Each request has a 180-second HTTP timeout, and each arm has a 190-second drain allowance. Every request deadline falls after the end of the measurement window. Report timeouts and completions together for these high-load probes.

Generate the extension schedules on the CPU node with the same calibration file, or copy the committed `openr1-*.json` schedules into the CPU node's `schedules/` directory. Use the same physical workers and CPU client.

```bash
python3 run-matrix.py schedules-extension/plan.json captures   --switch switch-openr1.sh --gpu "$gpu_ssh" --cpu "$cpu_ssh"   --request-timeout 180 --drain-timeout 190
python3 analyze-openr1.py schedules-extension/plan.json captures extension-analysis   --seed-traces seed-traces.json
```

## Four-A30 HexGen-1 baseline at 12 arrivals/min

Attach two A30s to each of two FABRIC VMs and place the VMs on separate physical hosts. Run [`launch-hexgen1-replica.sh`](launch-hexgen1-replica.sh) on both VMs. Each replica runs a 12/12 layer pipeline for prefill and decode. Qualify both endpoints with the pinned BF16 Qwen checkpoint against the same 25 frozen reference tokens. A separate CPU client replays the original trace and 36 arrivals in 180 seconds, alternating between the two endpoints. Run all four workloads with fresh workers and record the assigned hosts and NCCL logs.

The December 1–2, 2026 advance reservation was canceled before activation. FABRIC closed the replica slivers on `gatech-w1` and `psc-w1`, the load generator on `gatech-w3`, and the L2STS client network. GPU qualification and measurement require a replacement lease.

Pass the new captures to `summarize-hexgen1.py --homogeneous-captures`. It checks request and schedule equality and verifies that each replica received 18 requests. Use `plot-figure6.py --include-hexgen1 --homogeneous-costs` for the fourth bar. The price proxy is $1.27/hr for one A40 plus two A30s and $1.28/hr for four A30s. Divide throughput by hourly GPU cost and multiply P99 by hourly GPU cost before taking ratios to fixed HexGen-2. [A30 rate](https://www.synpixcloud.com/gpus/a30) · [A40 rate](https://www.synpixcloud.com/gpus/a40)

## Three-A30 HexGen-1 pilot at 12 arrivals/min

The [GATECH pilot](figure6-suite-12-arrivals-3a30/README.md) used one three-stage HexGen-1 pipeline on three A30 hosts and a separate CPU load generator. It replayed all four frozen workloads over GPUDirect RDMA. Combine its captures with the earlier CERN results using `summarize-hexgen1.py --homogeneous-captures <captures> --homogeneous-replicas 1`. The linked figure uses a GPU cost proxy of $0.96/hr for the pilot.
