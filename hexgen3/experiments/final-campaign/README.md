# Reproduce HexGen-1, HexGen-2 and HexGen-3 on FABRIC

Use this guide for the five-minute FP16 latency experiments. Run commands from the **repository root**, in a Git checkout of the revision you want to test. Keep the same checkout and working directory through verification. For the earlier BF16 cost experiment use the separate [Figure 6 guide](../fabric-figure6-qwen/fabric/README.md).

## Install the tools

Use Python 3.12 on macOS or Linux. The local checks and workload generator need no FABRIC credentials or model weights. Run data stays under your private run directory.

```bash
EXP=hexgen3/experiments/final-campaign
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r "$EXP/requirements.txt"
export MPLBACKEND=Agg
```

The runner generates request files from the public OpenR1 input corpus and a pinned index. Each generated file must match its expected hash. The plotting code reads your own verified measurements.

**Scoring.** For a successful response of the requested length, use the client terminal offset minus the scheduled arrival offset. Assign 180 s to each other scheduled request, including timeouts and short responses. Divide the sum by the total scheduled count. This is a penalized mean. A penalty does not establish the actual completion time of a failed request. Report the complete, scheduled and timeout counts alongside each mean. Keep each placement separate.

## What stays fixed

| Factor varied | Values | Held constant |
|---|---|---|
| Offered requests/min | 4, 8, 12, 16, 20 | 128 input, 64 output |
| Input tokens | 128, 256, 384, 512, 768, 1024 | 12 requests/min, 64 output |
| Output tokens | 64, 128, 192, 256 | 12 requests/min, 128 input |

The shared 12 requests/min, 128/64 case runs once per engine. Each allocation has 13 distinct cases × 3 engines, or 39 replays and 3,324 scheduled client outcomes. The arrival windows alone take 195 minutes. Budget additional time for provisioning, downloads, compilation, pilots, worker startup, drain and archive transfer. Twelve hours is a lease request, not an estimate of measured service time.

- **Model** — Qwen/Qwen1.5-MoE-A2.7B-Chat in FP16, checkpoint and tokenizer revision `ec052fda178e241c7c443468d2fa1db6618996be`. GPU guests fetch and [verify the weights](../fabric-figure6-qwen/fabric/checkpoint-sha256.json).
- **Workload** — [frozen OpenR1-Math inputs](inputs/frozen/index.json), exact token IDs, generation budgets and open-loop Poisson offsets with seed `20261202`. Each engine sees the same inputs and schedules. The arrival window is 300 s, the client timeout is 180 s from scheduled arrival and the maximum drain is 240 s.
- **H1** — [GPipe replay worker](../../../hexgen1/source/hexgen/qwen/replay_worker.py) with four pipeline stages of six layers each.
- **H2** — [corrected Qwen decoder](../../../hexgen2/source/hexgen2/qwen_stage.py) with two prefill ranks, KV transfer and two decode ranks. The single-token routed-expert fix is included in the source tree.
- **H3** — [pinned upstream](https://github.com/Relaxed-System-Lab/HexGen-3/tree/efa3ed99e4337e5443f5fe4ee8c2fb2c29076de7) with the shared-expert fix, event tracing, SM 7.5 support and [H3-fixed-stream-v1](engine/h3-stream-prefill-lifetime.patch). Two GPUs serve prefill. Both decode GPUs hold FFN shards and the second also serves attention. The router keeps the prefill response alive during streaming. The timed path uses one attention/FFN microbatch.
- **Runtime** — [GPU and CPU launchers and package constraints](../fabric-figure6-qwen/fabric/four-gpu/). OS packages, drivers, hosting hardware and network conditions can change. Use recorded versions, topology and effective runtime arguments when comparing runs. Identical input hashes do not imply identical timings.

## Select a placement

| Profile | Prefill VM | Decode VM 1 | Decode VM 2 | CPU load generator | Network |
|---|---|---|---|---|---|
| [ncsa-gt](inputs/ncsa-gt/plan.json) | ncsa-w3, 2 × T4 | gatech-w1, A30 | gatech-w5, A30 | gatech-w3 | L2STS |
| [fiu-mixed](inputs/fiu-mixed/plan.json) | fiu-w4, 2 × T4 | fiu-w5, T4 | fiu-w1, Quadro RTX 6000 | fiu-w3 | L2Bridge |

Each live profile uses three GPU VMs and one CPU VM on distinct physical hosts. The two prefill ranks share a VM and have separate GPU indices. The launcher calls this rank layout `STAR` and the assignment `A` even at other sites. The physical allocation is recorded in `reservation/placement.json`. Always identify a result by profile, slice, run ID and attempt ID because profiles reuse run IDs.

The live runner supports the two topologies above. Comparisons across them change hardware and network together. One seed supports matched comparisons within a placement but does not quantify variation across seeds.

## Prepare before reserving GPUs

Install Git, OpenSSH and the `zstd` command-line tool on the workstation. Use a persistent local disk with room for the compressed captures and verification outputs. Use a fresh directory outside the tracked source. Preserve this shell's `EXP`, `RUN` and `PROFILE` values for recovery.

```bash
python "$EXP/test_reproduction.py"
python "$EXP/verify_h3.py"
PROFILE=ncsa-gt
STAMP=$(date -u +%Y%m%d%H%M%S)
RUN="$PWD/runs/$PROFILE-$STAMP"
python "$EXP/reproduce.py" prepare "$RUN" --profile "$PROFILE" --name "hexgen-final-$PROFILE-$STAMP"
python "$EXP/reproduce.py" check "$RUN"
python "$EXP/reproduce.py" inventory "$RUN" --hours 12
```

The tests simulate SSH and build both guest bundles. The H3 check fetches the pinned Git object into a temporary directory, applies the complete patch sequence and verifies the model and router hashes. To use a local Git copy instead, add `--checkout /path/to/HexGen-3`. This checks source integrity only. The GPU guests still need outbound access to GitHub, Hugging Face and package repositories.

Preparation generates the frozen inputs and checks request IDs, lengths, arrival offsets and hashes. Inventory queries FABRIC's public resource summary for the requested interval. A positive result does not guarantee admission. If a host is unavailable, retry later or repeat preparation with a new name and directory. The optional `--hosts` argument to `prepare` takes four short names in prefill, decode-1, decode-2, loadgen order. It enforces the same sites and four distinct hosts. Check the GPU models and NICs again. Record alternate hosts as a new cohort. The queue describes the default hosts. The placement manifest records the actual hosts.

## Run on FABRIC

Use a FABRIC project with GPU allocation permission, valid quota and a working [FABlib configuration](https://fabric-fablib.readthedocs.io/en/stable/). Set the project ID, bastion username and key, `FABRIC_BASTION_SSH_CONFIG_FILE`, `FABRIC_SLICE_PUBLIC_KEY_FILE` and `FABRIC_SLICE_PRIVATE_KEY_FILE` in your own `fabric_rc`. Use absolute paths and verify noninteractive bastion SSH. Supply paths to the config and a token JSON with an `id_token` field. Keep them outside the checkout.

```bash
export FABRIC_RC="$HOME/work/fabric_config/fabric_rc"
export FABRIC_TOKEN="$HOME/work/fabric_config/token.json"
python "$EXP/reproduce.py" submit "$RUN" --hours 12
python "$EXP/reproduce.py" inspect "$RUN"
```

**Submit reserves real resources.** Run it once. Repeat `inspect` until the slice is `StableOK`. Confirm that the recorded hosts match the plan and that the lease leaves enough time for the full experiment. Check the FABRIC portal before retrying a submission that disconnected.

```bash
python "$EXP/reproduce.py" start "$RUN"
python "$EXP/reproduce.py" status "$RUN"
```

Start sends a Git archive of the committed runtime to the load generator, records the commit and SHA-256, creates a slice-local SSH key and sets up the experiment interfaces. The service `star-controller.service` runs from `/home/ubuntu/star-campaign` on the CPU VM. It installs the GPU workers, configures RoCE, fetches the model and qualifies each engine. The service continues if the workstation disconnects. Recheck status until `waiting-for-review`.

**Review the pilots before timing.** Check the slice ID, sharded FP16 reference, three smoke requests totaling 25 tokens, 12 headroom requests including both length extremes, positive free memory, directed NCCL probes and actual StepMesh exchange. Both Turing profiles use live FP16 qualification. Retain any token divergence, OOM or failed transport attempt. Never relax the comparison to get a passing result. To copy available qualification evidence before approval, run `sync` without `--watch`.

```bash
python "$EXP/reproduce.py" approve "$RUN"
python "$EXP/reproduce.py" sync "$RUN" --watch
python "$EXP/reproduce.py" verify "$RUN"
```

Approval binds the current placement and pilot evidence to the frozen queue. The guest runs one arm at a time with warmup and an empty-queue check. During the sweep, large archive transfers wait for the timing lock. Keep the workstation online for sync or resume sync with the same command. All captures must reach durable storage before the lease expires.

## Verify and investigate a request

`verify` reads the local compressed archives, checks seals and hashes, ties physical devices to the initial inventory, matches each scheduled ID to one terminal client record, checks rank joins and exact server tokens for full responses, and rebuilds the reports. Expect **39 replay archives verified**. A verified replay can contain timed-out requests.

| Path relative to `$RUN` | Contents |
|---|---|
| `run-ledger.csv` | Measured run IDs, attempt IDs, relative pack paths and SHA-256 |
| `archive/reports/current/archive-index.json` | Coverage, failed attempts, verification errors and raw pack references |
| `archive/reports/penalized-latency/` | Request-rate, input-length and output-length charts and tables |
| `archive/reports/rank-joins/` | Per-request links to batches, ranks and server outputs |
| `archive/qualification/` | GPU and NIC inventory, calibration, diagnostics and final handoff |
| `archive/source/runtime.tar.gz` and `archive/campaign/runner.json` | Exact staged source archive, revision and digest |

For example, extract one H3 request and the run's telemetry into a fresh directory.

```bash
python "$EXP/request_trace.py" "$RUN" "$PROFILE" \
  StarA-H3fixed-W1-r04-s20261202 W1-r04-s20261202-00000 \
  "$RUN/trace-example" --telemetry
```

Read `selection.json`, the client stream and the matching role events together. Use the raw pack for indirect transfers keyed only by batch or transfer ID. GPU and host samples target one-second intervals. Keep gaps and unavailable counters distinct from zero. Use client monotonic time for end-to-end latency and check the clock probes before comparing host timestamps.

## Export the latency data

After verification, create a separate export with a placement description, per-run statistics, client outcomes and SHA-256 checksums. This command reads the verified archive without modifying it.

```bash
python "$EXP/export_results.py" "$RUN/export" "$RUN/archive"
```

To combine different placements, pass each verified archive directory after the destination. The script checks the release receipts, archive hashes and outcome hashes. It omits private SSH settings, management addresses, generated text and server logs. Review the placement names and slice IDs before distributing an export.

## Resume or close

- After a disconnect, restore the same checkout, virtual environment, environment variables and absolute `RUN` directory. Inspect the existing receipt and service status. Resume `sync --watch`. A token refresh only requires updating the local token path or file for FABRIC API calls.
- For a stopped service, inspect `sudo journalctl -u star-controller.service` on the load generator and `/home/ubuntu/star-campaign/engine/status.jsonl`. Preserve logs and run a one-shot `sync`. Correct transient failures and rerun `start` only on the same allocation with the same committed snapshot. Review the pilots again if approval is outstanding.
- On a terminal failure, preserve the partial archive, qualification logs, guest state and missing IDs. Automated release requires full verification. If abandoning an incomplete run, copy the remaining evidence before lease expiry, verify the copy and use the FABRIC portal to close only the recorded slice when authorized. Never create a success receipt for an incomplete experiment.
- After successful verification, retain the entire private run directory. The release command rechecks the archive, final handoff, plan, hosts and slice ID before requesting deletion. Repeat inspection to confirm closure.

```bash
python "$EXP/reproduce.py" release "$RUN"
python "$EXP/reproduce.py" inspect "$RUN"
```
