# Reproduce Figure 6 on FABRIC

The published figure is a **scaled reproduction** using BF16 Qwen1.5-MoE-A2.7B-Chat at commit `ec052fda178e241c7c443468d2fa1db6618996be`. The mixed arm uses one A40, two A30s, and a CPU load generator. The homogeneous arm uses three A30s and its own CPU load generator. Both use a private L2Bridge and GPUDirect RDMA. The two-A40/two-A30 proposal and four-A30 replica reservation have no measured results. [Experimental record](../openr1-cern/README.md)

Run the commands below from the repository root. Use a new directory under `runs/` for each attempt.

## Redraw the published figure

No GPU, FABRIC credentials, datasets, or weights are required. This command renders the four archived CSVs using the published GPU cost proxy.

```bash
python3.12 -m venv .venv-figure6
source .venv-figure6/bin/activate
python -m pip install matplotlib==3.11.2
FAB=hexgen3/experiments/fabric-figure6-qwen/fabric
MPLBACKEND=Agg python "$FAB/report.py" --output runs/figure6-archived.png
```

The [archived comparison](../openr1-cern/figure6-suite-12-arrivals-3a30/README.md) records the placement, summaries and scope. The [protocol](../README.md) also links the earlier pilot, load sweep, and batching control.

## Prepare the replay inputs

For a quick local check, prepare the OpenR1-Math trace and schedule already checked into the repository.

```bash
python "$FAB/prepare-inputs.py" runs/openr1-preview/inputs --workloads openr1
```

For the four-workload figure, install the controller and tokenizer dependencies. Run preparation **before reserving GPUs**. It downloads the pinned dataset shards for WildGPT, OpenThoughts, and NuminaMath, recreates the token IDs and output budgets, and compares their SHA-256 values with the recorded inputs. OpenR1-Math uses the checked-in trace. All schedules have 36 arrivals over 180 seconds.

```bash
python -m pip install -r "$FAB/requirements.txt"
MIXED="$PWD/runs/figure6-mixed"
HOM="$PWD/runs/figure6-3a30"
python "$FAB/prepare-inputs.py" "$MIXED/inputs"
python "$FAB/prepare-inputs.py" "$HOM/inputs" --traces "$MIXED/inputs"
```

If Hugging Face restricts access to a dataset, accept its access terms on your account and set `HF_TOKEN` in your shell. `--shards DIRECTORY` accepts local `wildgpt.parquet`, `openthoughts.parquet`, and `numinamath.parquet` files from the exact revisions in the [workload manifests](../openr1-cern/figure6-suite/). `--traces DIRECTORY` accepts a previously prepared `workload/` tree. Both options enforce the archived hashes. A subset can run on the GPUs, while the final four-panel report needs all four workloads.

## Make a slice

Follow [FABRIC's FABlib setup](https://fabric-fablib.readthedocs.io/en/stable/) to obtain a project ID, a token JSON, bastion and slice SSH keys, `fabric_rc`, and the SSH configuration that uses the bastion. The paths below are examples. Use your own configuration and verify that it works before reserving a slice.

```bash
FABRIC_RC="$HOME/work/fabric_config/fabric_rc"
FABRIC_SSH_CONFIG="$HOME/work/fabric_config/ssh_config"
FABRIC_SLICE_KEY="$HOME/work/fabric_config/slice_key"
PROVISION=hexgen1/source/deploy/fabric/reproducibility/provision.py

# Offline validation. This does not contact FABRIC.
python "$PROVISION" provision --dry-run --plan "$FAB/mixed-cern.json" \
  --name figure6-mixed --out "$MIXED/provision"
```

The [CERN plan](mixed-cern.json) uses the recorded A40/A30/A30 hosts. The [GATECH plan](homogeneous-gatech.json) uses the recorded three A30 hosts. Check physical host availability in [FABRIC Resources](https://portal.fabric-testbed.net/). You can change the host and site fields in a copy of a plan. Use four distinct hosts at one site, with the specified GPU models, node names, Ubuntu 22.04 image, and `qwen-data` network. Preserve the private addresses because the measured launchers bind to them. Record and requalify a new placement.

Query current inventory for the pinned hosts before submitting a slice.

```bash
python "$FAB/controller.py" --run-dir "$MIXED" inventory \
  --plan "$FAB/mixed-cern.json" --fabric-rc "$FABRIC_RC"
```

Inspect host state and available GPU, core, RAM, and disk counts. A `null` count means the SDK did not report that counter. Inventory is a snapshot. FABRIC confirms placement at submission and the guest link check qualifies RDMA.

When you have a free placement, select one plan and provision it. The command submits a real slice. A six-hour lease is a starting point for fresh installs and all replays. Check the expected build and download time before choosing the lease duration.

```bash
RUN="$MIXED"
PLAN="$FAB/mixed-cern.json"
SLICE_NAME="figure6-mixed-$(date -u +%Y%m%dT%H%M%SZ)"
python "$PROVISION" provision --plan "$PLAN" --name "$SLICE_NAME" \
  --out "$RUN/provision" --lease-hours 6 --fabric-rc "$FABRIC_RC"
```

Set `RUN="$HOM"` and `PLAN="$FAB/homogeneous-gatech.json"` for the second slice. You can also create a matching slice in the FABRIC portal. If submit or SSH times out, inspect `provision-state.json` and your portal slices before retrying. The submitted slice can still exist.

## Stage, qualify, and replay

Set `SLICE_ID` to the ID recorded in `$RUN/provision/provision-state.json` or shown in the FABRIC portal. The controller reads the active slice, checks the placement and obtains each guest's management address and data NIC. The same sequence works for either plan.

```bash
python "$FAB/controller.py" --run-dir "$RUN" attach --slice-id "$SLICE_ID" \
  --plan "$PLAN" --fabric-rc "$FABRIC_RC" \
  --ssh-config "$FABRIC_SSH_CONFIG" --ssh-key "$FABRIC_SLICE_KEY"
python "$FAB/controller.py" --run-dir "$RUN" stage
python "$FAB/run.py" qualify --run-dir "$RUN"
python "$FAB/run.py" replay --run-dir "$RUN"
```

- **Stage** installs guest packages, connects the data plane, builds the pinned runtimes, and verifies the model configuration, weight index, and eight checkpoint shards by SHA-256 on every GPU. The mixed run builds HexGen-3 at `efa3ed99e4337e5443f5fe4ee8c2fb2c29076de7` with the committed Qwen shared-expert patch. Each GPU needs space for the full checkpoint and runtime. Rerun stage to resume incomplete checkpoint downloads. You can also pre-stage identical copies of the pinned checkpoint in `~/hexgen2-qwen/checkpoint` on all three GPUs. Check `stage-<role>.log` for the failed step.
- **Qualify** probes all six directed GPU links and checks NCCL GPUDirect evidence. On the mixed slice, HexGen-2 also compares the transferred-cache decode against a colocated BF16 reference before the HTTP tests. Every measured backend must match the [25 frozen reply tokens](smoke-tokens.json) before replay. The reference was recovered from both recorded HexGen-1 smoke runs, which matched fixed HexGen-2.
- **Replay** uses the recorded HexGen-2/3 arm order per workload, then runs mixed HexGen-1. The homogeneous slice runs HexGen-1 only. Each arm gets fresh workers and a smoke replay. The CPU node runs the timed replay independently of the SSH connection. The controller collects raw captures and per-rank logs under `captures/`. A completed benchmark can include timed-out requests. An incomplete capture stops the workflow.

Keep one controller per slice. The scripts expect fresh, dedicated guests and reuse the measured port numbers. Archived HexGen-2/3 runs sometimes kept an already warmed runtime between adjacent workloads. The new runner starts fresh workers for each arm. Preserve `placement.json`, `staged.json`, `qualified.json`, `commands.log`, and the capture archives for results you intend to compare.

Use the controller for SSH diagnostics.

```bash
python "$FAB/controller.py" --run-dir "$RUN" ssh decode-1 'nvidia-smi; rdma link'
```

If the link check reports no GPUDirect evidence, inspect the NCCL log, NIC and RoCE GID mapping. The launchers expect `mlx5_0:1` at IPv4 RoCE v2 GID index 3. A TCP fallback or a different GID is a different configuration. Update and qualify the launchers before reporting results from a different configuration. Do not bypass a failed token-parity check.

## Analyze fresh results

Analyze the captures after both replays finish.

```bash
MPLBACKEND=Agg python "$FAB/report.py" --mixed-run "$MIXED" --homogeneous-run "$HOM" \
  --output runs/figure6-new.png
```

The report verifies the schedules, traces and paired request identities, joins the four arms and writes the figure plus `figure6-new-tables/`. It uses the archived rent proxy of USD 1.27/hr and USD 0.96/hr unless you supply `--costs` with the same JSON schema. Throughput counts successful completions within 180 seconds. P99 uses successful requests including the drain, so report failures and sample count alongside it. Requests per dollar scale by the inverse hourly rate. P99 cost scales by the hourly rate. Both rows are relative to the fixed HexGen-2 arm.

When collection is complete, close the slices you submitted in the FABRIC portal and confirm that their reservations are closed. Keep credentials, private placement receipts, checkpoint weights, and raw logs outside Git.
