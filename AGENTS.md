# Working in HexGen reproductions

## Start here

- Read the root [README](README.md) for the supported experiments and entry points.
- For the three-engine request-rate, prompt-length and output-length experiments, follow the [FP16 runbook](hexgen3/experiments/final-campaign/README.md). Use the campaign CLI from the repository root. The older BF16 suite has different inputs, hardware and scoring.
- Use the [FABRIC guide](hexgen3/experiments/fabric-figure6-qwen/fabric/README.md) to stage a BF16 run and plot your own captures.
- `hexgen1/source/` is the pinned HexGen snapshot and contains the FABRIC provisioner and ECDF tools. Its Qwen GPipe adapter is `hexgen1/source/hexgen/qwen/replay_worker.py`.
- `hexgen2/source/hexgen2/` contains the Qwen stage, KV transport, request client and launcher. The offline native 13B CERN pilot lives under `hexgen2/experiments/cern-gpudirect-20261109/`.
- HexGen-3 runs from the pinned upstream checkout. The release patch and per-role launchers live under `hexgen3/experiments/fabric-figure6-qwen/openr1-cern/`. The adjacent `fabric/` directory coordinates provisioning, staging, qualification, replay, and figure regeneration.

## Reproduce the three-engine FP16 campaign

Use Python 3.12, Git, OpenSSH and zstd. Begin on a clean branch with a separate output directory. These checks contact no FABRIC endpoints.

```bash
EXP=hexgen3/experiments/final-campaign
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r "$EXP/requirements.txt"
python "$EXP/test_reproduction.py"
STAMP=$(date -u +%Y%m%d%H%M%S)
RUN="$PWD/runs/fp16-$STAMP"
python "$EXP/reproduce.py" prepare "$RUN" --profile ncsa-gt --name "hexgen-final-$STAMP"
python "$EXP/reproduce.py" check "$RUN"
```

1. Select `ncsa-gt` or `fiu-mixed` at preparation. Use the documented host override only at the same sites. Keep one owner per slice. Never edit a prepared plan, queue, schedule, qualification receipt or an archived result.
2. Run `python "$EXP/verify_h3.py"` to check the upstream revision and patches. Inspect `python "$EXP/reproduce.py" inventory "$RUN" --hours 12` before requesting resources. These commands use public endpoints. Keep FABRIC credentials on the workstation.
3. For an authorized live experiment, use the runbook's `submit`, `inspect`, `start`, `status`, `approve` and `sync --watch` sequence. Inspect the named allocation, all three FP16 pilots, memory headroom, NCCL and StepMesh evidence before approving timed work. Never substitute the original H3 router. Preserve failures with their commands, logs and attempt IDs.
4. Run `python "$EXP/reproduce.py" verify "$RUN"` on the durable workstation copy. Expect 39 verified runs, 3,324 terminal outcomes, three factor plots with counts, a ledger and a final guest handoff. Use `request_trace.py` to audit a slow request. Report failed and missing cells separately. If verification fails, retain both copies and diagnose before release.
5. For an authorized release, run `python "$EXP/reproduce.py" release "$RUN"` and confirm closure with `inspect`. Hand off the run path, revision, profile, slice state, verified count and next command. Never commit the private run directory.

## Validate the earlier Figure 6 suite

From the repository root, start with the committed inputs. These commands need no FABRIC access.

```bash
FAB=hexgen3/experiments/fabric-figure6-qwen/fabric
python "$FAB/prepare-inputs.py" runs/agent-openr1-check/inputs --workloads openr1
python hexgen1/source/deploy/fabric/reproducibility/provision.py provision \
  --dry-run --plan "$FAB/mixed-cern.json" --name figure6-check --out runs/unused
python "$FAB/report.py" --help
```

For a plot, supply both fresh run directories as described in the guide. The plot requires Matplotlib. Use a new output path when repeating a check. Run the focused CPU tests in an environment with PyTorch 2.5.1, Transformers 4.51.3, aiohttp 3.11.18, and psutil 6.1.0.

```bash
PYTHONPATH=hexgen2/source python -m unittest discover -s hexgen2/source/tests -p test_comparison_client.py
PYTHONPATH=hexgen2/source python -m unittest discover -s hexgen2/source/tests -p test_qwen_stage.py
PYTHONPATH=hexgen2/source python -m unittest discover -s hexgen2/source/tests -p test_transport.py
```

## Keep experiment outputs out of Git

Commit code, reproducibility instructions, public model and dataset pins, test fixtures and input specifications. Generate request traces with `prepare`. Keep all results, timing records, outputs, charts, reservations, qualification receipts and exported data in ignored directories. Tests must run from a clean clone without historical captures.

## Preserve experimental evidence

- Treat archived schedules, input hashes, raw manifests, checksums, and measured CSVs as evidence. Put a new run in `runs/<name>/` and link it by source and checkpoint revision. Avoid rewriting archived results to reflect a new run.
- When comparing engines, hold the input IDs, output budgets, arrival offsets, and GPU pool fixed. Retain arm order, timeout counts, placement, runtime versions and transport logs. The three-A30 comparison changes both the site and GPU mix.
- Distinguish offline tests, token qualification, RDMA qualification, and timed measurement. Report the scoped result that passed. Separate the four-workload pilot from proposed allocations and paper-matching claims.
- Keep tokens, SSH keys, configuration with secrets, model weights, private IP inventories, and large telemetry archives out of commits. Prepared runtime and result artifacts belong under `runs/` or `artifacts/`.
- Read-only diagnostics and dry runs are the starting point. Submit or close a FABRIC slice only when the user's task authorizes that action, and only operate on the named experiment slice.
- Keep imported source revisions and recorded configuration intact. Implement workflow changes in the experiment scripts where possible.
