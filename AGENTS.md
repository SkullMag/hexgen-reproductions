# Working in HexGen reproductions

## Start here

- Read the root [README](README.md) for the experiments and which comparisons were actually measured.
- Use the [FABRIC guide](hexgen3/experiments/fabric-figure6-qwen/fabric/README.md) to redraw Figure 6 locally or stage a fresh run. The [experiment record](hexgen3/experiments/fabric-figure6-qwen/openr1-cern/README.md) explains the measured configuration and earlier controls.
- `hexgen1/source/` is the pinned HexGen snapshot and contains the FABRIC provisioner and ECDF tools. Its Qwen GPipe adapter is `hexgen1/source/hexgen/qwen/replay_worker.py`.
- `hexgen2/source/hexgen2/` contains the Qwen stage, KV transport, request client and launcher. The offline native 13B CERN pilot lives under `hexgen2/experiments/cern-gpudirect-20261109/`.
- HexGen-3 runs from the pinned upstream checkout. The release patch and per-role launchers live under `hexgen3/experiments/fabric-figure6-qwen/openr1-cern/`. The adjacent `fabric/` directory coordinates provisioning, staging, qualification, replay, and figure regeneration.

## Validate changes

From the repository root, start with the committed inputs. These commands need no FABRIC access.

```bash
FAB=hexgen3/experiments/fabric-figure6-qwen/fabric
python "$FAB/prepare-inputs.py" runs/agent-openr1-check/inputs --workloads openr1
python hexgen1/source/deploy/fabric/reproducibility/provision.py provision \
  --dry-run --plan "$FAB/mixed-cern.json" --name figure6-check --out runs/unused
MPLBACKEND=Agg python "$FAB/report.py" --output runs/agent-figure6.png
```

The plot requires Matplotlib. Use a new output path when repeating a check. Run the focused CPU tests in an environment with PyTorch 2.5.1, Transformers 4.51.3, aiohttp 3.11.18, and psutil 6.1.0.

```bash
PYTHONPATH=hexgen2/source python -m unittest discover -s hexgen2/source/tests -p test_comparison_client.py
PYTHONPATH=hexgen2/source python -m unittest discover -s hexgen2/source/tests -p test_qwen_stage.py
PYTHONPATH=hexgen2/source python -m unittest discover -s hexgen2/source/tests -p test_transport.py
```

## Preserve experimental evidence

- Treat archived schedules, input hashes, raw manifests, checksums, and measured CSVs as evidence. Put a new run in `runs/<name>/` and link it by source and checkpoint revision. Avoid rewriting archived results to reflect a new run.
- When comparing engines, hold the input IDs, output budgets, arrival offsets, and GPU pool fixed. Retain arm order, timeout counts, placement, runtime versions and transport logs. The three-A30 comparison changes both the site and GPU mix.
- Distinguish offline tests, token qualification, RDMA qualification, and timed measurement. Report the scoped result that passed. Separate the published four-workload pilot from any proposed allocation or paper-matching claim.
- Keep tokens, SSH keys, configuration with secrets, model weights, private IP inventories, and large telemetry archives out of commits. Prepared runtime and result artifacts belong under `runs/` or `artifacts/`.
- Read-only diagnostics and dry runs are the starting point. Submit or close a FABRIC slice only when the user's task authorizes that action, and only operate on the named experiment slice.
- Keep imported source revisions and recorded configuration intact. Implement workflow changes in the experiment scripts where possible.
