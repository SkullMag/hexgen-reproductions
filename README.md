# HexGen reproductions on FABRIC

Run HexGen-1, corrected HexGen-2 and fixed streaming HexGen-3 on the same GPU allocation. The [FP16 runbook](hexgen3/experiments/final-campaign/README.md) covers provisioning, qualification, replay, analysis and release.

## Prepare a comparison locally

Use Python 3.12, Git, OpenSSH and zstd. Run from the repository root. These commands generate and check inputs without requesting FABRIC resources.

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

Choose `ncsa-gt` for two T4s and two A30s across NCSA and Georgia Tech, or `fiu-mixed` for three T4s and a Quadro RTX 6000 at FIU. Each profile uses a dedicated CPU load generator. The experiment varies request rate, input length and output length one at a time. The shared baseline gives 13 distinct cases per engine and 39 replays per placement.

Follow the [live experiment instructions](hexgen3/experiments/final-campaign/README.md#run-on-fabric) to run the prepared comparison. Verification builds three latency plots from your captures. Use the [request inspection example](hexgen3/experiments/final-campaign/README.md#verify-and-investigate-a-request) to examine a slow request.

## Code and protocols

| Component | Entry point |
| --- | --- |
| HexGen-1 | [Qwen pipeline worker](hexgen1/source/hexgen/qwen/replay_worker.py) and [FABRIC tools](hexgen1/source/deploy/fabric/reproducibility/README.txt) |
| HexGen-2 | [Qwen stages, KV transport and replay client](hexgen2/source/hexgen2/) |
| HexGen-3 | [Pinned upstream runtime](hexgen3/README.md), [role launchers](hexgen3/experiments/fabric-figure6-qwen/fabric/four-gpu/) and [streaming fix](hexgen3/experiments/final-campaign/engine/h3-stream-prefill-lifetime.patch) |
| BF16 cost comparison | [Scaled Figure 6 protocol](hexgen3/experiments/fabric-figure6-qwen/fabric/README.md) |
| Coding agents and contributors | [AGENTS.md](AGENTS.md) |

Keep code, input fixtures, reproducibility instructions and protocol settings in Git. Store generated requests, client outcomes, traces, reports and plots in ignored `runs/` or `artifacts/` directories. Keep credentials and private keys outside the checkout.
