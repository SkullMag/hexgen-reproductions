# HexGen-2 Qwen decode dispatch A/B

Two OpenR1-Math replay pairs compared Transformers eager expert dispatch and selected-expert dispatch in HexGen-2. The code was `1b2fb283c4d3b528b52d73835c7d0cb545ecf9f1`. The reference arm set `OPENR1_REFERENCE_QWEN_MOE=1`. Each arm ran on the same BF16 Qwen1.5-MoE-A2.7B-Chat checkpoint at revision `ec052fda178e241c7c443468d2fa1db6618996be` with verified manifest identity `5d322584d22c982c73a014afebfbc41072351fa35c837ecae667ae95310931f1`.

| Role | CERN host | Device | Layers |
| --- | --- | --- | --- |
| Prefill | cern-w1 | A40 | 0–23 |
| Decode rank 1 | cern-w3 | A30 | 0–11 |
| Decode rank 2 | cern-w6 | A30 | 12–23 |
| Load generator | cern-w5 | CPU | — |

FABRIC slice `hexgen2-qwen-decode-20261126-223620` used an L2 data network with GPUDirect RDMA. NCCL 2.26.5 startup logs contained GDRDMA links from every GPU role in each arm. Both decode A30s passed bit-exact BF16 block checks at batch sizes one, two, and four.

```bash
bash run-qwen-decode-ab.sh "$gpu_ssh" "$cpu_ssh" captures-qwen-decode
```

Seed 997 ran reference first. Seed 305 ran the patch first. The arms matched input hashes, arrival hashes, and scheduled offsets within each pair. Each run warmed up on the same three smoke requests, timed the same isolated 256-token request, and then replayed the original 0.85× arrivals over a 480-second window. The configured batch cap was two and all measured batches contained one request.

| Seed | Dispatch | Isolated decode (s) | Median replay decode (s) | End-to-end P99 (s) | Finished within 480 s |
| --- | --- | ---: | ---: | ---: | ---: |
| 997 | Reference | 67.88 | 68.18 | 329.02 | 7/12 |
| 997 | Routed | 10.14 | 9.91 | 16.89 | 12/12 |
| 305 | Reference | 69.02 | 66.87 | 140.47 | 7/8 |
| 305 | Routed | 10.20 | 9.87 | 10.75 | 8/8 |

Every request finished successfully. The pairs matched all 20 replay sequences and each isolated 256-token sequence exactly. Every arm also matched all 25 previously qualified smoke tokens. Decode timing is from the native worker and includes cache restore. P99 covers successful submissions through the final response, including the drain. It is the sample maximum for each of these small replays.

[Runner](../../run-qwen-decode-ab.sh) · [Machine-readable verification, placement, and capture hashes](verification.json)

[Recorded launch and replay commands](commands.log)

The existing CPU-only sharded prefill fixture passed locally on macOS. Its BF16 logit comparison failed identically with the original and patched source on the CERN worker's Linux CPU. CUDA block parity and the pinned-checkpoint serving checks passed.
