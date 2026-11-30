# OpenR1-Math Figure 6 rerun with fixed HexGen-2

![Updated Figure 6-style OpenR1-Math panel](openr1-figure6-fixed-hexgen2.png)

The Figure 6 operating point used the original nominal offered rate of 0.01242418 requests/s, or 0.85× the original HexGen-2 pilot rate. Seeds 61, 305 and 997 replayed the same frozen request IDs, Qwen tokens, generation lengths, and arrival offsets in both systems. Each arm had a 480-second measurement window. HexGen-2 ran first in seeds 61 and 997. HexGen-3 ran first in seed 305.

| System | Completed in window | Successful including drain | Completions/min | Pooled P99 (s) |
| --- | ---: | ---: | ---: | ---: |
| HexGen-2 (fixed) | 27/27 | 27/27 | 1.125 | 18.19 |
| HexGen-3 | 27/27 | 27/27 | 1.125 | 35.63 |

P99 is nearest-rank HTTP submission to final response over successful requests, including the drain. Each arm had at most 27 successful samples. Throughput counts only in-window completions over 24 measurement minutes per system. The GPU cost per hour is shared, so the chart divides each method's throughput and P99 by the corresponding fixed HexGen-2 value. The measured throughput describes this arrival rate.

The BF16 checkpoint was Qwen1.5-MoE-A2.7B-Chat at `ec052fda178e241c7c443468d2fa1db6618996be`. Both arms ran in the same FABRIC slice on cern-w1 (A40), cern-w3 and cern-w6 (A30), and the CPU load generator on cern-w5. The fixed HexGen-2 ranks logged selected-expert decode and NCCL GPUDirect. HexGen-3 used the previously qualified release and shared-expert patch, with its original StepMesh, Mooncake, and NCCL GPU transport checks. The configured decode caps were two for HexGen-2 and 16 for HexGen-3.

Of 27 requests that succeeded on both systems, 27 matched on the first token and 4 matched for the whole sequence. The verification record includes each runtime's smoke-test matches, build versions, placement, and capture hashes.

[Paired results](paired-results.csv) · [Pooled results](rate-summary.csv) · [Verification](verification.json) · [Recorded commands](commands.log)
