# HexGen-1 extension at 12 arrivals/min

![Four workload panels with all three methods](figure6-12-arrivals-with-hexgen1.png)

HexGen-1 served the pinned BF16 Qwen1.5-MoE-A2.7B-Chat checkpoint through the native HexGen pipeline, with prefill and decode sharing the same three stages. The stages owned layers 0–7, 8–15, and 16–23 on `cern-w1` (A40), `cern-w3` (A30), and `cern-w6` (A30). The CPU load generator ran on `cern-w5`. All three ranks used GPUDirect RDMA. Before each measured replay, the worker passed all 25 frozen smoke tokens from fixed HexGen-2.

The HexGen-1 runs used a new reservation on the same physical CERN hosts as the archived HexGen-2 and HexGen-3 runs. All three arms used identical frozen prompts, fixed output token budgets, and the same 36 arrivals over 180 seconds per workload. Throughput counts in-window completions. P99 covers successful requests through the drain. The equal hourly GPU rate cancels in the relative cost metrics. The HexGen-1 bars represent our local Qwen adapter.

| Workload | In-window requests (H1 / H2 / H3) | P99 seconds (H1 / H2 / H3) | Failures (H1 / H2 / H3) |
| --- | ---: | ---: | ---: |
| WildGPT | 20 / 20 / 28 | 122.23 / 126.53 / 43.25 | 0 / 0 / 0 |
| OpenThoughts | 16 / 17 / 22 | 174.94 / 175.10 / 93.12 | 3 / 3 / 0 |
| OpenR1-Math | 22 / 22 / 28 | 108.40 / 107.67 / 34.20 | 0 / 0 / 0 |
| NuminaMath | 18 / 18 / 26 | 176.13 / 175.04 / 44.27 | 1 / 1 / 0 |

[Protocol](../README.md#hexgen-1-at-12-arrivalsmin) · [Commands](commands.log) · [Verification](verification.json)
