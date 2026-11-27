# OpenR1-Math higher-load sweep with fixed HexGen-2

![Higher-load OpenR1-Math sweep](openr1-higher-loads.png)

The original Figure 6 operating point was chosen using the pre-fix HexGen-2 pilot. This experiment tests higher arrival rates using four seed 61 replays. Each arm has a 180-second measurement window, a 180-second request deadline from submission, and up to 190 seconds to drain after its window. Both systems replay the same frozen arrivals and token budgets within each pair. The arm order alternates across rates.

| Nominal arrivals/s | Offered per arm | In-window completions (H2 / H3) | Failures (H2 / H3) | P99 of successes in seconds (H2 / H3) |
| ---: | ---: | ---: | ---: | ---: |
| 0.05847 | 12 | 12 / 12 | 0 / 0 | 19.80 / 33.71 |
| 0.11693 | 23 | 21 / 22 | 0 / 0 | 43.53 / 34.89 |
| 0.17540 | 36 | 22 / 28 | 0 / 0 | 107.67 / 34.20 |
| 0.35080 | 67 | 23 / 44 | 33 / 0 | 172.04 / 87.35 |

All 33 failures were HexGen-2 request timeouts at the highest rate. Each occurred after the measurement window. P99 uses successful requests including the drain. The chart's x-axis uses actual scheduled arrivals per minute. Each plotted rate represents one paired replay.

Both systems used the pinned BF16 Qwen1.5-MoE-A2.7B-Chat checkpoint on cern-w1 (A40), cern-w3 and cern-w6 (A30), with the CPU load generator on cern-w5. The fixed HexGen-2 decode ranks logged the selected-expert path. HexGen-3 used the prior shared-expert patch and the original concurrency cap. The verification record contains the runtime versions, NCCL GPUDirect, Mooncake and StepMesh transport checks, and parity counts.

[Per-pair results](paired-results.csv) · [Schedules](schedules/plan.json) · [Recorded commands](commands.log) · [Verification](verification.json)

## Figure 6 panel at 12 arrivals/min

At 12 scheduled arrivals/min, HexGen-3 finished 28 requests in the window and fixed HexGen-2 finished 22. Both finished all 36 requests after the drain. P99 was 34.20 seconds for HexGen-3 and 107.67 seconds for fixed HexGen-2. The shared hourly cost cancels in the ratios, giving HexGen-3 **27.3% higher throughput per dollar** and **68.2% lower P99 latency cost**.

The OpenR1-Math panel in Figure 6 shows about **26% higher throughput per dollar** for HexGen-3. Its **16%** latency label measures HexGen-2's penalty relative to HexGen-3, which converts to about **13.8% lower latency cost** for HexGen-3 relative to HexGen-2. The paper uses Qwen3-30B-A3B on its H100/H20 cluster. [Jiang et al., ICML 2026, Figure 6](https://proceedings.mlr.press/v306/jiang26z.html)

[Figure 6-style panel for the 12-arrivals/min replay](openr1-figure6-12-arrivals-per-minute.png)

```bash
python3 plot-openr1-figure6.py results/higher-load-fixed-hexgen2/rate-summary.csv \
  results/higher-load-fixed-hexgen2/openr1-figure6-12-arrivals-per-minute.png --load-multiplier 12
```
