# Figure 6 rerun with fixed HexGen-2

![Four-dataset Figure 6 on CERN FABRIC](figure6-fixed-hexgen2.png)

WildGPT, OpenThoughts, and NuminaMath reran the original frozen seed 61, 305, and 997 schedules with the corrected HexGen-2 decode path. The figure includes the measured [corrected OpenR1-Math primary replay](../results/fixed-hexgen2/README.md) from commit `e82c23a`. Each dataset uses three 480-second windows at 0.85× its original HexGen-2 pilot rate, with identical arrivals and token budgets across arms and alternating arm order.

| Workload | In-window completions (H2 / H3) | Total successes (H2 / H3) | P99 latency in seconds (H2 / H3) |
| --- | ---: | ---: | ---: |
| WildGPT | 27 / 26 | 27 / 27 | 20.28 / 34.17 |
| OpenThoughts | 26 / 24 | 27 / 27 | 20.36 / 34.70 |
| OpenR1-Math | 27 / 27 | 27 / 27 | 18.19 / 35.63 |
| NuminaMath | 27 / 26 | 27 / 27 | 15.99 / 32.98 |

| Workload | HexGen-3 requests per dollar | HexGen-3 P99 latency cost |
| --- | ---: | ---: |
| WildGPT | 0.96× | 1.68× |
| OpenThoughts | 0.92× | 1.70× |
| OpenR1-Math | 1.00× | 1.96× |
| NuminaMath | 0.96× | 2.06× |

The costs are relative to fixed HexGen-2 at 1.00× in each panel. Within each workload the same hourly GPU cost applied to both arms. P99 uses the pooled end-to-end times from successful requests, including the drain. With 27 successful samples it is the slowest observed response. These operating points use the original frozen loads. The [OpenR1-Math higher-load sweep](../results/higher-load-fixed-hexgen2/README.md) covers the change in behavior as arrivals increase.

Both systems used pinned BF16 Qwen1.5-MoE-A2.7B-Chat on cern-w1 (A40), cern-w3 and cern-w6 (A30), with cern-w5 as the CPU load generator. The [verification record](verification.json) includes workload parity, rank-level selected-expert dispatch, GPUDirect, Mooncake and StepMesh checks, and runtime and capture hashes. [Recorded commands](commands.log)

From the parent experiment directory, render the four panels with the following command.

```bash
python3 plot-figure6.py figure6-suite-fixed/wildgpt/rate-summary.csv \
  figure6-suite-fixed/openthoughts/rate-summary.csv results/fixed-hexgen2/rate-summary.csv \
  figure6-suite-fixed/numinamath/rate-summary.csv figure6-suite-fixed/figure6-fixed-hexgen2.png \
  --relative-to-fixed-baseline
```
