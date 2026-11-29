# Figure 6 at 12 arrivals/min on CERN FABRIC

![Four-dataset Figure 6 at 12 arrivals/min](figure6-12-arrivals-per-minute.png)

WildGPT, OpenThoughts, and NuminaMath replayed the exact [36-arrival OpenR1-Math schedule](../results/higher-load-fixed-hexgen2/schedules/openr1-r1200-s061.json) in a 180-second window. Each dataset used its frozen seed 61 request trace, with identical tokenized prompts, token budgets, and arrival times across systems. The arm order alternated between workload pairs. The OpenR1-Math panel uses the corresponding [measured replay](../results/higher-load-fixed-hexgen2/README.md) from commit `335109e`. Each point represents one paired replay, with a 180-second request deadline measured from submission and a 190-second drain allowance.

| Workload | In-window completions (H2 / H3) | Total successes (H2 / H3) | Failures (H2 / H3) | P99 latency in seconds (H2 / H3) |
| --- | ---: | ---: | ---: | ---: |
| WildGPT | 20 / 28 | 36 / 36 | 0 / 0 | 126.53 / 43.25 |
| OpenThoughts | 17 / 22 | 33 / 36 | 3 / 0 | 175.10 / 93.12 |
| OpenR1-Math | 22 / 28 | 36 / 36 | 0 / 0 | 107.67 / 34.20 |
| NuminaMath | 18 / 26 | 35 / 36 | 1 / 0 | 175.04 / 44.27 |

| Workload | HexGen-3 requests per dollar | HexGen-3 P99 latency cost |
| --- | ---: | ---: |
| WildGPT | 1.40× | 0.34× |
| OpenThoughts | 1.29× | 0.53× |
| OpenR1-Math | 1.27× | 0.32× |
| NuminaMath | 1.44× | 0.25× |

Fixed HexGen-2 is 1.00× in each panel. The hourly GPU cost is shared across systems, so requests-per-dollar and P99 latency-cost ratios are the corresponding measured completion-rate and latency ratios. P99 includes successful requests finished during the drain. With up to 36 successful samples per arm, P99 is the largest observed successful latency.

Both systems used pinned BF16 Qwen1.5-MoE-A2.7B-Chat on cern-w1 (A40), cern-w3 and cern-w6 (A30), with cern-w5 as the CPU load generator. The [verification record](verification.json) includes placement, source and capture hashes, workload token parity, fixed HexGen-2 dispatch, runtime versions, and GPUDirect, Mooncake and StepMesh checks. [Replay plan](schedules/plan.json) · [Recorded commands](commands.log)

From the parent experiment directory, render the four panels with the following command.

```bash
python3 plot-figure6.py figure6-suite-12-arrivals/wildgpt/rate-summary.csv \
  figure6-suite-12-arrivals/openthoughts/rate-summary.csv results/higher-load-fixed-hexgen2/rate-summary.csv \
  figure6-suite-12-arrivals/numinamath/rate-summary.csv figure6-suite-12-arrivals/figure6-12-arrivals-per-minute.png \
  --relative-to-fixed-baseline --load-multiplier 12
```
