# Measured Figure 6 panels on CERN FABRIC

| Dataset | Offered per arm | Offered req/s | H2 in window | H3 in window | H2 after drain | H3 after drain | H2 failures | H3 failures | H2 P99 (s) | H3 P99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WildGPT | 27 | 0.0124296 | 18 | 26 | 27 | 27 | 0 | 0 | 289.43 | 34.59 |
| OpenThoughts | 27 | 0.01221233 | 17 | 24 | 27 | 27 | 0 | 0 | 423.88 | 35.41 |
| OpenR1-Math | 27 | 0.01242418 | 18 | 27 | 27 | 27 | 0 | 0 | 339.78 | 34.82 |
| NuminaMath | 27 | 0.01236252 | 19 | 26 | 27 | 27 | 0 | 0 | 290.01 | 33.34 |

Each arm used three 480-second windows at 0.85× the workload's HexGen-2 pilot rate. P99 uses the nearest rank of successful end-to-end requests pooled across the three seeds, including completions during drain. Every offered request counted in the outcome totals. The upper panels use the completions inside the measurement windows. The shared per-hour GPU cost makes the throughput ratio equal to the requests-per-dollar ratio. The figure uses measured rates and seconds.

WildGPT, OpenThoughts, and NuminaMath ran on `hexgen-figure6-suite-20261124-065721` with the same GPU and CPU hosts as the original [OpenR1-Math benchmark](../results/README.md). The prefill A40 was `cern-w1`, the two A30s were `cern-w3` and `cern-w6`, and the CPU load generator was `cern-w5`. Each workload kept the original role placement and batching settings. Both runtimes used the same BF16 `Qwen/Qwen1.5-MoE-A2.7B-Chat` checkpoint at `ec052fda178e241c7c443468d2fa1db6618996be`.

The paired checks verified trace and arrival hashes, identical request IDs and token budgets, and the planned execution order. Warmups verified first-token agreement and response lengths. Full token agreement in concurrent warmups and measured requests is recorded separately. The [WildGPT smoke follow-up](wildgpt/serial-smoke-parity.json) records the checks after a concurrent warmup diverged at two token positions. Runtime logs verify GPUDirect NCCL, Mooncake on `mlx5_0`, and StepMesh RDMA. The original OpenR1-Math panel is drawn from its original-batching run.

[Figure](figure6-fabric.png) · [Protocol](README.md) · [WildGPT](wildgpt/paired-results.csv) · [OpenThoughts](openthoughts/paired-results.csv) · [NuminaMath](numinamath/paired-results.csv)
