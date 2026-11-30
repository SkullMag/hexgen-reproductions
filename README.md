# HexGen reproductions

This repository collects the code, protocols, and results for reproducing the HexGen papers.

## Reproduce a result

| Goal | Start here |
| --- | --- |
| Regenerate the final Figure 6 from the committed data | [CPU-only figure command](hexgen3/experiments/fabric-figure6-qwen/fabric/README.md#redraw-the-published-figure) |
| Repeat the mixed and three-A30 measurements on FABRIC | [Prepare inputs, provision, qualify, replay, and analyze](hexgen3/experiments/fabric-figure6-qwen/fabric/README.md) |
| Work on the code or review a benchmark change | [Repository guide for agents and contributors](AGENTS.md) |
| Revisit the earlier HexGen and HexGen-2 experiments | [HexGen FABRIC guide](hexgen1/source/deploy/fabric/reproducibility/README.txt) · [HexGen-2 UTAH and CERN records](hexgen2/README.md) |

## HexGen-3 Figure 6 on FABRIC

We reproduced HexGen-3 Figure 6 on a smaller FABRIC GPU pool with pinned BF16 Qwen1.5-MoE-A2.7B-Chat, a different checkpoint from the paper. Each workload replayed the same 36 frozen requests and arrival times across deployments at 12 arrivals/min over 180 s. The CERN arms used one A40 and two A30s, and the homogeneous HexGen-1 run used three A30s at GATECH. Both sites used GPUDirect RDMA and a separate CPU load generator. [Paper Figure 6][paper]

We added Qwen MoE support to HexGen-1 and HexGen-2, removed repeated CPU–GPU synchronization from HexGen-2’s single-token decode path, and patched HexGen-3’s shared-expert weight loading.

HexGen-3 served **27–44% more requests per dollar** and reduced **P99 latency cost by 47–75%** versus fixed HexGen-2. Three-A30 HexGen-1 led requests per dollar on OpenThoughts and OpenR1-Math at the lower estimated GPU rate.

![Figure 6-style requests per dollar and P99 latency cost for four workloads and four FABRIC deployments][final-figure]

*Both metrics are relative to fixed HexGen-2 (1.00×) and use estimated GPU rental rates. Throughput counts completions within 180 s. P99 includes successful requests completed during drain.*

[Replay protocol and configuration][protocol] · [Four-workload results][cern-results] · [Three-A30 run and final comparison][final-results]

<details>
<summary>Request-path sequence diagrams</summary>

The diagrams show which payloads cross the network and which exchanges repeat during decode. See the [rendering source][diagram-source].

![HexGen-1 sequence showing the two forward activation hops and sampled token IDs returning through the pipeline][hexgen1-diagram]

![HexGen-2 sequence showing the KV shards sent by prefill and the links between decoder stages][hexgen2-diagram]

![HexGen-3 admission sequence showing router fan-out, buffer reservation, and the KV handoff][hexgen3-admission-diagram]

![HexGen-3 decode sequence showing per-layer StepMesh activation transfers and FFN collectives][hexgen3-decode-diagram]

</details>

## Repository layout

| Directory | Contents |
| --- | --- |
| [hexgen1](hexgen1/) | HexGen source and FABRIC reproduction tools |
| [hexgen2](hexgen2/) | HexGen‑2 source, the October UTAH comparison, and the November CERN GPUDirect pilot |
| [hexgen3](hexgen3/) | Figure 6 reproduction protocols, launchers, and FABRIC results |

Each version keeps a pinned source snapshot in `source/` and cross-system benchmarks live under the newer system’s `experiments/` directory. The published forks retain their original history, pull requests, and release assets. The version READMEs record the exact import commits.

Store code, protocols, small result files, and figures in Git. Keep model weights, GPU environment binaries, credentials, raw infrastructure inventories, and large telemetry archives outside this repository.

[paper]: https://openreview.net/pdf?id=fVG57FKBNp
[protocol]: hexgen3/experiments/fabric-figure6-qwen/openr1-cern/README.md
[cern-results]: hexgen3/experiments/fabric-figure6-qwen/openr1-cern/figure6-suite-12-arrivals/README.md
[final-results]: hexgen3/experiments/fabric-figure6-qwen/openr1-cern/figure6-suite-12-arrivals-3a30/README.md
[final-figure]: hexgen3/experiments/fabric-figure6-qwen/openr1-cern/figure6-suite-12-arrivals-3a30/figure6-12-arrivals-with-3a30.png
[diagram-source]: hexgen3/experiments/fabric-figure6-qwen/openr1-cern/figure6-suite-12-arrivals-3a30/draw-sequence-diagrams.py
[hexgen1-diagram]: hexgen3/experiments/fabric-figure6-qwen/openr1-cern/figure6-suite-12-arrivals-3a30/sequence-diagrams/hexgen1.png
[hexgen2-diagram]: hexgen3/experiments/fabric-figure6-qwen/openr1-cern/figure6-suite-12-arrivals-3a30/sequence-diagrams/hexgen2.png
[hexgen3-admission-diagram]: hexgen3/experiments/fabric-figure6-qwen/openr1-cern/figure6-suite-12-arrivals-3a30/sequence-diagrams/hexgen3-admission.png
[hexgen3-decode-diagram]: hexgen3/experiments/fabric-figure6-qwen/openr1-cern/figure6-suite-12-arrivals-3a30/sequence-diagrams/hexgen3-decode.png
