# Three-A30 HexGen-1 pilot at 12 arrivals/min

![Four-workload cost-normalized comparison](figure6-12-arrivals-with-3a30.png)

HexGen-1 ran the pinned BF16 Qwen1.5-MoE-A2.7B-Chat checkpoint as one three-stage GPipe pipeline. Layers 0–7, 8–15, and 16–23 ran on `gatech-w1`, `gatech-w2`, and `gatech-w5`, with one A30 per host. The separate CPU load generator ran on `gatech-w3`. NCCL confirmed GPUDirect RDMA on all three ranks. Each workload began with 25 frozen tokens matching fixed HexGen-2.

All arms used the same frozen inputs and 36 scheduled arrivals over 180 seconds per workload. The replay verifies matching request IDs, token lengths, and arrival offsets against the archived CERN runs. The top row counts completions within 180 seconds. The bottom row uses P99 over successful requests, including those completed during draining. The cost proxy is $0.96/hr for three A30s and $1.27/hr for the archived one-A40 plus two-A30 deployment. Both metrics are relative to fixed HexGen-2.

| Workload | Completions in window | Total completed | P99 (s) | Timeouts | Requests/$ vs fixed H2 | P99 cost vs fixed H2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WildGPT | 20 | 36/36 | 125.23 | 0 | 1.32× | 0.75× |
| OpenThoughts | 17 | 34/36 | 179.71 | 2 | 1.32× | 0.78× |
| OpenR1-Math | 22 | 36/36 | 107.09 | 0 | 1.32× | 0.75× |
| NuminaMath | 18 | 36/36 | 179.08 | 0 | 1.32× | 0.77× |

The three-A30 arm matched fixed HexGen-2’s in-window throughput on all four datasets. Its lower modeled GPU rate raised requests per dollar by 32.3%. It led the measured requests-per-dollar comparison on OpenThoughts and OpenR1-Math. HexGen-3 had the lowest P99 latency cost on all four. The GATECH arm uses different hosts and a different GPU mix from the CERN arms.

SSH interrupted the first OpenR1-Math replay. Its partial capture was discarded. The timed replays then ran as detached jobs on the load generator, with the original client, traces, deadlines, and measurement windows.

[Verified placement and captures](verification.json) · [Hourly GPU rates](gpu-costs.json) · [FABRIC release receipt](release.json)

## Request sequence diagrams

The [diagram source](draw-sequence-diagrams.py) draws the three-A30 HexGen-1 pipeline, the CERN HexGen-2 prefill and decode split, and the CERN HexGen-3 KV handoff and decode paths. The arrows identify message payloads, transports, and which exchanges repeat during decode.

Run from this directory with Matplotlib installed.

```sh
python3 draw-sequence-diagrams.py /tmp/hexgen-sequence-diagrams
```
