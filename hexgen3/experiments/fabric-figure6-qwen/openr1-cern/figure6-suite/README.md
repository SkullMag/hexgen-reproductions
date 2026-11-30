# Four-workload Figure 6 comparison

This extension measures the three remaining workloads at the primary operating point used for the [OpenR1-Math panel](../results/README.md#primary-operating-point). It uses BF16 Qwen1.5-MoE-A2.7B-Chat and the [documented static CERN placement](../README.md#placement) on one A40, two A30s, and a separate CPU load generator. Both systems use the original batching settings.

The [HexGen-3 release](https://github.com/Relaxed-System-Lab/HexGen-3/blob/efa3ed99e4337e5443f5fe4ee8c2fb2c29076de7/scheduler/cli/run_hexgen3_live_autoscaler_trace_replay.py#L15-L20) identifies candidate public sources for [WildGPT](wildgpt/manifest.json), [OpenThoughts](openthoughts/manifest.json), and [NuminaMath](numinamath/manifest.json). Each manifest pins a training shard, the sampling rule, the tokenizer, and the trace hashes. Each workload has 32 distinct pilot prompts and 480 distinct measured prompts. The frozen request uses the tokenizer's chat template, a 1,024-token prompt limit, and a 64–256-token output budget derived from the reference response. The compared arms replay the same input IDs, output budgets, and arrival times. These are scaled public workloads.

Run a 205-second saturated HexGen-2 pilot on each dataset. Estimate its service rate from the median inter-completion interval using the same calibration rule as OpenR1-Math. Use a 480-second measurement window at 0.85× that rate on seeds 61, 305, and 997. Alternate which arm goes first across the nine pairs. Report window throughput, completions after draining, failures, and P99 over successful requests. The figure reports requests per minute and seconds. With shared hourly GPU cost between the arms, relative requests per dollar equals relative throughput.

## Reproduction commands

From the parent experiment directory, freeze the workload and seed files using the pinned Qwen tokenizer and dataset shard. The preprocessing environment uses Python 3.12, PyArrow 20.0.0, Transformers 4.51.3, and Jinja2 3.1.6.

```bash
python3 ../freeze_figure6_workload.py "$workload" --shard "$shard" \
  --tokenizer "$tokenizer" --output "$trace_dir"
python3 freeze-seed-traces.py "$trace_dir/measured.jsonl"
```

Stage the trace directory as `~/openr1-controller/workload/$workload` on the CPU VM. After the [usual runtime setup](../README.md#commands), start HexGen-2 and replay the qualification prompts. Run the following calibration on the CPU VM from `~/openr1-controller`, capture its `summary.json` and `requests.jsonl` beside each other, then stop the pilot runtime.

```bash
bash replay-openr1.sh hexgen2 "calibration-$workload" offline --duration 205 \
  --trace "workload/$workload/pilot.jsonl"
```

On the controller, set `preceding_pairs` to 0 for WildGPT, 3 for OpenThoughts, and 6 for NuminaMath. Generate the frozen schedules, copy their JSON files to `~/openr1-controller/schedules/` on the CPU VM, and run the matrix. Use a separate local capture directory for each workload.

```bash
PYTHONPATH="$checkout/hexgen2/source" python3 freeze-schedules.py \
  "$pilot_summary" "$schedule_dir" --workload "$workload" --multipliers 0.85 \
  --preceding-pairs "$preceding_pairs"
OPENR1_BATCH_ONE=0 python3 run-matrix.py "$schedule_dir/plan.json" "$captures" \
  --switch switch-openr1.sh --gpu "$gpu_ssh" --cpu "$cpu_ssh"
python3 analyze-openr1.py "$schedule_dir/plan.json" "$captures" "$analysis" \
  --seed-traces "$trace_dir/seed-traces.json"
python3 plot-figure6.py "$wildgpt_summary" "$openthoughts_summary" \
  results/rate-summary.csv "$numinamath_summary" "$figure"
```
