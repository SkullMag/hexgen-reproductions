# Plot the NRP 13B comparison

Set `S3_ENDPOINT_URL`, `S3_BUCKET` and your normal boto3 credentials. Set `HOM` and `MIX` to your two run IDs. Run from the repository root with boto3, NumPy and Matplotlib installed.

```bash
TOOLS=hexgen1/source/deploy/nrp/analysis
mkdir -p runs/nrp
python "$TOOLS/export_13b_latency.py" --homogeneous "$HOM" --heterogeneous "$MIX" > runs/nrp/13b_latency.json
python "$TOOLS/plot_13b_comparison.py" runs/nrp/13b_latency.json
```

The exporter checks matched prompt banks and expects 100 successful requests per arm and rate. The plot uses absolute deadlines in seconds. Save incomplete runs separately.
