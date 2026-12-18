# OpenR1-Math and Figure 6

Follow the [FABRIC guide](../fabric/README.md) to prepare the inputs, run the engines and analyze your captures. Use [the three-engine FP16 runbook](../../final-campaign/README.md) for the factor sweeps.

The [OpenR1 workload manifest](workload-manifest.json) pins the dataset, tokenizer, sampling rules and input hashes. The two files in `requests/` contain tokenized input prompts and generation budgets only. The pilot split is held out from timing. Use the same checkpoint, request IDs, token budgets and schedules for each competing engine.

The launchers and model patch live here. `analyze-openr1.py`, `summarize-hexgen1.py` and `plot-figure6.py` process results produced by the controller. Keep the captures, plots and tables in your own run directory.
