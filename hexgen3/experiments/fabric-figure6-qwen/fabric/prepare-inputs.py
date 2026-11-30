"""Prepare the original Figure 6 replay payload, verifying every frozen input."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


from controller import CERN, EXPERIMENT, MODEL_REVISION, SWEEP, PAIRED, digest, frozen_pairs, input_hashes


WORKLOADS = ("wildgpt", "openthoughts", "openr1", "numinamath")
MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"


def verified_copy(source, target, expected):
    if digest(source) != expected:
        raise ValueError(f"Unexpected SHA-256 for {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def build_trace(workload, work, target, shards):
    from huggingface_hub import hf_hub_download

    manifest = json.loads((CERN / "figure6-suite" / workload / "manifest.json").read_text())
    tokenizer = work / "tokenizer"
    tokenizer.mkdir(exist_ok=True)
    for filename, checksum in manifest["tokenizer_files"].items():
        if not (tokenizer / filename).exists():
            source = hf_hub_download(MODEL, filename, revision=MODEL_REVISION)
            verified_copy(Path(source), tokenizer / filename, checksum)
    shard = shards / f"{workload}.parquet" if shards else Path(
        hf_hub_download(manifest["dataset"], manifest["shard"], repo_type="dataset",
                        revision=manifest["dataset_revision"])
    )
    folder = work / workload
    subprocess.run(
        [sys.executable, str(EXPERIMENT / "freeze_figure6_workload.py"), workload,
         "--shard", str(shard), "--tokenizer", str(tokenizer), "--output", str(folder)],
        check=True,
    )
    verified_copy(folder / "measured.jsonl", target, manifest["traces"]["measured"]["sha256"])


def prepare(output, workloads, traces=None, shards=None):
    # Assemble outside the destination to avoid leaving partial inputs after a failed download.
    expected = input_hashes()
    pairs = frozen_pairs()
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        inputs = work / "inputs"
        plan = []
        for workload in workloads:
            run = f"{workload}-r1200-s061"
            pair = pairs[run]
            trace = pair["trace"]
            if workload == "openr1":
                verified_copy(CERN / "requests/measured.jsonl", inputs / trace, expected[trace])
            elif traces:
                verified_copy(traces / trace, inputs / trace, expected[trace])
            else:
                print(f"Preparing {workload} from its pinned training shard", flush=True)
                build_trace(workload, work, inputs / trace, shards)
                if digest(inputs / trace) != expected[trace]:
                    raise ValueError(f"{trace} differs from the 12-arrivals/min artifact")
            schedule = f"schedules/{run}.json"
            origin = SWEEP if workload == "openr1" else PAIRED
            verified_copy(origin / schedule, inputs / schedule, expected[schedule])
            plan.append(pair)
        (inputs / "schedules/plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        shutil.copyfile(EXPERIMENT / "qualification.jsonl", inputs / "qualification.jsonl")
        inputs.rename(output)
    print(f"Verified inputs for {', '.join(workloads)} in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--traces", type=Path, help="Reuse a directory containing the workload/ tree")
    source.add_argument("--shards", type=Path, help="Read local <workload>.parquet shards")
    args = parser.parse_args()
    selected = tuple(workload for workload in WORKLOADS if workload in args.workloads)
    prepare(args.output.resolve(), selected, args.traces, args.shards)


if __name__ == "__main__":
    main()
