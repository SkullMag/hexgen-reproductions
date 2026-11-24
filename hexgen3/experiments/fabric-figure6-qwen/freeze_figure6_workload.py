"""Freeze a paired Figure 6 workload from a pinned public training shard."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from freeze_openr1 import (
    MAX_OUTPUT_TOKENS,
    MAX_PROMPT_TOKENS,
    MEASURED_SIZE,
    MIN_OUTPUT_TOKENS,
    MODEL_REVISION,
    PILOT_SIZE,
    digest,
)


SOURCES = {
    "wildgpt": (
        "allenai/WildChat-1M", "7d6490e462285cf85d91eabea0f9a954fbddcd1f",
        "data/train-00000-of-00014.parquet",
        "abec2a13129db8c0e6a2d3a51ff12644873c748205a6fdf6551fbcb34430e51c",
    ),
    "openthoughts": (
        "open-thoughts/OpenThoughts-114k", "bd093c3994fd54d2390985b66988ddf282a55eb6",
        "data/train-00000-of-00006.parquet",
        "11c37cde12bed21dff55e71ebeea3fa1616cf86432575926992129087bf75848",
    ),
    "numinamath": (
        "AI-MO/NuminaMath-CoT", "9d8d210c9f6a36c8f3cd84045668c9b7800ef517",
        "data/train-00000-of-00005.parquet",
        "25c0fa2ca96dd8078470ad1bbc439d0d211fd8b7d22e04abf7f61e9be9bf9ec3",
    ),
}

COLUMNS = {
    "wildgpt": ["language", "redacted", "toxic", "conversation"],
    "openthoughts": ["conversations"],
    "numinamath": ["problem", "solution"],
}

SELECTION = {
    "wildgpt": "First user and assistant turn in English conversations without toxicity or redaction flags",
    "openthoughts": "First user and assistant turn in the default configuration",
    "numinamath": "Problem and solution in the default configuration",
}


def first_turn(messages, role, content):
    if len(messages) >= 2 and messages[0][role] == "user" and messages[1][role] == "assistant":
        return messages[0][content], messages[1][content]
    return None, None


def prompt_and_reference(workload, row):
    if workload == "wildgpt":
        if row["language"] != "English" or row["redacted"] or row["toxic"]:
            return None, None
        return first_turn(row["conversation"] or [], "role", "content")
    if workload == "openthoughts":
        return first_turn(row["conversations"] or [], "from", "value")
    return row["problem"], row["solution"]


def freeze(workload, shard_path, tokenizer_path, output):
    dataset, revision, shard, expected_hash = SOURCES[workload]
    if digest(shard_path) != expected_hash:
        raise ValueError(f"{workload} shard SHA-256 differs from its pinned revision")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    table = pq.read_table(shard_path, columns=COLUMNS[workload])
    seed = f"figure6-{workload}-v1"
    indices = sorted(range(len(table)), key=lambda index: hashlib.sha256(f"{seed}:{index}".encode()).digest())
    requests, seen = [], set()
    for index in indices:
        prompt, reference = prompt_and_reference(workload, table.slice(index, 1).to_pylist()[0])
        if not prompt or not reference:
            continue
        prompt = prompt.strip()
        if not prompt or prompt in seen:
            continue
        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        )
        if len(input_ids) > MAX_PROMPT_TOKENS:
            continue
        reference_length = len(tokenizer.encode(reference, add_special_tokens=False))
        max_new_tokens = min(MAX_OUTPUT_TOKENS, max(MIN_OUTPUT_TOKENS, reference_length))
        requests.append({"id": f"{workload}-{index:06}", "input_ids": input_ids, "max_new_tokens": max_new_tokens})
        seen.add(prompt)
        if len(requests) == PILOT_SIZE + MEASURED_SIZE:
            break
    if len(requests) != PILOT_SIZE + MEASURED_SIZE:
        raise ValueError(f"{workload} shard did not supply enough unique prompts")

    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "workload": workload, "dataset": dataset, "dataset_revision": revision,
        "config": "default", "split": "train", "shard": shard, "shard_sha256": expected_hash,
        "selection": SELECTION[workload], "sample_seed": seed,
        "tokenizer_model_revision": MODEL_REVISION,
        "tokenizer_files": {p.name: digest(p) for p in sorted(tokenizer_path.iterdir()) if p.is_file()},
        "max_prompt_tokens": MAX_PROMPT_TOKENS, "min_output_tokens": MIN_OUTPUT_TOKENS,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "output_length_source": "Reference response token count with the pinned Qwen tokenizer, bounded to 64–256",
        "traces": {},
    }
    for name, partition in (("pilot", requests[:PILOT_SIZE]), ("measured", requests[PILOT_SIZE:])):
        path = output / f"{name}.jsonl"
        with path.open("w") as stream:
            for request in partition:
                stream.write(json.dumps(request, separators=(",", ":")) + "\n")
        manifest["traces"][name] = {"sha256": digest(path), "requests": len(partition)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=SOURCES)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.workload, args.shard, args.tokenizer, args.output)
