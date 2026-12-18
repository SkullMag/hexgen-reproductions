"""Build the FP16 replays from public OpenR1 tokenized prompts without any serving outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "fabric-figure6-qwen/openr1-cern/requests"
INDEX = HERE / "inputs/frozen/index.json"
PREFIX = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198]
SUFFIX = [151645, 198, 151644, 77091, 198]


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected workload hash for {path}")


def prompt(corpus, rng, length, nested):
    ids = PREFIX.copy()
    spans = []
    end = length - len(SUFFIX)
    for row in rng.sample(corpus, len(corpus)):
        if spans:
            ids.append(198)
        body = row["input_ids"][len(PREFIX) : -len(SUFFIX)][: end - len(ids)]
        ids.extend(body)
        spans.append(dict(id=row["id"], body_tokens=len(body)))
        if len(ids) == end:
            # Preserve the complete 128-token prefix for the input-length sweep.
            position = 128 - len(SUFFIX) if nested else end
            return ids[:position] + SUFFIX + ids[position:], spans
    raise ValueError("Insufficient prompt tokens")


def write_rows(path, corpus, count, length, budget, namespace, seed=None):
    pilot = seed is None
    nested = namespace.startswith(("pilot-W1", "W1-"))
    rng = random.Random(801 + (128 if nested else length) if pilot else f"hexgen-final-{seed}-128")
    with path.open("x") as stream:
        for i in range(count):
            ids, spans = prompt(corpus, rng, length, nested)
            rid = f"{namespace}-{i}" if pilot else f"{namespace}-{i:05d}"
            row = dict(id=rid)
            if not pilot:
                row["request_id"] = rid
            row.update(input_ids=ids, source_spans=spans, max_new_tokens=budget)
            print(json.dumps(row, separators=(",", ":")), file=stream)


def generate(destination):
    index = json.loads(INDEX.read_bytes())
    corpora = {}
    for split in ("measured", "pilot"):
        source = CORPUS / f"{split}.jsonl"
        verify(source, index["source"]["traces"][split]["sha256"])
        corpora[split] = [json.loads(line) for line in source.read_bytes().splitlines()]
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "frozen"
        root.mkdir()
        shutil.copyfile(INDEX, root / "index.json")
        for name, expected in index["pilot_sha256"].items():
            tag = Path(name).stem
            length = int(tag[-4:]) if tag.startswith("pilot-L") else 1024 if tag == "pilot-W2" else 128
            write_rows(
                root / name,
                corpora["pilot"],
                4,
                length,
                256 if tag == "pilot-W3" else 64,
                "pilot-W1" if tag.startswith("pilot-L") else tag,
            )
            verify(root / name, expected)
        for entry in index["cases"]:
            case = entry.copy()
            expected = case.pop("case_sha256")
            folder = root / case["case_id"]
            folder.mkdir()
            seed = case["seed"]
            rate = case["rate_rpm"] / 60
            rng = random.Random(seed)
            t = 0.0
            offsets = []
            while (t := t + rng.expovariate(rate)) < case["window_s"]:
                offsets.append(t)
            arrivals = dict(rate=rate, duration_seconds=case["window_s"], seed=seed, offsets_s=offsets)
            for name, data in (("case.json", case), ("arrivals.json", arrivals)):
                (folder / name).write_text(json.dumps(data, indent=2) + "\n")
            write_rows(
                folder / "trace.jsonl",
                corpora["measured"],
                len(offsets),
                case.get("input_tokens", 128),
                case.get("output_tokens", 64),
                case.get("request_id_namespace", case["case_id"]),
                seed,
            )
            verify(folder / "case.json", expected)
            for name, sha in case["sha256"].items():
                verify(folder / name, sha)
        root.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    generate(parser.parse_args().destination)
