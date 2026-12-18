"""File formats shared by the final FABRIC campaign."""
import hashlib
import json

VERSION = 1
REVISION = "ec052fda178e241c7c443468d2fa1db6618996be"
WORKLOADS = {"W1": (128, 64), "W2": (1024, 64), "W3": (128, 256)}
RATES = (4, 8, 12, 20)
SEEDS = (20261202, 20261203, 20261204)
WINDOW_S = 600
RATE_SWEEP_WINDOW_S = 300
RATE_SWEEP_RATES = (4, 8, 12, 16, 20)
LENGTH_SWEEP_INPUTS = (128, 256, 384, 512, 768, 1024)
OUTPUT_SWEEP_BUDGETS = (128, 192, 256)
TIMEOUT_S = 180
DRAIN_S = 240


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            result.update(block)
    return result.hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def iter_records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def records(path):
    return list(iter_records(path))


def nonmeasured_event(row):
    return row.get("phase") in ("warmup", "qualification", "pilot") or row.get("lifecycle_phase") in (
        "startup", "warmup", "qualification", "pilot", "shutdown"
    )


def transfer_key(span):
    if span.get("wire_transfer_id") is not None:
        return "wire", span["wire_transfer_id"]
    if span.get("transfer_id") is not None:
        return "logical", span["transfer_id"]
    return None


def record(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()


def load_case(directory):
    case = json.loads((directory / "case.json").read_text())
    if case["schema_version"] != VERSION or case["model_revision"] != REVISION:
        raise ValueError(f"Wrong schema or checkpoint in {directory}")
    window = case["window_s"]
    valid_rates = {WINDOW_S: RATES, RATE_SWEEP_WINDOW_S: RATE_SWEEP_RATES}
    if window not in valid_rates or case["seed"] not in SEEDS or case["rate_rpm"] not in valid_rates[window]:
        raise ValueError(f"Invalid campaign schedule in {directory}")
    for name in ("trace.jsonl", "arrivals.json"):
        if digest(directory / name) != case["sha256"][name]:
            raise ValueError(f"Input checksum mismatch: {name}")
    rows = records(directory / "trace.jsonl")
    arrivals = json.loads((directory / "arrivals.json").read_text())
    offsets = arrivals["offsets_s"]
    if (len(rows) != len(offsets) or len(rows) != case["offered"] or not rows
            or arrivals["rate"] != case["rate_rpm"] / 60 or arrivals["seed"] != case["seed"]
            or arrivals["duration_seconds"] != window):
        raise ValueError("Schedule/trace cardinality or metadata mismatch")
    namespace = case["case_id"]
    if case["workload"] in WORKLOADS:
        lengths = WORKLOADS[case["workload"]]
    elif case["workload"].startswith("O"):
        budget = case.get("output_tokens")
        seed = case["seed"]
        if (budget not in OUTPUT_SWEEP_BUDGETS or case["workload"] != f"O{budget:04d}"
                or case.get("input_tokens") != 128 or window != RATE_SWEEP_WINDOW_S
                or case["rate_rpm"] != 12 or case["case_id"] != f"O{budget:04d}-r12-s{seed}"
                or case.get("request_id_namespace") != f"W1-r12-s{seed}"):
            raise ValueError(f"Invalid generated-token budget case in {directory}")
        namespace = case["request_id_namespace"]
        lengths = (128, budget)
    else:
        size = case.get("input_tokens")
        if (size not in LENGTH_SWEEP_INPUTS[1:] or case["workload"] != f"L{size:04d}"
                or case.get("output_tokens") != 64 or window != RATE_SWEEP_WINDOW_S
                or case["rate_rpm"] != 12 or case["seed"] != 20261202
                or case["case_id"] != f"L{size:04d}-r12-s20261202"
                or case.get("request_id_namespace") != "W1-r12-s20261202"):
            raise ValueError(f"Invalid prompt length case in {directory}")
        namespace = case["request_id_namespace"]
        lengths = (size, case["output_tokens"])
    for i, (row, offset) in enumerate(zip(rows, offsets)):
        if (not 0 <= offset < window or (i and offset <= offsets[i - 1])
                or (len(row["input_ids"]), row["max_new_tokens"]) != lengths
                or row["request_id"] != f'{namespace}-{i:05d}'):
            raise ValueError(f"Invalid frozen row {i}")
    return case, rows, offsets
