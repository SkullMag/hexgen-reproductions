"""Read the KV failure-test switch from the H3 processes already identified for this attempt."""
import hashlib
import json
from pathlib import Path
import sys
import time


KEY = "DISAGGREGATION_TEST_FAILURE_PROB"


def observe(proc, pid, attempt):
    try:
        entries = (proc / str(pid) / "environ").read_bytes().split(b"\0")
    except OSError as error:
        return {"pid": pid, "status": "unavailable", "reason": str(error)}
    if ("HEXGEN_ATTEMPT_ID=" + attempt).encode() not in entries:
        return {"pid": pid, "status": "unavailable", "reason": "PID no longer carries this attempt ID"}
    prefix = (KEY + "=").encode()
    for entry in entries:
        if entry.startswith(prefix):
            return {"pid": pid, "status": "set", "value": entry[len(prefix):].decode(errors="replace")}
    return {"pid": pid, "status": "unset", "value": None}


if __name__ == "__main__":
    run, attempt, node, *pids = sys.argv[1:]
    source = Path.home() / "hexgen3-openr1/runtime/python/sglang/srt/disaggregation/utils.py"
    try:
        data = source.read_bytes()
        evidence = {"path": str(source), "sha256": hashlib.sha256(data).hexdigest(),
                    "lines": [line for line in data.decode().splitlines() if KEY in line]}
    except OSError as error:
        evidence = {"path": str(source), "unavailable_reason": str(error)}
    print(json.dumps({"schema_version": 1, "utc_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
                      "run_id": run, "attempt_id": attempt, "node": node, "environment_key": KEY,
                      "processes": [observe(Path("/proc"), int(pid), attempt) for pid in pids],
                      "runtime_source": evidence}))
