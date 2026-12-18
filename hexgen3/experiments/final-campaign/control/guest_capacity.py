"""Sample filesystems containing experiment journals and checkpoint weights, before warmup."""
import json
import os
from pathlib import Path
import sys
import time


def capacity(path):
    try:
        stat = os.statvfs(path)
        return {"path": str(path), "device_id": path.stat().st_dev,
                "total_bytes": stat.f_blocks * stat.f_frsize,
                "available_to_guest_user_bytes": stat.f_bavail * stat.f_frsize,
                "free_bytes": stat.f_bfree * stat.f_frsize, "unavailable_reason": None}
    except OSError as error:
        return {"path": str(path), "device_id": None, "total_bytes": None,
                "available_to_guest_user_bytes": None, "free_bytes": None, "unavailable_reason": str(error)}


if __name__ == "__main__":
    run, attempt, node = sys.argv[1:]
    home = Path.home()
    locations = {"home": home, "journals": home / "campaign-raw", "checkpoint": home / "hexgen2-qwen/checkpoint",
                 "native_runtime": home / "hexgen2-qwen", "h3_runtime": home / "hexgen3-openr1"}
    print(json.dumps({"schema_version": 1, "run_id": run, "attempt_id": attempt, "node": node,
                      "utc_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(), "units": "bytes",
                      "filesystems": {key: capacity(path) for key, path in locations.items()}}))
