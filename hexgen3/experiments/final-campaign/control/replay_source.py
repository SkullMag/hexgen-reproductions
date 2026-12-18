"""Record the exact comparison client resolved by the guest replay interpreter."""
import hashlib
import json
from pathlib import Path
import sys
import time

from hexgen2 import comparison_client


if __name__ == "__main__":
    run, attempt = sys.argv[1:]
    path = Path(comparison_client.__file__).resolve()
    data = path.read_bytes()
    print(json.dumps({"schema_version": 1, "run_id": run, "attempt_id": attempt, "node": "loadgen",
                      "utc_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(), "python": sys.executable,
                      "module": comparison_client.__name__, "origin": str(path),
                      "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "source_utf8": data.decode("utf-8")}))
