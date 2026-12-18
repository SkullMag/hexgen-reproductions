"""Stop measurement observers owned by one failed, already-returned length attempt."""
import os
from pathlib import Path
import signal
import sys

aid,=sys.argv[1:]
if not aid.startswith(("Clength-","StarA-","StarB-")) or Path(aid).name!=aid:raise ValueError("Invalid length attempt")
base=(Path.home()/"campaign-raw"/aid).resolve()
for marker in ("sampler.pid","supervisor.pid"):
    path=base/marker
    if not path.is_file():continue
    pid=int(path.read_text().strip())
    proc=Path("/proc")/str(pid)
    try:
        args=(proc/"cmdline").read_bytes().split(b"\0")
        wd=(proc/"cwd").resolve(strict=True)
        if proc.stat().st_uid!=os.getuid() or wd!=base:continue
        if marker=="sampler.pid" and b"sample.py" in args and aid.encode() in args:os.kill(pid,signal.SIGTERM)
        if marker=="supervisor.pid" and os.getpgid(pid)==pid and any(b"guest_run.py" in a and aid.encode() in a for a in args):
            os.killpg(pid,signal.SIGTERM)
    except (FileNotFoundError,ProcessLookupError):continue
