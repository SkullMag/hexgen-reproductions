"""Stop one recorded campaign process group, accepting orderly exit and reaped leaders."""
import json
import os
from pathlib import Path
import signal
import sys
import time


def live_members(pgid):
    members = {}
    for process in Path("/proc").glob("[0-9]*"):
        try:
            tail = (process / "stat").read_text().rsplit(") ", 1)[1].split()
            if int(tail[2]) == pgid and tail[0] not in ("Z", "X"):
                members[int(process.name)] = (process.stat().st_uid, int(tail[3]), int(tail[19]))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return members


def has_marker(pid, attempt):
    marker = f"HEXGEN_ATTEMPT_ID={attempt}".encode()
    try:
        return marker in (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        # During exit the kernel can revoke environ before the process is reaped.
        # An inaccessible marker grants no ownership; live_members rechecks identity.
        return False


def signal_owned(pgid, attempt, sig, verified, record_event):
    members = live_members(pgid)
    # setsid makes the launcher PID its own session and group. SGLang children
    # rewrite argv/environ for their process title but keep that UID and session.
    leader = members.get(pgid)
    trusted_session = leader is not None and leader[0:2] == (os.getuid(), pgid) and has_marker(pgid, attempt)
    for pid, identity in members.items():
        uid, sid, started = identity
        allowed = uid == os.getuid() and sid == pgid and (
            trusted_session or verified.get(pid) == identity or has_marker(pid, attempt)
        )
        if not allowed:
            # The kernel can revoke environ briefly while a SGLang rank exits.
            # Wait for that same process to disappear without signaling it.
            for _ in range(8):
                if live_members(pgid).get(pid) != identity:
                    break
                time.sleep(0.25)
            else:
                raise RuntimeError(f"Live process {pid} has a different attempt identity")
        if allowed:
            verified[pid] = identity
    # Use individual verified PIDs and original start times. An unrelated process
    # taking a recycled PGID or PID during asynchronous shutdown cannot be killed.
    current = live_members(pgid)
    for pid, identity in verified.items():
        if current.get(pid) == identity:
            try:
                before = time.monotonic_ns()
                os.kill(pid, sig)
                record_event("signal_sent", pid=pid, process_start_ticks=identity[2],
                             signal=sig.name, signal_call_start_monotonic_ns=before)
            except ProcessLookupError:
                record_event("process_exited_before_signal", pid=pid, process_start_ticks=identity[2],
                             requested_signal=sig.name)


def main():
    root, attempt, label = sys.argv[1:]
    record = Path.home() / root / attempt / f"{label}.pid"
    receipt = record.with_name(label + "-shutdown.jsonl")

    def record_event(event, **fields):
        row = dict(schema_version=1, utc_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                   attempt_id=attempt, role=label, event=event, **fields)
        line = json.dumps(row, separators=(",", ":"))
        print(line, flush=True)
        if record.parent.is_dir():
            try:
                with receipt.open("a") as log:
                    print(line, file=log)
            except OSError as error:
                # Keep stopping owned workers even if only the controller can retain the event.
                print(f"{label} guest shutdown receipt unavailable: {error}", file=sys.stderr, flush=True)

    if not record.exists():
        record_event("no_recorded_group")
        return
    pgid = int(record.read_text().strip())
    if pgid <= 1:
        raise ValueError("Invalid process group")
    record_event("scoped_stop_started", pgid=pgid)
    verified = {}
    for sig, seconds in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        if not live_members(pgid):
            record_event("group_empty", pgid=pgid)
            return
        # A different rank can exit first and tear down its distributed peers.
        # Give unmarked orphans time to exit without ever signaling them.
        deadline = time.monotonic() + 8
        while True:
            try:
                signal_owned(pgid, attempt, sig, verified, record_event)
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.25)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if not live_members(pgid):
                record_event("group_empty", pgid=pgid)
                return
            time.sleep(0.25)
    record_event("group_still_live", pgid=pgid, live_pids=sorted(live_members(pgid)))
    raise TimeoutError(f"Process group {pgid} remains live")


if __name__ == "__main__":
    main()
