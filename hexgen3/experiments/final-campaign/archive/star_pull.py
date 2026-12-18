"""Stream closed, compressed parallel campaign guest captures into the independent durable archive."""

import argparse
import base64
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from star_pack import atomic_bytes, digest, put, require, safe_name
from star_verify import FLEET, PLAN, HOSTS, INDEX_SHA, QUEUE_SHA, enrolled, read
from star_watch import utc

REMOTE_ROOT = "/home/ubuntu/star-campaign/archive"
CONTROLLER_SHA = "326e413c4333220f53451f86b2e03866206a306023fb6f7dc431fdbd3c3ae79d"
META = """import json,sys,time,subprocess
from pathlib import Path
base=Path(sys.argv[1])
def read(name):
    p=base/name
    return json.loads(p.read_bytes()) if p.is_file() else None
candidates={};directories={}
q=base/'qualification'
for p in [*q.glob('*'),base/'campaign/coverage-exceptions.json']:
    if p.is_dir() and not p.is_symlink() and not p.name.startswith('.') and not (p.name.startswith('final-guest-') and not (q/'final-guest-handoff.json').is_file()):
        directories[str(p.relative_to(base))]=p.stat().st_mtime_ns
    if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(base.resolve()):
        rel=p.relative_to(base)
        if not any(part.startswith('.') for part in rel.parts):
            stat=p.stat()
            candidates[str(rel)]=[stat.st_size,stat.st_mtime_ns]
observer={}
for entry in ('independent-arms','independent-pairs','independent-inputs.json','independent-observer'):
    folder=base/'campaign'/entry
    candidates_observer=folder.rglob('*') if folder.is_dir() else [folder]
    for p in candidates_observer:
        if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.csv','.log') and not any(x.startswith('.') for x in p.relative_to(base).parts):
            stat=p.stat()
            observer[str(p.relative_to(base))]=[stat.st_size,stat.st_mtime_ns]
engine=base.parent/'engine'
active=engine/'active.json'
state=json.loads(active.read_bytes()) if active.is_file() else None
services=subprocess.run(['systemctl','show','star-controller.service','--no-pager','-p','Id','-p','ActiveState','-p','SubState','-p','MainPID','-p','ActiveEnterTimestamp'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,timeout=8)
progress={p.name:p.stat().st_mtime_ns for p in engine.glob('*.json') if p.name in ('native-stage.json','active.json','qualification-status.json','dispatch-complete.json')}
latest=None
ledger=engine/'status.jsonl'
if ledger.is_file():
    with ledger.open('rb') as f:
        f.seek(max(0,ledger.stat().st_size-16384))
        for line in reversed(f.read().splitlines()):
            try:
                event=json.loads(line)
            except ValueError:
                continue
            latest={k:event[k] for k in ('event','utc_ns','run_id','attempt_id','returncode','step','tag','assignment','engine','status') if k in event};break
active_logs=[]
for file in engine.glob('*.log'):
    st=file.stat()
    active_logs.append({'name':file.name,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns})
active_logs=sorted(active_logs,key=lambda item:item['mtime_ns'],reverse=True)[:3]
heartbeat={'observed_guest_utc_ns':time.time_ns(),'active':state,'latest_driver_event':latest,'recent_logs':active_logs,'stage_receipts_mtime_ns':progress,'unit':dict(line.split('=',1) for line in services.stdout.splitlines() if '=' in line),
           'timing_lock_exists':(engine/'timing.lock').is_file()}
print(json.dumps({'index':read('reports/current/archive-index.json'),'heartbeat':heartbeat,
                  'evidence':read('campaign/pull-evidence.json'),'compact_ready':read('campaign/compact-handoff-v1/ready.json'),'qualification_files':candidates,'qualification_dirs':directories,'observer_files':observer}))
"""

HASHES = """import hashlib,json,sys
from pathlib import Path
base=Path(sys.argv[1])
out={}
for name in json.loads(sys.argv[2]):
    p=base/name
    assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(base.resolve())
    sha=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):sha.update(chunk)
    out[name]=sha.hexdigest()
print(json.dumps(out))
"""


OBSERVER = """import base64,hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve(strict=True)
out={}
for name in json.loads(sys.argv[2]):
    path=(root/name).resolve(strict=True)
    assert path.is_relative_to(root/'campaign') and not (root/name).is_symlink()
    with path.open('rb') as f: data=f.read()
    out[name]={'sha256':hashlib.sha256(data).hexdigest(),'bytes':base64.b64encode(data).decode()}
print(json.dumps(out))
"""


class TimedPhase(Exception):
    """A GPU qualification or timed replay holds the exclusive lock."""


class TransferSpace(Exception):
    """The verified guest file needs more bytes than its canonical destination can accept."""


class Guest:
    def __init__(self, config, durable):
        controller = Path(config["controller"])
        require(digest(controller) == CONTROLLER_SHA, "Unexpected SSH controller revision")
        self.stage = Path(config["stage"])
        placement = read(self.stage / "placement.json")
        booked = [read(p) for p in (durable / "campaign/booking").glob("*/reservation.json")]
        require(
            placement["fleet"] == "STAR"
            and placement["star_plan_fleet"] == PLAN
            and placement["nodes"]["loadgen"]["site"] == HOSTS[-1].split("-")[0].upper()
            and placement["nodes"]["loadgen"]["host"].split(".")[0] == HOSTS[-1]
            and any((b["slice_id"], b["plan_sha256"]) == (placement["slice_id"], placement["plan_sha256"]) for b in booked),
            "Pull endpoint is outside the retained parallel campaign allocation",
        )
        spec = importlib.util.spec_from_file_location("star_campaign_ssh", controller)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.ssh = module.ssh

    def invoke(self, command, shared=False, lock_wait=60, **kwargs):
        if shared:
            lockfile = Path(REMOTE_ROOT).parent / "engine/timing.lock"
            command = f"test -f {lockfile} || exit 75; " + shlex.join(
                ["flock", "-s", "-w", str(lock_wait), "-E", "75", str(lockfile), "bash", "-c", command]
            )
        if shared and kwargs.get("timeout"):
            kwargs["timeout"] += lock_wait
        r = self.ssh(self.stage, "loadgen", command, stderr=subprocess.PIPE, check=False, **kwargs)
        if shared and r.returncode == 75:
            raise TimedPhase("Large transfer deferred until the named GPU timing lock is available")
        if r.returncode:
            raise RuntimeError(
                f"Read-only parallel campaign loadgen SSH failed (exit {r.returncode}): {r.stderr.decode(errors='replace')[-500:]}"
            )
        return r

    def metadata(self):
        return json.loads(
            self.invoke(
                shlex.join(["python3", "-c", META, REMOTE_ROOT]), stdout=subprocess.PIPE, timeout=60
            ).stdout
        )

    def hash_paths(self, names):
        return json.loads(
            self.invoke(
                shlex.join(["python3", "-c", HASHES, REMOTE_ROOT, json.dumps(names)]),
                shared=True,
                stdout=subprocess.PIPE,
                timeout=300,
            ).stdout
        )

    def observer_documents(self, names):
        cmd = shlex.join(["python3", "-c", OBSERVER, REMOTE_ROOT, json.dumps(names)])
        return json.loads(self.invoke(cmd, shared=True, stdout=subprocess.PIPE, timeout=120).stdout)

    def evidence_bytes(self, name):
        path = REMOTE_ROOT + "/" + safe_name(name)
        return int(
            self.invoke(
                shlex.join(["du", "-sb", "--", path]), shared=True, stdout=subprocess.PIPE, timeout=60
            ).stdout.split()[0]
        )

    def scored_bundle(self, raw, audit, stream, offset):
        names = [REMOTE_ROOT + "/" + safe_name(p) for p in (raw, audit)]
        command = (
            shlex.join(["tail", "-c", f"+{offset + 1}", "--", names[0]])
            + " && "
            + shlex.join(["cat", "--", names[1]])
        )
        self.invoke(command, shared=True, lock_wait=540, stdout=stream, timeout=1200)

    def copy(self, name, stream, offset):
        path = REMOTE_ROOT + "/" + safe_name(name)
        self.invoke(
            shlex.join(["tail", "-c", f"+{offset + 1}", "--", path]), shared=True, stdout=stream, timeout=1200
        )


def fetch(durable, guest, name, expected, size=None, mutable=False):
    safe_name(name)
    require(re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid guest-advertised SHA-256")
    dest = durable / name
    require(dest.resolve().is_relative_to(durable.resolve()), "Destination escaped durable root")
    if dest.is_file() and (size is None or dest.stat().st_size == size):
        if digest(dest) == expected:
            return
        require(mutable, f"Immutable received file changed: {name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".pull-{expected}.part"
    if size is not None and tmp.is_file() and tmp.stat().st_size > size:
        tmp.unlink()
    offset = tmp.stat().st_size if tmp.is_file() and size is not None else 0
    if size is not None:
        needed = size - offset
        free = shutil.disk_usage(durable).free
        if needed > free:
            raise TransferSpace(f"{name} needs {needed} more bytes, with {free} available and {offset} already received")
    with tmp.open("ab" if offset else "wb") as stream:
        guest.copy(name, stream, offset)
        stream.flush()
        os.fsync(stream.fileno())
    if digest(tmp) != expected:
        # This is an unverified transport temporary file; restart it from byte zero next time.
        tmp.unlink()
        raise ValueError(f"Transferred bytes disagree with guest SHA-256: {name}")
    require(size is None or tmp.stat().st_size == size, "Transferred size disagrees with receipt")
    os.replace(tmp, dest)


def scored_transfer(durable, guest, row):
    """Transport the raw pack and engine seal under one shared lock, and publish the trigger last."""
    raw = durable / safe_name(row["archive"])
    seal = durable / safe_name(row["source_audit"])
    require(
        raw.resolve().is_relative_to(durable.resolve()) and seal.resolve().is_relative_to(durable.resolve()),
        "Unexpected scored destination",
    )
    raw.parent.mkdir(parents=True, exist_ok=True)
    expected = row["archive_sha256"]
    size = row["compressed_bytes"]
    require(re.fullmatch("[a-f0-9]{64}", expected) and size > 0, "Invalid guest pack fingerprint")
    if raw.is_file():
        require(
            raw.stat().st_size == size and digest(raw) == expected, "Existing pack differs from guest archive"
        )
        if seal.is_file():
            require(digest(seal) == row["source_audit_sha256"], "Source audit changed")
            return
    tmp = raw.parent / f".pull-{expected}.part"
    if raw.exists():
        offset = size
    elif tmp.exists():
        offset = min(size, tmp.stat().st_size)
    else:
        offset = 0
    # The host stores a single copy of all compressed bytes, even during recovery.
    if raw.exists():
        with tempfile.TemporaryFile(dir=raw.parent) as output:
            guest.scored_bundle(row["archive"], row["source_audit"], output, offset)
            output.seek(0)
            audit = output.read()
    else:
        with tmp.open("r+b" if tmp.exists() else "w+b") as f:
            f.truncate(offset)
            f.seek(offset)
            guest.scored_bundle(row["archive"], row["source_audit"], f, offset)
            f.seek(size)
            audit = f.read()
            f.truncate(size)
            f.flush()
            os.fsync(f.fileno())
        if tmp.stat().st_size != size or digest(tmp) != expected:
            tmp.unlink(missing_ok=True)
            raise ValueError("Combined transfer disagrees with closed guest replay")
        os.replace(tmp, raw)
    require(
        hashlib.sha256(audit).hexdigest() == row["source_audit_sha256"],
        "Combined transfer disagrees with guest source audit",
    )
    atomic_bytes(seal, audit)


def observer_copy(durable, guest, stats):
    receipt = durable / "campaign/archive-watcher/guest-observer-index.json"
    known = read(receipt)["files"] if receipt.is_file() else {}
    changes = []
    for source, stat in stats.items():
        safe_name(source)
        basename = source.removeprefix("campaign/")
        require(
            source.startswith("campaign/")
            and (
                basename == "independent-inputs.json"
                or basename.startswith(("independent-arms/", "independent-pairs/", "independent-observer/"))
            ),
            "Foreign observer output",
        )
        dest = durable / "campaign/guest-independent" / basename
        if known.get(source, {}).get("stat") != stat or not dest.is_file():
            changes.append(source)
    for i in range(0, len(changes), 8):
        group = changes[i : i + 8]
        docs = guest.observer_documents(group)
        require(set(docs) == set(group), "Missing guest observer document")
        for source, item in docs.items():
            data = base64.b64decode(item["bytes"], validate=True)
            require(
                hashlib.sha256(data).hexdigest() == item["sha256"],
                "Guest observer document hash changed in transit",
            )
            basename = source.removeprefix("campaign/")
            dest = durable / "campaign/guest-independent" / basename
            if source in known and basename.startswith(("independent-arms/", "independent-pairs/")):
                require(
                    known[source]["sha256"] == item["sha256"],
                    "Previously closed guest observer receipt changed",
                )
            atomic_bytes(dest, data)
            known[source] = {
                "stat": stats[source],
                "sha256": item["sha256"],
                "archive": dest.relative_to(durable).as_posix(),
            }
    if stats:
        put(receipt, {"schema_version": 1, "source": "parallel campaign loadgen independent observer", "files": known})


def space_policy(durable, index, dirs, guest):
    """Keep bulk optional calibration files in the slice spool while outstanding scores need the local space."""
    estimate_file = durable / "campaign/storage-estimate.json"
    if not estimate_file.is_file() or not index or not index.get("coverage"):
        return dirs
    cells = index["coverage"]
    forecast = read(estimate_file)["estimate_mib"]
    local_receipts = [read(p) for p in (durable / "summaries").glob("*/receipt.json")]
    completed = {r["run_id"] for r in local_receipts}
    need = 0
    required = set()
    for c in cells:
        if c["status"] in ("pending", "measured") and c["run_id"] not in completed:
            need += forecast[c["engine"]][0] * 1024**2 / 26
        if c.get("evidence"):
            refs = c["evidence"] if isinstance(c["evidence"], list) else [c["evidence"]]
            required.update(refs)
    free = shutil.disk_usage(durable).free
    small = min((r["compressed_bytes"] for r in local_receipts), default=round(1.8 * 1024**2))
    chosen = {}
    deferred = {}
    cache_file = durable / "campaign/archive-watcher/qualification-sizes.json"
    sizes = read(cache_file) if cache_file.is_file() else {}
    for name, stamp in sorted(dirs.items()):
        safe_name(name)
        already = (durable / name / "capsule-receipt.json").is_file()
        if (
            free < need
            and not already
            and not any(ref == name or ref.startswith(name + "/") for ref in required)
        ):
            if sizes.get(name, {}).get("stamp") != stamp:
                sizes[name] = {"stamp": stamp, "bytes": guest.evidence_bytes(name)}
                put(cache_file, sizes)
            if sizes[name]["bytes"] > small:
                deferred[name] = sizes[name]["bytes"]
                continue
        chosen[name] = stamp
    put(
        durable / "campaign/archive-watcher/storage-priority.json",
        {
            "schema_version": 1,
            "utc": utc(),
            "free_bytes": free,
            "estimated_remaining_scored_bytes": round(need),
            "smallest_closed_scored_bytes": small,
            "deferred_qualification_directories": deferred,
            "basis": "Historical low compressed byte estimate per engine applied to outstanding cells. When the forecast exceeds free space, postpone optional evidence directories larger than one measured pack until capacity or coverage changes. Required terminal evidence and scored packs retain priority.",
        },
    )
    return chosen


def receive_final(durable, guest, expected, size, compact):
    from star_compact import DIRECTORY, RAW, PAYLOADS, check_ready, publish_receipt
    marker = durable / DIRECTORY / "receipt.json"
    if marker.is_file() and not (durable / RAW).exists():
        receipt = read(marker)
        require(receipt["status"] == "verified" and receipt["archive_sha256"] == expected and
                receipt["ready_sha256"] == digest(durable / DIRECTORY / "ready.json") and
                receipt["pointer_sha256"] == digest(durable / "qualification/final-guest-handoff.json"),
                "Previously accepted compact handoff differs")
        return
    try:
        fetch(durable, guest, RAW, expected, size)
        return
    except TransferSpace:
        if not compact:
            raise
    h = check_ready(durable, compact)
    require(h["archive_sha256"] == expected and h["archive_bytes"] == size, "Guest full and compact bindings differ")
    basis = durable / DIRECTORY
    needed = 0
    for name in PAYLOADS:
        info = compact["files"][name]
        if (basis / name).is_file() and digest(basis / name) == info["sha256"]:
            continue
        partial = basis / (".pull-" + info["sha256"] + ".part")
        got = partial.stat().st_size if partial.is_file() else 0
        needed += info["bytes"] - got if got <= info["bytes"] else info["bytes"]
    free = shutil.disk_usage(durable).free
    if needed > free:
        raise TransferSpace(f"Compact final handoff needs {needed} additional bytes; {free} available")
    for name in PAYLOADS:
        info = compact["files"][name]
        fetch(durable, guest, DIRECTORY + "/" + name, info["sha256"], info["bytes"])
    put(basis / "ready.json", compact)
    publish_receipt(durable)


def sync(durable, guest):
    meta = guest.metadata()
    if "heartbeat" in meta:
        put(durable / "campaign/archive-watcher/guest-phase.json", meta["heartbeat"])
    idx = meta["index"]
    if idx is not None:
        require(
            idx.get("queue_sha256") == QUEUE_SHA
            and idx.get("frozen_index_sha256") == INDEX_SHA
            and idx.get("fleet") == FLEET,
            "Spool status differs from this enrollment",
        )
        put(
            durable / "campaign/archive-watcher/guest-spool-status.json",
            {
                "schema_version": 1,
                "read_utc": utc(),
                "verified_on_guest": [r["attempt_id"] for r in idx["verified_measured_attempts"]],
                "partial_on_guest": [r["attempt_id"] for r in idx["failed_attempts"]],
                "guest_verification_errors": idx["verification_errors"]
                if "verification_errors" in idx
                else {},
                "compressed_measured_bytes": sum(
                    r["compressed_bytes"] for r in idx["verified_measured_attempts"]
                ),
            },
        )
    count = pull_replays(durable, guest, idx) if idx is not None else 0
    if count:
        return count, "closed replay evidence received; starting canonical readback"
    supplement = meta.get("evidence")
    if meta.get("qualification_dirs"):
        from star_qualification import copy_directory

        for name, mtime in sorted(space_policy(durable, idx, meta["qualification_dirs"], guest).items()):
            copy_directory(durable, guest, REMOTE_ROOT, name, mtime)
    stats = meta.get("qualification_files", {})
    if stats:
        cache_file = durable / "campaign/archive-watcher/guest-qualification-stats.json"
        cache = read(cache_file) if cache_file.is_file() else {}
        changes = [
            name
            for name, st in stats.items()
            if not (
                cache.get(name, {}).get("stat") == st
                and (durable / name).is_file()
                and (durable / name).stat().st_size == st[0]
            )
        ]
        for name in changes:
            safe_name(name)
            require(
                name.startswith("qualification/") or name == "campaign/coverage-exceptions.json",
                "Unenrolled qualification file",
            )
        changes.sort(key=lambda name: (name == "qualification/guest-and-qualification.tar.zst", name))
        for start in range(0, len(changes), 128):
            hashes = guest.hash_paths(changes[start : start + 128])
            for name in changes[start : start + 128]:
                sha = hashes[name]
                if name == "qualification/guest-and-qualification.tar.zst":
                    if not (durable / "qualification/final-guest-handoff.json").exists():
                        continue
                    receive_final(durable, guest, sha, stats[name][0], meta.get("compact_ready"))
                else:
                    fetch(durable, guest, name, sha, stats[name][0], mutable=name == "campaign/coverage-exceptions.json")
                cache[name] = {"stat": stats[name], "sha256": sha}
        put(cache_file, cache)
    if meta.get("observer_files"):
        observer_copy(durable, guest, meta["observer_files"])
    if idx is None and supplement is None:
        return 0, "waiting for guest publication"
    if supplement:
        files = supplement["files"]
        for key in sorted(files, key=lambda name: (name == "campaign/coverage-exceptions.json", name)):
            safe_name(key)
            require(
                key.startswith(
                    (
                        "qualification/",
                        "campaign/qualification/",
                        "campaign/length-failure-evidence/",
                        "campaign/star-failure-evidence/",
                        "campaign/failure-evidence/",
                        "campaign/guest-handoff/",
                    )
                )
                or key
                in (
                    "campaign/coverage-exceptions.json",
                    "campaign/driver-state.json",
                    "campaign/guest-completion.json",
                ),
                f"Unexpected auxiliary evidence target {key}",
            )
            if key == "qualification/guest-and-qualification.tar.zst":
                final_pointer = durable / "qualification/final-guest-handoff.json"
                require(final_pointer.exists(), "Final guest pointer must be mirrored before the raw handoff")
                receive_final(durable, guest, files[key], read(final_pointer)["archive_bytes"], meta.get("compact_ready"))
            else:
                fetch(durable, guest, key, files[key], mutable=key in ("campaign/coverage-exceptions.json", "campaign/driver-state.json"))
        put(durable / "campaign/archive-watcher/guest-evidence-index.json", supplement)
    return count, "guest index read" if idx is not None else "waiting for guest replay index"


def pull_replays(durable, guest, idx):
    storage_deferred = {}
    record = durable / "campaign/archive-watcher/awaiting-transfer-space.json"

    def save_blocked():
        put(record, {"schema_version": 1, "utc": utc(), "attempts": storage_deferred})

    cells = {c["run_id"] for c in enrolled(durable)}
    count = 0
    for kind, rows in (
        ("attempts", idx["verified_measured_attempts"]),
        ("partial-attempts", idx["failed_attempts"]),
    ):
        for row in rows:
            aid = row["attempt_id"]
            rid = row["run_id"]
            require(
                rid in cells
                and re.fullmatch(re.escape(rid) + r"-m\d+", aid)
                and row["archive"] == f"{kind}/{aid}/raw.tar.zst",
                "Guest archive path or run ID is outside parallel campaign enrollment",
            )
            prefix = f"{kind}/{aid}"
            if kind == "attempts":
                local_receipt = durable / "summaries" / aid / "receipt.json"
            else:
                local_receipt = durable / prefix / "receipt.json"
            if local_receipt.is_file():
                previous = read(local_receipt)
                require(
                    previous["archive_sha256"] == row["archive_sha256"]
                    and previous["compressed_bytes"] == row["compressed_bytes"],
                    f"Guest archive diverged from independently retained pack {aid}",
                )
                if kind == "attempts":
                    require(
                        previous.get("source_audit_sha256") == row.get("source_audit_sha256"),
                        "Remote engine seal changed",
                    )
                continue
            raw = durable / row["archive"]
            part = raw.parent / f".pull-{row['archive_sha256']}.part"
            present = raw.stat().st_size if raw.is_file() else part.stat().st_size if part.is_file() else 0
            needed = max(0, row["compressed_bytes"] - present)
            free = shutil.disk_usage(durable).free
            if needed > free:
                storage_deferred[aid] = {
                    "additional_pack_bytes": needed,
                    "available_bytes": free,
                    "guest_archive": row["archive"],
                }
                continue
            if kind == "attempts":
                require(
                    row["source_audit"] == prefix + "/source-audit.json", "Noncanonical source audit location"
                )
                scored_transfer(durable, guest, row)
                save_blocked()
                return count + 1
            else:
                fetch(durable, guest, row["archive"], row["archive_sha256"], row["compressed_bytes"])
                fetch(durable, guest, prefix + "/members.json", row["member_hashes_sha256"])
                fetch(durable, guest, prefix + "/source-failure.json", row["failure_marker_sha256"])
                put(durable / prefix / "spool-receipt.json", row)
            count += 1
    save_blocked()
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--durable", type=Path, required=True)
    a = p.parse_args()
    dest = a.durable.resolve()
    path = dest / "campaign/archive-watcher"
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".pull.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        status = {"utc": utc(), "received_new_packs": 0}
        try:
            config = read(a.config) if a.config.is_file() else {}
            if not config or not (Path(config["stage"]) / "placement.json").is_file():
                status["state"] = "waiting for parallel campaign placement"
            else:
                n, state = sync(dest, Guest(config, dest))
                status.update(received_new_packs=n, state=state)
        except TimedPhase as exc:
            status.update(state="waiting for GPU timing lock", detail=str(exc))
        except TransferSpace as exc:
            status.update(state="waiting for local archive space", detail=str(exc))
        except Exception as exc:
            status.update(state="pull error", error=f"{type(exc).__name__}: {exc}")
        put(path / "pull-status.json", status)
        out = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("star_watch.py")),
                "--engine",
                str(a.engine),
                "--durable",
                str(dest),
            ]
        )
        if out.returncode == 0:
            from star_nfs import publish
            from star_pair import publish as publish_pair

            from star_rank_joins import publish as publish_joins

            publish(dest)
            publish_pair(dest)
            publish_joins(dest)
        print(json.dumps(status), flush=True)
        return out.returncode or int("error" in status)


if __name__ == "__main__":
    raise SystemExit(main())
