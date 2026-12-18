"""Stream a closed, immutable STAR qualification evidence directory as one pack."""

import os
import re
import shlex
import tempfile
from pathlib import Path

from star_pack import digest, put, require, safe_name, stream_members
from star_verify import read

# Both operations run inside the load generator's shared timing lock. The first
# establishes source digests before a distinct stream traverses the same files.
GUEST_CODE = """import hashlib,json,sys,subprocess,tarfile
from pathlib import Path
base=Path(sys.argv[1]).resolve(strict=True)
rel=sys.argv[2]
root=(base/rel).resolve(strict=True)
assert root.parent == base/'qualification' and root.is_dir() and not root.name.startswith('.')
files=[]
for p in sorted(root.rglob('*')):
    assert not p.is_symlink(), 'Unexpected symlink in closed evidence'
    if p.is_file():files.append(p)
if sys.argv[3]=='hash':
    sums={}
    for p in files:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        sums[str(p.relative_to(root))]=h.hexdigest()
    print(json.dumps(sums))
else:
    with subprocess.Popen(['zstd','-q','-8','-T1','-c'],stdin=subprocess.PIPE) as z:
        with z.stdin:
            with tarfile.open(fileobj=z.stdin,mode='w|',format=tarfile.PAX_FORMAT) as tf:
                for p in files:
                    info=tarfile.TarInfo(str(p.relative_to(root)))
                    info.size=p.stat().st_size
                    info.mode=p.stat().st_mode & 0o777
                    with p.open('rb') as f:tf.addfile(info,f)
        assert z.wait()==0, 'Failed qualification compression'
"""


def copy_directory(durable, guest, base, name, mtime):
    safe_name(name)
    require(re.fullmatch(r"qualification/[^/.][^/]*", name), "Unexpected qualification directory")
    dest = durable / name
    require(dest.resolve().is_relative_to(durable.resolve()), "Qualification destination escaped archive")
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "capsule-receipt.json"
    pack = dest / "raw.tar.zst"
    if receipt.is_file():
        r = read(receipt)
        require(
            r["source_dir_mtime_ns"] == mtime
            and r["compressed_bytes"] == pack.stat().st_size
            and digest(dest / "member-hashes.json") == r["member_hashes_sha256"],
            "Closed qualification capsule changed",
        )
        return
    import json
    import subprocess

    cmd = ["python3", "-c", GUEST_CODE, base, name]
    hashes = json.loads(
        guest.invoke(shlex.join([*cmd, "hash"]), shared=True, stdout=subprocess.PIPE, timeout=1800).stdout
    )
    require(
        hashes and all(safe_name(k) and re.fullmatch("[a-f0-9]{64}", v) for k, v in hashes.items()),
        "Invalid qualification source inventory",
    )
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as f:
        tmp = Path(f.name)
        try:
            guest.invoke(shlex.join([*cmd, "pack"]), shared=True, stdout=f, timeout=3600)
            f.flush()
            os.fsync(f.fileno())
            actual, _, sizes = stream_members(tmp)
            require(
                actual == hashes, "Qualification readback differs from independently enumerated source bytes"
            )
            os.replace(tmp, pack)
        finally:
            tmp.unlink(missing_ok=True)
    put(dest / "member-hashes.json", hashes)
    put(
        receipt,
        {
            "schema_version": 1,
            "status": "verified",
            "source_dir": name,
            "source_dir_mtime_ns": mtime,
            "files": len(hashes),
            "archive": pack.relative_to(durable).as_posix(),
            "archive_sha256": digest(pack),
            "logical_bytes": sum(sizes.values()),
            "compressed_bytes": pack.stat().st_size,
            "member_hashes_sha256": digest(dest / "member-hashes.json"),
        },
    )


def rebuild_capsules(durable):
    receipts = []
    for p in sorted((durable / "qualification").glob("*/capsule-receipt.json")):
        r = read(p)
        pack = durable / r["archive"]
        hashes = read(p.parent / "member-hashes.json")
        require(digest(pack) == r["archive_sha256"], "Qualification pack digest changed")
        actual, _, sizes = stream_members(pack)
        require(
            actual == hashes
            and len(sizes) == r["files"]
            and sum(sizes.values()) == r["logical_bytes"]
            and digest(p.parent / "member-hashes.json") == r["member_hashes_sha256"],
            "Qualification capsule readback differs",
        )
        receipts.append(
            {"path": p.relative_to(durable).as_posix(), "sha256": digest(p), "files": len(hashes)}
        )
    return receipts


def validate_final_handoff(durable, slice_ids, unpublished_compact=False):
    """Cross-check the guest's outer seal, enclosed handoff and final inventory checksums, without extraction."""
    import hashlib
    import json
    import subprocess
    import tarfile
    from pathlib import PurePosixPath

    directory = durable / "qualification"
    pointer = directory / "final-guest-handoff.json"
    if not pointer.is_file():
        return {"status": "unavailable", "reason": "The final guest reconciliation pointer was not retained."}
    h = read(pointer)
    require(
        h["archive"] == "guest-and-qualification.tar.zst"
        and h["status"] == "guest_evidence_complete"
        and (not slice_ids or h["slice_id"] in slice_ids),
        "Guest handoff has the wrong allocation or status",
    )
    pack = directory / h["archive"]
    import sys
    from contextlib import ExitStack
    from star_compact import DIRECTORY

    use_compact = not pack.is_file()
    representation = DIRECTORY if use_compact else "standalone"
    if use_compact:
        marker = durable / DIRECTORY / "receipt.json"
        if not unpublished_compact:
            receipt = read(marker)
            require(receipt["status"] == "verified" and receipt["archive_sha256"] == h["archive_sha256"]
                    and receipt['pointer_sha256'] == digest(pointer)
                    and receipt['ready_sha256'] == digest(durable / DIRECTORY / 'ready.json'),
                    "Compact verification receipt changed")
        require(h.get("compression", {}).get("uncompressed_tar_sha256"), "Compact final handoff needs an original tar digest")
    else:
        require(pack.stat().st_size == h["archive_bytes"] and digest(pack) == h["archive_sha256"],
                "Final guest pack differs from handoff")
    hashes = {}
    content = {}
    handoff_member = safe_name(h["handoff_member"])
    tar_hash = hashlib.sha256()
    tar_size = 0
    with ExitStack() as stack:
        source = None
        if use_compact:
            source = stack.enter_context(subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("star_compact.py")), "export", str(durable)],
                stdout=subprocess.PIPE))
        command = ["zstd", "-qdc"] + ([] if use_compact else [str(pack)])
        proc = stack.enter_context(subprocess.Popen(command, stdin=source.stdout if source else None,
                                                   stdout=subprocess.PIPE))
        if source:
            source.stdout.close()
        class TarDigest:
            def read(self, n=-1):
                nonlocal tar_size
                data = proc.stdout.read(n)
                tar_hash.update(data)
                tar_size += len(data)
                return data
        stream_reader = TarDigest()
        try:
            with tarfile.open(fileobj=stream_reader, mode="r|") as tar:
                for item in tar:
                    name = safe_name(item.name)
                    require(
                        name not in hashes and name.startswith("engine/"),
                        "Unexpected or duplicate guest-pack path",
                    )
                    if item.islnk():
                        require(item.linkname in hashes, "Hard-link target absent from retained guest pack")
                        hashes[name] = hashes[item.linkname]
                        if item.linkname in content:
                            content[name] = content[item.linkname]
                        continue
                    require(item.isfile(), "Unexpected special-file member in final guest pack")
                    stream = tar.extractfile(item)
                    sha = hashlib.sha256()
                    if name == handoff_member or (
                        name.startswith("engine/guest-closeout-") and name.endswith("/SHA256.json")
                    ):
                        data = stream.read()
                        sha.update(data)
                        content[name] = json.loads(data)
                    else:
                        for part in iter(lambda: stream.read(1024 * 1024), b""):
                            sha.update(part)
                    hashes[name] = sha.hexdigest()
            while stream_reader.read(512 * 1024):
                pass
        except BaseException:
            proc.kill()
            if source:
                source.kill()
            raise
        finally:
            proc.stdout.close()
        require(proc.wait() == 0, "Final compressed stream did not validate")
        if source:
            require(source.wait() == 0, "Reconstructed compressed-file SHA-256 failed")
    if h.get("compression"):
        require(tar_hash.hexdigest() == h["compression"]["uncompressed_tar_sha256"] and
                tar_size == h["compression"]["uncompressed_tar_bytes"], "Original uncompressed final tar differs")
    inner = content[handoff_member]
    require(
        inner["status"] == "guest_evidence_complete"
        and inner["fleet"] == "STAR"
        and inner["slice_id"] == h["slice_id"],
        "Enclosed reconciliation differs from the named allocation",
    )
    engine_root = PurePosixPath(h["original_controller_root"])
    manifest = "engine/" + str(PurePosixPath(inner["checksums"]).relative_to(engine_root))
    child_hashes = content[manifest]
    for child, sha in child_hashes.items():
        require(
            hashes[str(PurePosixPath(manifest).parent / safe_name(child))] == sha,
            "Enclosed closeout checksums disagree",
        )
    roles = inner["inactive_guest_process_checks"]
    require(
        set(roles) == {"prefill-1", "decode-1", "decode-2", "loadgen"}
        and all(v["idle"] for v in roles.values()),
        "STAR guest idle reconciliation is missing or incomplete",
    )
    return {
        "status": "verified",
        "slice_id": h["slice_id"],
        "archive": (DIRECTORY + "/ready.json") if use_compact else pack.relative_to(durable).as_posix(),
        "representation": representation,
        "uncompressed_tar_sha256": tar_hash.hexdigest(),
        "uncompressed_tar_bytes": tar_size,
        "archive_sha256": h["archive_sha256"],
        "guest_handoff_member": handoff_member,
        "guest_handoff_sha256": hashes[handoff_member],
        "regular_and_hardlinked_members": len(hashes),
        "verified_final_inventory_members": len(child_hashes),
        "working_attempt_ids": sorted(PurePosixPath(path).name for path in inner.get("working_attempts", [])),
        "guest_regular_files": {node: v["guest_regular_files"] for node, v in roles.items()},
    }
