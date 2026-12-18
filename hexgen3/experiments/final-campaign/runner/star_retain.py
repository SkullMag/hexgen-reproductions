"""Seal qualification, calibration, operational and previously uncollected STAR guest evidence."""

from pathlib import Path
import hashlib
import os
import subprocess
import tarfile
import tempfile
import time

from stage import read, save


def retain(campaign):
    engine = campaign.engine
    dest = campaign.durable / "qualification"
    dest.mkdir(exist_ok=True)
    receipt = dest / "final-guest-handoff.json"
    if receipt.exists():
        result = read(receipt)
        if result["slice_id"] != campaign.sid:
            return False
        return True
    existing = sorted(engine.glob("guest-handoff-*.json"))
    if existing:
        handoff = existing[-1]
    else:
        ident = str(time.time_ns())
        output = engine / ("guest-closeout-" + ident)
        handoff = engine / ("guest-handoff-" + ident + ".json")
        script = Path(__file__).resolve().parent.parent / "engine/final_guest_collection.py"
        campaign.run(
            "final-guest-collection",
            [
                campaign.py,
                script,
                "--stage",
                campaign.stage("A"),
                "--working",
                campaign.attempts,
                "--global-lock",
                campaign.timelock,
                "--output",
                output,
                "--handoff",
                handoff,
            ],
        )
    state = read(handoff)
    if state["slice_id"] != campaign.sid or state["status"] != "guest_evidence_complete":
        raise ValueError("Incomplete guest inventory")
    target = dest / "guest-and-qualification.tar.zst"
    compression = pack_evidence(engine, target)
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    save(
        receipt,
        dict(
            schema_version=1,
            slice_id=campaign.sid,
            status=state["status"],
            archive=target.name,
            archive_bytes=target.stat().st_size,
            archive_sha256=digest,
            compression=compression,
            handoff_member="engine/" + handoff.name,
            original_controller_root=str(engine),
            utc_ns=time.time_ns(),
        ),
    )
    return True


def pack_evidence(engine, target, parts=None):
    """Choose the smaller lossless encoding of the same standard tar stream."""
    exclude = {"known_hosts", "authorized_keys", "ssh_config", "token.json"}
    if parts is None:
        parts = [
            p
            for p in engine.iterdir()
            if p.name not in ("attempts", "active.json")
            and (p.is_dir() or p.suffix in (".json", ".log", ".jsonl"))
        ]
    flags = {"original": ["-T2", "-3"], "long_window": ["-T2", "-15", "--long=27"]}
    with tempfile.TemporaryDirectory(prefix=".packing-", dir=target.parent) as scratch:
        work = Path(scratch)
        raw = work / "members.tar"
        with tarfile.open(raw, mode="w") as t:
            for source in sorted(parts):
                entries = source.rglob("*") if source.is_dir() else [source]
                for path in sorted(entries):
                    if (
                        path.is_file()
                        and not path.is_symlink()
                        and path.name not in exclude
                        and not set(path.parts).intersection(("__pycache__", "private", ".git"))
                    ):
                        t.add(path, "engine/" + str(path.relative_to(engine)), recursive=False)
        with raw.open("rb") as stream:
            raw_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        sizes = {}
        for name, args in flags.items():
            candidate = work / (name + ".zst")
            subprocess.run(["zstd", *args, "-q", str(raw), "-o", str(candidate)], check=True)
            with subprocess.Popen(
                ["zstd", "-q", "-d", "-c", str(candidate)], stdout=subprocess.PIPE
            ) as reader:
                rebound = hashlib.file_digest(reader.stdout, "sha256").hexdigest()
                if reader.wait() != 0 or rebound != raw_digest:
                    raise ValueError("Standard zstd reader did not reproduce the source tar: " + name)
            sizes[name] = candidate.stat().st_size
        best = min(sizes, key=sizes.get)
        os.replace(work / (best + ".zst"), target)
        return dict(
            zstd_version=subprocess.check_output(["zstd", "--version"], text=True).strip(),
            flags=flags,
            candidate_bytes=sizes,
            selected=best,
            uncompressed_tar_bytes=raw.stat().st_size,
            uncompressed_tar_sha256=raw_digest,
            verified_with="zstd -q -d -c",
        )
