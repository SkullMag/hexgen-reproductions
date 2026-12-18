"""Retain pilot diagnostics without inferring failures from missing measurements."""

import hashlib
import json
import os
import re
import tarfile
import time

OOM = re.compile(
    rb"(?:CUDA out of memory|cudaErrorMemoryAllocation|CUDA error: out of memory|torch(?:\.cuda)?\.OutOfMemoryError:)",
    re.I,
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    temp = path.with_suffix(f".tmp-{time.time_ns()}")
    temp.parent.mkdir(parents=True, exist_ok=True)
    with temp.open("x") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def diagnose(capsule):
    """Only actual qualification replies or runtime exceptions establish a functional failure."""
    source = capsule / "source"
    mismatches = []
    for path in source.rglob("qualification/reply-*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("first_divergence") and row.get("output_ids"):
                mismatches.append((path, row))
    if mismatches:
        path, row = mismatches[0]
        return (
            "mismatch",
            f"{path.relative_to(source)}: {row['id']} first divergent token {row['first_divergence']}",
        )

    def runtime_line(lines):
        return next((line.decode(errors="replace").strip()[:500] for line in lines if OOM.search(line)), None)

    for path in sorted(source.rglob("*.tgz")):
        if not any(part.startswith("capture-") for part in path.parts):
            continue
        try:
            with tarfile.open(path, "r|*") as stream:
                for member in stream:
                    if not member.isfile() or not member.name.endswith(".log"):
                        continue
                    match = runtime_line(stream.extractfile(member))
                    if match:
                        return "oom", f"{path.relative_to(source)}:{member.name}: {match}"
        except (tarfile.TarError, EOFError, OSError):
            continue
    for path in sorted(source.rglob("*.log")):
        with path.open("rb") as stream:
            match = runtime_line(stream)
        if match:
            return "oom", f"{path.relative_to(source)}: {match}"
    # Keep the exact failure log path and message even when the failure is environmental.
    messages = []
    for path in sorted(source.rglob("*.log")):
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 16000))
            lines = stream.read().decode(errors="replace").splitlines()
        for line in reversed(lines):
            if ("Error" in line or "Failed" in line or "Connection " in line) and len(line.strip()) > 4:
                messages.append(f"{path.relative_to(source)}: {line.strip()[:450]}")
                break
    return "unavailable", " | ".join(
        messages[-3:]
    ) or "Controller exited before verified completion; see preserved raw command and guest logs."
