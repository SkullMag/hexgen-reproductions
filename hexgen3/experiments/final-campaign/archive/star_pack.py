"""Compress and independently reread STAR evidence without a second raw directory."""

import hashlib
import json
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def put(path, obj):
    atomic_bytes(path, (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def safe_name(name):
    path = PurePosixPath(name)
    require(
        str(path) == name
        and not path.is_absolute()
        and ".." not in path.parts
        and name != "."
        and "\x00" not in name,
        f"Unsafe archive member {name!r}",
    )
    return name


def checksum_map(data):
    sums = {}
    for line in data.decode().splitlines():
        digest, name = line.split("  ", 1)
        require(re.fullmatch("[a-f0-9]{64}", digest) and name not in sums, f"Invalid checksum line {name}")
        sums[safe_name(name)] = digest
    return sums


def package(source, destination):
    """Atomic compression. The caller must use readback before issuing a receipt."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".packing-", delete=False) as raw:
        tmp = Path(raw.name)
        try:
            with subprocess.Popen(["zstd", "-q", "-8", "-T1", "-c"], stdin=subprocess.PIPE, stdout=raw) as z:
                with z.stdin:
                    with tarfile.open(fileobj=z.stdin, mode="w|", format=tarfile.PAX_FORMAT) as tar:
                        for path in sorted(source.rglob("*")):
                            require(not path.is_symlink(), f"Source contains symlink {path}")
                            if path.is_dir():
                                continue
                            require(path.is_file(), f"Unexpected special file {path}")
                            info = tarfile.TarInfo(safe_name(path.relative_to(source).as_posix()))
                            info.size = path.stat().st_size
                            info.mode = path.stat().st_mode & 0o777
                            with path.open("rb") as f:
                                tar.addfile(info, f)
                require(z.wait() == 0, "zstd compression failed")
            raw.flush()
            os.fsync(raw.fileno())
            os.replace(tmp, destination)
        finally:
            tmp.unlink(missing_ok=True)


def stream_members(path, json_paths=(), rows=None):
    """Hash every uncompressed byte; optionally decode named JSON and selected JSONL."""
    sums, values, byte_counts = {}, {}, {}
    with subprocess.Popen(["zstd", "-q", "-d", "-c", str(path)], stdout=subprocess.PIPE) as z:
        try:
            with tarfile.open(fileobj=z.stdout, mode="r|") as tar:
                for entry in tar:
                    name = safe_name(entry.name)
                    require(entry.isfile() and name not in sums, f"Repeated or nonregular member {name}")
                    sha = hashlib.sha256()
                    payload = tar.extractfile(entry)
                    if name == "SHA256SUMS" or name in json_paths:
                        data = payload.read()
                        sha.update(data)
                        values[name] = data if name == "SHA256SUMS" else json.loads(data)
                    elif rows is not None and (callback := rows(name)) is not None:
                        for line in payload:
                            sha.update(line)
                            callback(json.loads(line))
                    else:
                        for block in iter(lambda: payload.read(512 * 1024), b""):
                            sha.update(block)
                    sums[name] = sha.hexdigest()
                    byte_counts[name] = entry.size
            # tar can stop at its EOF marker before zstd verifies the final frame checksum.
            while z.stdout.read(512 * 1024):
                pass
        except BaseException:
            z.kill()
            raise
        finally:
            z.stdout.close()
        require(z.wait() == 0, "Compressed stream failed integrity check")
    return sums, values, byte_counts


def check_seal(sums, values, source_seal_sha=None):
    seal = values["SHA256SUMS"]
    expected = checksum_map(seal)
    actual = {k: v for k, v in sums.items() if k != "SHA256SUMS"}
    require(
        actual == expected,
        f"Archive file hashes differ from seal: {sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))[:6]}",
    )
    if source_seal_sha:
        require(sums["SHA256SUMS"] == source_seal_sha, "Durable bytes differ from engine's sealed file list")
    return sums["SHA256SUMS"]
