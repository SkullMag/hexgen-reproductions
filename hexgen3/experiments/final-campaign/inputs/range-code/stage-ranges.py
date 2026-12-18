"""Resume verified, pinned public Qwen shards over the WAN, then share over the slice LAN."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile
import time


REPO = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
REVISION = "ec052fda178e241c7c443468d2fa1db6618996be"
BLOCK = 64 << 20
PART_SIZE = 8 << 20
PORT = 8129


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else manual_sha256(stream)


def manual_sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(PART_SIZE), b""):
        digest.update(block)
    return digest.hexdigest()


def fetch_wan(name, spec, target):
    prefix = next(Path("checkpoint/.cache/huggingface/download").glob(f"*.{spec['sha256']}.incomplete"), None)
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true"
    temporary = target.with_suffix(".assembling")
    with temporary.open("wb") as stream:
        offset = 0
        if prefix is not None:
            with prefix.open("rb") as original:
                for block in iter(lambda: original.read(PART_SIZE), b""):
                    stream.write(block)
                    offset += len(block)
        stream.flush()
        print(name, "using local prefix bytes", offset, flush=True)

        def fetch(start):
            stop = min(start + BLOCK, spec["size"])
            with TemporaryFile() as part:
                result = subprocess.run([
                    "curl", "-fsSL", "--retry", "4", "--max-time", "120", "--range",
                    f"{start}-{stop - 1}", "-o", f"/proc/self/fd/{part.fileno()}",
                    "-w", "%{http_code}", url,
                ], capture_output=True, pass_fds=(part.fileno(),))
                if result.returncode or result.stdout[-3:] != b"206":
                    raise RuntimeError(f"{name} range {start}:{stop} failed with curl {result.returncode}")
                part.seek(0, os.SEEK_END)
                if part.tell() != stop - start:
                    raise RuntimeError(f"{name} range {start}:{stop} returned an invalid size")
                part.seek(0)
                for block in iter(lambda: part.read(PART_SIZE), b""):
                    written = os.pwrite(stream.fileno(), block, start)
                    if written != len(block):
                        raise RuntimeError("short write")
                    start += written
            return stop

        with ThreadPoolExecutor(12) as pool:
            futures = [pool.submit(fetch, start) for start in range(offset, spec["size"], BLOCK)]
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if done % 16 == 0:
                    print(name, f"completed {done}/{len(futures)} additional ranges", flush=True)
    if temporary.stat().st_size != spec["size"] or sha256(temporary) != spec["sha256"]:
        raise RuntimeError(f"{name} failed the pinned size or SHA-256 check")
    temporary.replace(target)


def fetch_lan(name, spec, target, peer):
    url = f"http://{peer}:{PORT}/{name}"
    deadline = time.monotonic() + 45 * 60
    while time.monotonic() < deadline:
        result = subprocess.run(["curl", "-fsS", "-I", "--max-time", "4", url], capture_output=True)
        if result.returncode == 0:
            break
        time.sleep(6)
    else:
        raise RuntimeError(f"Timed out waiting for the peer's verified {name}")
    temporary = target.with_suffix(".peer-transfer")
    subprocess.run(["curl", "-fsS", "--retry", "4", "--max-time", "240", "-o", temporary, url], check=True)
    if temporary.stat().st_size != spec["size"] or sha256(temporary) != spec["sha256"]:
        raise RuntimeError(f"{name} failed verification after the direct slice transfer")
    temporary.replace(target)


def main(node_ip, mode):
    manifest = json.loads(Path("range-input.json").read_text())
    directory = Path("checkpoint")
    published = Path("range-published")
    published.mkdir(exist_ok=True)
    for name, spec in manifest.items():
        owner = spec["download_on"]
        if (owner == node_ip) != (mode == "wan"):
            continue
        target = directory / name
        if not target.exists() or target.stat().st_size != spec["size"] or sha256(target) != spec["sha256"]:
            if mode == "wan":
                fetch_wan(name, spec, target)
            else:
                fetch_lan(name, spec, target, owner)
        if mode == "wan":
            link = published / name
            if not link.exists():
                link.symlink_to(target.resolve())
        print(mode, "verified", name, spec["size"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
