"""Stage and verify the pinned Qwen checkpoint on a GPU worker."""

import argparse
import hashlib
import json
from pathlib import Path

from hexgen2.record import model_identity


def checked_identity(checkpoint, expected):
    names = {path.name for path in checkpoint.iterdir() if path.is_file()}
    expected_weights = {name for name in expected if name.endswith(".safetensors")}
    if not expected.keys() <= names or {name for name in names if name.endswith(".safetensors")} != expected_weights:
        raise ValueError("The checkpoint directory has missing or unexpected files")
    identity = model_identity(checkpoint)
    if any(identity["files"].get(name) != checksum for name, checksum in expected.items()):
        raise ValueError("The checkpoint files do not match the frozen Qwen revision")
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    if args.revision != "ec052fda178e241c7c443468d2fa1db6618996be":
        parser.error("The committed checksums apply only to the pinned Qwen revision")
    root = Path.cwd()
    checkpoint = root / "checkpoint"
    expected = json.loads((root / "checkpoint-sha256.json").read_text())
    try:
        identity = checked_identity(checkpoint, expected)
    except (FileNotFoundError, ValueError):
        from huggingface_hub import snapshot_download

        # local_dir lets the Hub resume partial downloads when staging is retried.
        snapshot_download("Qwen/Qwen1.5-MoE-A2.7B-Chat", revision=args.revision,
                          local_dir=checkpoint, token=False,
                          allow_patterns=["*.json", "*.safetensors", "merges.txt", "README.md", "LICENSE"])
        identity = checked_identity(checkpoint, expected)
    # Both native workers cross-check this source receipt at startup. Hub
    # downloads contain only upstream files, while archived guests had it already.
    origin = checkpoint / "download-source.json"
    if not origin.exists():
        verified_source = {"repo": "Qwen/Qwen1.5-MoE-A2.7B-Chat", "revision": args.revision,
                           "verified_sha256": expected}
        origin.write_text(json.dumps(verified_source, indent=2) + "\n")
        identity["files"][origin.name] = hashlib.sha256(origin.read_bytes()).hexdigest()
        identity["sha256"] = hashlib.sha256(
            json.dumps(identity["files"], sort_keys=True).encode()
        ).hexdigest()
    (root / "checkpoint.identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(identity["sha256"])
