"""Seal the initial GPU link probe, eager outputs and role mapping independently of scored attempts."""

import argparse
import fcntl
import os
from pathlib import Path
import tempfile
from stage import read, save, base


def snapshot(root):
    lock = (root / "engine/timing.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    for assignment in ("A", "B"):
        stage = root / "engine" / ("stage-" + assignment)
        for category, label in (
            ("native-transport", "STAR-calibrated-FP16-links"),
            ("reference", "STAR-eager-FP16-reference"),
            ("stepmesh", "STAR-stepmesh-FP16"),
        ):
            receipt = stage / (label + "-passed.json")
            if not receipt.exists():
                continue
            dest = root / "archive/qualification" / (assignment + "-" + category)
            if dest.is_dir():
                continue
            binding = read(receipt)
            if binding["slice_id"] != read(stage / "placement.json")["slice_id"] or binding[
                "result_sha256"
            ] != base.digest(Path(binding["result"])):
                raise ValueError("Stale calibration evidence: " + label)
            source = stage / binding["attempt_id"]
            if not source.is_dir():
                raise ValueError("No raw calibration attempt for " + label)
            tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix="." + dest.name + "-"))
            candidates = [
                (p, Path("source") / p.relative_to(source))
                for p in source.rglob("*")
                if p.is_file() and not p.is_symlink()
            ]
            candidates.extend(
                (p, Path(name))
                for p, name in (
                    (receipt, "source-receipt.json"),
                    (Path(binding["result"]), "result.json"),
                    (stage / "placement.json", "placement.json"),
                )
            )
            hashes = {}
            for p, name in candidates:
                if p.name in ("known_hosts", "ssh_config", "ssh_key"):
                    continue
                target = tmp / name
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(p, target)
                hashes[str(name)] = base.digest(target)
            save(
                tmp / "capture.json",
                dict(
                    schema_version=1,
                    assignment=assignment,
                    category=category,
                    slice_id=binding["slice_id"],
                    attempt_id=binding["attempt_id"],
                    files_sha256=hashes,
                ),
            )
            tmp.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    snapshot(p.parse_args().root)
