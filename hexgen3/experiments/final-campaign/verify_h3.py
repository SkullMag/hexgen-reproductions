"""Apply the GPU-side patch series in a disposable checkout. No CUDA required."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
FIGURE = HERE.parent / "fabric-figure6-qwen"
FOUR = FIGURE / "fabric/four-gpu"
REVISION = "efa3ed99e4337e5443f5fe4ee8c2fb2c29076de7"
ORIGIN = "https://github.com/Relaxed-System-Lab/HexGen-3.git"
EXPECTED = {
    "disaggregation/mini_lb.py": "d71be8cef0481f828b5a0106332cffa697e1fb3b4f527546b98e7fc066dca758",
    "models/qwen2_moe.py": "b0b44b98eaa8851fba78aa5e131781298a901ac0dceef2573a8ac921838c1c4c",
}


def verify(checkout):
    with tempfile.TemporaryDirectory() as tmp:

        def git(*args):
            subprocess.run(["git", "-C", tmp, *args], check=True)

        git("init", "-q")
        git("fetch", "--quiet", "--depth=1", str(checkout or ORIGIN), REVISION)
        git("checkout", "-q", "--detach", REVISION)
        git("apply", "--unidiff-zero", FIGURE / "openr1-cern/qwen-shared-expert.patch")
        for patch in (
            HERE / "engine/h3-trace.patch",
            FOUR / "h3-unsplit-trace.patch",
            FOUR / "h3-wire-expert-events.patch",
            FOUR / "h3-turing-native-moe.patch",
            HERE / "engine/h3-stream-prefill-lifetime.patch",
        ):
            git("apply", patch)
        for path, expected in EXPECTED.items():
            source = Path(tmp) / "runtime/python/sglang/srt" / path
            if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected patched H3 source in {path}")
        print(f"Verified H3 {REVISION} and the fixed streaming patch series")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkout",
        type=lambda v: Path(v).resolve(),
        help="Local git checkout containing the pinned upstream commit",
    )
    verify(parser.parse_args().checkout)
