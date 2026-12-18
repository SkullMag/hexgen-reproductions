"""Load the ordinary qualification observer and the per-attempt STAR/B weight split."""
import os
from pathlib import Path
import runpy
if os.environ.get("HEXGEN_OOM_DIR"):
    runpy.run_path(str(Path(__file__).resolve().parents[1]/"oom-hook"/"sitecustomize.py"),run_name="_campaign_oom_startup")
from star_ffn_shard import install
install()
