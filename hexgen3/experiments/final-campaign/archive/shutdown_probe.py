"""Observe outstanding server work immediately before the coordinator stops workers."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

import aiohttp
from common import VERSION, dump
from guest_run import witness


async def run(args):
    lifecycle = args.attempt_dir / "lifecycle"
    first = json.loads((lifecycle / "guest-events.jsonl").read_text().splitlines()[0])
    identity = {k: first[k] for k in ("schema_version", "run_id", "attempt_id")}
    if identity["schema_version"] != VERSION:
        raise ValueError("Unknown guest lifecycle schema")
    path = lifecycle / "pre-shutdown.json"
    if path.exists():
        raise FileExistsError(path)
    async with aiohttp.ClientSession(trust_env=False) as session:
        status = await witness(session, first["status_urls"], identity, "pre_shutdown", sys.stdout, 0)
    dump(path, status)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attempt-dir", type=Path, required=True)
    asyncio.run(run(p.parse_args()))
