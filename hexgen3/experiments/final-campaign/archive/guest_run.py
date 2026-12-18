"""Run token-checked warmup, witness empty queues, await the coordinator gate, then replay."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import aiohttp
from hexgen2.comparison_client import generate_request, validate_completion
from replay import read_response
from common import TIMEOUT_S, VERSION, digest, dump, load_case, record, records


def stamp(identity, event, **values):
    return {**identity, "event": event, "utc_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(), **values}


async def wait_gate(path, identity):
    while not path.exists():
        await asyncio.sleep(.25)
    value = json.loads(path.read_text())
    if any(value.get(k) != identity[k] for k in ("run_id", "attempt_id")):
        raise ValueError(f"Gate identifies another run or attempt: {path}")
    return value


async def witness(session, urls, identity, phase, stream, wait_s):
    end = time.monotonic() + wait_s
    while True:
        observed = []
        for url in urls:
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                    data = await response.json()
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}: {data}")
                    if "pending_unfinished" in data:
                        value = data["pending_unfinished"]
                        healthy = data.get("ready") is True and not data.get("errors")
                        metric = "pending_unfinished"
                    elif "load" in data:
                        value = data["load"]
                        healthy = True
                        metric = "sglang_scheduler_token_load"
                    else:
                        raise ValueError(f"No active-work counter: {data}")
                    # SGLang's pinned get_load includes occupied KV and waiting token counts.
                    unfinished_ids = data.get("pending_unfinished_ids")
                    observed.append({"url": url, "raw": data, "metric": metric, "value": value,
                                     "outstanding_ids": unfinished_ids,
                                     "outstanding_ids_unavailable": None if unfinished_ids is not None else "endpoint exposes counter only",
                                     "empty": type(value) in (int, float) and value == 0 and healthy})
            except Exception as error:
                observed.append({"url": url, "empty": None, "error": f"{type(error).__name__}: {error}"})
        entry = stamp(identity, "queue_probe", phase=phase, statuses=observed,
                      all_empty=all(v["empty"] is True for v in observed))
        record(stream, entry)
        if entry["all_empty"] or time.monotonic() >= end:
            return entry
        await asyncio.sleep(1)


async def run(args):
    case, _, _ = load_case(args.case)
    lifecycle = args.attempt_dir / "lifecycle"
    lifecycle.mkdir(parents=True, exist_ok=True)
    identity = {"schema_version": VERSION, "run_id": args.run_id, "attempt_id": args.attempt_id}
    with (lifecycle / "guest-run.pid").open("x") as pidfile:
        pidfile.write(str(os.getpid()) + "\n")
    shutil.copyfile(args.warmup_trace, lifecycle / "warmup-trace.jsonl")
    shutil.copyfile(args.reference, lifecycle / "warmup-reference.json")
    inputs = records(args.warmup_trace)
    ref = json.loads(args.reference.read_text())
    ids = [row["id"] for row in inputs]
    if len(ids) != 3 or len(set(ids)) != 3 or not isinstance(ref, dict) or set(ids) - ref.keys():
        raise ValueError("Provide three distinct warmup prompts and a matching same-precision reference map")
    for row in inputs:
        if len(ref[row["id"]]) != row["max_new_tokens"]:
            raise ValueError(f"Reference length mismatch: {row['id']}")
    if args.status_url:
        urls = args.status_url
    elif args.request_format == "hexgen2":
        urls = [url.rstrip("/") + "/health" for url in args.endpoint]
    else:
        raise ValueError("H3 needs --status-url for the direct prefill and decode attention /get_load endpoints")
    child = None
    supervisor = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, supervisor.cancel)
    with (lifecycle / "guest-events.jsonl").open("x") as events:
        record(events, stamp(identity, "guest_start", command=sys.argv, case_id=case["case_id"],
                             warmup_trace_sha256=digest(args.warmup_trace), reference_sha256=digest(args.reference),
                             status_urls=urls))
        try:
            async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=TIMEOUT_S)) as session:
                if args.warmup_gate:
                    await wait_gate(args.warmup_gate, identity)
                start = stamp(identity, "warmup_start", phase="warmup")
                record(events, start)
                for i, row in enumerate(inputs):
                    rid = "warmup-" + row["id"]
                    endpoint = args.endpoint[i % len(args.endpoint)].rstrip("/")
                    request = generate_request(args.request_format, rid, row["input_ids"], row["max_new_tokens"])
                    if args.request_format == "sglang" and not args.buffered:
                        request["stream"] = True
                    record(events, stamp(identity, "warmup_submit", phase="warmup", request_id=rid,
                                         endpoint=endpoint, payload=request))
                    async with session.post(endpoint + "/generate", json=request) as response:
                        observer = {"identity": {**identity, "phase": "warmup", "request_id": rid},
                                    "first_body_byte_offset_s": None, "first_token_offset_s": None,
                                    "last_stream_token_offset_s": None, "first_chunk_token_count": None}
                        def since_warmup():
                            return (time.monotonic_ns() - start["monotonic_ns"]) / 1e9
                        data = await read_response(response, observer, since_warmup, events)
                        actual = data.get("token_ids", data.get("output_ids"))
                        expected = ref[row["id"]]
                        record(events, stamp(identity, "warmup_response", phase="warmup", request_id=rid,
                                             http_status=response.status, response=data, expected_token_ids=expected,
                                             matches=actual == expected))
                        validate_completion(args.request_format, response.status, data, len(row["input_ids"]), len(expected))
                        if actual != expected:
                            pos = next((j for j, (a, b) in enumerate(zip(actual, expected)) if a != b), None)
                            raise ValueError(f"Warmup parity failed for {rid} at token {pos}")
                after_warmup = await witness(session, urls, identity, "post_warmup", events, args.queue_wait_s)
                if not after_warmup["all_empty"]:
                    raise ValueError("Could not witness empty queues after matched warmup")
                ready = stamp(identity, "ready_for_gate", warmup_start_utc_ns=start["utc_ns"],
                              warmup_request_ids=["warmup-" + i for i in ids], warmup_count=len(ids),
                              saw_empty=after_warmup["all_empty"])
                dump(lifecycle / "ready-for-gate.json", ready)
                record(events, ready)
                gate = await wait_gate(args.gate, identity)
                record(events, stamp(identity, "gate_opened", gate=gate))
                before = await witness(session, urls, identity, "immediately_before_replay", events, args.queue_wait_s)
                if not before["all_empty"]:
                    raise ValueError("Could not witness empty queues at timing gate")
                command = [sys.executable, str(Path(__file__).with_name("replay.py")), "--case", str(args.case),
                           "--output", str(args.attempt_dir / "client"), "--run-id", args.run_id,
                           "--attempt-id", args.attempt_id, "--request-format", args.request_format]
                for url in args.endpoint:
                    command.extend(["--endpoint", url])
                if args.buffered:
                    command.append("--buffered")
                with (lifecycle / "client-console.log").open("xb") as log:
                    child = await asyncio.create_subprocess_exec(*command, stdout=log, stderr=log)
                    (lifecycle / "measured-client.pid").write_text(f"{child.pid}\n")
                    record(events, stamp(identity, "measured_start", child_pid=child.pid, command=command))
                    code = await child.wait()
                    record(events, stamp(identity, "measured_finished", returncode=code))
                drained = await witness(session, urls, identity, "post_client_server_drain", events, args.server_drain_s)
                dump(lifecycle / "server-drain.json", drained)
                if code != 0:
                    raise RuntimeError(f"Client exit {code}")
            status = stamp(identity, "guest_complete", status="success")
        except BaseException as error:
            status = stamp(identity, "guest_failed", status="failed", error=f"{type(error).__name__}: {error}")
            if child and child.returncode is None:
                child.terminate()
                await child.wait()
            raise
        finally:
            record(events, status)
            dump(lifecycle / "guest-finished.json", status)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("attempt-dir", "case", "warmup-trace", "reference", "gate"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--warmup-gate", type=Path, help="Optional second file to start warmup after samplers attach")
    p.add_argument("--run-id", required=True)
    p.add_argument("--attempt-id", required=True)
    p.add_argument("--request-format", choices=("hexgen2", "sglang"), required=True)
    p.add_argument("--endpoint", action="append", required=True)
    p.add_argument("--status-url", action="append", help="Active-work probe; use both prefill and attention /get_load for H3")
    p.add_argument("--queue-wait-s", type=float, default=60)
    p.add_argument("--server-drain-s", type=float, default=240)
    p.add_argument("--buffered", action="store_true")
    asyncio.run(run(p.parse_args()))
