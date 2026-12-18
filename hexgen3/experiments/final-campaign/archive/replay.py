"""Run a frozen open-loop replay on the dedicated CPU VM. Requires aiohttp."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import signal
import socket
import sys
import time

import aiohttp
from hexgen2.comparison_client import generate_request, validate_completion
from common import DRAIN_S, TIMEOUT_S, VERSION, dump, load_case, record


async def read_response(response, row, elapsed, event_stream):
    """Retain body-chunk observations and token-bearing SSE completion events."""
    body = bytearray()
    pending = bytearray()
    tokens = []
    final = None
    is_sse = response.content_type == "text/event-stream"
    saw_done = False
    async for chunk in response.content.iter_any():
        when = elapsed()
        if row["first_body_byte_offset_s"] is None:
            row["first_body_byte_offset_s"] = when
        record(event_stream, {"schema_version": VERSION, "event": "response_body_chunk",
                              **row["identity"], "offset_s": when, "bytes": len(chunk)})
        if not is_sse:
            body.extend(chunk)
            continue
        pending.extend(chunk)
        while b"\n" in pending:
            line, _, remainder = pending.partition(b"\n")
            pending = bytearray(remainder)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                saw_done = True
                continue
            value = json.loads(data)
            final = value
            ids = value.get("output_ids", [])
            meta = value.get("meta_info", {})
            total = meta.get("completion_tokens")
            # The pinned SGLang default sends cumulative IDs, --stream-output sends deltas.
            if total == len(ids) and ids[:len(tokens)] == tokens:
                new = ids[len(tokens):]
            elif total == len(tokens) + len(ids):
                new = ids
            else:
                raise ValueError(f"Inconsistent SSE token count {total} with {len(ids)} IDs")
            tokens.extend(new)
            row["generated_token_ids"] = tokens
            if new:
                row["last_stream_token_offset_s"] = when
                if row["first_token_offset_s"] is None:
                    row["first_token_offset_s"] = when
                    row["first_chunk_token_count"] = len(new)
            record(event_stream, {"schema_version": VERSION, "event": "token_chunk",
                                  **row["identity"], "offset_s": when, "new_token_ids": new,
                                  "cumulative_tokens": len(tokens), "meta_info": meta})
    if is_sse:
        if not saw_done or final is None or pending.strip():
            raise ValueError("Incomplete SSE response")
        return {**final, "output_ids": tokens}
    row["ttft_unavailable"] = "HTTP response contains a single final JSON result"
    return json.loads(body)


async def execute(args):
    case, prompts, offsets = load_case(args.case)
    window = case["window_s"]
    args.output.mkdir(parents=True, exist_ok=False)
    for filename in ("case.json", "trace.jsonl", "arrivals.json"):
        shutil.copyfile(args.case / filename, args.output / filename)
    reference = {"schema_version": VERSION, "run_id": args.run_id, "attempt_id": args.attempt_id,
                 "client_hostname": socket.gethostname(), "timeout_from_scheduled_s": TIMEOUT_S,
                 "max_drain_after_window_s": DRAIN_S, "arrival_window_s": window, "command": sys.argv,
                 "clock": "time.monotonic_ns; offsets measured since origin; body bytes are observed in application reads",
                 "request_format": args.request_format, "routing": "round-robin over endpoint list",
                 "endpoints": args.endpoint, "client_inflight_limit": None,
                 "stream_requested": args.request_format == "sglang" and not args.buffered}
    origin_ns = time.monotonic_ns()
    reference["origin_utc_ns"] = time.time_ns()
    reference["origin_monotonic_ns"] = origin_ns
    reference["origin_read_uncertainty_ns"] = time.monotonic_ns() - origin_ns
    dump(args.output / "clock.json", reference)

    def elapsed():
        return (time.monotonic_ns() - origin_ns) / 1e9

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    written = set()
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                     connector=connector, trust_env=False) as session:
        with (args.output / "requests.jsonl").open("x") as terminals, (args.output / "client-events.jsonl").open("x") as events:
            def init(i, prompt):
                identity = {"run_id": args.run_id, "attempt_id": args.attempt_id, "request_id": prompt["request_id"]}
                return {"schema_version": VERSION, **identity, "identity": identity, "index": i, "prompt_id": prompt["id"],
                        "input_tokens": len(prompt["input_ids"]), "requested_output_tokens": prompt["max_new_tokens"],
                        "endpoint": args.endpoint[i % len(args.endpoint)], "scheduled_offset_s": offsets[i],
                        "submitted_offset_s": None, "headers_received_offset_s": None, "first_body_byte_offset_s": None,
                        "first_token_offset_s": None, "last_stream_token_offset_s": None, "first_chunk_token_count": None,
                        "generated_token_ids": [], "final_response": None, "http_status": None, "error": None}

            async def submit(row, prompt):
                request = generate_request(args.request_format, row["request_id"], prompt["input_ids"], prompt["max_new_tokens"])
                if reference["stream_requested"]:
                    request["stream"] = True
                row["submitted_offset_s"] = elapsed()
                record(events, {"schema_version": VERSION, "event": "submit", **row["identity"],
                                "offset_s": row["submitted_offset_s"], "endpoint": row["endpoint"]})
                async with session.post(row["endpoint"].rstrip("/") + "/generate", json=request) as response:
                    row["http_status"] = response.status
                    row["headers_received_offset_s"] = elapsed()
                    data = await read_response(response, row, elapsed, events)
                    row["final_response"] = data
                    ids = data.get("token_ids", data.get("output_ids", []))
                    row["generated_token_ids"] = ids
                    validate_completion(args.request_format, response.status, data,
                                        row["input_tokens"], row["requested_output_tokens"])
                    if not all(type(t) is int and t >= 0 for t in ids):
                        raise ValueError("Invalid output token IDs")

            def terminal(row, outcome):
                row.pop("identity")
                row["outcome"] = outcome
                row["terminal_offset_s"] = elapsed()
                row["terminal_utc_ns"] = time.time_ns()
                row["actual_output_tokens"] = len(row["generated_token_ids"])
                record(terminals, row)
                written.add(row["request_id"])

            async def one(i, prompt):
                row = init(i, prompt)
                await asyncio.sleep(max(0, offsets[i] - elapsed()))
                remaining = offsets[i] + TIMEOUT_S - elapsed()
                if remaining <= 0:
                    terminal(row, "unsubmitted")
                    return
                try:
                    await asyncio.wait_for(submit(row, prompt), remaining)
                    outcome = "success" if elapsed() <= offsets[i] + TIMEOUT_S else "timeout"
                except asyncio.TimeoutError:
                    outcome = "timeout"
                except asyncio.CancelledError:
                    outcome = "interrupted" if stop.is_set() else "drain_timeout"
                except Exception as error:
                    outcome = "rejected" if (row["http_status"] or 0) >= 400 else "error"
                    row["error"] = {"type": type(error).__name__, "message": str(error)}
                terminal(row, outcome)

            tasks = [asyncio.create_task(one(i, prompt)) for i, prompt in enumerate(prompts)]
            completed = asyncio.gather(*tasks)
            interrupted = asyncio.create_task(stop.wait())
            try:
                await asyncio.wait([completed, interrupted], timeout=max(0, window + DRAIN_S - elapsed()),
                                   return_when=asyncio.FIRST_COMPLETED)
                if completed.done():
                    await completed  # propagate recording errors
                    if not stop.is_set() and elapsed() < window:
                        await asyncio.wait([interrupted], timeout=window - elapsed())
            finally:
                interrupted.cancel()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                for i, prompt in enumerate(prompts):
                    if prompt["request_id"] not in written:
                        terminal(init(i, prompt), "unsubmitted")
            dump(args.output / "finished.json", {"schema_version": VERSION, "run_id": args.run_id,
                 "attempt_id": args.attempt_id, "interrupted": stop.is_set(), "final_offset_s": elapsed(),
                 "final_utc_ns": time.time_ns(), "terminal_rows": len(written)})
    if stop.is_set():
        raise SystemExit(130)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--attempt-id", required=True)
    p.add_argument("--endpoint", action="append", required=True)
    p.add_argument("--request-format", choices=("hexgen2", "sglang"), required=True)
    p.add_argument("--buffered", action="store_true", help="Explicitly request final-only SGLang responses")
    asyncio.run(execute(p.parse_args()))
