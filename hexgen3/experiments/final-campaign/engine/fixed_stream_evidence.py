"""Validate timestamped token SSE frames against the frozen FP16 inputs and teacher."""
from collections import Counter
import json
from qualification_receipt import read, sha

FIXED_ROUTER_SHA = "d71be8cef0481f828b5a0106332cffa697e1fb3b4f527546b98e7fc066dca758"
ROUTER_SOURCE = "runtime/python/sglang/srt/disaggregation/mini_lb.py"
VERSION = "H3-fixed-stream-v1"
PATCH_SHA = "6085e50cad904be5c00de81f86ee8e06988c64ecefcae722b4e1366d2ac99645"


def stream_evidence(attempt, reference=None, length_cap=None, star_output_cap=None):
    base = attempt / "qualification"
    summary = read(base / "summary.json")
    if (not summary["passed"] or summary["engine"] != "hexgen3" or summary["dtype"] != "float16"
            or summary["attempt_id"] != attempt.name or summary["errors"]):
        raise ValueError(f"Streaming candidate failed in {attempt}")
    for name, expected in summary["sha256"].items():
        if sha(base / name) != expected:
            raise ValueError(f"Changed qualification input or output {name}")
    observations = []
    shapes = Counter()
    for reply_file in sorted(base.glob("reply-*.jsonl")):
        trace = base / reply_file.name.replace("reply-", "trace-")
        inputs = {v["id"]:v for v in map(json.loads, trace.read_text().splitlines())}
        replies = list(map(json.loads, reply_file.read_text().splitlines()))
        if len(replies) != len(inputs) or set(inputs) != {r["id"] for r in replies}:
            raise ValueError("The stream and frozen pilot request IDs differ")
        for row in replies:
            src = inputs[row["id"]]
            if (not row["passed"] or row["http_status"] != 200 or not row["stream_requested"]
                    or row["response_content_type"] != "text/event-stream" or row.get("error")
                    or row["input_ids"] != src["input_ids"] or row["max_new_tokens"] != src["max_new_tokens"]
                    or row["response"]["meta_info"]["finish_reason"]["type"] != "length"):
                raise ValueError(f"Incomplete streamed request {row['id']}")
            events = row["stream_events"]
            tokens = []
            first = None
            content = []
            body_chunks = []
            previous = 0.0
            for ev in events:
                if (ev["attempt_id"] != row["attempt_id"] or ev["request_id"] != row["request_id"]
                        or ev["offset_s"] < previous):
                    raise ValueError("Stream chunk identity or monotonic order differs")
                previous = ev["offset_s"]
                if ev["event"] == "response_body_chunk":
                    if ev["bytes"] <= 0: raise ValueError("Empty HTTP body chunk")
                    body_chunks.append(ev["offset_s"])
                elif ev["event"] == "token_chunk":
                    fresh = ev["new_token_ids"]
                    if any(type(t) is not int or t < 0 for t in fresh):
                        raise ValueError("Invalid token ID in stream")
                    tokens.extend(fresh)
                    if len(tokens) != ev["cumulative_tokens"]: raise ValueError("Inconsistent SSE token count")
                    if fresh:
                        content.append(ev["offset_s"])
                        if first is None: first = ev["offset_s"]
            if (not body_chunks or first is None or row["first_token_offset_s"] != first
                    or tokens != row["generated_token_ids"] or tokens != row["response"]["output_ids"]
                    or tokens != row["output_ids"] or len(tokens) != src["max_new_tokens"]
                    or not row["headers_offset_s"] <= row["first_body_byte_offset_s"] <= first
                    or row["last_stream_token_offset_s"] != content[-1]
                    or previous > (row["end_monotonic_ns"] - row["start_monotonic_ns"]) / 1e9):
                raise ValueError("SSE raw chunks, first token or final reported tokens differ")
            if reference is not None and tokens != reference[row["id"]]:
                raise ValueError("SSE smoke tokens differ from the FP16 reference")
            shapes[len(src["input_ids"]), len(tokens)] += 1
            observations.append({"id": row["id"], "wire_id": row["request_id"], "input_tokens":len(src["input_ids"]),
                                 "output_tokens":len(tokens), "first_token_s":first, "last_token_s":content[-1],
                                 "token_bearing_SSE_frames":len(content), "distinct_token_frame_offsets":len(set(content)),
                                 "HTTP_body_chunks":len(body_chunks), "reply_file":reply_file.name,
                                 "reply_sha256":sha(reply_file)})
    if len({r["wire_id"] for r in observations}) != len(observations):
        raise ValueError("Duplicate wire ID in streamed qualification")
    if reference is not None:
        if len(observations) != 3 or sum(r["output_tokens"] for r in observations) != 25:
            raise ValueError("Incomplete FP16 smoke")
    elif shapes != (Counter([(128,64),(length_cap,64),(128,star_output_cap)]*4) if star_output_cap else
                    Counter([(128,64),(min(384,length_cap),64),(length_cap,64)]*4) if length_cap
                    else Counter({(128,64):4,(1024,64):4,(128,256):4})):
        raise ValueError("Missing a required exact pilot shape")
    if not any(r["distinct_token_frame_offsets"] > 1 and r["HTTP_body_chunks"] > 1 for r in observations):
        raise ValueError("No distinct client deliveries across multiple token-bearing SSE chunks")
    return observations
