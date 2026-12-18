"""Compute output-token deliveries using client SSE reads or final buffered JSON receipt."""
from collections import defaultdict

from common import WINDOW_S


def delivery(rows, events, stream_requested, *, window_s=WINDOW_S):
    chunks = defaultdict(list)
    bodies = defaultdict(list)
    for event in events:
        rid = event["request_id"]
        if event["event"] == "token_chunk":
            chunks[rid].append(event)
        elif event["event"] == "response_body_chunk":
            bodies[rid].append(event)
    stream_tokens = 0
    buffered_tokens = 0
    in_window_streamed_by_later_outcomes = 0
    for row in rows:
        rid = row["request_id"]
        reads = bodies[rid]
        if (reads[0]["offset_s"] if reads else None) != row["first_body_byte_offset_s"]:
            raise ValueError(f"First body byte disagrees with application reads for {rid}")
        updates = chunks[rid]
        observed = []
        token_stamps = []
        per_request = 0
        for e in updates:
            ids = e["new_token_ids"]
            if not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError(f"Malformed SSE token update for {rid}")
            observed.extend(ids)
            if e["cumulative_tokens"] != len(observed):
                raise ValueError(f"SSE cumulative count mismatch for {rid}")
            if ids:
                token_stamps.append((e["offset_s"], len(ids)))
                if e["offset_s"] <= window_s:
                    per_request += len(ids)
        if token_stamps:
            if (row["first_token_offset_s"], row["first_chunk_token_count"]) != token_stamps[0] or row["last_stream_token_offset_s"] != token_stamps[-1][0]:
                raise ValueError(f"First or last token receipt disagrees with chunk journal for {rid}")
        elif row["first_token_offset_s"] is not None or row["last_stream_token_offset_s"] is not None:
            raise ValueError(f"Missing SSE token receipt for {rid}")
        if updates:
            if observed != row["generated_token_ids"]:
                raise ValueError(f"Streaming token updates differ from terminal record for {rid}")
            stream_tokens += per_request
            if row["outcome"] != "success" or row["terminal_offset_s"] > window_s:
                in_window_streamed_by_later_outcomes += per_request
        elif row["outcome"] == "success":
            if stream_requested and not row.get("ttft_unavailable"):
                raise ValueError(f"Successful SSE outcome lacks chunk evidence for {rid}")
            if row["terminal_offset_s"] <= window_s:
                buffered_tokens += row["actual_output_tokens"]
    return {"in_window_observed_output_tokens": stream_tokens + buffered_tokens,
            "in_window_observed_output_tokens_per_s": (stream_tokens + buffered_tokens) / window_s,
            "in_window_SSE_token_ids": stream_tokens if stream_requested else None,
            "in_window_SSE_ids_from_unsuccessful_or_later_completing_requests": in_window_streamed_by_later_outcomes if stream_requested else None,
            "in_window_successful_buffered_final_output_tokens": buffered_tokens,
            "definition": "SSE IDs count at their token-bearing client read, including partial streams. Buffered successful IDs count once when the final response is decoded. All counts use client monotonic time."}
