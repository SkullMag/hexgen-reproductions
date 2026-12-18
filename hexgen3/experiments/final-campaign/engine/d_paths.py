"""Validate the physical payload paths of a served three-GPU deployment."""
import collections
import hashlib
import json
import re
import tarfile
from pathlib import Path

RANKS = ("prefill", "decode-1", "decode-2")
SIZES = (8, 4096, 524288, 4194304, 67108864)


def required_paths(engine, headroom):
    # Actual serving events (including return tokens) are checked against the
    # bounds of the frozen topology. H1 also uses a world-group NCCL broadcast.
    observed = collections.defaultdict(set)
    kv_sends, kv_receives, broadcast_ranks = set(), set(), set()
    for path in sorted(headroom.glob("capture-*/*.tgz")):
        with tarfile.open(path) as bundle:
            for member in bundle:
                if not member.isfile():
                    continue
                name = Path(member.name)
                if engine == "H1" and name.name.startswith("nccl-") and name.suffix == ".log":
                    for line in bundle.extractfile(member):
                        match = re.search(rb"\b(\d+)\[\d+\] -> (\d+)\[\d+\] \[(send|receive)\] via (\S+)", line)
                        if match:
                            source, target, _, transport = match.groups()
                            if b"GDRDMA" not in transport:
                                raise ValueError(f"Unqualified world-group NCCL transport on {path.stem}")
                            observed[RANKS[int(source)], RANKS[int(target)]].add("nccl_world_group")
                if "/events/" not in member.name or name.suffix != ".jsonl":
                    continue
                for line in bundle.extractfile(member):
                    row = json.loads(line)
                    if row["attempt_id"] != headroom.name:
                        raise ValueError("Serving capture from a different attempt")
                    event = row["event"]
                    if engine in ("H1", "H2") and event in (
                        "activation_send", "activation_receive", "token_send", "token_receive",
                        "kv_send_complete", "kv_receive_complete",
                    ):
                        source, target = RANKS[row["source_rank"]], RANKS[row["target_rank"]]
                        observed[source, target].add(event)
                    if engine == "H1" and event == "token_broadcast":
                        if row["source_rank"] != 2 or row["payload_bytes"] <= 0:
                            raise ValueError("Unexpected GPipe token broadcast")
                        broadcast_ranks.add(path.stem)
                    if engine == "H3" and event == "kv_send_complete":
                        if path.stem != RANKS[0]:
                            raise ValueError("Unexpected D KV sender")
                        kv_sends.add((row["request_id"], row["transfer_id"]))
                    if engine == "H3" and event == "kv_receive_complete":
                        if path.stem != RANKS[2]:
                            raise ValueError("Unexpected D attention/KV receiver")
                        kv_receives.add((row["request_id"], row["transfer_id"]))
                        observed[RANKS[0], RANKS[2]].add("mooncake_kv_arrival")
                    if engine == "H3" and event == "batch_forward_dispatched":
                        for span in row.get("host_spans", []):
                            action, direction = span.get("action"), span.get("direction")
                            if action not in ("send", "receive") or direction not in ("attn-to-ffn", "ffn-to-attn"):
                                continue
                            source, target = (RANKS[2], RANKS[1]) if direction == "attn-to-ffn" else (RANKS[1], RANKS[2])
                            if path.stem != (source if action == "send" else target):
                                raise ValueError("Unexpected D StepMesh endpoint")
                            observed[source, target].add("stepmesh_" + action)

    def need(source, target, *events):
        if not set(events) <= observed[source, target]:
            raise ValueError(f"Missing actual {engine} headroom evidence {source}->{target}: {events}")

    pre, left, right = RANKS
    if engine == "H1":
        if broadcast_ranks != set(RANKS):
            raise ValueError("Missing token-broadcast participants")
        need(pre, left, "activation_send", "activation_receive", "nccl_world_group")
        need(left, right, "activation_send", "activation_receive", "nccl_world_group")
        if not any(source == right and "nccl_world_group" in value for (source, _), value in observed.items()):
            raise ValueError("Missing outgoing tail-rank broadcast route")
    elif engine == "H2":
        for receiver in (left, right):
            need(pre, receiver, "kv_send_complete", "kv_receive_complete")
        need(left, right, "activation_send", "activation_receive")
        need(right, left, "token_send", "token_receive")
    else:
        if not kv_sends or kv_sends != kv_receives:
            raise ValueError("Missing completed Mooncake handoff endpoint for a pilot")
        need(pre, right, "mooncake_kv_arrival")
        need(left, right, "stepmesh_send", "stepmesh_receive")
        need(right, left, "stepmesh_send", "stepmesh_receive")
    return {edge: sorted(events) for edge, events in observed.items()}


def verify_fallback(root, engine, headroom, assessment, check_file):
    if (tuple(assessment["roles"]) != RANKS or assessment["scope"] != "isolated_directed_fallback"
            or tuple(assessment["bytes"]) != SIZES or len(assessment["isolated"]) != 6):
        raise ValueError("Invalid D directed calibration assessment")
    required = required_paths(engine, headroom)
    seen = {}
    for row in assessment["isolated"]:
        edge = tuple(row["roles"])
        if len(edge) != 2 or edge[0] == edge[1] or not set(edge) <= set(RANKS) or edge in seen:
            raise ValueError("Invalid or duplicate directed assessment")
        seen[edge] = row["passed"]
        if edge not in required:
            continue
        prefix = "transport_" + "_to_".join(edge)
        if not row["passed"]:
            raise ValueError(f"Calibration failed for required served direction {edge}")
        path = check_file(prefix, root / row["result"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Isolated direction receipt changed after calibration")
        data = json.loads(path.read_text())
        if (not data["passed"] or data["directions"] != [list(edge)] or data["directed_links"] != 1
                or list(SIZES) != data["bytes"] or data["roles"] != list(edge)
                or (data["control_backend"], data["tensor_backend"]) != ("gloo", "nccl")):
            raise ValueError("Directed probe receipt does not match its named path")
        # The receiver validated every tagged payload, including every element.
        # Each endpoint independently logged its own GDR send or receive operation.
        for role in edge:
            check_file(prefix + "_endpoint_" + role, path.parent / (role + ".log"))
            check_file(prefix + "_nccl_" + role, path.parent / (role + ".tgz"))
    if not set(required) <= seen.keys():
        raise ValueError("Missing calibration record for a served direction")
    return {
        "scope": "actual_D_serving_engine", "engine": engine,
        "calibrated_directions": [{"source": s, "target": t, "serving_evidence": ev}
                                  for (s, t), ev in sorted(required.items())],
        "failed_directions_outside_serving_path": [list(e) for e in sorted(seen) if not seen[e] and e not in required],
        "control_observation": {
            "calibration": "Gloo host barrier after every iteration group in both directions",
            "served": {"H1": "Gloo request broadcast and HTTP completion",
                       "H2": "Bidirectional cache-readiness Gloo handshakes, ordering barriers and decode-to-prefill HTTP feedback",
                       "H3": "Prefill/decode bootstrap and StepMesh control exchanges"}[engine],
            "source": "The actual completed on-fleet headroom runs exercised the named control paths.",
            "per_message_control_latency_s": None, "reason": "No separate per-message control-plane counter.",
        },
    }
