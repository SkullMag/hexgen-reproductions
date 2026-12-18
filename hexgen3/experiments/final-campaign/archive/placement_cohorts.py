"""Guard the independent historical CERN branch of the replay client."""


def require_cern_local(placement):
    expected = {"prefill": "A40", "decode-1": "A30", "decode-2": "A30", "loadgen": None}
    nodes = placement["nodes"]
    if placement["fleet"] != "D" or set(nodes) != set(expected):
        raise ValueError("All-CERN comparison requires the D fleet with its dedicated CPU load generator")
    if len({node["host"] for node in nodes.values()}) != 4 or any(
        nodes[role]["site"] != "CERN" or nodes[role].get("gpu") != gpu for role, gpu in expected.items()
    ):
        raise ValueError("Expected four distinct CERN hosts with A40 prefill and two A30 decode GPUs")
