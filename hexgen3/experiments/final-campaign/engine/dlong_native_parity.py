"""Match the native and load-generator environments to the signed, same-host W1 reference."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import time


def match(stage, output, reference, ssh):
    plan = json.loads((stage.parent / "frozen-comparison/plan.json").read_bytes())
    grant = json.loads((stage.parent / "coordinator-assignment.json").read_bytes())
    placement = json.loads((stage / "placement.json").read_bytes())
    if grant["slice_id"] != placement["slice_id"] or grant["cohort"] not in ("Dlong-all-CERN","Dconfirm-all-CERN"):
        raise ValueError("Expected the assigned Dlong placement")
    source = next(c["reference_control"] for c in plan["cases"] if c["engine"] == "H2" and c["rate_rpm"] == 20)
    sums = (reference / "SHA256SUMS").read_bytes()
    if reference.name != source["attempt_id"] or sha256(sums).hexdigest() != source["sha256sums_digest"]:
        raise ValueError("Native package reference differs from the frozen W1 source archive")
    indexed = {}
    for line in sums.decode().splitlines():
        file_hash, member = line.split("  ", 1)
        indexed[member] = file_hash

    def one(role):
        directory = output / role
        directory.mkdir()
        member = f"lifecycle/{role}-effective.json"
        data = (reference / member).read_bytes()
        if sha256(data).hexdigest() != indexed[member]:
            raise ValueError("W1 role settings changed for " + role)
        root = "openr1-controller" if role == "loadgen" else "hexgen2-qwen"
        python = f"/home/ubuntu/{root}/.venv/bin/python"
        expected, = [row["output"] for row in json.loads(data)["probes"]
                     if row["argv"] == [python, "-m", "pip", "freeze"] and row["returncode"] == 0]
        (directory / "reference.freeze").write_text(expected)

        def remote(label, command):
            result = ssh(stage, role, command, timeout=180, capture_output=True, text=True)
            (directory / (label + ".stdout")).write_text(result.stdout)
            (directory / (label + ".stderr")).write_text(result.stderr)
            result.check_returncode()
            return result.stdout

        pip = python + " -m pip"
        before = remote("before", pip + " freeze")
        if before != expected:
            delta = set(before.splitlines()) ^ set(expected.splitlines())
            if role == "loadgen" or delta != {"idna==3.20", "idna==3.21"} or "idna==3.20" not in expected.splitlines():
                raise ValueError("Unexpected additional package differences on " + role)
            remote("match", 'cd "$HOME/hexgen2-qwen" && cp -n runtime-version.txt runtime-version.before-Dlong-match.txt && '
                   + pip + " install --disable-pip-version-check --no-deps idna==3.20")
        after = remote("after", pip + " freeze")
        if after != expected:
            raise ValueError("Incomplete native package match on " + role)
        digest = sha256(after.encode()).hexdigest()
        if role != "loadgen":
            remote("snapshot", 'set -e\ncd "$HOME/hexgen2-qwen"\ntmp=$(mktemp .native-freeze.XXXXXX)\n'
                   + pip + ' freeze > "$tmp"\necho "' + digest + '  $tmp" | sha256sum -c --status\n'
                   'mv "$tmp" runtime-version.txt\nsha256sum runtime-version*.txt')
        return role, {"before_sha256": sha256(before.encode()).hexdigest(), "matched_sha256": digest,
                      "distributions": len(after.splitlines()), "reference_effective_sha256": indexed[member]}

    with ThreadPoolExecutor(max_workers=3) as pool:
        roles = dict(pool.map(one, ("prefill", "decode-1", "decode-2", "loadgen")))
    result = output / "verified.json"
    result.write_text(json.dumps({"schema_version": 1, "slice_id": placement["slice_id"],
                                 "reference_attempt": reference.name, "reference_sha256": source["sha256sums_digest"],
                                 "utc_ns": time.time_ns(), "roles": roles}, indent=2) + "\n")
    return result
