"""Stage a clean, tracked source snapshot and start the slice-local service."""

import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile

from stage import base, placements, read, save, HERE, PROFILE
from remote_setup import REMOTE
from star_verify import QUEUE_SHA

SOURCE = "hexgen3/experiments/final-campaign"
INPUT = "source/" + SOURCE + "/inputs"
SERVICE = "star-controller.service"
PATHS = [
    "hexgen1/source/hexgen/hexgen_core",
    "hexgen1/source/hexgen/qwen",
    "hexgen2/source/hexgen2",
    "hexgen3/experiments/fabric-figure6-qwen",
    SOURCE,
]


def clean_revision():
    # Exclude the working tree, personal git history and any untracked files.
    git = ["git", "-C", str(base.REPO)]
    if subprocess.check_output([*git, "status", "--porcelain", "--", *PATHS]):
        raise ValueError("Commit or stash changes to the runtime and inputs first")
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    return git, commit


def snapshot(output):
    git, commit = clean_revision()
    subprocess.run([*git, "archive", "--format=tar.gz", "-o", output, commit, "--", *PATHS], check=True)
    return {"code_commit": commit, "source_sha256": base.digest(output)}


def launch(root, binding):
    sid = binding["slice_id"]
    stage = root / "engine/stage-A"
    reservation = root / "reservation"
    (placement,) = placements(reservation, sid)
    save(stage / "placement.json", placement)

    def remote(cmd, **kwargs):
        return base.ssh(stage, "loadgen", "set -eu; umask 077; " + cmd, check=True, timeout=1800, **kwargs)

    archive = root / "archive"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        pack = Path(tmp) / "runtime.tar.gz"
        cfg = dict(snapshot(pack), root=REMOTE, slice_id=sid, profile=PROFILE)
        proof = archive / "campaign/runner.json"
        save(proof, cfg)
        target = archive / "source/runtime.tar.gz"
        if not target.exists():
            pack.rename(target)
        if base.digest(target) != cfg["source_sha256"]:
            raise ValueError("Source snapshot changed")
    remote(f"if systemctl is-active --quiet {SERVICE}; then echo 'Already running' >&2; exit 1; fi")
    subprocess.run(
        [
            sys.executable,
            HERE / "remote_setup.py",
            "--reservation",
            reservation,
            "--workspace",
            stage.parent,
            "--sid",
            sid,
        ],
        check=True,
    )
    remote(
        f"cd {REMOTE}; cat >bootstrap.sh; bash bootstrap.sh",
        input=(HERE / "loadgen-bootstrap.sh").read_bytes(),
    )
    with target.open("rb") as stream:
        remote(
            f"cd {REMOTE}; cat >runtime.tar.gz; echo '{cfg['source_sha256']}  runtime.tar.gz' | sha256sum -c -",
            stdin=stream,
        )
    remote(f"cd {REMOTE}; cat >inputs/runner.json", input=proof.read_bytes())
    # Each slice gets a fresh controller. Retry only delivery of the same immutable inputs.
    remote(
        f"""cd {REMOTE}
mkdir -p source archive/source/archive archive/campaign/booking/reservation-01
tar xzf runtime.tar.gz -C source
if ! test -d archive/frozen; then .venv/bin/python source/{SOURCE}/prepare_workloads.py archive/frozen; fi
cp {INPUT}/{PROFILE}/queue.json {INPUT}/{PROFILE}/workload-validation.json archive/campaign/
cp coordinator/reservation-01/reservation.json archive/campaign/booking/reservation-01/
cp -R {INPUT}/range-code {INPUT}/qualification-seeds inputs/
cp source/{SOURCE}/archive/star_*.py archive/source/archive/
echo '{QUEUE_SHA}  archive/campaign/queue.json' | sha256sum -c -
test -x diagnostics-venv/bin/python
test -s private/ssh_config
cat > {SERVICE}
sudo install -m 644 {SERVICE} /etc/systemd/system/{SERVICE}
sudo systemctl daemon-reload
sudo systemctl enable --now {SERVICE}
sudo systemctl show {SERVICE} -p MainPID -p ActiveState
""",
        input=(HERE / SERVICE)
        .read_text()
        .replace(
            "[Service]",
            f"[Service]\nEnvironment=HEXGEN_PROFILE={PROFILE}\nEnvironment=HEXGEN_HOSTS={os.environ['HEXGEN_HOSTS']}",
        )
        .encode(),
    )


def review(stage, campaign, approve):
    def remote(command, **kwargs):
        return base.ssh(
            stage, "loadgen", f"set -eu; cd {REMOTE}/engine; " + command, check=True, timeout=60, **kwargs
        )

    remote(
        "systemctl show star-controller.service -p ActiveState -p MainPID; tail -4 status.jsonl 2>/dev/null || true; sudo journalctl -u star-controller.service -n 4 --no-pager"
    )
    gate = remote(
        "if test -f communication-ready.json; then cat communication-ready.json; fi", capture_output=True
    ).stdout
    if not gate:
        if approve:
            raise ValueError("Qualification incomplete. Inspect status and the guest logs.")
        return
    data = json.loads(gate)
    sid = read(stage / "placement.json")["slice_id"]
    proof = data["evidence"]
    if (
        data["slice_id"] != sid
        or data["queue_sha256"] != QUEUE_SHA
        or set(proof) != {"H1", "H2", "H3fixed", "calibrated-FP16-links", "stepmesh-FP16"}
        or any(proof[k]["min_free_mib"] <= 0 for k in ("H1", "H2", "H3fixed"))
    ):
        raise ValueError("Qualification for another allocation or incomplete pilot evidence")
    save(campaign / "qualification.json", data)
    print(json.dumps(data, indent=2))
    if approve:
        policy = dict(slice_id=sid, ready_sha256=hashlib.sha256(gate).hexdigest(), approved=True)
        save(campaign / "approval.json", policy)
        remote(
            "umask 077; cat > communication-approved.tmp; mv communication-approved.tmp communication-approved.json",
            input=json.dumps(policy).encode(),
        )
