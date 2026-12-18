"""Execute the enrolled rate and length comparisons in order, retaining failed pilots and independent archive signoffs."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

from stage import base, HERE, PROFILE, read, save
from star_verify import QUEUE_SHA
from next_cell import pending

ENGINE = HERE.parent / "engine"
CONTROL = HERE.parent / "control"
EXP = HERE.parents[1] / "fabric-figure6-qwen"
sys.path.insert(0, str(ENGINE))
from length_recovery import diagnose, sha, write

METHOD = {"H1": "hexgen", "H2": "hexgen2", "H3fixed": "hexgen3"}


class Campaign:
    def __init__(self, config):
        self.sid = config["slice_id"]
        self.root = Path(config["root"])
        self.engine = self.root / "engine"
        self.durable = self.root / "archive"
        self.frozen = self.durable / "frozen"
        self.attempts = self.engine / "attempts"
        self.attempts.mkdir(exist_ok=True)
        self.timelock = self.engine / "timing.lock"
        self.py = sys.executable
        self.groups = {("A", e) for e in METHOD}
        enrollment = self.durable / "campaign/queue.json"
        if sha(enrollment) != QUEUE_SHA:
            raise ValueError("The frozen campaign queue changed")
        self.queue = read(enrollment)["cells"]
        expected = {
            (engine, 12, n, 64, 20261202) for engine in METHOD for n in (128, 256, 384, 512, 768, 1024)
        }
        expected.update((e, r, 128, 64, 20261202) for e in METHOD for r in (4, 8, 16, 20))
        expected.update((e, 12, 128, k, 20261202) for e in METHOD for k in (128, 192, 256))
        observed = {
            (c["engine"], c["rate_rpm"], c["input_tokens"], c["output_tokens"], c["seed"]) for c in self.queue
        }
        if (
            len(self.queue) != 39
            or len({cell["run_id"] for cell in self.queue}) != 39
            or expected != observed
            or {(c["assignment"], c["engine"]) for c in self.queue} != self.groups
            or any(c["run_id"] != "StarA-" + c["engine"] + "-" + c["case_id"] for c in self.queue)
        ):
            raise ValueError("Expected a single assignment of 39 unique rate and length arms")
        self.reservation = self.root / "coordinator/reservation-01/reservation.json"
        self.watcher = self.durable / "source/archive/star_watch.py"
        self.failures = self.engine / "retry-state.json"
        self.delays = read(self.failures) if self.failures.exists() else {}
        self.outstanding = self.engine / "active.json"
        self.proc_lock = (self.engine / "dispatch.lock").open("a")
        fcntl.flock(self.proc_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = self.stage("A")
        p = read(stage / "placement.json")
        if (self.sid, p["fleet"], p["star_assignment"], p["star_plan_fleet"]) != (
            p["slice_id"],
            "STAR",
            "A",
            PROFILE,
        ):
            raise ValueError("Role binding changed")
        self.plan = (
            "fiu-gt-a30-attention-v1.json" if PROFILE == "ncsa-gt" else "star-turing-quadro-attention-v2.json"
        )
        name = self.plan
        original = EXP / "fabric/four-gpu" / name
        save(stage / name, read(original))
        save(
            stage / "star-h3-selected-plan.json",
            dict(slice_id=self.sid, assignment="A", filename=name, sha256=sha(stage / name)),
        )
        self.event("owner-acquired", slice_id=self.sid)

    def stage(self, a):
        return self.engine / ("stage-" + a)

    def event(self, k, **v):
        record = dict(schema_version=1, event=k, utc_ns=time.time_ns(), **v)
        with (self.engine / "status.jsonl").open("a") as f:
            print(json.dumps(record), file=f, flush=True)
            os.fsync(f.fileno())
        print(k, v, flush=True)

    def run(self, tag, args):
        path = self.engine / (tag + "-" + str(time.time_ns()) + ".log")
        argv = list(map(str, args))
        with path.open("x") as f:
            print(json.dumps(dict(argv=argv, utc_ns=time.time_ns())), file=f, flush=True)
            cp = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT)
        if cp.returncode:
            raise subprocess.CalledProcessError(cp.returncode, argv)
        return path

    def audit(self):
        from calibration import snapshot

        snapshot(self.root)
        index = self.durable / "reports/current/archive-index.json"
        started = time.time_ns()
        try:
            self.run(
                "independent-readback",
                [self.py, self.watcher, "--engine", self.engine, "--durable", self.durable],
            )
        except subprocess.CalledProcessError:
            if not index.is_file() or index.stat().st_mtime_ns < started:
                raise
            errors = read(index).get("verification_errors", {})
            if not errors:
                raise
            # Keep every source-audited raw, checksum and independent failure. No replays
            # of sealed cells, including cells awaiting verifier repair after laptop sleep.
            for aid in errors:
                if (
                    not (self.attempts / aid / "SHA256SUMS").is_file()
                    or not (self.attempts / (aid + "-audit") / "summary.json").is_file()
                    or (self.durable / "summaries" / aid / "receipt.json").is_file()
                ):
                    raise
            self.event("pending-independent-verification", evidence=str(index), errors=errors)

    def pilots(self, inp, out):
        dest = self.engine / f"pilots-I{inp:04d}-O{out:04d}"
        dest.mkdir(exist_ok=True)
        sources = [
            self.frozen / "pilot-W1.jsonl",
            self.frozen / ("pilot-W1.jsonl" if inp == 128 else f"pilot-L{inp:04d}.jsonl"),
            self.frozen / "pilot-W3.jsonl",
        ]
        for i, p in enumerate(sources, 1):
            b = p.read_bytes()
            if i == 3 and out != 256:
                rows = [{**json.loads(line), "max_new_tokens": out} for line in b.splitlines()]
                b = ("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)).encode()
            target = dest / f"pilot-W{i}.jsonl"
            if target.exists() and target.read_bytes() != b:
                raise ValueError("Held-out pilot changed")
            if not target.exists():
                target.write_bytes(b)
        return dest

    def h3_capacity(self, assignment):
        stage = self.stage(assignment)
        choice = stage / "star-h3-selected-plan.json"
        if not choice.exists():
            return stage / "star-turing-capacity-v1.json"
        row = read(choice)
        if (
            assignment != "A"
            or row["assignment"] != assignment
            or row["slice_id"] != self.sid
            or row["filename"] != self.plan
            or row["sha256"] != sha(stage / row["filename"])
        ):
            raise ValueError(
                "STAR H3 selected variant differs from the physical assignment and pinned parameters"
            )
        return stage / row["filename"]

    def microbatch_counts(self, cell, capacity):
        if cell["engine"] != "H3fixed":
            return (2,)
        stage = self.stage(cell["assignment"])
        pin = stage / "h3-scoped-afd-pin.json"
        prior = set()
        for p in stage.glob("H3fixed*-qualified.json"):
            receipt = read(p)
            if (
                receipt["slice_id"] == self.sid
                and receipt["star_assignment"] == cell["assignment"]
                and receipt.get("evidence", {}).get("h3_resident_plan", {}).get("sha256") == sha(capacity)
            ):
                prior.add(receipt["afd_microbatches"])
        if pin.exists():
            cfg = read(pin)
            if cfg["slice_id"] == self.sid and cfg["plan_sha256"] == sha(capacity):
                result = stage / cfg["smoke_attempt"] / "qualification/summary.json"
                if (
                    not result.is_file()
                    or sha(result) != cfg["smoke_summary_sha256"]
                    or not read(result).get("passed")
                    or cfg["afd_microbatches"] not in (1, 2)
                ):
                    raise ValueError("Unbound AFD capacity policy")
                runtime = (
                    stage.parent / cfg["smoke_attempt"].removesuffix("-smoke") / "smoke-effective-roles.json"
                )
                if sha(runtime) != cfg["effective_sha256"] or any(
                    read(runtime)["roles"][role]["afd_mirco_batch"] != cfg["afd_microbatches"]
                    for role in ("attn", "ffn-0", "ffn-1")
                ):
                    raise ValueError("Serving rank settings differ from the pinned AFD count")
                prior.add(cfg["afd_microbatches"])
        if len(prior) > 1:
            raise ValueError("Cannot mix different AFD batching across one STAR assignment and plan")
        if prior and prior != {1}:
            raise ValueError("Only one AFD microbatch is enrolled")
        return (1,)

    def receipt(self, cell):
        stage = self.stage(cell["assignment"])
        label = cell["engine"]
        for path in sorted(stage.glob(label + "*-qualified.json")):
            r = read(path)
            if (r["status"], r["slice_id"], r["star_assignment"], r["precision"], r["engine"]) != (
                "qualified",
                self.sid,
                cell["assignment"],
                "fp16",
                "H3" if label == "H3fixed" else label,
            ):
                raise ValueError("Unbound qualification receipt")
            if label == "H3fixed" and (stage / "star-h3-selected-plan.json").exists():
                if r["evidence"].get("h3_resident_plan", {}).get("sha256") != sha(
                    self.h3_capacity(cell["assignment"])
                ):
                    continue
            if (
                r.get("qualification_length_cap", 1024) >= cell["input_tokens"]
                and r["qualification_output_cap"] >= cell["output_tokens"]
            ):
                return path

    def shared(self, stage):
        items = {}
        for key, step in (
            ("native_stage", "stage-native"),
            ("reference_tokens", "eager-FP16-reference"),
            ("transport", "FP16-transport-assessment"),
        ):
            r = read(stage / ("STAR-" + step + "-passed.json"))
            p = Path(r["result"])
            if r["slice_id"] != self.sid or sha(p) != r["result_sha256"]:
                raise ValueError("Changed shared calibration")
            items[key] = p
        obj = dict(
            schema_version=1,
            engine="shared",
            fleet="STAR",
            precision="fp16",
            status="shared_calibration",
            slice_id=self.sid,
            evidence={k: {"path": os.path.relpath(v, stage), "sha256": sha(v)} for k, v in items.items()},
        )
        p = stage / "star-shared-calibration.json"
        if p.exists() and read(p) != obj:
            raise ValueError("Shared evidence changed")
        if not p.exists():
            write(p, obj)
        return p

    def qualify(self, cell, inp, out, micro):
        a, label = cell["assignment"], cell["engine"]
        stage = self.stage(a)
        prep = [
            self.py,
            ENGINE / "prepare_d.py",
            "--fleet",
            "STAR",
            "--placement",
            stage / "placement.json",
            "--reservation",
            self.reservation,
            "--frozen",
            self.frozen,
            "--archive-code",
            HERE.parent / "archive",
            "--output",
            stage,
            "--global-lock",
            self.timelock,
            "--star-native-receipt",
            self.engine / "native-stage.json",
            "--analysis-python",
            self.root / "diagnostics-venv/bin/python",
        ]
        suffix = f"-I{inp:04d}-O{out:04d}"
        scope = ["--length-cap", inp, "--star-output-cap", out]
        pilots = self.pilots(inp, out)
        if label != "H3fixed":
            self.run("qualify" + a + label, [*prep, "--engines", label, "--headroom-inputs", pilots, *scope])
            return
        self.run("stage-fixed" + a, [*prep, "--stage-h3-only"])
        template = self.shared(stage)
        prefix = f"Star{a}-H3fixed-FP16-{time.time_ns()}"
        dest = self.engine / prefix
        capacity = self.h3_capacity(a)
        variant_suffix = "-" + capacity.stem if (stage / "star-h3-selected-plan.json").exists() else ""
        result = stage / (label + variant_suffix + suffix + "-qualified.json")
        reference = Path(read(stage / "STAR-eager-FP16-reference-passed.json")["result"])
        proven = Path(read(stage / "STAR-h3-provenance-passed.json")["result"]).parent
        cmd = [
            self.py,
            ENGINE / "qualify_fixed_router.py",
            "--stage",
            stage,
            "--fleet",
            "STAR",
            "--prefix",
            prefix,
            "--output",
            dest,
            "--global-lock",
            self.timelock,
            "--smoke",
            EXP / "qualification.jsonl",
            "--expected",
            reference,
            "--receipt-template",
            template,
            "--receipt-out",
            result,
            "--h3-mode-seed-dir",
            self.root / "inputs/qualification-seeds",
            "--afd-microbatches",
            micro,
            "--port",
            "29782",
            "--provenance",
            proven,
            *scope,
        ]
        applied = next(
            (
                v
                for v in sorted(self.engine.glob("Star*-H3fixed-FP16-*/apply.json"))
                if read(v).get("returncode") == 0
            ),
            None,
        )
        fallback = stage / "star-torch-native-prefill.json"
        if capacity.exists():
            cmd += ["--h3-resident-plan", capacity]
        elif fallback.exists():
            cmd += ["--h3-resident-plan", fallback]
        deadline = stage / ("h3-headroom-timeout-recovery" + variant_suffix + ".json")
        if deadline.exists():
            policy = read(deadline)
            if (
                not capacity.exists()
                or policy["slice_id"] != self.sid
                or policy["plan_sha256"] != sha(capacity)
                or policy["timeout_s"] != 1200
            ):
                raise ValueError("Unbound qualification-only deadline recovery")
            cmd += ["--timeout-s", str(policy["timeout_s"])]
        elif out > 64:
            cmd += ["--timeout-s", "1200"]
        if applied:
            cmd += ["--applied-receipt", applied]
        for i in (1, 2, 3):
            cmd += ["--pilot", pilots / f"pilot-W{i}.jsonl"]
        self.run("qualify" + a + label, cmd)

    def idle(self, a, receipt):
        stage = self.stage(a)
        roles = ("prefill-1", "decode-1", "decode-2", "loadgen")
        payload = (ENGINE / "guest_final_inventory.py").read_bytes()

        def one(role):
            cp = base.ssh(
                stage,
                role,
                "python3 - STAR " + ("cpu" if role == "loadgen" else "gpu") + " --sizes-only",
                input=payload,
                capture_output=True,
                timeout=130,
                check=True,
            )
            v = json.loads(cp.stdout)
            return role, {
                k: v[k] for k in ("idle", "boot_id", "campaign_processes", "gpu_devices", "gpu_processes")
            }

        for _ in range(4):
            with ThreadPoolExecutor(4) as p:
                result = dict(p.map(one, roles))
            write(receipt, result)
            if all(v["idle"] for v in result.values()):
                return
            time.sleep(7)
        raise RuntimeError("Guests have outstanding campaign processes. See " + str(receipt))

    def capture_failure(self, cell, since, tag):
        stash = self.durable / "qualification"
        stash.mkdir(exist_ok=True)
        prefix = f"{cell['run_id']}-{tag}-{since}"
        tmp = stash / ("." + prefix + ".tmp")
        tmp.mkdir()
        data = tmp / "source"
        stage = self.stage(cell["assignment"])
        paths = [p for p in self.engine.glob("*.log") if p.stat().st_mtime_ns >= since]
        for root in (stage, stage / "prepare-attempts", self.engine):
            if root.exists():
                paths.extend(
                    p
                    for p in root.iterdir()
                    if p.is_dir()
                    and p.name.startswith(
                        ("STAR-", "StarA-H3fixed-FP16-", "StarB-H3fixed-FP16-", "stage-h3-")
                    )
                    and p.stat().st_mtime_ns >= since
                )
        for p in sorted(set(paths)):
            files = p.rglob("*") if p.is_dir() else [p]
            for f in files:
                if not f.is_file() or f.is_symlink() or f.name in ("known_hosts", "gpu.tgz", "cpu.tgz"):
                    continue
                dest = data / f.relative_to(self.engine)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    os.link(f, dest)
        kind, reason = diagnose(tmp)
        if cell["engine"] == "H3fixed":
            occurrences = []
            for capture in sorted(data.rglob("*.tgz")):
                if not any(part.startswith("capture-") for part in capture.parts):
                    continue
                with tarfile.open(capture, "r|*") as archive:
                    for member in archive:
                        if not member.isfile() or not re.search(
                            r"/(?:prefill-[01]|ffn-[01]|attn)\.log$", member.name
                        ):
                            continue
                        lines = archive.extractfile(member)
                        for line in lines:
                            if (
                                b"RuntimeError: Not enough memory. Please try to increase --mem-fraction-static"
                                in line
                                or b"ValueError: The memory capacity is unbalanced" in line
                                or b"CUDA out of memory" in line
                                or b"OutOfMemoryError:" in line
                            ):
                                occurrences.append(
                                    dict(
                                        log=str(capture.relative_to(data)) + ":" + member.name,
                                        message=line.decode(errors="replace").strip()[:650],
                                    )
                                )
            if occurrences:
                write(tmp / "rank-memory-errors.json", occurrences)
                # A CUDA error after client submission can depend on the shape or AFD batch.
                # Only pre-client failures in smoke justify excluding every enrolled shape.
                smoke_client = any(
                    "-smoke" in path.parent.parent.name for path in data.rglob("qualification/client-*.log")
                )
                if any("-smoke/" in row["log"] for row in occurrences) and not smoke_client:
                    kind = "startup capacity"
                    reason = " | ".join(x["log"] + ": " + x["message"] for x in occurrences[:4])
            if kind == "unavailable":
                for reply in sorted(data.rglob("qualification/reply-*.jsonl")):
                    if not reply.parent.parent.name.endswith("-headroom"):
                        continue
                    attempts = [json.loads(line) for line in reply.read_text().splitlines()]
                    deadlines = [row for row in attempts if "TimeoutError" in str(row.get("error"))]
                    if deadlines:
                        kind = "headroom timeout"
                        reason = f"{reply.relative_to(data)}: {len(deadlines)}/{len(attempts)} headroom requests exceeded the qualification timeout"
                        break
        if kind == "unavailable" and cell["engine"] == "H3fixed":
            # Only a compiler/kernel signature on the real prefill ranks triggers this one-variable retry.
            signature = re.compile(
                rb"(?:Triton.*requires.*(?:8[.0]|Ampere)|ptxas (?:fatal|.*error)|unsupported.*sm_?75|requires (?:a )?compute capability.*8\.0|triton.compiler.errors.CompilationError|no kernel image is available)",
                re.I,
            )
            for capture in sorted(data.rglob("prefill-1.tgz")):
                if not any(part.startswith("capture-") for part in capture.parts):
                    continue
                with tarfile.open(capture, "r|*") as archive:
                    for m in archive:
                        if not m.isfile() or not re.search(r"/prefill(?:-[01])?\.log$", m.name):
                            continue
                        line = next((r for r in archive.extractfile(m) if signature.search(r)), None)
                        if line:
                            kind = "prefill kernel"
                            reason = (
                                f"{capture.relative_to(data)}:{m.name}: "
                                + line.decode(errors="replace").strip()[:400]
                            )
                            break
                if kind == "prefill kernel":
                    break
        if kind == "mismatch" and cell["engine"] == "H3fixed":
            reference = read(stage / "STAR-eager-FP16-reference-passed.json")["attempt_id"]
            for replies in data.rglob("qualification/reply-0.jsonl"):
                if not any(
                    "first_divergence" in json.loads(line) for line in replies.read_text().splitlines()
                ):
                    continue
                arm = replies.parent.parent
                cmd = [
                    self.root / "diagnostics-venv/bin/python",
                    ENGINE / "divergence.py",
                    "--replies",
                    replies,
                    "--reference",
                    *sorted((stage / reference).glob("reference-*/*.tgz")),
                    "--actual",
                    *sorted(arm.glob("capture-*/*.tgz")),
                    "--output",
                    tmp / "first-divergent-logits.json",
                ]
                with (tmp / "first-divergent-logits.log").open("wb") as out:
                    result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
                write(
                    tmp / "first-divergent-logits-status.json",
                    dict(returncode=result.returncode, attempt=arm.name),
                )
                break
        try:
            self.idle(cell["assignment"], tmp / "idle.json")
        except RuntimeError:
            if cell["engine"] != "H3fixed":
                raise
            # Limit recovery to this group's fresh failed attempts. stop-group authenticates
            # each PID against its exact attempt environment before signalling the process.
            attempts = [
                d
                for d in stage.iterdir()
                if d.is_dir()
                and d.stat().st_mtime_ns >= since
                and d.name.startswith(("Star" + cell["assignment"] + "-H3fixed-FP16-", "STAR-stepmesh-FP16-"))
            ]
            stopper = (EXP / "fabric/four-gpu/stop-group.py").read_bytes()
            allroles = [
                ("prefill-1", "prefill-0"),
                ("prefill-2", "prefill-1"),
                ("prefill-1", "router"),
                ("decode-1", "ffn-0"),
                ("decode-2", "ffn-1"),
                ("decode-2", "attn"),
                ("decode-2", "stepmesh-scheduler"),
            ]
            for attempt in attempts:
                jobs = (
                    [
                        ("decode-1", "probe-ffn"),
                        ("decode-2", "probe-attn"),
                        ("decode-2", "stepmesh-scheduler"),
                    ]
                    if attempt.name.startswith("STAR-stepmesh")
                    else allroles
                )
                for role, label in jobs:
                    command = shlex.join(["python3", "-", "hexgen3-openr1", attempt.name, label])
                    cp = base.ssh(stage, role, command, input=stopper, capture_output=True, timeout=60)
                    (tmp / (attempt.name + "-" + label + "-scoped-stop.log")).write_bytes(
                        cp.stdout + cp.stderr
                    )
                for role in ("prefill-1", "decode-1", "decode-2"):
                    folder = '"$HOME/hexgen3-openr1/' + attempt.name + '"'
                    base.ssh(
                        stage,
                        role,
                        "if test -d " + folder + "; then touch " + folder + "/qualification-memory.done; fi",
                        timeout=45,
                        check=True,
                    )
            self.idle(cell["assignment"], tmp / "post-scoped-stop-idle.json")
        write(
            tmp / "failure.json",
            dict(
                schema_version=1,
                slice_id=self.sid,
                kind=kind,
                reason=reason,
                run_id=cell["run_id"],
                phase=tag,
            ),
        )
        final = stash / prefix
        tmp.rename(final)
        self.event(
            "qualification-failure", run_id=cell["run_id"], kind=kind, reason=reason, evidence=str(final)
        )
        return kind, reason, final

    def delay(self, key):
        n = self.delays.get(key, {}).get("count", 0) + 1
        self.delays[key] = dict(count=n, after_unix=time.time() + min(1800 * n, 10800))
        write(self.failures, self.delays)

    def reconcile(self, cell, aid):
        folder = self.attempts / aid
        folder.mkdir(exist_ok=True)
        a = cell["assignment"]
        stage = self.stage(a)
        rid = cell["run_id"]
        rec = self.engine / ("stopping-" + aid + "-" + str(time.time_ns()))
        rec.mkdir()
        shutil.copyfile(stage / "placement.json", rec / "placement.json")
        cmd = [
            self.py,
            EXP / "fabric/four-gpu/roles.py",
            "stop",
            "--run-dir",
            rec,
            "--fleet",
            "STAR",
            "--engine",
            METHOD[cell["engine"]],
            "--run-id",
            rid,
            "--attempt-id",
            aid,
        ]
        with (rec / "scoped-stop.log").open("wb") as f:
            subprocess.run(cmd, stdout=f, stderr=f)
        script = (ENGINE / "stop_length_observers.py").read_bytes()
        for role in ("prefill-1", "decode-1", "decode-2", "loadgen"):
            base.ssh(
                stage,
                role,
                "python3 - " + shlex.quote(aid),
                input=script,
                capture_output=True,
                timeout=100,
                check=True,
            )
        self.idle(a, rec / "idle.json")
        if not (folder / "SHA256SUMS").is_file():
            target = folder / "controller-recovery"
            target.mkdir(exist_ok=True)
            for f in rec.iterdir():
                if f.is_file() and f.name not in ("known_hosts", "placement.json"):
                    shutil.copyfile(f, target / f.name)
            for f in self.engine.glob("replay-" + aid + "-*.log"):
                shutil.copyfile(f, target / f.name)
        write(
            self.attempts / (aid + "-failed.json"),
            dict(
                schema_version=1,
                slice_id=self.sid,
                attempt_id=aid,
                run_id=rid,
                cause="Scored controller exited before a verified source audit. Inspect the preserved attempt log.",
                utc_ns=time.time_ns(),
            ),
        )

    def run_one(self, cell, qual):
        rid = cell["run_id"]
        a = cell["assignment"]
        label = cell["engine"]
        old = [
            p for p in self.attempts.glob(rid + "-m*") if re.fullmatch(re.escape(rid) + "-m[0-9]+", p.name)
        ]
        ordinal = max((int(p.name.rsplit("-m", 1)[1]) for p in old), default=0) + 1
        aid = f"{rid}-m{ordinal:02d}"
        write(self.outstanding, dict(phase="timing", run_id=rid, attempt_id=aid, utc_ns=time.time_ns()))
        cmd = [
            self.py,
            CONTROL / "measure.py",
            "--engine",
            "H3" if label == "H3fixed" else label,
            "--fleet",
            "STAR",
            "--star-assignment",
            a,
            "--case",
            self.frozen / cell["case_id"],
            "--placement",
            self.stage(a) / "placement.json",
            "--qualified",
            qual,
            "--attempt-id",
            aid,
            "--output",
            self.attempts / aid,
            "--global-lock",
            self.timelock,
            "--purpose",
            "star_factors",
        ]
        if label == "H3fixed":
            cmd += ["--response-path-variant", "hold_prefill_response"]
        self.event("timing", attempt_id=aid)
        try:
            self.run("replay-" + aid, cmd)
        except subprocess.CalledProcessError:
            self.reconcile(cell, aid)
            self.delay(rid)
        self.outstanding.unlink(missing_ok=True)
        self.audit()
        receipt = self.durable / "summaries" / aid / "receipt.json"
        if receipt.is_file():
            self.event("verified-spool", attempt_id=aid, receipt=str(receipt))

    def approve_placement(self):
        proof = {}
        for e in ("H2", "H3fixed", "H1"):
            c = next(c for c in self.queue if c["engine"] == e and c["input_tokens"] == 1024)
            out = next(c for c in self.queue if c["engine"] == e and c["output_tokens"] == 256)

            def both():
                return self.receipt(c) if self.receipt(c) == self.receipt(out) else None

            if not both():
                self.event("qualifying", run_id=c["run_id"], pilot_shapes=[[128, 64], [1024, 64], [128, 256]])
                since = time.time_ns()
                try:
                    self.qualify(c, 1024, 256, 1 if e == "H3fixed" else 2)
                except subprocess.CalledProcessError:
                    self.capture_failure(c, since, "qualification")
                    raise
            r = both()
            if r is None:
                raise ValueError("No qualification for both length extremes")
            receipt = read(r)
            free = receipt["min_device_free_mib_across_headroom_pilots"]
            if free <= 0:
                raise ValueError("No memory headroom")
            proof[e] = {
                "name": r.name,
                "sha256": sha(r),
                "min_free_mib": free,
                "runtime_evidence": receipt["runtime_evidence"],
            }
            self.event("qualified", engine=e, receipt=str(r))
            self.audit()
        stage = self.stage("A")
        for label in ["calibrated-FP16-links", "stepmesh-FP16"]:
            p = stage / ("STAR-" + label + "-passed.json")
            r = read(p)
            if r["slice_id"] != self.sid or r["result_sha256"] != sha(Path(r["result"])):
                raise ValueError("Unbound link verification")
            proof[label] = sha(p)
        gate = self.engine / "communication-ready.json"
        payload = dict(
            slice_id=self.sid, queue_sha256=sha(self.durable / "campaign/queue.json"), evidence=proof
        )
        if gate.exists() and read(gate) != payload:
            raise ValueError("Pilot evidence changed")
        if not gate.exists():
            write(gate, payload)
        approve = self.engine / "communication-approved.json"
        self.event("waiting-for-review", ready_sha256=sha(gate))
        while not approve.is_file():
            time.sleep(10)
        decision = read(approve)
        if (
            decision.get("slice_id") != self.sid
            or decision.get("ready_sha256") != sha(gate)
            or decision.get("approved") is not True
        ):
            raise ValueError("No placement signoff")
        self.event("reviewed", receipt_sha256=sha(approve))

    def loop(self):
        if self.outstanding.exists():
            v = read(self.outstanding)
            rid = v["run_id"]
            aid = v["attempt_id"]
            source = self.attempts / aid
            if (
                not (source / "SHA256SUMS").is_file()
                or not (self.attempts / (aid + "-audit") / "summary.json").exists()
            ):
                self.reconcile(next(c for c in self.queue if c["run_id"] == rid), aid)
            self.outstanding.unlink()
        self.approve_placement()
        while True:
            self.audit()
            todo = list(pending(self.durable, self.groups))
            if not todo:
                break
            work = False
            verification = read(self.durable / "reports/current/archive-index.json").get(
                "verification_errors", {}
            )
            holding = {aid.rsplit("-m", 1)[0] for aid in verification}
            for cell in todo:
                if cell["run_id"] in holding:
                    continue
                exceptions = self.durable / "campaign/coverage-exceptions.json"
                if exceptions.exists() and any(x["run_id"] == cell["run_id"] for x in read(exceptions)):
                    continue
                if self.delays.get(cell["run_id"], {}).get("after_unix", 0) > time.time():
                    continue
                qual = self.receipt(cell)
                if not qual:
                    raise ValueError("Approved qualification changed")
                if qual:
                    self.run_one(cell, qual)
                    work = True
                    break
            if not work:
                time.sleep(40)
        from star_retain import retain

        if not retain(self):
            raise ValueError("Unbound existing closeout")
        self.event(
            "all-cells-terminal",
            slice_id=self.sid,
            final_handoff=str(self.durable / "qualification/final-guest-handoff.json"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    Campaign(read(p.parse_args().config)).loop()
