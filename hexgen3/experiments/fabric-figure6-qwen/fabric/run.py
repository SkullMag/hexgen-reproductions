"""Qualify or replay the frozen Figure 6 workloads on a staged FABRIC slice."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

from controller import CERN, GPU_ROLES, HERE, placement, read_json, ssh, validate_inputs, write_json


def note(folder, message):
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with (folder / "commands.log").open("a") as stream:
        stream.write(line + "\n")


def get_archive(run, role, remote, path):
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as stream:
        ssh(run, role, remote, check=True, stdout=stream, timeout=90)
    with tarfile.open(temporary) as stream:
        stream.getmembers()  # Check the archive before publishing it.
    temporary.replace(path)


def gpu_probe(run, directory, name, port, *, link):
    def probe(item):
        rank, role = item
        output = directory / f"{name}-{role}.tgz"
        log = directory / f"{name}-{role}.log"
        operation = " link-check" if link else ""
        command = ('cd "$HOME/hexgen2-qwen"; '
                   f'timeout 300 bash qualify-rank.sh {rank} {name} {port}{operation}')
        with log.open("wb") as stream:
            ssh(run, role, command, stdout=stream, stderr=stream, check=True, timeout=330)
        get_archive(run, role, f'tar -czf - -C "$HOME/hexgen2-qwen" {name}', output)
        with tarfile.open(output) as archive:
            transport = archive.extractfile(f"{name}/nccl-rank-{rank}.log").read()
            if b"GDRDMA" not in transport:
                raise ValueError(f"No NCCL GPUDirect evidence for {role}; see {output}")
            if not link and rank == 0:
                result = json.load(archive.extractfile(f"{name}/qualification.json"))
                if not result["passed"] or sum(row["output_tokens"] for row in result["requests"]) != 25:
                    raise ValueError(f"Colocated reference parity failed; see {output}")

    note(directory, f"Three-rank {'directed link check' if link else 'CUDA token parity'} on port {port}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(probe, enumerate(GPU_ROLES)))


def cpu_replay(run, directory, method, run_id, options, *, timeout, detached):
    command = shlex.join(["bash", "replay-openr1.sh", method, run_id, *options])
    note(directory, f"loadgen: {command}")
    prefix = 'cd "$HOME/openr1-controller"; '
    if detached:
        status = f"driver-status/{run_id}-{method}.rc"
        log = status.removesuffix(".rc") + ".log"
        script = f'{command}; rc=$?; printf "%s\\n" "$rc" > {status}.tmp; mv {status}.tmp {status}'
        ssh(run, "loadgen", prefix + (
            f"mkdir -p driver-status; test ! -e {status} && test ! -e {log} && "
            f"(nohup bash -c {shlex.quote(script)} > {log} 2>&1 < /dev/null &)"
        ), check=True, timeout=40)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                result = ssh(run, "loadgen", prefix + f"test -s {status} && cat {status}",
                             capture_output=True, text=True, timeout=35)
                if result.returncode == 0:
                    code = int(result.stdout.strip())
                    break
                if result.returncode != 1:
                    note(directory, f"Loadgen connection interrupted while polling {run_id}; retrying")
            except subprocess.TimeoutExpired:
                note(directory, f"Loadgen poll timed out for {run_id}; retrying")
            time.sleep(5)
        else:
            raise TimeoutError(f"No status from {run_id}/{method}; inspect loadgen {log}")
    else:
        code = ssh(run, "loadgen", prefix + command, timeout=timeout).returncode
    if code not in ({0, 2} if detached else {0}):
        raise RuntimeError(f"Replay {run_id}/{method} exited {code}")
    capture = directory / f"{run_id}-{method}.tgz"
    get_archive(run, "loadgen", f'tar -czf - -C "$HOME/openr1-controller/runs/{run_id}" {method}', capture)
    with tarfile.open(capture) as archive:
        summary = json.load(archive.extractfile(f"{method}/summary.json"))
        rows = list(map(json.loads, archive.extractfile(f"{method}/requests.jsonl")))
    if not summary["capture_complete"] or len(rows) != summary["offered"]:
        raise ValueError(f"Incomplete replay {capture}")
    return summary, rows


def check_tokens(rows):
    expected = read_json(HERE / "smoke-tokens.json")
    if any(not row["success"] for row in rows):
        raise ValueError("A smoke request failed")
    actual = {row["prompt_id"]: row["server"].get("token_ids", row["server"].get("output_ids"))
              for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Smoke reply token IDs differ from the frozen 25-token reference")


def arm(run, directory, method, port, label, pair=None):
    environment = os.environ | {"FIGURE6_RUN_DIR": str(run), "OPENR1_BATCH_ONE": "0",
                                "OPENR1_REFERENCE_QWEN_MOE": "0"}
    switches = ["bash", str(CERN / "switch-openr1.sh"), str(HERE / "on-gpu.sh"), str(HERE / "on-cpu.sh")]
    runtime = f"f6-{label}-{method}"
    note(directory, f"start {method} {runtime}, rendezvous {port}")
    primary_error = None
    try:
        subprocess.run([*switches, "start", method, runtime, str(port)],
                       env=environment, check=True, timeout=320)
        _, rows = cpu_replay(run, directory, method, f"warm-{runtime}",
                             ["finite", "--request-timeout", "100", "--drain-timeout", "110"],
                             timeout=130, detached=False)
        check_tokens(rows)
        if pair:
            run_id = pair["run"]
            summary, _ = cpu_replay(
                run, directory, method, run_id,
                ["online", "--duration", str(pair["duration"]), "--arrivals", f"schedules/{run_id}.json",
                 "--trace", pair["trace"], "--request-timeout", "180", "--drain-timeout", "190"],
                timeout=440, detached=True,
            )
            if summary["offered"] != pair["offered"]:
                raise ValueError(f"{run_id}/{method} offered the wrong number of requests")
    except BaseException as error:
        primary_error = error
        raise
    finally:
        note(directory, f"stop {method} {runtime}")
        try:
            subprocess.run([*switches, "stop", method, runtime], env=environment, check=True, timeout=120)
        except (subprocess.SubprocessError, OSError) as error:
            if primary_error is None:
                primary_error = error
            note(directory, f"Could not stop every rank in {runtime}; check this slice")
        root = "hexgen3-openr1" if method == "hexgen3" else "hexgen2-qwen"
        shipped = {}
        for role in GPU_ROLES:
            target = directory / f"{runtime}-{role}.tgz"
            try:
                get_archive(run, role, f'tar -czf - -C "$HOME/{root}" {runtime}', target)
                shipped[role] = target
            except (subprocess.SubprocessError, OSError, tarfile.TarError):
                note(directory, f"Could not archive {runtime} on {role}")
        if primary_error is None:
            check_transport(method, runtime, shipped)
        elif not isinstance(primary_error, KeyboardInterrupt):
            raise primary_error


def check_transport(method, runtime, archives):
    logs = {}
    for role, path in archives.items():
        with tarfile.open(path) as archive:
            for member in archive.getmembers():
                if member.isfile() and member.name.endswith(".log"):
                    logs[role, Path(member.name).name] = archive.extractfile(member).read()
    if method == "hexgen3":
        checks = [
            ("prefill", "prefill.log", b"RDMA device: mlx5_0"),
            ("decode-2", "attn.log", b"Transport=RDMA"),
            ("decode-1", "ffn-0.log", b"GDRDMA"),
            ("decode-2", "ffn-1.log", b"GDRDMA"),
        ]
    else:
        checks = [(role, f"nccl-{rank}.log", b"GDRDMA") for rank, role in enumerate(GPU_ROLES)]
    for role, log, marker in checks:
        if marker not in logs.get((role, log), b""):
            raise ValueError(f"Missing {marker.decode()} in {runtime}/{role}/{log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("qualify", "replay"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    config = placement(run)
    staged = read_json(run / "staged.json")
    if staged["slice_id"] != config["slice_id"] or staged["profile"] != config["profile"]:
        raise ValueError("This slice is not the one recorded in staged.json")
    mixed = config["profile"] == "mixed"
    port = 29670
    qualification = run / "qualified.json"
    if args.action == "qualify":
        directory = run / f"qualification-{time.time_ns()}"
        directory.mkdir()
        gpu_probe(run, directory, "link-check", 29662, link=True)
        if mixed:
            gpu_probe(run, directory, "qwen-reference", 29664, link=False)
        for method in (("hexgen2", "hexgen3", "hexgen") if mixed else ("hexgen",)):
            arm(run, directory, method, port, directory.name)
            port += 1
        write_json(qualification, {
            "slice_id": config["slice_id"], "staged": staged, "evidence_directory": directory.name,
        })
        print(f"Qualified 25 exact tokens and RDMA on {config['name']}")
        return

    qualified = read_json(qualification)
    if qualified["staged"] != staged:
        raise ValueError("Qualify the staged payload before replaying")
    plan = validate_inputs(run / "inputs")
    directory = run / "captures"
    directory.mkdir()
    for pair in plan:
        methods = (*pair["order"], "hexgen") if mixed else ("hexgen",)
        for method in methods:
            arm(run, directory, method, port, pair["run"], pair)
            port += 1


if __name__ == "__main__":
    main()
