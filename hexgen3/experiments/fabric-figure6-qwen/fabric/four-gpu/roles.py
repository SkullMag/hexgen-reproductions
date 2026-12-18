"""Run scoped qualification, start and stop campaign workers, and retain their output."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shlex
import tarfile
import time

from controller import base, FOUR, MODELS, ROLES, rank_roles, validate
from kv_launch import GLOO_LAUNCH, host_staged_launcher
from h3_resident_launcher import render as render_resident_launcher, role_seed_plan

ENGINES = ("hexgen", "hexgen2", "hexgen3")


def remote(args, role, command, **kwargs):
    with (args.output / "commands.jsonl").open("a") as log:
        log.write(json.dumps({"schema_version": 1, "utc_ns": time.time_ns(), "role": role,
                              "command": command}) + "\n")
    return base.ssh(args.run_dir, role, command, check=True, **kwargs)


def engine_env(args, role, label):
    node = args.nodes[role]
    env = {
        "HEXGEN_RUN_ID": args.run_id, "HEXGEN_ATTEMPT_ID": args.attempt_id, "HEXGEN_ROLE": label,
        "HEXGEN_REPLICA": "0", "HEXGEN_WORLD_SIZE": str(len(args.ranks)), "OPENR1_DTYPE": args.dtype,
        "HEXGEN_BIND": node["address"], "HEXGEN_MASTER_ADDR": args.nodes[args.ranks[0]]["address"],
        "HEXGEN_GPU_INDEX": str(node.get("gpu_index", 0)), "HEXGEN_PREFILL_HEAD": args.nodes[args.ranks[0]]["address"],
        "HEXGEN_FFN_HEAD": args.nodes[args.ranks[-2]]["address"], "HEXGEN_ATTN_ADDR": args.nodes[args.ranks[-1]]["address"],
        "OPENR1_BATCH_ONE": str(int(args.batch_one)),
    }
    # On dual-GPU Turing VMs NCCL otherwise stages through host SHM when
    # virtualized PCI peer access is unavailable. Let P2P or NET/IB carry it.
    if any(len(group) > 1 for group in args.guests):
        env["NCCL_SHM_DISABLE"] = "1"
    allocator = args.cuda_allocator
    if allocator is None and args.fleet in ("A","STAR") and args.engine != "hexgen3":
        # The default caching allocator OOMs while loading the T4 half-model.
        allocator = "backend:cudaMallocAsync"
    if allocator and allocator != "default":
        env["PYTORCH_CUDA_ALLOC_CONF"] = allocator
    if args.engine == "hexgen3" and node["gpu"].removeprefix("GPU_") in ("TeslaT4", "RTX6000"):
        env["HEXGEN_TURING_NATIVE_MOE"] = "1"
    if args.engine == "hexgen3":
        env["HEXGEN_AFD_MICROBATCHES"] = str(args.afd_microbatches)
        if label in getattr(args, "server_seeds", {}):
            env["OPENR1_H3_SERVER_SEED"] = str(args.server_seeds[label])
    return env


def command_with_env(env, cmd):
    return shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *cmd])


def roles(engine, ranks=ROLES):
    if engine == "hexgen3":
        ffn, attn = len(ranks) - 2, len(ranks) - 1
        prefill = [(0, "prefill")] if len(ranks) == 3 else [(0, "prefill-0"), (1, "prefill-1")]
        return [*prefill, (0, "router"), (attn, "stepmesh-scheduler"),
                (ffn, "ffn-0"), (attn, "ffn-1"), (attn, "attn")]
    return [(r, f"rank-{r}") for r in range(len(ranks))]


def read_h3_role_seeds(path, run_id, ranks):
    plan = json.loads(path.read_text())
    expected = {name for _, name in roles("hexgen3", ranks)} - {"router", "stepmesh-scheduler"}
    seeds = plan["role_seeds"]
    if (plan.get("schema_version") != 1 or plan.get("run_id") != run_id
            or not (plan.get("source_attempt_id") or
                    (plan.get("seed_source") == "FP16 qualification" and run_id.endswith(("-smoke", "-headroom"))) or
                    (plan.get("seed_source") == "frozen arrival seed and logical role" and
                     re.fullmatch(r"[0-9a-f]{64}", plan.get("source_case_sha256", "")))) or set(seeds) != expected
            or any(type(value) is not int or not 0 <= value < 2**32 for value in seeds.values())):
        raise ValueError("Invalid H3 per-role seed plan for this measured case and placement")
    return seeds


def stage_launchers(args):
    if args.engine == "hexgen3" and args.action in ("start", "stepmesh"):
        files = [(base.CERN / "launch-hexgen3.sh", "launch-hexgen3.sh"),
                 (FOUR / "stepmesh-exchange.py", "stepmesh-exchange.py")]
    else:
        files = [(base.CERN / n, n) for n in ("launch-baseline.sh", "launch-hexgen1.sh")]
        files += [(FOUR / "qualify-rank.sh", "campaign-qualify-rank.sh"), (base.SMOKE / "link-check.py", "link-check.py")]
    if args.kv_transport == "gloo" and args.action == "start":
        diagnostic = args.output / GLOO_LAUNCH
        diagnostic.write_bytes(host_staged_launcher((base.CERN / "launch-baseline.sh").read_bytes()))
        files.append((diagnostic, GLOO_LAUNCH))
    if args.action == "reference":
        files.append((args.trace, f"{args.attempt_id}/requests.jsonl"))
        if args.fleet=="STAR":
            files.append((base.REPO/"hexgen2/source/hexgen2/qwen_sharded_reference.py","hexgen2/source/hexgen2/qwen_sharded_reference.py"))
    if args.h3_resident_plan and args.action == "start":
        alternative = args.output / "launch-h3-resident.sh"
        alternative.write_text(render_resident_launcher(base.CERN/"launch-hexgen3.sh", args.h3_resident_plan, args.nodes))
        files.extend([(alternative, f"{args.attempt_id}/launch-h3-resident.sh"),
                      (args.h3_resident_plan, f"{args.attempt_id}/resident-plan.json")])
    if args.h3_resident_plan and args.action=="start" and json.loads(args.h3_resident_plan.read_bytes()).get("routed_ffn_channels_by_tp_rank"):
        files.extend([(FOUR/"star_ffn_shard.py",f"{args.attempt_id}/star-ffn-hook/star_ffn_shard.py"),
                      (FOUR/"star_ffn_site.py",f"{args.attempt_id}/star-ffn-hook/sitecustomize.py")])
    if args.oom_observer and args.action == "start":
        files.append((FOUR / "oom-observer.py", f"{args.attempt_id}/oom-hook/sitecustomize.py"))
        if args.registration_observer:
            files.append((FOUR / "registration_observer.py", f"{args.attempt_id}/oom-hook/registration_observer.py"))
        if args.h3_resident_plan and json.loads(args.h3_resident_plan.read_bytes()).get('prefill_attention_backend')=='torch_native':
            files.append((FOUR / 't4_sdpa_observer.py', f'{args.attempt_id}/oom-hook/t4_sdpa_observer.py'))
        if args.registration_spans:
            files.append((FOUR / "registration_spans.py", f"{args.attempt_id}/oom-hook/registration_spans.py"))
    payload = args.output / "launchers.tgz"
    base.archive(payload, files)
    destination = args.guest_root
    with ThreadPoolExecutor(max_workers=4) as pool:
        def upload(group):
            role = group[0]
            with (args.output / f"upload-{role}.log").open("wb") as log:
                base.upload(args.run_dir, role, payload, destination, log)
        guests = args.guests
        if args.action in ("transport", "reference", "stepmesh"):
            guests = [g for g in guests if set(args.selected).intersection(g)]
        list(pool.map(upload, guests))


def capture(args, group):
    role = group[0]
    final = args.output / f"{role}.tgz"
    temporary = final.with_suffix(".part")
    with temporary.open("wb") as out:
        remote(args, role, f'cd "$HOME/{args.guest_root}" && tar -czf - {args.attempt_id}', stdout=out, timeout=900)
    with tarfile.open(temporary) as stream:
        for item in stream:
            if item.isfile():
                handle = stream.extractfile(item)
                while handle.read(1 << 20):
                    pass
    temporary.replace(final)


def probe(args):
    reference = args.action == "reference"
    selected = args.selected
    def launch(role):
        rank = selected.index(role)
        env = dict(engine_env(args, role, f"rank-{rank}"), RANK=str(rank), WORLD_SIZE=str(len(selected)),
                   MASTER_PORT=str(args.port), MASTER_ADDR=args.nodes[selected[0]]["address"])
        if reference and args.fleet=="STAR" and len(selected)==2 and args.nodes[selected[0]]["management_ip"]==args.nodes[selected[1]]["management_ip"]:
            env["HEXGEN_COLOCATED_REFERENCE_EXIT"]="1"
        if args.directed:
            env["HEXGEN_LINK_FORWARD_ONLY"] = "1"
        limit = "360" if args.directed else "1800"
        cmd = command_with_env(env, ["timeout", limit, "bash", "campaign-qualify-rank.sh", args.action])
        with (args.output / (role + ".log")).open("wb") as log:
            remote(args, role, 'cd "$HOME/hexgen2-qwen" && ' + cmd, stdout=log, stderr=log, timeout=1860)
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        try:
            list(pool.map(launch, selected))
        finally:
            for group in args.guests:
                if group[0] in selected or any(r in selected for r in group):
                    capture(args, group)
    if not reference:
        verify_transfers(args)


def verify_transfers(args):
    sizes = {8, 4096, 524288, 4194304, 67108864}
    selected = args.selected
    directed = [(0, 1)] if args.directed else [
        (source, target) for source in range(len(selected)) for target in range(len(selected)) if source != target]
    for rank, role in enumerate(selected):
        rows = [json.loads(line) for line in (args.output / f"{role}.log").read_text().splitlines() if line.startswith('{"schema_version":')]
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one transfer receipt from {role}")
        reached = {(r["source"], r["target"], r["bytes"]) for r in rows[0]["results"]}
        expected = {(source, target, n) for source, target in directed if target == rank for n in sizes}
        if reached != expected or len(rows[0]["results"]) != len(expected):
            raise ValueError(f"Incomplete transfer count for {role}")
        vm = next(group[0] for group in args.guests if role in group)
        with tarfile.open(args.output / f"{vm}.tgz") as archive:
            log = archive.extractfile(f"{args.attempt_id}/nccl-{rank}.log").read().decode(errors="replace")
        for peer in range(len(selected)):
            if peer == rank:
                continue
            same_vm = args.nodes[selected[peer]]["management_ip"] == args.nodes[role]["management_ip"]
            for source, target in ((rank, peer), (peer, rank)):
                if (source, target) not in directed:
                    continue
                pair = rf"\b{source}(?:\[\d+\])?\s*->\s*{target}(?:\[\d+\])?(?=\s|\[)"
                evidence = [line for line in log.splitlines() if re.search(pair, line) and "via " in line]
                if args.directed:
                    local_operation = "[send]" if rank == source else "[receive]"
                    evidence = [line for line in evidence if local_operation in line]
                matches = [line for line in evidence if "GDRDMA" in line or (same_vm and "via P2P/" in line)]
                if not matches:
                    raise ValueError(f"{role}: no direct GPU path logged for {source}->{target}; inspect {vm}.tgz")
    receipt = {"schema_version": 1, "utc_ns": time.time_ns(), "passed": True, "bytes": sorted(sizes),
               "roles": list(selected), "directed_links": len(directed)}
    if args.directed:
        receipt.update(directions=[list(selected)], control_backend="gloo", tensor_backend="nccl")
    base.write_json(args.output / "transport.json", receipt)


def start_role(args, rank, name):
    role = args.ranks[rank]
    env = engine_env(args, role, name)
    if args.engine == "hexgen3":
        launcher = f"{args.attempt_id}/launch-h3-resident.sh" if args.h3_resident_plan else "launch-hexgen3.sh"
        launch = ["bash", launcher, name, "info"]
    else:
        script = "launch-baseline.sh" if args.engine == "hexgen2" else "launch-hexgen1.sh"
        if args.kv_transport == "gloo":
            script = GLOO_LAUNCH
        launch = ["bash", script, str(rank), args.attempt_id, str(args.port)]
        if args.audit and args.engine == "hexgen2":
            launch.append("audit")
    root = args.guest_root
    run = args.attempt_id
    record = f"{run}/{name}"
    cmd = (f'set -eu; cd "$HOME/{root}"; mkdir -p {run}/events; '
           f'export HEXGEN_EVENT_DIR="$PWD/{run}/events"; '
           f'test ! -e {record}.pid && test ! -e {record}.log || exit 1; ')
    if args.oom_observer and name not in ("router", "stepmesh-scheduler"):
        cmd += (f'mkdir -p {run}/oom; export HEXGEN_OOM_DIR="$PWD/{run}/oom"; '
                f'export PYTHONPATH="$PWD/{run}/oom-hook${{PYTHONPATH:+:$PYTHONPATH}}"; ')
    if name in ("ffn-0","ffn-1") and args.h3_resident_plan and json.loads(args.h3_resident_plan.read_bytes()).get("routed_ffn_channels_by_tp_rank"):
        cmd += f'export PYTHONPATH="$PWD/{run}/star-ffn-hook${{PYTHONPATH:+:$PYTHONPATH}}"; '
    if args.registration_observer and name not in ("router", "stepmesh-scheduler"):
        cmd += f'export HEXGEN_REGISTRATION_DIR="$PWD/{run}/registration"; '
    if args.detailed:
        env["HEXGEN_PROFILE_REQUEST_ID"] = args.profile_request_id
        cmd += f'mkdir -p {run}/profiles; export HEXGEN_DETAIL=1 HEXGEN_PROFILE_DIR="$PWD/{run}/profiles"; '
    if args.audit:
        cmd += f'mkdir -p {run}/logits/{name}; export HEXGEN_LOGITS_DIR="$PWD/{run}/logits/{name}"; '
    cmd += (f'nohup setsid {command_with_env(env, launch)} > {record}.log 2>&1 </dev/null & '
            f'echo $! > {record}.pid')
    remote(args, role, cmd, timeout=45)


def await_ready(args, host, port, native=False):
    url = f"http://{host}:{port}/health"
    command = (f"curl -fsS --max-time 3 {url}" + (" | grep -Eq '\"ready\": *true'" if native else " >/dev/null"))
    remote(args, "loadgen", f"for i in $(seq 1 240); do if {command}; then exit 0; fi; sleep 2; done; exit 1", timeout=1230)


def start(args):
    jobs = roles(args.engine, args.ranks)
    with ThreadPoolExecutor(max_workers=6) as pool:
        if args.engine == "hexgen3":
            for rank, name in jobs[:-3]:
                start_role(args, rank, name)
            attn = args.nodes[args.ranks[-1]]["address"]
            remote(args, args.ranks[-1], f"for i in $(seq 1 60); do if sudo -n rdma resource show cm_id | grep 'state LISTEN.*{attn}:8123' >/dev/null; then exit 0; fi; sleep 1; done; exit 1", timeout=80)
            list(pool.map(lambda job: start_role(args, *job), jobs[-3:-1]))
            await_ready(args, args.nodes[args.ranks[-2]]["address"], 8303)
            start_role(args, *jobs[-1])
            await_ready(args, attn, 8302)
            await_ready(args, args.nodes[args.ranks[0]]["address"], 8301)
        else:
            list(pool.map(lambda job: start_role(args, *job), jobs))
    port = {"hexgen": 8220, "hexgen2": 8210, "hexgen3": 8300}[args.engine]
    await_ready(args, args.nodes[args.ranks[0]]["address"], port, native=args.engine != "hexgen3")
    base.write_json(args.output / "started.json", {"schema_version": 1, "utc_ns": time.time_ns(),
                    "engine": args.engine, "roles": jobs, "endpoint": f"http://{args.nodes[args.ranks[0]]['address']}:{port}"})


def stop(args, jobs=None):
    # Check PID ownership with the inherited attempt ID before signaling any process group.
    def stop_role(job):
        rank, label = job
        cmd = shlex.join(["python3", "-", args.guest_root, args.attempt_id, label])
        with (FOUR / "stop-group.py").open("rb") as script:
            remote(args, args.ranks[rank], cmd, stdin=script, timeout=45)
    with ThreadPoolExecutor(max_workers=7) as pool:
        list(pool.map(stop_role, jobs or roles(args.engine, args.ranks)))


def stepmesh(args):
    """Exercise the deployed communicator and confirm exact returned GPU payloads."""
    ffn, attn = len(args.ranks) - 2, len(args.ranks) - 1
    jobs = [(attn, "stepmesh-scheduler"), (ffn, "probe-ffn"), (attn, "probe-attn")]
    attn_ip = args.nodes[args.ranks[-1]]["address"]
    try:
        start_role(args, *jobs[0])
        remote(args, args.ranks[-1], f"for i in $(seq 1 60); do if sudo -n rdma resource show cm_id | grep 'state LISTEN.*{attn_ip}:8123' >/dev/null; then exit 0; fi; sleep 1; done; exit 1", timeout=80)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda job: start_role(args, *job), jobs[1:]))
            def wait_result(job):
                rank, label = job
                run = args.attempt_id
                cmd = (f'cd "$HOME/{args.guest_root}"; pid=$(cat {run}/{label}.pid); '
                       'for i in $(seq 1 180); do '
                       f'if [[ -f {run}/{label}.jsonl && "$(wc -l < {run}/{label}.jsonl)" -eq 6 ]]; then exit 0; fi; '
                       'kill -0 "$pid" 2>/dev/null || exit 2; sleep 1; done; exit 1')
                remote(args, args.ranks[rank], cmd, timeout=210)
            list(pool.map(wait_result, jobs[1:]))
    finally:
        try:
            stop(args, jobs)
        finally:
            for group in args.guests:
                if set(group).intersection(args.ranks[-2:]):
                    capture(args, group)
    evidence = {}
    for rank, label in jobs[1:]:
        vm = next(group[0] for group in args.guests if args.ranks[rank] in group)
        with tarfile.open(args.output / f"{vm}.tgz") as tar:
            raw = tar.extractfile(f"{args.attempt_id}/{label}.jsonl")
            rows = [json.loads(line) for line in raw]
            log = tar.extractfile(f"{args.attempt_id}/{label}.log").read().decode(errors="replace")
        transports = sorted(set(re.findall(r"Transport=(RDMA|IPC)", log)))
        same_vm = args.nodes[args.ranks[-2]]["management_ip"] == args.nodes[args.ranks[-1]]["management_ip"]
        if len(rows) != 6 or not all(row["passed"] for row in rows) or not (
            "RDMA" in transports or (same_vm and "IPC" in transports)
        ):
            raise ValueError(f"Missing StepMesh data/transport evidence for {label}")
        evidence[label] = {"samples": rows, "transport_logs": transports}
    if {r["transfer_id"] for r in evidence["probe-ffn"]["samples"]} != {r["transfer_id"] for r in evidence["probe-attn"]["samples"]}:
        raise ValueError("StepMesh round trips differ across endpoints")
    base.write_json(args.output / "stepmesh.json", {"schema_version": 1, "utc_ns": time.time_ns(),
                    "passed": True, "exchanges": evidence})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("transport", "reference", "stepmesh", "start", "stop", "capture"))
    p.add_argument("--run-dir", required=True, type=lambda v: Path(v).resolve())
    p.add_argument("--fleet", choices=MODELS, required=True)
    p.add_argument("--engine", choices=ENGINES, default="hexgen2")
    p.add_argument("--run-id", required=True)
    p.add_argument("--attempt-id", required=True)
    p.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    p.add_argument("--cuda-allocator", choices=("default", "expandable_segments:True", "backend:cudaMallocAsync"),
                   help="Override the native T4 allocator for a matched memory pilot")
    p.add_argument("--afd-microbatches", type=int, choices=(1, 2),
                   default=os.environ.get("HEXGEN_AFD_MICROBATCHES", "2"),
                   help="AFD microbatches per forward pass on both attention and FFN ranks")
    p.add_argument("--port", type=int, default=29671)
    p.add_argument("--trace", type=Path)
    p.add_argument("--pair", choices=("prefill", "decode"), help="Only these two ranks, for reference or partial transport qualification")
    p.add_argument("--reference-single", action="store_true", help="Run the full eager teacher entirely on D's assigned A40")
    p.add_argument("--directed", nargs=2, metavar=("SOURCE", "TARGET"),
                   help="Isolate one GPU tensor direction with an independent Gloo control rendezvous")
    p.add_argument("--kv-transport", choices=("nccl", "gloo"), default="nccl")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--h3-resident-plan", type=Path, help="Explicit A/H3 GPU-resident cache and attention topology")
    p.add_argument("--registration-observer", action="store_true", help="Trace Mooncake registration and the first actual H3 embedding collective during qualification")
    p.add_argument("--registration-spans", action="store_true", help="Collect actual per-call Mooncake source and destination ranges on a bounded T4 pilot")
    p.add_argument("--oom-observer", action="store_true", help="Record allocator events during a separate qualification")
    p.add_argument("--h3-role-seeds", type=Path, help="Pinned SGLang process seed by launched compute role")
    p.add_argument("--batch-one", action="store_true")
    p.add_argument("--detailed", action="store_true", help="Enable expensive capture on a separate matched replay")
    p.add_argument("--profile-request-id", help="Exact wire ID to capture on a detailed matched replay")
    args = p.parse_args()
    if args.registration_spans and not args.registration_observer:
        p.error("--registration-spans requires --registration-observer")
    if args.registration_observer and (not args.oom_observer or args.engine != "hexgen3" or args.action != "start"):
        p.error("Registration observation needs an H3 startup qualification")
    if args.kv_transport == "gloo" and (args.action != "start" or args.engine != "hexgen2" or args.fleet == "D"):
        p.error("The CPU-staged KV intervention needs four-rank HexGen-2 startup")
    if args.h3_resident_plan and (args.engine != "hexgen3" or args.fleet not in ("A","STAR")):
        p.error("--h3-resident-plan requires the A/H3 placement")
    if args.fleet=="STAR" and args.h3_resident_plan:
        from h3_resident_launcher import validate_star_plan
        validate_star_plan(json.loads(args.h3_resident_plan.read_bytes()))
    if args.afd_microbatches not in (1, 2):
        p.error("Expected one or two AFD microbatches")
    if args.action == "start" and args.detailed and not args.profile_request_id:
        p.error("--detailed start requires --profile-request-id")
    if args.profile_request_id and not args.detailed:
        p.error("--profile-request-id requires --detailed")
    for value in (args.run_id, args.attempt_id):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", value):
            p.error("Use safe, short run and attempt IDs")
    if args.action == "reference" and (not args.trace or not args.trace.is_file()):
        p.error("reference needs --trace")
    if args.action == "stepmesh" and args.engine != "hexgen3":
        p.error("stepmesh requires --engine hexgen3")
    config = base.placement(args.run_dir)
    args.guests = validate(config, args.fleet)
    if args.action not in ("reference", "transport") and args.pair:
        p.error("--pair applies to reference or transport only")
    args.ranks = rank_roles(args.fleet)
    if args.h3_role_seeds:
        if (args.engine, args.action) != ("hexgen3", "start"):
            p.error("--h3-role-seeds applies to H3 startup")
        args.server_seeds = read_h3_role_seeds(args.h3_role_seeds, args.run_id, args.ranks)
    args.selected = args.ranks
    if args.reference_single:
        if args.action != "reference" or args.fleet != "D" or args.directed or args.pair:
            p.error("--reference-single is the isolated full-model reference on D's A40")
        args.selected = args.ranks[:1]
    elif args.directed:
        if (args.action != "transport" or args.pair or len(set(args.directed)) != 2
                or not set(args.directed) <= set(args.ranks)):
            p.error("--directed requires two distinct assigned GPU roles and transport mode")
        args.selected = args.directed
    elif args.action == "stepmesh" or args.pair == "decode":
        args.selected = args.ranks[-2:]
    elif args.action == "reference" or args.pair == "prefill":
        args.selected = args.ranks[:2]
    args.nodes = config["nodes"]
    args.guest_root = "hexgen3-openr1" if args.engine == "hexgen3" and args.action not in ("transport", "reference") else "hexgen2-qwen"
    args.output = args.run_dir / args.attempt_id / f"{args.action}-{time.time_ns()}"
    args.output.mkdir(parents=True)
    if args.h3_resident_plan and args.action == "start":
        seed_plan = role_seed_plan(json.loads(args.h3_resident_plan.read_bytes()), args.run_id)
        if seed_plan:
            seed_path = args.output / "resident-role-seeds.json"
            seed_path.write_text(json.dumps(seed_plan, indent=2) + "\n")
            values = read_h3_role_seeds(seed_path, args.run_id, args.ranks)
            if args.h3_role_seeds and args.server_seeds != values:
                raise ValueError("Explicit H3 seeds differ from qualified resident deployment")
            args.server_seeds = values
    if args.action in ("start", "reference", "transport", "stepmesh"):
        stage_launchers(args)
    if args.action in ("reference", "transport"):
        probe(args)
    elif args.action == "stepmesh":
        stepmesh(args)
    elif args.action == "start":
        start(args)
    elif args.action == "stop":
        stop(args)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda group: capture(args, group), args.guests))
    print(args.output)


if __name__ == "__main__":
    main()
