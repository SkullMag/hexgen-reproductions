"""Coordinate one qualified FP16 measurement on a qualified FABRIC fleet."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ARCH = PROJECT / "archive"
FOUR = PROJECT.parent / "fabric-figure6-qwen/fabric/four-gpu"
sys.path[:0] = [str(FOUR), str(ARCH)]
from copy_archive import compact_text, copy_file
from common import REVISION, digest, dump, load_case
import fixed_router
from controller import base, rank_roles, validate
from h3_resident_launcher import qualified_plan, render as render_resident, role_seed_plan
from timing_gate import timing_slot
import tranche
from roles import read_h3_role_seeds, roles

ENGINE = {"H1": "hexgen", "H2": "hexgen2", "H3": "hexgen3"}


def release_source():
    # The guest gets a git archive with the measured commit recorded separately.
    cfg = base.REPO.parent / "inputs/runner.json"
    if not (base.REPO / ".git").exists() and cfg.is_file():
        info = json.loads(cfg.read_bytes())
        if not re.fullmatch("[0-9a-f]{40}", info["code_commit"]):
            raise ValueError("Invalid source revision")
        if digest(base.REPO.parent / "runtime.tar.gz") != info["source_sha256"]:
            raise ValueError("Controller archive changed")
        return info
    return None


def controller_snapshot():
    paths = [Path(__file__), HERE / "copy_archive.py", HERE / "timing_gate.py", HERE / "guest_capacity.py",
             HERE / "h3_process_controls.py", HERE / "replay_source.py", HERE / "tranche.py", ARCH / "common.py", Path(base.__file__)]
    paths += [FOUR / n for n in ("controller.py", "roles.py", "kv_launch.py", "h3_resident_launcher.py")]
    info = release_source()
    revision = info["code_commit"] if info else subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    return time.time_ns(), revision, {str(p.resolve().relative_to(base.REPO)): p.read_bytes() for p in paths}


def save_controller_snapshot(life, name, snapshot, command):
    when, revision, sources = snapshot
    root = life / "controller-source"
    root.mkdir(exist_ok=True)
    hashes = {}
    for path, data in sources.items():
        checksum = hashlib.sha256(data).hexdigest()
        saved = root / (checksum + ".py")
        if not saved.exists():
            saved.write_bytes(data)
        hashes[path] = saved.name
    dump(root / (name + ".json"), {"schema_version":1, "utc_ns":when, "checkout_commit":revision,
                                    "argv":command, "cwd":str(Path.cwd()), "python":sys.version, "sources":hashes})


def fetch_tree(ssh, role, remote, out):
    with out.open("xb") as f:
        ssh(role, f'tar czf - -C "$HOME/{remote}" .', stdout=f, timeout=900)


def unpack(archive, target):
    target.mkdir(parents=True)
    with tarfile.open(archive) as stream:
        stream.extractall(target, filter="data")


def measure(args, invocation):
    case, prompts, _ = load_case(args.case)
    if args.profile_request_id and args.profile_request_id not in {p["request_id"] for p in prompts}:
        raise ValueError("Select a wire request ID from this frozen case")
    config = json.loads(args.placement.read_text())
    cohort=None
    if args.length_cohort or args.cohort_plan:
        if not (args.length_cohort and args.cohort_plan and args.purpose=="length_sweep" and args.fleet=="C"):
            raise ValueError("Both observed cohort and plan are required for a bound length-sweep deployment")
        cohort=json.loads(args.length_cohort.read_bytes())
        if (cohort["slice_id"]!=config["slice_id"] or cohort["placement_sha256"]!=digest(args.placement) or
                cohort["plan_sha256"]!=digest(args.cohort_plan) or set(cohort["observed_roles"])!=set(config["nodes"])):
            raise ValueError("The physical cohort receipt differs from the current assigned deployment")
    if args.purpose == "placement_comparison":
        from placement_cohorts import require_cern_local
        require_cern_local(config)
    receipt = json.loads(args.qualified.read_text())
    checks = {"schema_version": 1, "fleet": args.fleet, "engine": args.engine, "slice_id": config["slice_id"],
              "precision": "fp16", "model_revision": REVISION, "status": "qualified"}
    if any(receipt.get(k) != v for k, v in checks.items()):
        raise ValueError("Qualification does not match this engine, model, precision and placement")
    router_role = None
    if args.engine == "H3":
        router_role = fixed_router.check_receipt(receipt, args.fleet, config["slice_id"],
            lambda key, ref: args.qualified.parent / ref["path"])
        if args.buffered or args.response_path_variant != fixed_router.VARIANT:
            raise ValueError("New H3 runs require the qualified fixed streaming path")
    resident_plan = qualified_plan(receipt, args.qualified)
    if resident_plan and args.purpose=="star_factors" and json.loads(resident_plan.read_bytes()).get("routed_ffn_channels_by_tp_rank"):
        raise ValueError("The separately enrolled unequal-FFN B pilot cannot populate a primary STAR matrix cell")
    if resident_plan:
        render_resident(base.CERN / 'launch-hexgen3.sh', resident_plan, config['nodes'])
    kv_proof = None
    if args.kv_transport == "gloo":
        sys.path.insert(0, str(PROJECT / "engine"))
        from kv_transport_control import validate_evidence
        from profile_code import live as live_code
        kv_proof = validate_evidence(args.variant_evidence, {
            "fleet": args.fleet, "engine": args.engine, "slice_id": config["slice_id"], "precision": "fp16",
            "model_revision": REVISION, "case_sha256": digest(args.case / "case.json"),
            "deployment_sha256": digest(args.qualified)})
        if digest(base.CERN / "launch-baseline.sh") != kv_proof["evidence_files"]["launch-baseline.sh"]:
            raise ValueError("Current native launcher differs from validated control")
        nodes = [group[0] for group in validate(config,args.fleet)]
        if live_code(HERE,args.placement.parent,"H2",nodes,base) != kv_proof["ordinary_code"]:
            raise ValueError("An engine, ordinary launcher or collector source differs from the comparator")
    afd_microbatches = receipt.get("afd_microbatches", 2)
    if args.engine == "H3":
        if type(afd_microbatches) is not int or afd_microbatches not in (1, 2):
            raise ValueError("Invalid qualified H3 attention/FFN microbatch count")
        if args.fleet in ("A", "B","STAR") and "afd_microbatches" not in receipt:
            raise ValueError("Turing H3 requires its observed, qualified attention/FFN configuration")
    ranks = rank_roles(args.fleet)
    rank_groups = validate(config, args.fleet)
    index = json.loads((args.case.parent / "index.json").read_text())
    if not any(entry["case_id"] == case["case_id"] and entry["case_sha256"] == digest(args.case / "case.json")
               for entry in index["cases"]):
        raise ValueError("Case differs from the frozen index")
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", args.attempt_id):
        raise ValueError("Invalid attempt ID")
    aid = args.attempt_id
    limited = tranche.active(args.global_lock)
    run_id = tranche.enrolled_run(args.fleet, args.engine, case["case_id"], args.purpose, limited, args.star_assignment)
    if args.purpose=="star_factors" and (case["window_s"]!=300 or args.star_assignment!=config.get("star_assignment")
            or config.get("fleet")!="STAR" or not aid.startswith(run_id+"-")):
        raise ValueError("STAR case, placement or attempt differs from enrollment")
    if args.purpose=="star_factors":
        if (receipt.get("star_assignment")!=args.star_assignment or receipt["evidence"]["placement"]["sha256"]!=digest(args.placement)
                or any(len(row["input_ids"])>receipt.get("qualification_length_cap",1024)
                       or row["max_new_tokens"]>receipt["qualification_output_cap"] for row in prompts)):
            raise ValueError("STAR receipt does not qualify this physical assignment and shape")
    if args.purpose in ("rate_sweep", "length_sweep") and case["window_s"] != 300:
        raise ValueError("Rate sweep requires 300-second frozen cases")
    if args.purpose == "length_sweep":
        length, = [n for n in tranche.LENGTH_WORKLOADS if tranche.length_case(n) == case["case_id"]]
        if (case["offered"], case["rate_rpm"], case["seed"], len(prompts)) != (87, 12, 20261202, 87):
            raise ValueError("The input-length sweep requires the frozen 87-arrival schedule")
        if length > receipt.get("qualification_length_cap", 1024):
            raise ValueError("Input length exceeds the live qualification scope")
        if any(len(row["input_ids"]) != length or row["max_new_tokens"] != 64 for row in prompts):
            raise ValueError("Case input or output lengths differ from the enrolled factor")
    if (router_role or limited or args.purpose in ("placement_comparison", "rate_sweep", "length_sweep")) and not aid.startswith(run_id + "-"):
        raise ValueError("Use the enrolled run ID as the attempt prefix")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    life = root / "lifecycle"
    for name in ("lifecycle", "events", "telemetry", "qualifications"):
        (root / name).mkdir()
    save_controller_snapshot(life, "invocation", invocation, [sys.executable, *sys.argv])
    shutil.copy2(args.placement, root / "placement.json")
    shutil.copy2(args.qualified, root / "qualifications/deployment.json")
    expected = (args.qualified.parent / receipt["reference_tokens"]).resolve()
    shutil.copy2(expected, root / "qualifications/reference-tokens.json")
    evidence_index = {}
    for label, item in receipt.get("evidence", {}).items():
        source = (args.qualified.parent / item["path"]).resolve(strict=True)
        expected_hash = item["sha256"]
        if digest(source) != expected_hash:
            raise ValueError(f"Changed qualification evidence: {label}")
        # Address by content so the original receipt remains fully resolvable in a copied archive.
        relative = Path("qualifications") / "files" / expected_hash / source.name
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            copy_file(source, target)
        evidence_index[label] = {"archive_path": relative.as_posix(), "original_path": item["path"], "sha256": expected_hash}
    dump(root / "qualifications/evidence-index.json", evidence_index)
    nodes = config["nodes"]
    unique = [group[0] for group in rank_groups] + ["loadgen"]
    engine = ENGINE[args.engine]
    guest_root = "hexgen3-openr1" if args.engine == "H3" else "hexgen2-qwen"
    remote = "campaign-raw/" + aid
    scripts = [ARCH / n for n in ("common.py", "replay.py", "sample.py", "guest_run.py", "shutdown_probe.py")]
    scripts += [HERE / "host_state.py"]
    payload = life / "payload.tgz"
    base.archive(payload, [(p, p.name) for p in scripts] + [(base.EXPERIMENT / "qualification.jsonl", "warmup.jsonl"),
                 (expected, "reference.json"), (args.case, "case")])
    manifest = {**checks, "schema_version": 1, "run_id": run_id, "attempt_id": aid, "engine": args.engine,
                **{k: case[k] for k in ["workload", "rate_rpm", "seed", "window_s", "offered", "sha256"]},
                "batch_one": args.batch_one, "detailed": bool(args.profile_request_id),
                "profile_request_id": args.profile_request_id, "buffered_response": args.engine != "H3" or args.buffered,
                "source_commit": invocation[1], "controller_invocation": "lifecycle/controller-source/invocation.json",
                "timeout_from_scheduled_s": 180, "max_drain_after_window_s": 240, "autoscaling": "disabled",
                "telemetry_interval_s": 1, "telemetry_nodes": unique, "precision": "fp16",
                "payload_sha256": digest(payload), "case_sha256": digest(args.case / "case.json"),
                "reference_tokens_sha256": digest(expected), "effective_settings": "lifecycle/<node>-effective.json",
                "routing": "single fixed deployment endpoint", "placement": "placement.json",
                "effective_commands": "lifecycle/engine/start-*/commands.jsonl and lifecycle/commands.jsonl",
                "roles": roles(engine, ranks), "transport_qualification": "qualifications/deployment.json",
                "warmup": "three archived prompts, matched to the qualified FP16 reference on fresh workers",
                "unavailable": {"per_kernel_timing": "see separate matched profiling attempt"}}
    manifest.pop("status")
    manifest["experiment_purpose"] = args.purpose
    if args.purpose=="star_factors" and config.get("star_plan_fleet") in ("ncsa-gt","fiu-mixed"):
        local = config["star_plan_fleet"] == "fiu-mixed"
        manifest.update(star_assignment=args.star_assignment,placement_cohort_name="FIU-MIXED" if local else "NCSA-GATECH",
                        physical_fleet=config["star_plan_fleet"],network_type="L2Bridge" if local else "L2STS",
                        resolution_of_checkpoint="pinned checkpoint verified on each GPU VM's local disk before qualification",
                        controller_transport="Loadgen SSH to GPU VMs via management if reachable, otherwise private L2. See controller SSH routing log.")
    elif args.purpose=="star_factors":
        manifest.update(star_assignment=args.star_assignment,placement_cohort_name="Star"+args.star_assignment,
                        resolution_of_checkpoint="pinned weights on STAR prefill read-only export to both decode guests",
                        controller_transport="loadgen to GPU VMs via STAR experiment L2, loadgen to itself via loopback; compress and audit between scored arms",
                        nfs_traffic_source="telemetry/checkpoint_nfs cumulative per-second Linux client mountstats when mounted")

    if cohort:
        copy_file(args.length_cohort,life/"physical-cohort.json")
        copy_file(args.cohort_plan,life/"reservation-plan.json")
        manifest.update(placement_cohort_name=cohort["placement_cohort"],placement_cohort_path="lifecycle/physical-cohort.json",
                        placement_cohort_sha256=digest(args.length_cohort),reservation_plan_path="lifecycle/reservation-plan.json",
                        reservation_plan_sha256=cohort["plan_sha256"])
    placement_plan = tranche.PLACEMENT_PLANS.get(run_id.partition("-")[0])
    long_case = tranche.placement_cases(placement_plan)[run_id] if placement_plan else None
    if long_case and long_case["case_sha256"] != manifest["case_sha256"]:
        raise ValueError("Frozen long-workload case differs from enrollment")
    if limited or long_case:
        copy_file(placement_plan or tranche.PLAN, life / "decision-tranche.json")
        manifest["decision_tranche_sha256"] = digest(life / "decision-tranche.json")
    if args.purpose == "placement_comparison":
        manifest["placement_cohort_name"] = run_id.partition("-")[0] + "-all-CERN"
    manifest["post_client_server_observation_s"] = 240
    if args.engine == "H2":
        manifest["kv_transport"] = args.kv_transport
        if kv_proof:
            manifest["kv_transport_control"] = {"reference_attempt": kv_proof["ordinary_attempt"],
                "expected_backend": "gloo", "staging": "cpu", "pipeline_backend": "nccl",
                "receipt": "lifecycle/variant-evidence/kv-transport-receipt.json"}
    frozen_seeds = role_seed_plan(json.loads(resident_plan.read_bytes()), run_id) if resident_plan else None
    seed_path = None
    if router_role:
        if long_case:
            plan = long_case["role_seeds"]
        elif frozen_seeds:
            plan = frozen_seeds
        else:
            rank_names = {name for _, name in manifest["roles"]} - {"router", "stepmesh-scheduler"}
            if args.purpose in ("rate_sweep", "length_sweep", "star_factors"):
                plan = fixed_router.frozen_role_seeds(case, manifest["case_sha256"], run_id, rank_names)
            else:
                plan = fixed_router.seed_plan(HERE / "released-H3-baseline.json", args.fleet, case,
                                              manifest["case_sha256"], run_id, rank_names)
        seed_path = root / "qualifications/h3-role-seeds.json"
        if args.h3_role_seeds:
            shutil.copyfile(args.h3_role_seeds, seed_path)
        else:
            seed_path.write_text(json.dumps(plan, indent=2) + "\n")
        values = read_h3_role_seeds(seed_path, run_id, ranks)
        if long_case and json.loads(seed_path.read_bytes()) != plan:
            raise ValueError("H3 startup seeds must reproduce the enrolled all-CERN control")
        if values != plan["role_seeds"]:
            raise ValueError("H3 role seeds differ from the frozen campaign replay")
        manifest["h3_role_seeds"] = {"sha256": digest(seed_path), "role_seeds": values,
                                    "archive_path": str(seed_path.relative_to(root))}
        if frozen_seeds:
            original_seed_proof = evidence_index.get("original_h3_seed_source", {})
            if original_seed_proof.get("sha256") != frozen_seeds["source_evidence_sha256"]:
                raise ValueError("Resident seed source is missing from the verified deployment evidence")
            manifest["h3_role_seeds"]["source_attempt_id"] = frozen_seeds["source_attempt_id"]
            manifest["h3_role_seeds"]["source_evidence_sha256"] = frozen_seeds["source_evidence_sha256"]
    manifest["response_path_variant"] = args.response_path_variant
    if args.engine == "H3":
        manifest.update(engine_version=fixed_router.VERSION, router_source_sha256=fixed_router.FIXED_SHA,
                        router_patch_sha256=fixed_router.PATCH_SHA)
        manifest["afd_microbatches"] = afd_microbatches
        if receipt.get("deployment_variant"):
            manifest["deployment_variant"] = receipt["deployment_variant"]
        if resident_plan:
            proof = evidence_index["h3_resident_plan"]
            resident_plan = root / proof["archive_path"]
            manifest["h3_resident_plan"] = {**proof, "parameters": json.loads(resident_plan.read_bytes())}
        manifest["decode_max_running_requests"] = 1 if args.batch_one else receipt.get("decode_max_running_requests", 16)
        manifest["unavailable"].update({
            "kv_handoff_bytes": "Mooncake journals record bootstrap and KV arrival, without a counted byte total per request",
            "tokens_per_routed_expert": "The default FFN journals expose rank and microbatch activity without per-expert token histograms",
        })
        if "expert_backend_by_role" in receipt:
            manifest["expert_backend_by_role"] = receipt["expert_backend_by_role"]
    if args.variant_evidence:
        target = life / "variant-evidence"
        shutil.copytree(args.variant_evidence, target, copy_function=copy_file)
        manifest["response_path_evidence"] = "lifecycle/variant-evidence"
    dump(root / "manifest.json", manifest)
    # The checkout can advance while this invocation waits for the inter-fleet lock.
    # Preserve the source bytes for both invocations and the post-wait tree state.
    info = release_source()
    if info: dump(life/"source-release.json", info)
    patch_base = info["code_commit"] if info else subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"],text=True).strip()
    (life / "repo-patch-base.txt").write_text(patch_base + "\n")
    (life / "repo.patch").write_bytes(b"" if info else subprocess.check_output(["git", "-C", str(HERE), "diff", patch_base, "--", ":/hexgen1", ":/hexgen2", ":/hexgen3"]))
    def log(role, cmd):
        with (life / "commands.jsonl").open("a") as f:
            print(json.dumps({"schema_version": 1, "run_id": run_id, "attempt_id": aid, "role": role,
                              "utc_ns": time.time_ns(), "command": cmd}), file=f)
    def ssh(role, cmd, **kwargs):
        log(role, cmd)
        return base.ssh(root, role, cmd, check=True, **kwargs)
    def action(what):
        cmd = [sys.executable, str(FOUR / "roles.py"), what, "--run-dir", str(root), "--fleet", args.fleet,
               "--engine", engine, "--run-id", run_id, "--attempt-id", aid]
        if what == "start" and seed_path is not None:
            cmd += ["--h3-role-seeds", str(seed_path)]
        if args.batch_one:
            cmd.append("--batch-one")
        if args.kv_transport == "gloo" and what == "start":
            cmd += ["--kv-transport", "gloo"]
        if args.engine == "H3":
            cmd += ["--afd-microbatches", str(afd_microbatches)]
            if resident_plan and what == "start":
                cmd += ["--h3-resident-plan", str(resident_plan)]
        if args.profile_request_id:
            cmd += ["--detailed", "--profile-request-id", args.profile_request_id]
        save_controller_snapshot(life, what, controller_snapshot(), cmd)
        log("controller", cmd)
        with (life / (what + ".log")).open("ab") as out:
            subprocess.run(cmd, check=True, stdout=out, stderr=subprocess.STDOUT)
    def parallel(fn):
        with ThreadPoolExecutor(max_workers=len(unique)) as pool:
            return list(pool.map(fn, unique))
    def setup(node):
        probe = shlex.join(["python3", "-c", (HERE / "guest_capacity.py").read_text(), run_id, aid, node])
        with (life / (node + "-filesystem.json")).open("xb") as out:
            ssh(node, f'mkdir -p "$HOME/campaign-raw" && mkdir "$HOME/{remote}" && ' + probe, stdout=out, timeout=45)
        with (life / (node + "-upload.log")).open("wb") as out:
            base.upload(root, node, payload, remote, out)
    def localclock(name):
        cmd = [sys.executable, str(ARCH / "clock_probe.py"), "--loadgen", "loadgen", "--ssh-config", config["ssh_config"],
               "--ssh-key", config["ssh_key"], "--output", str(life / name), "--run-id", run_id, "--attempt-id", aid]
        for node in unique:
            addr = nodes[node]
            cmd += ["--node", f'{node}={addr["username"]}@{addr["management_ip"]}']
        log("controller", cmd)
        subprocess.run(cmd, check=True)
        observed = json.loads((life / name).read_text())["clock_uncertainty_ns"]
        previous = manifest.get("clock_uncertainty_ns", observed)
        if observed.keys() != previous.keys():
            raise ValueError("Clock probes do not cover the same participant roles")
        manifest["clock_uncertainty_ns"] = {node:max(uncertainty, previous[node]) for node, uncertainty in observed.items()}
        manifest.setdefault("clock_probe_files", []).append("lifecycle/" + name)
    native = '"$HOME/hexgen2-qwen/.venv/bin/python"'
    cpupy = '"$HOME/openr1-controller/.venv/bin/python"'
    def sample_start(node):
        proc = cpupy if node == "loadgen" else native
        pidfiles = ["supervisor.pid"] if node == "loadgen" else [
            f'"$HOME/{guest_root}/{aid}/{name}.pid"' for rank, name in roles(engine, ranks)
            if nodes[ranks[rank]]["management_ip"] == nodes[node]["management_ip"]]
        cmd = (f'cd "$HOME/{remote}" && set -eu; args=(); for file in {" ".join(pidfiles)}; do '
               'pid=$(cat "$file"); kill -0 "$pid"; args+=(--pid "$pid"); done; '
               f'nohup {proc} sample.py --run-id {run_id} --attempt-id {aid} --node {node} '
               '--output telemetry.jsonl "${args[@]}" >sample.log 2>&1 </dev/null & echo $! >sampler.pid; '
               'for i in $(seq 1 40); do [[ ! -s telemetry.jsonl ]] || break; '
               'kill -0 "$(cat sampler.pid)" || { cat sample.log >&2; break; }; sleep 1; done; test -s telemetry.jsonl')
        ssh(node, cmd, timeout=60)
        effective = life / (node + "-effective.json")
        with effective.open("wb") as out:
            ssh(node, f'cd "$HOME/{remote}" && {proc} host_state.py {run_id} {aid} {node}', stdout=out, timeout=240)
        if node == "loadgen":
            args_for_probe = shlex.join(["-c", (HERE / "replay_source.py").read_text(), run_id, aid])
            command = f'cd "$HOME/{remote}" && PYTHONPATH="$HOME/openr1-controller/hexgen2/source" {cpupy} {args_for_probe}'
            with (life / "comparison-client-source.json").open("xb") as out:
                ssh(node, command, stdout=out, timeout=45)
        if args.engine == "H3":
            pids = [str(p["pid"]) for p in json.loads(effective.read_bytes())["effective_processes"]]
            command = shlex.join(["python3", "-c", (HERE / "h3_process_controls.py").read_text(), run_id, aid, node, *pids])
            with (life / (node + "-h3-process-controls.json")).open("xb") as out:
                ssh(node, command, stdout=out, timeout=45)
    def barrier(marker, seconds):
        ssh("loadgen", f'cd "$HOME/{remote}" && for i in $(seq 1 {seconds}); do '
            f'[[ ! -s guest/{marker} && ! -e supervisor.exit ]] || break; sleep 1; done; test -s guest/{marker}', timeout=seconds+45)
    def recover_host(node):
        ssh(node, f'cd "$HOME/{remote}" && if [[ -s sampler.pid ]]; then '
            'p=$(cat sampler.pid); if [[ -r /proc/$p/cmdline ]] && tr "\\0" "\\n" <"/proc/$p/cmdline" | grep -Fx sample.py >/dev/null; '
            'then kill -TERM "$p"; fi; fi; sleep 2', timeout=15)
        out = life / f"{node}-collection.tgz"
        fetch_tree(ssh, node, remote, out)
        target = life / f"{node}-collected"
        unpack(out, target)
        if (target / "telemetry.jsonl").exists():
            (target / "telemetry.jsonl").rename(root / "telemetry" / (node + ".jsonl"))
        if node == "loadgen" and (target / "guest/client").is_dir():
            (target / "guest/client").rename(root / "client")
        if node == "loadgen" and (target / "guest/lifecycle").is_dir():
            for item in (target / "guest/lifecycle").iterdir():
                item.rename(life / item.name)
    errors = []
    launched = False
    try:
        if router_role:
            command = f'cd "$HOME/hexgen3-openr1" && sha256sum {fixed_router.SOURCE}'
            witness = ssh(router_role, command, capture_output=True, text=True, timeout=45)
            (life / "router-prestart.sha256").write_text(witness.stdout)
            if witness.stdout.strip() != f"{fixed_router.FIXED_SHA}  {fixed_router.SOURCE}":
                raise ValueError("Router source differs from the qualified fixed version before launch")
        parallel(setup)
        localclock("clocks.json")
        dump(root / "manifest.json", manifest)
        launched = True
        action("start")
        started, = (root / aid).glob("start-*/started.json")
        endpoint = json.loads(started.read_text())["endpoint"]
        params = ["guest_run.py", "--attempt-dir", "guest", "--case", "case", "--run-id", run_id,
                  "--server-drain-s", str(manifest["post_client_server_observation_s"]),
                  "--attempt-id", aid, "--endpoint", endpoint, "--request-format", "sglang" if args.engine == "H3" else "hexgen2",
                  "--warmup-trace", "warmup.jsonl", "--reference", "reference.json", "--gate", "measured-gate.json"]
        if args.buffered:
            params.append("--buffered")
        if args.engine == "H3":
            for role, port in [(ranks[0], 8301), (ranks[-1], 8302)]:
                params += ["--status-url", f'http://{nodes[role]["address"]}:{port}/get_load']
        program = (f'cd "$HOME/{remote}"; for i in {{1..600}}; do [[ -f warmup-gate ]] && break; sleep 1; done; '
                   f'test -f warmup-gate || exit 2; export PYTHONPATH="$HOME/openr1-controller/hexgen2/source"; '
                   f'{cpupy} {shlex.join(params)}; status=$?; echo "$status" > supervisor.exit; exit "$status"')
        ssh("loadgen", f'cd "$HOME/{remote}" && {{ nohup setsid bash -c {shlex.quote(program)} '
            '>supervisor.log 2>&1 </dev/null & echo $! >supervisor.pid; }', timeout=35)
        parallel(sample_start)
        if router_role:
            fixed_router.check_runtime(root, manifest, router_role)
        time.sleep(max(manifest["clock_uncertainty_ns"].values()) / 1e9 + 2)
        ssh("loadgen", f'touch "$HOME/{remote}/warmup-gate"', timeout=30)
        barrier("lifecycle/ready-for-gate.json", 720)
        gate = shlex.quote(json.dumps({"run_id": run_id, "attempt_id": aid}))
        ssh("loadgen", f'cd "$HOME/{remote}" && echo {gate} > measured-gate.tmp && mv measured-gate.tmp measured-gate.json', timeout=30)
        # Detached supervisor persists through a management reconnect. Only the CPU clock scores the run.
        deadline = time.monotonic() + 1250
        while time.monotonic() < deadline:
            try:
                code = ssh("loadgen", f'cd "$HOME/{remote}" && if [[ -f supervisor.exit ]]; then cat supervisor.exit; else echo running; fi',
                           capture_output=True, text=True, timeout=35).stdout.strip()
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                time.sleep(8)
                continue
            if code != "running":
                if code != "0":
                    raise RuntimeError(f"Guest supervisor exit {code}")
                break
            time.sleep(12)
        else:
            raise TimeoutError("Guest supervisor has not reported completion")
        for name in ("clocks-after.json", "clocks-after-retry.json"):
            try:
                localclock(name)
                break
            except (OSError, subprocess.SubprocessError) as err:
                with (life / "clock-probe-errors.jsonl").open("a") as stream:
                    print(json.dumps({"schema_version":1,"utc_ns":time.time_ns(),"target":name,"error":str(err)}), file=stream)
        else:
            manifest["unavailable"]["post_drain_clock_probe"] = "Both post-drain SSH probe attempts failed. See lifecycle/clock-probe-errors.jsonl."
        time.sleep(max(manifest["clock_uncertainty_ns"].values()) / 1e9 + 2)
    finally:
        if launched:
            try:
                cmd = (f'cd "$HOME/{remote}" && if [[ -s guest/lifecycle/guest-events.jsonl ]]; then '
                       f'PYTHONPATH="$HOME/openr1-controller/hexgen2/source" {cpupy} shutdown_probe.py --attempt-dir guest; fi')
                with (life / "pre-shutdown-probe.log").open("wb") as out:
                    ssh("loadgen", cmd, stdout=out, stderr=subprocess.STDOUT, timeout=60)
            except (OSError, subprocess.SubprocessError) as error:
                errors.append(str(error))
            for what in ["stop", "capture"]:
                try:
                    action(what)
                except (OSError, subprocess.SubprocessError) as error:
                    errors.append(str(error))
        with ThreadPoolExecutor(max_workers=len(unique)) as pool:
            futures = [pool.submit(recover_host, node) for node in unique]
            for future in futures:
                try:
                    future.result()
                except Exception as error:
                    errors.append(str(error))
        if (root / aid).is_dir():
            (root / aid).rename(life / "engine")
            for blob in (life / "engine").glob("capture-*/*.tgz"):
                with tarfile.open(blob) as stream:
                    for row in stream:
                        path = Path(row.name)
                        if row.isfile() and path.parent.name == "events" and path.suffix == ".jsonl":
                            with (root / "events" / f"{blob.stem}-{path.name}").open("xb") as out:
                                shutil.copyfileobj(stream.extractfile(row), out)
        dump(life / "collection.json", {"errors": errors, "utc_ns": time.time_ns()})
    if errors:
        raise RuntimeError(f"Captured partial attempt; {errors}")
    if frozen_seeds:
        observed = life / "h3-effective-runtime.json"
        cmd = [sys.executable, str(PROJECT / "engine/h3_runtime_args.py"), "--attempt", str(root),
               "--baseline", str(root / original_seed_proof["archive_path"]), "--resident-plan", str(resident_plan),
               "--afd-microbatches", str(afd_microbatches), "--require-applied", "--output", str(observed)]
        if args.batch_one:
            cmd.append("--batch-one")
        log("controller", cmd)
        subprocess.run(cmd,check=True)
        manifest["h3_role_seeds"]["effective_runtime"] = {"archive_path":str(observed.relative_to(root)),
                                                          "sha256":digest(observed)}
    ready = json.loads((life / "ready-for-gate.json").read_text())
    manifest["warmup_start_utc_ns"] = ready["warmup_start_utc_ns"]
    dump(root / "manifest.json", manifest)
    compact_text(root)
    subprocess.run([sys.executable, str(ARCH / "audit.py"), str(root), "--seal"], check=True)
    subprocess.run([sys.executable, str(ARCH / "audit.py"), str(root), "--frozen-index", str(args.case.parent / "index.json"),
                    "--output", str(root.with_name(root.name + "-audit"))], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "placement", "qualified", "output", "global-lock"):
        ap.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=True)
    ap.add_argument("--engine", choices=ENGINE, required=True)
    ap.add_argument("--fleet", choices=["A", "B", "C", "D", "STAR"], required=True)
    ap.add_argument("--attempt-id", required=True)
    ap.add_argument("--h3-role-seeds", type=Path, help="Freeze five per-role SGLang process seeds in a matched auxiliary replay")
    ap.add_argument("--batch-one", action="store_true")
    ap.add_argument("--buffered", action="store_true", help="Use buffered H3 warmup and replay after matching qualification")
    ap.add_argument("--kv-transport", choices=["nccl", "gloo"], default="nccl")
    ap.add_argument("--length-cohort",type=Path,help="Observed length-sweep role and host evidence")
    ap.add_argument("--cohort-plan",type=Path)
    ap.add_argument("--purpose", choices=["matrix", "diagnostic", "profile_control", "placement_comparison", "rate_sweep", "length_sweep", "star_factors"], default="matrix")
    ap.add_argument("--response-path-variant", choices=["default", "hold_prefill_response", "buffered"], default="default")
    ap.add_argument("--variant-evidence", type=Path, help="Directory containing the patch and guest before/after hash evidence")
    ap.add_argument("--star-assignment",choices=("A","B"))
    ap.add_argument("--profile-request-id", help="Capture a bounded CUDA profile around a wire ID from a prior matched replay")
    a = ap.parse_args()
    limited = tranche.active(a.global_lock)
    if limited and (a.profile_request_id or a.batch_one):
        ap.error("Detailed profiles and batch controls are deferred in decision-tranche.json")
    try:
        tranche.enrolled_run(a.fleet, a.engine, a.case.name, a.purpose, limited, a.star_assignment)
    except ValueError as exc:
        ap.error(str(exc))
    if a.h3_role_seeds and (a.engine != "H3" or not (a.profile_request_id or a.purpose in ("diagnostic", "profile_control") or (a.purpose == "placement_comparison" and a.attempt_id.partition("-")[0] in tranche.PLACEMENT_PLANS))):
        ap.error("Explicit SGLang process seeds are scoped to matched H3 auxiliary replays")
    if a.kv_transport == "gloo" and (a.engine != "H2" or a.fleet != "C" or a.purpose != "diagnostic"
                                      or not a.variant_evidence or a.batch_one or a.profile_request_id):
        ap.error("CPU-staged KV needs its isolated four-rank C/H2 diagnostic and a live pilot receipt")
    if a.engine == "H3":
        if a.buffered or a.response_path_variant == "buffered":
            ap.error("The deployment campaign requires a streaming H3 client")
        if json.loads(a.qualified.read_bytes()).get("engine_version") != fixed_router.VERSION:
            ap.error("Released-router H3 launches are paused; supply H3fixed-qualified.json for this fleet")
        a.response_path_variant = fixed_router.VARIANT
    elif a.response_path_variant != "default":
        ap.error("Router variants apply to H3")
    invocation = controller_snapshot()
    first_pair = (a.fleet == "D" and a.engine in ("H2", "H3") and a.case.name == "W1-r04-s20261202"
                  and a.purpose == "matrix" and not a.profile_request_id and not a.batch_one)
    with timing_slot(a.global_lock, priority=first_pair):
        measure(a, invocation)
