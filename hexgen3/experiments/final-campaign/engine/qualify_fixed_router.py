"""Pin the held-prefill streaming router and qualify its actual FP16 SSE outputs on a bound fleet."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "control"), str(HERE.parents[1] / "fabric-figure6-qwen/fabric")]
from controller import ssh
from qualification_receipt import sha
from router_lifetime import ORIGINAL, DIAGNOSTIC, SOURCE
from h3_runtime_args import recover as runtime_arguments
from timing_gate import timing_slot

from fixed_stream_evidence import PATCH_SHA, VERSION, stream_evidence


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    body = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    if path.is_file():
        if path.read_bytes() != body:
            raise ValueError(f"Existing evidence differs: {path}")
    else:
        with path.open("xb") as out:
            out.write(body)


def run(args):
    stage, out = args.stage, args.output
    placement = read(stage / "placement.json")
    router = "prefill" if args.fleet == "D" else "prefill-1"
    if placement["fleet"] != args.fleet or router not in placement["nodes"]:
        raise ValueError("Placement or serving router differs")
    out.mkdir(parents=True, exist_ok=True)
    def actual():
        cmd = 'cd "$HOME/hexgen3-openr1" && ' + shlex.join(["sha256sum", SOURCE])
        return ssh(stage, router, cmd, check=True, capture_output=True, text=True, timeout=45).stdout.split()[0]
    def references(path):
        return {"path": os.path.relpath(path, args.receipt_out.parent), "sha256":sha(path)}
    def invoke(name, argv):
        record = {"schema_version":1,"utc_ns":time.time_ns(),"argv":[str(v) for v in argv]}
        with (out/"commands.jsonl").open("a") as stream:
            print(json.dumps(record),file=stream)
        with (out/(name+".log")).open("ab") as log:
            subprocess.run(record["argv"],stdout=log,stderr=subprocess.STDOUT,check=True)
    lockpath = stage.parent / (args.fleet+"-owner.lock")
    with lockpath.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        matched_packages = None
        if args.prefix.startswith(("Dlocal-", "Dlong-", "Dconfirm-")):
            from dlocal_package_parity import match
            with timing_slot(args.global_lock):
                matched_packages = match(stage,out,placement)
        patch = HERE/"h3-stream-prefill-lifetime.patch"
        if sha(patch) != PATCH_SHA:
            raise ValueError("Corrected router patch identity differs")
        applied = out/"apply.json"
        if args.applied_receipt is not None:
            if applied.exists() and sha(applied)!=sha(args.applied_receipt):
                raise ValueError("An existing apply receipt differs from the requested original pin")
            if not applied.exists():
                shutil.copyfile(args.applied_receipt, applied)
        if not applied.exists():
            invoke("pin",[sys.executable,HERE/"router_lifetime.py","apply","--run-dir",stage,"--out",applied])
        proof = read(applied)
        if (proof["returncode"] != 0 or proof["slice_id"] != placement["slice_id"] or proof["router_role"] != router
                or proof["source"] != SOURCE or proof["action"] != "apply" or proof["expected_before"] != ORIGINAL
                or proof["expected_after"] != DIAGNOSTIC or proof["patch_sha256"] != PATCH_SHA or actual() != DIAGNOSTIC):
            raise ValueError("Pinned router did not match the applied patch and assigned slice")
        if not (out/patch.name).exists():
            shutil.copyfile(patch,out/patch.name)
        if sha(out/patch.name) != PATCH_SHA:raise ValueError("Stored router patch differs")
        if args.pin_only:
            return
        if not all((args.smoke,args.expected,args.receipt_template,args.receipt_out)) or len(args.pilot)!=3:
            raise ValueError("Full fixed qualification needs smoke, reference, three pilots and deployment evidence template")
        template = read(args.receipt_template)
        if (template["slice_id"] != placement["slice_id"] or template["fleet"] != args.fleet or
                (template["status"] != "qualified" and not (((args.fleet=="C" and args.prefix.startswith("Clength-")) or (args.fleet=="STAR" and args.prefix.startswith(("StarA-","StarB-")))) and template["status"]=="shared_calibration")) or template["precision"] != "fp16"):
            raise ValueError("Underlying verified placement or precision differs")
        def source(name):
            ref=template["evidence"][name]
            path=(args.receipt_template.parent/ref["path"]).resolve()
            if sha(path)!=ref["sha256"]:raise ValueError(f"Template source changed: {name}")
            return path
        if sha(args.expected)!=sha(source("reference_tokens")):
            raise ValueError("Expected tokens differ from the common device reference")
        if args.fleet=="STAR" and args.h3_resident_plan and read(args.h3_resident_plan).get("heterogeneous_ffn_tp"):
            candidate=dict(slice_id=placement["slice_id"],assignment=placement["star_assignment"],plan=sha(args.h3_resident_plan),
                           router=DIAGNOSTIC,smoke=sha(args.smoke),reference=sha(args.expected),pilots=[sha(p) for p in args.pilot],
                           afd_microbatches=args.afd_microbatches,scope=[args.length_cap,args.star_output_cap],
                           mode_seeds={name:sha(args.h3_mode_seed_dir/(name+"-startup-seeds.json")) for name in ("smoke","headroom")})
            if args.timeout_s!=300:candidate["headroom_timeout_s"]=args.timeout_s
            digest=hashlib.sha256(json.dumps(candidate,sort_keys=True).encode()).hexdigest()
            registry=stage/"capacity-candidate-registry";registry.mkdir(exist_ok=True)
            mark=registry/(digest+".json")
            if mark.exists() and read(mark)["attempt"]!=args.prefix:
                raise ValueError("Already exercised the same real STAR GPU candidate: "+read(mark)["attempt"])
            if not mark.exists():save(mark,{"attempt":args.prefix,"candidate":candidate})
        modes = {}
        observed_caps = {}
        for mode, traces in (("smoke",[args.smoke]),("headroom",args.pilot)):
            aid=args.prefix+"-"+mode
            attempt=stage/aid
            cmd=[sys.executable,HERE/"qualify_service.py","--run-dir",stage,"--fleet",args.fleet,"--engine","hexgen3",
                 "--dtype","float16","--mode",mode,"--require-streaming","--attempt-id",aid,"--port",str(args.port),
                 "--afd-microbatches",str(args.afd_microbatches)]
            if mode=="smoke":cmd+=["--expected",args.expected]
            if mode=="headroom" and args.timeout_s!=300:cmd+=["--headroom-timeout-s",str(args.timeout_s)]
            for t in traces:cmd+=["--trace",t]
            if args.h3_resident_plan:cmd+=["--h3-resident-plan",args.h3_resident_plan]
            seed_source = None
            if args.h3_resident_plan and args.fleet!="STAR":
                control = read(args.h3_resident_plan).get("server_seed_control")
                if control:
                    seed_source = control
                if args.h3_role_seeds or args.h3_mode_seed_dir:
                    raise ValueError("Resident worker seeds come from the verified resident plan")
            elif args.h3_role_seeds:
                seed_source = read(args.h3_role_seeds)
            elif args.h3_mode_seed_dir:
                seed_source = read(args.h3_mode_seed_dir / (mode + '-startup-seeds.json'))
            elif template["engine"] == "H3":
                original = source("candidate_"+mode).parent.parent
                recovered = runtime_arguments(original)
                seed_source = {"source_attempt_id":original.name,"role_seeds":recovered["role_seeds"],
                               "source_qualification_sha256":recovered["qualification_summary_sha256"],
                               "source_rank_archive_sha256":recovered["archive_sha256"]}
            if seed_source is not None:
                plan = {**seed_source,"schema_version":1,"run_id":aid}
                filename=out/(mode+"-startup-seeds.json")
                save(filename,plan)
                if not args.h3_resident_plan or args.fleet=="STAR":cmd+=["--h3-role-seeds",filename]
            guard=out/(mode+"-timed-source.json")
            if attempt.exists():
                if not guard.is_file() or read(guard)["router_source_sha256"]!=DIAGNOSTIC:
                    raise ValueError(f"Preserve incomplete attempt {aid}; retry with a fresh prefix/proof")
                if any(sha(p)!=sha(attempt/"qualification"/f"trace-{i}.jsonl") for i,p in enumerate(traces)):
                    raise ValueError("Reused attempt has different qualification traces")
            else:
                with timing_slot(args.global_lock):
                    start=time.time_ns()
                    if actual()!=DIAGNOSTIC:raise ValueError("Router changed before qualification")
                    invoke(mode,cmd)
                    if actual()!=DIAGNOSTIC:raise ValueError("Router changed during qualification")
                    save(guard,{"schema_version":1,"attempt_id":aid,"slice_id":placement["slice_id"],"router_source_sha256":DIAGNOSTIC,
                                "start_utc_ns":start,"end_utc_ns":time.time_ns(),"afd_microbatches":args.afd_microbatches})
            modes[mode]=stream_evidence(attempt,read(args.expected) if mode=="smoke" else None,args.length_cap,args.star_output_cap)
            runtime = runtime_arguments(attempt)
            if seed_source is not None and runtime["role_seeds"]!=seed_source["role_seeds"]:
                raise ValueError("Fixed qualifying roles materialized different startup seeds")
            config = runtime["roles"]
            if any(config[r]["afd_mirco_batch"] != args.afd_microbatches for r in ("attn","ffn-0","ffn-1")):
                raise ValueError("Effective attention or FFN microbatch setting differs")
            observed_caps[mode] = config["attn"]["max_running_requests"]
            if any(v["dtype"] not in ("float16","half") for v in config.values()):
                raise ValueError("Unexpected effective SGLang worker precision")
            save(out/(mode+"-effective-roles.json"),runtime)
        if len(set(observed_caps.values()))!=1:
            raise ValueError("Smoke and memory qualification used different decode admission caps")
        proof_file=out/"fixed-router-stream.json"
        save(proof_file,{"schema_version":1,"engine_version":VERSION,"slice_id":placement["slice_id"],"router_role":router,
             "router_source_sha256":DIAGNOSTIC,"smoke_attempt_id":args.prefix+"-smoke","headroom_attempt_id":args.prefix+"-headroom",
             "smoke_reference_tokens_matched":25,"headroom_successful_requests":12,"observed_first_token":True,
             "observed_multiple_content_chunks":True,"requests":modes})
        bf16=None if args.fleet=="STAR" else source("archived_bf16").parent.parent
        prov=args.provenance or source(next(k for k in template["evidence"] if k.startswith("provenance_"))).parent
        args.receipt_out.parent.mkdir(parents=True,exist_ok=True)
        native=out/"candidate-deployment.json"
        if not native.exists():
            cmd=[sys.executable,HERE/"qualification_receipt.py","--root",stage,"--fleet",args.fleet,"--engine","H3",
                 "--reference",args.expected,"--native-stage",source("native_stage"),"--transport",source("transport"),
                 "--smoke",stage/(args.prefix+"-smoke"),"--headroom",stage/(args.prefix+"-headroom"),
                 "--provenance",prov,"--out",native]
            if args.h3_resident_plan:cmd+=["--h3-resident-plan",args.h3_resident_plan]
            if args.length_cap:cmd+=["--length-cap",str(args.length_cap)]
            if args.star_output_cap:cmd+=["--star-output-cap",str(args.star_output_cap)]
            if bf16:
                cmd+=["--bf16",bf16]
                if not bf16.is_relative_to(stage):cmd+=["--bf16-calibration-root",bf16.parent]
            invoke("candidate-receipt",cmd)
        receipt=read(native)
        if (receipt["slice_id"],receipt["engine"],receipt["precision"],receipt["status"])!=(placement["slice_id"],"H3","fp16","qualified"):
            raise ValueError("Native candidate receipt differs from the fixed qualification")
        for name, item in receipt["evidence"].items():
            path=(native.parent/item["path"]).resolve()
            if sha(path)!=item["sha256"]:raise ValueError(f"Native evidence changed: {name}")
            item["path"]=os.path.relpath(path,args.receipt_out.parent)
        for name in ("candidate_smoke","candidate_headroom"):
            if Path(receipt["evidence"][name]["path"]).parts[-3] != args.prefix+"-"+name.removeprefix("candidate_"):
                raise ValueError("Native source receipt points to the wrong candidate")
        receipt["reference_tokens"]=receipt["evidence"]["reference_tokens"]["path"]
        if args.h3_resident_plan:receipt["h3_resident_plan"]=receipt["evidence"]["h3_resident_plan"]["path"]
        receipt.update(engine_version=VERSION,response_path_variant="hold_prefill_response",buffered_response=False,
                       router_source_sha256=DIAGNOSTIC,router_patch_sha256=PATCH_SHA,afd_microbatches=args.afd_microbatches,
                       decode_max_running_requests=observed_caps["headroom"])
        for name,path in (("fixed_router_apply",applied),("fixed_router_patch",out/patch.name),("fixed_router_stream",proof_file),
                ("fixed_router_smoke_roles",out/"smoke-effective-roles.json"),("fixed_router_headroom_roles",out/"headroom-effective-roles.json"),
                ("fixed_router_smoke_source",out/"smoke-timed-source.json"),("fixed_router_headroom_source",out/"headroom-timed-source.json")):
            receipt["evidence"][name]=references(path)
        for mode in modes:
            seed_file = out/(mode+"-startup-seeds.json")
            if seed_file.is_file():
                receipt["evidence"]["fixed_router_"+mode+"_startup_seeds"] = references(seed_file)
        if template.get("engine_version")==VERSION:
            receipt["evidence"]["fixed_router_candidate_deployment"]=references(args.receipt_template)
            if args.h3_resident_plan and read(args.h3_resident_plan).get("server_seed_control"):
                control=read(args.h3_resident_plan)["server_seed_control"]
                source_file=source("original_h3_seed_source")
                if sha(source_file)!=control["source_evidence_sha256"] or template.get("h3_server_seed_control")!=control:
                    raise ValueError("Fixed candidate source does not match the resident seed plan")
                receipt["evidence"]["original_h3_seed_source"]=references(source_file)
                receipt["h3_server_seed_control"]=control
        if matched_packages:
            receipt["evidence"]["matched_h3_python_environment"] = references(matched_packages)
        if args.fleet=="STAR":
            calibrated=read(stage/"STAR-stepmesh-FP16-passed.json")
            exchange=Path(calibrated["result"])
            if calibrated["slice_id"]!=placement["slice_id"] or sha(exchange)!=calibrated["result_sha256"] or not read(exchange)["passed"]:
                raise ValueError("Missing live STAR StepMesh GPU payload and RDMA evidence")
            receipt["evidence"]["stepmesh_round_trips"]=references(exchange)
        save(args.receipt_out,receipt)
        print(args.receipt_out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("stage","output","global-lock"):
        p.add_argument("--"+key,type=lambda v:Path(v).resolve(),required=True)
    for key in ("smoke","expected","receipt-template","receipt-out","h3-resident-plan","h3-role-seeds","h3-mode-seed-dir","provenance","applied-receipt"):
        p.add_argument("--"+key,type=lambda v:Path(v).resolve())
    p.add_argument("--fleet",choices=[*"ABCD","STAR"],required=True)
    p.add_argument("--prefix",required=True)
    p.add_argument("--pilot",type=lambda v:Path(v).resolve(),action="append",default=[])
    p.add_argument("--afd-microbatches",type=int,choices=[1,2],default=2)
    p.add_argument("--timeout-s",type=int,default=300)
    p.add_argument("--port",type=int,default=29763)
    p.add_argument("--pin-only",action="store_true")
    p.add_argument("--star-output-cap",type=int,choices=(64,128,192,256))
    p.add_argument("--length-cap",type=int,choices=(128,256,384,512,768,1024))
    args=p.parse_args()
    if args.h3_mode_seed_dir and args.h3_role_seeds:p.error('Use one per-mode or common role seed source')
    if args.timeout_s!=300 and (args.fleet not in ("D","STAR") or not 300<args.timeout_s<3600):p.error("Extended headroom timeout requires D or STAR and a value below 3600 s")
    run(args)
