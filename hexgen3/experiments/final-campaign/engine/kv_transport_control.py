"""Issue and verify the live, same-placement HexGen-2 CPU-staged KV pilot receipt."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

HERE = Path(__file__).resolve().parent
FOUR = HERE.parents[1] / "fabric-figure6-qwen/fabric/four-gpu"
sys.path[:0]=[str(FOUR),str(HERE.parent/"control")]
from kv_launch import GLOO_LAUNCH, host_staged_launcher
from profile_code import complete,from_attempt


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def episodes(root):
    result = {}
    for path in sorted((root/"qualification").glob("reply-*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if not row["passed"] or len(row["output_ids"]) != row["max_new_tokens"]:
                raise ValueError("Incomplete qualification response")
            key = tuple(row["input_ids"]), row["max_new_tokens"]
            if key in result:
                raise ValueError("Duplicate pilot inputs")
            result[key] = row["output_ids"]
    return result


def launcher(root, name):
    path, = root.glob("start-*/launchers.tgz")
    with tarfile.open(path) as bundle:
        return bundle.extractfile(name).read()


def runtime(root, audit_hashes, allow_partial=False):
    ranks, sends, receives, packets = {}, {}, {}, {}
    nccl_ranks=set()
    transports = Counter()
    for path in sorted(root.glob("capture-*/*.tgz")):
        with tarfile.open(path) as bundle:
            for member in bundle:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name.startswith("nccl-") and name.endswith(".log"):
                    rank = int(name.removeprefix("nccl-").removesuffix(".log"))
                    nccl_ranks.add(rank)
                    lines=bundle.extractfile(member).read().splitlines()
                    for op in (b"[send]",b"[receive]"):
                        if not any(op in line and b"via NET/IB" in line and b"GDRDMA" in line for line in lines):
                            raise ValueError(f"Missing NCCL GPU path on {rank}, {op!r}")
                if name.startswith("rank-") and name.endswith("-events.jsonl") and "/events/" not in member.name:
                    for line in bundle.extractfile(member):
                        row=json.loads(line); kind=row["event"]
                        if kind=="model_loaded":
                            rank=row["rank"]
                            if rank in ranks:raise ValueError("Duplicate live rank")
                            args=row["arguments"];gpu=row["gpu"]
                            ranks[rank]={"phase":args["phase"],"compute":row["source"],
                                "gpu_model":gpu["name"],"gpu_compute_capability":gpu["capability"],
                                "loaded_kv_group_backend":gpu["cache_transport"],"cache_staging":gpu["cache_staging"],
                                "nccl_runtime":gpu["nccl_runtime"],"nccl_libraries":gpu["nccl_libraries"],
                                "args":{k:v for k,v in args.items() if k!="output"}}
                        if kind=="kv_send_complete":
                            key=tuple(row["ids"]),row["rank"],row["peer"]
                            if key in sends:raise ValueError("Duplicate KV send")
                            sends[key]=row
                        if kind=="kv_receive_complete":
                            key=tuple(row["ids"]),row["rank"]-2,row["rank"]
                            if key in receives:raise ValueError("Duplicate KV receive")
                            receives[key]=row
                        if kind=="kv_fingerprints_verified":
                            key=tuple(row["ids"]),row["rank"]-2,row["rank"]
                            if key in packets:raise ValueError("Duplicate packet fingerprint witness")
                            packets[key]=row["payload_sha256"]
                elif "/events/" in member.name and name.endswith(".jsonl"):
                    for line in bundle.extractfile(member):
                        row=json.loads(line); kind=row["event"]
                        if kind in ("activation_send","activation_receive","token_send","token_receive") and row["payload_bytes"]>0:
                            transports[(row["rank"],kind)]+=1
    if set(ranks)!=set(range(4)) or nccl_ranks!=set(ranks) or not sends or (not allow_partial and sends.keys()!=receives.keys()):
        raise ValueError("Incomplete actual ranks or CPU-staged KV endpoint pairs")
    if audit_hashes and sends.keys()!=packets.keys():raise ValueError("Missing downstream tensor fingerprints")
    by_link={}
    for key in sends.keys() & receives.keys():
        sender=sends[key];receiver=receives[key]
        if sender["payload_bytes"]!=receiver["payload_bytes"]:raise ValueError("KV endpoint bytes differ")
        if audit_hashes and (not packets[key] or sender["payload_sha256"]!=packets[key] or "first" not in packets[key]):
            raise ValueError("Gloo tensor fingerprint mismatch")
        counts=by_link.setdefault(f"{key[1]}->{key[2]}",{"packets":0,"tensor_payload_bytes":0,"verified_fingerprints":0})
        counts["packets"]+=1;counts["tensor_payload_bytes"]+=sender["payload_bytes"]
        if audit_hashes:counts["verified_fingerprints"]+=len(packets[key])
    if set(by_link)!={"0->2","1->3"}:raise ValueError("Incomplete cache edges")
    for i in range(4):
        required=("activation_send","token_receive") if i in (0,2) else ("activation_receive","token_send")
        if not all(transports[i,n] for n in required):raise ValueError("Missing actual GPU pipeline exchange")
        ranks[i]["pipeline_events"]={n:transports[i,n] for n in required}
    return ranks,by_link


def validate_evidence(path,expected):
    proof=read(path/"kv-transport-receipt.json")
    if any(proof.get(k)!=v for k,v in expected.items()):
        raise ValueError("KV transport qualification does not match current deployment or frozen case")
    if proof.get("status")!="qualified" or proof.get("kv_transport")!="gloo" or set(proof.get("ranks",{}))!={"0","1","2","3"}:
        raise ValueError("Missing four-rank CPU-staging qualification")
    for rank,obs in proof["ranks"].items():
        if (obs["loaded_kv_group_backend"],obs["cache_staging"])!=("gloo","cpu") or not obs["pipeline_events"]:
            raise ValueError(f"Invalid observed backend for rank {rank}")
    if len(proof["long_prompt_pilots"])!=4 or min(r["output_tokens"] for r in proof["long_prompt_pilots"])!=64:
        raise ValueError("Incomplete W2 qualification")
    for name,sha in proof["evidence_files"].items():
        if Path(name).name!=name or digest(path/name)!=sha:raise ValueError("Changed control evidence file")
    base=(path/"launch-baseline.sh").read_bytes()
    if (path/GLOO_LAUNCH).read_bytes()!=host_staged_launcher(base):
        raise ValueError("Control changes more than the KV transport flag")
    return proof


def issue(args):
    qual=read(args.qualified);ordinary=read(args.baseline/"manifest.json")
    if (ordinary["engine"],ordinary["fleet"],ordinary["workload"],ordinary["rate_rpm"])!=("H2","C","W2",4):
        raise ValueError("Expected the ordinary C/H2 W2/r04 arm")
    if ordinary["slice_id"]!=qual["slice_id"] or digest(args.qualified)!=digest(args.baseline/"qualifications/deployment.json"):
        raise ValueError("Changed deployment")
    for root,mode,n in ((args.smoke,"smoke",3),(args.long,"headroom",4)):
        summary=read(root/"qualification/summary.json")
        if (not summary["passed"] or summary["slice_id"]!=qual["slice_id"] or summary["mode"]!=mode
                or summary["dtype"]!="float16" or summary["engine"]!="hexgen2" or summary["successful_requests"]!=n):
            raise ValueError("Incompatible or failed pilot")
    if read(args.smoke/"qualification/expected.json")!=read(args.qualified.parent/qual["reference_tokens"]):
        raise ValueError("Smoke did not use the common FP16 teacher")
    case=read(args.case/"case.json")
    if any(ordinary[k]!=case[k] for k in ("workload","rate_rpm","seed","sha256","offered","window_s")):
        raise ValueError("Reference differs from the requested frozen case")
    a=episodes(args.ordinary_pilots);b=episodes(args.long)
    comparison=[]
    for key,output in b.items():
        inputs,budget=key
        if len(inputs)!=1024 or budget!=64 or a.get(key)!=output:
            raise ValueError("W2 pilot failed output parity with original NCCL")
        comparison.append({"input_sha256":hashlib.sha256(json.dumps(inputs,separators=(",",":")).encode()).hexdigest(),
                           "output_sha256":hashlib.sha256(json.dumps(output,separators=(",",":")).encode()).hexdigest(),
                           "input_tokens":len(inputs),"output_tokens":len(output)})
    base_root=args.baseline/"lifecycle/engine"
    base_launch=launcher(base_root,"launch-baseline.sh")
    for root in (args.smoke,args.long):
        if launcher(root,"launch-baseline.sh")!=base_launch or launcher(root,GLOO_LAUNCH)!=host_staged_launcher(base_launch):
            raise ValueError("Pilot launcher differs from archived baseline beyond one argument")
    smoke,smoke_links=runtime(args.smoke,True)
    pilot,long_links=runtime(args.long,False)
    base,_=runtime(base_root,False)
    for i in range(4):
        actual=pilot[i];initial=base[i]
        for key in ("phase","compute","gpu_model","gpu_compute_capability","nccl_runtime","nccl_libraries"):
            if actual[key]!=initial[key] or smoke[i][key]!=initial[key]:raise ValueError(f"Changed {key} at rank {i}")
        if actual["args"]!={**initial["args"],"kv_transport":"gloo"}:
            raise ValueError(f"Additional serving argument changed at rank {i}")
        if [(k["loaded_kv_group_backend"],k["cache_staging"]) for k in (initial,actual,smoke[i])]!=[("nccl","gpu"),("gloo","cpu"),("gloo","cpu")]:
            raise ValueError("Runtime transport selection failed")
    ordinary_code=from_attempt(args.baseline,"H2",["prefill-1","prefill-2","decode-1","decode-2"])
    if not complete(ordinary_code):raise ValueError("Missing ordinary guest source hashes")
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"launch-baseline.sh").write_bytes(base_launch)
    (args.out/GLOO_LAUNCH).write_bytes(host_staged_launcher(base_launch))
    for name,root in (("smoke",args.smoke),("long",args.long)):
        shutil.copyfile(root/"qualification/summary.json",args.out/(name+"-summary.json"))
        for f in (root/"qualification").glob("reply-*.jsonl"):shutil.copyfile(f,args.out/(name+"-"+f.name))
    proof={"schema_version":1,"status":"qualified","fleet":"C","engine":"H2","precision":"fp16","kv_transport":"gloo",
        "model_revision":ordinary["model_revision"],"slice_id":qual["slice_id"],"case_sha256":digest(args.case/"case.json"),
        "deployment_sha256":digest(args.qualified),"ordinary_attempt":args.baseline.name,"ordinary_filelist_sha256":digest(args.baseline/"SHA256SUMS"),
        "smoke_attempt":args.smoke.name,"long_attempt":args.long.name,"ranks":pilot,"ordinary_code":ordinary_code,
        "smoke_verified_packets":smoke_links,"long_prompt_packets":long_links,"long_prompt_pilots":comparison,
        "intervention":"The cache process groups use Gloo with host staging. The native implementation uses pinned sender storage and its existing Gloo readiness and restore paths. Pipeline GPU tensors still use NCCL. The comparison includes the transport mode's different synchronization protocols.",
        "evidence_files":{f.name:digest(f) for f in args.out.iterdir() if f.is_file()}}
    (args.out/"kv-transport-receipt.json").write_text(json.dumps(proof,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("qualified","case","baseline","ordinary-pilots","smoke","long","out"):
        p.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=True)
    issue(p.parse_args())
