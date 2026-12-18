"""Exercise an bound GPU deployment, retain failed starts and portably archive native results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1] / 'fabric-figure6-qwen'
sys.path.insert(0, str(EXPERIMENT / 'fabric'))
from controller import archive, placement, ssh, upload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--four-gpu', type=Path, default=EXPERIMENT / 'fabric/four-gpu')
    parser.add_argument('--fleet', choices=(*'ABCD','STAR'), required=True)
    parser.add_argument('--engine', choices=['hexgen','hexgen2','hexgen3'], required=True)
    parser.add_argument('--kv-transport',choices=('nccl','gloo'),default='nccl')
    parser.add_argument('--attempt-id', required=True)
    parser.add_argument('--dtype', choices=['float16','bfloat16'], required=True)
    parser.add_argument('--mode', choices=['smoke','headroom','logits'], required=True)
    parser.add_argument('--trace', required=True, type=Path, action='append')
    parser.add_argument('--expected', type=Path)
    parser.add_argument('--headroom-timeout-s', type=int, help='Qualification-only protection against slow H3 headroom requests')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--profile-request-id', help='Exact qualification wire ID for a selected GPU and transport profile')
    parser.add_argument("--h3-resident-plan", type=Path)
    parser.add_argument("--h3-role-seeds", type=Path, help="Frozen per-role startup seeds for an H3 logit probe")
    parser.add_argument("--registration-observer", action="store_true")
    parser.add_argument("--registration-spans", action="store_true")
    parser.add_argument('--require-streaming',action='store_true',help='Require SSE chunk and token identities from the production replay reader')
    parser.add_argument('--afd-microbatches',type=int,choices=(1,2))
    args = parser.parse_args()
    if (args.require_streaming or args.afd_microbatches) and args.engine!='hexgen3':
        parser.error('Streaming and AFD options require H3')
    if args.registration_spans and not (args.registration_observer and args.fleet == "A" and args.engine == "hexgen3"):
        parser.error("Range capture requires A/H3 registration qualification")
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', args.attempt_id):
        parser.error('Use a safe attempt identifier')
    if args.mode == 'smoke' and (not args.expected or len(args.trace) != 1):
        parser.error('Smoke requires one trace and reference token IDs')
    if args.headroom_timeout_s is not None and (
        (args.fleet not in ('D','STAR') or (args.engine, args.mode)!=('hexgen3','headroom'))
        or not 300 < args.headroom_timeout_s < 3600
    ):
        parser.error('Extended H3 headroom timeout must be between 300 and the stock 3600s router deadline')
    request_timeout_s = args.headroom_timeout_s or 300
    client_ssh_timeout_s = max(900, request_timeout_s + 90)
    observer_timeout_s = max(2400, len(args.trace) * client_ssh_timeout_s + 1800)
    if args.h3_role_seeds and (args.engine != 'hexgen3' or (args.mode != 'logits' and not args.require_streaming) or (args.h3_resident_plan and args.fleet!='STAR')):
        parser.error('Explicit role seeds apply to a singleton H3 logit probe')
    run = args.run_dir.resolve()
    attempt = run / args.attempt_id
    attempt.mkdir()
    lifecycle = attempt / 'qualification'
    lifecycle.mkdir()
    config = placement(run)
    methods = {'hexgen':8220, 'hexgen2':8210,'hexgen3':8300}
    first = "prefill" if args.fleet == "D" else "prefill-1"
    endpoint = f"http://{config['nodes'][first]['address']}:{methods[args.engine]}"
    roles = [r for r in config['nodes'] if r != 'loadgen']
    cmdlog = lifecycle / 'commands.jsonl'
    def log(kind, argv):
        with cmdlog.open('a') as out:
            out.write(json.dumps({'schema_version':1,'utc_ns':time.time_ns(),'kind':kind,'command':argv})+'\n')
    def action(verb, *extra):
        cmd = [sys.executable,str(args.four_gpu/'roles.py'),verb,'--run-dir',str(run),'--fleet',args.fleet,
               '--run-id',args.attempt_id,'--attempt-id',args.attempt_id,'--dtype',args.dtype,
               '--engine',args.engine,'--port',str(args.port),*extra]
        if verb=='start' and args.kv_transport=='gloo':cmd+=['--kv-transport','gloo']
        if verb=='start' and args.profile_request_id:cmd+=['--detailed','--profile-request-id',args.profile_request_id]
        if verb == 'start' and args.afd_microbatches is not None:
            cmd.extend(['--afd-microbatches',str(args.afd_microbatches)])
        if verb == 'start' and args.h3_role_seeds:
            cmd.extend(['--h3-role-seeds', str(args.h3_role_seeds)])
        if args.h3_resident_plan:
            cmd.extend(['--h3-resident-plan',str(args.h3_resident_plan)])
        log('controller',cmd)
        with (lifecycle/(verb+'.log')).open('wb') as out:
            subprocess.run(cmd,stdout=out,stderr=out,check=True)
    remote_dir = f'campaign-qual/{args.attempt_id}'
    payload = [(HERE/'qualify_http.py','qualify_http.py')]
    if args.require_streaming:
        payload += [(HERE.parent/'archive'/n,n) for n in ('replay.py','common.py')]
    payload += [(p, f'trace-{i}.jsonl') for i,p in enumerate(args.trace)]
    if args.expected:
        payload.append((args.expected,'expected.json'))
    for p,name in payload:
        (lifecycle/name).write_bytes(p.read_bytes())
    archive(lifecycle/'inputs.tgz',payload)
    with (lifecycle/'upload.log').open('wb') as log_file:
        upload(run,'loadgen',lifecycle/'inputs.tgz','openr1-controller/'+remote_dir,log_file)
    gpu_root = 'hexgen3-openr1' if args.engine == 'hexgen3' else 'hexgen2-qwen'
    # Sample each actual device from before model startup until the pilot drains.
    gpu_dir = f'$HOME/{gpu_root}/{args.attempt_id}'
    def sample(role):
        idx = int(config['nodes'][role].get('gpu_index', 0))
        command = (f'mkdir -p "{gpu_dir}" && cd "{gpu_dir}" && '
                   'until test -f qualification-memory.done; do '
                   'date -u +%s%N; '
                   f'nvidia-smi -i {idx} --query-gpu=uuid,memory.total,memory.free,memory.used,utilization.gpu,power.draw '
                   '--format=csv,noheader,nounits; sleep 0.25; done')
        program = None
        if args.fleet == 'A':
            # A's staged H3 environment includes NVML; both logs use the same snapshot.
            program = (HERE/'pilot_memory.py').read_bytes()
            command = (f'mkdir -p "{gpu_dir}" && cd "{gpu_dir}" && '
                       f'"$HOME/hexgen3-openr1/.venv/bin/python" - {idx} {shlex.quote(role)} {shlex.quote(args.attempt_id)}')
        log(role,command)
        with (lifecycle/f'{role}-memory.csv').open('wb') as out:
            ssh(run,role,command,input=program,stdout=out,stderr=out,check=True,timeout=observer_timeout_s if args.headroom_timeout_s else 2400)
    if args.h3_role_seeds:
        (lifecycle/'role-seeds.json').write_bytes(args.h3_role_seeds.read_bytes())
    if args.h3_resident_plan:
        (lifecycle/'resident-plan.json').write_bytes(args.h3_resident_plan.read_bytes())
    if args.fleet == 'A':
        (lifecycle/'pilot_memory.py').write_bytes((HERE/'pilot_memory.py').read_bytes())
    def observe_server():
        script = HERE / 'headroom_progress.py'
        (lifecycle / script.name).write_bytes(script.read_bytes())
        command = f'python3 - "{gpu_dir}"'
        log('decode-2', command)
        with (lifecycle / 'attention-progress.jsonl').open('wb') as out, (lifecycle / 'attention-progress.err').open('wb') as err:
            ssh(run, 'decode-2', command, input=script.read_bytes(), stdout=out, stderr=err,
                timeout=observer_timeout_s, check=True)
    errors = []
    with ThreadPoolExecutor(max_workers=len(roles) + int(bool(args.headroom_timeout_s))) as pool:
        samples = {r:pool.submit(sample,r) for r in roles}
        if args.headroom_timeout_s:
            samples['attention-progress'] = pool.submit(observe_server)
        try:
            options = ['--audit'] if args.mode in ('smoke', 'logits') else []
            if args.fleet in ('A','STAR') and args.engine == 'hexgen3':
                options.append('--oom-observer')
                if args.registration_observer:
                    options.append('--registration-observer')
                    if args.registration_spans:
                        options.append('--registration-spans')
            action('start', *options)
            for idx,p in enumerate(args.trace):
                wire = f'{args.attempt_id}-q{idx}'
                args_list = ['.venv/bin/python',f'{remote_dir}/qualify_http.py','--trace',f'{remote_dir}/trace-{idx}.jsonl',
                             '--attempt-id',wire,'--output',f'{remote_dir}/reply-{idx}.jsonl','--endpoint',endpoint,
                             '--request-format','sglang' if args.engine == 'hexgen3' else 'hexgen2',
                             '--inflight',{'smoke':'3','headroom':'16','logits':'1'}[args.mode]]
                if args.require_streaming:
                    args_list.append('--require-streaming')
                if args.headroom_timeout_s:
                    args_list += ['--timeout-s', str(request_timeout_s), '--progress']
                if args.expected:
                    args_list += ['--expected',f'{remote_dir}/expected.json']
                cmd='cd "$HOME/openr1-controller" && PYTHONPATH=hexgen2/source '+shlex.join(args_list)
                log('loadgen',cmd)
                with (lifecycle/f'client-{idx}.log').open('wb') as out:
                    rc=ssh(run,'loadgen',cmd,stdout=out,stderr=out,timeout=client_ssh_timeout_s).returncode
                with (lifecycle/f'reply-{idx}.jsonl').open('wb') as out:
                    ssh(run,'loadgen',f'cat "$HOME/openr1-controller/{remote_dir}/reply-{idx}.jsonl"',stdout=out,check=True)
                if rc:
                    raise RuntimeError(f'{p.name} failed with client status {rc}')
        except Exception as exc:
            errors.append(repr(exc))
        finally:
            for r in roles:
                try:
                    ssh(run,r,f'touch "{gpu_dir}/qualification-memory.done"',timeout=60,check=True)
                except Exception as exc:
                    errors.append(repr(exc))
            for verb in ('stop','capture'):
                try:
                    action(verb)
                except Exception as exc:
                    errors.append(repr(exc))
        for future in samples.values():
            try: future.result()
            except Exception as exc: errors.append(repr(exc))
    rows = [json.loads(line) for p in lifecycle.glob('reply-*.jsonl') for line in p.read_text().splitlines()]
    headroom = {}
    for r in roles:
        points=[line.split(',') for line in (lifecycle/f'{r}-memory.csv').read_text().splitlines()
                if line.startswith('GPU-')]
        headroom[r] = {'samples':len(points), 'min_free_mib':min((int(x[2]) for x in points),default=None)}
        if not points:errors.append(f'No memory observations on {r}')
    expected_count=sum(len(p.read_text().splitlines()) for p in args.trace)
    passed=not errors and len(rows)==expected_count and all(r['passed'] for r in rows)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in lifecycle.iterdir() if p.is_file()}
    report={'schema_version':1,'utc_ns':time.time_ns(),'mode':args.mode,'slice_id':config['slice_id'],'dtype':args.dtype,
            'engine':args.engine,'attempt_id':args.attempt_id,'passed':passed,'requests':len(rows),
            'successful_requests':sum(r['passed'] for r in rows),'total_output_tokens':sum(len(r.get('output_ids',[])) for r in rows),
            'request_timeout_s':request_timeout_s, 'client_ssh_timeout_s':client_ssh_timeout_s,
            'observer_timeout_s':observer_timeout_s if args.headroom_timeout_s else 2400,
            'headroom':headroom,'errors':errors,'sha256':hashes}
    (lifecycle/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not passed:raise SystemExit(2)


if __name__=='__main__':
    main()
