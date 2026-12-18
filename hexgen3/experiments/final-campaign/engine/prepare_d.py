"""Stage and qualify a bound Ampere three- or four-rank FABRIC deployment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

HERE=Path(__file__).resolve().parent
EXPERIMENT=HERE.parents[1]/'fabric-figure6-qwen'
FOUR=EXPERIMENT/'fabric/four-gpu'
sys.path[:0]=[str(FOUR),str(HERE.parent/'control')]
from controller import base,rank_roles,validate
from d_paths import SIZES
from timing_gate import timing_slot



def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fleet', choices=('C','D','STAR'), default='D')
    for name in ('placement','reservation','frozen','archive-code','output','global-lock'):
        p.add_argument('--'+name,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--star-native-receipt',type=Path,help='Previously staged native STAR pool')
    p.add_argument('--star-h3-receipt',type=Path,help='Previously staged H3 STAR pool')
    p.add_argument('--c-prefill-shard-owners',action='store_true',help='Use the two fleet C prefill hosts for WAN fetches and distribute all pinned shards over the slice')
    p.add_argument('--range-prefetch-dir', type=lambda x:Path(x).resolve(),
                   help='Pinned range downloader and shard index for each new D GPU guest')
    p.add_argument('--h3-headroom-timeout-s', type=int, help='D/H3 only, after a retained 300s pilot')
    p.add_argument('--engines',choices=('H1','H2','H3'),nargs='+',default=['H2','H3','H1'])
    p.add_argument('--headroom-inputs',type=lambda x:Path(x).resolve(),help='Frozen, fully identified W1/W2/W3 qualification traces')
    p.add_argument('--native-package-reference',type=lambda x:Path(x).resolve(),help='Verified Dlong same-host W1 native runtime archive')
    p.add_argument('--bf16-only',action='store_true',help='Run the shared on-allocation archived regression using H3')
    p.add_argument('--stage-h3-only',action='store_true',help='Stage H3 after common calibration without starting a native engine')
    p.add_argument('--star-output-cap',type=int,choices=(64,128,192,256))
    p.add_argument('--length-cap',type=int,choices=(128,256,384,512,768,1024))
    p.add_argument('--stage-fixed-h3', action='store_true',
                   help='Stage H3 and capture its provenance after native qualification for a direct fixed-router start')
    p.add_argument('--first-pair-priority', action='store_true', help='Prioritize ready D H2/H3 qualification in the first measured sequence')
    p.add_argument('--analysis-python',default=sys.executable,help='Python with PyTorch for optional divergent-logit analysis')
    args=p.parse_args()
    fleet=args.fleet
    ranks=rank_roles(fleet)
    if args.first_pair_priority and args.engines not in (['H2'], ['H3']):
        p.error('First-pair priority is scoped to a single D H2 or H3 qualification')
    if (args.stage_h3_only or args.length_cap) and fleet not in ('C','STAR'):p.error('Length-sweep staging is specific to fleet C')
    if args.bf16_only and (fleet!='C' or args.engines!=['H3']):p.error('Expected the fleet C shared H3 BF16 regression')
    if fleet=='STAR' and not args.star_native_receipt:p.error('STAR requires its bound native stage')
    if args.stage_h3_only:args.engines=[]
    if args.stage_fixed_h3 and args.engines != ['H2']:
        p.error('--stage-fixed-h3 requires --engines H2')
    bound=read(args.placement)
    reservation=read(args.reservation)
    if bound['slice_id']!=reservation['slice_id'] or bound.get('fleet')!=fleet or not reservation.get('owner') or (fleet=='D' and reservation['owner']!='worker1_cd'):
        raise ValueError('Reservation identity differs from the assigned deployment')
    validate(bound,fleet)
    r=args.output;r.mkdir(parents=True,exist_ok=True)
    lock=(r/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pcopy=r/'placement.json'
    if pcopy.exists():
        if read(pcopy)!=bound:raise ValueError('Pinned placement changed')
    else:shutil.copyfile(args.placement,pcopy)
    journal=r/'prepare-status.jsonl'
    def record(name, attempt, event, **details):
        with journal.open('a') as stream:
            print(json.dumps({'schema_version':1,'utc_ns':time.time_ns(),'step':name,'attempt_id':attempt,
                              'event':event,**details}),file=stream)

    @contextmanager
    def data_path(name, attempt):
        record(name, attempt, 'waiting_for_data_path', lock=str(args.global_lock), priority=args.first_pair_priority)
        with timing_slot(args.global_lock, priority=args.first_pair_priority):
            record(name, attempt, 'data_path_acquired', priority=args.first_pair_priority)
            try:
                yield
            finally:
                record(name, attempt, 'data_path_released')

    def step(name,fn,*,gpu_path=False):
        receipt=r/(name+'-passed.json')
        if receipt.exists():
            j=read(receipt);old=Path(j['result'])
            if j['slice_id']!=bound['slice_id'] or not old.is_file() or j['result_sha256']!=digest(old):
                raise ValueError(f'Changed checkpoint at {name}')
            return old
        attempt=name+'-'+str(time.time_ns())
        folder=r/'prepare-attempts'/attempt;folder.mkdir(parents=True)
        def note(event,**details):
            record(name, attempt, event, **details)
        def run(cmd):
            note('command',argv=list(map(str,cmd)))
            with (folder/'console.log').open('ab') as f:subprocess.run(list(map(str,cmd)),check=True,stdout=f,stderr=f)
        note('started')
        try:
            with data_path(name, attempt) if gpu_path else nullcontext():
                result=fn(attempt,folder,run)
            j={'schema_version':1,'slice_id':bound['slice_id'],'attempt_id':attempt,'utc_ns':time.time_ns(),
               'result':str(result),'result_sha256':digest(result)}
            tmp=receipt.with_suffix('.tmp');tmp.write_text(json.dumps(j,indent=2)+'\n');tmp.replace(receipt)
            note('verified',result=str(result))
            return result
        except Exception as exc:
            note('failed',error=repr(exc));raise
    def stage(part):
        def go(a,d,run):
            shared=args.star_native_receipt if part=='native' else args.star_h3_receipt
            if shared:
                binding=read(shared)
                target=Path(binding['result']);source=read(target)
                if (fleet!='STAR' or binding['slice_id']!=bound['slice_id'] or binding['result_sha256']!=digest(target)
                        or source['slice_id']!=bound['slice_id'] or source['fleet']!='STAR' or source['phase']!=part or source['partial']):
                    raise ValueError('Shared STAR stage differs from the current allocation')
                cp=d/'staged.json';shutil.copyfile(target,cp)
                return cp
            existing=set(r.glob('stage-'+part+'-*'))
            cmd=[sys.executable,FOUR/'controller.py','--fleet',fleet,'--run-dir',r,'--part',part]
            if part=='native':
                cmd+=['--inputs',args.frozen,'--archive-code',args.archive_code]
                if args.range_prefetch_dir:
                    index=read(args.range_prefetch_dir/'range-input.json')
                    hashes=read(EXPERIMENT/'fabric/checkpoint-sha256.json')
                    if {name:entry['sha256'] for name,entry in index.items()} != {k:v for k,v in hashes.items() if k.endswith('.safetensors')}:
                        raise ValueError('Range downloader index disagrees with the pinned checkpoint')
                    cmd+=['--range-prefetch-dir',args.range_prefetch_dir]
                    if args.c_prefill_shard_owners:cmd+=['--c-prefill-shard-owners']
            run(cmd);staged,=set(r.glob('stage-'+part+'-*'))-existing
            path=staged/'staged.json';j=read(path)
            if j['slice_id']!=bound['slice_id'] or j['partial'] or j['phase']!=part:raise ValueError('Incomplete staging')
            return path
        return go
    native=step(f'{fleet}-stage-native',stage('native'))
    if args.native_package_reference:
        from dlong_native_parity import match as match_native
        step('Dlong-native-package-parity',lambda a,d,run:match_native(r,d,args.native_package_reference,base.ssh),gpu_path=True)
    def provenance(a,d,run):
        base.archive(d/'tool.tgz',[(HERE/'capture_guest.py','capture_guest.py')])
        def capture(role):
            with (d/(role+'.log')).open('wb') as log:
                base.upload(r,role,d/'tool.tgz','campaign-observe',log)
                path=d/(role+'.json')
                with path.open('wb') as f:base.ssh(r,role,'python3 "$HOME/campaign-observe/capture_guest.py" --role '+role,stdout=f,stderr=log,check=True,timeout=300)
            data=read(path)
            if data['role']!=role:raise ValueError('Provenance role mismatch')
            return role,digest(path)
        roles=tuple(next(role for role in ranks if bound['nodes'][role]['management_ip']==address) for address in dict.fromkeys(bound['nodes'][role]['management_ip'] for role in ranks))
        with ThreadPoolExecutor(len(roles)+1) as pool:files=dict(pool.map(capture,(*roles,'loadgen')))
        result=d/'provenance.json';result.write_text(json.dumps(files,indent=2)+'\n');return result
    native_prov=step(f'{fleet}-native-provenance',provenance)
    def probe(action,port,directed=None,single_reference=False):
        def go(a,d,run):
            cmd=[sys.executable,FOUR/'roles.py',action,'--fleet',fleet,'--run-dir',r,'--run-id',a,'--attempt-id',a,'--dtype','float16','--port',str(port)]
            if directed:cmd+=['--directed',*directed]
            if single_reference:cmd+=['--reference-single']
            if action=='reference':cmd+=['--trace',EXPERIMENT/'qualification.jsonl']
            if action=='stepmesh':cmd+=['--engine','hexgen3']
            run(cmd)
            sub,=(r/a).glob(action+'-*')
            if action in ('transport','stepmesh'):return sub/(action+'.json')
            tail='prefill' if single_reference else next(role for role in ranks if bound['nodes'][role]['management_ip']==bound['nodes'][ranks[1]]['management_ip'])
            with tarfile.open(sub/(tail+'.tgz')) as archive:
                data=archive.extractfile(a+'/reference/tokens.json').read()
            result=d/'reference-tokens.json';result.write_bytes(data)
            if sum(map(len,read(result).values()))!=25:raise ValueError('Incomplete eager reference')
            return result
        return go
    def assess_paths(a,d,run):
        try:
            return step(f'{fleet}-calibrated-FP16-links',probe('transport',29761),gpu_path=True)
        except (subprocess.CalledProcessError,ValueError) as exc:
            if fleet!='D':
                raise
            full_error=repr(exc)
        def assert_idle():
            for role in ranks:
                apps=base.ssh(r,role,'nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits',
                              capture_output=True,text=True,timeout=45,check=True)
                if apps.stdout.strip():raise RuntimeError(f'GPU remains busy after failed transport on {role}')
        assert_idle()
        pairs=[(source,target) for source in ranks for target in ranks if source!=target]
        paths=[]
        for i,pair in enumerate(pairs):
            label='D-isolated-'+'-to-'.join(pair)
            try:
                result=step(label,probe('transport',29801+i,pair),gpu_path=True)
                paths.append({'roles':list(pair),'passed':True,'result':str(result.relative_to(r)),'sha256':digest(result)})
            except (subprocess.CalledProcessError,ValueError) as exc:
                assert_idle()
                paths.append({'roles':list(pair),'passed':False,'error':repr(exc)})
        result=d/'isolated-directions.json'
        result.write_text(json.dumps({'schema_version':1,'utc_ns':time.time_ns(),'slice_id':bound['slice_id'],
            'scope':'isolated_directed_fallback','roles':list(ranks),'bytes':list(SIZES),'isolated':paths,
            'full_mesh_error':full_error,'full_mesh_attempts':[j['attempt_id'] for j in
                map(json.loads,journal.read_text().splitlines()) if j['step']=='D-calibrated-FP16-links' and j['event']=='failed']},indent=2)+'\n')
        return result
    transport=step(f'{fleet}-FP16-transport-assessment',assess_paths)
    assessed=read(transport)
    isolate_teacher=False
    if assessed.get('scope')=='isolated_directed_fallback':
        working={tuple(item['roles']) for item in assessed['isolated'] if item['passed']}
        isolate_teacher=not {(ranks[0],ranks[1]),(ranks[1],ranks[0])}<=working
    ref=step(f'{fleet}-eager-FP16-reference',probe('reference',29762,single_reference=isolate_teacher),gpu_path=True)
    deferred_diagnostics=[]
    def qualify(mode,engine,dtype,port,expected=None):
        def go(a,d,run):
            cmd=[sys.executable,HERE/'qualify_service.py','--run-dir',r,'--fleet',fleet,'--engine',engine,
                 '--dtype',dtype,'--mode',mode,'--attempt-id',a,'--port',str(port)]
            if mode=='headroom' and engine=='hexgen3' and args.h3_headroom_timeout_s:
                attempts=sorted(p for p in r.glob('D-H3-FP16-headroom-*/qualification/summary.json')
                                if not read(p)['passed'] and read(p).get('request_timeout_s',300)==300)
                expired=any('TimeoutError' in str(json.loads(line).get('error',''))
                            for receipt in attempts for replies in receipt.parent.glob('reply-*.jsonl')
                            for line in replies.read_text().splitlines())
                if not expired:
                    raise ValueError('Extended deadline requires a retained original 300s request timeout')
                cmd+=['--headroom-timeout-s',str(args.h3_headroom_timeout_s)]
            if mode=='smoke':cmd+=['--trace',EXPERIMENT/'qualification.jsonl','--expected',expected]
            else:
                for work in ('W1','W2','W3'):cmd+=['--trace',(args.headroom_inputs or args.frozen)/f'pilot-{work}.jsonl']
            try:
                run(cmd)
            except subprocess.CalledProcessError:
                replies=r/a/'qualification/reply-0.jsonl'
                if mode=='smoke' and dtype=='float16' and replies.exists() and any(
                    'first_divergence' in json.loads(line) for line in replies.read_text().splitlines()
                ):
                    reference_attempt=read(r/f'{fleet}-eager-FP16-reference-passed.json')['attempt_id']
                    deferred_diagnostics.append((run,[args.analysis_python,HERE/'divergence.py','--replies',replies,'--reference',
                         *sorted((r/reference_attempt).glob('reference-*/*.tgz')),'--actual',
                         *sorted((r/a).glob('capture-*/*.tgz')),'--output',d/'first-divergent-logits.json']))
                raise
            path=r/a/'qualification/summary.json'
            if not read(path)['passed']:raise ValueError('Qualification did not pass')
            return path
        return go
    failures=[]
    for i,(label,engine) in enumerate([('H2','hexgen2'),('H3','hexgen3'),('H1','hexgen')]):
        if label not in args.engines:
            continue
        try:
            prov=native_prov
            if label=='H3':
                step(f'{fleet}-stage-h3',stage('h3'))
                prov=step(f'{fleet}-h3-provenance',provenance)
            # Reuse the original on-D historical capture whenever it passed.
            # A failed H2 inter-stage path need not prevent another engine from
            # reproducing the same archived BF16 inputs and tokens on D.
            historical=next((name for name in (f'{fleet}-archived-BF16',f'{fleet}-archived-BF16-H3',f'{fleet}-archived-BF16-H1')
                             if (r/(name+'-passed.json')).is_file()),None)
            bf_name=historical or (f'{fleet}-archived-BF16' if label=='H2' else f'{fleet}-archived-BF16-'+label)
            smoke_name=fleet+'-'+label+'-FP16-smoke'
            suffix=f'-L{args.length_cap:04d}' if args.length_cap else ''
            if args.star_output_cap:suffix=f'-I{args.length_cap:04d}-O{args.star_output_cap:04d}'
            headroom_name=fleet+'-'+label+'-FP16-headroom'+suffix
            group=fleet+'-'+label+'-token-qualification'
            required = [smoke_name, headroom_name]
            if fleet != 'STAR':
                required.append(bf_name)
            pending = any(not (r/(name+'-passed.json')).is_file() for name in required)
            # A cached step only verifies its local receipt. Fresh token and memory
            # pilots immediately follow each other while holding the same GPU grant.
            with data_path(group,group+'-'+str(time.time_ns())) if pending else nullcontext():
                bf=(None if fleet=='STAR' else
                    step(bf_name,qualify('smoke',engine,'bfloat16',29763,EXPERIMENT/'fabric/smoke-tokens.json')))
                if args.bf16_only:continue
                smoke=step(smoke_name,qualify('smoke',engine,'float16',29764+2*i,ref))
                stress=step(headroom_name,qualify('headroom',engine,'float16',29765+2*i))
            def issue(a,d,run):
                target=r/(label+suffix+'-qualified.json')
                run([sys.executable,HERE/'qualification_receipt.py','--root',r,'--fleet',fleet,'--engine',label,
                     *(['--bf16',bf.parents[1]] if bf else []),'--smoke',smoke.parents[1],'--headroom',stress.parents[1],
                     '--transport',transport,'--reference',ref,'--native-stage',native,'--provenance',prov.parent,'--out',target,*(['--length-cap',str(args.length_cap)] if args.length_cap else []),*(['--star-output-cap',str(args.star_output_cap)] if args.star_output_cap else [])])
                return target
            step(f'{fleet}-'+label+'-receipt'+suffix,issue)
        except (subprocess.CalledProcessError,ValueError,OSError) as exc:
            failures.append(f'{label}: {exc}')
            # Network traffic has stopped. Keep local tensor diagnosis outside the physical timing grant.
            while deferred_diagnostics:
                run_diag, command = deferred_diagnostics.pop()
                try:
                    run_diag(command)
                except subprocess.CalledProcessError as diag_error:
                    failures.append(f'{label} first-divergent-logit analysis: {diag_error}')
            # Isolate a failed engine. Continue only if every GPU is free for the next attempt.
            for role in ranks:
                apps=base.ssh(r,role,'nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits',capture_output=True,text=True,check=True,timeout=45)
                if apps.stdout.strip():raise RuntimeError(f'{label} failed with live GPU processes on {role}') from exc
    if args.stage_fixed_h3 or args.stage_h3_only:
        step(f'{fleet}-stage-h3',stage('h3'))
        step(f'{fleet}-h3-provenance',provenance)
        if fleet=='STAR':step('STAR-stepmesh-FP16',probe('stepmesh',29787),gpu_path=True)
    idle={}
    for role in ranks:
        status=base.ssh(r,role,'nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits',capture_output=True,text=True,check=True,timeout=45)
        if status.stdout.strip():raise RuntimeError(f'GPU processes remain on {role} after qualification')
        idle[role]=status.stdout
    stamp=time.time_ns()
    finished={'schema_version':1,'utc_ns':stamp,'slice_id':bound['slice_id'],'idle_gpu_processes':idle,'errors':failures,'requested_engines':args.engines,
              'qualified':{name:digest(r/(name+'-qualified.json')) for name in ('H1','H2','H3') if (r/(name+'-qualified.json')).is_file()}}
    summary=r/f'{fleet}-preparation-finished-{stamp}.json';summary.write_text(json.dumps(finished,indent=2)+'\n')
    if failures:raise RuntimeError('; '.join(failures))

if __name__=='__main__':
    main()
