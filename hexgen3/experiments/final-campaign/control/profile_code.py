"""Hash engine, launcher and measurement source for matched profiling comparisons."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import tarfile

COLLECTORS=('common.py','replay.py','sample.py','guest_run.py','shutdown_probe.py','host_state.py')
LAUNCH={'H1':'launch-hexgen1.sh','H2':'launch-baseline.sh','H3':'launch-hexgen3.sh'}
H3_HANDOFF = ('runtime/python/sglang/srt/disaggregation/mooncake/conn.py',
              'runtime/python/sglang/srt/disaggregation/prefill.py')


def handoff_source(probes):
    success = {tuple(item['argv'][3:]): item['output'] for item in probes
               if item['argv'][:2] == ['git', '-C'] and Path(item['argv'][2]).name == 'hexgen3-openr1'
               and item.get('returncode') == 0}
    revision = success.get(('rev-parse', 'HEAD'))
    diff = success.get(('diff', 'HEAD'))
    if revision is None or diff is None:
        return None
    selected = False
    parts = [revision]
    headers = {f'diff --git a/{name} b/{name}' for name in H3_HANDOFF}
    for line in diff.splitlines(keepends=True):
        if line.startswith('diff --git '):
            selected = line.rstrip('\n') in headers
        if selected:
            parts.append(line)
    return hashlib.sha256(''.join(parts).encode()).hexdigest()



def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(engine):
    native='hexgen2-qwen/hexgen2/source/hexgen2/'
    files=[native+'campaign_events.py',native+'campaign_profile.py']
    if engine=='H3':
        base='hexgen3-openr1/runtime/python/sglang/srt/'
        return files+[base+n for n in ('campaign_trace.py','layers/afd.py','disaggregation/mini_lb.py',
                                        'models/qwen2_moe.py','layers/moe/fused_moe_triton/layer.py')]
    files += [native+n for n in ('comparison_worker.py','qwen_stage.py','transport.py')]
    if engine=='H1':files.append('hexgen2-qwen/hexgen1/source/hexgen/qwen/replay_worker.py')
    return files


def tar_hashes(path,names):
    result={}
    with tarfile.open(path) as bundle:
        for element in bundle:
            if element.isfile() and element.name in names:
                result[element.name]=hashlib.sha256(bundle.extractfile(element).read()).hexdigest()
    if result.keys()!=set(names):raise ValueError(f'Unrecorded expected source in {path}')
    return result


def from_attempt(root,engine,roles):
    launch,=(root/'lifecycle/engine').glob('start-*/launchers.tgz')
    results={'collector':tar_hashes(root/'lifecycle/payload.tgz',COLLECTORS),
             'launcher':tar_hashes(launch,[LAUNCH[engine]]),'guests':{}}
    if engine == 'H3':
        manifest = json.loads((root/'manifest.json').read_text())
        if plan := manifest.get('h3_resident_plan'):
            names = [manifest['attempt_id'] + '/' + n for n in ('launch-h3-resident.sh','resident-plan.json')]
            extra = {Path(k).name:v for k,v in tar_hashes(launch,names).items()}
            if extra['resident-plan.json'] != plan['sha256']:
                raise ValueError('Staged resident H3 plan differs from its manifest')
            results['launcher'].update(extra)
    for role in roles:
        effective=json.loads((root/'lifecycle'/(role+'-effective.json')).read_text())
        data=effective['runtime_files']
        found={}
        for name in sources(engine):
            hashes=[v['sha256'] for path,v in data.items() if path.endswith('/'+name)]
            if len(hashes)>1:raise ValueError(f'Ambiguous guest source {role}/{name}')
            found[name]=hashes[0] if hashes else None
        if engine == 'H3':
            found['h3_handoff_revision_and_diff_sha256'] = handoff_source(effective['probes'])
        results['guests'][role]=found
    return results


def live(control,stage,engine,roles,base,resident_plan=None):
    archive=control.parent/'archive'
    result={'collector':{n:sha((control if n=='host_state.py' else archive)/n) for n in COLLECTORS},
            'launcher':{LAUNCH[engine]:sha(base.CERN/LAUNCH[engine])}}
    if resident_plan:
        from h3_resident_launcher import render
        nodes = json.loads((stage/'placement.json').read_text())['nodes']
        script = render(base.CERN/LAUNCH[engine],resident_plan,nodes)
        result['launcher'].update({'launch-h3-resident.sh':hashlib.sha256(script.encode()).hexdigest(),
                                   'resident-plan.json':sha(resident_plan)})
    def check(role):
        names=sources(engine)
        cmd='cd "$HOME" && '+shlex.join(['sha256sum',*names])
        run=base.ssh(stage,role,cmd,capture_output=True,text=True,timeout=60,check=True)
        hashes={line.split()[1]:line.split()[0] for line in run.stdout.splitlines()}
        if hashes.keys()!=set(names):raise ValueError(f'Incomplete live source hashes on {role}')
        for name in names[:2]:
            if hashes[name]!=sha(base.REPO/name.removeprefix('hexgen2-qwen/')):
                raise ValueError(f'Profiler source mismatch on {role}/{name}')
        if engine == 'H3':
            cmd = 'cd "$HOME/hexgen3-openr1" && git rev-parse HEAD && ' + shlex.join(['git','diff','HEAD','--',*H3_HANDOFF])
            tracked = base.ssh(stage,role,cmd,capture_output=True,text=True,timeout=60,check=True)
            hashes['h3_handoff_revision_and_diff_sha256'] = hashlib.sha256(tracked.stdout.encode()).hexdigest()
        return role,hashes
    with ThreadPoolExecutor(max_workers=len(roles)) as pool:result['guests']=dict(pool.map(check,roles))
    return result


def complete(code):
    return all(h for files in code['guests'].values() for h in files.values())
