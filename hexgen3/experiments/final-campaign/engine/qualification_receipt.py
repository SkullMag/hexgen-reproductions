"""Issue a qualification receipt only from live evidence in the bound attempt tree."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

ROLES=('prefill-1','prefill-2','decode-1','decode-2')
import tarfile
import time


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as src:
        for b in iter(lambda:src.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--fleet',choices=(*'ABCD','STAR'),required=True)
    parser.add_argument('--bf16-calibration-root',type=Path,help='Compatible Ampere BF16 pilot for Turing fleets only')
    parser.add_argument('--engine',choices=['H1','H2','H3'],required=True)
    parser.add_argument('--h3-resident-plan',type=Path,help='A/H3 local attention and dedicated FFN projection ownership plan')
    parser.add_argument('--bf16',type=Path,help='BF16 regression for non-STAR fleets')
    for name in ('smoke','headroom','transport','reference','native-stage','provenance','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--length-cap', type=int, choices=(128,256,384,512,768,1024), help='Fleet C input-axis qualification with fixed 64-token outputs')
    parser.add_argument('--star-output-cap',type=int,choices=(64,128,192,256))
    a=parser.parse_args()
    if a.star_output_cap and (a.fleet!='STAR' or not a.length_cap):parser.error('Scoped STAR headroom requires input and output bounds')
    if a.length_cap and a.fleet not in ('C','STAR'):parser.error('--length-cap belongs to fleet C')
    root=a.root.resolve()
    checks={}
    def check_file(label,path):
        p=path.resolve(strict=True)
        calibration=a.bf16_calibration_root.resolve() if a.bf16_calibration_root else None
        if not p.is_relative_to(root) and not (calibration and label.startswith('archived_bf16') and p.is_relative_to(calibration)):
            raise ValueError(f'Receipt {p} outside slice attempt')
        checks[label]={'path':os.path.relpath(p,a.out.resolve().parent),'sha256':sha(p)}
        return p
    if a.h3_resident_plan and (a.engine!='H3' or a.fleet not in ('A','STAR')):
        raise ValueError('Explicit resident plan is only supported on A/H3')
    resident = read(check_file('h3_resident_plan',a.h3_resident_plan)) if a.h3_resident_plan else {}
    if a.fleet=='STAR' and resident:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'fabric-figure6-qwen/fabric/four-gpu'))
        from h3_resident_launcher import validate_star_plan
        validate_star_plan(resident)
    stage=read(check_file('native_stage',a.native_stage))
    placement=read(check_file('placement',root/'placement.json'))
    sid=placement['slice_id']
    if (sid, a.fleet)!=(stage['slice_id'],stage['fleet']):raise ValueError('Staging identity mismatch')
    expected=read(check_file('reference_tokens',a.reference))
    if set(expected)!={'one-token','multi-token','longer-prompt'} or sum(map(len,expected.values()))!=25:
        raise ValueError('Expected 3 smoke requests and 25 reference tokens')
    ranks=('prefill','decode-1','decode-2') if a.fleet=='D' else ROLES
    links=read(check_file('transport',a.transport))
    fallback=links.get('scope')=='isolated_directed_fallback'
    if fallback:
        if a.fleet!='D' or links['slice_id']!=sid or not links['full_mesh_attempts']:
            raise ValueError('Invalid D calibration fallback')
    elif not links['passed'] or tuple(links['roles'])!=ranks or links['directed_links']!=len(ranks)*(len(ranks)-1) or len(links['bytes'])!=5:
        raise ValueError('Incomplete path probe')
    aliases={}
    nodes=placement['nodes']
    for role in ranks:
        aliases[role]=next(r for r in ranks if nodes[r]['management_ip']==nodes[role]['management_ip'])
    if a.fleet != 'STAR' and not a.bf16:
        parser.error('This fleet needs a BF16 regression')
    if a.fleet == 'STAR' and a.bf16:
        parser.error('The mixed Turing profiles qualify in FP16 only')
    if a.bf16_calibration_root and a.fleet not in ('A','B'):raise ValueError('Expected on-fleet Ampere BF16 regression')
    bf16_sid=read(a.bf16_calibration_root/'placement.json')['slice_id'] if a.bf16_calibration_root else sid
    engine={'H1':'hexgen','H2':'hexgen2','H3':'hexgen3'}[a.engine]
    min_free=[]
    pilots = [(a.smoke,'smoke','float16','candidate_smoke',engine),
              (a.headroom,'headroom','float16','candidate_headroom',engine)]
    if a.bf16:
        pilots.append((a.bf16,'smoke','bfloat16','archived_bf16',None))
    for path,mode,dtype,label,method in pilots:
        summary=read(check_file(label,path/'qualification/summary.json'))
        target_sid=bf16_sid if label=='archived_bf16' else sid
        if (summary['mode'],summary['dtype'],summary['slice_id'])!=(mode,dtype,target_sid):
            raise ValueError(f'{label} deployment, mode or precision mismatch')
        if not summary['passed']:
            recovery=read(check_file(label+'_stop_recovery',path/'qualification/stop-recovery.json'))
            if not (recovery['status']=='stop_reconciled' and len(summary['errors'])==1
                    and "'stop'" in summary['errors'][0] and recovery['attempt_id']==summary['attempt_id']
                    and checks[label]['sha256']==recovery['original_summary_sha256']
                    and len(recovery['gpu_processes']) and all(not v['stdout'].strip() for v in recovery['gpu_processes'].values())):
                raise ValueError(f'{label} did not pass')
        if method and method!=summary['engine']:raise ValueError('Engine mismatch')
        if summary['successful_requests']!=summary['requests']:raise ValueError('Failed client outcomes')
        if mode=='smoke' and (summary['requests'],summary['total_output_tokens'])!=(3,25):
            raise ValueError('Incomplete smoke')
        if label=='candidate_smoke':
            if read(path/'qualification/expected.json')!=expected:raise ValueError('Smoke used different reference')
        else:
            if label=='candidate_headroom':
                shapes=set()
                for f in sorted((path/'qualification').glob('reply-*.jsonl')):
                    for line in f.read_text().splitlines():
                        row=json.loads(line)
                        shapes.add((len(row['input_ids']),row['max_new_tokens']))
                        if not row['passed'] or len(row['output_ids'])!=row['max_new_tokens']:raise ValueError('Pilot failed')
                required={(128,64),(min(384,a.length_cap),64),(a.length_cap,64)} if a.length_cap else {(128,64),(1024,64),(128,256)}
                if a.star_output_cap:required={(128,64),(a.length_cap,64),(128,a.star_output_cap)}
                if shapes!=required or summary['requests']!=12:raise ValueError('Missing memory-stress shape or pilot outcomes')
                for role,r in summary['headroom'].items():
                    if not r['samples'] or r['min_free_mib']<=0:raise ValueError(f'Incomplete memory headroom on {role}')
                    min_free.append(r['min_free_mib'])
    got=set()
    same_decode_vm = aliases['decode-1'] == aliases['decode-2']
    path_evidence = {}
    def record_path(vm, component, value):
        path_evidence.setdefault(vm, {}).setdefault(component, set()).add(value)

    for path in sorted(a.headroom.glob('capture-*/*.tgz')):
        with tarfile.open(path) as archive:
            for member in archive:
                if not member.isfile():continue
                name=Path(member.name).name
                if not (name.endswith('.log') or name.endswith('events.jsonl') or '/events/' in member.name):continue
                raw=archive.extractfile(member).read()
                if name.startswith('nccl-') and b'GDRDMA' in raw:got.add(('native_nccl',path.stem))
                if 'prefill' in name and name.endswith('.log'):
                    for device in re.findall(rb'RDMA device:\s*([A-Za-z0-9_.:-]+)', raw):
                        got.add(('mooncake', path.stem))
                        record_path(path.stem, 'mooncake_rdma_device', device.decode())
                if name.startswith('ffn-') and name.endswith('.log'):
                    for transport in re.findall(rb'via ([^\s]+)', raw):
                        if b'GDRDMA' in transport or (same_decode_vm and transport.startswith(b'P2P/')):
                            got.add(('ffn_nccl', path.stem))
                            record_path(path.stem, 'ffn_nccl_transport', transport.decode())
                if name == 'attn.log':
                    for transport in re.findall(rb'Transport=(RDMA|IPC)\b', raw):
                        if transport == b'RDMA' or same_decode_vm:
                            got.add(('stepmesh', path.stem))
                            record_path(path.stem, 'stepmesh_transport', transport.decode())
                if '/events/' in member.name:
                    for line in raw.splitlines():
                        ev=json.loads(line)
                        if ev.get('attempt_id')!=a.headroom.name:raise ValueError('Cross-attempt journal')
                        if ev.get('event')=='batch_membership' and ev.get('request_ids'):
                            label=ev['role']
                            if label.startswith('rank-'):
                                logical=ranks[int(label.split('-')[-1])]
                            else:
                                logical={'prefill':ranks[0],'prefill-0':ranks[0],'prefill-1':ranks[1],
                                         'attn':ranks[-1],'ffn-0':ranks[-2],'ffn-1':ranks[-1]}[label]
                            if aliases[logical]!=path.stem:raise ValueError('Rank journal on unexpected VM')
                            got.add(('batch',logical))
                        if ev.get('event')=='kv_receive_complete':got.add(('kv_receive',path.stem))
                        if ev.get('event')=='server_completion':got.add(('terminal',path.stem))
                        if ev.get('event')=='batch_forward_dispatched' and ev.get('host_spans'):got.add(('exchange',path.stem))
                if b'"moe_dispatch": "routed-single-token"' in raw:got.add(('routed_experts',path.stem))
        check_file('ranks_'+path.stem,path)
    gpu_roles=set(placement['nodes'])-{'loadgen'}
    def roles(kind):return {r for t,r in got if t==kind}
    if not roles('terminal') or roles('batch')!=gpu_roles:raise ValueError('Incomplete normalized request/batch capture')
    if engine=='hexgen3':
        if not (roles('stepmesh') and roles('mooncake') and roles('exchange') and roles('ffn_nccl') and roles('kv_receive')):
            raise ValueError(f'Missing served HexGen-3 transport evidence {sorted(got)}')
    elif roles('native_nccl')!=set(aliases.values()) or not roles('routed_experts') or (engine=='hexgen2' and not roles('kv_receive')):
        raise ValueError(f'Missing native serving evidence {sorted(got)}')
    for role in gpu_roles:
        vm=aliases[role]
        prov=read(check_file('provenance_'+vm,a.provenance/(vm+'.json')))
        if prov['checkpoint']['checkpoint.identity.json']['sha256']!=stage['checkpoint_identity'][vm]:
            raise ValueError('Checkpoint identity changed')
        if engine=='hexgen3':
            source = 'b0b44b98eaa8851fba78aa5e131781298a901ac0dceef2573a8ac921838c1c4c'
            if resident.get('ffn_omit_unused_lm_head') is True and vm==aliases['decode-1']:
                if not same_decode_vm:
                    raise ValueError('Dedicated A FFN projection plan requires two co-located decode GPUs')
                # Same loader and forward methods; only the unused FFN projection allocation changes.
                source = 'e6d5ed5dc961ee34baacebfb324fabf9b954460484f4e71eddb3b1d82d628c99'
            if prov['source_sha256'].get('hexgen3-openr1/runtime/python/sglang/srt/models/qwen2_moe.py')!=source:
                raise ValueError('Unverified HexGen-3 shared expert loader')
    receipt={'schema_version':1,'utc_ns':time.time_ns(),'fleet':a.fleet,'engine':a.engine,'slice_id':sid,
             'model_revision':'ec052fda178e241c7c443468d2fa1db6618996be','precision':'fp16','status':'qualified',
             'reference_tokens':checks['reference_tokens']['path'],'min_device_free_mib_across_headroom_pilots':min(min_free),
              'runtime_evidence':[list(x) for x in sorted(got)],'evidence':checks,
             'served_paths':{vm:{k:sorted(v) for k,v in paths.items()} for vm,paths in path_evidence.items()}}
    if a.bf16:receipt['archived_bf16_slice_id']=bf16_sid
    if a.fleet=='STAR' and resident.get('heterogeneous_ffn_tp'):
        from h3_runtime_args import recover
        for path in (a.smoke,a.headroom):
            observed=recover(path)['roles']
            for role,expected_settings in {
                'prefill-0':(resident['prefill_static_fraction'],resident['prefill_cache_tokens'],resident['prefill_attention_backend']),
                'prefill-1':(resident['prefill_static_fraction'],resident['prefill_cache_tokens'],resident['prefill_attention_backend']),
                'ffn-0':(resident['ffn_static_fraction'],1792,'triton'),
                'ffn-1':(resident['ffn_static_fraction'],1792,'triton'),
                'attn':(0.90,resident['attention_cache_tokens'],'triton'),
            }.items():
                actual=tuple(observed[role][k] for k in ('mem_fraction_static','max_total_tokens','attention_backend'))
                if actual!=expected_settings:raise ValueError(f'Unexpected effective STAR worker settings on {role}: {actual}')
        receipt['deployment_variant']=validate_star_plan(resident)
    if a.length_cap:receipt['qualification_length_cap']=a.length_cap
    if a.fleet=='STAR':receipt.update(star_assignment=placement['star_assignment'],qualification_output_cap=a.star_output_cap or 256)
    if fallback:
        from d_paths import verify_fallback
        receipt['scoped_transport']=verify_fallback(root,a.engine,a.headroom,links,check_file)
    if resident:
        receipt['h3_resident_plan'] = checks['h3_resident_plan']['path']
    with a.out.open('x') as out:out.write(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    main()
