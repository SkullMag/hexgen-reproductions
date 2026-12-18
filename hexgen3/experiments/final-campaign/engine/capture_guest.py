"""Capture deployment facts on a FABRIC guest, including only selected runtime environment keys."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time


def command(argv):
    try:
        r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        return {'argv':argv,'returncode':r.returncode,'output':r.stdout}
    except (OSError,subprocess.TimeoutExpired) as error:
        return {'argv':argv,'error':str(error)}


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role',required=True)
    p.add_argument('--attempt-id')
    args=p.parse_args()
    root=Path.home()/'hexgen2-qwen'
    h3=Path.home()/'hexgen3-openr1'
    source_files=[*root.glob('*.sh'),*root.glob('*.py'),*root.glob('hexgen2/source/hexgen2/*.py'),
                  *root.glob('hexgen1/source/hexgen/qwen/*.py'),*h3.glob('*.sh'),*h3.glob('*.patch')]
    source_files += [root/'checkpoint'/name for name in ('tokenizer.json','tokenizer_config.json','merges.txt','vocab.json')]
    receipts=[p for p in (root/'checkpoint.identity.json',root/'checkpoint/download-source.json') if p.is_file()]
    linux=['lscpu','-e=CPU,NODE,SOCKET,CORE,ONLINE']
    tools=[linux,['nvidia-smi','-q'],['nvidia-smi','topo','-m'],['rdma','link'],['ip','-s','link'],
           ['git','-C',str(h3),'rev-parse','HEAD'],['git','-C',str(h3),'status','--short'],
           ['git','-C',str(h3),'diff','--','runtime/python/sglang/srt/models/qwen2_moe.py'],
           *[[str(path/'bin/python'),'-m','pip','freeze'] for path in (root/'.venv',h3/'.venv')]]
    if (h3/'runtime/python/sglang/srt').is_dir():
        changes=subprocess.run(['git','-C',str(h3),'diff','--name-only','--','runtime/python'],
                               capture_output=True,text=True,check=True).stdout.splitlines()
        source_files += [h3/f for f in changes]+[h3/'runtime/python/sglang/srt/campaign_trace.py']
    nics={}
    for nic in Path('/sys/class/net').iterdir():
        dev=nic/'device'
        if dev.is_dir():
            real=dev.resolve()
            pci=next((path for path in (real,*real.parents) if (path/'numa_node').is_file()), None)
            nics[nic.name]={'device':real.name,'pci':pci.name if pci else None,
                            'numa_node':(pci/'numa_node').read_text().strip() if pci else None,
                            'unavailable_reason':None if pci else 'guest exposes no PCI NUMA node'}
    procs=[]
    selected={'RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT','CUDA_VISIBLE_DEVICES','HEXGEN_IB_DEVICE',
              'NCCL_IB_HCA','NCCL_IB_GID_INDEX','NCCL_NET','NCCL_NET_GDR_LEVEL','SGLANG_HOST_IP',
              'OPENR1_DTYPE','GLOO_SOCKET_IFNAME','HEXGEN_ATTEMPT_ID','HEXGEN_ROLE','HEXGEN_RUN_ID'}
    if args.attempt_id:
        for directory in Path('/proc').glob('[0-9]*'):
            try:
                env=dict(x.split('=',1) for x in (directory/'environ').read_bytes().decode(errors='replace').split('\0') if '=' in x)
                if env.get('HEXGEN_ATTEMPT_ID') == args.attempt_id:
                    procs.append({'pid':int(directory.name),'cmdline':(directory/'cmdline').read_bytes().decode(errors='replace').split('\0')[:-1],
                                  'environment':{k:v for k,v in env.items() if k in selected}})
            except (OSError,ValueError):
                pass
    report={'schema_version':1,'utc_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns(),'host':platform.node(),
            'kernel':platform.release(),'role':args.role,'attempt_id':args.attempt_id,'processes':procs,
            'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'nics':nics,
            'source_sha256':{str(f.relative_to(Path.home())):digest(f) for f in sorted(set(source_files)) if f.is_file()},
            'checkpoint':{f.name:json.loads(f.read_text()) for f in receipts},'commands':[command(c) for c in tools]}
    print(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    main()
