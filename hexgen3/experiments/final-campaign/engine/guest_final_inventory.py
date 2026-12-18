"""Inventory a quiet campaign guest without reading credentials or model weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time


ROOTS = ('campaign-raw', 'openr1-controller/campaign-qual', 'hexgen2-qwen', 'hexgen3-openr1')


def inventory(fleet, gpu, *, sizes_only=False):
    home = Path.home()
    prefix = {'C': '(?:C|Crate|Clength)', 'D': '(?:D|Dlocal|Dlong|Dconfirm)', 'STAR':'(?:StarA|StarB|STAR)'}.get(fleet, fleet)
    attempt_pattern = re.compile(rf'{prefix}(?:[0-9]+)?[-_.][A-Za-z0-9_.-]+$')
    paths = {}
    top_level = {}
    for parent in ROOTS:
        root = home / parent
        top_level[parent] = []
        if not root.is_dir():
            continue
        for attempt in sorted(root.iterdir()):
            if not attempt_pattern.fullmatch(attempt.name) or not attempt.is_dir() or attempt.is_symlink():
                continue
            top_level[parent].append(attempt.name)
            for path in sorted(attempt.rglob('*')):
                name = str(path.relative_to(home))
                if path.is_symlink():
                    paths[name] = {'kind': 'symlink', 'target': os.readlink(path)}
                elif path.is_file():
                    before = path.stat()
                    if sizes_only:
                        paths[name] = {'kind': 'file', 'bytes': before.st_size}
                        continue
                    digest = hashlib.sha256()
                    with path.open('rb') as src:
                        for block in iter(lambda: src.read(1024 * 1024), b''):
                            digest.update(block)
                    after = path.stat()
                    if (before.st_ino, before.st_mtime_ns, before.st_size) != (after.st_ino, after.st_mtime_ns, after.st_size):
                        raise RuntimeError('File changed during final inventory: ' + name)
                    paths[name] = {'kind': 'file', 'bytes': after.st_size, 'sha256': digest.hexdigest()}
    active = []
    uid = os.getuid()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != uid:
                continue
            state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
            if state == 'Z':
                continue
            environ = dict(entry.split(b'=', 1) for entry in (proc / 'environ').read_bytes().split(b'\0') if b'=' in entry)
            marker = environ.get(b'HEXGEN_ATTEMPT_ID', b'').decode(errors='replace')
            argv = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            wd = os.readlink(proc / 'cwd')
            matches = any(str(home / root / aid) in wd or str(home / root / aid) in argv
                          for root, aids in top_level.items() for aid in aids)
            if attempt_pattern.fullmatch(marker) or matches:
                active.append({'pid': int(proc.name), 'pgid': os.getpgid(int(proc.name)),
                               'comm': (proc / 'comm').read_text().strip(), 'attempt_marker': marker})
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    apps = None
    devices = None
    if gpu:
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'], text=True).splitlines()
        devices = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,pci.bus_id', '--format=csv,noheader'], text=True).splitlines()
    return {'schema_version': 1, 'utc_ns': time.time_ns(), 'hostname': socket.gethostname(),
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'fleet': fleet,
            'attempt_directories': top_level, 'files': paths, 'campaign_processes': active,
            'gpu_devices': devices, 'gpu_processes': apps, 'gpu_applicability': 'gpu_guest' if gpu else 'dedicated_cpu_loadgen',
            'idle': not active and not apps}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fleet', choices=(*'ABCD','STAR'))
    parser.add_argument('role_kind', choices=['gpu','cpu'])
    parser.add_argument('--sizes-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(inventory(args.fleet, args.role_kind == 'gpu', sizes_only=args.sizes_only)))
