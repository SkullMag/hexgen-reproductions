"""Apply or restore the matched H3 streaming diagnostic on one idle router guest."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'fabric-figure6-qwen/fabric'))
from controller import placement, ssh

SOURCE = 'runtime/python/sglang/srt/disaggregation/mini_lb.py'
ORIGINAL = '002c339f915c43b1d400ed5235d608e2e698fe18eda5380c9bd12c855a8a28b3'
DIAGNOSTIC = 'd71be8cef0481f828b5a0106332cffa697e1fb3b4f527546b98e7fc066dca758'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('apply', 'restore'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = placement(args.run_dir)
    role = 'prefill' if 'prefill' in config['nodes'] else 'prefill-1'
    patch = (HERE / 'h3-stream-prefill-lifetime.patch').read_bytes()
    before, after = (ORIGINAL, DIAGNOSTIC) if args.action == 'apply' else (DIAGNOSTIC, ORIGINAL)
    opts = ['-R'] if args.action == 'restore' else []
    # Require the observed source hash and an idle router both before changing it.
    command = '\n'.join((
        'set -eu',
        'cd "$HOME/hexgen3-openr1"',
        'gpu_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)',
        'test -z "$gpu_apps"',
        "if pgrep -u \"$(id -u)\" -f '^([^ ]*python[^ ]*) -u -m sglang[.]srt[.]disaggregation[.]mini_lb( |$)' >/dev/null; then exit 3; fi",
        'sha256sum ' + SOURCE,
        shlex.join(['echo', before + '  ' + SOURCE]) + ' | sha256sum --check --status',
        shlex.join(['git', 'apply', *opts, '-']),
        'sha256sum ' + SOURCE,
        shlex.join(['echo', after + '  ' + SOURCE]) + ' | sha256sum --check --status',
    ))
    evidence = {'schema_version': 1, 'started_utc_ns': time.time_ns(), 'action': args.action,
                'slice_id': config['slice_id'], 'router_role': role, 'source': SOURCE, 'command': command,
                'patch_sha256': hashlib.sha256(patch).hexdigest(), 'expected_before': before, 'expected_after': after}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out:
        result = ssh(args.run_dir, role, command, input=patch, capture_output=True, timeout=45)
        evidence.update(ended_utc_ns=time.time_ns(), returncode=result.returncode,
                        stdout=result.stdout.decode(), stderr=result.stderr.decode())
        json.dump(evidence, out, indent=2)
        out.write('\n')
    result.check_returncode()


if __name__ == '__main__':
    main()
