"""Reconcile final guest evidence with local archives before handing a fleet to the coordinator."""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
FAB = HERE.parents[1] / 'fabric-figure6-qwen/fabric'
sys.path.insert(0, str(FAB))
from controller import ssh
sys.path.insert(0, str(HERE.parent / 'control'))
from timing_gate import timing_slot


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')


def digest(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def candidate_archives(stage, measured, role):
    archives = [(p, None) for p in stage.rglob(role + '.tgz')]
    for attempt in measured:
        replay = attempt / 'lifecycle' / (role + '-collection.tgz')
        if replay.is_file():
            archives.append((replay, attempt.name))
        archives.extend((p, None) for p in (attempt / 'lifecycle/engine').rglob(role + '.tgz'))
    return archives


def archive_matches(inventory, stage, measured, role):
    """Find exact guest-relative paths and digests in role captures, retaining provenance."""
    unresolved = {key for key, info in inventory['files'].items() if info['kind'] == 'file'}
    matches = {}
    archives = candidate_archives(stage, measured, role)

    def remember(key, stream, source, member=None):
        if digest(stream) == inventory['files'][key]['sha256']:
            matches[key] = {'source': str(source), 'member': member}
            unresolved.remove(key)

    unreadable = []
    for path, replay_id in archives:
        try:
            with tarfile.open(path, mode='r|*') as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    rel = str(PurePosixPath(member.name))
                    names = ([f'campaign-raw/{replay_id}/{rel}'] if replay_id else
                             ['hexgen2-qwen/' + rel, 'hexgen3-openr1/' + rel])
                    for key in names:
                        if key in unresolved and member.size == inventory['files'][key]['bytes']:
                            remember(key, archive.extractfile(member), path, member.name)
                            break
        except (EOFError, OSError, tarfile.TarError) as error:
            # Preserve the failed archive and recover its members from the guest.
            # A finalized handoff must not depend on a partial archive being readable.
            for key in [k for k, ref in matches.items() if ref['source'] == str(path)]:
                del matches[key]
                unresolved.add(key)
            unreadable.append({'source': str(path), 'error': str(error)})
    prefix = 'openr1-controller/campaign-qual/'
    for key in sorted(unresolved.copy()):
        if role != 'loadgen' or not key.startswith(prefix):
            continue
        aid, name = key[len(prefix):].split('/', 1)
        source = stage / aid / 'qualification' / name
        if source.is_file() and not source.is_symlink():
            with source.open('rb') as stream:
                remember(key, stream, source)
    return matches, sorted(unresolved), unreadable


def recover(run, node, output, inventory, paths):
    missing = output / (node + '-uncaptured.tgz')
    encoded = b''.join(path.encode() + b'\0' for path in paths)
    with missing.open('xb') as dest:
        ssh(run, node, 'cd "$HOME" && tar -czf - --null --verbatim-files-from -T -', input=encoded,
            stdout=dest, check=True, timeout=7200)
    found = {}
    with tarfile.open(missing, mode='r|*') as tar:
        for member in tar:
            if not member.isfile() or member.name in found or member.name not in inventory['files']:
                raise ValueError(f'Unexpected recovered member {member.name}')
            if digest(tar.extractfile(member)) != inventory['files'][member.name]['sha256']:
                raise ValueError(f'Changed guest file {member.name}')
            found[member.name] = {'source': str(missing), 'member': member.name}
    if sorted(found) != paths:
        raise ValueError('Final evidence archive is incomplete')
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, type=Path, help='Existing guest staging directory with placement.json')
    p.add_argument('--global-lock', type=Path, help='Acquire the campaign timing slot after the fleet owner lock for final guest downloads')
    p.add_argument('--working', required=True, type=Path, help='Fleet owner working root with scored attempts')
    p.add_argument('--output', required=True, type=Path, help='New unique evidence directory')
    p.add_argument('--collection', action='append', type=Path, default=[], help='Additional existing collection for coordinator retention')
    p.add_argument('--handoff', required=True, type=Path, help='Publish this immutable receipt only on complete idle coverage')
    args = p.parse_args()
    stage, working, output = [x.resolve() for x in (args.stage, args.working, args.output)]
    placement = json.loads((stage / 'placement.json').read_bytes())
    sid, fleet = placement['slice_id'], placement['fleet']
    if fleet not in ('A','B','C','D','STAR') or args.handoff.exists():
        raise ValueError('Invalid fleet or existing handoff')
    with (working / (fleet + '-owner.lock')).open('a+') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with timing_slot(args.global_lock) if args.global_lock else nullcontext():
            collect(args, stage, working, output, placement)


def collect(args, stage, working, output, placement):
    sid, fleet = placement['slice_id'], placement['fleet']
    all_collections = [stage, output, *(d.resolve(strict=True) for d in args.collection)]
    output.mkdir(parents=True, exist_ok=False)
    measured = [path.parent for path in working.glob('*/manifest.json')
                if json.loads(path.read_bytes()).get('slice_id') == sid]
    nodes = {}
    for name, spec in sorted(placement['nodes'].items()):
        nodes.setdefault(spec['management_ip'], []).append(name)
    done = {}
    commands = []
    inventory_script = (HERE / 'guest_final_inventory.py').read_bytes()
    shutil.copyfile(HERE / 'guest_final_inventory.py', output / 'guest_final_inventory.py')
    shutil.copyfile(Path(__file__).resolve(), output / 'final_guest_collection.py')
    for roles in nodes.values():
        node = roles[0]
        def query(label, command, code=None, *, required=True):
            commands.append({'role':node,'label':label,'command':command,'utc_ns':time.time_ns()})
            target = output / (node + '-' + label)
            with target.open('xb') as out, (output/(node+'-'+label+'.stderr')).open('xb') as err:
                result = ssh(stage, node, command, input=code, stdout=out, stderr=err, check=required, timeout=7200)
                commands[-1]['returncode'] = result.returncode
            return target
        kind = 'cpu' if roles == ['loadgen'] else 'gpu'
        cmd = f'python3 - {fleet} {kind}'
        before = json.loads(query('inventory.json', cmd, inventory_script).read_bytes())
        if not before['idle']:
            raise RuntimeError(f'{node} still has active serving or GPU processes; inspect retained inventory')
        query('provenance.json', 'python3 - --role ' + shlex.quote(node), (HERE/'capture_guest.py').read_bytes())
        query('kernel-driver.log', "sudo -n journalctl _TRANSPORT=kernel --no-pager --output=short-iso --grep='[Nn][Vv][Rr][Mm]|[Nn][Vv][Ii][Dd][Ii][Aa]|mlx5|[Ii][Oo][Mm][Mm][Uu]|vfio'", required=False)
        matches, missing, unreadable = archive_matches(before, stage, measured, node)
        if missing:
            matches.update(recover(stage, node, output, before, missing))
        after = json.loads(query('verified-inventory.json', cmd, inventory_script).read_bytes())
        if not after['idle'] or after['boot_id'] != before['boot_id'] or after['files'] != before['files']:
            raise RuntimeError(f'{node} state changed during final collection')
        node_map = output / (node + '-verified-files.json')
        write(node_map, matches)
        done[node] = {'roles':roles,'hostname':after['hostname'],'boot_id':after['boot_id'],'gpu_devices':after['gpu_devices'],
                      'idle':True,'guest_regular_files':len(matches),'newly_collected_files':len(missing),
                      'symlinks_recorded_without_following':sum(v['kind']=='symlink' for v in after['files'].values()),
                      'partial_local_archives':unreadable,'resolved_map':str(node_map),'process_evidence':str(output/(node+'-verified-inventory.json'))}
    write(output/'commands.json', commands)
    if args.global_lock:
        write(output/'collection-timing-slot.json', {'schema_version':1, 'fleet':fleet, 'slice_id':sid,
              'lock':str(args.global_lock.resolve()), 'first_guest_query_utc_ns':commands[0]['utc_ns'],
              'all_guest_queries_completed_utc_ns':time.time_ns()})
    inventory = {}
    for path in sorted(output.iterdir()):
        if path.is_file():
            with path.open('rb') as handle: inventory[path.name] = digest(handle)
    write(output/'SHA256.json',inventory)
    write(args.handoff,{'schema_version':1,'utc_ns':time.time_ns(),'fleet':fleet,'slice_id':sid,'status':'guest_evidence_complete',
                        'staging':str(stage),'collection':[str(v) for v in all_collections],'final_guest_evidence':str(output),
                        'inactive_guest_process_checks':done,'working_attempts':[str(p) for p in sorted(measured)],
                        'checksums':str(output/'SHA256.json')})


if __name__ == '__main__':
    main()
