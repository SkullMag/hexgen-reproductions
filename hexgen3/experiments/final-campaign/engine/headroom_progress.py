"""Observe per-request H3 attention dispatches and terminal events during a qualification pilot."""
import argparse
import json
from pathlib import Path
import time


def follow(root, out, *, interval_s=10):
    streams = {}
    requests = {}
    began = time.monotonic()
    try:
        while True:
            for path in (root / 'events').glob('attn-*.jsonl'):
                if path not in streams:
                    streams[path] = path.open()
                source = streams[path]
                while True:
                    position = source.tell()
                    line = source.readline()
                    if not line.endswith('\n'):
                        source.seek(position)
                        break
                    row = json.loads(line)
                    when = row['monotonic_ns']
                    if row['event'] == 'batch_forward_dispatched':
                        for rid in row['request_ids']:
                            state = requests.setdefault(rid, {'dispatch_count': 0})
                            state.update(dispatch_count=state['dispatch_count'] + 1,
                                         last_batch_id=row['batch_id'], last_dispatch_monotonic_ns=when)
                    elif row['event'] in ('server_abort', 'server_completion'):
                        state = requests.setdefault(row['request_id'], {'dispatch_count': 0})
                        state.update(terminal=row['event'], terminal_monotonic_ns=when,
                                     output_tokens=len(row['output_ids']) if 'output_ids' in row else None)
            stopping = (root / 'qualification-memory.done').is_file()
            event = {'schema_version': 1, 'attempt_id': root.name, 'event': 'headroom_server_progress',
                     'role': 'attn', 'utc_ns': time.time_ns(), 'monotonic_ns': time.monotonic_ns(),
                     'observation_elapsed_s': time.monotonic() - began,
                     'qualification_stop_requested': stopping, 'requests': requests}
            print(json.dumps(event), file=out, flush=True)
            if stopping:
                return
            time.sleep(interval_s)
    finally:
        for source in streams.values():
            source.close()


if __name__ == '__main__':
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', type=Path)
    follow(parser.parse_args().attempt, sys.stdout)
