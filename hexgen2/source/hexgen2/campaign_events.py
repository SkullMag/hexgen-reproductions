"""Optional process-local event stream. All durations are host-monotonic nanoseconds."""
import hashlib
import json
import os
from pathlib import Path
import time


directory = os.environ.get('HEXGEN_EVENT_DIR')
logits_directory = os.environ.get('HEXGEN_LOGITS_DIR')
detail = os.environ.get('HEXGEN_DETAIL') == '1'
_context = {}
_fd = None
_profiler = None
if os.environ.get('HEXGEN_PROFILE_DIR') and os.environ.get('HEXGEN_PROFILE_REQUEST_ID'):
    from .campaign_profile import BatchProfile
    _profiler = BatchProfile(os.environ['HEXGEN_PROFILE_DIR'], os.environ['HEXGEN_PROFILE_REQUEST_ID'])


def batch_id(ids):
    encoded = json.dumps(ids, separators=(',', ':')).encode()
    return 'batch-' + hashlib.sha256(encoded).hexdigest()[:24]


def bind(**values):
    global _context
    _context = values


def emit(event, **values):
    global _fd
    if not directory:
        return
    role = os.environ['HEXGEN_ROLE']
    if _fd is None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        _fd = os.open(path / f'{role}-{os.getpid()}.jsonl', os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    row = {'schema_version': 1, 'run_id': os.environ['HEXGEN_RUN_ID'],
           'attempt_id': os.environ['HEXGEN_ATTEMPT_ID'], 'role': role,
           'replica': os.environ.get('HEXGEN_REPLICA', '0'), 'pid': os.getpid(),
           'event': event, 'utc_ns': time.time_ns(), 'monotonic_ns': time.monotonic_ns(),
           **values}
    if _profiler is not None:
        _profiler.event(row)
    os.write(_fd, (json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n').encode())


def scoped(event, **values):
    emit(event, **(_context | values))


def transfer(kind, header, tensor, source, target, started, sequence):
    """Caller captures start around the actual framework P2P call, before GPU sync."""
    if directory and 'batch_id' in _context:
        prefix = _context['batch_id']
        transfer_id = f'{prefix}:{sequence}:{source}>{target}:{header}'
        scoped(kind, transfer_id=transfer_id, source_rank=source, target_rank=target,
               tensor=header, payload_bytes=tensor.numel() * tensor.element_size(),
               sequence_offset=sequence, host_call_start_monotonic_ns=started)
