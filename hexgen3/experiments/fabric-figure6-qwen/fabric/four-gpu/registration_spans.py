"""Observe real registered address ranges and the outcome of each bounded qualification write."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
from itertools import count
import json
import threading
import time


def route(frame):
    while frame is not None:
        if (frame.f_code.co_name == 'transfer_worker'
                and frame.f_code.co_filename.endswith('/disaggregation/mooncake/conn.py')):
            chunk = frame.f_locals['kv_chunk']
            manager = frame.f_locals['self']
            peer = frame.f_locals.get('target_rank_registration_info')
            if peer is None:
                return {}
            return {'room':str(chunk.room), 'chunk_start':chunk.index_slice.start, 'chunk_stop':chunk.index_slice.stop,
                    'pages':len(chunk.prefill_kv_indices), 'last_chunk':bool(chunk.is_last),
                    'source_tp_rank':int(manager.kv_args.engine_rank), 'destination_tp_rank':int(peer.dst_tp_rank),
                    'kv_bytes_per_page':sum(int(n) for n in manager.kv_args.kv_item_lens),
                    'aux_bytes':sum(int(n) for n in manager.kv_args.aux_item_lens[:len(peer.dst_aux_ptrs)])}
        frame = frame.f_back
    return {}


def install(engine, directory, base, device):
    # The equal-TP KV path performs each layer write on a thread-pool worker.
    # Its submitting thread owns the real request room. Preserve it across dispatch.
    state = threading.local()
    original_submit = ThreadPoolExecutor.submit

    def submit(pool, fn, /, *args, **kwargs):
        if (getattr(fn, '__qualname__', '') != 'MooncakeKVManager.send_kvcache.<locals>.process_layer'
                or not fn.__code__.co_filename.endswith('/disaggregation/mooncake/conn.py')):
            return original_submit(pool, fn, *args, **kwargs)
        owner = route(inspect.currentframe().f_back)

        def call(*a, **kw):
            state.owner = owner
            try:
                return fn(*a, **kw)
            finally:
                del state.owner

        return original_submit(pool, call, *args, **kwargs)

    id_sequence = count()
    file = directory / (str(base['pid']) + '-spans.jsonl')
    def emit(kind, **fields):
        with file.open('a') as out:
            print(json.dumps(dict(base, event=kind, utc_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(), **fields)), file=out)

    def session_hash(session):
        return hashlib.sha256(session.encode()).hexdigest()

    class ObservedWriter(engine.TransferEngine):
        def initialize(self, hostname, protocol, transport, *args, **kwargs):
            result = super().initialize(hostname, protocol, transport, *args, **kwargs)
            self.owner_uuid = device()[2]
            if result == 0:
                session = f'{hostname}:{self.get_rpc_port()}'
                emit('mooncake_endpoint', gpu_uuid=self.owner_uuid, session_sha256=session_hash(session),
                     transport=transport, protocol=protocol, hca=args[0] if args else None)
            return result

        def _capture(self, function, session, source, destination, sizes, batched):
            owner = getattr(state, 'owner', None) or route(inspect.currentframe().f_back)
            begin = time.monotonic_ns()
            status = error = None
            try:
                status = function(session, source, destination, sizes)
                return status
            except Exception as exc:
                error = repr(exc)
                raise
            finally:
                end = time.monotonic_ns()
                triples = list(zip(source, destination, sizes, strict=True)) if batched else [(source,destination,sizes)]
                emit('mooncake_api_write', **owner, gpu_uuid=self.owner_uuid,
                     transfer_id=f"mc-span:{base['pid']}:{next(id_sequence)}", remote_session_sha256=session_hash(session),
                     segments=[[int(src),int(dst),int(n)] for src,dst,n in triples],
                     start_monotonic_ns=begin, end_monotonic_ns=end, status=status, error=error)

        def transfer_sync_write(self, session, src, dst, size):
            return self._capture(super().transfer_sync_write, session, src, dst, size, False)

        def batch_transfer_sync_write(self, session, src, dst, sizes):
            return self._capture(super().batch_transfer_sync_write, session, src, dst, sizes, True)

    ThreadPoolExecutor.submit = submit
    engine.TransferEngine = ObservedWriter
