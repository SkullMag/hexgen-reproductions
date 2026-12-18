"""Qualification-only CUDA registration and first model collective observations."""
import ctypes
import inspect
import json
import os
from pathlib import Path
import time


def install(directory, torch):
    import pynvml as nv
    from mooncake import engine

    class Attributes(ctypes.Structure):
        _fields_ = [('kind', ctypes.c_int), ('ordinal', ctypes.c_int),
                    ('device_pointer', ctypes.c_void_p), ('host_pointer', ctypes.c_void_p)]

    cudart = ctypes.CDLL('libcudart.so.12')
    cudart.cudaPointerGetAttributes.argtypes = [ctypes.POINTER(Attributes), ctypes.c_void_p]
    cudart.cudaPointerGetAttributes.restype = ctypes.c_int
    nv.nvmlInit()
    visible = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    directory.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    base = {'schema_version':1, 'run_id':os.environ['HEXGEN_RUN_ID'], 'attempt_id':os.environ['HEXGEN_ATTEMPT_ID'],
            'role':os.environ['HEXGEN_ROLE'], 'pid':pid, 'visible_devices':visible}
    target = directory / (str(pid) + '.jsonl')
    devices = {}

    def device():
        # The launcher can select its real TP device after lazy CUDA initialization.
        logical = torch.cuda.current_device()
        if logical not in devices:
            handle = nv.nvmlDeviceGetHandleByIndex(int(visible[logical]))
            uuid = nv.nvmlDeviceGetUUID(handle)
            devices[logical] = (handle, uuid.decode() if isinstance(uuid,bytes) else uuid)
        return logical, devices[logical][0], devices[logical][1]

    def record(event, **fields):
        logical, _, uuid = device()
        with target.open('a') as out:
            row = dict(base, event=event, logical_cuda_device=logical, gpu_uuid=uuid, monotonic_ns=time.monotonic_ns(), utc_ns=time.time_ns(), **fields)
            out.write(json.dumps(row, allow_nan=False) + '\n')

    def bar1():
        try:
            m = nv.nvmlDeviceGetBAR1MemoryInfo(device()[1])
            return {'total_bytes':m.bar1Total, 'used_bytes':m.bar1Used, 'free_bytes':m.bar1Free}
        except nv.NVMLError as exc:
            return {'total_bytes':None, 'used_bytes':None, 'free_bytes':None, 'unavailable_reason':str(exc)}

    def context(ptr, frame):
        while frame is not None:
            if frame.f_code.co_name == 'register_buffer_to_engine':
                kv = frame.f_locals['self'].kv_args
                for kind, pointers in [('kv',kv.kv_data_ptrs),('aux',kv.aux_data_ptrs)]:
                    for index, value in enumerate(pointers):
                        if int(value)==ptr:
                            return kind,index
            frame = frame.f_back
        return None,None

    # Keep the real pybind object and all its normal methods; only intercept the return of register_memory.
    class ObservedTransferEngine(engine.TransferEngine):
        def register_memory(self, ptr, length, *args, **kwargs):
            before = bar1()
            attr = Attributes()
            inspect_rc = cudart.cudaPointerGetAttributes(ctypes.byref(attr), ctypes.c_void_p(ptr))
            kind, index = context(ptr, inspect.currentframe().f_back)
            meta = dict(pointer=ptr, length_bytes=length, buffer_kind=kind, buffer_index=index,
                        tp_rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else None,
                        pointer_attribute_rc=inspect_rc,
                        pointer_memory_type={0:'unregistered',1:'host',2:'device',3:'managed'}.get(attr.kind) if inspect_rc==0 else None,
                        pointer_cuda_ordinal=attr.ordinal if inspect_rc==0 else None, bar1_before=before)
            try:
                rc = super().register_memory(ptr, length, *args, **kwargs)
            except Exception as err:
                record('mooncake_register_memory', **meta, status=None, error=str(err), bar1_after=bar1())
                raise
            record('mooncake_register_memory', **meta, status=rc, error=None, bar1_after=bar1())
            return rc

    engine.TransferEngine = ObservedTransferEngine
    if Path(__file__).with_name("registration_spans.py").is_file():
        from registration_spans import install as observe_writes
        observe_writes(engine, directory, base, device)
    native = torch.distributed.all_reduce
    seen = False

    def first_embedding_all_reduce(tensor, *args, **kwargs):
        nonlocal seen
        if seen or not tensor.is_cuda:
            return native(tensor, *args, **kwargs)
        frame = inspect.currentframe().f_back
        while frame is not None and not frame.f_code.co_filename.endswith('/vocab_parallel_embedding.py'):
            frame = frame.f_back
        if frame is None:
            return native(tensor, *args, **kwargs)
        seen = True
        group = kwargs.get('group', args[1] if len(args)>1 else None)
        meta = dict(tp_rank=torch.distributed.get_rank(group), group_size=torch.distributed.get_world_size(group),
                    backend=str(torch.distributed.get_backend(group)), pointer=tensor.data_ptr(),
                    dtype=str(tensor.dtype), shape=list(tensor.shape), payload_bytes=tensor.numel()*tensor.element_size())
        record('first_embedding_all_reduce_begin', **meta, bar1=bar1())
        try:
            result = native(tensor,*args,**kwargs)
        except Exception as exc:
            record('first_embedding_all_reduce_error', **meta, error=str(exc), bar1=bar1())
            raise
        record('first_embedding_all_reduce_return', **meta, bar1=bar1())
        return result

    torch.distributed.all_reduce = first_embedding_all_reduce
    record('registration_observer_ready', bar1=bar1())
