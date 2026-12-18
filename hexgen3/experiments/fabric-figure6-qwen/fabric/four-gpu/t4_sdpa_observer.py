"""Qualification-only first CUDA SDPA call from the released SGLang prefill backend."""
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path


def install(directory, torch):
    from torch.nn import functional
    import pynvml
    original=functional.scaled_dot_product_attention
    observed=False
    directory.mkdir(parents=True,exist_ok=True)

    def first(q,k,v,*args,**kwargs):
        nonlocal observed
        caller=inspect.currentframe().f_back
        backend_path=caller.f_code.co_filename
        if observed or not q.is_cuda or not backend_path.endswith('/layers/attention/torch_native_backend.py'):
            return original(q,k,v,*args,**kwargs)
        observed=True
        device=q.device.index
        ids=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
        pynvml.nvmlInit()
        physical=pynvml.nvmlDeviceGetHandleByIndex(int(ids[device]))
        uuid=pynvml.nvmlDeviceGetUUID(physical)
        fields={'schema_version':1,'run_id':os.environ['HEXGEN_RUN_ID'],'attempt_id':os.environ['HEXGEN_ATTEMPT_ID'],
                'role':os.environ['HEXGEN_ROLE'],'pid':os.getpid(),'tp_rank':torch.distributed.get_rank(),
                'gpu_uuid':uuid.decode() if isinstance(uuid,bytes) else uuid,
                'sm_capability':list(torch.cuda.get_device_capability(q.device)),'torch_version':torch.__version__,
                'callsite':caller.f_code.co_name,'source_file':backend_path,'source_sha256':hashlib.sha256(Path(backend_path).read_bytes()).hexdigest(),
                'arguments':{n:{'device':str(t.device),'shape':list(t.shape),'dtype':str(t.dtype)}
                              for n,t in (('query',q),('key',k),('value',v))}}
        out=directory/(str(os.getpid())+'.jsonl')
        def record(event,**extra):
            with out.open('a') as f:print(json.dumps(dict(fields,event=event,utc_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),**extra)),file=f)
        stream=torch.cuda.current_stream(q.device)
        begin=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        record('first_cuda_prefill_sdpa_begin')
        begin.record(stream)
        try:
            result=original(q,k,v,*args,**kwargs)
            end.record(stream)
            end.synchronize()
        except Exception as err:
            record('first_cuda_prefill_sdpa_error',error=repr(err))
            raise
        record('first_cuda_prefill_sdpa_complete',elapsed_cuda_event_ms=begin.elapsed_time(end),
               output_device=str(result.device),output_dtype=str(result.dtype),output_shape=list(result.shape))
        return result

    functional.scaled_dot_product_attention=first
    module=sys.modules.get('sglang.srt.layers.attention.torch_native_backend')
    if module is not None and getattr(module,'scaled_dot_product_attention',None) is original:
        module.scaled_dot_product_attention=first
