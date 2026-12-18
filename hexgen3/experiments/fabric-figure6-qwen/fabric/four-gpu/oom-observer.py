"""Qualification-only sitecustomize, activated when a serving rank initializes CUDA."""
from functools import wraps
import json
import os
from pathlib import Path
import time


def install(directory):
    import torch

    def record(event, **fields):
        row = {'schema_version':1, 'event':event, 'utc_ns':time.time_ns(), 'monotonic_ns':time.monotonic_ns(),
               'attempt_id':os.environ.get('HEXGEN_ATTEMPT_ID'), 'role':os.environ.get('HEXGEN_ROLE'),
               'pid':os.getpid(), 'pgid':os.getpgid(0), 'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'), **fields}
        with (directory / (str(os.getpid()) + '.jsonl')).open('a') as file:
            file.write(json.dumps(row) + '\n')

    def projection_registered(model, name, projection):
        if name != 'lm_head' or type(model).__name__ != 'Qwen2MoeForCausalLM':
            return
        load_weights = model.load_weights

        @wraps(load_weights)
        def observe_loaded(*args, **kwargs):
            result = load_weights(*args, **kwargs)
            rows = [{'parameter':key, 'shape':list(value.shape), 'dtype':str(value.dtype),
                     'device':str(value.device), 'bytes':value.numel() * value.element_size()}
                    for key,value in projection.named_parameters()]
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else None
            record('qwen_lm_head_after_weight_load', projection_class=type(projection).__name__,
                   distributed_rank=rank, current_cuda_device=torch.cuda.current_device() if torch.cuda.is_initialized() else None,
                   parameters=rows, cuda_parameter_bytes=sum(r['bytes'] for r in rows if r['device'].startswith('cuda')),
                   cpu_parameter_bytes=sum(r['bytes'] for r in rows if r['device'].startswith('cpu')))
            return result

        model.load_weights = observe_loaded

    # Observe the actual local role shard after the checkpoint loader is done.
    torch.nn.modules.module.register_module_module_registration_hook(projection_registered)

    def observe(device, allocation, allocator_limit, free):
        # PyTorch invokes observers after releasing its allocator mutex.
        try:
            memory = torch.cuda.memory_stats(device)
            stats = {key:memory.get(key) for key in ('allocated_bytes.all.current', 'reserved_bytes.all.current',
                                                     'active_bytes.all.current', 'num_ooms')}
            reason = None
        except Exception as err:
            stats, reason = None, repr(err)
        record('cuda_oom', device_index=device, requested_allocator_block_bytes=allocation,
               allocator_limit_or_device_total_bytes=allocator_limit, device_free_bytes=free,
               process_allocator_stats=stats, stats_unavailable_reason=reason)

    def attach():
        if (os.environ.get('HEXGEN_ROLE','').startswith('prefill')
                and Path(__file__).with_name('t4_sdpa_observer.py').is_file()):
            from t4_sdpa_observer import install as observe_cuda_sdpa
            observe_cuda_sdpa(directory.parent/'attention-witness', torch)
        if os.environ.get("HEXGEN_REGISTRATION_DIR"):
            from registration_observer import install as install_registration
            install_registration(Path(os.environ["HEXGEN_REGISTRATION_DIR"]), torch)
        try:
            torch._C._cuda_attach_out_of_memory_observer(observe)
            record('oom_observer_attached', torch_version=torch.__version__, allocator=torch.cuda.get_allocator_backend())
        except Exception as err:
            record('oom_observer_unavailable', reason=repr(err))

    # A launcher or a CPU-only helper that never uses CUDA acquires no GPU context.
    torch.cuda._lazy_call(attach)


if os.environ.get('HEXGEN_OOM_DIR'):
    install(Path(os.environ['HEXGEN_OOM_DIR']))
