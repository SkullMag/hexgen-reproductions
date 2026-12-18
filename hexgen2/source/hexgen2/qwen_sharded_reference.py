"""Greedy eager-expert Qwen reference on one GPU or split over two ranks."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from transformers import Qwen2MoeConfig

from .comparison_model import State
from .qwen_stage import QwenStage


@torch.inference_mode()
def generate(checkpoint, trace, dtype, device, output):
    rank = dist.get_rank()
    layers = Qwen2MoeConfig.from_pretrained(checkpoint, local_files_only=True).num_hidden_layers
    tail_rank = dist.get_world_size() - 1
    bounds = ((0, layers // 2), (layers // 2, layers))[rank] if tail_rank else (0, layers)
    stage = QwenStage(checkpoint, *bounds, device=device, dtype=dtype, fast_moe_decode=False)
    assert stage.source['moe_dispatch'] == 'transformers-eager'
    references = {}
    for case_index, case in enumerate(trace):
        prompt = torch.tensor([case['input_ids']], dtype=torch.long, device=device)
        budget = case['max_new_tokens']
        if case['id'] in references or not 0 < budget <= stage.hf.max_position_embeddings - prompt.size(1):
            raise ValueError('Invalid or repeated reference request')
        state = State(prompt.size(1) + budget, 1)
        history, vectors = [], []
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for step in range(budget):
            inputs = prompt if step == 0 else token[:, None]
            token, logits = stage.step(inputs, state, None, 0, tail_rank)
            state.sequence_len_offset += inputs.size(1)
            history.append(token.item())
            if rank == tail_rank:
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Nonfinite reference logits at {case['id']}/{step}")
                vectors.append(logits.cpu())
        references[case['id']] = history
        if rank == tail_rank:
            torch.save({'id': case['id'], 'input_ids': case['input_ids'], 'output_ids': history,
                        'dtype': str(dtype), 'logits': torch.cat(vectors)},
                       output / f'reference-{case_index}.pt')
    receipt = {'schema_version': 1, 'utc_ns': time.time_ns(), 'rank': rank, 'source': stage.source,
               'device': str(device), 'transport': dist.get_backend(), 'requests': len(references),
               'peak_allocated_bytes_last_case': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
    (output / f'rank-{rank}.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if rank == tail_rank:
        (output / 'tokens.json').write_text(json.dumps(references, indent=2, sort_keys=True) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dtype', choices=['float16', 'bfloat16'], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if int(os.environ['WORLD_SIZE']) not in (1, 2):
        parser.error('This eager reference supports one or two pipeline ranks')
    args.output.mkdir(parents=True, exist_ok=True)
    trace = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    if not trace or (args.output / f"rank-{int(os.environ['RANK'])}.json").exists():
        parser.error('Use a nonempty trace and a fresh attempt directory')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == 'cuda':
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
        torch.cuda.set_device(device)
    dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo', timeout=timedelta(minutes=15))
    try:
        generate(args.model_dir, trace, getattr(torch, args.dtype), device, args.output)
        if os.environ.get('HEXGEN_COLOCATED_REFERENCE_EXIT') == '1':
            # Both STAR prefill ranks share one ephemeral VM and attempt directory.
            # The final NCCL barrier can hang after both rank receipts are already on disk.
            # All model execution uses the ordinary NCCL group. Synchronize every CUDA op
            # before exchanging host acknowledgements and releasing devices at process exit.
            if dist.get_world_size()!=2 or device.type!='cuda':raise RuntimeError('Expected a colocated two-GPU teacher')
            torch.cuda.synchronize(device)
            rank=dist.get_rank()
            tmp=args.output/f'.ready-{rank}.tmp';tmp.write_text(str(os.getpid())+'\n');tmp.rename(args.output/f'ready-{rank}')
            deadline=time.monotonic()+120
            while not all((args.output/f'ready-{i}').is_file() for i in (0,1)):
                if time.monotonic()>=deadline:raise RuntimeError('Second colocated teacher did not acknowledge completed GPU operations')
                time.sleep(.1)
            os._exit(0)
        dist.barrier(device_ids=[device.index] if device.type == 'cuda' else None)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
