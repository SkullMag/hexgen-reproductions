"""Check Qwen prefill-to-decode KV transfer on the CERN three-rank placement."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import Qwen2MoeConfig

from .comparison_model import State
from .qwen_stage import QwenStage
from .transport import recv_packet, send_packet


def qualify(model_dir, cases, device, dtype=torch.bfloat16, logits_dir=None):
    rank = dist.get_rank()
    layers = Qwen2MoeConfig.from_pretrained(model_dir, local_files_only=True).num_hidden_layers
    split = layers // 2
    partitions = [(0, layers), (0, split), (split, layers)]
    # Rank zero is the independent eager-expert reference. The partitioned
    # decoder uses the same routed-expert implementation as the serving ranks.
    stage = QwenStage(model_dir, *partitions[rank], device=device, dtype=dtype,
                      fast_moe_decode=rank != 0)
    results = []
    for case_index, case in enumerate(cases):
        prompt = torch.tensor([case['input_ids']], dtype=torch.long, device=device)
        length, count = prompt.shape[1], case['max_new_tokens']
        if not 0 < length or not 0 < count or length + count > stage.hf.max_position_embeddings:
            raise ValueError('Smoke request is outside the checkpoint context limit')
        if rank == 0:
            reference = State(length + count, prompt.shape[0])
            logits = stage(prompt, reference)
            expected_logits = [logits.detach().cpu()] if logits_dir else []
            first = logits.argmax(-1)
            reference.sequence_len_offset = length
            for peer, (begin, end) in enumerate(partitions[1:], start=1):
                live = {str(i): reference.key_value_memory_dict[i][:, :length] for i in range(begin, end)}
                send_packet({'first': first, **live}, {'id': case['id']}, peer)
            token = first
            expected = [token]
            for _ in range(count - 1):
                logits = stage(token[:, None], reference)
                token = logits.argmax(-1)
                if logits_dir:
                    expected_logits.append(logits.detach().cpu())
                reference.sequence_len_offset += 1
                expected.append(token)
            actual, metadata = recv_packet(2)
            matches = metadata['id'] == case['id'] and torch.equal(torch.stack(expected, dim=1), actual['tokens'])
            results.append({'id': case['id'], 'matched': matches, 'output_tokens': count,
                            'reference_token_ids': torch.stack(expected, dim=1)[0].tolist(),
                            'transferred_token_ids': actual['tokens'][0].tolist()})
            if logits_dir:
                torch.save({'id': case['id'], 'input_ids': case['input_ids'],
                            'logits': torch.cat(expected_logits), 'dtype': str(dtype)},
                           logits_dir / f'reference-{case_index}.pt')
        else:
            tensors, metadata = recv_packet(0)
            if metadata['id'] != case['id']:
                raise ValueError('Received KV cache for a different request')
            token, state = stage.restore(tensors, length, count)
            generated = [token]
            decode_logits = []
            for _ in range(count - 1):
                token, logits = stage.step(token[:, None], state, None, 1, 2)
                if logits_dir and rank == 2:
                    decode_logits.append(logits.detach().cpu())
                state.sequence_len_offset += 1
                generated.append(token)
            if rank == 2:
                token_ids = torch.stack(generated, dim=1)
                send_packet({'tokens': token_ids}, {'id': case['id']}, 0)
                if logits_dir and decode_logits:
                    torch.save({'id': case['id'], 'input_ids': case['input_ids'],
                                'output_ids': token_ids[0].tolist(), 'first_step': 1,
                                'logits': torch.cat(decode_logits), 'dtype': str(dtype)},
                               logits_dir / f'transferred-{case_index}.pt')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dtype', choices=['bfloat16', 'float16'], default='bfloat16')
    parser.add_argument('--logits-dir', type=Path, help='Retain complete per-step logits for qualification diagnostics')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    if int(os.environ.get('WORLD_SIZE', 0)) != 3:
        parser.error('Set WORLD_SIZE=3 with one process per rank')
    cases = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    if not cases:
        parser.error('Trace is empty')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    backend = 'gloo'
    if device.type == 'cuda':
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
        torch.cuda.set_device(device)
        backend = 'nccl'
    device_id = device if backend == 'nccl' else None
    dist.init_process_group(backend, device_id=device_id, timeout=timedelta(minutes=10))
    try:
        if args.logits_dir:
            args.logits_dir.mkdir(parents=True, exist_ok=True)
        results = qualify(args.model_dir, cases, device, getattr(torch, args.dtype), args.logits_dir)
        if device_id is not None:
            dist.barrier(device_ids=[device_id.index])
        if dist.get_rank() == 0:
            report = {'device': device.type, 'backend': backend, 'dtype': args.dtype, 'reference_moe': 'transformers-eager', 'requests': results,
                      'passed': all(row['matched'] for row in results)}
            with args.output.open('x') as f:
                json.dump(report, f, indent=2)
                f.write('\n')
            if not report['passed']:
                raise SystemExit(2)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
