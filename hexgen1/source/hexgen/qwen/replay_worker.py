"""Serve frozen Qwen requests through HexGen's collocated GPipe path."""

import argparse
from datetime import timedelta
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import threading
import time

import torch
import torch.distributed as dist
from torch import nn
from transformers import Qwen2MoeConfig

from hexgen2 import campaign_events
from hexgen2.comparison_model import NativeStage
from hexgen2.comparison_worker import Service
from hexgen2.qwen_stage import QwenStage
from hexgen2.record import digest
from hexgen_core.gen_p2p_lists import generate_send_recv_lists
from hexgen_core.heterogeneous_pipeline import PipelineParallel


def forward_stage(inputs, state, _positions, model):
    # HexGen slices the enclosing Sequential to one QwenStage on each rank.
    started = time.monotonic_ns()
    result = model[0](inputs[0], state)
    campaign_events.scoped('pipeline_compute_dispatched', sequence_offset=state.sequence_len_offset,
                           host_call_start_monotonic_ns=started)
    return result


class TracedPipeline(PipelineParallel):
    def recv_forward(self, *args, **kwargs):
        started = time.monotonic_ns()
        result = super().recv_forward(*args, **kwargs)
        if result is not None:
            campaign_events.transfer('activation_receive', 'activation', result,
                                     self.get_pipeline_model_parallel_prev_rank(), self.global_rank,
                                     started, self.sequence_offset)
        return result

    def send_forward(self, output_tensor, *args, **kwargs):
        started = time.monotonic_ns()
        result = super().send_forward(output_tensor, *args, **kwargs)
        if not self.is_pipeline_last_stage():
            campaign_events.transfer('activation_send', 'activation', output_tensor, self.global_rank,
                                     self.get_pipeline_model_parallel_next_rank(), started, self.sequence_offset)
        return result


class HexGenQwenPipeline(NativeStage):
    """Keep KV cache with each layer partition for both prefill and decode."""

    def __init__(self, checkpoint, partition, rank, device, max_batch, dtype=torch.bfloat16):
        nn.Module.__init__(self)
        self.hf = Qwen2MoeConfig.from_pretrained(checkpoint, local_files_only=True)
        if any(count < 1 for count in partition) or sum(partition) != self.hf.num_hidden_layers:
            raise ValueError('Pipeline partition must cover all model layers exactly once')
        ranks = list(range(len(partition)))
        start = sum(partition[:rank])
        stop = start + partition[rank]
        stage = QwenStage(checkpoint, start, stop, device=device, max_batch=max_batch, dtype=dtype)
        self.device, self.dtype = stage.device, stage.dtype
        self.output_buffer = stage.output_buffer
        self.source = dict(stage.source, system='hexgen', pipeline='HexGen GPipe',
                           partition=list(partition), tensor_parallel=1)
        modules = [stage if i == rank else nn.Identity() for i in ranks]
        hidden_shape = [[-1, 1, self.hf.hidden_size]]
        self.audit_directory = None
        self.audit_sequence = 0
        pipeline_type = TracedPipeline if campaign_events.directory else PipelineParallel
        self.pipeline = pipeline_type(
            nn.Sequential(*modules), ranks,
            [hidden_shape] * (len(ranks) - 1) + [None],
            layer_output_tensor_dtypes=[[self.dtype]] * (len(ranks) - 1) + [None],
            p2p_lists=generate_send_recv_lists([ranks], ranks), process_group=ranks,
            broadcast_group_list=[rank], nproc_per_node=int(os.environ.get('LOCAL_WORLD_SIZE', '1')),
        )
        self.eval()

    @torch.inference_mode()
    def step(self, ids, state, pair, _head_rank, tail_rank):
        self.pipeline.sequence_offset = state.sequence_len_offset
        output, = self.pipeline.gpipe_forward(
            forward_stage, [[ids], [ids]], [[-1, ids.shape[1], self.hf.hidden_size]],
            inference_params=state, forward_only=True,
        )
        is_tail = self.pipeline.is_pipeline_last_stage()
        token = output.argmax(-1) if is_tail else ids.new_empty(ids.shape[0])
        if is_tail and self.audit_directory:
            torch.save({'context': self.audit_context, 'sequence_offset': state.sequence_len_offset,
                        'logits': output.float().cpu()}, self.audit_directory / f'audit-{self.audit_sequence:06}.pt')
            self.audit_sequence += 1
        started = time.monotonic_ns()
        dist.broadcast(token, src=tail_rank, group=pair)
        campaign_events.scoped('token_broadcast', sequence_offset=state.sequence_len_offset,
                               payload_bytes=token.numel() * token.element_size(), source_rank=tail_rank,
                               host_call_start_monotonic_ns=started)
        return token, output if is_tail else None


class CollocatedService(Service):
    def cooperate(self):
        """The pipeline keeps local KV state and has no transfer epochs."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--dtype', choices=['bfloat16', 'float16'], default='bfloat16')
    parser.add_argument('--partition', type=int, nargs='+', required=True)
    parser.add_argument('--bind', required=True)
    parser.add_argument('--port', type=int, default=8220)
    parser.add_argument('--max-batch', type=int, default=2)
    parser.add_argument('--batch-wait-ms', type=float, default=10)
    parser.add_argument('--max-pending', type=int, default=512)
    parser.add_argument('--request-timeout', type=float, default=1800)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.method, args.phase, args.audit = 'hexgen', 'all', False
    args.kv_transport = 'nccl'
    args.output.mkdir(parents=True, exist_ok=True)
    rank, local_rank, world = (int(os.environ[key]) for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    if world != len(args.partition) or world < 2 or args.max_batch < 1:
        parser.error('Set one positive partition per rank and a positive batch cap (at least two ranks)')

    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    timeout = timedelta(minutes=30)
    dist.init_process_group('nccl', timeout=timeout)
    control = dist.new_group(backend='gloo', timeout=timeout)
    server = None
    try:
        model = HexGenQwenPipeline(args.model_dir, args.partition, rank, device, args.max_batch, getattr(torch, args.dtype))
        identity = {name: digest(args.model_dir / name)
                    for name in ('config.json', 'download-source.json')}
        identities = [None] * world
        dist.all_gather_object(identities, identity, group=control)
        if any(receipt != identity for receipt in identities):
            raise ValueError('Qwen checkpoint identity differs across pipeline ranks')

        topology = (0, 0, world - 1, [(rank, None, None, None)])
        service = CollocatedService(args, model, None, control, None, None, None, topology)
        service.journal.write('worker_identity_handshake', identities=identities)
        # HexGen's native P2P implementation uses the default NCCL group.
        dist.barrier(device_ids=[local_rank])
        if service.head:
            server = ThreadingHTTPServer((args.bind, args.port), service.handler())
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
        service.loop()
        dist.barrier(group=control)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
