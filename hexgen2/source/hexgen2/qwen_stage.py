"""Qwen1.5-MoE model stages for the HexGen-2 reproduction adapter."""

from collections import defaultdict
import json
import time
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2MoeConfig
from transformers.cache_utils import Cache
from transformers.models.qwen2_moe.modeling_qwen2_moe import (
    Qwen2MoeDecoderLayer, Qwen2MoeRMSNorm, Qwen2MoeRotaryEmbedding, Qwen2MoeSparseMoeBlock,
)

from . import campaign_events
from .comparison_model import NativeStage
from .transport import recv_tensor, send_tensor


class StageCache(Cache):
    """Expose the live prefix of a stage's native (B, S, 2, H, D) KV buffers."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def update(self, keys, values, layer_idx, cache_kwargs=None):
        start = self.state.sequence_len_offset
        stop = start + keys.shape[2]
        if stop > self.state.max_sequence_len:
            raise ValueError('Sequence exceeds allocated KV cache')
        buffer = self.state.key_value_memory_dict.get(layer_idx)
        if buffer is None:
            buffer = keys.new_empty((keys.shape[0], self.state.max_sequence_len,
                                     2, keys.shape[1], keys.shape[3]))
            self.state.key_value_memory_dict[layer_idx] = buffer
        buffer[:, start:stop, 0].copy_(keys.transpose(1, 2))
        buffer[:, start:stop, 1].copy_(values.transpose(1, 2))
        return buffer[:, :stop, 0].transpose(1, 2), buffer[:, :stop, 1].transpose(1, 2)

    def get_seq_length(self, layer_idx=0):
        return self.state.sequence_len_offset


class QwenDecodeMoeBlock(Qwen2MoeSparseMoeBlock):
    """Dispatch only routed experts for single-token CUDA steps."""

    def forward(self, hidden_states):
        if hidden_states.is_cuda and hidden_states.shape[1] == 1:
            return self._decode(hidden_states)
        return super().forward(hidden_states)

    def _decode(self, hidden_states):
        tokens = hidden_states[:, 0]
        router_logits = self.gate(tokens)
        probabilities = F.softmax(router_logits, dim=1, dtype=torch.float)
        weights, selected = probabilities.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights /= weights.sum(dim=-1, keepdim=True)
        weights = weights.to(tokens.dtype)
        output = torch.zeros_like(tokens)

        # The eager one-hot/where loop synchronizes CUDA once per expert. Read
        # the compact routing table once and run only experts with assigned tokens.
        assignments = selected.cpu().tolist()
        if len(assignments) == 1:
            for slot, expert in sorted(enumerate(assignments[0]), key=lambda item: item[1]):
                output.add_(self.experts[expert](tokens) * weights[:, slot:slot + 1])
        else:
            # Preserve the reference's expert order and (top-k slot, token) order.
            by_expert = defaultdict(list)
            for slot in range(self.top_k):
                for row, experts in enumerate(assignments):
                    by_expert[experts[slot]].append((row, slot))
            groups = sorted(by_expert.items())
            indices = torch.tensor(
                [assignment for _, group in groups for assignment in group],
                device=tokens.device, dtype=torch.long,
            )
            start = 0
            for expert, group in groups:
                end = start + len(group)
                rows, slots = indices[start:end].unbind(dim=1)
                contributions = self.experts[expert](tokens.index_select(0, rows))
                output.index_add_(0, rows, contributions * weights[rows, slots, None])
                start = end

        shared = self.shared_expert(tokens) * torch.sigmoid(self.shared_expert_gate(tokens))
        return (output + shared).unsqueeze(1), router_logits


class QwenStage(NativeStage):
    """Load only the owned layers, using Hugging Face Qwen2-MoE compute blocks."""

    def __init__(self, model_dir, start, stop, max_batch=1, *, device='cuda',
                 dtype=torch.bfloat16, fast_moe_decode=True):
        nn.Module.__init__(self)
        self.hf = Qwen2MoeConfig.from_pretrained(model_dir, local_files_only=True)
        if self.hf.model_type != 'qwen2_moe' or self.hf.use_sliding_window:
            raise ValueError('Qwen stages require Qwen2-MoE with full causal attention')
        if not 0 <= start < stop <= self.hf.num_hidden_layers:
            raise ValueError('Invalid Qwen layer partition')
        self.hf._attn_implementation = 'sdpa'
        self.start, self.stop, self.dtype = start, stop, dtype
        self.device = torch.device(device)
        self.audit_directory = self.audit_context = None
        self.audit_sequence = 0
        self.embed_tokens = self.norm = self.lm_head = None
        with torch.device('meta'):
            if start == 0:
                self.embed_tokens = nn.Embedding(self.hf.vocab_size, self.hf.hidden_size,
                                                 padding_idx=self.hf.pad_token_id)
            self.layers = nn.ModuleDict({
                str(i): Qwen2MoeDecoderLayer(self.hf, i) for i in range(start, stop)
            })
            if fast_moe_decode and self.device.type == 'cuda':
                for layer in self.layers.values():
                    if isinstance(layer.mlp, Qwen2MoeSparseMoeBlock):
                        layer.mlp = QwenDecodeMoeBlock(self.hf)
            if stop == self.hf.num_hidden_layers:
                self.norm = Qwen2MoeRMSNorm(self.hf.hidden_size, eps=self.hf.rms_norm_eps)
                self.lm_head = nn.Linear(self.hf.hidden_size, self.hf.vocab_size, bias=False)
        self._load(Path(model_dir))
        self.rotary_emb = Qwen2MoeRotaryEmbedding(config=self.hf, device=self.device)
        self.output_buffer = torch.empty(max_batch * self.hf.max_position_embeddings,
                                         dtype=torch.int64, pin_memory=self.device.type == 'cuda')
        self.source = {
            'system': 'hexgen2',
            'model_adapter': 'Transformers Qwen2-MoE decoder with Torch SDPA',
            'moe_dispatch': 'routed-single-token' if any(
                isinstance(layer.mlp, QwenDecodeMoeBlock) for layer in self.layers.values()
            ) else 'transformers-eager',
            'layers': list(range(start, stop)), 'parameter_dtype': str(dtype),
            'stage_parameter_bytes': sum(p.numel() * p.element_size() for p in self.parameters()),
        }
        self.eval()

    def _load(self, directory):
        index = directory / 'model.safetensors.index.json'
        weight_map = json.loads(index.read_text())['weight_map'] if index.exists() else {}
        files = defaultdict(list)
        for name in self.state_dict():
            checkpoint_key = name if name == 'lm_head.weight' else f'model.{name}'
            if name == 'lm_head.weight' and self.hf.tie_word_embeddings:
                checkpoint_key = 'model.embed_tokens.weight'
            shard = weight_map[checkpoint_key] if weight_map else 'model.safetensors'
            files[shard].append((name, checkpoint_key))
        weights = {}
        for shard, keys in files.items():
            with safe_open(directory / shard, framework='pt', device='cpu') as f:
                for name, key in keys:
                    weights[name] = f.get_tensor(key).to(device=self.device, dtype=self.dtype)
        self.load_state_dict(weights, strict=True, assign=True)

    @torch.inference_mode()
    def forward(self, inputs, state):
        hidden = self.embed_tokens(inputs) if self.embed_tokens is not None else inputs
        offset = state.sequence_len_offset
        length = hidden.shape[1]
        if offset and length != 1:
            raise ValueError('Qwen adapter expects full prefill or single-token decode')
        positions = torch.arange(offset, offset + length, device=hidden.device)
        position_ids = positions.unsqueeze(0)
        rotary = self.rotary_emb(hidden, position_ids)
        cache = StageCache(state)
        for layer in self.layers.values():
            hidden = layer(hidden, position_ids=position_ids, past_key_value=cache,
                           use_cache=True, cache_position=positions, position_embeddings=rotary)[0]
        if self.lm_head is None:
            return hidden
        return self.lm_head(self.norm(hidden[:, -1]))

    def keep_logits(self, logits, state):
        if self.audit_directory is not None:
            torch.save({'context': self.audit_context, 'sequence_offset': state.sequence_len_offset,
                        'logits': logits.float().cpu()},
                       self.audit_directory / f'audit-{self.audit_sequence:06}.pt')
            self.audit_sequence += 1

    @torch.inference_mode()
    def step(self, ids, state, pair, head_rank, tail_rank):
        batch, length = ids.shape
        if self.embed_tokens is not None and self.lm_head is not None:
            logits = self(ids, state)
            self.keep_logits(logits, state)
            return logits.argmax(-1), logits
        if self.embed_tokens is not None:
            hidden = self(ids, state)
            started = time.monotonic_ns()
            send_tensor(hidden.contiguous(), tail_rank, pair)
            campaign_events.transfer('activation_send', 'activation', hidden, head_rank, tail_rank,
                                     started, state.sequence_len_offset)
            token = torch.empty(batch, dtype=torch.long, device=self.device)
            started = time.monotonic_ns()
            recv_tensor(token, tail_rank, pair)
            campaign_events.transfer('token_receive', 'token', token, tail_rank, head_rank,
                                     started, state.sequence_len_offset)
            return token, None

        hidden = torch.empty((batch, length, self.hf.hidden_size),
                             dtype=self.dtype, device=self.device)
        started = time.monotonic_ns()
        recv_tensor(hidden, head_rank, pair)
        campaign_events.transfer('activation_receive', 'activation', hidden, head_rank, tail_rank,
                                 started, state.sequence_len_offset)
        logits = self(hidden, state)
        token = logits.argmax(-1)
        self.keep_logits(logits, state)
        started = time.monotonic_ns()
        send_tensor(token.contiguous(), head_rank, pair)
        campaign_events.transfer('token_send', 'token', token, tail_rank, head_rank,
                                 started, state.sequence_len_offset)
        return token, logits
