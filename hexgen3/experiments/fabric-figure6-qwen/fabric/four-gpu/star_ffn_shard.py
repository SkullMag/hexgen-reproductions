"""Attempt-local loader for the pinned uneven STAR/B routed-expert split."""
import hashlib
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
import json
import os
from pathlib import Path
import sys

ORIGINAL = "968aa3a1210ec947805db28d7cc439606ee6bfdb22c51c7cb02a89d2d7c89cae"
MODULE = "sglang.srt.layers.moe.fused_moe_triton.layer"
WIDTHS = (896, 512)


def patched(data):
    if hashlib.sha256(data).hexdigest() != ORIGINAL:
        raise ValueError("Unrecognized staged fused MoE source for STAR/B")
    text = data.decode()
    changes = [
        ("import logging\n", "import logging\nfrom star_ffn_shard import bind_shard, verify_weight\n", 1),
        ("self.intermediate_size_per_partition = intermediate_size // self.tp_size",
         "self._star_start, self.intermediate_size_per_partition = bind_shard(self, intermediate_size, hidden_size, quant_config, use_presharded_weights)", 1),
        ("shard_size * tp_rank", "self._star_start", 5),
        ("expert_data=expert_data,\n                tp_rank=tp_rank,\n            )\n            return\n\n    def forward(",
         "expert_data=expert_data,\n                tp_rank=tp_rank,\n            )\n            verify_weight(self, shard_id, expert_id, shard_dim, expert_data, loaded_weight)\n            return\n\n    def forward(", 1),
    ]
    for old, new, count in changes:
        if text.count(old) != count:
            raise ValueError(f"Unexpected pinned source marker {old!r}")
        text = text.replace(old, new)
    return text


def bind_shard(layer, intermediate, hidden, quant_config, presharded):
    role = os.environ.get("HEXGEN_ROLE")
    if (role not in ("ffn-0", "ffn-1") or layer.tp_size != 2 or layer.tp_rank != int(role[-1])
            or layer.ep_size != 1 or (intermediate, hidden, layer.num_experts) != (1408, 2048, 60)
            or quant_config is not None or presharded):
        raise ValueError("Uneven FFN shards require the pinned unquantized two-rank STAR/B model")
    layer._star_loaded = set()
    return sum(WIDTHS[:layer.tp_rank]), WIDTHS[layer.tp_rank]


def verify_weight(layer, projection, expert, dim, target, full):
    import torch
    width = layer.intermediate_size_per_partition
    if (layer.use_triton_kernels or full.dtype not in (torch.bfloat16,torch.float16) or target.dtype != torch.float16
            or full.shape[dim] != sum(WIDTHS) or target.device.type != 'cuda'):
        raise ValueError("Unexpected layout or precision for the native Turing expert matrix")
    expected = full.narrow(dim, layer._star_start, width)
    if projection in ("w1", "w3"):
        first_up = getattr(layer.quant_method, "load_up_proj_weight_first", False)
        second = (projection == "w1") if first_up else (projection == "w3")
        target = target.narrow(dim, width if second else 0, width)
    if expected.shape != target.shape:
        raise ValueError("Uneven expert projection shape differs from checkpoint")
    def edges(v):
        return torch.stack((v[0, 0],v[0,-1],v[-1,0],v[-1,-1],v[v.size(0)//2,v.size(1)//2])).cpu()
    if not torch.equal(edges(target), edges(expected).to(torch.float16)):
        raise ValueError("Uneven expert shard values differ from the source checkpoint interval")
    key = expert, projection
    if key in layer._star_loaded or not 0<=expert<60 or projection not in ("w1","w2","w3"):
        raise ValueError("Unexpected or repeated routed expert matrix")
    layer._star_loaded.add(key)
    if len(layer._star_loaded) == 180:
        print("STAR_B_ROUTED_EXPERT_SHARD "+json.dumps(dict(schema_version=1,role=os.environ["HEXGEN_ROLE"],
              layer=layer.layer_id,tp_rank=layer.tp_rank,channel_start=layer._star_start,channel_stop=layer._star_start+width,
              expert_count=60,verified_matrices=180,checked_values_per_matrix=5,dtype="float16",device="cuda")),flush=True)


class Loader(SourceFileLoader):
    def get_code(self, fullname):
        data = Path(self.path).read_bytes()
        code = patched(data)
        print("STAR_B_SHARD_SOURCE "+json.dumps({"original_sha256":ORIGINAL,"patched_sha256":hashlib.sha256(code.encode()).hexdigest(),
                                                  "hook_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}),flush=True)
        return compile(code,self.path,"exec")


class Finder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODULE:
            return None
        spec=PathFinder.find_spec(fullname,path)
        if not spec or not spec.origin:
            raise ImportError(MODULE)
        spec.loader=Loader(fullname,spec.origin)
        return spec


def install():
    if os.environ.get("HEXGEN_ROLE") in ("ffn-0","ffn-1"):
        sys.meta_path.insert(0,Finder())
