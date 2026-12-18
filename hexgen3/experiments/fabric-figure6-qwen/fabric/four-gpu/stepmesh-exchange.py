"""Verify an FP16 activation round trip with HexGen-3's actual AFD communicator."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import torch
from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
from sglang.srt.layers.afd import StepMeshTensorCommunicator, get_tensor_communicator
from sglang.srt.managers.schedule_batch import global_server_args_dict


def main():
    role, output = sys.argv[1:]
    if role not in ("attn", "ffn") or os.environ["DMLC_ENABLE_RDMA"] != "ibverbs":
        raise ValueError("Use the actual attn and ffn-0 GPU roles and ibverbs")
    torch.cuda.set_device(0)
    # Each endpoint represents its TP0 model rank. The two TP0s connect via
    # the unmodified AFD worker/server; no collective supplies their payload.
    with tempfile.TemporaryDirectory() as tmp:
        init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                     distributed_init_method=f"file://{tmp}/rendezvous")
        initialize_model_parallel()
        global_server_args_dict["afd_perspective"] = role
        channel = get_tensor_communicator()
        if not isinstance(channel, StepMeshTensorCommunicator):
            raise ValueError("The AFD runtime selected a different transport")
        with Path(output).open("x", buffering=1) as out:
            for sequence, tokens in enumerate((1, 2, 8, 1, 2, 8)):
                # Repeated shapes exercise registered buffer reuse with fresh content.
                # Derive values on each GPU; no expected output crosses a side channel.
                x = ((torch.arange(tokens * 2048, device="cuda") + sequence) % 31).reshape(tokens, 2048).half()
                torch.cuda.synchronize()
                started = time.monotonic_ns()
                if role == "attn":
                    channel.send_tensor(x)
                    result = channel.recv_tensor()
                    expected = x + 1
                else:
                    result = channel.recv_tensor()
                    expected = x
                    channel.send_tensor(result + 1)
                torch.cuda.synchronize()
                ended = time.monotonic_ns()
                passed = result.is_cuda and result.dtype == torch.float16 and torch.equal(result, expected)
                row = {"schema_version": 1, "run_id": os.environ["HEXGEN_RUN_ID"],
                       "attempt_id": os.environ["HEXGEN_ATTEMPT_ID"], "role": role, "utc_ns": time.time_ns(),
                       "monotonic_ns": ended, "event": "stepmesh_exchange", "transfer_id": f"roundtrip-{sequence}",
                       "message_bytes_each_direction": x.nbytes, "dtype": str(result.dtype),
                       "local_duration_ns": ended - started, "passed": passed,
                       "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability())}
                out.write(json.dumps(row) + "\n")
                if not passed:
                    raise ValueError(f"FP16 payload validation failed in {role}/{sequence}")
        # Keep the FFN endpoint alive through the final attention-side validation.
        if role == "ffn":
            time.sleep(2)


if __name__ == "__main__":
    main()
