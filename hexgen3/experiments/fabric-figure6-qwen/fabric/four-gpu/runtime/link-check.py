"""Time directed GPU-to-GPU NCCL transfers. Sizes describe one transfer in bytes."""
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from hexgen2.nccl_runtime import runtime_version
from hexgen2.transport import recv_tensor, send_tensor


def main():
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[os.environ.get("OPENR1_DTYPE", "bfloat16")]
    sizes = [int(n) for n in os.environ.get("OPENR1_LINK_BYTES", str(64 << 20)).split(",")]
    if len(sizes) != len(set(sizes)) or any(n < 2 or n % 2 for n in sizes):
        raise ValueError("Specify distinct positive multiples of two bytes")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("Requested BF16 on an incompatible GPU")
    forward_only = os.environ.get("HEXGEN_LINK_FORWARD_ONLY") == "1"
    if forward_only:
        # Keep synchronization and readiness on the CPU when independently
        # measuring a single directed GPU tensor path after a failed mesh probe.
        if int(os.environ["WORLD_SIZE"]) != 2:
            raise ValueError("An isolated directed probe requires exactly two ranks")
        dist.init_process_group("gloo", timeout=timedelta(minutes=2))
        gpu_group = dist.new_group(backend="nccl", timeout=timedelta(minutes=2))
        def synchronize_ranks():
            dist.barrier()
    else:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=5))
        gpu_group = None
        def synchronize_ranks():
            dist.barrier(device_ids=[device.index])
    rank = dist.get_rank()
    results = []
    try:
        for total in sizes:
            payload = torch.empty(total // 2, dtype=dtype, device=device)
            for source in range(dist.get_world_size()):
                for target in range(dist.get_world_size()):
                    if source == target or (forward_only and (source, target) != (0, 1)):
                        continue
                    # A directional sender changes its tag between messages. A stale
                    # buffer from warmup or an earlier peer cannot pass validation.
                    for iterations, tag in ((2, 1), (8, 2)):
                        value = 16 * tag + source
                        payload.fill_(value if rank == source else -1)
                        torch.cuda.synchronize()
                        synchronize_ranks()
                        start = time.monotonic_ns()
                        for _ in range(iterations):
                            if rank == source:
                                send_tensor(payload, target, gpu_group)
                            elif rank == target:
                                recv_tensor(payload, source, gpu_group)
                        torch.cuda.synchronize()
                        elapsed = (time.monotonic_ns() - start) / 1e9
                        if rank == target:
                            if not torch.all(payload == value).item():
                                raise ValueError(f"Corrupt payload {source}->{target} ({total} bytes)")
                            if tag == 2:
                                row = {
                                    "source": source, "target": target, "bytes": total, "iterations": iterations,
                                    "seconds": elapsed, "mean_usec": elapsed * 1e6 / iterations,
                                    "gbits_per_second": total * iterations * 8e-9 / elapsed,
                                    "utc_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
                                    "master_port": int(os.environ["MASTER_PORT"]),
                                    "ib_hca": os.environ.get("NCCL_IB_HCA"),
                                    "ib_gid_index": os.environ.get("NCCL_IB_GID_INDEX"),
                                }
                                results.append(row)
                                checkpoint = os.environ.get("HEXGEN_LINK_PROGRESS")
                                if checkpoint:
                                    with Path(checkpoint).open("a") as progress:
                                        progress.write(json.dumps({"schema_version": 1, "rank": rank, **row}) + "\n")
                                else:
                                    print("link verified " + json.dumps(row), flush=True)
                        synchronize_ranks()
        print(json.dumps({"schema_version": 1, "rank": rank, "gpu": torch.cuda.get_device_name(device),
                          "dtype": str(dtype), "torch": torch.__version__, "cuda": torch.version.cuda,
                          "nccl": runtime_version(), "results": results}), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
