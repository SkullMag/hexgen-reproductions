"""Sample per-process and per-device NVML memory bytes during qualification."""
import argparse
import json
import os
from pathlib import Path
import time

import pynvml as nv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('index', type=int)
    p.add_argument('role')
    p.add_argument('attempt')
    args = p.parse_args()
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(args.index)
    uuid = nv.nvmlDeviceGetUUID(handle)
    if isinstance(uuid,bytes):
        uuid = uuid.decode()
    with Path('qualification-nvml-' + args.role + '.jsonl').open('x') as out:
        while not Path('qualification-memory.done').exists():
            utc, mono = time.time_ns(), time.monotonic_ns()
            mem = nv.nvmlDeviceGetMemoryInfo(handle)
            try:
                procs = []
                for proc in nv.nvmlDeviceGetComputeRunningProcesses(handle):
                    used = proc.usedGpuMemory
                    if used is not None and (used < 0 or used > mem.total):
                        used = None
                    try:
                        name = Path(f'/proc/{proc.pid}/comm').read_text().strip()
                        pgid = os.getpgid(proc.pid)
                    except (FileNotFoundError, ProcessLookupError, PermissionError):
                        name, pgid = None, None
                    procs.append({'pid':proc.pid, 'pgid':pgid, 'comm':name, 'used_bytes':used,
                                  'unavailable_reason':None if used is not None else 'NVML process memory unavailable'})
                error = None
            except nv.NVMLError as e:
                procs, error = None, str(e)
            try:
                util = nv.nvmlDeviceGetUtilizationRates(handle).gpu
            except nv.NVMLError:
                util = None
            try:
                power = nv.nvmlDeviceGetPowerUsage(handle) / 1000
            except nv.NVMLError:
                power = None
            try:
                bar = nv.nvmlDeviceGetBAR1MemoryInfo(handle)
                bar1 = {'total_bytes':bar.bar1Total, 'free_bytes':bar.bar1Free, 'used_bytes':bar.bar1Used}
            except nv.NVMLError as exc:
                bar1 = {'total_bytes':None, 'free_bytes':None, 'used_bytes':None, 'unavailable_reason':str(exc)}
            row = {'schema_version':1, 'event':'qualification_device_and_process_memory', 'utc_ns':utc,
                   'monotonic_ns':mono, 'attempt_id':args.attempt, 'role':args.role, 'gpu_uuid':uuid,
                   'total_bytes':mem.total, 'free_bytes':mem.free, 'used_bytes':mem.used, 'bar1':bar1, 'processes':procs,
                   'process_query_error':error, 'utilization_percent':util, 'power_watts':power}
            print(json.dumps(row),file=out,flush=True)
            print(utc)
            print(', '.join(str(v) for v in (uuid,mem.total//2**20,mem.free//2**20,mem.used//2**20,util,power)),flush=True)
            time.sleep(0.25)
    nv.nvmlShutdown()


if __name__ == '__main__':
    main()
