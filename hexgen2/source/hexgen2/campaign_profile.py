"""One bounded, opt-in CPU/CUDA capture on a chosen measured batch per rank."""
import json
import os
from pathlib import Path
import threading
import time


class BatchProfile:
    def __init__(self, directory, target, *, device="cuda", max_seconds=3, max_events=512):
        self.directory = Path(directory)
        self.target = target
        self.device = device
        self.max_seconds = max_seconds
        self.max_events = max_events
        self.state = "waiting"
        self.owner = None
        self.observed = 0
        self.profiler = self.marker = None

    def write(self, name, value):
        self.directory.mkdir(exist_ok=True, parents=True)
        path = self.directory / (self.prefix + "-" + name)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def start(self, row):
        self.state = "active"
        self.owner = threading.get_ident()
        self.prefix = f'{row["role"]}-{row.get("rank", "NA")}-{os.getpid()}'
        self.identity = {key: row.get(key) for key in ("schema_version", "run_id", "attempt_id", "role",
                                                        "rank", "replica", "stage", "batch_id", "request_ids")}
        import torch
        self.identity.update(profile_request_id=self.target, device_requested=self.device,
                             pid=os.getpid(), worker_thread=self.owner, max_observed_events=self.max_events,
                             soft_time_limit_s=self.max_seconds, torch_version=str(torch.__version__),
                             cuda_version=torch.version.cuda, clock="local host monotonic_ns")
        self.identity["begin_utc_ns"] = time.time_ns()
        self.identity["begin_monotonic_ns"] = time.monotonic_ns()
        self.write("status.json", {**self.identity, "status": "started"})
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device == "cuda":
            if not torch.cuda.is_available() or torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
                raise RuntimeError("CUDA profiling activity unavailable on this rank")
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self.profiler = torch.profiler.profile(activities=activities, record_shapes=False,
                                               profile_memory=False, with_stack=False)
        self.profiler.start()
        self.label = f'hexgen/{row["role"]}/rank-{row.get("rank")}/{row["batch_id"]}/{self.target}'
        self.marker = torch.profiler.record_function(self.label)
        self.marker.__enter__()
        self.start_ns = time.monotonic_ns()

    def finish(self, reason):
        self.state = "stopping"
        self.marker.__exit__(None, None, None)
        self.marker = None
        self.profiler.stop()
        trace = self.directory / (self.prefix + "-trace.json")
        self.profiler.export_chrome_trace(str(trace))
        self.profiler = None
        # Profiling may fall back to CPU events even when CUDA was requested.
        with trace.open() as stream:
            parsed = json.load(stream)
        events = parsed["traceEvents"]
        device_events = [e for e in events if e.get("ph") == "X" and e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}]
        annotated = [e for e in events if e.get("name") == self.label and e.get("ph") == "X"]
        if not annotated:
            raise RuntimeError("Trace misses the request-linked CPU annotation")
        if self.device == "cuda" and not device_events:
            raise RuntimeError("CUPTI trace has no observed CUDA kernel or GPU copy events")
        self.write("status.json", {**self.identity, "status": "captured", "stop_reason": reason,
                   "events_observed": self.observed, "trace_file": trace.name, "annotation": self.label,
                   "cuda_device_event_count": len(device_events), "cpu_region_duration_us": annotated[0]["dur"],
                   "sum_device_event_duration_us": sum(e.get("dur", 0) for e in device_events),
                   "device_duration_note": "sum across kernel/copy intervals; overlapping streams can overlap in time",
                   "end_utc_ns": time.time_ns(), "end_monotonic_ns": time.monotonic_ns()})
        self.state = "done"

    def event(self, row):
        # Profilers and autograd marker contexts must be closed on the opening thread.
        if self.state == "waiting":
            if row["event"] != "batch_membership" or self.target not in row.get("request_ids", []):
                return
        elif self.state != "active" or threading.get_ident() != self.owner:
            return
        try:
            if self.state == "waiting":
                self.start(row)
                return
            self.observed += 1
            elapsed_s = (time.monotonic_ns() - self.start_ns) * 1e-9
            if row["event"] in ("generation_complete", "prefill_complete", "batch_forward_dispatched"):
                self.finish(row["event"])
            elif self.observed >= self.max_events or elapsed_s >= self.max_seconds:
                self.finish("event_or_elapsed_bound")
        except Exception as error:
            # A failed detailed profile retains a reason. Its matched ordinary replay remains independent.
            self.state = "failed"
            if self.marker is not None:
                try:
                    self.marker.__exit__(None, None, None)
                except Exception:
                    pass
            if self.profiler is not None:
                try:
                    self.profiler.stop()
                except Exception:
                    pass
            self.write("status.json", {**self.identity, "status": "unavailable", "error": str(error),
                                       "end_utc_ns": time.time_ns(), "end_monotonic_ns": time.monotonic_ns()})
