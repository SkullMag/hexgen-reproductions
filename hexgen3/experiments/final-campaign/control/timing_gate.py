"""Serialize GPU traffic and admit a ready first-pair operation before queued sweep work."""
from contextlib import contextmanager
import fcntl


@contextmanager
def timing_slot(path, *, priority=False):
    # Kernel-held locks clear on process exit. The original exclusive gate is shared
    # with older launchers already waiting when this scheduling policy was added.
    with path.open("a+") as active, path.with_name(path.name + ".first-pair").open("a+") as first:
        if priority:
            fcntl.flock(first, fcntl.LOCK_EX)
            fcntl.flock(active, fcntl.LOCK_EX)
        else:
            while True:
                fcntl.flock(first, fcntl.LOCK_SH)
                fcntl.flock(first, fcntl.LOCK_UN)
                fcntl.flock(active, fcntl.LOCK_EX)
                try:
                    fcntl.flock(first, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    fcntl.flock(active, fcntl.LOCK_UN)
                    continue
                fcntl.flock(first, fcntl.LOCK_UN)
                break
        yield
