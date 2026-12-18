"""Copy independent files, sharing storage extents on APFS when available."""
import ctypes
import errno
import os
import shutil
import sys

_clonefile = ctypes.CDLL(None, use_errno=True).clonefile if sys.platform == "darwin" else None
if _clonefile:
    _clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    _clonefile.restype = ctypes.c_int


def copy_file(source, target):
    if _clonefile:
        if _clonefile(os.fsencode(source), os.fsencode(target), 0) == 0:
            return target
        code = ctypes.get_errno()
        if code not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL, errno.EEXIST):
            raise OSError(code, os.strerror(code), target)
    return shutil.copy2(source, target)


def compact_text(root):
    """Use transparent filesystem compression for large completed journals on macOS."""
    if sys.platform != "darwin":
        return
    import hashlib
    from pathlib import Path
    import subprocess
    import tempfile

    def checksum(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()

    # Keep the staging directory on the same filesystem for atomic replacement.
    with tempfile.TemporaryDirectory(prefix=".compress-", dir=root.parent) as name:
        temp = Path(name) / "compressed"
        for path in sorted(root.rglob("*")):
            if path.suffix not in (".json", ".jsonl", ".log") or not path.is_file() or path.stat().st_size < 131072:
                continue
            subprocess.run(["/usr/bin/ditto", "--hfsCompression", str(path), str(temp)], check=True)
            if checksum(temp) != checksum(path):
                raise ValueError(f"Lossless journal compression verification failed for {path}")
            if temp.stat().st_blocks < path.stat().st_blocks:
                temp.replace(path)
            else:
                temp.unlink()
