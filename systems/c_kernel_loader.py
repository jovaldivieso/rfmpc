"""On-demand C99 shared-library compiler and process-safe disk cache for hot evaluation kernels."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

CACHE_DIRECTORY = Path(__file__).resolve().parents[1] / ".c_kernel_cache"
COMPILER_EXECUTABLE = os.environ.get("CC", "cc")
_LOADED_LIBRARIES: dict[tuple[str, str], ctypes.CDLL | None] = {}


def load_c_kernel(name: str, source: str) -> ctypes.CDLL | None:
    """Compile (once per source hash) and load a C99 shared library, or return ``None`` if unavailable."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    key = (name, digest)
    if key in _LOADED_LIBRARIES:
        return _LOADED_LIBRARIES[key]

    so_path = CACHE_DIRECTORY / f"{name}_{digest}.so"
    if so_path.exists():
        try:
            lib = ctypes.CDLL(str(so_path))
            _LOADED_LIBRARIES[key] = lib
            return lib
        except OSError:
            pass

    try:
        CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
        lock_path = CACHE_DIRECTORY / f"{name}_{digest}.lock"
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            if so_path.exists():
                lib = ctypes.CDLL(str(so_path))
                _LOADED_LIBRARIES[key] = lib
                return lib

            fd_c, tmp_c = tempfile.mkstemp(prefix=f"{name}_", suffix=".c", dir=CACHE_DIRECTORY)
            fd_so, tmp_so = tempfile.mkstemp(prefix=f"{name}_", suffix=".so", dir=CACHE_DIRECTORY)
            os.close(fd_c)
            os.close(fd_so)
            try:
                Path(tmp_c).write_text(source, encoding="utf-8")
                cmd = [COMPILER_EXECUTABLE, "-O3", "-shared", "-fPIC", tmp_c, "-o", tmp_so]
                if sys.platform != "darwin":
                    cmd.append("-lm")
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    _LOADED_LIBRARIES[key] = None
                    return None
                os.replace(tmp_so, so_path)
            finally:
                for leftover in (tmp_c, tmp_so):
                    if os.path.exists(leftover):
                        try:
                            os.unlink(leftover)
                        except OSError:
                            pass
            lib = ctypes.CDLL(str(so_path))
            _LOADED_LIBRARIES[key] = lib
            return lib
    except OSError:
        _LOADED_LIBRARIES[key] = None
        return None
