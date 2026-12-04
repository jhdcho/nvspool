"""Process memory measured from outside MLX (honesty rule 3).

`proc_pid_rusage(RUSAGE_INFO_V4)` gives the kernel's own `phys_footprint`, its
lifetime peak, and bytes the process actually read from disk. It works for any
pid owned by this user, so a sampler can watch another process too.
"""

import ctypes
import os
import threading
import time

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
RUSAGE_INFO_V4 = 4


class _RusageV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]


# u64 field index after ri_uuid (sys/resource.h, rusage_info_v4)
_PHYS_FOOTPRINT = 7
_DISKIO_READ = 16
_LIFETIME_MAX_FOOTPRINT = 28


def host_ram_gb():
    """Total physical host RAM in GiB (e.g. 16.0, 24.0, 36.0), or None if unavailable."""
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (2**30)
    except (AttributeError, OSError, ValueError):
        return None


def rusage(pid=None):
    info = _RusageV4()
    rc = _libc.proc_pid_rusage(int(pid or os.getpid()), RUSAGE_INFO_V4, ctypes.byref(info))
    if rc != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    get = lambda i: int(getattr(info, f"f{i}"))
    return {
        "phys_footprint": get(_PHYS_FOOTPRINT),
        "peak_phys_footprint": get(_LIFETIME_MAX_FOOTPRINT),
        "disk_bytes_read": get(_DISKIO_READ),
    }


class Sampler:
    """Samples phys_footprint every `interval` seconds on a thread; keeps the max."""

    def __init__(self, pid=None, interval=0.05):
        self.pid = pid or os.getpid()
        self.interval = interval
        self.peak = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rusage(self.pid)["phys_footprint"])
            self.samples += 1
            time.sleep(self.interval)

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, rusage(self.pid)["phys_footprint"])
