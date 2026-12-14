"""Read the macOS host pressure signal without loading any model or GPU libraries."""

import ctypes
import subprocess
import sys

_PRESSURE = b"kern.memorystatus_vm_pressure_level"


def pressure_reason():
    if sys.platform != "darwin":
        return None
    level = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(level))
    if ctypes.CDLL(None).sysctlbyname(_PRESSURE, ctypes.byref(level), ctypes.byref(size), None, 0):
        return "Unable to read host memory pressure"
    if level.value != 1:
        return "Host memory pressure: " + {2: "warning", 4: "critical"}.get(level.value, "unknown")
    return None


def require_headroom():
    reason = pressure_reason()
    if reason:
        raise SystemExit(reason)


# Includes the browser helpers, inference, decoder and encoder in this job.
FOOTPRINT_LIMIT = 7 * 1024**3


def footprint(root):
    children = {}
    for line in subprocess.check_output(["ps", "-axo", "pid=,ppid="], text=True).splitlines():
        pid, parent = map(int, line.split())
        children.setdefault(parent, []).append(pid)
    todo, total = [root], 0
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    while todo:
        pid = todo.pop()
        todo.extend(children.get(pid, []))
        # Darwin rusage_info_v0 has a 16-byte UUID followed by 10 uint64s.
        usage = (ctypes.c_uint64 * 12)()
        if libproc.proc_pid_rusage(pid, 0, ctypes.byref(usage)) == 0:
            total += usage[9]
    return total
