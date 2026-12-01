"""Read the macOS host pressure signal without loading any model or GPU libraries."""

import ctypes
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
