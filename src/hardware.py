"""Detect the hardware the FER pipeline runs on and measure RAM/VRAM/latency.

Only the standard library is used (ctypes, winreg, subprocess) so no extra dependency is
needed. ``psutil`` is used when it happens to be installed. On Windows the per-process VRAM
comes from the "GPU Process Memory" performance counters, which work for every GPU vendor.

The pipeline (OpenCV on NumPy arrays + scikit-learn SVC) executes on the CPU, so the
compute device reported is always the CPU; detected GPUs are listed for reference and
their VRAM usage by this process is measured, which is expected to stay near 0 MB.

Run ``python -m src.hardware`` to print the report.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import threading
from functools import lru_cache
from time import perf_counter

logger = logging.getLogger(__name__)
MIB = 1024 * 1024
IS_WINDOWS = sys.platform == "win32"
COMPUTE_NOTE = "OpenCV (mảng NumPy) và scikit-learn SVM chạy trên CPU; pipeline không dùng GPU."


def _mb(value: float | int | None) -> float | None:
    return None if value is None else round(value / MIB, 2)


# ---------------------------------------------------------------- CPU / OS


@lru_cache(maxsize=1)
def cpu_name() -> str:
    try:
        if IS_WINDOWS:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as stream:
                for line in stream:
                    if line.lower().startswith(("model name", "hardware", "processor\t: ")):
                        name = line.split(":", 1)[1].strip()
                        if name and not name.isdigit():
                            return name
        if sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout.strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        logger.debug("CPU name lookup failed", exc_info=True)
    return platform.processor() or platform.machine() or "Không xác định"


def physical_cores() -> int | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return psutil.cpu_count(logical=False)
    except ImportError:
        pass
    if IS_WINDOWS:
        try:
            return _windows_physical_cores()
        except OSError:
            return None
    return None


def _windows_physical_cores() -> int:
    # GetLogicalProcessorInformationEx(RelationProcessorCore=0) returns one record per core.
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    length = ctypes.c_ulong(0)
    kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(length))
    buffer = ctypes.create_string_buffer(length.value)
    if not kernel32.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(length)):
        raise ctypes.WinError(ctypes.get_last_error())
    count, offset = 0, 0
    while offset < length.value:
        size = int.from_bytes(buffer.raw[offset + 4: offset + 8], "little")
        if size <= 0:
            break
        count += 1
        offset += size
    return count


# ---------------------------------------------------------------- RAM


if IS_WINDOWS:
    from ctypes import wintypes

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD,
    ]


def system_memory() -> dict:
    """Total/available physical RAM of the machine, in bytes."""
    try:
        if IS_WINDOWS:
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if _kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return {"total": status.ullTotalPhys, "available": status.ullAvailPhys}
        elif sys.platform.startswith("linux"):
            values = {}
            with open("/proc/meminfo", encoding="utf-8") as stream:
                for line in stream:
                    name, value = line.split(":", 1)
                    values[name] = int(value.split()[0]) * 1024
            return {"total": values["MemTotal"], "available": values.get("MemAvailable")}
        else:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            return {"total": total, "available": None}
    except (OSError, ValueError, KeyError, AttributeError):
        logger.debug("System memory lookup failed", exc_info=True)
    return {"total": None, "available": None}


def process_memory() -> dict:
    """RAM of this process: resident (working set), lifetime peak and private bytes."""
    if IS_WINDOWS:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if _kernel32.K32GetProcessMemoryInfo(
            _kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return {"rss": counters.WorkingSetSize, "peak": counters.PeakWorkingSetSize,
                    "private": counters.PrivateUsage}
    try:
        import psutil  # type: ignore[import-not-found]

        info = psutil.Process().memory_info()
        return {"rss": info.rss, "peak": getattr(info, "peak_wset", None),
                "private": getattr(info, "private", None)}
    except ImportError:
        pass
    result = {"rss": None, "peak": None, "private": None}
    try:
        with open("/proc/self/status", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    key = "rss" if line.startswith("VmRSS") else "peak"
                    result[key] = int(line.split()[1]) * 1024
    except OSError:
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result["peak"] = peak if sys.platform == "darwin" else peak * 1024
        except (ImportError, OSError):
            pass
    return result


# ---------------------------------------------------------------- GPU list


def _run(command: list[str], timeout: float = 10) -> str | None:
    if not shutil.which(command[0]):
        return None
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                              check=True, creationflags=flags)
        return done.stdout
    except (OSError, subprocess.SubprocessError):
        logger.debug("Command failed: %s", command[0], exc_info=True)
        return None


def _windows_registry_gpus() -> list[dict]:
    import winreg

    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    gpus = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
        index = 0
        while True:
            try:
                sub = winreg.EnumKey(root, index)
            except OSError:
                break
            index += 1
            if not sub.isdigit():
                continue
            try:
                with winreg.OpenKey(root, sub) as key:
                    values = {}
                    for name in ("DriverDesc", "MatchingDeviceId", "DriverVersion",
                                 "HardwareInformation.qwMemorySize",
                                 "HardwareInformation.MemorySize"):
                        try:
                            values[name] = winreg.QueryValueEx(key, name)[0]
                        except OSError:
                            pass
            except OSError:
                continue
            if not values.get("DriverDesc"):
                continue
            memory = values.get("HardwareInformation.qwMemorySize")
            if memory is None:
                raw = values.get("HardwareInformation.MemorySize")
                memory = int.from_bytes(raw[:8], "little") if isinstance(raw, bytes) else raw
            gpus.append({"name": str(values["DriverDesc"]).strip(),
                         "device_id": str(values.get("MatchingDeviceId", "")).lower(),
                         "driver": values.get("DriverVersion"),
                         "vram_total": int(memory) if memory else None})
    return gpus


def _windows_active_gpus() -> list[dict] | None:
    script = ("Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID,"
              "Status,DriverVersion,AdapterRAM | ConvertTo-Json -Compress")
    output = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], 15)
    if not output or not output.strip():
        return None
    try:
        data = json.loads(output)
    except ValueError:
        return None
    return data if isinstance(data, list) else [data]


def _nvidia_smi() -> list[dict]:
    output = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                   "--format=csv,noheader,nounits"])
    gpus = []
    for line in (output or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 4:
            try:
                gpus.append({"name": parts[0], "vram_total": int(float(parts[1])) * MIB,
                             "vram_used": int(float(parts[2])) * MIB, "driver": parts[3]})
            except ValueError:
                continue
    return gpus


@lru_cache(maxsize=1)
def gpu_devices() -> tuple[dict, ...]:
    """GPUs installed in the machine with name, total VRAM and whether Windows reports them active."""
    gpus: list[dict] = []
    if IS_WINDOWS:
        try:
            gpus = _windows_registry_gpus()
        except OSError:
            logger.debug("GPU registry lookup failed", exc_info=True)
        active = _windows_active_gpus()
        if active is not None:
            for entry in active:
                pnp = str(entry.get("PNPDeviceID") or "").lower()
                name = str(entry.get("Name") or "").strip()
                match = next((g for g in gpus if g["device_id"] and pnp.startswith(g["device_id"])),
                             None) or next((g for g in gpus if g["name"] == name), None)
                if match is None:
                    ram = entry.get("AdapterRAM")
                    match = {"name": name, "device_id": pnp, "driver": entry.get("DriverVersion"),
                             "vram_total": int(ram) if ram else None}
                    gpus.append(match)
                match["active"] = str(entry.get("Status", "OK")).upper() == "OK"
            for gpu in gpus:
                gpu.setdefault("active", False)
    for nvidia in _nvidia_smi():
        match = next((g for g in gpus if g["name"] == nvidia["name"]), None)
        if match is None:
            gpus.append({**nvidia, "active": True})
        else:
            match.update(active=True, vram_used=nvidia["vram_used"],
                         vram_total=match.get("vram_total") or nvidia["vram_total"])
    return tuple({"name": g["name"], "driver": g.get("driver"), "active": g.get("active"),
                  "vram_total_mb": _mb(g.get("vram_total")),
                  "vram_used_mb": _mb(g.get("vram_used"))} for g in gpus)


# ---------------------------------------------------------------- VRAM per process


class _WindowsGpuProcessMemory:
    """Reads ``\\GPU Process Memory(pid_<pid>_*)`` counters (bytes) through PDH."""

    PDH_FMT_LARGE = 0x00000400
    PDH_MORE_DATA = 0x800007D2

    def __init__(self):
        from ctypes import wintypes

        class Value(ctypes.Structure):
            class _U(ctypes.Union):
                _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double),
                            ("largeValue", ctypes.c_longlong)]
            _fields_ = [("CStatus", wintypes.DWORD), ("u", _U)]

        class Item(ctypes.Structure):
            _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", Value)]

        self.Item = Item
        self.pdh = ctypes.WinDLL("pdh")
        self.query = wintypes.HANDLE()
        self.lock = threading.Lock()
        self.prefix = f"pid_{os.getpid()}_"
        if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)):
            raise OSError("PdhOpenQuery failed")
        self.counters = {}
        for key, name in (("dedicated", "Dedicated Usage"), ("shared", "Shared Usage")):
            counter = wintypes.HANDLE()
            path = f"\\GPU Process Memory(*)\\{name}"
            if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(counter)):
                raise OSError("GPU Process Memory counters are unavailable")
            self.counters[key] = counter

    def _sum(self, counter) -> int:
        size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
        status = self.pdh.PdhGetFormattedCounterArrayW(
            counter, self.PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None)
        if status & 0xFFFFFFFF != self.PDH_MORE_DATA:
            return 0
        buffer = ctypes.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(
                counter, self.PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buffer):
            return 0
        items = ctypes.cast(buffer, ctypes.POINTER(self.Item))
        return sum(items[i].FmtValue.u.largeValue for i in range(count.value)
                   if items[i].szName and items[i].szName.startswith(self.prefix))

    def read(self) -> dict:
        with self.lock:
            if self.pdh.PdhCollectQueryData(self.query):
                raise OSError("PdhCollectQueryData failed")
            return {key: self._sum(counter) for key, counter in self.counters.items()}


_vram_reader = None
_vram_reader_failed = False
_vram_lock = threading.Lock()


def process_vram() -> dict:
    """VRAM used by this process in bytes: dedicated (on the GPU) and shared (system RAM)."""
    global _vram_reader, _vram_reader_failed
    if not IS_WINDOWS:
        return {"dedicated": None, "shared": None, "supported": False}
    with _vram_lock:
        if _vram_reader is None and not _vram_reader_failed:
            try:
                _vram_reader = _WindowsGpuProcessMemory()
            except OSError:
                logger.debug("GPU process memory counters unavailable", exc_info=True)
                _vram_reader_failed = True
    if _vram_reader is None:
        return {"dedicated": None, "shared": None, "supported": False}
    try:
        return {**_vram_reader.read(), "supported": True}
    except OSError:
        return {"dedicated": None, "shared": None, "supported": False}


# ---------------------------------------------------------------- reports


def compute_device() -> str:
    return f"CPU · {cpu_name()}"


def library_versions() -> dict:
    versions = {"python": platform.python_version()}
    for module in ("numpy", "cv2", "sklearn", "fastapi"):
        try:
            versions[module] = __import__(module).__version__
        except (ImportError, AttributeError):
            versions[module] = None
    try:
        import cv2

        versions["opencv_threads"] = cv2.getNumThreads()
    except ImportError:
        pass
    return versions


def usage_snapshot() -> dict:
    process = process_memory()
    system = system_memory()
    vram = process_vram()
    used = None
    if system["total"] is not None and system["available"] is not None:
        used = system["total"] - system["available"]
    return {
        "ram_process_mb": _mb(process["rss"]), "ram_peak_mb": _mb(process["peak"]),
        "ram_private_mb": _mb(process["private"]),
        "ram_system_used_mb": _mb(used), "ram_system_total_mb": _mb(system["total"]),
        "vram_process_mb": _mb(vram["dedicated"]), "vram_shared_mb": _mb(vram["shared"]),
        "vram_supported": vram["supported"],
    }


def hardware_report() -> dict:
    return {
        "compute_device": compute_device(),
        "compute_note": COMPUTE_NOTE,
        "cpu": {"name": cpu_name(), "physical_cores": physical_cores(),
                "logical_cores": os.cpu_count()},
        "gpus": list(gpu_devices()),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "libraries": library_versions(),
        "pid": os.getpid(),
        "usage": usage_snapshot(),
    }


class ResourceMeter:
    """Measure wall time, RAM and VRAM around one block of work.

    Memory counters are read before starting and after stopping the clock, so their cost
    is not included in ``server_ms``.
    """

    def __enter__(self) -> "ResourceMeter":
        self.before = process_memory()
        self.start = perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed_ms = (perf_counter() - self.start) * 1000
        self.after = process_memory()

    def result(self) -> dict:
        vram = process_vram()
        before, after = self.before["rss"], self.after["rss"]
        return {
            "compute_device": compute_device(),
            "server_ms": round(self.elapsed_ms, 3),
            "ram_process_mb": _mb(after),
            "ram_delta_mb": _mb(after - before) if before is not None and after is not None else None,
            "ram_peak_mb": _mb(self.after["peak"]),
            "vram_process_mb": _mb(vram["dedicated"]),
            "vram_shared_mb": _mb(vram["shared"]),
        }


def log_hardware() -> None:
    """Print the device line at server startup without blocking it on GPU discovery."""
    def worker():
        try:
            report = hardware_report()
        except Exception:  # noqa: BLE001 - diagnostics must never stop the server
            logger.warning("Hardware detection failed", exc_info=True)
            return
        gpus = ", ".join(
            f"{g['name']}{'' if g['active'] else ' (không hoạt động)'}" for g in report["gpus"]
        ) or "không phát hiện"
        usage = report["usage"]
        print(f"[FER] Thiết bị xử lý: {report['compute_device']} | GPU: {gpus} | "
              f"RAM tiến trình: {usage['ram_process_mb']} MB | "
              f"VRAM tiến trình: {usage['vram_process_mb']} MB", flush=True)

    threading.Thread(target=worker, name="fer-hardware", daemon=True).start()


def format_report(report: dict) -> str:
    usage = report["usage"]
    lines = [
        f"Thiết bị xử lý : {report['compute_device']}",
        f"Ghi chú        : {report['compute_note']}",
        f"CPU            : {report['cpu']['name']} · {report['cpu']['physical_cores']} nhân / "
        f"{report['cpu']['logical_cores']} luồng",
    ]
    for gpu in report["gpus"] or [{"name": "không phát hiện", "active": None,
                                   "vram_total_mb": None, "driver": None}]:
        state = {True: "đang hoạt động", False: "không hoạt động", None: "—"}[gpu["active"]]
        lines.append(f"GPU            : {gpu['name']} · VRAM {gpu['vram_total_mb']} MB · {state}")
    lines += [
        f"Hệ điều hành   : {report['os']}",
        f"RAM hệ thống   : {usage['ram_system_used_mb']} / {usage['ram_system_total_mb']} MB",
        f"RAM tiến trình : {usage['ram_process_mb']} MB (đỉnh {usage['ram_peak_mb']} MB)",
        f"VRAM tiến trình: {usage['vram_process_mb']} MB riêng, {usage['vram_shared_mb']} MB chia sẻ",
        "Thư viện       : " + ", ".join(f"{k} {v}" for k, v in report["libraries"].items()),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    if "--json" in sys.argv:
        print(json.dumps(hardware_report(), ensure_ascii=False, indent=2))
    else:
        print(format_report(hardware_report()))
