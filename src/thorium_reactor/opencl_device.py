"""OpenCL devices for the per-trajectory kernels.

OpenCL is the one interface that Intel's and NVIDIA's own drivers both provide
without a compiler or a framework build to match: the kernels are compiled for
whatever card is present when they are first used.
"""

from __future__ import annotations

import importlib
import os
import re
import warnings
from collections import deque
from collections.abc import Callable, Mapping
from importlib import resources
from typing import Any

import numpy as np

from thorium_reactor.accelerators import BackendUnavailable

OPENCL_BACKEND = "opencl"
#: Target length of one dispatch. Drivers reset a card whose job runs too long
#: (two seconds on Windows, five with Intel's Linux driver), and nothing else can
#: use the card while a job runs.
DISPATCH_SECONDS = 0.15
#: Dispatches queued ahead, so that the card never waits for the host.
_QUEUE_DEPTH = 3
#: Set to "cpu" to run the kernels on an OpenCL CPU driver such as PoCL, which is
#: how CI tests them.
DEVICE_TYPE_VARIABLE = "THORIUM_OPENCL_DEVICE_TYPE"
#: Intel's option for 256 registers per hardware thread instead of 128, at half the
#: threads. Other compilers refuse options they do not know.
_LARGE_REGISTERS = "-cl-intel-256-GRF-per-thread"
_VISIBILITY = {"intel": "ZE_AFFINITY_MASK", "nvidia": "CUDA_VISIBLE_DEVICES"}


def _visible(vendor: str, devices: list[Any]) -> list[Any]:
    """The cards that the variable operators use to keep jobs off a card leaves.

    Intel's and NVIDIA's drivers apply it to OpenCL themselves, as tried on
    Windows, and number what is left from zero. Nothing promises that they always
    do, and a job that lands on a card someone else holds is worse than one that
    refuses to start: more cards than the variable names mean it was ignored.
    """
    variable = _VISIBILITY.get(vendor)
    mask = os.environ.get(variable, "") if variable else ""
    entries = [entry.strip() for entry in mask.split(",") if entry.strip()]
    if not entries or len(devices) <= len(entries):
        return devices
    if not all(re.fullmatch(r"\d+(\.0)?", entry) for entry in entries):
        raise BackendUnavailable(f"{variable}={mask!r} is not a list of device numbers, so OpenCL cannot apply it.")
    chosen = [int(entry.split(".")[0]) for entry in entries]
    return [devices[number] for number in chosen if number < len(devices)]


def _bus_address(device: Any) -> tuple[int, ...]:
    try:
        info = device.pci_bus_info_khr
    except (AttributeError, importlib.import_module("pyopencl").Error):
        return ()  # Not every driver tells.
    return (info.pci_domain, info.pci_bus, info.pci_device, info.pci_function)


def list_opencl_gpus() -> list[Any]:
    """Visible GPUs, best first: with float64, then by memory, then by bus address."""
    try:
        cl = importlib.import_module("pyopencl")
    except ImportError as exc:
        raise BackendUnavailable(f"pyopencl is not installed ({exc}).") from exc
    try:
        platforms = cl.get_platforms()
    except cl.Error as exc:
        raise BackendUnavailable(f"No OpenCL driver is installed ({exc}).") from exc
    on_cpu = os.environ.get(DEVICE_TYPE_VARIABLE, "").strip().lower() == "cpu"
    found = []
    for platform in platforms:
        try:
            devices = platform.get_devices(device_type=cl.device_type.CPU if on_cpu else cl.device_type.GPU)
        except cl.Error:
            continue
        devices = sorted(devices, key=_bus_address)
        vendor = next((name for name in _VISIBILITY if name in platform.vendor.lower()), "")
        found.extend(_visible(vendor, devices))
    return sorted(found, key=lambda device: (not device.double_fp_config, -device.global_mem_size))


class _Kernels:
    def __init__(self, program: Any) -> None:
        self._program = program

    def __getattr__(self, name: str) -> Any:
        # Only called for a name that is not an attribute yet.
        kernel = getattr(self._program, name)
        setattr(self, name, kernel)
        return kernel


class OpenCLDevice:
    """One GPU: its context, its queue, and programs compiled for it."""

    name = OPENCL_BACKEND

    def __init__(self, *, index: int = 0, dtype: str = "float32") -> None:
        gpus = list_opencl_gpus()
        if not 0 <= index < len(gpus):
            raise BackendUnavailable(f"OpenCL GPU {index} does not exist; {len(gpus)} visible.")
        if dtype not in ("float32", "float64"):
            raise BackendUnavailable(f"The OpenCL kernels compute in float32 or float64, not {dtype}.")
        self.cl = importlib.import_module("pyopencl")
        # Intel's compiler reports how many registers each kernel took, which pyopencl
        # would show the user as a warning. A kernel that does not compile still raises.
        warnings.filterwarnings("ignore", category=self.cl.CompilerWarning)
        self.device = gpus[index]
        self.device_index = index
        self.device_label = self.device.name.strip()
        self.has_float64 = bool(self.device.double_fp_config)
        self.dtype_name = dtype
        if dtype == "float64" and not self.has_float64:
            raise BackendUnavailable(f"{self.device_label} has no float64 support. Use --dtype float32.")
        self.real = np.dtype(dtype)
        self.wide = np.dtype(np.float64 if self.has_float64 else np.float32)
        self.context = self.cl.Context([self.device])
        self.queue = self.cl.CommandQueue(self.context, properties=self.cl.command_queue_properties.PROFILING_ENABLE)
        #: For copies that go on while kernels run in the other queue.
        self.copy_queue = self.cl.CommandQueue(self.context)
        self._programs: dict[str, Any] = {}
        self._kernels: dict[Any, _Kernels] = {}
        self._allocated = 0
        self._peak_allocated = 0
        #: Reads that made the host wait for the device.
        self.host_transfers = 0

    def matching_device_indices(self) -> list[int]:
        """Visible GPUs of the same model as this one, itself included."""
        return [index for index, device in enumerate(list_opencl_gpus()) if device.name.strip() == self.device_label]

    def device_total_memory_bytes(self) -> int:
        return int(self.device.global_mem_size)

    def memory_allocated_bytes(self) -> int:
        return self._allocated

    def max_memory_allocated_bytes(self) -> int:
        return self._peak_allocated

    def reset_peak_memory_stats(self) -> None:
        self._peak_allocated = self._allocated

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "device": self.device_label,
            "dtype": self.dtype_name,
            "platform": self.device.platform.name,
            "driver_version": self.device.driver_version,
        }

    def literal(self, value: float, *, wide: bool = False) -> str:
        """A C literal that rounds to ``value`` in the kernel's type."""
        text = repr(float(value))
        return text if (self.wide if wide else self.real) == np.float64 else f"{text}f"

    def program(self, name: str, defines: Mapping[str, str], *, many_registers: bool = False) -> Any:
        """Compile ``kernels/<name>`` with ``defines``, once per distinct set.

        ``many_registers`` is for kernels whose values do not fit in the registers
        a thread normally has, where the device's compiler can grant more.
        """
        text = resources.files("thorium_reactor").joinpath("kernels", name).read_text(encoding="utf-8")
        types = {
            "REAL": "double" if self.real == np.float64 else "float",
            "R(x)": "x" if self.real == np.float64 else "x##f",
            "WIDE": "double" if self.has_float64 else "float",
            "W(x)": "x" if self.has_float64 else "x##f",
        }
        header = ["#pragma OPENCL EXTENSION cl_khr_fp64 : enable"] if self.has_float64 else []
        header += [f"#define {key} {value}" for key, value in {**types, **defines}.items()]
        source = "\n".join([*header, "#line 1", text])
        if source not in self._programs:
            self._programs[source] = self._build(source, many_registers=many_registers)
        return self._programs[source]

    def _build(self, source: str, *, many_registers: bool) -> Any:
        options = ["-cl-std=CL1.2"]
        if many_registers and "intel" in self.device.platform.vendor.lower():
            try:
                return self.cl.Program(self.context, source).build(options=[*options, _LARGE_REGISTERS])
            except (self.cl.Error, KeyError):
                # The device does not know the option; pyopencl's cache turns what some
                # drivers then report into a KeyError. A fault in the kernel itself
                # comes up again below, with the compiler's message.
                pass
        return self.cl.Program(self.context, source).build(options=options)

    def kernels(self, name: str, defines: Mapping[str, str], *, many_registers: bool = False) -> Any:
        """The kernels of :meth:`program` as attributes, each looked up only once.

        A lookup takes about a millisecond. Only one thread at a time may call them,
        as a kernel keeps the arguments it was last given.
        """
        program = self.program(name, defines, many_registers=many_registers)
        if program not in self._kernels:
            self._kernels[program] = _Kernels(program)
        return self._kernels[program]

    def buffer(self, shape: int | tuple[int, ...], dtype: np.dtype | type | None = None) -> Any:
        size = int(np.prod(shape)) * np.dtype(dtype or self.real).itemsize
        buffer = self.cl.Buffer(self.context, self.cl.mem_flags.READ_WRITE, size=size)
        self._allocated += size
        self._peak_allocated = max(self._peak_allocated, self._allocated)
        return buffer

    def release(self, *buffers: Any) -> None:
        for buffer in buffers:
            self._allocated -= buffer.size
            buffer.release()

    def constant(self, values: np.ndarray) -> Any:
        flags = self.cl.mem_flags.READ_ONLY | self.cl.mem_flags.COPY_HOST_PTR
        return self.cl.Buffer(self.context, flags, hostbuf=np.ascontiguousarray(values))

    def read(self, buffer: Any, shape: int | tuple[int, ...], dtype: Any = None, *, offset: int = 0) -> np.ndarray:
        """Copy to the host, starting ``offset`` elements into the buffer."""
        self.host_transfers += 1
        host = np.empty(shape, dtype=dtype or self.real)
        self.cl.enqueue_copy(self.queue, host, buffer, src_offset=offset * host.itemsize)
        return host

    def throttled(self) -> DispatchThrottle:
        return DispatchThrottle(self, DISPATCH_SECONDS)


class DispatchThrottle:
    """Sizes dispatches to a time budget and keeps only a few of them queued."""

    def __init__(self, device: OpenCLDevice, seconds: float) -> None:
        self._device = device
        self._seconds = seconds
        self._pending: deque[tuple[Any, float]] = deque()
        self._units_per_second = 0.0
        self._largest = 0.0

    def budget(self, *, smallest: float) -> float:
        """Units of work the next dispatch may hold: ``smallest`` until a rate is known.

        It at most doubles from one dispatch to the next. A rate measured on
        cheap work must not turn into a job long enough for the driver to reset
        the card.
        """
        if not self._units_per_second and self._pending:
            self._collect()
        if not self._units_per_second:
            return smallest
        return min(self._units_per_second * self._seconds, 2.0 * self._largest)

    def launch(self, enqueue: Callable[[], Any], *, units: float) -> None:
        self._largest = max(self._largest, units)
        self._pending.append((enqueue(), units))
        self._device.queue.flush()
        while len(self._pending) >= _QUEUE_DEPTH:
            self._collect()

    def _collect(self) -> None:
        event, units = self._pending.popleft()
        event.wait()
        seconds = max((event.profile.end - event.profile.start) * 1.0e-9, 1.0e-7)
        self._units_per_second = units / seconds

    def finish(self) -> None:
        while self._pending:
            self._collect()
