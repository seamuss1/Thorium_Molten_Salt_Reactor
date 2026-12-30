from __future__ import annotations

import importlib
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from thorium_reactor.opencl_device import OpenCLDevice

#: Array backends that compute on a GPU, in the order ``auto`` tries them.
GPU_ARRAY_BACKENDS = ("torch-xpu", "torch-cuda")
VECTOR_ARRAY_BACKENDS = ("numpy", "torch-cpu", *GPU_ARRAY_BACKENDS)
#: What can integrate an ensemble. ``opencl`` runs whole trajectories in one
#: kernel instead of launching array operations, so it comes first.
ENSEMBLE_GPU_BACKENDS = ("opencl", *GPU_ARRAY_BACKENDS)
ENSEMBLE_BACKENDS = ("opencl", *VECTOR_ARRAY_BACKENDS)
SUPPORTED_ARRAY_BACKENDS = ("python", *ENSEMBLE_BACKENDS)
SUPPORTED_DTYPES = ("float16", "bfloat16", "float32", "float64")
DEFAULT_DTYPE = "float32"
REFERENCE_DTYPE = "float64"

#: Vector length above which sorting fields one by one beats one batched sort.
#: On an Arc Pro B70 a batched sort of five float32 vectors takes 0.15 ms
#: against 0.40 ms at 65,536 elements, and 2.5 ms against 1.7 ms at a million.
SEPARATE_SORT_MIN_ELEMENTS = 262_144


class BackendUnavailable(RuntimeError):
    pass


def configure_torch_environment() -> None:
    """Install the Intel oneAPI/OpenMP defaults torch needs, before torch loads.

    ``libiomp`` reads ``KMP_DUPLICATE_LIB_OK`` when the DLL is loaded, and the
    level-zero variables are read when the SYCL runtime initializes. Setting
    them after ``import torch`` is a no-op, and on Windows the duplicate-OpenMP
    check then aborts the interpreter outright (``OMP: Error #15``, exit 3)
    rather than raising something recoverable.

    So these are installed at import time of this module, for every torch
    device rather than only for XPU -- ``torch-cpu`` loads the same libiomp.
    Values already present in the environment always win, so an operator can
    still opt into fallback behaviour deliberately.
    """
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("PYTORCH_ENABLE_XPU_FALLBACK", "0")
    os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
    os.environ.setdefault("ZE_ENABLE_PCI_ID_DEVICE_ORDER", "1")


configure_torch_environment()


def torch_environment_is_safe() -> tuple[bool, str | None]:
    """Report whether torch was imported before we could set the OpenMP guard.

    If another module imported torch first, ``configure_torch_environment`` came
    too late and constructing a torch backend may abort the process. We cannot
    recover from that abort, so callers surface it as a diagnostic instead.
    """
    if "torch" not in sys.modules:
        return True, None
    if _truthy_environment(os.environ.get("KMP_DUPLICATE_LIB_OK")):
        return True, None
    return False, (
        "torch was imported before thorium_reactor.accelerators, so KMP_DUPLICATE_LIB_OK "
        "could not be set in time. Set KMP_DUPLICATE_LIB_OK=TRUE in the environment, or "
        "import thorium_reactor.accelerators before torch."
    )


def _truthy_environment(value: str | None) -> bool:
    return value is not None and value.strip().lower() not in {"", "0", "false", "off", "no"}


def runtime_environment_report() -> dict[str, Any]:
    fallback = os.environ.get("PYTORCH_ENABLE_XPU_FALLBACK")
    return {
        "ONEAPI_DEVICE_SELECTOR": os.environ.get("ONEAPI_DEVICE_SELECTOR"),
        "SYCL_CACHE_PERSISTENT": os.environ.get("SYCL_CACHE_PERSISTENT"),
        "ZE_ENABLE_PCI_ID_DEVICE_ORDER": os.environ.get("ZE_ENABLE_PCI_ID_DEVICE_ORDER"),
        "PYTORCH_ENABLE_XPU_FALLBACK": fallback,
        "pytorch_xpu_fallback_enabled": _truthy_environment(fallback),
        "KMP_DUPLICATE_LIB_OK": os.environ.get("KMP_DUPLICATE_LIB_OK"),
    }


def validate_dtype(dtype: str) -> str:
    if dtype not in SUPPORTED_DTYPES:
        raise BackendUnavailable(f"Unsupported array dtype: {dtype!r}. Choose one of {', '.join(SUPPORTED_DTYPES)}.")
    return dtype


@dataclass(frozen=True)
class BackendSelection:
    requested: str
    selected: str
    reason: str
    dtype: str = DEFAULT_DTYPE


class ArrayBackend:
    name: str
    device_label: str
    dtype_name: str
    device_index: int = 0
    #: Reads that made the host wait for the device. A sweep is only fast when
    #: this stays independent of the number of time steps.
    host_transfers: int = 0

    def asarray(self, value: Any, *, dtype: str | None = None) -> Any:
        raise NotImplementedError

    def full(self, shape: tuple[int, ...], value: float) -> Any:
        raise NotImplementedError

    def ones(self, shape: tuple[int, ...]) -> Any:
        return self.full(shape, 1.0)

    def normal(self, *, mean: float, sigma: float, shape: tuple[int, ...], seed_offset: int) -> Any:
        raise NotImplementedError

    def clip(self, value: Any, lower: float, upper: float) -> Any:
        raise NotImplementedError

    def maximum(self, left: Any, right: Any) -> Any:
        raise NotImplementedError

    def minimum(self, left: Any, right: Any) -> Any:
        """Elementwise minimum of two arrays, propagating NaN."""
        raise NotImplementedError

    def tile(self, value: Any, repeats: int) -> Any:
        """``repeats`` copies of a vector end to end, in memory of their own."""
        raise NotImplementedError

    def sum(self, value: Any, axis: int | None = None) -> Any:
        raise NotImplementedError

    def add_product(self, base: Any, left: Any, right: Any) -> Any:
        """``base + left * right`` on arrays, as one kernel where the device has one."""
        raise NotImplementedError

    def add_scaled(self, base: Any, value: Any, scale: float) -> Any:
        """``base + scale * value`` for a host scalar ``scale``."""
        raise NotImplementedError

    def lerp(self, current: Any, target: Any, weight: float) -> Any:
        """``current + weight * (target - current)`` for a host scalar ``weight``."""
        raise NotImplementedError

    def order_statistics(self, fields: Sequence[Any], ranks: Sequence[int]) -> Any:
        """Exact order statistics of several equal-length vectors.

        Returns a device array of shape ``(len(fields), len(ranks))``. Ranks are
        zero-based positions in ascending order, with NaN sorted last.
        """
        raise NotImplementedError

    def extrema(self, fields: Sequence[Any]) -> Any:
        """``(len(fields), 2)`` device array of each vector's minimum and maximum."""
        raise NotImplementedError

    def to_host(self, values: Sequence[Any]) -> list[np.ndarray]:
        """Copy several device arrays to float64 host arrays in one transfer."""
        raise NotImplementedError

    def roll(self, value: Any, *, shift: int, axis: int) -> Any:
        raise NotImplementedError

    def amin(self, value: Any) -> Any:
        """Minimum as a device scalar, without a transfer to the host."""
        raise NotImplementedError

    def synchronize(self) -> None:
        return None

    def memory_allocated_bytes(self) -> int | None:
        return None

    def max_memory_allocated_bytes(self) -> int | None:
        return None

    def reset_peak_memory_stats(self) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "device": self.device_label,
            "dtype": self.dtype_name,
        }


class PythonReferenceBackend:
    """Marker for the pure-Python reference integrator.

    Deliberately not an :class:`ArrayBackend`: the reference integrator works on
    Python lists and never calls the array contract. It is always float64.
    """

    name = "python"
    device_label = "cpu"
    dtype_name = REFERENCE_DTYPE

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "device": self.device_label,
            "dtype": self.dtype_name,
        }

    def memory_allocated_bytes(self) -> int | None:
        return None

    def max_memory_allocated_bytes(self) -> int | None:
        return None


class NumpyBackend(ArrayBackend):
    def __init__(self, *, dtype_name: str, seed: int) -> None:
        self.xp = importlib.import_module("numpy")
        self.name = "numpy"
        self.device_label = "cpu"
        self.dtype_name = validate_dtype(dtype_name)
        self.seed = seed
        self.dtype = getattr(self.xp, self.dtype_name)

    def asarray(self, value: Any, *, dtype: str | None = None) -> Any:
        resolved_dtype = getattr(self.xp, validate_dtype(dtype) if dtype else self.dtype_name)
        return self.xp.asarray(value, dtype=resolved_dtype)

    def add_product(self, base: Any, left: Any, right: Any) -> Any:
        product = left * right
        if product.shape != base.shape:
            return base + product
        product += base
        return product

    def add_scaled(self, base: Any, value: Any, scale: float) -> Any:
        scaled = value * scale
        if scaled.shape != base.shape:
            return base + scaled
        scaled += base
        return scaled

    def lerp(self, current: Any, target: Any, weight: float) -> Any:
        step = target - current
        step *= weight
        step += current
        return step

    def order_statistics(self, fields: Sequence[Any], ranks: Sequence[int]) -> Any:
        positions = self.xp.asarray(ranks)
        # Selection beats a full sort for a handful of ranks and loses to it for many.
        unique = self.xp.unique(positions)
        ordered = (
            self.xp.partition(field, unique) if unique.size <= 16 else self.xp.sort(field, kind="stable")
            for field in fields
        )
        return self.xp.stack([values[positions] for values in ordered])

    def extrema(self, fields: Sequence[Any]) -> Any:
        return self.xp.stack([self.xp.stack([field.min(), field.max()]) for field in fields])

    def to_host(self, values: Sequence[Any]) -> list[np.ndarray]:
        self.host_transfers += 1
        return [np.array(value, dtype=np.float64) for value in values]

    def full(self, shape: tuple[int, ...], value: float) -> Any:
        return self.xp.full(shape, value, dtype=self.dtype)

    def normal(self, *, mean: float, sigma: float, shape: tuple[int, ...], seed_offset: int) -> Any:
        rng = self.xp.random.default_rng(self.seed + seed_offset)
        return self.xp.asarray(rng.normal(mean, sigma, size=shape), dtype=self.dtype)

    def clip(self, value: Any, lower: float, upper: float) -> Any:
        return self.xp.clip(value, lower, upper)

    def maximum(self, left: Any, right: Any) -> Any:
        return self.xp.maximum(left, right)

    def minimum(self, left: Any, right: Any) -> Any:
        return np.minimum(left, right)

    def tile(self, value: Any, repeats: int) -> Any:
        return np.tile(value, repeats)

    def sum(self, value: Any, axis: int | None = None) -> Any:
        return self.xp.sum(value, axis=axis)

    def roll(self, value: Any, *, shift: int, axis: int) -> Any:
        return self.xp.roll(value, shift=shift, axis=axis)

    def amin(self, value: Any) -> Any:
        return self.xp.min(value)


def _load_intel_extension() -> str:
    """Import IPEX if present, and return why it was not for an error message.

    Modern torch XPU builds do not need it. Its absence is only worth a mention
    when no XPU turns up either.
    """
    try:
        importlib.import_module("intel_extension_for_pytorch")
    except ImportError as exc:
        return f" (intel_extension_for_pytorch: {type(exc).__name__}: {exc})"
    return ""


class TorchBackend(ArrayBackend):
    #: ``torch.xpu`` or ``torch.cuda``, which share the calls used here; None on the CPU.
    _gpu: Any = None

    def __init__(self, *, device: str, dtype_name: str, seed: int, device_index: int = 0) -> None:
        if device not in {"cpu", "xpu", "cuda"}:
            raise BackendUnavailable(f"Unsupported torch device: {device}")
        self.dtype_name = validate_dtype(dtype_name)

        # Must happen before the first torch import in the process; see the
        # module docstring on configure_torch_environment.
        configure_torch_environment()
        safe, message = torch_environment_is_safe()
        if not safe:
            raise BackendUnavailable(message or "Unsafe torch import order.")

        self.torch = importlib.import_module("torch")
        self.seed = seed
        self.dtype = {
            "float32": self.torch.float32,
            "float64": self.torch.float64,
            "float16": self.torch.float16,
            "bfloat16": self.torch.bfloat16,
        }[self.dtype_name]

        self.name = f"torch-{device}"
        if device != "cpu":
            detail = _load_intel_extension() if device == "xpu" else ""
            gpu = getattr(self.torch, device, None)
            if gpu is None or not gpu.is_available():
                raise BackendUnavailable(f"PyTorch {device.upper()} is not available.{detail}")
            visible = int(gpu.device_count())
            if not 0 <= device_index < visible:
                raise BackendUnavailable(f"{device.upper()} device {device_index} does not exist; {visible} visible.")
            self._gpu = gpu
            self.device_index = device_index
            self.device = self.torch.device(device, device_index)
            try:
                self.device_label = gpu.get_device_name(device_index)
            except Exception:
                self.device_label = device
            if self.dtype_name == "float64" and not self.supports_float64():
                raise BackendUnavailable(
                    f"{self.device_label} has no float64 support. Use --dtype float32 or a CPU backend."
                )
        else:
            self.device = self.torch.device("cpu")
            self.device_label = "cpu"

        # A local generator, so constructing a backend does not perturb the
        # global torch RNG that other code in this process may depend on.
        self.generator = self.torch.Generator(device=self.device)
        self.generator.manual_seed(seed)
        self._rank_cache: tuple[tuple[int, ...], Any] | None = None

    def supports_float64(self) -> bool:
        """Every CUDA device has float64; some Intel integrated GPUs do not."""
        if self._gpu is None:
            return True
        try:
            return bool(getattr(self._gpu.get_device_properties(self.device_index), "has_fp64", True))
        except Exception:
            # Unknown is not unsupported: let the first kernel decide.
            return True

    def matching_device_indices(self) -> list[int]:
        """Visible GPUs of the same model as this one, itself included."""
        if self._gpu is None:
            return [self.device_index]
        return [
            index
            for index in range(int(self._gpu.device_count()))
            if self._gpu.get_device_name(index) == self.device_label
        ]

    def _torch_dtype(self, dtype: str | None) -> Any:
        if dtype is None:
            return self.dtype
        return {
            "float32": self.torch.float32,
            "float64": self.torch.float64,
            "float16": self.torch.float16,
            "bfloat16": self.torch.bfloat16,
        }[validate_dtype(dtype)]

    def asarray(self, value: Any, *, dtype: str | None = None) -> Any:
        resolved_dtype = self._torch_dtype(dtype)
        if self.torch.is_tensor(value):
            return value.to(device=self.device, dtype=resolved_dtype)
        if isinstance(value, np.ndarray):
            # Narrow on the host, so a float32 run never sends float64 over the bus.
            host = value.astype(np.float64 if resolved_dtype == self.torch.float64 else np.float32)
            return self.torch.from_numpy(host).to(device=self.device, dtype=resolved_dtype)
        return self.torch.tensor(value, dtype=resolved_dtype, device=self.device)

    def full(self, shape: tuple[int, ...], value: float) -> Any:
        return self.torch.full(shape, value, dtype=self.dtype, device=self.device)

    def normal(self, *, mean: float, sigma: float, shape: tuple[int, ...], seed_offset: int) -> Any:
        generator = self.torch.Generator(device=self.device)
        generator.manual_seed(self.seed + seed_offset)
        return self.torch.normal(
            mean=mean, std=sigma, size=shape, dtype=self.dtype, device=self.device, generator=generator
        )

    def clip(self, value: Any, lower: float, upper: float) -> Any:
        return self.torch.clamp(value, min=lower, max=upper)

    def maximum(self, left: Any, right: Any) -> Any:
        # clamp takes a Python scalar directly. torch.maximum does not, and
        # wrapping the scalar in a tensor costs an allocation plus a
        # host->device copy on every call -- hundreds of thousands of them over
        # a sweep. clamp is only equivalent for a *finite* bound, though:
        # torch.maximum(x, nan) propagates nan, while clamp(x, min=nan) leaves
        # x untouched, so a non-finite bound must take the tensor path or a
        # corrupt threshold would be silently ignored.
        scalar_bound = self._finite_scalar(right if not self.torch.is_tensor(right) else None)
        if scalar_bound is not None:
            return self.torch.clamp(left, min=scalar_bound)
        scalar_bound = self._finite_scalar(left if not self.torch.is_tensor(left) else None)
        if scalar_bound is not None:
            return self.torch.clamp(right, min=scalar_bound)
        return self.torch.maximum(self.asarray(left), self.asarray(right))

    def minimum(self, left: Any, right: Any) -> Any:
        return self.torch.minimum(left, right)

    def tile(self, value: Any, repeats: int) -> Any:
        return value.repeat(repeats)

    @staticmethod
    def _finite_scalar(value: Any) -> float | None:
        if value is None:
            return None
        try:
            resolved = float(value)
        except (TypeError, ValueError):
            return None
        return resolved if math.isfinite(resolved) else None

    def sum(self, value: Any, axis: int | None = None) -> Any:
        return self.torch.sum(value) if axis is None else self.torch.sum(value, dim=axis)

    def add_product(self, base: Any, left: Any, right: Any) -> Any:
        return self.torch.addcmul(base, left, right)

    def add_scaled(self, base: Any, value: Any, scale: float) -> Any:
        return self.torch.add(base, value, alpha=scale)

    def lerp(self, current: Any, target: Any, weight: float) -> Any:
        return self.torch.lerp(current, target, weight)

    def order_statistics(self, fields: Sequence[Any], ranks: Sequence[int]) -> Any:
        index = self._rank_index(tuple(ranks))
        if fields[0].dtype not in (self.torch.float32, self.torch.float64):
            fields = [values.to(self.torch.float32) for values in fields]
        if int(fields[0].numel()) >= SEPARATE_SORT_MIN_ELEMENTS:
            return self.torch.stack([self.torch.sort(values).values.index_select(0, index) for values in fields])
        return self.torch.sort(self.torch.stack(list(fields)), dim=1).values.index_select(1, index)

    def _rank_index(self, ranks: tuple[int, ...]) -> Any:
        # The same ranks are read every step; building the index each time would
        # be a host-to-device copy per step.
        if self._rank_cache is None or self._rank_cache[0] != ranks:
            self._rank_cache = (ranks, self.torch.tensor(ranks, dtype=self.torch.int64, device=self.device))
        return self._rank_cache[1]

    def extrema(self, fields: Sequence[Any]) -> Any:
        low, high = self.torch.aminmax(self.torch.stack(list(fields)), dim=1)
        return self.torch.stack([low, high], dim=1)

    def to_host(self, values: Sequence[Any]) -> list[np.ndarray]:
        self.host_transfers += 1
        flat = self.torch.cat([value.reshape(-1) for value in values]).detach().cpu()
        host = flat.to(self.torch.float64).numpy()
        arrays = []
        start = 0
        for value in values:
            stop = start + int(value.numel())
            arrays.append(host[start:stop].reshape(tuple(value.shape)))
            start = stop
        return arrays

    def roll(self, value: Any, *, shift: int, axis: int) -> Any:
        return self.torch.roll(value, shifts=shift, dims=axis)

    def amin(self, value: Any) -> Any:
        return self.torch.min(value)

    def synchronize(self) -> None:
        if self._gpu is not None:
            self._gpu.synchronize(self.device_index)

    def memory_allocated_bytes(self) -> int | None:
        if self._gpu is not None:
            try:
                return int(self._gpu.memory_allocated(self.device_index))
            except Exception:
                return None
        return None

    def max_memory_allocated_bytes(self) -> int | None:
        if self._gpu is not None:
            try:
                return int(self._gpu.max_memory_allocated(self.device_index))
            except Exception:
                return None
        return None

    def reset_peak_memory_stats(self) -> None:
        if self._gpu is not None:
            try:
                self._gpu.reset_peak_memory_stats(self.device_index)
            except Exception:
                return None
        return None

    def device_total_memory_bytes(self) -> int | None:
        if self._gpu is not None:
            try:
                return int(self._gpu.get_device_properties(self.device_index).total_memory)
            except Exception:
                return None
        return None


def create_array_backend(
    name: str, *, dtype: str = DEFAULT_DTYPE, seed: int = 42, device_index: int = 0
) -> ArrayBackend | PythonReferenceBackend | OpenCLDevice:
    if name == "python":
        return PythonReferenceBackend()
    if name == "numpy":
        return NumpyBackend(dtype_name=dtype, seed=seed)
    if name == "torch-cpu":
        return TorchBackend(device="cpu", dtype_name=dtype, seed=seed)
    if name == "opencl":
        from thorium_reactor.opencl_device import OpenCLDevice

        return OpenCLDevice(index=device_index, dtype=dtype)
    if name in GPU_ARRAY_BACKENDS:
        return TorchBackend(device=name.removeprefix("torch-"), dtype_name=dtype, seed=seed, device_index=device_index)
    raise BackendUnavailable(f"Unsupported array backend: {name}")


#: Ensemble size from which ``auto`` offloads to the GPU. A step costs the GPU
#: about half a millisecond of kernel launches however small the ensemble is.
#: Integrating ``tmsr_lf1_core`` in float32 on an Intel Arc Pro B70 against NumPy
#: on the same host: 0.2x at 512 samples, 0.9x at 4,096, 2.5x at 16,384, 11x at
#: 65,536. Importing torch adds about two seconds to a one-off command.
GPU_EFFICIENT_SAMPLE_FLOOR = 8_192
#: Time steps from which ``auto`` gives even a small ensemble to the ``opencl``
#: kernels. NumPy spends about 0.2 ms on every step however few samples there are.
#: ``flagship_grid_msr`` on an RTX 5060 Ti against NumPy, start-up included: about
#: even at 3,600 steps, and at 10,000 steps 1.2 s against 2.2 s with 64 samples and
#: 3.8 s with 2,048.
GPU_EFFICIENT_STEP_FLOOR = 10_000


def find_gpu_backend(
    *, dtype: str = DEFAULT_DTYPE, seed: int = 42, candidates: Sequence[str] = GPU_ARRAY_BACKENDS
) -> tuple[str | None, str]:
    """The first GPU backend that works here, or None and why each one does not."""
    problems = []
    for name in candidates:
        try:
            create_array_backend(name, dtype=dtype, seed=seed)
            return name, ""
        except Exception as exc:
            problems.append(f"{name} unavailable ({exc})")
    return None, "; ".join(problems)


def resolve_runtime_backend(
    requested: str,
    *,
    samples: int,
    steps: int = 0,
    dtype: str = DEFAULT_DTYPE,
    seed: int = 42,
) -> BackendSelection:
    """Pick a backend, and say honestly why.

    ``auto`` takes the GPU for ensembles of at least
    :data:`GPU_EFFICIENT_SAMPLE_FLOOR` samples, and the kernels that need no
    launch per step also for runs of at least :data:`GPU_EFFICIENT_STEP_FLOOR`
    ``steps``. Below both NumPy is the faster device. An explicit request is
    always honoured.
    """
    requested = requested.strip().lower()
    if requested not in (*SUPPORTED_ARRAY_BACKENDS, "auto"):
        raise BackendUnavailable(
            f"Unsupported array backend: {requested!r}. Choose one of auto, {', '.join(SUPPORTED_ARRAY_BACKENDS)}."
        )
    validate_dtype(dtype)

    if requested != "auto":
        # Constructing here surfaces an unavailable backend as an error the
        # caller can act on, rather than a silent downgrade.
        create_array_backend(requested, dtype=dtype, seed=seed)
        selected_dtype = REFERENCE_DTYPE if requested == "python" else dtype
        return BackendSelection(
            requested=requested,
            selected=requested,
            reason="explicit backend requested",
            dtype=selected_dtype,
        )

    candidates: Sequence[str] = ()
    if samples >= GPU_EFFICIENT_SAMPLE_FLOOR:
        reached = f"{samples:,} samples reaches the {GPU_EFFICIENT_SAMPLE_FLOOR:,}-sample floor"
        candidates = ENSEMBLE_GPU_BACKENDS
    elif steps >= GPU_EFFICIENT_STEP_FLOOR:
        reached = f"{steps:,} steps reaches the {GPU_EFFICIENT_STEP_FLOOR:,}-step floor"
        candidates = tuple(name for name in ENSEMBLE_GPU_BACKENDS if name not in GPU_ARRAY_BACKENDS)
    else:
        gpu_reason = (
            f"{samples:,} samples is below the {GPU_EFFICIENT_SAMPLE_FLOOR:,}-sample floor "
            "from which the GPU is the faster device"
        )
    if candidates:
        selected, gpu_reason = find_gpu_backend(dtype=dtype, seed=seed, candidates=candidates)
        if selected is not None:
            return BackendSelection(
                requested=requested,
                selected=selected,
                reason=f"{reached} from which auto uses an available GPU",
                dtype=dtype,
            )

    try:
        create_array_backend("numpy", dtype=dtype, seed=seed)
        return BackendSelection(
            requested=requested,
            selected="numpy",
            reason=f"{gpu_reason}; numpy CPU vector backend is available",
            dtype=dtype,
        )
    except Exception as exc:
        numpy_error: Exception = exc

    return BackendSelection(
        requested=requested,
        selected="python",
        reason=(
            f"falling back to pure Python reference backend: {gpu_reason}; "
            f"numpy unavailable ({numpy_error}). This is far slower and runs in float64."
        ),
        dtype=REFERENCE_DTYPE,
    )


#: Smallest share of an ensemble worth giving a device of its own. Below this a
#: step is dominated by launching kernels, which a second device only repeats.
#: Two Arc Pro B70s against one on ``tmsr_lf1_core``, integration only: 0.6x at
#: 65,536 samples, 1.1x (float32) and 1.9x (float64) at 262,144, and 1.7x and
#: 2.0x at a million.
MULTI_DEVICE_SAMPLE_FLOOR = 131_072
#: The same for the ``opencl`` kernels. Cards that share a sweep have to agree on the
#: percentiles of every recorded step. For the 3,601 of ``flagship_grid_stress`` that
#: takes 0.1 s in float32 and 0.3 s in float64, measured with two contexts on one B70,
#: where a million samples take 1.0 s and 3.9 s on one card.
MULTI_DEVICE_KERNEL_FLOOR = 524_288
#: Trajectory-steps per card that are worth a second one with fewer samples than that:
#: 0.4 to 1.4 s of integration on a B70 in float32, and 0.8 to 2.7 s in float64, for
#: which it needs about 15 times as long.
MULTI_DEVICE_KERNEL_WORK = {"float32": 1 << 34, "float64": 1 << 31}


def select_ensemble_devices(
    primary: Any,
    *,
    samples: int,
    trajectory_steps: int = 0,
    devices: int | str = "auto",
    dtype: str = DEFAULT_DTYPE,
    seed: int = 42,
) -> list[Any]:
    """Backends that will share an ensemble, ``primary`` first.

    ``"auto"`` uses every visible GPU of the same model as the primary, as long
    as each gets at least :data:`MULTI_DEVICE_SAMPLE_FLOOR` samples. With OpenCL that
    is :data:`MULTI_DEVICE_KERNEL_FLOOR` samples or :data:`MULTI_DEVICE_KERNEL_WORK` of
    the run's ``trajectory_steps``. An integrated GPU next to a discrete one would only
    hold it back. A number asks
    for exactly that many. Which devices are visible is the operator's choice,
    through ``ZE_AFFINITY_MASK`` on Intel or ``CUDA_VISIBLE_DEVICES`` on NVIDIA.
    """
    requested = _parse_device_request(devices)
    visible = [primary.device_index]
    if hasattr(primary, "matching_device_indices"):
        visible = primary.matching_device_indices()
    if requested is None:
        if primary.name == "opencl":
            worthwhile = max(samples // MULTI_DEVICE_KERNEL_FLOOR, trajectory_steps // MULTI_DEVICE_KERNEL_WORK[dtype])
        else:
            worthwhile = samples // MULTI_DEVICE_SAMPLE_FLOOR
        count = max(min(len(visible), worthwhile, samples), 1)
    elif requested > len(visible):
        raise BackendUnavailable(
            f"{requested} devices requested, but {primary.name} has {len(visible)} matching {primary.device_label!r}."
        )
    else:
        count = min(requested, samples)
    others = [index for index in visible if index != primary.device_index][: count - 1]
    return [primary, *(create_array_backend(primary.name, dtype=dtype, seed=seed, device_index=i) for i in others)]


def backend_for_device_request(
    backend_name: str,
    devices: int | str,
    *,
    dtype: str,
    seed: int = 42,
    candidates: Sequence[str] = GPU_ARRAY_BACKENDS,
) -> str:
    """The backend to ask for, given how many devices were asked for.

    Asking for several devices is asking for GPUs, whatever the problem size.
    """
    if (_parse_device_request(devices) or 1) < 2 or backend_name in candidates:
        return backend_name
    if backend_name != "auto":
        raise BackendUnavailable(f"{devices} devices requested, but {backend_name} runs on the CPU only.")
    found, problems = find_gpu_backend(dtype=dtype, seed=seed, candidates=candidates)
    if found is None:
        raise BackendUnavailable(f"{devices} devices requested, but no GPU can be used: {problems}")
    return found


def _parse_device_request(devices: int | str) -> int | None:
    if isinstance(devices, str) and devices.strip().lower() == "auto":
        return None
    try:
        count = int(devices)
    except (TypeError, ValueError):
        count = 0
    if count < 1:
        raise BackendUnavailable(f"Invalid device count {devices!r}. Use 'auto' or a positive integer.")
    return count


def backend_report_for_selection(
    selection: BackendSelection,
    *,
    seed: int = 42,
    backend: ArrayBackend | PythonReferenceBackend | OpenCLDevice | None = None,
) -> dict[str, Any]:
    """Describe the backend that will actually run.

    Pass ``backend`` to describe an already-constructed instance; that avoids
    building the device context a second time purely to write the report.
    """
    try:
        described = (
            backend
            if backend is not None
            else create_array_backend(selection.selected, dtype=selection.dtype, seed=seed)
        )
        details = described.describe()
        available = True
        reason = selection.reason
    except Exception as exc:
        details = None
        available = False
        reason = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    return {
        "requested": selection.requested,
        "selected": selection.selected,
        "available": available,
        "reason": reason,
        "details": details,
        "environment": runtime_environment_report(),
    }


def estimate_state_bytes(*, samples: int, dtype: str, groups: int, loop_segments: int) -> int:
    """Peak device bytes of the vectorized integrator.

    Counted in values per sample. The state exists twice while a step is taken.
    A third set of segment arrays is alive while the loop is solved. The
    remaining 60 are the sampled perturbations, the per-sample worths and
    scalar-field coefficients, and the sort buffers. Peaks measured on an Arc Pro
    B70 with six groups, in values per sample: 174 with three loop segments (197
    estimated) and 208 with four (228 estimated).
    """
    width = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}[validate_dtype(dtype)]
    precursors = groups * loop_segments
    state = 10 + groups + precursors
    interval_coefficients = 2 * precursors + 2 * groups + loop_segments
    return int(samples) * (2 * state + precursors + interval_coefficients + 60) * width


def check_memory_budget(
    backend: ArrayBackend | PythonReferenceBackend,
    *,
    samples: int,
    dtype: str,
    groups: int,
    loop_segments: int,
    headroom_fraction: float = 0.8,
) -> dict[str, Any]:
    """Refuse an ensemble that cannot fit, instead of discovering it at step 1."""
    estimated = estimate_state_bytes(samples=samples, dtype=dtype, groups=groups, loop_segments=loop_segments)
    total = getattr(backend, "device_total_memory_bytes", lambda: None)()
    budget = {
        "estimated_state_bytes": estimated,
        "device_total_bytes": total,
        "headroom_fraction": headroom_fraction,
        "status": "ok",
    }
    if total is not None and estimated > total * headroom_fraction:
        budget["status"] = "insufficient"
        raise BackendUnavailable(
            f"Ensemble of {samples:,} samples needs about {estimated / 2**30:.1f} GiB of device memory, "
            f"which exceeds {headroom_fraction:.0%} of the {total / 2**30:.1f} GiB available on "
            f"{getattr(backend, 'device_label', 'the device')}. Reduce --samples or use --dtype float32."
        )
    return budget
