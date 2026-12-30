from types import SimpleNamespace

import pytest

import thorium_reactor.accelerators as accelerators


def test_auto_backend_prefers_the_trajectory_kernels(monkeypatch) -> None:
    calls: list[str] = []

    def fake_create_array_backend(name: str, **_kwargs):
        calls.append(name)
        return object()

    monkeypatch.setattr(accelerators, "create_array_backend", fake_create_array_backend)

    selection = accelerators.resolve_runtime_backend("auto", samples=accelerators.GPU_EFFICIENT_SAMPLE_FLOOR)

    assert selection.selected == "opencl"
    assert calls == ["opencl"]


def test_auto_backend_keeps_small_ensembles_on_the_cpu(monkeypatch) -> None:
    """At 512 samples a B70 took four times as long as NumPy."""
    calls: list[str] = []
    monkeypatch.setattr(accelerators, "create_array_backend", lambda name, **_kwargs: calls.append(name))

    selection = accelerators.resolve_runtime_backend("auto", samples=accelerators.GPU_EFFICIENT_SAMPLE_FLOOR - 1)

    assert selection.selected == "numpy"
    assert "floor" in selection.reason
    assert calls == ["numpy"], "a small run must not pay for importing torch"


def test_auto_backend_takes_a_small_ensemble_of_a_long_run_to_the_kernels(monkeypatch) -> None:
    """NumPy pays for every step; 64 samples of a three-day scenario took it minutes."""
    calls: list[str] = []
    monkeypatch.setattr(accelerators, "create_array_backend", lambda name, **_kwargs: calls.append(name))
    floor = accelerators.GPU_EFFICIENT_STEP_FLOOR

    long_run = accelerators.resolve_runtime_backend("auto", samples=64, steps=floor)
    assert long_run.selected == "opencl"
    assert f"{floor:,} steps" in long_run.reason
    assert accelerators.resolve_runtime_backend("auto", samples=64, steps=floor - 1).selected == "numpy"
    assert calls == ["opencl", "numpy"]


def test_auto_backend_does_not_launch_a_long_run_step_by_step(monkeypatch) -> None:
    """Without the kernels a small ensemble stays on the CPU: PyTorch is slower at every step."""

    def without_opencl(name: str, **_kwargs):
        if name != "numpy":
            assert name == "opencl"
            raise accelerators.BackendUnavailable("no driver")

    monkeypatch.setattr(accelerators, "create_array_backend", without_opencl)
    selection = accelerators.resolve_runtime_backend("auto", samples=64, steps=10**6)
    assert selection.selected == "numpy"
    assert "no driver" in selection.reason


def test_explicit_gpu_request_is_honoured_below_the_floor(monkeypatch) -> None:
    monkeypatch.setattr(accelerators, "create_array_backend", lambda name, **_kwargs: object())

    assert accelerators.resolve_runtime_backend("torch-xpu", samples=1).selected == "torch-xpu"


class _FakeBackend(accelerators.TorchBackend):
    """The real device matching on top of a pretend ``torch.xpu``."""

    def __init__(self, index: int, names: list[str]) -> None:
        self.name, self.device_index, self.device_label = "torch-xpu", index, names[index]
        self.device = SimpleNamespace(type="xpu")
        self._gpu = SimpleNamespace(device_count=lambda: len(names), get_device_name=lambda number: names[number])


def _selected(monkeypatch, names: list[str], *, samples: int, devices: int | str = "auto") -> list[int]:
    monkeypatch.setattr(
        accelerators, "create_array_backend", lambda name, *, device_index, **_: _FakeBackend(device_index, names)
    )
    chosen = accelerators.select_ensemble_devices(_FakeBackend(0, names), samples=samples, devices=devices)
    return [backend.device_index for backend in chosen]


def test_auto_shares_a_large_ensemble_across_matching_gpus(monkeypatch) -> None:
    share = accelerators.MULTI_DEVICE_SAMPLE_FLOOR

    assert _selected(monkeypatch, ["B70", "B70"], samples=2 * share) == [0, 1]
    assert _selected(monkeypatch, ["B70", "B70"], samples=2 * share - 1) == [0]
    assert _selected(monkeypatch, ["B70", "iGPU", "B70"], samples=9 * share) == [0, 2]


def test_auto_needs_more_work_per_card_for_the_trajectory_kernels(monkeypatch) -> None:
    names, floor = ["B70", "B70"], accelerators.MULTI_DEVICE_KERNEL_FLOOR
    assert floor > accelerators.MULTI_DEVICE_SAMPLE_FLOOR

    def opencl(index: int) -> _FakeBackend:
        backend = _FakeBackend(index, names)
        backend.name = "opencl"
        return backend

    monkeypatch.setattr(accelerators, "create_array_backend", lambda name, *, device_index, **_: opencl(device_index))
    for samples, cards in ((2 * floor, 2), (2 * floor - 1, 1)):
        assert len(accelerators.select_ensemble_devices(opencl(0), samples=samples)) == cards

    # A long run is worth a second card with fewer samples, though never with one.
    for dtype, work in accelerators.MULTI_DEVICE_KERNEL_WORK.items():
        for samples, steps, cards in ((4096, 2 * work, 2), (4096, 2 * work - 1, 1), (1, 9 * work, 1)):
            chosen = accelerators.select_ensemble_devices(
                opencl(0), samples=samples, trajectory_steps=steps, dtype=dtype
            )
            assert len(chosen) == cards


def test_a_long_run_does_not_spread_array_launches_over_cards(monkeypatch) -> None:
    """Their cost is one launch per operation and step, which a second card repeats."""
    names = ["B70", "B70"]
    monkeypatch.setattr(
        accelerators, "create_array_backend", lambda name, *, device_index, **_: _FakeBackend(device_index, names)
    )
    long = 9 * accelerators.MULTI_DEVICE_KERNEL_WORK["float32"]
    assert len(accelerators.select_ensemble_devices(_FakeBackend(0, names), samples=4096, trajectory_steps=long)) == 1


def test_device_count_requests_are_exact_or_refused(monkeypatch) -> None:
    assert _selected(monkeypatch, ["B70", "B70"], samples=64, devices=2) == [0, 1]
    assert _selected(monkeypatch, ["B70", "B70"], samples=10**8, devices="1") == [0]
    for impossible in (3, 0, -1, "both"):
        with pytest.raises(accelerators.BackendUnavailable):
            _selected(monkeypatch, ["B70", "B70"], samples=64, devices=impossible)


def test_cpu_backends_are_one_device() -> None:
    backend = accelerators.create_array_backend("numpy")

    assert accelerators.select_ensemble_devices(backend, samples=10**8) == [backend]
    with pytest.raises(accelerators.BackendUnavailable):
        accelerators.select_ensemble_devices(backend, samples=64, devices=2)


def test_auto_backend_uses_an_nvidia_gpu_when_there_is_no_intel_one(monkeypatch) -> None:
    def only_cuda(name: str, **_kwargs):
        if name != "torch-cuda":
            raise accelerators.BackendUnavailable("no such device")
        return object()

    monkeypatch.setattr(accelerators, "create_array_backend", only_cuda)

    assert accelerators.resolve_runtime_backend("auto", samples=65_536).selected == "torch-cuda"


def test_auto_backend_falls_back_to_numpy_when_no_gpu_is_available(monkeypatch) -> None:
    calls: list[str] = []

    def fake_create_array_backend(name: str, **_kwargs):
        calls.append(name)
        if name in accelerators.ENSEMBLE_GPU_BACKENDS:
            raise accelerators.BackendUnavailable("no such device")
        return object()

    monkeypatch.setattr(accelerators, "create_array_backend", fake_create_array_backend)

    selection = accelerators.resolve_runtime_backend("auto", samples=65_536)

    assert selection.selected == "numpy"
    assert calls == ["opencl", "torch-xpu", "torch-cuda", "numpy"]
    assert "torch-xpu unavailable" in selection.reason
    assert "torch-cuda unavailable" in selection.reason


@pytest.mark.parametrize("kind", ["xpu", "cuda"])
def test_float64_is_refused_on_a_gpu_without_it(monkeypatch, kind: str) -> None:
    torch = pytest.importorskip("torch")
    gpu = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda index: "Some iGPU",
        get_device_properties=lambda index: SimpleNamespace(has_fp64=False),
    )
    monkeypatch.setattr(torch, kind, gpu)

    with pytest.raises(accelerators.BackendUnavailable, match="Some iGPU has no float64"):
        accelerators.create_array_backend(f"torch-{kind}", dtype="float64")
