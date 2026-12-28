"""Tests for Loopty's Backend protocol, TargetCaps descriptors, and registry."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from loopty.backends import (
    DEFAULT_REGISTRY,
    Backend,
    BackendRegistry,
    TargetCaps,
    get_backend,
    get_target_caps,
    is_target_available,
    list_targets,
    register_backend,
)
from loopty.backends.protocol import (
    BUILTIN_CAPS,
    C_CAPS,
    C_SOURCE_CAPS,
    CUDA_CAPS,
    ENTRY_POINT_GROUP,
    OPENCL_CAPS,
    WASM_CAPS,
)

# ---------------------------------------------------------------------------
# 1. TargetCaps invariants & built-in target descriptors
# ---------------------------------------------------------------------------


def test_builtin_targets_registered_and_sorted() -> None:
    targets = list_targets()
    assert targets == ("c", "c-source", "cuda", "opencl", "wasm")
    for name in targets:
        backend = get_backend(name)
        assert isinstance(backend, Backend)
        assert backend.name == name
        assert backend.caps == BUILTIN_CAPS[name]
        ok, reason = backend.is_available()
        assert isinstance(ok, bool)
        assert isinstance(reason, str) and reason


def test_target_caps_frozen_and_validated() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        C_CAPS.host_callable = False  # type: ignore[misc]

    with pytest.raises(ValueError, match="non-empty string"):
        TargetCaps(
            name="",
            kind="cpu",
            host_callable=True,
            requires_queue=False,
            address_spaces=frozenset({"global"}),
            supports_shared_mem=False,
            supports_subgroups=False,
            supports_simd=False,
            simd_widths=(),
            supports_relaxed_simd=False,
            supports_fp64=True,
            supports_fp16=False,
            supports_bf16=False,
            supports_tensor_cores=False,
            supports_openmp=False,
            supports_mpi=False,
            c_flags_applicable=True,
            needs_constant_local_bounds=False,
        )

    with pytest.raises(ValueError, match="TargetCaps.kind"):
        TargetCaps(
            name="fpga",
            kind="fpga",  # type: ignore[arg-type]
            host_callable=False,
            requires_queue=False,
            address_spaces=frozenset({"global"}),
            supports_shared_mem=False,
            supports_subgroups=False,
            supports_simd=False,
            simd_widths=(),
            supports_relaxed_simd=False,
            supports_fp64=False,
            supports_fp16=False,
            supports_bf16=False,
            supports_tensor_cores=False,
            supports_openmp=False,
            supports_mpi=False,
            c_flags_applicable=False,
            needs_constant_local_bounds=False,
        )


def test_builtin_target_caps_invariants() -> None:
    # C (host CPU, in-process ctypes callable)
    c = get_target_caps("c")
    assert c is C_CAPS
    assert c.kind == "cpu" and c.is_cpu and not c.is_gpu and not c.is_wasm
    assert c.host_callable is True
    assert c.requires_queue is False
    assert c.supports_shared_mem is False
    assert c.supports_subgroups is False
    assert c.supports_simd is True and len(c.simd_widths) > 0
    assert c.supports_relaxed_simd is False
    assert c.supports_fp64 is True and c.supports_fp16 is True
    assert c.supports_bf16 is False and c.supports_tensor_cores is False
    assert c.supports_openmp is True and c.supports_mpi is True
    assert c.c_flags_applicable is True
    assert c.needs_constant_local_bounds is False
    assert {"global", "private"}.issubset(c.address_spaces)

    # C-source (source-only CPU emission)
    cs = get_target_caps("c-source")
    assert cs is C_SOURCE_CAPS
    assert cs.kind == "cpu" and cs.is_cpu
    assert cs.host_callable is False
    assert cs.requires_queue is False
    assert cs.supports_openmp is True
    assert cs.c_flags_applicable is True
    assert cs.needs_constant_local_bounds is False
    ok, _ = is_target_available("c-source")
    assert ok is True

    # OpenCL (GPU with explicit CommandQueue and vector types)
    ocl = get_target_caps("opencl")
    assert ocl is OPENCL_CAPS
    assert ocl.kind == "gpu" and ocl.is_gpu and not ocl.is_cpu
    assert ocl.host_callable is False
    assert ocl.requires_queue is True
    assert ocl.supports_shared_mem is True
    assert ocl.supports_subgroups is True
    assert ocl.supports_simd is True and 4 in ocl.simd_widths
    assert ocl.supports_tensor_cores is False
    assert ocl.supports_openmp is False and ocl.supports_mpi is False
    assert ocl.c_flags_applicable is False
    assert ocl.needs_constant_local_bounds is True
    assert {"global", "local", "private", "constant"}.issubset(ocl.address_spaces)

    # CUDA (GPU with tensor cores, bf16, no PyOpenCL CommandQueue)
    cuda = get_target_caps("cuda")
    assert cuda is CUDA_CAPS
    assert cuda.kind == "gpu" and cuda.is_gpu
    assert cuda.host_callable is False
    assert cuda.requires_queue is False
    assert cuda.supports_shared_mem is True
    assert cuda.supports_subgroups is True
    assert cuda.supports_simd is False
    assert cuda.supports_fp64 is True and cuda.supports_fp16 is True
    assert cuda.supports_bf16 is True and cuda.supports_tensor_cores is True
    assert cuda.c_flags_applicable is False
    assert cuda.needs_constant_local_bounds is True
    assert {"global", "shared", "private", "constant"}.issubset(cuda.address_spaces)

    # WebAssembly + SIMD128 / Relaxed SIMD
    wasm = get_target_caps("wasm")
    assert wasm is WASM_CAPS
    assert wasm.kind == "wasm" and wasm.is_wasm and not wasm.is_gpu
    assert wasm.host_callable is False
    assert wasm.requires_queue is False
    assert wasm.supports_shared_mem is False
    assert wasm.supports_simd is True and 4 in wasm.simd_widths
    assert wasm.supports_relaxed_simd is True
    assert wasm.supports_fp64 is True and wasm.supports_fp16 is False
    assert wasm.supports_openmp is False and wasm.supports_mpi is False
    assert wasm.c_flags_applicable is False
    assert wasm.needs_constant_local_bounds is False


def test_aliases_and_parameterized_target_specs() -> None:
    assert get_target_caps("CUDA") is CUDA_CAPS
    assert get_target_caps("cuda:sm_80") is CUDA_CAPS
    assert get_target_caps("cuda:sm_90a") is CUDA_CAPS
    assert get_target_caps("wasm32") is WASM_CAPS
    assert get_target_caps("wasm_simd128") is WASM_CAPS
    assert get_target_caps("wasm_relaxed") is WASM_CAPS
    assert get_target_caps("wasm_relaxed_simd") is WASM_CAPS
    assert "cuda:sm_90a" in DEFAULT_REGISTRY
    assert "wasm_relaxed_simd" in DEFAULT_REGISTRY
    assert "nonexistent-target" not in DEFAULT_REGISTRY

    with pytest.raises(KeyError, match="unknown target"):
        get_target_caps("nonexistent-target")


# ---------------------------------------------------------------------------
# 2. Custom backend registration & entry-point discovery
# ---------------------------------------------------------------------------


class _MockMetalBackend:
    """Custom GPU backend implementing the full Backend protocol."""

    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self._caps = TargetCaps(
            name="metal",
            kind="gpu",
            host_callable=False,
            requires_queue=False,
            address_spaces=frozenset({"global", "threadgroup", "private", "constant"}),
            supports_shared_mem=True,
            supports_subgroups=True,
            supports_simd=True,
            simd_widths=(2, 4),
            supports_relaxed_simd=False,
            supports_fp64=False,
            supports_fp16=True,
            supports_bf16=True,
            supports_tensor_cores=True,
            supports_openmp=False,
            supports_mpi=False,
            c_flags_applicable=False,
            needs_constant_local_bounds=True,
            aliases=("msl", "apple-metal"),
        )

    @property
    def name(self) -> str:
        return "metal"

    @property
    def caps(self) -> TargetCaps:
        return self._caps

    def is_available(self) -> tuple[bool, str]:
        if self._available:
            return True, "mock metal runtime available"
        return False, "mock metal runtime unavailable"

    def compile_schedule(self, schedule: Any, *args: Any, **kwargs: Any) -> dict:
        return {"backend": "metal", "schedule": schedule, "kwargs": kwargs}

    def hardware_profile(self, device: Any = None) -> dict[str, Any]:
        return {"backend": "metal", "device": device or "apple_gpu"}


def test_custom_backend_end_to_end_in_isolated_registry() -> None:
    reg = BackendRegistry(load_builtins=True, entry_point_group=None)
    metal = _MockMetalBackend(available=True)
    assert isinstance(metal, Backend)

    reg.register(metal)
    assert "metal" in reg
    assert "msl" in reg
    assert "apple-metal" in reg
    assert "metal:m3" in reg
    assert reg.get("msl") is metal
    assert reg.caps("metal:m3") == metal.caps
    assert "metal" in reg.names()
    assert "metal" in reg.available()
    assert reg.get("metal").compile_schedule("sched", opt=3) == {
        "backend": "metal",
        "schedule": "sched",
        "kwargs": {"opt": 3},
    }
    assert reg.get("metal").hardware_profile() == {
        "backend": "metal",
        "device": "apple_gpu",
    }

    # Duplicate registration fails unless replace=True.
    with pytest.raises(ValueError, match="already registered"):
        reg.register(metal)

    metal_off = _MockMetalBackend(available=False)
    reg.register(metal_off, replace=True)
    assert "metal" not in reg.available()
    assert reg.is_available("metal") == (False, "mock metal runtime unavailable")

    # Bare TargetCaps registration (e.g., ROCm) auto-wraps as a Backend.
    rocm_caps = TargetCaps(
        name="rocm",
        kind="gpu",
        host_callable=False,
        requires_queue=False,
        address_spaces=frozenset({"global", "shared", "private", "constant"}),
        supports_shared_mem=True,
        supports_subgroups=True,
        supports_simd=False,
        simd_widths=(),
        supports_relaxed_simd=False,
        supports_fp64=True,
        supports_fp16=True,
        supports_bf16=True,
        supports_tensor_cores=True,
        supports_openmp=False,
        supports_mpi=False,
        c_flags_applicable=False,
        needs_constant_local_bounds=True,
        aliases=("hip",),
    )
    wrapped = reg.register(rocm_caps)
    assert isinstance(wrapped, Backend)
    assert reg.caps("rocm:gfx942") == rocm_caps
    assert reg.caps("hip") == rocm_caps
    assert reg.get("rocm").hardware_profile() is None
    with pytest.raises(NotImplementedError):
        reg.get("rocm").compile_schedule("sched")

    reg.unregister("hip")
    assert "rocm" not in reg
    assert "hip" not in reg


def test_entry_point_discovery_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    rocm_caps = TargetCaps(
        name="rocm",
        kind="gpu",
        host_callable=False,
        requires_queue=False,
        address_spaces=frozenset({"global", "shared", "private"}),
        supports_shared_mem=True,
        supports_subgroups=True,
        supports_simd=False,
        simd_widths=(),
        supports_relaxed_simd=False,
        supports_fp64=True,
        supports_fp16=True,
        supports_bf16=True,
        supports_tensor_cores=True,
        supports_openmp=False,
        supports_mpi=False,
        c_flags_applicable=False,
        needs_constant_local_bounds=True,
        aliases=("hip",),
    )

    class _FakeEP:
        def __init__(self, name: str, loader: Any) -> None:
            self.name = name
            self.group = ENTRY_POINT_GROUP
            self._loader = loader

        def load(self) -> Any:
            return self._loader

    def _fake_entry_points(*, group: str = "") -> list[_FakeEP]:
        if group == ENTRY_POINT_GROUP:
            return [
                _FakeEP("metal", _MockMetalBackend),
                _FakeEP("rocm", rocm_caps),
            ]
        return []

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)
    reg = BackendRegistry(load_builtins=True, entry_point_group=ENTRY_POINT_GROUP)
    # Lookup triggers lazy entry-point discovery without touching core files.
    assert reg.caps("metal").kind == "gpu"
    assert reg.caps("hip") == rocm_caps
    assert "metal" in reg.names()
    assert "rocm" in reg.names()


def test_custom_target_works_through_migrated_callers() -> None:
    """Registering a mock GPU target works in autotile and cost_model."""
    from loopty.perf.autotile import derive_tile_plan
    from loopty.perf.cost_model import resolve_device_profile

    metal = _MockMetalBackend()
    register_backend(metal, replace=True)
    try:
        plan = derive_tile_plan(None, dtype=np.float32, target="metal")
        assert plan.target == "metal"
        assert "wg=" in plan.summary()

        profile = resolve_device_profile(None, target="metal")
        assert profile.kind == "gpu"

        # Alias resolution also flows through migrated callers.
        plan_alias = derive_tile_plan(None, dtype=np.float32, target="msl")
        assert plan_alias.target == "metal"
    finally:
        DEFAULT_REGISTRY.unregister("metal")


# ---------------------------------------------------------------------------
# 3. Zero eager loopy / islpy / pyopencl import check
# ---------------------------------------------------------------------------


def test_protocol_has_zero_eager_heavy_imports() -> None:
    code = (
        "import sys\n"
        "import loopty.backends.protocol as proto\n"
        "from loopty.backends import TargetCaps, get_target_caps, list_targets\n"
        "assert 'c' in list_targets()\n"
        "assert get_target_caps('cuda:sm_90a').is_gpu\n"
        "assert get_target_caps('wasm_relaxed_simd').is_wasm\n"
        "ok, _ = proto.is_target_available('opencl')\n"
        "assert isinstance(ok, bool)\n"
        "heavy = [m for m in ('loopy', 'islpy', 'pyopencl', 'wasmtime') "
        "if m in sys.modules]\n"
        "assert not heavy, f'unexpected eager imports: {heavy}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


# ---------------------------------------------------------------------------
# 4. Regression tests for migrated callers
# ---------------------------------------------------------------------------


def test_migrated_autotile_and_cost_model_regressions() -> None:
    from loopty.perf.autotile import derive_tile_plan
    from loopty.perf.cost_model import resolve_device_profile

    c_plan = derive_tile_plan(None, dtype=np.float32, target="c")
    assert c_plan.target == "c"
    assert "MRxNR=" in c_plan.summary()

    wasm_plan = derive_tile_plan(None, dtype=np.float32, target="wasm_relaxed_simd")
    assert wasm_plan.target == "wasm"
    assert wasm_plan.simd_width_bits == 128

    cuda_plan = derive_tile_plan(None, dtype=np.float32, target="cuda:sm_90a")
    assert cuda_plan.target == "cuda"
    assert "wg=" in cuda_plan.summary()

    assert resolve_device_profile(None, target="c").kind == "cpu"
    assert resolve_device_profile(None, target="c-source").kind == "cpu"
    assert resolve_device_profile(None, target="wasm").kind == "wasm"
    assert resolve_device_profile(None, target="wasm32").kind == "wasm"
    assert resolve_device_profile(None, target="opencl").kind == "gpu"
    assert resolve_device_profile(None, target="cuda:sm_80").kind == "gpu"


def test_migrated_stdlib_execution_and_scan_regressions() -> None:
    from loopty import Arr, Fin, Schedule, kernel
    from loopty.perf.tools import bench, check_against_native
    from loopty.perf.tools.inspect_tools import inspect_schedule
    from loopty.stdlib.execution import evaluate
    from loopty.stdlib.scan import make_exclusive_scan

    @kernel
    def add_one(
        x: Arr[Fin[N], np.float32],  # noqa: F821
        y: Arr[Fin[N], np.float32],  # noqa: F821
    ) -> None:
        for i in x.dom:
            y[i] = x[i] + np.float32(1.0)

    c_sched = Schedule(add_one, target="c")
    x_in = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    out = evaluate(c_sched, x=x_in)
    np.testing.assert_allclose(out, x_in + 1.0)

    # Migrated bench & inspect_tools regression on C target.
    parity = check_against_native(c_sched, x=x_in, y=np.zeros_like(x_in))
    assert parity.ok
    insp = inspect_schedule(c_sched)
    assert insp.target == "c"
    br = bench(c_sched, x=x_in, y=np.zeros_like(x_in), warmup=1, repeat=2)
    assert br.target == "c"

    for non_host in ("c-source", "opencl", "wasm"):
        with pytest.raises(ValueError, match="C schedule"):
            evaluate(Schedule(add_one, target=non_host), x=x_in)

    plan = make_exclusive_scan(np.float32, block_size=8)
    s_c, _ = plan.schedules(target="c")
    s_cs, _ = plan.schedules(target="c-source")
    s_ocl, _ = plan.schedules(target="opencl")
    assert s_c.target == "c"
    assert s_cs.target == "c-source"
    assert s_ocl.target == "opencl"


def test_migrated_transforms_and_launches_regressions() -> None:
    from loopty import Arr, Fin, Schedule, kernel, reduce_sum
    from loopty.pipeline.launches import launch_plan
    from loopty.stdlib.transforms import outer_product_tile, tile_2d_local

    @kernel
    def gemm(
        A: Arr[Fin[M], Fin[K], np.float32],  # noqa: F821
        B: Arr[Fin[K], Fin[N], np.float32],  # noqa: F821
        C: Arr[Fin[M], Fin[N], np.float32],  # noqa: F821
    ) -> None:
        for m, n in C.dom:
            C[m, n] = reduce_sum(A[m, k] * B[k, n] for k in A.dom[m])

    with pytest.raises(ValueError, match="OpenCL schedule"):
        tile_2d_local(
            Schedule(gemm, target="c"),
            row=gemm.m,
            col=gemm.n,
            reduce=gemm.C.k,
        )

    with pytest.raises(ValueError, match="target='opencl' or target='cuda'"):
        outer_product_tile(
            Schedule(gemm, target="c"),
            row=gemm.m,
            col=gemm.n,
            reduce=gemm.C.k,
        )

    with pytest.raises(ValueError, match="vec_width requires target='opencl'"):
        outer_product_tile(
            Schedule(gemm, target="cuda"),
            row=gemm.m,
            col=gemm.n,
            reduce=gemm.C.k,
            vec_width=2,
        )

    # LaunchPlan succeeds on C schedule without cuts.
    c_sched = Schedule(gemm, target="c")
    lp_c = launch_plan(c_sched)
    assert len(lp_c.launches) >= 1


def test_opencl_availability_respects_lower_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loopty.backends import lower

    monkeypatch.setattr(lower, "pyopencl_installed", lambda: False)
    ok, reason = is_target_available("opencl")
    assert ok is False
    assert "pyopencl" in reason
