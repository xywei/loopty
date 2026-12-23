"""Tests for ``loopty.pipeline.out_of_core`` 3-queue triple-buffered ring streaming."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Nat, Real, Schedule, kernel
from loopty.pipeline.out_of_core import (
    ChunkPartition,
    ChunkSpec,
    OutOfCoreStats,
    OutOfCoreStream,
    VRAMBudgetExceeded,
    _compute_overlap_efficiency,
    partition_chunks,
    stream_out_of_core,
    verify_partition,
)


def _opencl_context_and_queue():
    cl = pytest.importorskip("pyopencl")
    try:
        platforms = cl.get_platforms()
    except cl.LogicError:
        pytest.skip("no OpenCL platforms available")
    if not platforms:
        pytest.skip("no OpenCL platforms available")
    pocl = [p for p in platforms if "portable" in p.name.lower()]
    dev = (pocl[0] if pocl else platforms[0]).get_devices()[0]
    ctx = cl.Context([dev])
    return cl, ctx, cl.CommandQueue(ctx)


@kernel
def stencil_3pt_chunk(
    x: Arr[Fin[n_in], Real],  # noqa: F821
    y: Arr[Fin[n_out], Real],  # noqa: F821
    left_halo: Nat,
):
    """Clamped 3-point stencil over a chunk with ``left_halo`` offset."""
    n_x = x.dom.size
    for j in y.dom:
        k_raw = j + left_halo
        k = k_raw if k_raw < n_x else n_x - 1
        km1 = k - 1 if k > 0 else 0
        kp1 = k + 1 if k + 1 < n_x else n_x - 1
        if (km1 >= 0) & (km1 < n_x) & (k >= 0) & (k < n_x) & (kp1 >= 0) & (kp1 < n_x):
            y[j] = 0.25 * x[km1] + 0.5 * x[k] + 0.25 * x[kp1]


@kernel
def affine_scale_chunk(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    alpha: Real,
    beta: Real,
):
    """Elementwise ``y[i] = alpha * x[i] + beta``."""
    for i in y.dom:
        y[i] = alpha * x[i] + beta


def _ref_stencil_3pt(x: np.ndarray) -> np.ndarray:
    left = np.empty_like(x)
    left[0] = x[0]
    left[1:] = x[:-1]
    right = np.empty_like(x)
    right[-1] = x[-1]
    right[:-1] = x[1:]
    return 0.25 * left + 0.5 * x + 0.25 * right


# {{{ 1. Lazy import & package boundary discipline


def test_importing_out_of_core_is_completely_lazy() -> None:
    """``import loopty.pipeline.out_of_core`` pulls in no heavy solver/backend modules.
    """
    probe = (
        "import sys\n"
        "import loopty\n"
        "import loopty.pipeline.out_of_core\n"
        "heavy = ('loopy', 'islpy', 'pyopencl', 'lanky', 'numpy', 'cupy', 'cuda')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ 2. Checked chunk & halo partitioning (ISL + exact interval fallback)


@pytest.mark.parametrize("use_isl", [True, False])
def test_partition_chunks_proves_disjoint_full_coverage_fact(use_isl: bool) -> None:
    """``partition_chunks`` emits a DECIDED ``out-of-core-partition`` Fact."""
    plan = partition_chunks(
        103, chunk_size=25, halo=(2, 3), owner="stencil_test", use_isl=use_isl
    )
    assert isinstance(plan, ChunkPartition)
    assert len(plan) == 5
    assert plan.total_size == 103
    assert [(c.write_start, c.write_end) for c in plan] == [
        (0, 25),
        (25, 50),
        (50, 75),
        (75, 100),
        (100, 103),
    ]
    assert plan[0].read_start == 0
    assert plan[0].read_end == 28
    assert plan[0].left_halo == 0
    assert plan[0].right_halo == 3
    assert plan[1].read_start == 23
    assert plan[1].read_end == 53
    assert plan[1].write_offset == 2
    assert plan[-1].read_start == 98
    assert plan[-1].read_end == 103
    assert plan[-1].right_halo == 0

    fact = plan.fact
    assert fact.kind == "out-of-core-partition"
    assert fact.status == Status.DECIDED
    expected_verifier = "isl" if use_isl else "interval_arithmetic"
    assert fact.decided_by == expected_verifier
    assert plan.verifier == expected_verifier
    assert fact.provenance["disjoint"] is True
    assert fact.provenance["full_coverage"] is True
    assert fact.provenance["total_size"] == 103
    assert fact.provenance["n_chunks"] == 5
    assert fact.provenance["has_halos"] is True


def test_partition_chunks_100b_dof_isl_verification() -> None:
    """ISL verifies exact disjointness & coverage at 100B+ DOF scale cleanly."""
    n = 100_000_000_000  # 100 billion DOFs
    chunk_size = 100_000_000  # 1000 chunks
    plan = partition_chunks(n, chunk_size=chunk_size, halo=16, use_isl=True)
    assert len(plan) == 1000
    assert plan.fact.kind == "out-of-core-partition"
    assert plan.fact.status == Status.DECIDED
    assert plan.fact.decided_by == "isl"
    assert plan.fact.provenance["total_size"] == n


@pytest.mark.parametrize("use_isl", [True, False])
def test_verify_partition_accepts_permuted_morton_chunks(use_isl: bool) -> None:
    """Arbitrary permutation of disjoint covering chunks is proved valid."""
    chunks = [
        ChunkSpec(0, 50, 80, read_start=48, read_end=82),
        ChunkSpec(1, 0, 20, read_start=0, read_end=22),
        ChunkSpec(2, 80, 100, read_start=78, read_end=100),
        ChunkSpec(3, 20, 50, read_start=18, read_end=52),
    ]
    fact = verify_partition(chunks, 100, use_isl=use_isl)
    assert fact.kind == "out-of-core-partition"
    assert fact.status == Status.DECIDED


@pytest.mark.parametrize("use_isl", [True, False])
def test_verify_partition_rejects_overlapping_write_chunks(use_isl: bool) -> None:
    """Overlapping output write ranges are rejected with ``ValueError`` and witness."""
    overlapping = [
        ChunkSpec(0, 0, 40),
        ChunkSpec(1, 35, 70),
        ChunkSpec(2, 70, 100),
    ]
    with pytest.raises(ValueError, match="overlapping output write ranges"):
        verify_partition(overlapping, 100, use_isl=use_isl)

    # Also rejected via partition_chunks(chunk_ranges=...)
    with pytest.raises(ValueError, match="overlapping output write ranges"):
        partition_chunks(
            100, chunk_ranges=[(0, 50), (49, 100)], use_isl=use_isl
        )


@pytest.mark.parametrize("use_isl", [True, False])
def test_verify_partition_rejects_gaps_and_oob(use_isl: bool) -> None:
    """Uncovered gaps (start, interior, end) and OOB ranges raise ``ValueError``."""
    # Start gap
    with pytest.raises(ValueError, match="do not cover"):
        verify_partition([ChunkSpec(0, 5, 100)], 100, use_isl=use_isl)

    # Interior gap at [30, 35)
    with pytest.raises(ValueError, match="do not cover"):
        verify_partition(
            [ChunkSpec(0, 0, 30), ChunkSpec(1, 35, 100)], 100, use_isl=use_isl
        )

    # End gap at [90, 100)
    with pytest.raises(ValueError, match="do not cover"):
        verify_partition([ChunkSpec(0, 0, 90)], 100, use_isl=use_isl)

    # Out-of-bounds write range
    with pytest.raises(ValueError, match="exceeds domain"):
        verify_partition([ChunkSpec(0, 0, 101)], 100, use_isl=use_isl)

    # Out-of-bounds read halo
    with pytest.raises(ValueError, match="read window"):
        verify_partition(
            [ChunkSpec(0, 0, 100, read_start=0, read_end=105)], 100, use_isl=use_isl
        )

    # Out-of-bounds explicit halo index
    with pytest.raises(ValueError, match="halo index"):
        verify_partition(
            [ChunkSpec(0, 0, 100, halo_indices=(0, 50, 100))], 100, use_isl=use_isl
        )


def test_stream_refuses_overlapping_chunks_before_running_kernel() -> None:
    """``OutOfCoreStream.run`` rejects overlapping chunks before invoking runner."""
    called = False

    def kernel_fn(x, y):
        nonlocal called
        called = True
        y[:] = x

    x = np.arange(20, dtype=np.float64)
    y = np.zeros(20, dtype=np.float64)
    bad_chunks = [ChunkSpec(0, 0, 12), ChunkSpec(1, 10, 20)]

    with pytest.raises(ValueError, match="overlapping output write ranges"):
        stream_out_of_core(
            kernel_fn,
            chunks=bad_chunks,
            inputs={"x": x},
            outputs={"y": y},
            backend="cpu",
        )
    assert not called


def test_empty_domain_partition_and_stream() -> None:
    """Empty domain ``N=0`` produces 0 chunks, DECIDED fact, and zero-byte stats."""
    plan = partition_chunks(0, chunk_size=16)
    assert len(plan) == 0
    assert plan.fact.status == Status.DECIDED

    x = np.empty((0,), dtype=np.float64)
    y = np.empty((0,), dtype=np.float64)
    stats = stream_out_of_core(
        lambda x, y: None,
        inputs={"x": x},
        outputs={"y": y},
        backend="cpu",
    )
    assert stats.n_chunks == 0
    assert stats.total_h2d_bytes == 0
    assert stats.total_d2h_bytes == 0
    assert stats.partition_fact.status == Status.DECIDED


# }}}


# {{{ 3. Exact numerical parity (0.0 diff) on stencil, halo_indices & reductions


@pytest.mark.parametrize("ring_depth", [1, 2, 3])
@pytest.mark.parametrize("chunk_size", [7, 32, 100])
def test_cpu_halo_stencil_exact_zero_diff_parity(
    ring_depth: int, chunk_size: int
) -> None:
    """Multi-chunk 3-point stencil with halo achieves bit-exact (0.0 diff) parity."""
    rng = np.random.default_rng(2026 + ring_depth * 17 + chunk_size)
    n = 113
    x = rng.normal(size=(n,)).astype(np.float64)
    y = np.full_like(x, np.nan)
    expected = _ref_stencil_3pt(x)

    def stencil_py(x, y, left_halo):
        n_in = x.shape[0]
        for j in range(y.shape[0]):
            k = j + left_halo
            km1 = k - 1 if k > 0 else 0
            kp1 = k + 1 if k + 1 < n_in else n_in - 1
            y[j] = 0.25 * x[km1] + 0.5 * x[k] + 0.25 * x[kp1]

    stats = stream_out_of_core(
        stencil_py,
        chunk_size=chunk_size,
        halo=1,
        inputs={"x": x},
        outputs={"y": y},
        step_kwargs=lambda c: {"left_halo": c.left_halo},
        ring_depth=ring_depth,
        backend="cpu",
    )

    assert float(np.max(np.abs(y - expected))) == 0.0
    assert np.array_equal(y, expected)
    assert isinstance(stats, OutOfCoreStats)
    assert stats.backend == "cpu"
    assert stats.n_chunks == (n + chunk_size - 1) // chunk_size
    assert stats.total_d2h_bytes == n * 8
    assert stats.total_h2d_bytes > n * 8 or stats.n_chunks == 1
    assert stats.partition_fact.kind == "out-of-core-partition"
    assert stats.partition_fact.status == Status.DECIDED


def test_loopty_c_schedule_halo_stencil_exact_zero_diff() -> None:
    """Loopty compiled C ``Schedule`` runs out-of-core with exact 0.0 parity."""
    rng = np.random.default_rng(77)
    n = 157
    x = rng.normal(size=(n,)).astype(np.float64)
    y = np.zeros_like(x)
    expected = _ref_stencil_3pt(x)

    sched = Schedule(stencil_3pt_chunk, target="c")
    stats = stream_out_of_core(
        sched,
        chunk_size=29,
        halo=1,
        inputs={"x": x},
        outputs={"y": y},
        step_kwargs=lambda c: {"left_halo": np.int64(c.left_halo)},
        ring_depth=3,
        backend="cpu",
    )

    assert float(np.max(np.abs(y - expected))) == 0.0
    assert np.array_equal(y, expected)
    assert stats.n_chunks == 6


def test_irregular_halo_indices_morton_gather_exact_parity() -> None:
    """Explicit per-chunk ``halo_indices`` gather non-local neighbors bit-exactly."""
    rng = np.random.default_rng(1234)
    n = 64
    x = rng.normal(size=(n, 3)).astype(np.float64)
    y = np.zeros((n, 3), dtype=np.float64)

    # Each chunk reads two distant cyclic Morton partner indices as its halo.
    def halo_fn(cid: int, ws: int, we: int) -> tuple[int, ...]:
        return ((ws + 23) % n, (we + 41) % n)

    plan = partition_chunks(n, chunk_size=16, halo=0, halo_indices=halo_fn)
    assert plan.fact.provenance["has_halos"] is True

    def gather_kernel(x, x_halo, y):
        halo_mean = 0.5 * (x_halo[0] + x_halo[1])
        y[:] = x + halo_mean

    stats = stream_out_of_core(
        gather_kernel,
        chunks=plan,
        inputs={"x": x},
        halo_inputs={"x_halo": x},
        outputs={"y": y},
        backend="cpu",
    )

    expected = np.zeros_like(x)
    for c in plan:
        assert c.halo_indices is not None
        h = x[list(c.halo_indices)]
        expected[c.write_slice] = x[c.write_slice] + 0.5 * (h[0] + h[1])

    assert float(np.max(np.abs(y - expected))) == 0.0
    assert stats.total_h2d_bytes == (n + len(plan) * 2) * 3 * 8
    assert stats.total_d2h_bytes == n * 3 * 8


def test_multi_chunk_streaming_reduction_zero_diff() -> None:
    """Out-of-core reduction with fixed accumulator and no chunked D2H output."""
    rng = np.random.default_rng(999)
    n = 250
    a = rng.normal(size=(n,)).astype(np.float64)
    b = rng.normal(size=(n,)).astype(np.float64)
    partials = np.zeros((n,), dtype=np.float64)

    def dot_partials(a, b, partial):
        partial[:] = a * b

    stats = stream_out_of_core(
        dot_partials,
        chunk_size=37,
        inputs={"a": a, "b": b},
        outputs={"partial": partials},
        backend="cpu",
    )
    assert float(np.max(np.abs(partials - (a * b)))) == 0.0
    assert float(abs(np.sum(partials) - np.dot(a, b))) < 1e-13
    assert stats.total_h2d_bytes == 2 * n * 8
    assert stats.total_d2h_bytes == n * 8

    # Also test reduction-only mode (outputs=None, fixed accumulator mutated in-place).
    acc = np.zeros((1,), dtype=np.float64)

    def reduce_chunk(a, b, acc):
        acc[0] += float(np.sum(a * b))

    stats_red = stream_out_of_core(
        reduce_chunk,
        chunk_size=37,
        inputs={"a": a, "b": b},
        outputs=None,
        fixed_kwargs={"acc": acc},
        backend="cpu",
    )
    assert stats_red.total_d2h_bytes == 0
    assert abs(float(acc[0]) - float(np.sum(a * b))) < 1e-12


def test_lazy_generator_inputs_and_output_sink_never_materializes_all() -> None:
    """Lazy generator inputs are consumed chunk-by-chunk and sink receives in order."""
    n = 90
    chunk_size = 15
    plan = partition_chunks(n, chunk_size=chunk_size)
    produced: list[int] = []
    received_order: list[int] = []
    collected = np.zeros((n,), dtype=np.float64)

    def chunk_gen():
        for c in plan:
            produced.append(c.chunk_id)
            yield {"x": np.arange(c.write_start, c.write_end, dtype=np.float64)}

    def scale(x, y):
        # Verify generator has NOT been eagerly drained beyond current chunk.
        assert len(produced) <= len(received_order) + 1
        y[:] = 3.0 * x + 1.0

    def sink(chunk: ChunkSpec, outs: dict[str, np.ndarray]) -> None:
        received_order.append(chunk.chunk_id)
        collected[chunk.write_slice] = outs["y"]

    stats = stream_out_of_core(
        scale,
        chunks=plan,
        inputs=chunk_gen(),
        output_specs={"y": ((), np.float64)},
        output_sink=sink,
        ring_depth=3,
        max_vram_bytes=3 * (2 * chunk_size * 8),
        backend="cpu",
    )

    assert produced == list(range(len(plan)))
    assert received_order == list(range(len(plan)))
    expected = 3.0 * np.arange(n, dtype=np.float64) + 1.0
    assert float(np.max(np.abs(collected - expected))) == 0.0
    assert stats.peak_vram_bytes == 3 * (2 * chunk_size * 8)


# }}}


# {{{ 4. Disk-backed np.memmap out-of-core streaming with strict max_vram_bytes cap


def test_memmap_out_of_core_strict_vram_cap_and_zero_diff(tmp_path: Path) -> None:
    """Disk-backed ``np.memmap`` streams 2 MB dataset under a strict 64 KB cap."""
    n = 131_072  # 131,072 float64 = 1 MiB input + 1 MiB output = 2 MiB dataset
    in_path = tmp_path / "x.dat"
    out_path = tmp_path / "y.dat"

    x_mm = np.memmap(in_path, dtype=np.float64, mode="w+", shape=(n,))
    y_mm = np.memmap(out_path, dtype=np.float64, mode="w+", shape=(n,))

    rng = np.random.default_rng(4242)
    x_ref = rng.normal(size=(n,)).astype(np.float64)
    x_mm[:] = x_ref
    x_mm.flush()

    max_vram_bytes = 64 * 1024  # 64 KiB cap (32x smaller than 2 MiB dataset!)

    def stencil_vec(x, y, left_halo):
        n_in = x.shape[0]
        k = np.arange(y.shape[0], dtype=np.intp) + left_halo
        km1 = np.maximum(0, k - 1)
        kp1 = np.minimum(n_in - 1, k + 1)
        y[:] = 0.25 * x[km1] + 0.5 * x[k] + 0.25 * x[kp1]

    # Auto-sized chunks from max_vram_bytes with ring_depth=3 and halo=1
    stats = stream_out_of_core(
        stencil_vec,
        halo=1,
        inputs={"x": x_mm},
        outputs={"y": y_mm},
        step_kwargs=lambda c: {"left_halo": c.left_halo},
        ring_depth=3,
        max_vram_bytes=max_vram_bytes,
        backend="cpu",
    )
    y_mm.flush()

    assert stats.peak_vram_bytes <= max_vram_bytes
    assert stats.peak_vram_bytes < (x_mm.nbytes + y_mm.nbytes) // 16
    assert stats.n_chunks >= 32
    assert stats.total_d2h_bytes == n * 8
    assert stats.partition_fact.kind == "out-of-core-partition"
    assert stats.partition_fact.status == Status.DECIDED

    # Re-open from disk read-only and confirm bit-exact 0.0 diff against reference.
    y_disk = np.memmap(out_path, dtype=np.float64, mode="r", shape=(n,))
    expected = _ref_stencil_3pt(x_ref)
    assert float(np.max(np.abs(y_disk - expected))) == 0.0


def test_strict_vram_budget_exceeded_refuses_allocation() -> None:
    """Exceeding ``max_vram_bytes`` raises ``VRAMBudgetExceeded`` before allocating."""
    n = 1000
    x = np.arange(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)

    # chunk_size=200 -> 1600 B in + 1600 B out = 3200 B/slot -> 9600 B for ring=3.
    stream = OutOfCoreStream(
        lambda x, y: None,
        ring_depth=3,
        max_vram_bytes=4096,
        backend="cpu",
    )
    with pytest.raises(VRAMBudgetExceeded) as exc_info:
        stream.run(chunk_size=200, inputs={"x": x}, outputs={"y": y})
    assert isinstance(exc_info.value, MemoryError)
    assert isinstance(exc_info.value, ValueError)
    assert stream.allocated_vram_bytes == 0

    # Auto-sizing with impossible budget (< 1 element * ring_depth) also raises.
    with pytest.raises(VRAMBudgetExceeded):
        partition_chunks(
            100,
            halo=2,
            max_vram_bytes=32,
            input_bytes_per_element=8,
            output_bytes_per_element=8,
            ring_depth=3,
        )


# }}}


# {{{ 5. Deterministic 3-queue OpenCL & 3-stream CUDA event-DAG verification


class _FakeDevice:
    def __init__(self, dev_type: int = 4) -> None:
        self.type = dev_type


class _FakeContext:
    pass


class _FakeQueue:
    def __init__(self, context: _FakeContext, device: _FakeDevice, name: str) -> None:
        self.context = context
        self.device = device
        self.name = name
        self.flushes = 0

    def flush(self) -> None:
        self.flushes += 1


class _FakeProfile:
    def __init__(self, start_ns: int, end_ns: int) -> None:
        self.start = start_ns
        self.end = end_ns


class _FakeEvent:
    def __init__(
        self, label: str, *, start_ns: int | None = None, end_ns: int | None = None
    ) -> None:
        self.label = label
        if start_ns is not None and end_ns is not None:
            self.profile = _FakeProfile(start_ns, end_ns)

    def __repr__(self) -> str:
        return f"Event({self.label!r})"


class _FakeBuffer:
    def __init__(self, name: str, kind: str, slot: int, size: int) -> None:
        self.name = name
        self.kind = kind
        self.slot = slot
        self.size = size


class _FakeView:
    def __init__(self, buf: _FakeBuffer, shape: tuple[int, ...], dtype: Any) -> None:
        self.buf = buf
        self.shape = shape
        self.dtype = np.dtype(dtype)


class _RecordingOpenCLStream(OutOfCoreStream):
    """Subclass tracing exact 3-queue OpenCL event DAG without a physical GPU."""

    def __init__(self, *args, profile_stage_ns: int | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.profile_stage_ns = profile_stage_ns
        self.h2d_log: list[dict[str, Any]] = []
        self.d2h_log: list[dict[str, Any]] = []
        self.wait_log: list[list[Any]] = []
        self.marker_log: list[list[Any]] = []

    def _ensure_opencl_slots(self, in_req, out_req, fixed_vram_bytes) -> None:
        self._check_vram_budget(in_req, out_req, fixed_vram_bytes)
        for name, needed in in_req.items():
            cap = int(needed)
            if self._in_nbytes.get(name, 0) >= cap and name in self._in_slots:
                continue
            self._in_slots[name] = [
                _FakeBuffer(name, "in", s, max(1, cap)) for s in range(self._ring_depth)
            ]
            self._in_nbytes[name] = cap
        for name, needed in out_req.items():
            cap = int(needed)
            if self._out_nbytes.get(name, 0) >= cap and name in self._out_slots:
                continue
            self._out_slots[name] = [
                _FakeBuffer(name, "out", s, max(1, cap))
                for s in range(self._ring_depth)
            ]
            self._out_nbytes[name] = cap

    def _opencl_make_device_view(self, slot_buf, shape, dtype):
        return _FakeView(slot_buf, shape, dtype)

    def _opencl_enqueue_h2d(self, arg_name, slot_idx, host_arr, wait_for, prev_h2d):
        prof = (
            {"start_ns": 0, "end_ns": self.profile_stage_ns}
            if self.profile_stage_ns is not None
            else {}
        )
        ev = _FakeEvent(f"h2d_{len(self.h2d_log)}_{arg_name}_s{slot_idx}", **prof)
        self.h2d_log.append(
            {
                "arg": arg_name,
                "slot": slot_idx,
                "buf": self._in_slots[arg_name][slot_idx],
                "nbytes": host_arr.nbytes,
                "wait_for": list(wait_for),
                "event": ev,
            }
        )
        return ev

    def _opencl_enqueue_d2h(self, arg_name, slot_idx, host_dst, wait_for):
        prof = (
            {"start_ns": 0, "end_ns": self.profile_stage_ns}
            if self.profile_stage_ns is not None
            else {}
        )
        ev = _FakeEvent(f"d2h_{len(self.d2h_log)}_{arg_name}_s{slot_idx}", **prof)
        self.d2h_log.append(
            {
                "arg": arg_name,
                "slot": slot_idx,
                "buf": self._out_slots[arg_name][slot_idx],
                "nbytes": host_dst.nbytes,
                "wait_for": list(wait_for),
                "event": ev,
            }
        )
        return ev

    def _opencl_wait_events(self, events) -> None:
        self.wait_log.append(list(events))

    def _opencl_enqueue_marker(self, wait_for):
        ev = _FakeEvent("marker")
        self.marker_log.append(list(wait_for))
        return ev


class _RecordingOpenCLRunner:
    def __init__(self, *, profile_stage_ns: int | None = None) -> None:
        self.profile_stage_ns = profile_stage_ns
        self.launch_log: list[dict[str, Any]] = []

    def launch(self, queue, *, wait_for=None, **kwargs):
        step = len(self.launch_log)
        prof = (
            {"start_ns": 0, "end_ns": self.profile_stage_ns}
            if self.profile_stage_ns is not None
            else {}
        )
        ev = _FakeEvent(f"compute_{step}", **prof)
        self.launch_log.append(
            {
                "step": step,
                "queue": queue,
                "wait_for": list(wait_for) if wait_for else [],
                "kwargs": dict(kwargs),
                "event": ev,
            }
        )
        return ev


@pytest.mark.parametrize("ring_depth", [1, 2, 3, 4])
def test_opencl_3queue_event_dag_and_slot_reuse(ring_depth: int) -> None:
    """Verify exact 3-queue event DAG across ring depths 1..4:
    - ``H2D[c]`` waits on ``Compute[c - R]`` (for ``c >= R``)
    - ``Compute[c]`` waits on ``[H2D[c], D2H[c - R], Compute[c - 1]]``
    - ``D2H[c]`` waits on ``[Compute[c]]``
    """
    ctx = _FakeContext()
    gpu = _FakeDevice(dev_type=4)
    q_h2d = _FakeQueue(ctx, gpu, "h2d")
    q_comp = _FakeQueue(ctx, gpu, "compute")
    q_d2h = _FakeQueue(ctx, gpu, "d2h")
    runner = _RecordingOpenCLRunner()

    stream = _RecordingOpenCLStream(
        runner,
        backend="opencl",
        queue=q_comp,
        h2d_queue=q_h2d,
        d2h_queue=q_d2h,
        ring_depth=ring_depth,
    )

    n = 60
    chunk_size = 10
    n_chunks = 6
    x = np.arange(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    init_ev = _FakeEvent("init")

    stats = stream.run(
        chunk_size=chunk_size,
        inputs={"x": x},
        outputs={"y": y},
        wait_for=[init_ev],
    )

    assert stats.n_chunks == n_chunks
    assert stats.backend == "opencl"
    assert stats.ring_depth == ring_depth
    assert stats.total_h2d_bytes == n * 8
    assert stats.total_d2h_bytes == n * 8
    assert stats.peak_vram_bytes == ring_depth * (2 * chunk_size * 8)
    assert len(stream.h2d_log) == n_chunks
    assert len(runner.launch_log) == n_chunks
    assert len(stream.d2h_log) == n_chunks
    assert q_h2d.flushes == n_chunks
    assert q_comp.flushes == n_chunks
    assert q_d2h.flushes == n_chunks

    for c in range(n_chunks):
        s = c % ring_depth
        h2d = stream.h2d_log[c]
        comp = runner.launch_log[c]
        d2h = stream.d2h_log[c]

        assert h2d["slot"] == s
        assert d2h["slot"] == s
        assert comp["kwargs"]["x"].buf is stream._in_slots["x"][s]
        assert comp["kwargs"]["y"].buf is stream._out_slots["y"][s]

        # H2D[c] waits on Compute[c - R] (or init_ev for first R steps)
        if c < ring_depth:
            assert h2d["wait_for"] == [init_ev]
        else:
            assert h2d["wait_for"] == [runner.launch_log[c - ring_depth]["event"]]

        # Compute[c] waits on H2D[c], D2H[c - R] (for c >= R), and Compute[c - 1]
        expected_comp_wait = [h2d["event"]]
        if c == 0:
            expected_comp_wait.append(init_ev)
        if c >= ring_depth:
            expected_comp_wait.append(stream.d2h_log[c - ring_depth]["event"])
        if c > 0:
            expected_comp_wait.append(runner.launch_log[c - 1]["event"])
        assert comp["wait_for"] == expected_comp_wait

        # D2H[c] waits on Compute[c]
        assert d2h["wait_for"] == [comp["event"]]


def test_overlap_efficiency_roofline_telemetry() -> None:
    """Verify Roofline ``overlap_efficiency`` bounds and profiling event ingestion."""
    assert _compute_overlap_efficiency(30.0, 10.0, 10.0, 10.0, 3) == 0.0
    assert _compute_overlap_efficiency(10.0, 10.0, 10.0, 10.0, 3) == 1.0
    assert abs(_compute_overlap_efficiency(15.0, 10.0, 10.0, 10.0, 3) - 0.75) < 1e-12
    assert _compute_overlap_efficiency(10.0, 10.0, 10.0, 10.0, 1) == 0.0

    # Synthetic profiling events where each stage reports 5 ms GPU time while
    # host wall time is tiny (< 5 ms), demonstrating profiling telemetry pickup.
    ctx = _FakeContext()
    gpu = _FakeDevice(dev_type=4)
    q_h2d = _FakeQueue(ctx, gpu, "h2d")
    q_comp = _FakeQueue(ctx, gpu, "compute")
    q_d2h = _FakeQueue(ctx, gpu, "d2h")
    runner = _RecordingOpenCLRunner(profile_stage_ns=5_000_000)
    stream = _RecordingOpenCLStream(
        runner,
        backend="opencl",
        queue=q_comp,
        h2d_queue=q_h2d,
        d2h_queue=q_d2h,
        ring_depth=3,
        profile_stage_ns=5_000_000,
    )
    x = np.arange(40, dtype=np.float64)
    y = np.zeros(40, dtype=np.float64)
    stats = stream.run(chunk_size=10, inputs={"x": x}, outputs={"y": y})
    assert stats.h2d_ms == pytest.approx(20.0)
    assert stats.compute_ms == pytest.approx(20.0)
    assert stats.d2h_ms == pytest.approx(20.0)
    assert 0.0 < stats.overlap_efficiency <= 1.0
    assert stats.achieved_effective_gbs > 0.0


class _RecordingCudaStream(OutOfCoreStream):
    """Mock 3-stream CUDA subclass verifying exact CUDA event-chaining DAG."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.h2d_log: list[dict[str, Any]] = []
        self.launch_log: list[dict[str, Any]] = []
        self.d2h_log: list[dict[str, Any]] = []

    def _cuda_init_runtime(self):
        return None

    def _cuda_ensure_slots(self, in_req, out_req, fixed_vram_bytes) -> None:
        self._check_vram_budget(in_req, out_req, fixed_vram_bytes)
        for name, needed in in_req.items():
            cap = int(needed)
            self._in_slots[name] = [
                np.empty(max(1, cap), dtype=np.uint8)
                for _ in range(self._ring_depth)
            ]
            self._in_nbytes[name] = cap
        for name, needed in out_req.items():
            cap = int(needed)
            self._out_slots[name] = [
                np.empty(max(1, cap), dtype=np.uint8)
                for _ in range(self._ring_depth)
            ]
            self._out_nbytes[name] = cap

    def _cuda_sync_event(self, ev) -> None:
        return None

    def _cuda_enqueue_h2d(self, arg_name, slot_idx, host_arr, wait_for):
        ev = _FakeEvent(f"cuda_h2d_{len(self.h2d_log)}_s{slot_idx}")
        view = self._cuda_make_view(
            self._in_slots[arg_name][slot_idx], host_arr.shape, host_arr.dtype
        )
        np.copyto(view, host_arr)
        self.h2d_log.append(
            {"arg": arg_name, "slot": slot_idx, "wait_for": list(wait_for), "event": ev}
        )
        return ev

    def _cuda_launch(self, call_kwargs, wait_for, zero_views):
        ev = _FakeEvent(f"cuda_comp_{len(self.launch_log)}")
        for v in zero_views:
            v.fill(0)
        self._runner(**call_kwargs)
        self.launch_log.append({"wait_for": list(wait_for), "event": ev})
        return ev

    def _cuda_enqueue_d2h(self, arg_name, slot_idx, host_dst, wait_for):
        ev = _FakeEvent(f"cuda_d2h_{len(self.d2h_log)}_s{slot_idx}")
        view = self._cuda_make_view(
            self._out_slots[arg_name][slot_idx], host_dst.shape, host_dst.dtype
        )
        np.copyto(host_dst, view)
        self.d2h_log.append(
            {"arg": arg_name, "slot": slot_idx, "wait_for": list(wait_for), "event": ev}
        )
        return ev


def test_cuda_3stream_event_dag_and_exact_parity() -> None:
    """Verify CUDA 3-stream ring event-chaining DAG and 0.0 numerical parity."""
    rng = np.random.default_rng(314)
    n = 75
    x = rng.normal(size=(n,)).astype(np.float64)
    y = np.zeros_like(x)

    def scale_kernel(x, y):
        y[:] = 2.5 * x - 1.25

    stream = _RecordingCudaStream(scale_kernel, backend="cuda", ring_depth=3)
    stats = stream.run(chunk_size=15, inputs={"x": x}, outputs={"y": y})

    assert stats.backend == "cuda"
    assert stats.n_chunks == 5
    assert float(np.max(np.abs(y - (2.5 * x - 1.25)))) == 0.0
    # Verify slot reuse wait on chunk 3 (ring_depth=3):
    assert stream.h2d_log[3]["wait_for"] == [stream.launch_log[0]["event"]]
    assert stream.d2h_log[0]["event"] in stream.launch_log[3]["wait_for"]
    assert stream.d2h_log[3]["wait_for"] == [stream.launch_log[3]["event"]]


def test_lazy_slot_resize_preserves_ascending_output_sink_order() -> None:
    """Lazy slot resize at ``c > ring_depth`` drains ``output_sink`` in chunk order."""
    # ring_depth=3, 6 chunks; chunk 4 grows lazy input payload from 4 to 16 doubles.
    # At c=4, active slots hold chunks 1 (s=1), 2 (s=2), 3 (s=0).
    plan = partition_chunks(60, chunk_size=10)

    def lazy_loader(c: ChunkSpec) -> dict[str, np.ndarray]:
        sz = 16 if c.chunk_id >= 4 else 4
        return {"x": np.full((sz,), float(c.chunk_id), dtype=np.float64)}

    # 1. OpenCL 3-queue recording stream
    ctx = _FakeContext()
    gpu = _FakeDevice(dev_type=4)
    q_h2d = _FakeQueue(ctx, gpu, "h2d")
    q_comp = _FakeQueue(ctx, gpu, "compute")
    q_d2h = _FakeQueue(ctx, gpu, "d2h")
    ocl_runner = _RecordingOpenCLRunner()
    ocl_stream = _RecordingOpenCLStream(
        ocl_runner,
        backend="opencl",
        queue=q_comp,
        h2d_queue=q_h2d,
        d2h_queue=q_d2h,
        ring_depth=3,
    )
    ocl_order: list[int] = []
    ocl_stream.run(
        plan,
        inputs=lazy_loader,
        output_specs={"y": ((), np.float64)},
        output_sink=lambda c, _outs: ocl_order.append(c.chunk_id),
    )
    assert ocl_order == [0, 1, 2, 3, 4, 5]

    # 2. CUDA 3-stream recording stream
    cuda_order: list[int] = []
    cuda_stream = _RecordingCudaStream(
        lambda x, y: y.fill(float(x[0])),
        backend="cuda",
        ring_depth=3,
    )
    cuda_stream.run(
        plan,
        inputs=lazy_loader,
        output_specs={"y": ((), np.float64)},
        output_sink=lambda c, _outs: cuda_order.append(c.chunk_id),
    )
    assert cuda_order == [0, 1, 2, 3, 4, 5]


def test_unserialized_compute_chains_init_wait_without_h2d_events() -> None:
    """With ``serialize_compute=False`` and no H2D inputs, every chunk waits on init."""
    plan = partition_chunks(50, chunk_size=10)
    init_ev = _FakeEvent("init_fixed")

    # 1. OpenCL
    ctx = _FakeContext()
    gpu = _FakeDevice(dev_type=4)
    ocl_runner = _RecordingOpenCLRunner()
    ocl_stream = _RecordingOpenCLStream(
        ocl_runner,
        backend="opencl",
        queue=_FakeQueue(ctx, gpu, "comp"),
        h2d_queue=_FakeQueue(ctx, gpu, "h2d"),
        d2h_queue=_FakeQueue(ctx, gpu, "d2h"),
        ring_depth=3,
        serialize_compute=False,
    )
    y_ocl = np.zeros(50, dtype=np.float64)
    ocl_stream.run(plan, inputs=None, outputs={"y": y_ocl}, wait_for=[init_ev])
    assert len(ocl_runner.launch_log) == 5
    for c, rec in enumerate(ocl_runner.launch_log):
        assert init_ev in rec["wait_for"], f"OpenCL chunk {c} missed init_wait"

    # 2. CUDA
    cuda_stream = _RecordingCudaStream(
        lambda y: y.fill(1.0),
        backend="cuda",
        ring_depth=3,
        serialize_compute=False,
    )
    y_cuda = np.zeros(50, dtype=np.float64)
    cuda_stream.run(plan, inputs=None, outputs={"y": y_cuda}, wait_for=[init_ev])
    assert len(cuda_stream.launch_log) == 5
    for c, rec in enumerate(cuda_stream.launch_log):
        assert init_ev in rec["wait_for"], f"CUDA chunk {c} missed init_wait"
    assert float(np.max(np.abs(y_cuda - 1.0))) == 0.0


# }}}


# {{{ 6. Live OpenCL 3-queue PoCL execution + CPU parity


@pytest.mark.parametrize("ring_depth", [1, 2, 3])
@pytest.mark.parametrize("pinned", [False, True])
def test_live_opencl_3queue_stencil_parity_pocl(
    ring_depth: int, pinned: bool
) -> None:
    """Live PoCL 3-queue async event-chained stencil matches CPU & NumPy (0.0 diff)."""
    _cl, _ctx, q = _opencl_context_and_queue()

    rng = np.random.default_rng(500 + ring_depth * 11 + int(pinned))
    n = 139
    x = rng.normal(size=(n,)).astype(np.float64)
    y_ocl = np.full_like(x, np.nan)
    y_cpu = np.full_like(x, np.nan)
    expected = _ref_stencil_3pt(x)

    sched_ocl = Schedule(stencil_3pt_chunk, target="opencl").on_groups(
        stencil_3pt_chunk.j
    )
    stream_ocl = OutOfCoreStream(
        sched_ocl,
        backend="opencl",
        queue=q,
        ring_depth=ring_depth,
        pinned=pinned,
        profile=True,
        max_vram_bytes=16 * 1024,
    )

    if ring_depth > 1:
        assert stream_ocl.h2d_queue is not stream_ocl.compute_queue
        assert stream_ocl.d2h_queue is not stream_ocl.compute_queue
        assert stream_ocl.h2d_queue is not stream_ocl.d2h_queue
    else:
        assert stream_ocl.h2d_queue is stream_ocl.compute_queue
        assert stream_ocl.d2h_queue is stream_ocl.compute_queue

    stats_ocl = stream_ocl.run(
        chunk_size=24,
        halo=1,
        inputs={"x": x},
        outputs={"y": y_ocl},
        step_kwargs=lambda c: {"left_halo": np.int64(c.left_halo)},
    )

    sched_cpu = Schedule(stencil_3pt_chunk, target="c")
    stats_cpu = stream_out_of_core(
        sched_cpu,
        chunk_size=24,
        halo=1,
        inputs={"x": x},
        outputs={"y": y_cpu},
        step_kwargs=lambda c: {"left_halo": np.int64(c.left_halo)},
        ring_depth=ring_depth,
        backend="cpu",
    )

    assert float(np.max(np.abs(y_ocl - expected))) == 0.0
    assert float(np.max(np.abs(y_ocl - y_cpu))) == 0.0
    assert stats_ocl.backend == "opencl"
    assert stats_ocl.n_chunks == stats_cpu.n_chunks == 6
    assert stats_ocl.peak_vram_bytes <= 16 * 1024
    assert stats_ocl.total_d2h_bytes == n * 8
    assert stats_ocl.achieved_effective_gbs > 0.0
    assert 0.0 <= stats_ocl.overlap_efficiency <= 1.0
    assert stats_ocl.partition_fact.kind == "out-of-core-partition"
    assert stats_ocl.partition_fact.status == Status.DECIDED


def test_live_opencl_memmap_and_sink_pocl(tmp_path: Path) -> None:
    """Live PoCL 3-queue streaming over disk-backed ``np.memmap`` under VRAM cap."""
    _cl, _ctx, q = _opencl_context_and_queue()
    import pyopencl.array as cla

    n = 4096
    x_mm = np.memmap(tmp_path / "in.bin", dtype=np.float64, mode="w+", shape=(n,))
    y_mm = np.memmap(tmp_path / "out.bin", dtype=np.float64, mode="w+", shape=(n,))
    rng = np.random.default_rng(808)
    x_ref = rng.normal(size=(n,)).astype(np.float64)
    x_mm[:] = x_ref
    x_mm.flush()

    sched = Schedule(affine_scale_chunk, target="opencl").on_groups(
        affine_scale_chunk.i
    )
    max_vram = 12 * 1024  # 12 KiB cap vs 64 KiB total dataset
    sink_chunks: list[int] = []
    stats = stream_out_of_core(
        sched,
        inputs={"x": x_mm},
        outputs={"y": y_mm},
        output_sink=lambda c, _outs: sink_chunks.append(c.chunk_id),
        fixed_kwargs={"alpha": np.float64(1.75), "beta": np.float64(-0.5)},
        backend="opencl",
        queue=q,
        ring_depth=3,
        max_vram_bytes=max_vram,
    )
    y_mm.flush()

    # Exact 0.0 bit-for-bit parity vs single-shot whole-array OpenCL execution,
    # and within 1 ULP of NumPy (OpenCL C may contract alpha*x+beta to FMA).
    x_d = cla.to_device(q, x_ref)
    y_ref_d = cla.empty(q, (n,), dtype=np.float64)
    sched.launch(
        q, x=x_d, y=y_ref_d, alpha=np.float64(1.75), beta=np.float64(-0.5)
    ).wait()
    y_ref_ocl = y_ref_d.get()

    assert stats.peak_vram_bytes <= max_vram
    assert sink_chunks == list(range(stats.n_chunks))
    assert float(np.max(np.abs(y_mm - y_ref_ocl))) == 0.0
    assert float(np.max(np.abs(y_mm - (1.75 * x_ref - 0.5)))) < 1e-14


# }}}


# {{{ 7. Validation errors


def test_validation_errors() -> None:
    """Clear exceptions on invalid ring_depth, backend, queue context, or args."""
    with pytest.raises(ValueError, match="ring_depth"):
        OutOfCoreStream(lambda: None, ring_depth=0)
    with pytest.raises(TypeError, match="ring_depth"):
        OutOfCoreStream(lambda: None, ring_depth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown out-of-core backend"):
        OutOfCoreStream(lambda: None, backend="vulkan")
    with pytest.raises(TypeError, match="same OpenCL context"):
        ctx1, ctx2 = _FakeContext(), _FakeContext()
        q1 = _FakeQueue(ctx1, _FakeDevice(), "q1")
        q2 = _FakeQueue(ctx2, _FakeDevice(), "q2")
        OutOfCoreStream(_RecordingOpenCLRunner(), queue=q1, h2d_queue=q2)
    with pytest.raises(ValueError, match="does not match"):
        stream_out_of_core(
            lambda x, y: None,
            inputs={"x": np.zeros(10)},
            outputs={"y": np.zeros(12)},
            backend="cpu",
        )


# }}}
