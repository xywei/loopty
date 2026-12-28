"""Verified device exclusive and inclusive prefix scan (Blelloch + multi-block).

Generates ISL-verified (``0 REFUTED``) Loopty ``@kernel`` stages for:

- ``int32``, ``int64``, ``uint32``, ``uint64``, ``float32``, and ``float64``
- Workgroup-level Blelloch up-sweep / down-sweep in ``__local`` / ``__shared__``
- Multi-block parallel prefix scan (OpenMP parallel across blocks on Native-C;
  3-phase recursive parallel scan on OpenCL and CUDA)
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from loopty import (
    Arr,
    Fin,
    Schedule,
    decided_facts,
    dims,
    emit_code,
    kernel,
    local,
)
from loopty.backends.executor import LoopyExecutor
from loopty.backends.protocol import get_target_caps
from loopty.math import where

__all__ = [
    "SUPPORTED_SCAN_DTYPES",
    "ScanPlan",
    "ScanVerificationReport",
    "exclusive_scan",
    "inclusive_scan",
    "make_exclusive_scan",
    "make_inclusive_scan",
]

#: Element dtypes supported by :func:`exclusive_scan` and :func:`inclusive_scan`.
SUPPORTED_SCAN_DTYPES: tuple[type[np.generic], ...] = (
    np.int32,
    np.int64,
    np.uint32,
    np.uint64,
    np.float32,
    np.float64,
)

_ALLOWED_DTYPE_NAMES = frozenset(np.dtype(dt).name for dt in SUPPORTED_SCAN_DTYPES)


def _normalize_scan_dtype(dtype: Any) -> np.dtype:
    resolved = np.dtype(dtype)
    if resolved.name not in _ALLOWED_DTYPE_NAMES:
        supported = ", ".join(sorted(_ALLOWED_DTYPE_NAMES))
        raise TypeError(
            f"prefix scan supports {supported}, got {resolved}"
        )
    return resolved


def _validate_block_size(block_size: int) -> int:
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError(f"block_size must be an integer, got {block_size!r}")
    if block_size < 2 or (block_size & (block_size - 1)) != 0:
        raise ValueError(
            f"block_size must be a power of two >= 2, got {block_size}"
        )
    return block_size


@dataclass(frozen=True)
class ScanVerificationReport:
    """ISL verification summary for a :class:`ScanPlan`."""

    block_scan_facts: int
    add_offsets_facts: int
    refuted: int
    undecided: int


@functools.cache
def _build_scan_kernels(
    dtype_name: str, block_size: int, inclusive: bool
) -> tuple[Any, Any]:
    """Build and cache the ISL-verified Blelloch block scan and offset-add kernels."""
    dtype = np.dtype(dtype_name).type
    zero = dtype(0)
    b_size = int(block_size)
    half_b = b_size // 2
    saved_size = max(2, half_b)
    n_levels = int(math.log2(b_size))
    kind_tag = "inclusive" if inclusive else "exclusive"

    n, n_blocks = dims("n n_blocks")

    # Dynamically construct the Blelloch workgroup scan with unrolled tree levels
    # so every stride and index is statically affine and ISL proves 0 REFUTED.
    lines = [
        "@kernel",
        f"def blelloch_{kind_tag}_{dtype_name}_b{b_size}(",
        "    inp: Arr[Fin[n], dtype],",
        "    out: Arr[Fin[n], dtype],",
        "    block_sums: Arr[Fin[n_blocks], dtype],",
        "):",
        "    for b in block_sums.dom:",
        f"        buf = local(Fin[{b_size}], dtype, memory='local', init=None)",
        f"        saved = local(Fin[{saved_size}], dtype, memory='local', init=None)",
        f"        for t_load in Fin.loop({b_size}):",
        f"            g_load = b * {b_size} + t_load",
        "            if g_load < inp.dom.size:",
        "                buf[t_load] = inp[g_load]",
        "            else:",
        "                buf[t_load] = zero",
    ]
    for level in range(n_levels - 1):
        step = 1 << level
        stride = 2 * step
        active = b_size // stride
        t_var = f"t_up_{level}"
        lines.extend([
            f"        for {t_var} in Fin.loop({active}):",
            f"            buf[({t_var} + 1) * {stride} - 1] = (",
            f"                buf[({t_var} + 1) * {stride} - 1]",
            f"                + buf[({t_var} + 1) * {stride} - 1 - {step}]",
            "            )",
        ])
    lines.extend([
        "        for t_root_save in Fin.loop(2):",
        f"            saved[t_root_save] = buf[(t_root_save + 1) * {half_b} - 1]",
        "        for t_root_sum in Fin.loop(1):",
        "            block_sums[b + t_root_sum] = (",
        "                saved[t_root_sum] + saved[t_root_sum + 1]",
        "            )",
        "        for t_root_write in Fin.loop(2):",
        f"            buf[(t_root_write + 1) * {half_b} - 1] = where(",
        "                t_root_write == 0, zero, saved[0]",
        "            )",
    ])
    for level in range(n_levels - 2, -1, -1):
        step = 1 << level
        stride = 2 * step
        active = b_size // stride
        t_dn = f"t_dn_{level}"
        lines.extend([
            f"        for {t_dn} in Fin.loop({active}):",
            f"            saved[{t_dn}] = buf[({t_dn} + 1) * {stride} - 1 - {step}]",
            f"            buf[({t_dn} + 1) * {stride} - 1 - {step}] = (",
            f"                buf[({t_dn} + 1) * {stride} - 1]",
            "            )",
            f"            buf[({t_dn} + 1) * {stride} - 1] = (",
            f"                buf[({t_dn} + 1) * {stride} - 1] + saved[{t_dn}]",
            "            )",
        ])
    store_expr = "buf[t_store] + inp[g_store]" if inclusive else "buf[t_store]"
    lines.extend([
        f"        for t_store in Fin.loop({b_size}):",
        f"            g_store = b * {b_size} + t_store",
        "            if g_store < out.dom.size:",
        f"                out[g_store] = {store_expr}",
    ])

    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "dtype": dtype,
        "kernel": kernel,
        "local": local,
        "n": n,
        "n_blocks": n_blocks,
        "where": where,
        "zero": zero,
    }
    exec("\n".join(lines), ns)
    block_scan_knl = ns[f"blelloch_{kind_tag}_{dtype_name}_b{b_size}"]

    @kernel
    def add_offsets_knl(
        out: Arr[Fin[n], dtype],
        block_offsets: Arr[Fin[n_blocks], dtype],
    ):
        for g in out.dom:
            if g // b_size < block_offsets.dom.size:
                out[g] = out[g] + block_offsets[g // b_size]

    add_offsets_knl.__name__ = f"scan_add_offsets_{dtype_name}_b{b_size}"
    return block_scan_knl, add_offsets_knl


@dataclass(frozen=True)
class ScanPlan:
    """Verified multi-block Blelloch prefix scan plan."""

    dtype: np.dtype
    block_size: int
    inclusive: bool
    block_scan_kernel: Any
    add_offsets_kernel: Any

    def verify(self) -> ScanVerificationReport:
        """Verify both scan stages with ISL and assert ``0 REFUTED``."""
        f1 = decided_facts(self.block_scan_kernel.term)
        f2 = decided_facts(self.add_offsets_kernel.term)
        all_facts = [*f1, *f2]
        refuted = [f for f in all_facts if f.status.name == "REFUTED"]
        undecided = [f for f in all_facts if f.outcome.name == "UNDECIDED"]
        if refuted:
            raise AssertionError(
                f"ScanPlan verification found {len(refuted)} REFUTED facts: "
                f"{refuted[:3]}"
            )
        return ScanVerificationReport(
            block_scan_facts=len(f1),
            add_offsets_facts=len(f2),
            refuted=len(refuted),
            undecided=len(undecided),
        )

    @functools.cache
    def schedules(self, target: str = "c") -> tuple[Schedule, Schedule]:
        """Build checked schedules for ``target`` (``c``, ``opencl``, ``cuda``)."""
        bs_knl = self.block_scan_kernel
        ao_knl = self.add_offsets_kernel
        n_levels = int(math.log2(self.block_size))

        caps = get_target_caps(target)
        if not caps.is_gpu:
            s_block = Schedule(bs_knl, target=target)
            s_add = Schedule(ao_knl, target=target)
            if caps.host_callable and caps.supports_openmp:
                s_block = s_block.parallel(bs_knl.b)
                s_add = s_add.parallel(ao_knl.g)
            return s_block, s_add

        # OpenCL / CUDA: map block axis b -> g.0 and every intra-block axis -> l.0.
        s_block = Schedule(bs_knl, target=target).on_groups(bs_knl.b)
        local_inames = [
            "t_load",
            "t_root_save",
            "t_root_sum",
            "t_root_write",
            "t_store",
        ]
        for level in range(n_levels - 1):
            local_inames.append(f"t_up_{level}")
            local_inames.append(f"t_dn_{level}")
        s_block = s_block.on_items(
            *(getattr(bs_knl, iname) for iname in local_inames)
        )

        s_add = (
            Schedule(ao_knl, target=target)
            .split(ao_knl.g, self.block_size)
            .on_groups(ao_knl.g.outer)
            .on_items(ao_knl.g.inner)
        )
        return s_block, s_add

    def emit_code(self, target: str = "c") -> tuple[str, str]:
        """Emit generated device/host source code for both scan stages."""
        s_block, s_add = self.schedules(target=target)
        return emit_code(s_block), emit_code(s_add)

    def _run_stage_pair(
        self,
        arr: np.ndarray,
        *,
        target: str,
        queue: Any,
        s_block: Schedule | None,
        s_add: Schedule | None,
        exclusive_plan: ScanPlan,
    ) -> tuple[np.ndarray, Any]:
        """Recursively execute the 3-phase multi-block scan."""
        n = int(arr.shape[0])
        if n == 0:
            return np.empty((0,), dtype=self.dtype), self.dtype.type(0)
        b_size = self.block_size
        n_blocks = (n + b_size - 1) // b_size
        out = np.zeros(n, dtype=self.dtype)
        block_sums = np.zeros(n_blocks, dtype=self.dtype)

        if target == "native":
            out_arr = Arr.from_numpy(out)
            sums_arr = Arr.from_numpy(block_sums)
            self.block_scan_kernel(
                inp=Arr.from_numpy(arr), out=out_arr, block_sums=sums_arr
            )
            out = out_arr.numpy()
            block_sums = sums_arr.numpy()
        else:
            assert s_block is not None
            ex = LoopyExecutor(target=target, queue=queue)
            res = ex.run(
                s_block,
                inp=arr,
                out=out,
                block_sums=block_sums,
            )
            out = res["out"]
            block_sums = res["block_sums"]

        if n_blocks == 1:
            return out, self.dtype.type(block_sums[0])

        # Phase 2: recursively compute exclusive prefix sums of block_sums.
        excl_s_block, excl_s_add = (
            (None, None)
            if target == "native"
            else exclusive_plan.schedules(target=target)
        )
        block_offsets, total = exclusive_plan._run_stage_pair(
            block_sums,
            target=target,
            queue=queue,
            s_block=excl_s_block,
            s_add=excl_s_add,
            exclusive_plan=exclusive_plan,
        )

        # Phase 3: add block_offsets[g // B] to each element in parallel.
        if target == "native":
            out_arr = Arr.from_numpy(out)
            self.add_offsets_kernel(
                out=out_arr, block_offsets=Arr.from_numpy(block_offsets)
            )
            out = out_arr.numpy()
        else:
            assert s_add is not None
            ex = LoopyExecutor(target=target, queue=queue)
            res = ex.run(s_add, out=out, block_offsets=block_offsets)
            out = res["out"]

        return out, total

    def run(
        self,
        inp: Any,
        *,
        target: str = "native",
        queue: Any = None,
        return_total: bool = False,
    ) -> Any:
        """Execute the full multi-block scan on ``native``, ``c``, or ``opencl``."""
        arr = np.ascontiguousarray(
            inp.numpy() if isinstance(inp, Arr) else np.asarray(inp),
            dtype=self.dtype,
        )
        if arr.ndim != 1:
            raise ValueError(
                f"prefix scan expects a 1D array, got shape {arr.shape}"
            )
        exclusive_plan = (
            make_exclusive_scan(self.dtype, block_size=self.block_size)
            if self.inclusive
            else self
        )
        s_block, s_add = (
            (None, None) if target == "native" else self.schedules(target=target)
        )
        out, total = self._run_stage_pair(
            arr,
            target=target,
            queue=queue,
            s_block=s_block,
            s_add=s_add,
            exclusive_plan=exclusive_plan,
        )
        return (out, total) if return_total else out

    def check_contract(
        self,
        inp: Any,
        out: Any,
        total: Any | None = None,
        *,
        rtol: float = 1e-5,
        atol: float = 1e-6,
    ) -> None:
        """Assert the mathematical prefix-scan contract on ``(inp, out, total)``."""
        a = np.asarray(inp.numpy() if isinstance(inp, Arr) else inp, dtype=self.dtype)
        y = np.asarray(out.numpy() if isinstance(out, Arr) else out, dtype=self.dtype)
        assert a.shape == y.shape and a.ndim == 1
        n = len(a)
        if n == 0:
            if total is not None:
                assert total == self.dtype.type(0)
            return
        if self.dtype.kind in "iu":
            if self.inclusive:
                assert y[0] == a[0]
                if n > 1:
                    np.testing.assert_array_equal(y[1:], y[:-1] + a[1:])
                if total is not None:
                    assert total == y[-1]
            else:
                assert y[0] == self.dtype.type(0)
                if n > 1:
                    np.testing.assert_array_equal(y[1:], y[:-1] + a[:-1])
                if total is not None:
                    assert total == y[-1] + a[-1]
        else:
            ref_inc = np.cumsum(a.astype(np.float64))
            ref = ref_inc if self.inclusive else np.concatenate(([0.0], ref_inc[:-1]))
            np.testing.assert_allclose(y, ref.astype(self.dtype), rtol=rtol, atol=atol)
            if total is not None:
                np.testing.assert_allclose(
                    total, self.dtype.type(ref_inc[-1]), rtol=rtol, atol=atol
                )


def make_exclusive_scan(
    dtype: Any = np.int32, *, block_size: int = 256
) -> ScanPlan:
    """Create a verified Blelloch exclusive prefix-scan plan for ``dtype``."""
    resolved = _normalize_scan_dtype(dtype)
    b_size = _validate_block_size(block_size)
    bs_knl, ao_knl = _build_scan_kernels(resolved.name, b_size, False)
    return ScanPlan(
        dtype=resolved,
        block_size=b_size,
        inclusive=False,
        block_scan_kernel=bs_knl,
        add_offsets_kernel=ao_knl,
    )


def make_inclusive_scan(
    dtype: Any = np.int32, *, block_size: int = 256
) -> ScanPlan:
    """Create a verified Blelloch inclusive prefix-scan plan for ``dtype``."""
    resolved = _normalize_scan_dtype(dtype)
    b_size = _validate_block_size(block_size)
    bs_knl, ao_knl = _build_scan_kernels(resolved.name, b_size, True)
    return ScanPlan(
        dtype=resolved,
        block_size=b_size,
        inclusive=True,
        block_scan_kernel=bs_knl,
        add_offsets_kernel=ao_knl,
    )


def exclusive_scan(
    inp: Any,
    *,
    block_size: int = 256,
    target: str = "native",
    queue: Any = None,
    return_total: bool = False,
) -> Any:
    """Compute the verified device exclusive prefix sum of 1D array ``inp``.

    Satisfies ``out[0] == 0`` and ``out[i + 1] == out[i] + inp[i]`` with
    optional total sum return (``return_total=True``).
    """
    arr = inp.numpy() if isinstance(inp, Arr) else np.asarray(inp)
    plan = make_exclusive_scan(arr.dtype, block_size=block_size)
    return plan.run(arr, target=target, queue=queue, return_total=return_total)


def inclusive_scan(
    inp: Any,
    *,
    block_size: int = 256,
    target: str = "native",
    queue: Any = None,
    return_total: bool = False,
) -> Any:
    """Compute the verified device inclusive prefix sum of 1D array ``inp``.

    Satisfies ``out[0] == inp[0]`` and ``out[i + 1] == out[i] + inp[i + 1]``
    with optional total sum return (``return_total=True``).
    """
    arr = inp.numpy() if isinstance(inp, Arr) else np.asarray(inp)
    plan = make_inclusive_scan(arr.dtype, block_size=block_size)
    return plan.run(arr, target=target, queue=queue, return_total=return_total)
