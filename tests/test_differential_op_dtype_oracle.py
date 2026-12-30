# SPDX-License-Identifier: MIT
"""Exhaustive op x dtype x edge-value differential oracle, ASan/UBSan, and MPI tests.

Verifies semantic preservation across EVERY Loopty execution path:
``Python/NumPy == ir.interpret == compile() (loopy) == compile(backend="lir")
== optimize_lir().compile() == compile("aot_native")`` plus an explicit
``-fsanitize=undefined,address -fno-sanitize-recover=undefined`` C99 pass and
non-zero sentinel ``distribute_mpi`` 1/2/3-rank parity tests.
"""

from __future__ import annotations

import functools
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import loopty
from loopty import Arr, Dim, Fin, Schedule, kernel, reduce_max, reduce_min, reduce_sum
from loopty.backends.aot import AOTKernelSpec, build_library
from loopty.ir.contract import resolve_sizes
from loopty.math import (
    bit_and,
    bit_or,
    bit_xor,
    cast,
    ceil,
    cos,
    exp,
    floor,
    fmax,
    fmin,
    log,
    lshift,
    rint,
    rshift,
    sin,
    sqrt,
    where,
)
from loopty.pipeline.mpi import LoopbackMPIComm, MPIPartitionError
from loopty.testing import (
    BackendMismatchError,
    SanitizerBatchCase,
    SanitizerViolationError,
    _compare_outputs,
    check_backends_agree,
    check_mpi_sentinel_agreement,
    make_sentinel_array,
    probe_sanitizer_support,
    run_c_batch_under_sanitizer,
    run_c_under_sanitizer,
)

n = Dim("n")

SIGNED_INT_DTYPES: tuple[type, ...] = (np.int8, np.int16, np.int32, np.int64)
UNSIGNED_INT_DTYPES: tuple[type, ...] = (np.uint8, np.uint16, np.uint32, np.uint64)
ALL_INT_DTYPES: tuple[type, ...] = SIGNED_INT_DTYPES + UNSIGNED_INT_DTYPES
FLOAT_DTYPES: tuple[type, ...] = (np.float32, np.float64)
ALL_DTYPES: tuple[type, ...] = ALL_INT_DTYPES + FLOAT_DTYPES

_IN_PROCESS_BACKENDS: tuple[str, ...] = (
    "python",
    "interpret",
    "loopy",
    "lir",
    "optimize_lir",
)


def _vectors_for_dtype(dt: type) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return equal-length ``(x_edge, a_arith, b_arith)`` adversarial vectors."""
    if dt is np.int8:
        info = np.iinfo(dt)
        x = np.array([info.min + 1, -100, -7, -1, 0, 1, 7, 100, info.max], dtype=dt)
        a = np.array([-10, -7, -5, -1, 0, 1, 5, 7, 10], dtype=dt)
        b = np.array([-5, 3, -3, -1, 2, -2, 3, -7, 5], dtype=dt)
        return x, a, b
    if dt in SIGNED_INT_DTYPES:
        info = np.iinfo(dt)
        x = np.array([info.min + 1, -100, -7, -1, 0, 1, 7, 100, info.max], dtype=dt)
        a = np.array([-1000, -100, -7, -1, 0, 1, 7, 100, 1000], dtype=dt)
        b = np.array([-7, 3, -3, 2, -2, 3, -7, 11, -13], dtype=dt)
        return x, a, b
    if dt is np.uint8:
        x = np.array([0, 1, 7, 127, 128, 200, 254, 255], dtype=dt)
        a = np.array([0, 1, 127, 128, 200, 255, 5, 199], dtype=dt)
        b = np.array([1, 2, 128, 129, 200, 255, 10, 100], dtype=dt)
        return x, a, b
    if dt in UNSIGNED_INT_DTYPES:
        hi = int(np.iinfo(dt).max)
        mid = hi // 2
        x = np.array([0, 1, 7, 127, 128, 200, 255, mid, mid + 1, hi - 1, hi], dtype=dt)
        a = np.array(
            [0, 1, 127, 128, 200, 255, mid, mid + 1, hi - 2, hi - 1, hi], dtype=dt
        )
        b = np.array([1, 2, 128, 129, 200, 255, 3, 3, 7, 7, 2], dtype=dt)
        return x, a, b
    x = np.array([-4.0, -2.5, -0.5, -0.1, -0.0, 0.0, 0.1, 0.5, 2.5, 4.0], dtype=dt)
    xp = np.array([0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5, 4.0, 9.0], dtype=dt)
    b = np.array([3.0, 0.1, 3.0, -0.5, 2.0, -2.0, 0.5, -0.5, 0.1, -3.0], dtype=dt)
    return x, xp, b


def _float_tols(dt: type) -> tuple[float, float]:
    return (1e-5, 1e-6) if dt is np.float32 else (1e-12, 1e-12)


@functools.cache
def _build_int_ops_entry(dt: type) -> tuple[Any, Schedule, dict[str, Any]]:
    """Build & cache one 2D-packed kernel covering EVERY integer op for *dt*."""
    x, a, b = _vectors_for_dtype(dt)
    bits = np.dtype(dt).itemsize * 8
    is_signed = dt in SIGNED_INT_DTYPES
    mask = dt(-1) if is_signed else dt(np.iinfo(dt).max)
    shifts = [s for s in (0, 1, 7, 15, 31, 62, 63) if s < bits]
    sv = np.array([shifts[i % len(shifts)] for i in range(x.size)], dtype=dt)
    padded = (shifts + [shifts[-1]] * 7)[:7]
    sh0, sh1, sh2, sh3, sh4, sh5, sh6 = (dt(s) for s in padded)

    if is_signed:

        @kernel
        def k_ops(
            x: Arr[Fin[n], dt],
            a: Arr[Fin[n], dt],
            b: Arr[Fin[n], dt],
            sv: Arr[Fin[n], dt],
            out: Arr[Fin[36], Fin[n], dt],
        ):
            for i in x.dom:
                out[0, i] = abs(x[i])
                out[1, i] = -x[i]
                out[2, i] = bit_xor(x[i], mask)
                out[3, i] = a[i] + b[i]
                out[4, i] = a[i] - b[i]
                out[5, i] = a[i] * b[i]
                out[6, i] = a[i] // b[i]
                out[7, i] = a[i] % b[i]
                out[8, i] = min(a[i], b[i])
                out[9, i] = max(a[i], b[i])
                out[10, i] = bit_and(x[i], a[i])
                out[11, i] = bit_or(x[i], a[i])
                out[12, i] = bit_xor(x[i], a[i])
                out[13, i] = rshift(x[i], sh0)
                out[14, i] = rshift(x[i], sh1)
                out[15, i] = rshift(x[i], sh2)
                out[16, i] = rshift(x[i], sh3)
                out[17, i] = rshift(x[i], sh4)
                out[18, i] = rshift(x[i], sh5)
                out[19, i] = rshift(x[i], sh6)
                out[20, i] = lshift(x[i], sh0)
                out[21, i] = lshift(x[i], sh1)
                out[22, i] = lshift(x[i], sh2)
                out[23, i] = lshift(x[i], sh3)
                out[24, i] = lshift(x[i], sh4)
                out[25, i] = lshift(x[i], sh5)
                out[26, i] = lshift(x[i], sh6)
                out[27, i] = lshift(x[i], sv[i])
                out[28, i] = rshift(x[i], sv[i])
                out[29, i] = where(a[i] < b[i], a[i], b[i])
                out[30, i] = where(a[i] <= b[i], a[i], b[i])
                out[31, i] = where(a[i] > b[i], a[i], b[i])
                out[32, i] = where(a[i] >= b[i], a[i], b[i])
                out[33, i] = where(a[i] == b[i], a[i], b[i])
                out[34, i] = where(a[i] != b[i], a[i], b[i])
                out[35, i] = where(~(a[i] < b[i]) & (a[i] != b[i]), a[i], b[i])

        n_rows = 36
    else:

        @kernel
        def k_ops(
            x: Arr[Fin[n], dt],
            a: Arr[Fin[n], dt],
            b: Arr[Fin[n], dt],
            sv: Arr[Fin[n], dt],
            out: Arr[Fin[35], Fin[n], dt],
        ):
            for i in x.dom:
                out[0, i] = abs(x[i])
                out[1, i] = bit_xor(x[i], mask)
                out[2, i] = a[i] + b[i]
                out[3, i] = a[i] - b[i]
                out[4, i] = a[i] * b[i]
                out[5, i] = a[i] // b[i]
                out[6, i] = a[i] % b[i]
                out[7, i] = min(a[i], b[i])
                out[8, i] = max(a[i], b[i])
                out[9, i] = bit_and(x[i], a[i])
                out[10, i] = bit_or(x[i], a[i])
                out[11, i] = bit_xor(x[i], a[i])
                out[12, i] = rshift(x[i], sh0)
                out[13, i] = rshift(x[i], sh1)
                out[14, i] = rshift(x[i], sh2)
                out[15, i] = rshift(x[i], sh3)
                out[16, i] = rshift(x[i], sh4)
                out[17, i] = rshift(x[i], sh5)
                out[18, i] = rshift(x[i], sh6)
                out[19, i] = lshift(x[i], sh0)
                out[20, i] = lshift(x[i], sh1)
                out[21, i] = lshift(x[i], sh2)
                out[22, i] = lshift(x[i], sh3)
                out[23, i] = lshift(x[i], sh4)
                out[24, i] = lshift(x[i], sh5)
                out[25, i] = lshift(x[i], sh6)
                out[26, i] = lshift(x[i], sv[i])
                out[27, i] = rshift(x[i], sv[i])
                out[28, i] = where(a[i] < b[i], a[i], b[i])
                out[29, i] = where(a[i] <= b[i], a[i], b[i])
                out[30, i] = where(a[i] > b[i], a[i], b[i])
                out[31, i] = where(a[i] >= b[i], a[i], b[i])
                out[32, i] = where(a[i] == b[i], a[i], b[i])
                out[33, i] = where(a[i] != b[i], a[i], b[i])
                out[34, i] = where(~(a[i] < b[i]) & (a[i] != b[i]), a[i], b[i])

        n_rows = 35

    k_ops.__name__ = f"k_ops_{dt.__name__}"
    inputs: dict[str, Any] = {
        "x": x,
        "a": a,
        "b": b,
        "sv": sv,
        "out": make_sentinel_array((n_rows, x.shape[0]), dt, seed=0),
    }
    return k_ops, Schedule(k_ops), inputs


@functools.cache
def _build_float_ops_entry(dt: type) -> tuple[Any, Schedule, dict[str, Any]]:
    """Build & cache one 2D-packed kernel covering EVERY float op for *dt*."""
    x, xp, b = _vectors_for_dtype(dt)

    @kernel
    def k_fops(
        x: Arr[Fin[n], dt],
        xp: Arr[Fin[n], dt],
        b: Arr[Fin[n], dt],
        out: Arr[Fin[27], Fin[n], dt],
    ):
        for i in x.dom:
            out[0, i] = abs(x[i])
            out[1, i] = -x[i]
            out[2, i] = sqrt(xp[i])
            out[3, i] = exp(x[i])
            out[4, i] = log(xp[i])
            out[5, i] = sin(x[i])
            out[6, i] = cos(x[i])
            out[7, i] = floor(x[i])
            out[8, i] = ceil(x[i])
            out[9, i] = rint(x[i])
            out[10, i] = x[i] + b[i]
            out[11, i] = x[i] - b[i]
            out[12, i] = x[i] * b[i]
            out[13, i] = x[i] / b[i]
            out[14, i] = x[i] // b[i]
            out[15, i] = x[i] % b[i]
            out[16, i] = min(x[i], b[i])
            out[17, i] = max(x[i], b[i])
            out[18, i] = fmin(x[i], b[i])
            out[19, i] = fmax(x[i], b[i])
            out[20, i] = where(x[i] < b[i], x[i], b[i])
            out[21, i] = where(x[i] <= b[i], x[i], b[i])
            out[22, i] = where(x[i] > b[i], x[i], b[i])
            out[23, i] = where(x[i] >= b[i], x[i], b[i])
            out[24, i] = where(x[i] == b[i], x[i], b[i])
            out[25, i] = where(x[i] != b[i], x[i], b[i])
            out[26, i] = where(~(x[i] < b[i]) & (x[i] != b[i]), x[i], b[i])

    k_fops.__name__ = f"k_ops_{dt.__name__}"
    inputs: dict[str, Any] = {
        "x": x,
        "xp": xp,
        "b": b,
        "out": make_sentinel_array((27, x.shape[0]), dt, seed=0),
    }
    return k_fops, Schedule(k_fops), inputs


@functools.cache
def _build_cast_group_entry(group: int) -> tuple[Any, Schedule, dict[str, Any]]:
    """Build & cache a 5x10 dtype-cast kernel (2 groups = all 10x10 pairs)."""
    src_dts = ALL_DTYPES[:5] if group == 0 else ALL_DTYPES[5:]
    s0, s1, s2, s3, s4 = src_dts

    @kernel
    def k_cast_grp(
        x0: Arr[Fin[n], s0],
        x1: Arr[Fin[n], s1],
        x2: Arr[Fin[n], s2],
        x3: Arr[Fin[n], s3],
        x4: Arr[Fin[n], s4],
        o_i8: Arr[Fin[5], Fin[n], np.int8],
        o_i16: Arr[Fin[5], Fin[n], np.int16],
        o_i32: Arr[Fin[5], Fin[n], np.int32],
        o_i64: Arr[Fin[5], Fin[n], np.int64],
        o_u8: Arr[Fin[5], Fin[n], np.uint8],
        o_u16: Arr[Fin[5], Fin[n], np.uint16],
        o_u32: Arr[Fin[5], Fin[n], np.uint32],
        o_u64: Arr[Fin[5], Fin[n], np.uint64],
        o_f32: Arr[Fin[5], Fin[n], np.float32],
        o_f64: Arr[Fin[5], Fin[n], np.float64],
    ):
        for i in x0.dom:
            o_i8[0, i] = cast(x0[i], np.int8(0))
            o_i8[1, i] = cast(x1[i], np.int8(0))
            o_i8[2, i] = cast(x2[i], np.int8(0))
            o_i8[3, i] = cast(x3[i], np.int8(0))
            o_i8[4, i] = cast(x4[i], np.int8(0))
            o_i16[0, i] = cast(x0[i], np.int16(0))
            o_i16[1, i] = cast(x1[i], np.int16(0))
            o_i16[2, i] = cast(x2[i], np.int16(0))
            o_i16[3, i] = cast(x3[i], np.int16(0))
            o_i16[4, i] = cast(x4[i], np.int16(0))
            o_i32[0, i] = cast(x0[i], np.int32(0))
            o_i32[1, i] = cast(x1[i], np.int32(0))
            o_i32[2, i] = cast(x2[i], np.int32(0))
            o_i32[3, i] = cast(x3[i], np.int32(0))
            o_i32[4, i] = cast(x4[i], np.int32(0))
            o_i64[0, i] = cast(x0[i], np.int64(0))
            o_i64[1, i] = cast(x1[i], np.int64(0))
            o_i64[2, i] = cast(x2[i], np.int64(0))
            o_i64[3, i] = cast(x3[i], np.int64(0))
            o_i64[4, i] = cast(x4[i], np.int64(0))
            o_u8[0, i] = cast(x0[i], np.uint8(0))
            o_u8[1, i] = cast(x1[i], np.uint8(0))
            o_u8[2, i] = cast(x2[i], np.uint8(0))
            o_u8[3, i] = cast(x3[i], np.uint8(0))
            o_u8[4, i] = cast(x4[i], np.uint8(0))
            o_u16[0, i] = cast(x0[i], np.uint16(0))
            o_u16[1, i] = cast(x1[i], np.uint16(0))
            o_u16[2, i] = cast(x2[i], np.uint16(0))
            o_u16[3, i] = cast(x3[i], np.uint16(0))
            o_u16[4, i] = cast(x4[i], np.uint16(0))
            o_u32[0, i] = cast(x0[i], np.uint32(0))
            o_u32[1, i] = cast(x1[i], np.uint32(0))
            o_u32[2, i] = cast(x2[i], np.uint32(0))
            o_u32[3, i] = cast(x3[i], np.uint32(0))
            o_u32[4, i] = cast(x4[i], np.uint32(0))
            o_u64[0, i] = cast(x0[i], np.uint64(0))
            o_u64[1, i] = cast(x1[i], np.uint64(0))
            o_u64[2, i] = cast(x2[i], np.uint64(0))
            o_u64[3, i] = cast(x3[i], np.uint64(0))
            o_u64[4, i] = cast(x4[i], np.uint64(0))
            o_f32[0, i] = cast(x0[i], np.float32(0.0))
            o_f32[1, i] = cast(x1[i], np.float32(0.0))
            o_f32[2, i] = cast(x2[i], np.float32(0.0))
            o_f32[3, i] = cast(x3[i], np.float32(0.0))
            o_f32[4, i] = cast(x4[i], np.float32(0.0))
            o_f64[0, i] = cast(x0[i], np.float64(0.0))
            o_f64[1, i] = cast(x1[i], np.float64(0.0))
            o_f64[2, i] = cast(x2[i], np.float64(0.0))
            o_f64[3, i] = cast(x3[i], np.float64(0.0))
            o_f64[4, i] = cast(x4[i], np.float64(0.0))

    k_cast_grp.__name__ = f"k_cast_grp{group}"
    vals = [0, 1, 7, 42, 127]
    inputs: dict[str, Any] = {
        "x0": np.array(vals, dtype=s0),
        "x1": np.array(vals, dtype=s1),
        "x2": np.array(vals, dtype=s2),
        "x3": np.array(vals, dtype=s3),
        "x4": np.array(vals, dtype=s4),
        "o_i8": make_sentinel_array((5, 5), np.int8, seed=0),
        "o_i16": make_sentinel_array((5, 5), np.int16, seed=1),
        "o_i32": make_sentinel_array((5, 5), np.int32, seed=2),
        "o_i64": make_sentinel_array((5, 5), np.int64, seed=3),
        "o_u8": make_sentinel_array((5, 5), np.uint8, seed=4),
        "o_u16": make_sentinel_array((5, 5), np.uint16, seed=5),
        "o_u32": make_sentinel_array((5, 5), np.uint32, seed=6),
        "o_u64": make_sentinel_array((5, 5), np.uint64, seed=7),
        "o_f32": make_sentinel_array((5, 5), np.float32, seed=8),
        "o_f64": make_sentinel_array((5, 5), np.float64, seed=9),
    }
    return k_cast_grp, Schedule(k_cast_grp), inputs


@functools.cache
def _build_if_entry(dt: type) -> tuple[Any, Schedule, dict[str, Any]]:
    """Build & cache a focused ``if / else`` statement kernel for *dt*."""
    _x, a, b = _vectors_for_dtype(dt)

    @kernel
    def k_if(a: Arr[Fin[n], dt], b: Arr[Fin[n], dt], y: Arr[Fin[n], dt]):
        for i in a.dom:
            if a[i] < b[i]:
                y[i] = a[i]
            else:
                y[i] = b[i]

    k_if.__name__ = f"k_if_{dt.__name__}"
    inputs: dict[str, Any] = {
        "a": a,
        "b": b,
        "y": make_sentinel_array(a.shape, dt, seed=0),
    }
    return k_if, Schedule(k_if), inputs


@functools.cache
def _build_wrap_entry(dt: type) -> tuple[Any, Schedule, dict[str, Any]]:
    """Build narrow unsigned wraparound kernel (``+``, ``-``, ``*``, ``lshift``)."""
    x = np.array([0, 1, 127, 128, 200, 255], dtype=dt)
    c200 = dt(200)
    c1 = dt(1)

    @kernel
    def k_wrap(x: Arr[Fin[n], dt], out: Arr[Fin[4], Fin[n], np.int64]):
        for i in x.dom:
            out[0, i] = cast(x[i] + x[i], np.int64(0))
            out[1, i] = cast(x[i] - c200, np.int64(0))
            out[2, i] = cast(x[i] * c200, np.int64(0))
            out[3, i] = cast(lshift(x[i], c1), np.int64(0))

    k_wrap.__name__ = f"k_wrap_{dt.__name__}"
    inputs: dict[str, Any] = {
        "x": x,
        "out": make_sentinel_array((4, x.shape[0]), np.int64, seed=0),
    }
    return k_wrap, Schedule(k_wrap), inputs


@functools.cache
def _build_u64_red_entry() -> tuple[Any, Schedule, dict[str, Any]]:
    """Build high-bit ``uint64`` ``reduce_min`` / ``reduce_max`` kernel."""
    x = np.array([10, (1 << 63) + 5, (1 << 64) - 1, 5], dtype=np.uint64)

    @kernel
    def k_u64_red(x: Arr[Fin[n], np.uint64], out: Arr[Fin[2], np.uint64]):
        if x.dom.size > 0:
            out[0] = reduce_min(x[i] for i in x.dom)
            out[1] = reduce_max(x[i] for i in x.dom)

    inputs: dict[str, Any] = {
        "x": x,
        "out": make_sentinel_array((2,), np.uint64, seed=0),
    }
    return k_u64_red, Schedule(k_u64_red), inputs


@functools.cache
def _build_int_min_divmod_entry(dt: type) -> tuple[Any, Schedule, dict[str, Any]]:
    """Build ``INT_MIN`` safe ``//`` and ``%`` kernel."""
    info = np.iinfo(dt)
    a = np.array([info.min, info.min + 1, -7, -1, 0, 1, 7, info.max], dtype=dt)
    b = np.array([2, -3, 3, -2, 3, -3, -3, 2], dtype=dt)

    @kernel
    def k_imin(
        a: Arr[Fin[n], dt],
        b: Arr[Fin[n], dt],
        out: Arr[Fin[2], Fin[n], dt],
    ):
        for i in a.dom:
            out[0, i] = a[i] // b[i]
            out[1, i] = a[i] % b[i]

    k_imin.__name__ = f"k_imin_{dt.__name__}"
    inputs: dict[str, Any] = {
        "a": a,
        "b": b,
        "out": make_sentinel_array((2, a.shape[0]), dt, seed=0),
    }
    return k_imin, Schedule(k_imin), inputs


_MIXED_INT_PAIRS: tuple[tuple[type, type], ...] = (
    (np.uint8, np.int8),
    (np.int8, np.uint16),
    (np.uint16, np.int16),
    (np.uint8, np.int16),
    (np.uint8, np.int32),
    (np.uint32, np.int32),
    (np.uint32, np.int8),
    (np.int32, np.int64),
    (np.uint8, np.int64),
    (np.uint32, np.int64),
    (np.int8, np.int32),
)


@functools.cache
def _build_mixed_int_entry(
    da: type, db: type
) -> tuple[Any, Schedule, dict[str, Any]]:
    """Build a 2D-packed mixed-integer `(da, db)` differential oracle kernel."""
    if da is np.int8 and db is np.uint16:
        a = np.array([100, -3, 7, 127], dtype=da)
        b = np.array([1000, 5, 200, 1], dtype=db)
        s = np.array([1, 5, 8, 12], dtype=db)
    elif da is np.int32 and db is np.int64:
        a = np.array([1, 200, -7, 100], dtype=da)
        b = np.array([-3, 5, 100, -1], dtype=db)
        s = np.array([40, 5, 31, 9], dtype=db)
    elif da is np.uint8 and db is np.int64:
        a = np.array([100, 200, 7, 255], dtype=da)
        b = np.array([-3, 5, 100, -1], dtype=db)
        s = np.array([5, 1, 31, 9], dtype=db)
    else:
        a_raw = (
            [200, 7, 100, 255]
            if np.issubdtype(da, np.unsignedinteger)
            else [100, -7, 7, -1]
        )
        b_raw = (
            [3, 5, 100, 1]
            if np.issubdtype(db, np.unsignedinteger)
            else [-3, 5, 100, -1]
        )
        a = np.array(a_raw, dtype=da)
        b = np.array(b_raw, dtype=db)
        s = np.array([0, 1, 5, 7], dtype=db)

    @kernel
    def k_mix(
        a: Arr[Fin[n], da],
        b: Arr[Fin[n], db],
        s: Arr[Fin[n], db],
        out: Arr[Fin[19], Fin[n], np.int64],
    ):
        for i in a.dom:
            out[0, i] = a[i] + b[i]
            out[1, i] = a[i] - b[i]
            out[2, i] = a[i] * b[i]
            out[3, i] = a[i] // b[i]
            out[4, i] = a[i] % b[i]
            out[5, i] = min(a[i], b[i])
            out[6, i] = max(a[i], b[i])
            out[7, i] = bit_and(a[i], b[i])
            out[8, i] = bit_or(a[i], b[i])
            out[9, i] = bit_xor(a[i], b[i])
            out[10, i] = where(a[i] < b[i], 1, 0)
            out[11, i] = where(a[i] <= b[i], 1, 0)
            out[12, i] = where(a[i] > b[i], 1, 0)
            out[13, i] = where(a[i] >= b[i], 1, 0)
            out[14, i] = where(a[i] == b[i], 1, 0)
            out[15, i] = where(a[i] != b[i], 1, 0)
            out[16, i] = abs(a[i] - b[i])
            out[17, i] = lshift(a[i], s[i])
            out[18, i] = rshift(a[i], s[i])

    k_mix.__name__ = f"k_mix_{da.__name__}_{db.__name__}"
    inputs: dict[str, Any] = {
        "a": a,
        "b": b,
        "s": s,
        "out": make_sentinel_array((19, a.shape[0]), np.int64, seed=0),
    }
    return k_mix, Schedule(k_mix), inputs


# ---------------------------------------------------------------------------
# 1. loopty.testing Helper Invariants (Sentinel Outputs + ASan/UBSan Traps)
# ---------------------------------------------------------------------------


def test_testing_module_lazy_export_and_sentinels() -> None:
    """``loopty.testing`` is lazily exported and never initializes zero canaries."""
    assert loopty.testing.check_backends_agree is check_backends_agree
    for dt in (*ALL_DTYPES, np.float16, np.complex64, np.complex128, np.bool_):
        arr = make_sentinel_array((7,), dt)
        assert arr.dtype == np.dtype(dt)
        assert arr.shape == (7,)
        assert np.any(arr != 0), f"sentinel for {dt} was all zero"
    assert make_sentinel_array((0,), np.float64).shape == (0,)


def test_check_backends_agree_full_all_backends_and_ubsan() -> None:
    """End-to-end ``check_backends_agree(..., ubsan=True)`` with zero-input canary."""

    @kernel
    def acc_k(x: Arr[Fin[n], np.int64], y: Arr[Fin[n], np.int64]):
        for i in x.dom:
            y[i] = y[i] + x[i]

    x = np.array([1, 2, 3, 4], dtype=np.int64)
    rep = check_backends_agree(
        acc_k,
        {"x": x, "y": np.zeros(4, dtype=np.int64)},
        ubsan=True,
    )
    assert "y" in rep.sentinel_outputs_used
    assert "aot_native" in rep.backends_checked
    expected_sentinel = make_sentinel_array((4,), np.int64, seed=0)
    np.testing.assert_array_equal(rep.outputs["y"], expected_sentinel + x)


def test_sanitizer_traps_shift_ub_and_asan_oob() -> None:
    """Verify ``BackendMismatchError`` and real UBSan + ASan traps fire cleanly."""
    with pytest.raises(BackendMismatchError, match="output 'y'"):
        raise BackendMismatchError(
            kernel_name="demo",
            reference_backend="python",
            failing_backend="lir",
            output_name="y",
            index=(2,),
            got=-7,
            expected=7,
        )

    probed = probe_sanitizer_support()
    if probed is None:
        pytest.skip("No UBSan/ASan-capable C99 compiler on host")

    ub_shift_c = """
#include <stdint.h>
void ub_shift(const int64_t *x, int64_t *y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] << 63;
}
"""
    with pytest.raises(SanitizerViolationError):
        run_c_under_sanitizer(
            ub_shift_c,
            "ub_shift",
            {"x": np.array([1, 2], dtype=np.int64)},
            {"y": make_sentinel_array((2,), np.int64)},
            sizes={"n": 2},
        )

    _cc, flags = probed
    if any("address" in f for f in flags):
        oob_c = """
#include <stdint.h>
void oob_write(const int32_t *x, int32_t *y, int64_t n) {
    for (int64_t i = 0; i <= n; ++i) y[i] = x[0];
}
"""
        with pytest.raises(SanitizerViolationError):
            run_c_under_sanitizer(
                oob_c,
                "oob_write",
                {"x": np.array([5, 6], dtype=np.int32)},
                {"y": make_sentinel_array((2,), np.int32)},
                sizes={"n": 2},
            )


# ---------------------------------------------------------------------------
# 2. Exhaustive op x dtype x edge-value Matrix (All 6 Backends + ASan/UBSan)
# ---------------------------------------------------------------------------


def _matrix_bucket_entries(
    bucket: str,
) -> list[tuple[Any, Schedule, dict[str, Any], float, float]]:
    entries: list[tuple[Any, Schedule, dict[str, Any], float, float]] = []
    if bucket == "signed_narrow":
        for dt in (np.int8, np.int16):
            knl, sched, inp = _build_int_ops_entry(dt)
            entries.append((knl, sched, inp, 0.0, 0.0))
        knl, sched, inp = _build_if_entry(np.int8)
        entries.append((knl, sched, inp, 0.0, 0.0))
    elif bucket == "signed_wide":
        for dt in (np.int32, np.int64):
            knl, sched, inp = _build_int_ops_entry(dt)
            entries.append((knl, sched, inp, 0.0, 0.0))
            knl_im, sched_im, inp_im = _build_int_min_divmod_entry(dt)
            entries.append((knl_im, sched_im, inp_im, 0.0, 0.0))
        knl, sched, inp = _build_if_entry(np.int64)
        entries.append((knl, sched, inp, 0.0, 0.0))
    elif bucket == "unsigned_narrow":
        for dt in (np.uint8, np.uint16):
            knl, sched, inp = _build_int_ops_entry(dt)
            entries.append((knl, sched, inp, 0.0, 0.0))
            knl_w, sched_w, inp_w = _build_wrap_entry(dt)
            entries.append((knl_w, sched_w, inp_w, 0.0, 0.0))
        knl, sched, inp = _build_if_entry(np.uint8)
        entries.append((knl, sched, inp, 0.0, 0.0))
    elif bucket == "unsigned_wide":
        for dt in (np.uint32, np.uint64):
            knl, sched, inp = _build_int_ops_entry(dt)
            entries.append((knl, sched, inp, 0.0, 0.0))
        knl, sched, inp = _build_if_entry(np.uint64)
        entries.append((knl, sched, inp, 0.0, 0.0))
        knl_u64, sched_u64, inp_u64 = _build_u64_red_entry()
        entries.append((knl_u64, sched_u64, inp_u64, 0.0, 0.0))
    elif bucket == "float_ops":
        for dt in FLOAT_DTYPES:
            knl, sched, inp = _build_float_ops_entry(dt)
            rt, at = _float_tols(dt)
            entries.append((knl, sched, inp, rt, at))
            knl_i, sched_i, inp_i = _build_if_entry(dt)
            entries.append((knl_i, sched_i, inp_i, rt, at))
    elif bucket == "mixed_int_ops":
        for da, db in _MIXED_INT_PAIRS:
            knl, sched, inp = _build_mixed_int_entry(da, db)
            entries.append((knl, sched, inp, 0.0, 0.0))
    else:
        for grp in (0, 1):
            knl, sched, inp = _build_cast_group_entry(grp)
            entries.append((knl, sched, inp, 1e-6, 1e-7))
    return entries


@pytest.mark.parametrize(
    "bucket",
    (
        "signed_narrow",
        "signed_wide",
        "unsigned_narrow",
        "unsigned_wide",
        "float_ops",
        "mixed_int_ops",
        "all_100_casts",
    ),
)
def test_oracle_exhaustive_all_backends_and_asan_ubsan(bucket: str) -> None:
    """Verify EVERY op x dtype x edge-value across ALL 6 backends
    (``python == interpret == loopy == lir == optimize_lir == aot_native``)
    plus an explicit ``-fsanitize=undefined,address`` C99 pass."""
    entries = _matrix_bucket_entries(bucket)

    specs: list[AOTKernelSpec] = []
    refs: list[tuple[str, dict[str, np.ndarray], float, float]] = []
    san_cases: list[SanitizerBatchCase] = []
    san_meta: list[tuple[str, dict[str, np.ndarray], float, float]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for _knl, sched, inputs, rtol, atol in entries:
            term = sched.term
            kname = term.name
            written = {stmt.assignee.array for stmt in term.stmts}
            out_names = [pname for pname, _ in term.params if pname in written]

            # 1. Verify all 5 in-process backends with sentinel outputs.
            rep = check_backends_agree(
                sched,
                inputs,
                backends=_IN_PROCESS_BACKENDS,
                rtol=rtol,
                atol=atol,
            )
            ref_outs = rep.outputs
            refs.append((kname, ref_outs, rtol, atol))
            specs.append(AOTKernelSpec(source=sched, name=kname))

            # Explicit regression assertions for historically tricky edge cases.
            if kname in ("k_ops_float32", "k_ops_float64"):
                assert float(ref_outs["out"][15, 2]) == pytest.approx(2.5)  # -0.5 % 3
                assert float(ref_outs["out"][14, 8]) == pytest.approx(24.0)  # 2.5//0.1
            elif kname == "k_wrap_uint8":
                assert int(ref_outs["out"][0, 4]) == 144  # uint8(200) + uint8(200)
            elif kname == "k_u64_red":
                assert int(ref_outs["out"][0]) == 5
                assert int(ref_outs["out"][1]) == (1 << 64) - 1
            elif kname == "k_mix_uint8_int8":
                assert int(ref_outs["out"][0, 2]) == 200  # uint8(100) + int8(100)
                assert int(ref_outs["out"][10, 0]) == 0  # uint8(200) < int8(-3)
                assert int(ref_outs["out"][6, 0]) == 200  # max(uint8(200), int8(-3))
            elif kname == "k_mix_int8_uint16":
                assert int(ref_outs["out"][2, 0]) == 100000  # int8(100)*uint16(1000)
            elif kname == "k_mix_uint32_int32":
                assert int(ref_outs["out"][3, 0]) == -67  # uint32(200) // int32(-3)
                assert int(ref_outs["out"][4, 0]) == -1  # uint32(200) % int32(-3)
            elif kname == "k_mix_int32_int64":
                assert int(ref_outs["out"][17, 0]) == 1099511627776  # 1 << 40
            elif kname == "k_mix_uint8_int64":
                assert int(ref_outs["out"][17, 0]) == 3200  # 100 << 5

            # 2. Queue emitted loopy + LIR C99 sources for batched ASan/UBSan.
            in_only = {k: v for k, v in inputs.items() if k not in written}
            init_outs = {k: inputs[k].copy() for k in out_names}
            sizes = resolve_sizes(dict(term.params), inputs)
            for bname in ("loopy", "lir"):
                comp = (
                    sched.compile()
                    if bname == "loopy"
                    else sched.compile(backend="lir")
                )
                src = getattr(comp, "c_source", None)
                if src:
                    san_cases.append(
                        SanitizerBatchCase(
                            label=f"{kname}[{bname}+ubsan]",
                            c_source=src,
                            entry=kname,
                            inputs=in_only,
                            outputs={k: v.copy() for k, v in init_outs.items()},
                            sizes=sizes,
                        )
                    )
                    san_meta.append((f"{kname}[{bname}+ubsan]", ref_outs, rtol, atol))

    # 3. Build & verify ONE multi-kernel AOT native shared library per bucket.
    with tempfile.TemporaryDirectory(prefix=f"loopty_oracle_aot_{bucket}_") as td:
        artifact = build_library(
            specs,
            Path(td),
            name=f"oracle_{bucket}",
            openmp=False,
            opt_level=1,
            verify_readback=False,
        )
        lib = artifact.load()
        for (_knl, _sched, inputs, rtol, atol), (kname, ref_outs, _, _) in zip(
            entries, refs, strict=True
        ):
            call_args = {
                k: (v.copy() if isinstance(v, np.ndarray) else v)
                for k, v in inputs.items()
            }
            lib[kname](**call_args)
            got_outs = {k: call_args[k] for k in ref_outs}
            _compare_outputs(
                kernel_name=kname,
                ref_backend="python",
                ref_outputs=ref_outs,
                cand_backend="aot_native",
                cand_outputs=got_outs,
                rtol=rtol,
                atol=atol,
                check_zero_sign=False,
            )

    # 4. Compile & run ALL loopy + LIR C99 sources in ONE ASan/UBSan executable.
    if probe_sanitizer_support() is not None and san_cases:
        san_outputs, _flags = run_c_batch_under_sanitizer(san_cases, opt_level=0)
        for (label, ref_outs, rtol, atol), got_outs in zip(
            san_meta, san_outputs, strict=True
        ):
            _compare_outputs(
                kernel_name=label,
                ref_backend="python",
                ref_outputs=ref_outs,
                cand_backend=label,
                cand_outputs=got_outs,
                rtol=rtol,
                atol=atol,
                check_zero_sign=False,
            )


def test_oracle_float16_read_casts() -> None:
    """``float16`` read-only inputs agree across Python, interpret, loopy + UBSan."""
    x16 = np.array([-4.0, -2.5, -0.5, -0.0, 0.0, 0.5, 2.5, 4.0], dtype=np.float16)

    @kernel
    def k_f16_cast(
        x: Arr[Fin[n], np.float16],
        y32: Arr[Fin[n], np.float32],
        y64: Arr[Fin[n], np.float64],
    ):
        for i in x.dom:
            y32[i] = cast(x[i], np.float32(0.0))
            y64[i] = cast(x[i], np.float64(0.0))

    check_backends_agree(
        k_f16_cast,
        {
            "x": x16,
            "y32": np.zeros(x16.shape, dtype=np.float32),
            "y64": np.zeros(x16.shape, dtype=np.float64),
        },
        backends=("python", "interpret", "loopy"),
        ubsan=True,
    )


# ---------------------------------------------------------------------------
# 3. Non-Zero Sentinel distribute_mpi Differential Oracle (1 vs 2 vs 3 ranks)
# ---------------------------------------------------------------------------


def test_oracle_mpi_sentinel_inplace_accumulate() -> None:
    """``y[i] += x[i]`` with non-zero sentinel ``y`` matches serial (1/2/3 ranks)."""

    @kernel
    def k_mpi_iadd(x: Arr[Fin[n], np.int64], y: Arr[Fin[n], np.int64]):
        for i in x.dom:
            y[i] = y[i] + x[i]

    x = np.array([1, -2, 3, 4, 5, 6], dtype=np.int64)
    y_init = np.array([7, 13, 19, 23, 29, 31], dtype=np.int64)
    out = check_mpi_sentinel_agreement(
        k_mpi_iadd,
        inputs={"x": x},
        outputs={"y": y_init},
        comm_sizes=(1, 2, 3),
        distributed_inputs=("x",),
        distributed_outputs=("y",),
    )
    np.testing.assert_array_equal(out["y"], y_init + x)


def test_oracle_mpi_sentinel_partial_reduction_preserves_untouched() -> None:
    """``y[1] = reduce_sum(x)`` with ``y = [7, 13, 19]`` preserves ``y[0], y[2]``."""

    @kernel
    def k_mpi_red1(x: Arr[Fin[n], np.int64], y: Arr[Fin[3], np.int64]):
        y[1] = reduce_sum(x[i] for i in x.dom)

    x = np.array([1, -2, 3, 4, 5, 6], dtype=np.int64)
    y_init = np.array([7, 13, 19], dtype=np.int64)
    out = check_mpi_sentinel_agreement(
        k_mpi_red1,
        inputs={"x": x},
        outputs={"y": y_init},
        comm_sizes=(1, 2, 3),
        distributed_inputs=("x",),
        reduce_op="sum",
    )
    np.testing.assert_array_equal(out["y"], np.array([7, 17, 19], dtype=np.int64))


def test_oracle_mpi_sentinel_reduction_accumulate_never_silently_doubles() -> None:
    """``y[0] += reduce_sum(x)`` with non-zero ``y`` must match serial or refuse."""

    @kernel
    def k_mpi_red_acc(x: Arr[Fin[n], np.int64], y: Arr[Fin[3], np.int64]):
        y[0] = y[0] + reduce_sum(x[i] for i in x.dom)

    x = np.array([1, -2, 3, 4, 5, 6], dtype=np.int64)
    y_init = np.array([7, 13, 19], dtype=np.int64)
    try:
        out = check_mpi_sentinel_agreement(
            k_mpi_red_acc,
            inputs={"x": x},
            outputs={"y": y_init},
            comm_sizes=(1, 2, 3),
            distributed_inputs=("x",),
            reduce_op="sum",
        )
        np.testing.assert_array_equal(
            out["y"], np.array([24, 13, 19], dtype=np.int64)
        )
    except MPIPartitionError:
        pass


def test_oracle_mpi_sentinel_float_inplace_and_max_reduction() -> None:
    """Float ``y[i] += 2.5 * x[i]`` and ``y[1] = reduce_max(x)`` with non-zero ``y``."""

    @kernel
    def k_mpi_facc(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
        for i in x.dom:
            y[i] = y[i] + 2.5 * x[i]

    x = np.array([-4.0, -0.5, 0.0, 0.5, 2.5, 4.0], dtype=np.float64)
    y_init = np.array([3.25, -7.5, 11.125, -19.25, 23.5, -29.75], dtype=np.float64)
    out = check_mpi_sentinel_agreement(
        k_mpi_facc,
        inputs={"x": x},
        outputs={"y": y_init},
        comm_sizes=(1, 2, 3),
        distributed_inputs=("x",),
        distributed_outputs=("y",),
    )
    np.testing.assert_allclose(out["y"], y_init + 2.5 * x, rtol=1e-12, atol=1e-12)

    @kernel
    def k_mpi_rmax(x: Arr[Fin[n], np.float64], y: Arr[Fin[3], np.float64]):
        if x.dom.size > 0:
            y[1] = reduce_max(x[i] for i in x.dom)

    y3 = np.array([3.25, -7.5, 11.125], dtype=np.float64)
    out_max = check_mpi_sentinel_agreement(
        k_mpi_rmax,
        inputs={"x": x},
        outputs={"y": y3},
        comm_sizes=(1, 2, 3),
        distributed_inputs=("x",),
        reduce_op="max",
    )
    np.testing.assert_allclose(
        out_max["y"], np.array([3.25, 4.0, 11.125]), rtol=1e-12, atol=1e-12
    )


def test_oracle_mpi_sentinel_guarded_int_bitflip_collision() -> None:
    """Guarded integer reductions where a rank result equals ``~y_init`` (``-1 - y``)
    must never drop that rank on 1/2/3/5 ranks in loopback or direct ``run()``."""

    @kernel
    def k_guarded_max(x: Arr[Fin[n], np.int64], y: Arr[Fin[1], np.int64]):
        if x.dom.size > 0:
            y[0] = reduce_max(x[i] for i in x.dom)

    @kernel
    def k_guarded_sum(x: Arr[Fin[n], np.int64], y: Arr[Fin[1], np.int64]):
        if x.dom.size > 0:
            y[0] = reduce_sum(x[i] for i in x.dom)

    cases = (
        (k_guarded_max, "max", [-1, -4, -3, -2], 0, -1),
        (k_guarded_sum, "sum", [-1, 0, 5, 6], 0, 10),
        (k_guarded_sum, "sum", [-8, 0, 5, 6], 7, 3),
        (k_guarded_sum, "sum", [], 7, 7),
    )
    for knl, op, x_vals, y0, expected in cases:
        x_arr = np.array(x_vals, dtype=np.int64)
        y_init = np.array([y0], dtype=np.int64)
        if x_arr.size > 0:
            out = check_mpi_sentinel_agreement(
                knl,
                inputs={"x": x_arr},
                outputs={"y": y_init},
                comm_sizes=(1, 2, 3, 5),
                distributed_inputs=("x",),
                reduce_op=op,
            )
            np.testing.assert_array_equal(
                out["y"], np.array([expected], dtype=np.int64)
            )

        sched = Schedule(knl).distribute_mpi(
            axis=0,
            halo=0,
            reduce_op=op,
            strict_soundness=True,
            distributed_inputs=("x",),
        )
        for n_ranks in (1, 2, 3, 5):
            lb_out, _ = sched.run_global_loopback(
                n_ranks,
                inputs={"x": x_arr.copy()},
                outputs={"y": y_init.copy()},
            )
            np.testing.assert_array_equal(
                lb_out["y"], np.array([expected], dtype=np.int64)
            )

            def _entry(comm, _sched=sched, _x=x_arr, _y0=y_init):
                sub = _sched.partition(len(_x), comm.size).for_rank(comm.rank)
                x_loc = np.ascontiguousarray(_x[sub.owned.start : sub.owned.end])
                return _sched.run(
                    comm,
                    inputs={"x": x_loc},
                    outputs={"y": _y0.copy()},
                    total_size=len(_x),
                )

            per_rank = LoopbackMPIComm.run_world(n_ranks, _entry)
            for out_d, _ in per_rank:
                np.testing.assert_array_equal(
                    out_d["y"], np.array([expected], dtype=np.int64)
                )
