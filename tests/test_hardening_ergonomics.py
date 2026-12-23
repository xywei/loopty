# ruff: noqa: F821
"""Tests for Track L2 hardening & ergonomics:

1. Centralized ``loopty.verify.isl_bridge`` adapter layer + AST guardrail forbidding
   raw ``loopy.symbolic`` / ``loopy.isl_helpers`` crossing calls outside it.
2. Body-computed affine/quasi-affine extents in ``name: Arr[Fin[n_bt], ...]``.
3. ABA-safe weakref-evicted array cache (``_WeakKeyArrayCache``) and
   ``static_inputs`` / ``auto_check_once`` on ``Schedule.compile[d](...)``.
"""

from __future__ import annotations

import ast
import gc
import subprocess
import sys
import warnings
from pathlib import Path

import islpy as isl
import numpy as np
import pytest
from lanky.prelude import Nat, Real

import loopty
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    IslOracle,
    Schedule,
    Where,
    invalidate_checked,
    kernel,
    reduce_sum,
)
from loopty.backends.compiled import _WeakKeyArrayCache
from loopty.backends.executor import emit_code
from loopty.ir.trace import TraceError

# {{{ 1. Centralized _isl_bridge adapter layer + AST guardrail


_FORBIDDEN_LOOPY_SYMBOLIC = frozenset(
    {
        "pw_aff_to_expr",
        "aff_to_expr",
        "constraint_to_cond_expr",
        "set_to_cond_expr",
        "get_access_map",
    }
)

_FORBIDDEN_LOOPY_ISL_HELPERS = frozenset(
    {
        "static_max_of_pw_aff",
        "static_min_of_pw_aff",
    }
)


def test_ast_guardrail_no_raw_loopy_symbolic_crossing_calls_outside_bridge() -> None:
    """No module under ``src/loopty/`` except ``verify/isl_bridge.py`` may import or
    call raw ``loopy.symbolic``/``loopy.isl_helpers`` ISL conversion helpers.
    """
    root = Path(loopty.__file__).parent
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if rel.as_posix() == "verify/isl_bridge.py":
            continue
        tree = ast.parse(path.read_bytes(), filename=str(rel))
        symbolic_aliases: set[str] = set()
        isl_helper_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "loopy.symbolic":
                    for alias in node.names:
                        if alias.name in _FORBIDDEN_LOOPY_SYMBOLIC:
                            violations.append(
                                f"{rel}:{node.lineno}: raw import "
                                f"`from loopy.symbolic import {alias.name}` "
                                "(use loopty.verify.isl_bridge)"
                            )
                elif mod == "loopy.isl_helpers":
                    for alias in node.names:
                        if alias.name in _FORBIDDEN_LOOPY_ISL_HELPERS:
                            violations.append(
                                f"{rel}:{node.lineno}: raw import "
                                f"`from loopy.isl_helpers import {alias.name}` "
                                "(use loopty.verify.isl_bridge)"
                            )
                elif mod == "loopy":
                    for alias in node.names:
                        if alias.name == "symbolic":
                            symbolic_aliases.add(alias.asname or alias.name)
                        elif alias.name == "isl_helpers":
                            isl_helper_aliases.add(alias.asname or alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "loopy.symbolic":
                        symbolic_aliases.add(alias.asname or alias.name)
                    elif alias.name == "loopy.isl_helpers":
                        isl_helper_aliases.add(alias.asname or alias.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if (
                    node.value.id in symbolic_aliases
                    and node.attr in _FORBIDDEN_LOOPY_SYMBOLIC
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: raw `{node.value.id}.{node.attr}` "
                        "(use loopty.verify.isl_bridge)"
                    )
                if (
                    node.value.id in isl_helper_aliases
                    and node.attr in _FORBIDDEN_LOOPY_ISL_HELPERS
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: raw `{node.value.id}.{node.attr}` "
                        "(use loopty.verify.isl_bridge)"
                    )
    assert not violations, "\n".join(violations)


def test_isl_bridge_helpers_zero_deprecation_warnings() -> None:
    """Every ``_isl_bridge`` helper works cleanly with DeprecationWarning as error."""
    import pymbolic.primitives as prim

    from loopty.verify import isl_bridge as bridge

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)

        bset = isl.BasicSet("[n] -> { [i] : 0 <= i < n }")
        iset = isl.Set("[n] -> { [i] : 0 <= i < n }")
        space = iset.get_space()
        assert bridge.find_dim_by_name(bset, isl.dim_type.set, "i") == 0
        assert bridge.find_dim_by_name(iset, isl.dim_type.param, "n") == 0
        assert bridge.find_dim_by_name(space, isl.dim_type.set, "i") == 0

        params = isl.Set("[n] -> { : n >= 16 }")
        inter = bridge.intersect_params(bset, params)
        assert isinstance(inter, isl.Set)
        assert not inter.is_empty()

        # Both Set and BasicSet convert cleanly to condition expressions.
        cond_set = bridge.set_to_cond_expr(iset)
        cond_bset = bridge.set_to_cond_expr(bset)
        assert cond_set is not None and cond_bset is not None

        # Constraint -> cond expr.
        cns = bset.get_constraints()[0]
        assert bridge.constraint_to_cond_expr(cns) is not None

        # Aff and PwAff -> pymbolic expr.
        pw = isl.PwAff("[n] -> { [(n + 1)] : n >= 0 }")
        aff = isl.Aff("[n] -> { [(n + 1)] }")
        assert str(bridge.pw_aff_to_expr(pw)) == str(bridge.pw_aff_to_expr(aff))
        assert bridge.aff_to_expr(aff) is not None

        # Static min/max helpers accept PwAff and Aff with optional context.
        const_pw = isl.PwAff("[n] -> { [(16)] : n >= 0 }")
        const_aff = isl.Aff("[n] -> { [(16)] }")
        assert bridge.static_max_int(const_pw) == 16
        assert bridge.static_min_int(const_pw) == 16
        assert bridge.static_max_int(const_aff, context=bset.params()) == 16
        assert bridge.static_min_int(const_aff, context=params) == 16
        assert isinstance(
            bridge.static_max_of_pw_aff(const_pw, constants_only=True),
            isl.Aff | isl.PwAff,
        )
        assert isinstance(
            bridge.static_min_of_pw_aff(const_pw, constants_only=True),
            isl.Aff | isl.PwAff,
        )

        # Access map over both Set and BasicSet.
        amap = bridge.access_map(bset, (prim.Variable("i"),))
        assert isinstance(amap, isl.Map)


def test_isl_bridge_preserves_lazy_import_boundary() -> None:
    """Importing ``loopty`` and ``loopty.verify.isl_bridge`` does not load heavy deps.
    """
    probe = """import sys
import loopty
import loopty.verify.isl_bridge
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ 2. Body-computed affine/quasi-affine extents in `name: Arr[Fin[n_bt], ...]`


def _assert_zero_refuted(knl) -> None:
    oracle = IslOracle()
    refuted = []
    for fact in knl.facts():
        settled = oracle.establish(fact) or fact
        if settled.status.value == "refuted":
            refuted.append(settled)
    assert not refuted, f"Refuted facts for {knl.qualname}: {refuted}"


@kernel
def tiled_ceil_div_dom_size(
    x: Arr[Fin[nb], Fin[n_q], Real],
    out: Arr[Fin[nb], Real],
):
    n_bt = (out.dom.size + 15) // 16
    tile_buf: Arr[Fin[n_bt], Fin[16], Real]
    for bt in tile_buf.dom:
        for t in tile_buf.dom[bt]:
            if bt * 16 + t < out.dom.size:
                tile_buf[bt, t] = reduce_sum(
                    x[bt * 16 + t, q] for q in x.dom[bt * 16 + t]
                )
            else:
                tile_buf[bt, t] = 0.0
    for bt in tile_buf.dom:
        for t in tile_buf.dom[bt]:
            if bt * 16 + t < out.dom.size:
                out[bt * 16 + t] = tile_buf[bt, t] * 2.0


@kernel
def tiled_bare_size_symbol(
    x: Arr[Fin[nb], Fin[4], Real],
    out: Arr[Fin[nb], Real],
):
    n_bt = (nb + 15) // 16
    tile_buf: Arr[Fin[n_bt], Fin[16], Real]
    for bt in tile_buf.dom:
        for t in tile_buf.dom[bt]:
            if bt * 16 + t < nb:
                tile_buf[bt, t] = x[bt * 16 + t, 0] + x[bt * 16 + t, 1]
            else:
                tile_buf[bt, t] = 0.0
    for bt in tile_buf.dom:
        for t in tile_buf.dom[bt]:
            if bt * 16 + t < nb:
                out[bt * 16 + t] = tile_buf[bt, t] + 1.0


@kernel
def tiled_const_extent(
    x: Arr[Fin[nb], Real],
    out: Arr[Fin[nb], Real],
    tile: Const[int] = 16,
):
    n_bt = (out.dom.size + tile - 1) // tile
    tile_buf: Arr[Fin[n_bt], Fin[tile], Real]
    for bt in tile_buf.dom:
        for t in tile_buf.dom[bt]:
            if bt * tile + t < out.dom.size:
                tile_buf[bt, t] = x[bt * tile + t]
            else:
                tile_buf[bt, t] = 0.0
    for bt in tile_buf.dom:
        for t in tile_buf.dom[bt]:
            if bt * tile + t < out.dom.size:
                out[bt * tile + t] = tile_buf[bt, t] * 3.0


@kernel
def chained_half_and_pad(
    n: Nat,
    x: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
):
    half = n // 2
    pad = n + 1
    h_buf: Arr[Fin[half], Real]
    p_buf: Arr[Fin[pad], Real]
    for i in h_buf.dom:
        h_buf[i] = x[2 * i] + x[2 * i + 1]
    for i in p_buf.dom:
        if i < n:
            p_buf[i] = x[i] + 1.0
        else:
            p_buf[i] = 0.0
    for i in out.dom:
        if i < half:
            out[i] = p_buf[i] + h_buf[i]
        else:
            out[i] = p_buf[i]


@kernel
def where_body_computed_extent(
    x: Arr[Fin[nb], Real],
    out: Arr[Fin[nb], Real],
):
    padded = x.dom.size + 7
    n_bt = padded // 8
    grid: Arr[Where[bt : Fin[n_bt], t : Fin[8]], Real]
    for bt, t in grid.dom:
        if bt * 8 + t < x.dom.size:
            grid[bt, t] = x[bt * 8 + t] * 2.0
        else:
            grid[bt, t] = 0.0
    for bt, t in grid.dom:
        if bt * 8 + t < out.dom.size:
            out[bt * 8 + t] = grid[bt, t] + 1.0


def test_body_computed_ceil_div_native_isl_c_opencl_and_wasm() -> None:
    """``n_bt = (out.dom.size + 15) // 16`` works across native, ISL, C, OCL, Wasm."""
    _assert_zero_refuted(tiled_ceil_div_dom_size)

    compiled_c = Schedule(tiled_ceil_div_dom_size, target="c").compiled()
    for nb in (0, 1, 15, 16, 17, 33):
        x = np.arange(nb * 4, dtype=np.float64).reshape(nb, 4)
        out_nat = np.zeros(nb, dtype=np.float64)
        out_c = np.zeros(nb, dtype=np.float64)
        tiled_ceil_div_dom_size(x, out_nat)
        compiled_c(x=x, out=out_c)
        expected = x.sum(axis=1) * 2.0 if nb > 0 else np.zeros(0)
        np.testing.assert_allclose(out_nat, expected)
        np.testing.assert_allclose(out_c, out_nat)

    # OpenCL .contract(memory="local") + group parallelism lowers cleanly.
    s_ocl = (
        Schedule(tiled_ceil_div_dom_size, target="opencl")
        .fuse(tiled_ceil_div_dom_size.tile_buf.bt, tiled_ceil_div_dom_size.out.bt)
        .contract(tiled_ceil_div_dom_size.tile_buf, memory="local")
        .on_groups(tiled_ceil_div_dom_size.tile_buf.bt, axis=0)
    )
    code_ocl = emit_code(s_ocl)
    assert "__local" in code_ocl

    # Wasm codegen also lowers cleanly.
    code_wasm = emit_code(Schedule(tiled_ceil_div_dom_size, target="wasm"))
    assert "tile_buf" in code_wasm


def test_body_computed_bare_symbol_const_nat_and_where() -> None:
    """Bare size symbols, ``Const[int]``, ``Nat`` params, and ``Where`` all work."""
    # 1. Bare size symbol `nb`
    _assert_zero_refuted(tiled_bare_size_symbol)
    x2 = np.arange(20 * 4, dtype=np.float64).reshape(20, 4)
    out_nat = np.zeros(20)
    out_c = np.zeros(20)
    tiled_bare_size_symbol(x2, out_nat)
    Schedule(tiled_bare_size_symbol, target="c").compiled()(x=x2, out=out_c)
    np.testing.assert_allclose(out_nat, x2[:, 0] + x2[:, 1] + 1.0)
    np.testing.assert_allclose(out_c, out_nat)

    # 2. Const[int] default and specialized
    for knl in (tiled_const_extent, tiled_const_extent.specialize(tile=8)):
        _assert_zero_refuted(knl)
        x1 = np.arange(19, dtype=np.float64)
        o_nat = np.zeros(19)
        o_c = np.zeros(19)
        knl(x1, o_nat)
        Schedule(knl, target="c").compiled()(x=x1, out=o_c)
        np.testing.assert_allclose(o_nat, x1 * 3.0)
        np.testing.assert_allclose(o_c, o_nat)

    # 3. Scalar Nat parameter with half = n // 2 and pad = n + 1
    _assert_zero_refuted(chained_half_and_pad)
    for n in (0, 1, 6, 7):
        x = np.arange(n, dtype=np.float64)
        o_nat = np.zeros(n)
        o_c = np.zeros(n)
        chained_half_and_pad(n, x, o_nat)
        Schedule(chained_half_and_pad, target="c").compiled()(n=n, x=x, out=o_c)
        np.testing.assert_allclose(o_c, o_nat)

    # 4. Where domain with x.shape[0]
    _assert_zero_refuted(where_body_computed_extent)
    xw = np.arange(11, dtype=np.float64)
    ow_nat = np.zeros(11)
    ow_c = np.zeros(11)
    where_body_computed_extent(xw, ow_nat)
    Schedule(where_body_computed_extent, target="c").compiled()(x=xw, out=ow_c)
    np.testing.assert_allclose(ow_nat, xw * 2.0 + 1.0)
    np.testing.assert_allclose(ow_c, ow_nat)


def test_body_computed_extent_rejects_invalid_or_data_dependent_sizes() -> None:
    """Clear errors when a local symbol is undefined, non-integer, or data-dependent."""

    @kernel
    def data_dependent_extent(x: Arr[Fin[n], Nat], out: Arr[Fin[n], Nat]):
        k = x[0]
        buf: Arr[Fin[k], Nat]
        for i in buf.dom:
            buf[i] = i
        for i in out.dom:
            out[i] = x[i]

    with pytest.raises(TraceError, match="depends on array data"):
        data_dependent_extent.trace()
    with pytest.raises(TypeError, match="depends on array data"):
        data_dependent_extent(np.array([2, 1], dtype=np.int64), np.zeros(2, np.int64))

    @kernel
    def float_div_extent(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        half = out.dom.size / 2
        buf: Arr[Fin[half], Real]
        for i in buf.dom:
            buf[i] = 0.0
        for i in out.dom:
            out[i] = x[i]

    with pytest.raises(TraceError, match="floating-point division"):
        float_div_extent.trace()
    with pytest.raises(TypeError, match="floating-point division"):
        float_div_extent(np.ones(4), np.zeros(4))

    @kernel
    def non_int_param_extent(
        alpha: Real, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
    ):
        k = alpha + 1
        buf: Arr[Fin[k], Real]
        for i in buf.dom:
            buf[i] = 0.0
        for i in out.dom:
            out[i] = x[i]

    with pytest.raises(TraceError, match="non-integer parameter"):
        non_int_param_extent.trace()

    @kernel
    def non_const_divisor_extent(
        m: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
    ):
        k = out.dom.size // m
        buf: Arr[Fin[k], Real]
        for i in buf.dom:
            buf[i] = 0.0
        for i in out.dom:
            out[i] = x[i]

    with pytest.raises(TraceError, match="non-constant"):
        non_const_divisor_extent.trace()

    @kernel
    def conditional_extent(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        if out.dom.size > 0:
            k = 4
        buf: Arr[Fin[k], Real]
        for i in buf.dom:
            buf[i] = 0.0
        for i in out.dom:
            out[i] = x[i]

    with pytest.raises(TraceError, match="conditionally or inside a loop"):
        conditional_extent.trace()


# }}}


# {{{ 3. ABA-safe weakref executor cache & static_inputs / auto_check_once


class _FakeClMem:
    """Weakrefable mock OpenCL ``cl_mem`` buffer with controllable ``int_ptr``."""

    def __init__(self, int_ptr: int, tag: str) -> None:
        self.int_ptr = int_ptr
        self.tag = tag


class _FakeDeviceArray:
    """Mock ``pyopencl.array.Array`` wrapping ``base_data``."""

    def __init__(self, base_data: object) -> None:
        self.base_data = base_data


class _NonWeakrefableDictObj:
    """Object that allows ``setattr`` but rejects ``weakref.ref`` directly."""

    # Simulate a C extension type that supports dynamic attributes but no __weakref__
    # by testing _LifetimeAnchor attachment through a monkeypatched weakref failure.
    def __init__(self, int_ptr: int) -> None:
        self.int_ptr = int_ptr


class _UntrackableObj:
    """Slotted object with neither ``__weakref__`` nor ``__dict__``."""

    __slots__ = ("int_ptr",)

    def __init__(self, int_ptr: int) -> None:
        self.int_ptr = int_ptr


def test_weak_key_array_cache_aba_lifo_pointer_recycling(monkeypatch) -> None:
    """Deterministic regression test for glibc/PoCL LIFO ``cl_mem`` ABA recycling."""
    cache = _WeakKeyArrayCache(max_entries=16)
    recycled_ptr = 0x7F00_DEAD_BEE0

    # 1. Buffer A occupies `recycled_ptr` and caches plan_a.
    buf_a = _FakeClMem(recycled_ptr, "A")
    arr_a = _FakeDeviceArray(buf_a)
    key = (recycled_ptr, (16,), "<f8")
    assert cache.set(key, "plan_A", owners=(arr_a,)) is True
    assert cache.get(key, owners=(arr_a,)) == "plan_A"
    assert len(cache) == 1

    # 2. Release Buffer A -> weakref.finalize immediately evicts the entry.
    del arr_a, buf_a
    gc.collect()
    assert len(cache) == 0
    assert cache.get(key) is None

    # 3. LIFO allocator recycles the EXACT same `recycled_ptr` for Buffer B.
    buf_b = _FakeClMem(recycled_ptr, "B")
    arr_b = _FakeDeviceArray(buf_b)
    assert cache.get(key, owners=(arr_b,)) is None
    assert cache.set(key, "plan_B", owners=(arr_b,)) is True
    assert cache.get(key, owners=(arr_b,)) == "plan_B"

    # 4. Even BEFORE GC, a distinct live buffer with the same pointer key
    #    cannot hit a stale entry (identity guard).
    buf_c = _FakeClMem(recycled_ptr, "C")
    arr_c = _FakeDeviceArray(buf_c)
    assert cache.get(key, owners=(arr_c,)) is None
    assert len(cache) == 0

    # 5. Generation-ID guard: overwriting key K with B then GC'ing A must NOT
    #    evict B's newer entry at the same recycled pointer key.
    buf_old = _FakeClMem(recycled_ptr, "old")
    buf_new = _FakeClMem(recycled_ptr, "new")
    assert cache.set(key, "plan_old", owners=(buf_old,)) is True
    assert cache.set(key, "plan_new", owners=(buf_new,)) is True
    del buf_old
    gc.collect()
    assert cache.get(key, owners=(buf_new,)) == "plan_new"

    # 6. NumPy arrays & views evict automatically when the base array is GC'd.
    def _populate_numpy() -> tuple[int, tuple[int, ...]]:
        base = np.arange(32, dtype=np.float64)
        view = base[4:20]
        nkey = (view.__array_interface__["data"][0], view.shape)
        assert cache.set(nkey, "np_plan", owners=(view,)) is True
        assert cache.get(nkey, owners=(view,)) == "np_plan"
        return nkey

    np_key = _populate_numpy()
    gc.collect()
    assert cache.get(np_key) is None

    # 7. Completely untrackable C object (no __weakref__, no __dict__):
    #    refuses to cache rather than creating an ABA-vulnerable immortal entry.
    untrackable = _UntrackableObj(0x1234)
    assert cache.set(("untrackable", 0x1234), "bad", owners=(untrackable,)) is False
    assert ("untrackable", 0x1234) not in cache

    # 8. Non-weakrefable object with __dict__ uses _LifetimeAnchor and evicts on GC.
    import weakref as wr_mod

    orig_ref = wr_mod.ref

    def _reject_dict_obj(obj, *args, **kwargs):
        if isinstance(obj, _NonWeakrefableDictObj):
            raise TypeError("cannot create weak reference")
        return orig_ref(obj, *args, **kwargs)

    monkeypatch.setattr(wr_mod, "ref", _reject_dict_obj)
    obj = _NonWeakrefableDictObj(0xCAFE)
    assert cache.set(("anchor", 0xCAFE), "anchored_plan", owners=(obj,)) is True
    assert cache.get(("anchor", 0xCAFE), owners=(obj,)) == "anchored_plan"
    del obj
    gc.collect()
    assert cache.get(("anchor", 0xCAFE)) is None


@kernel
def _simple_scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i] * 2.0


def test_compiled_checked_cache_evicts_on_numpy_gc() -> None:
    """``Compiled._checked_cache`` evicts host layout entries when arrays are GC'd."""
    compiled = Schedule(_simple_scale, target="c").compiled()
    assert len(compiled._checked_cache) == 0

    def _run_ephemeral() -> None:
        x = np.arange(16, dtype=np.float64)
        y = np.zeros(16, dtype=np.float64)
        compiled(x=x, y=y)
        assert len(compiled._checked_cache) == 1
        np.testing.assert_allclose(y, x * 2.0)

    _run_ephemeral()
    gc.collect()
    assert len(compiled._checked_cache) == 0


@kernel
def _csr_gather(
    x: Arr[Fin[m], Real],
    idx: Arr[Fin[n], Fin[m]],
    y: Arr[Fin[n], Real],
):
    for i in y.dom:
        y[i] = x[idx[i]]


T_GATHER = DType("T", default=Real, kind="inexact")


@kernel
def _poly_gather(
    x: Arr[Fin[m], T_GATHER],
    idx: Arr[Fin[n], Fin[m]],
    y: Arr[Fin[n], T_GATHER],
):
    for i in y.dom:
        y[i] = x[idx[i]]


def test_schedule_compile_static_inputs_and_auto_check_once(monkeypatch) -> None:
    """``static_inputs`` and ``auto_check_once`` eliminate per-launch boilerplate."""
    import loopty.backends.device_contract as dc
    import loopty.ir.contract as contract_mod

    checks = 0
    orig_element_types = contract_mod.element_types

    def _spy_element_types(types, supplied, sizes, extents, **kwargs):
        nonlocal checks
        if "idx" in types:
            checks += 1
        return orig_element_types(types, supplied, sizes, extents, **kwargs)

    monkeypatch.setattr(dc, "element_types", _spy_element_types)

    sched = Schedule(_csr_gather, target="c")
    x = np.arange(10, dtype=np.float64)
    idx = np.array([1, 3, 5, 7], dtype=np.int32)
    y = np.zeros(4, dtype=np.float64)

    # 1. Schedule.compile(..., static_inputs=("x", "idx")) checks idx ONCE!
    fn_static = sched.compile(static_inputs=("x", "idx"))
    assert "idx" in fn_static.static_inputs
    assert "x" in fn_static.static_inputs
    fn_static(x=x, idx=idx, y=y)
    assert checks == 1
    np.testing.assert_allclose(y, [1.0, 3.0, 5.0, 7.0])

    fn_static(x=x, idx=idx, y=y)
    fn_static.launch(None, x, idx, y)
    assert checks == 1  # No redundant value checks on subsequent launches!

    # 2. auto_check_once=True and static_inputs="auto" auto-memoize read-only idx.
    idx2 = np.array([0, 2, 4, 6], dtype=np.int32)
    fn_auto = sched.compile(auto_check_once=True)
    assert "idx" in fn_auto.static_inputs
    fn_auto(x=x, idx=idx2, y=y)
    assert checks == 2
    fn_auto(x=x, idx=idx2, y=y)
    assert checks == 2

    fn_auto_str = sched.compiled(static_inputs="auto")
    fn_auto_str(x=x, idx=idx2, y=y)
    assert checks == 2  # Shares buffer-keyed weakref proof!

    # 3. In-place mutation + invalidate_checked forces re-check and catches OOB.
    idx2[0] = 99
    invalidate_checked(idx2)
    with pytest.raises(ValueError, match="not a value of Fin"):
        fn_auto(x=x, idx=idx2, y=y)
    assert checks == 3

    # 4. Unknown parameter name in static_inputs raises clear ValueError.
    with pytest.raises(ValueError, match="not a parameter"):
        sched.compile(static_inputs=("does_not_exist",))

    # 5. Polymorphic schedule forwards static_inputs and auto_check_once.
    poly_sched = Schedule(_poly_gather, target="c")
    poly_auto = poly_sched.compile(auto_check_once=True)
    idx3 = np.array([2, 4, 6, 8], dtype=np.int32)
    xf32 = np.arange(10, dtype=np.float32)
    yf32 = np.zeros(4, dtype=np.float32)
    poly_auto(x=xf32, idx=idx3, y=yf32)
    assert checks == 4
    poly_auto(x=xf32, idx=idx3, y=yf32)
    assert checks == 4
    np.testing.assert_allclose(yf32, [2.0, 4.0, 6.0, 8.0])


# }}}
