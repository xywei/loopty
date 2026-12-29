# SPDX-License-Identifier: MIT
"""Tests for Phase 2 & Phase 3 IR foundations (RFC #971):

- ``loopty.ir.arena``: Hash-consed flat-ID SoA expression arena (zero loopy/islpy).
- ``loopty.ir.lir``: Structured LIR dialect, verifier, Term->LIR lowering, C99 emitter.
"""

from __future__ import annotations

import ast
import ctypes
import gc
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, kernel, reduce_max, reduce_sum
from loopty.ir.arena import ArenaCost, OpTag, TermArena, TraitMask
from loopty.ir.lir import (
    BOOL,
    F32,
    F64,
    I32,
    I64,
    U32,
    U64,
    AddressSpace,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRSelect,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    arena_expr_to_lir,
    emit_c,
    lower_term_to_lir,
    verify_lir,
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def _find_c_compiler() -> str | None:
    for candidate in ("cc", "gcc", "clang"):
        found = shutil.which(candidate)
        if found is not None:
            return found
    return None


def _compile_c_shared(c_source: str, tmp_path: Path, stem: str) -> ctypes.CDLL:
    cc = _find_c_compiler()
    if cc is None:
        pytest.skip("No C compiler available in PATH")
    src_path = tmp_path / f"{stem}.c"
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = tmp_path / f"lib{stem}{suffix}"
    src_path.write_text(c_source, encoding="utf-8")
    cmd = [
        cc,
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(src_path),
        "-o",
        str(lib_path),
        "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, (
        f"C compilation failed ({res.returncode}):\n"
        f"STDERR:\n{res.stderr}\nSOURCE:\n{c_source}"
    )
    return ctypes.CDLL(str(lib_path))


# ===========================================================================
# 1. TermArena Tests (Phase 3: Hash-consed flat-ID SoA IR)
# ===========================================================================


class TestTermArena:
    def test_hash_consing_identity_and_cse(self) -> None:
        arena = TermArena()
        x = arena.var("x")
        y = arena.var("y")
        c2 = arena.const(2.0)

        e1 = arena.add(arena.mul(c2, x), y)
        size_after_first = len(arena)
        e2 = arena.add(arena.mul(arena.const(2.0), arena.var("x")), arena.var("y"))

        assert e1 == e2
        assert len(arena) == size_after_first
        # O(1) structural equality via compact integer NodeId.
        assert isinstance(e1, int)

        # Shared DAG CSE: reusing e1 twice adds only 1 node for mul(e1, e1).
        sq = arena.mul(e1, e1)
        assert len(arena) == size_after_first + 1
        assert arena.evaluate(sq, {"x": 3.0, "y": 1.0}) == pytest.approx(49.0)

    def test_commutative_and_associative_canonicalization(self) -> None:
        arena = TermArena()
        a = arena.var("a")
        b = arena.var("b")
        c = arena.var("c")

        # Commutativity for add, mul, min, max, and, or, ==, !=.
        assert arena.add(a, b) == arena.add(b, a)
        assert arena.mul(a, b) == arena.mul(b, a)
        assert arena.min_(a, b) == arena.min_(b, a)
        assert arena.max_(a, b) == arena.max_(b, a)
        assert arena.intern("min", a, b) == arena.intern("min", b, a)
        assert arena.intern("max", a, b) == arena.intern("max", b, a)
        assert arena.call("min", a, b) == arena.min_(b, a)
        assert arena.call("max", a, b) == arena.max_(b, a)
        assert arena.logical_and(a, b) == arena.logical_and(b, a)
        assert arena.logical_or(a, b) == arena.logical_or(b, a)
        assert arena.cmp("==", a, b) == arena.cmp("==", b, a)
        assert arena.cmp("!=", a, b) == arena.cmp("!=", b, a)

        # Non-commutative ops stay distinct.
        assert arena.sub(a, b) != arena.sub(b, a)
        assert arena.div(a, b) != arena.div(b, a)
        assert arena.cmp("<", a, b) != arena.cmp("<", b, a)

        # Associative flattening.
        assert arena.add(arena.add(a, b), c) == arena.add(a, arena.add(b, c))
        assert arena.mul(arena.mul(a, b), c) == arena.mul(c, arena.mul(b, a))
        assert arena.min_(a, a) == a
        assert arena.max_(b, b) == b

    def test_const_type_isolation(self) -> None:
        arena = TermArena()
        i1 = arena.const(1)
        f1 = arena.const(1.0)
        b1 = arena.const(True)
        z_pos = arena.const(0.0)
        z_neg = arena.const(-0.0)
        nan1 = arena.const(float("nan"))
        nan2 = arena.const(float("nan"))

        assert len({i1, f1, b1}) == 3
        assert z_pos != z_neg
        assert nan1 == nan2
        assert type(arena.literals[i1]) is int
        assert type(arena.literals[f1]) is float
        assert type(arena.literals[b1]) is bool

    def test_constant_folding_and_custom_hook(self) -> None:
        arena = TermArena(constant_fold=True)
        x = arena.var("x")

        assert arena.add(arena.const(2), arena.const(3)) == arena.const(5)
        assert arena.mul(arena.const(2), arena.const(3), x) == arena.mul(
            arena.const(6), x
        )
        assert arena.add(x, arena.const(0)) == x
        assert arena.mul(x, arena.const(1)) == x
        assert arena.sub(x, arena.const(0)) == x
        assert arena.neg(arena.neg(x)) == x
        assert arena.select(arena.const(True), x, arena.const(99)) == x
        assert arena.select(arena.const(False), x, arena.const(99)) == arena.const(99)
        assert arena.cmp("<", arena.const(1), arena.const(2)) == arena.const(True)
        assert arena.floordiv(arena.const(7), arena.const(2)) == arena.const(3)
        assert arena.mod(arena.const(7), arena.const(2)) == arena.const(1)
        assert arena.pow(arena.const(2), arena.const(5)) == arena.const(32)

        # Custom fold_hook: rewrite call("sq", t) -> mul(t, t).
        def sq_hook(
            a: TermArena, op: OpTag, kids: tuple[int, ...], lit: Any
        ) -> int | None:
            if op is OpTag.CALL and lit == "sq" and len(kids) == 1:
                return a.mul(kids[0], kids[0])
            return None

        hooked = TermArena(fold_hook=sq_hook)
        v = hooked.var("v")
        assert hooked.call("sq", v) == hooked.mul(v, v)

    def test_all_core_ops_and_traits(self) -> None:
        arena = TermArena()
        i = arena.var("i")
        n = arena.var("n")
        x_i = arena.intern("load", "x", i)
        c3 = arena.intern("const", 3)
        aff = arena.intern("add", arena.intern("mul", c3, i), arena.const(1))
        cond = arena.intern("cmp", "<", i, n)
        sel = arena.intern("select", cond, x_i, arena.const(0.0))
        called = arena.intern("call", "sqrt", arena.intern("call", "abs", sel))
        bound = arena.intern(
            "let", "t", called, arena.intern("add", arena.var("t"), arena.var("t"))
        )
        red = arena.intern(
            "reduce",
            "sum",
            ("k",),
            arena.load("x", arena.var("k")),
            ((arena.const(0), n),),
        )

        # Trait bitmasks computed in O(1) at intern time.
        assert TraitMask.AFFINE in arena.traits(aff)
        assert TraitMask.MEMORY_READ not in arena.traits(aff)
        assert TraitMask.MEMORY_READ in arena.traits(x_i)
        assert TraitMask.HAS_CONTROL in arena.traits(sel)
        assert TraitMask.MEMORY_READ in arena.traits(sel)
        assert TraitMask.REDUCTION in arena.traits(red)
        assert TraitMask.MEMORY_READ in arena.traits(red)
        assert TraitMask.CONSTANT in arena.traits(c3)

        # Evaluate let + load + select + call + reduce.
        arr = [4.0, -9.0, 16.0, 25.0]
        assert arena.evaluate(
            bound, {"i": 1, "n": 4}, arrays={"x": arr}
        ) == pytest.approx(6.0)
        assert arena.evaluate(
            bound, {"i": 5, "n": 4}, arrays={"x": arr}
        ) == pytest.approx(0.0)
        assert arena.evaluate(red, {"n": 4}, arrays={"x": arr}) == pytest.approx(36.0)

        # Evaluate div, floordiv, mod, pow, neg, sub.
        a = arena.var("a")
        b = arena.var("b")
        env = {"a": 11, "b": 4}
        assert arena.evaluate(arena.sub(a, b), env) == 7
        assert arena.evaluate(arena.div(a, b), env) == pytest.approx(2.75)
        assert arena.evaluate(arena.floordiv(a, b), env) == 2
        assert arena.evaluate(arena.mod(a, b), env) == 3
        assert arena.evaluate(arena.pow(b, arena.const(3)), env) == 64
        assert arena.evaluate(arena.neg(a), env) == -11

    def test_intern_expr_to_expr_round_trip(self) -> None:
        import lanky.terms as lt
        import pymbolic.primitives as prim

        from loopty.ir.term import Difference

        arena = TermArena()
        x = lt.Var("x")
        y = lt.Var("y")
        i = lt.Var("i")
        arr = lt.Var("A")

        exprs = [
            lt.Add((lt.Product((0.25, x)), lt.Product((0.75, y)))),
            Difference((x, -1)),
            lt.Quotient(x, y),
            lt.FloorDiv(i, 2),
            lt.Remainder(i, 3),
            lt.Power(x, 2),
            lt.Abs(x),
            lt.Elementary("sqrt", x),
            lt.Extremum("max", (x, y)),
            lt.Extremum("min", (x, y)),
            lt.Subscript(arr, (i, lt.Add((i, 1)))),
            prim.If(lt.Comparison(x, ">", 0.0), x, 0.0),
            lt.LogicalAnd(
                (lt.Comparison(i, ">=", 0), lt.LogicalNot(lt.Comparison(i, "==", 5)))
            ),
            prim.Sum((prim.Variable("x"), prim.Product((2, prim.Variable("y"))))),
        ]

        env = {"x": 9.0, "y": 3.0, "i": 5}
        arrays = {"A": np.arange(100, dtype=np.float64).reshape(10, 10)}

        for expr in exprs:
            nid = arena.intern_expr(expr)
            for dialect in ("lanky", "pymbolic"):
                rebuilt = arena.to_expr(nid, dialect=dialect)
                nid_rt = arena.intern_expr(rebuilt)
                assert nid_rt == nid, (
                    f"Round-trip NodeId mismatch for {expr!r} ({dialect})"
                )

            # Check numerical evaluation parity against lanky.terms.evaluate.
            if not isinstance(expr, prim.If | lt.Subscript | prim.Sum):
                expected = lt.evaluate(expr, env)
                got = arena.evaluate(nid, env, arrays=arrays)
                assert got == pytest.approx(expected)

    def test_pruning_cost_and_dump(self) -> None:
        arena = TermArena()
        x = arena.var("x")
        y = arena.var("y")
        _dead_1 = arena.add(arena.mul(x, x), arena.const(42))
        _dead_2 = arena.call("exp", y)

        live_expr = arena.add(arena.load("A", x), arena.const(1.5))
        cost = arena.cost(live_expr)
        assert isinstance(cost, ArenaCost)
        assert cost.node_count == 4  # var(x), load(A, x), const(1.5), add
        assert cost.total_arena_nodes == len(arena)
        assert cost.total_arena_nodes > cost.node_count
        assert cost.depth == 3
        assert cost.memory_reads == 1
        assert cost.op_histogram == {"var": 1, "load": 1, "const": 1, "add": 1}
        assert arena.node_count(live_expr) == 4
        assert arena.depth(live_expr) == 3
        assert "%0 =" in arena.dump(live_expr)

        pruned, remap = arena.prune([live_expr])
        assert len(pruned) == 4
        new_root = remap[live_expr]
        assert pruned.evaluate(
            new_root, {"x": 2}, arrays={"A": [10.0, 20.0, 30.0]}
        ) == pytest.approx(31.5)

    def test_throughput_5000_nodes_dedup(self) -> None:
        arena = TermArena()
        # Flush prior pytest garbage and pause cyclic GC during the tight
        # allocation benchmark so an unrelated Gen2 heap sweep on loaded CI
        # runners cannot contaminate the TermArena throughput timer.
        gc.collect()
        was_gc_enabled = gc.isenabled()
        gc.disable()
        try:
            t0 = time.perf_counter()
            x = arena.var("x")
            ids = []
            # Intern 6,000 unique nodes + 6,000 duplicate nodes with swapped operands.
            for k in range(1, 3001):
                ck = arena.const(k)
                n1 = arena.add(x, ck)
                n2 = arena.mul(n1, ck)
                # Duplicate via commuted operand order: must deduplicate in O(1).
                assert arena.add(ck, x) == n1
                assert arena.mul(ck, n1) == n2
                ids.append(n2)
            elapsed = time.perf_counter() - t0
        finally:
            if was_gc_enabled:
                gc.enable()
        assert len(arena) >= 5000
        assert elapsed < 2.0, f"Interning 9000+ nodes took too long: {elapsed:.3f}s"
        assert arena.evaluate(ids[-1], {"x": 2}) == (2 + 3000) * 3000


# ===========================================================================
# 2. LIR Dialect & Verifier Tests (Phase 2: MLIR scf-style IR)
# ===========================================================================


class TestLIRDialectAndVerifier:
    def test_lir_types_and_address_spaces(self) -> None:
        assert {s.value for s in AddressSpace} == {
            "global",
            "shared",
            "private",
            "constant",
        }
        assert F32.c_type == "float" and F32.byte_width == 4
        assert F64.c_type == "double" and F64.byte_width == 8
        assert I32.c_type == "int32_t" and I32.byte_width == 4
        assert I64.c_type == "int64_t" and I64.byte_width == 8
        assert U32.c_type == "uint32_t" and U32.byte_width == 4
        assert U64.c_type == "uint64_t" and U64.byte_width == 8
        assert BOOL.c_type == "bool" and BOOL.byte_width == 1

        vec4 = LIRType.f64(lanes=4)
        assert vec4.is_vector and vec4.lanes == 4 and vec4.byte_width == 32
        assert LIRType.from_dtype(np.float32) == F32
        assert LIRType.from_dtype(np.float64) == F64
        assert LIRType.from_dtype(Real) == F64

        with pytest.raises(ValueError):
            LIRType("f128")
        with pytest.raises(ValueError):
            LIRType("f64", lanes=0)

    def test_valid_kernel_with_alloc_let_atomic_uniform_barrier(self) -> None:
        n = LIRVar("n", I64)
        i = LIRVar("i", I64)
        kernel_ir = LIRKernel(
            name="staged_scale",
            params=(
                LIRParam(
                    "x",
                    F64,
                    shape=(n,),
                    address_space=AddressSpace.GLOBAL,
                    readonly=True,
                ),
                LIRParam("y", F64, shape=(n,), address_space=AddressSpace.GLOBAL),
                LIRParam("total", F64, shape=(1,), address_space=AddressSpace.GLOBAL),
                LIRParam("n", I64, shape=(), address_space=AddressSpace.PRIVATE),
            ),
            body=(
                LIRAlloc("tile", F64, shape=(n,), address_space=AddressSpace.SHARED),
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    parallel=True,
                    unroll=4,
                    vector_lanes=4,
                    body=(
                        LIRLet("v", LIRLoad("x", (i,), F64, AddressSpace.GLOBAL)),
                        LIRStore(
                            "tile",
                            (i,),
                            LIRBinary("*", LIRVar("v", F64), LIRConst(2.0, F64), F64),
                            AddressSpace.SHARED,
                        ),
                    ),
                ),
                LIRIf(
                    cond=LIRBinary(">", n, LIRConst(0, I64), BOOL),
                    uniform=True,
                    then_body=(LIRBarrier(AddressSpace.SHARED),),
                ),
                LIRFor(
                    var="i",
                    start=0,
                    stop=n,
                    step=1,
                    body=(
                        LIRStore(
                            "y",
                            (i,),
                            LIRLoad("tile", (i,), F64, AddressSpace.SHARED),
                            AddressSpace.GLOBAL,
                        ),
                        LIRAtomic(
                            op="add",
                            buffer="total",
                            indices=(LIRConst(0, I64),),
                            value=LIRLoad("tile", (i,), F64, AddressSpace.SHARED),
                            address_space=AddressSpace.GLOBAL,
                        ),
                    ),
                ),
            ),
        )

        assert verify_lir(kernel_ir) == []
        c_code = emit_c(kernel_ir)
        assert "void staged_scale(" in c_code
        assert "/* lir.barrier(shared) */" in c_code
        assert "/* lir.for: parallel, unroll=4, vector_lanes=4 */" in c_code

    def test_verify_lir_rejects_undefined_buffer(self) -> None:
        bad = LIRKernel(
            name="undef_buf",
            params=(LIRParam("n", I64),),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=LIRVar("n", I64),
                    body=(
                        LIRStore(
                            "missing_y",
                            (LIRVar("i", I64),),
                            LIRLoad("missing_x", (LIRVar("i", I64),), F64),
                        ),
                    ),
                ),
            ),
        )
        errs = verify_lir(bad)
        assert any("undefined buffer 'missing_y'" in e for e in errs)
        assert any("undefined buffer 'missing_x'" in e for e in errs)

    def test_verify_lir_rejects_zero_and_negative_step(self) -> None:
        for bad_step in (0, -2):
            bad = LIRKernel(
                name="bad_step",
                params=(LIRParam("n", I64),),
                body=(
                    LIRFor(
                        var="i",
                        start=0,
                        stop=LIRVar("n", I64),
                        step=bad_step,
                        body=(),
                    ),
                ),
            )
            errs = verify_lir(bad)
            assert any("positive non-zero" in e for e in errs)

    def test_verify_lir_rejects_divergent_barrier(self) -> None:
        bad = LIRKernel(
            name="div_barrier",
            params=(
                LIRParam("x", F64, shape=(LIRVar("n", I64),), readonly=True),
                LIRParam("n", I64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=LIRVar("n", I64),
                    body=(
                        LIRIf(
                            cond=LIRBinary(
                                ">",
                                LIRLoad("x", (LIRVar("i", I64),), F64),
                                LIRConst(0.0, F64),
                                BOOL,
                            ),
                            uniform=False,
                            then_body=(LIRBarrier(AddressSpace.SHARED),),
                        ),
                    ),
                ),
            ),
        )
        errs = verify_lir(bad)
        assert any("divergent" in e for e in errs)

    def test_verify_lir_rejects_address_space_const_write_and_type_errors(self) -> None:
        n = LIRVar("n", I64)
        bad = LIRKernel(
            name="bad_spaces",
            params=(
                LIRParam("c", F64, shape=(n,), address_space=AddressSpace.CONSTANT),
                LIRParam("y", F64, shape=(n,), address_space=AddressSpace.GLOBAL),
                LIRParam("n", I64),
            ),
            body=(
                # Write to CONSTANT + wrong space + rank mismatch + dtype mismatch.
                LIRStore(
                    "c",
                    (LIRConst(0, I64),),
                    LIRConst(1.0, F64),
                    address_space=AddressSpace.CONSTANT,
                ),
                LIRStore(
                    "y",
                    (LIRConst(0, I64), LIRConst(1, I64)),
                    LIRLoad("c", (LIRConst(0, I64),), F64, AddressSpace.SHARED),
                    address_space=AddressSpace.GLOBAL,
                ),
                LIRStore(
                    "y",
                    (LIRConst(0, I64),),
                    LIRConst(42, I64),
                    address_space=AddressSpace.GLOBAL,
                ),
                LIRAtomic(
                    op="add",
                    buffer="y",
                    indices=(LIRConst(0, I64),),
                    value=LIRConst(1.0, F64),
                    address_space=AddressSpace.PRIVATE,
                ),
            ),
        )
        errs = verify_lir(bad)
        assert any("CONSTANT" in e for e in errs)
        assert any("address space 'shared'" in e for e in errs)
        assert any("expected 1" in e for e in errs)
        assert any("value type i64 does not match" in e for e in errs)
        assert any("GLOBAL or SHARED" in e for e in errs)

    def test_arena_to_lir_expr_bridge(self, tmp_path: Path) -> None:
        arena = TermArena()
        i = arena.var("i")
        xi = arena.load("x", i)
        # f(x) = sqrt(abs(x)) + 2.0 * x
        expr_id = arena.add(
            arena.call("sqrt", arena.call("abs", xi)),
            arena.mul(arena.const(2.0), xi),
        )
        lir_expr = arena_expr_to_lir(
            arena,
            expr_id,
            var_types={"i": I64},
            buffer_types={"x": (F64, AddressSpace.GLOBAL)},
        )
        k = LIRKernel(
            name="arena_bridge",
            params=(
                LIRParam("x", F64, shape=(LIRVar("n", I64),), readonly=True),
                LIRParam("y", F64, shape=(LIRVar("n", I64),)),
                LIRParam("n", I64),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=LIRVar("n", I64),
                    body=(LIRStore("y", (LIRVar("i", I64),), lir_expr),),
                ),
            ),
        )
        assert verify_lir(k) == []
        lib = _compile_c_shared(emit_c(k), tmp_path, "arena_bridge")
        fn = lib.arena_bridge
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
        x_np = np.array([-4.0, 0.0, 9.0, 16.0], dtype=np.float64)
        y_np = np.zeros_like(x_np)
        fn(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x_np.size,
        )
        expected = np.sqrt(np.abs(x_np)) + 2.0 * x_np
        np.testing.assert_allclose(y_np, expected, rtol=1e-14, atol=1e-14)


# ===========================================================================
# 3. End-to-End @kernel -> Term -> LIR -> verify_lir -> emit_c -> Execute
# ===========================================================================


@kernel
def _k_stencil_1d(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if 0 < i and i < y.dom.size - 1:
            y[i] = 0.25 * x[i - 1] + 0.5 * x[i] + 0.25 * x[i + 1]
        else:
            y[i] = x[i]


@kernel
def _k_matvec(
    A: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def _k_accum_matvec(
    A: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = 0.0
        for j in x.dom:
            y[i] += A[i, j] * x[j]


@kernel
def _k_vec_sum(x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):  # noqa: F821
    out[0] = reduce_sum(x[i] for i in x.dom)


@kernel
def _k_vec_max(x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):  # noqa: F821
    if x.dom.size > 0:
        out[0] = reduce_max(x[i] for i in x.dom)


@kernel
def _k_relu(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if x[i] > 0.0:
            y[i] = x[i]
        else:
            y[i] = 0.0


class TestEndToEndTermToLIRToC:
    def test_stencil_1d_parity(self, tmp_path: Path) -> None:
        lir = lower_term_to_lir(_k_stencil_1d.term)
        assert verify_lir(lir) == []
        c_src = emit_c(lir)
        lib = _compile_c_shared(c_src, tmp_path, "_k_stencil_1d")
        fn = lib._k_stencil_1d
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]

        rng = np.random.default_rng(42)
        for n_val in (1, 2, 3, 17, 64):
            x_np = rng.standard_normal(n_val).astype(np.float64)
            y_ref = Arr.zeros(n_val)
            _k_stencil_1d(Arr.from_numpy(x_np.copy()), y_ref)

            y_c = np.full(n_val, -999.0, dtype=np.float64)
            fn(
                x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n_val,
            )
            np.testing.assert_allclose(y_c, y_ref.numpy(), rtol=1e-14, atol=1e-14)

    def test_matvec_reduce_and_accumulate_parity(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(7)
        m_val, n_val = 9, 13
        A_np = np.ascontiguousarray(
            rng.standard_normal((m_val, n_val)), dtype=np.float64
        )
        x_np = rng.standard_normal(n_val).astype(np.float64)

        for kern in (_k_matvec, _k_accum_matvec):
            lir = lower_term_to_lir(kern.term)
            assert verify_lir(lir) == []
            lib = _compile_c_shared(emit_c(lir), tmp_path, kern.term.name)
            fn = getattr(lib, kern.term.name)
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
                ctypes.c_int64,
            ]

            y_ref = Arr.zeros(m_val)
            kern(Arr.from_numpy(A_np.copy()), Arr.from_numpy(x_np.copy()), y_ref)

            y_c = np.full(m_val, -123.0, dtype=np.float64)
            fn(
                A_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                m_val,
                n_val,
            )
            np.testing.assert_allclose(y_c, y_ref.numpy(), rtol=1e-13, atol=1e-13)

    def test_reductions_and_data_dependent_branch_parity(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(123)
        x_np = rng.standard_normal(31).astype(np.float64)

        for kern in (_k_vec_sum, _k_vec_max):
            lir = lower_term_to_lir(kern.term)
            assert verify_lir(lir) == []
            lib = _compile_c_shared(emit_c(lir), tmp_path, kern.term.name)
            fn = getattr(lib, kern.term.name)
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
            ]
            out_ref = Arr.zeros(1)
            kern(Arr.from_numpy(x_np.copy()), out_ref)

            out_c = np.zeros(1, dtype=np.float64)
            fn(
                x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_np.size,
            )
            np.testing.assert_allclose(out_c, out_ref.numpy(), rtol=1e-13, atol=1e-13)

        # Data-dependent ReLU branch.
        lir_relu = lower_term_to_lir(_k_relu.term)
        assert verify_lir(lir_relu) == []
        lib_relu = _compile_c_shared(emit_c(lir_relu), tmp_path, "_k_relu")
        fn_relu = lib_relu._k_relu
        fn_relu.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
        y_ref = Arr.zeros(x_np.size)
        _k_relu(Arr.from_numpy(x_np.copy()), y_ref)
        y_c = np.full_like(x_np, -1.0)
        fn_relu(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x_np.size,
        )
        np.testing.assert_allclose(y_c, y_ref.numpy(), rtol=1e-15, atol=1e-15)


# ===========================================================================
# 4. Strict Import-Isolation Tests (Zero loopy; Zero islpy in arena)
# ===========================================================================


class TestZeroLoopyIsolation:
    def _ast_imported_roots(self, path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        return roots

    def test_static_ast_imports_have_no_loopy(self) -> None:
        arena_imports = self._ast_imported_roots(
            REPO_SRC / "loopty" / "ir" / "arena.py"
        )
        lir_files = sorted((REPO_SRC / "loopty" / "ir" / "lir").rglob("*.py"))
        assert lir_files, "Expected lir package files"
        lir_imports: set[str] = set()
        for path in lir_files:
            lir_imports |= self._ast_imported_roots(path)

        assert "loopy" not in arena_imports
        assert "islpy" not in arena_imports
        assert "loopy" not in lir_imports

    def test_runtime_subprocess_imports_no_loopy(self) -> None:
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{REPO_SRC}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_SRC)
        )

        # 1) Importing arena & running operations imports neither loopy nor islpy.
        script_arena = (
            "import sys\n"
            "from loopty.ir.arena import TermArena\n"
            "a = TermArena()\n"
            "r = a.add(a.var('x'), a.const(1))\n"
            "assert a.evaluate(r, {'x': 4}) == 5\n"
            "assert 'loopy' not in sys.modules, 'loopy imported by arena'\n"
            "assert 'islpy' not in sys.modules, 'islpy imported by arena'\n"
        )
        res1 = subprocess.run(
            [sys.executable, "-c", script_arena],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res1.returncode == 0, res1.stderr

        # 2) Importing lir + lowering Term + verifying + emitting C uses zero loopy.
        script_lir = (
            "import sys\n"
            "import islpy as isl\n"
            "import lanky.terms as lt\n"
            "from lanky.prelude import Real\n"
            "from loopty.ir.term import Access, ArrType, Stmt, Term\n"
            "from loopty.ir.lir import lower_term_to_lir, verify_lir, emit_c\n"
            "xi = lt.Subscript(lt.Var('x'), lt.Var('i'))\n"
            "t = Term(\n"
            "    name='scale',\n"
            "    params=(\n"
            "        ('x', ArrType((lt.Var('n'),), Real, (False,))),\n"
            "        ('y', ArrType((lt.Var('n'),), Real, (False,))),\n"
            "    ),\n"
            "    sizes=('n',),\n"
            "    stmts=(\n"
            "        Stmt(\n"
            "            id='S0',\n"
            "            inames=('i',),\n"
            "            domain=isl.Set('[n] -> { [i] : 0 <= i < n }'),\n"
            "            assignee=Access('y', (lt.Var('i'),)),\n"
            "            expr=lt.Product((2.0, xi)),\n"
            "            kind='assign',\n"
            "            guard=None,\n"
            "            where='test',\n"
            "            order=(0, 0),\n"
            "        ),\n"
            "    ),\n"
            "    post=None,\n"
            ")\n"
            "k = lower_term_to_lir(t)\n"
            "assert verify_lir(k) == []\n"
            "code = emit_c(k)\n"
            "assert 'void scale(' in code\n"
            "assert 'loopy' not in sys.modules, 'loopy imported by lir'\n"
        )
        res2 = subprocess.run(
            [sys.executable, "-c", script_lir],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res2.returncode == 0, res2.stderr

    def test_unused_imports_sanity(self) -> None:
        # Exercise remaining exported expr nodes (LIRUnary, LIRSelect, LIRCall, LIRCast)
        # through verify_lir and emit_c.
        x = LIRVar("x", F64)
        expr = LIRSelect(
            cond=LIRBinary(">", x, LIRConst(0.0, F64), BOOL),
            then_val=LIRCall("exp", (LIRUnary("-", x, F64),), F64),
            else_val=LIRCast(LIRConst(1, I32), F64),
            dtype=F64,
        )
        k = LIRKernel(
            name="expr_smoke",
            params=(
                LIRParam("x", F64),
                LIRParam("out", F64, shape=(1,)),
            ),
            body=(LIRStore("out", (LIRConst(0, I64),), expr),),
        )
        assert verify_lir(k) == []
        c = emit_c(k)
        assert "exp((" in c
        assert math.isfinite(1.0)
        assert U32.is_int and U64.is_int and not U32.is_signed
