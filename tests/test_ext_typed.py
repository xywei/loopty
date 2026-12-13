"""Check the typed source against the previously hand-described CUDA kernel."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from benchmarks.kernels import Epilogue, Gemm, Simd, gemms, match_gemms, specialize
from lanky.check import import_path
from lanky.terms import Var

from loopty import Schedule

ROOT = Path(__file__).resolve().parents[1]
example = import_path(str(ROOT / "examples/typed_gemm.py"))


def test_typed_profile_and_named_plan():
    profiler = import_path(str(ROOT / "benchmarks/profile_mma.py"))
    benchmark = import_path(str(ROOT / "benchmarks/fused_gemm.py"))
    shape = (1024, 1024, 1024)
    built = profiler.build(shape, 2, (2, 4), 8, 3, 8, "AB", 3)
    previous = Gemm(*shape, allow_mma=True, epilogue=Epilogue(bias=True, relu=True))
    assert benchmark.specialize(shape, scale=1.0, relu=True) == previous
    assert built.source() == previous.build(built.schedule).source()
    chain = gemms(Schedule(example.linear), m=1024, n=1024, k=1024)
    with pytest.raises(ValueError, match="MMA"):
        chain.plan(built.schedule)
    (step,) = chain.plan(built.schedule, allow_mma=True).steps
    assert (step.left, step.right, step.bias, step.output) == ("A", "B", "b", "C")
    assert step.kernel.source() == built.source()


def test_rectangular_inputs_and_bias_binding():
    s = specialize(Schedule(example.matmul), m=2, n=3, k=4)
    a = np.arange(8.0).reshape(2, 4)
    b = np.arange(12.0).reshape(4, 3)
    np.testing.assert_array_equal(s.build(Simd()).run(a, b), a @ b)
    (p,) = gemms(Schedule(example.linear), m=2, n=3, k=4)
    with pytest.raises(ValueError, match="needs input buffer b"):
        p.prepare(dict(A=a, B=b), Simd())
    bias = np.array([2.0, -80.0, -20.0])
    ref = np.maximum(a @ b + bias, 0.0)
    sel = p.tune(dict(A=a, B=b, b=bias), [], reference=ref, include_blas=True, rounds=1)
    np.testing.assert_array_equal(sel.run(), ref)


def test_refuse_different_condition_or_row_bias():
    term = Schedule(example.linear).term
    (stmt,) = term.stmts
    expr = stmt.expr
    total, bias = expr.else_.children
    row = replace(expr.else_, children=(total, Var("b")[Var("i")]))
    for changed, reason in [
        (replace(expr, then=-0.0), "ReLU"),
        (replace(expr, else_=total), "ReLU"),
        (row, "column bias"),
    ]:
        altered = replace(term, stmts=(replace(stmt, expr=changed),))
        with pytest.raises(ValueError, match=reason):
            match_gemms(altered, m=4, n=4, k=4)
