"""``Schedule.split_complex()``: one complex kernel, computed in real arithmetic."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Complex,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    derive,
    dims,
    kernel,
    reduce_max,
    reduce_sum,
    scratch,
)
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.math import conj, exp, where
from loopty.perf.tools.inspect_tools import check_against_native
from loopty.schedule.helpers import IllegalCast
from loopty.verify.decided import Outcome

n, m = dims("n m")
RAGGED = Arr[Fin[n], Ragged("near"), Complex]


# {{{ kernels


@kernel
def phased(w: RAGGED, v: RAGGED, d: Arr[Fin[n], Real], out: Arr[Fin[n], Complex]):
    """A ragged loop, scratch, a conjugate, a real factor and a sum."""
    for t in out.dom:
        z = scratch((2,), dtype=np.complex128)
        z[0] = reduce_sum(w[t, j] * v[t, j] for j in w.dom[t])
        z[1] = conj(z[0]) * d[t]
        out[t] = z[0] * z[1] + 2.0 * z[1] - 1j * z[0]


@kernel
def in_place(x: Arr[Fin[n], Complex], a: Complex, y: Arr[Fin[n], Complex]):
    for i in y.dom:
        y[i] += a * x[i]
        y[i] *= x[i]


@kernel
def by_sign(x: Arr[Fin[n], Complex], y: Arr[Fin[n], Complex], c: Arr[Fin[n], Real]):
    for i in y.dom:
        if x[i].real > 0:
            y[i] = x[i] * x[i]
        else:
            y[i] = where(x[i].imag > x[i].real, -x[i], 2.0)
        if x[i] == 0:
            c[i] = 1.0
        else:
            c[i] = abs(x[i]) ** 2 + x[i].imag


@kernel
def sums(x: Arr[Fin[n], Fin[m], Complex], y: Arr[Fin[n], Complex],
         r: Arr[Fin[n], Real], big: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i] if x[i, j].real > 0)
        r[i] = reduce_sum((conj(x[i, j]) * x[i, j]).real for j in x.dom[i])
        big[i] = 0.0
        if x.dom[i].size > 0:
            big[i] = reduce_max(abs(x[i, j]) for j in x.dom[i])


@kernel
def quotients(x: Arr[Fin[n], Complex], a: Arr[Fin[n], Complex],
              d: Arr[Fin[n], Real], y: Arr[Fin[n], Complex]):
    for i in y.dom:
        y[i] = x[i] / a[i] + 1.0 / a[i] + x[i] / d[i] + a[i] ** 5 + a[i] ** -2


@kernel
def turned(x: Arr[Fin[n], Real], z: Arr[Fin[n], Complex], y: Arr[Fin[n], Complex]):
    for i in y.dom:
        y[i] = exp(1j * x[i]) * exp(z[i])


@kernel
def single(x: Arr[Fin[n], np.complex64], d: Arr[Fin[n], np.float32],
           y: Arr[Fin[n], np.complex64]):
    for i in y.dom:
        y[i] = d[i] * x[i] * (0.5 - 2j) + x[i] / 3.0


@kernel
def mass(d: Arr[Fin[n], Real], x: Arr[Fin[n], Complex], y: Arr[Fin[n], Complex]):
    for i in y.dom:
        y[i] = d[i] * x[i]


KERNELS = (phased, in_place, by_sign, sums, quotients, turned, single, mass)

# }}}


def inputs(knl, size: int, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    counts = np.arange(size) * 7 % 5
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    out = {}
    for name, typ in knl.term.params:
        sort = getattr(typ, "dtype", typ)
        dtype = {"Complex": np.complex128, "Real": np.float64}.get(
            getattr(sort, "name", None), sort
        )
        ragged = any(getattr(typ, "ragged", ()))
        shape = (int(offsets[-1]),) if ragged else tuple(
            {"n": size, "m": 3}[str(axis)] for axis in getattr(typ, "axes", ())
        )
        value = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        if not issubclass(dtype, np.complexfloating):
            value = value.real
        value = np.asarray(value).astype(dtype)
        if size:
            value.reshape(-1)[:1] = 0 if name in ("x", "out") else 1
        out[name] = Rows(value, offsets=offsets) if ragged else value
        if not shape:
            out[name] = dtype(value[()])
    return out


def fresh(given: dict) -> dict:
    return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in given.items()}


def natively(knl, given: dict) -> dict:
    want = {k: v.numpy() if isinstance(v, Rows) else v for k, v in fresh(given).items()}
    with np.errstate(all="ignore"):
        knl(**want)
    return want


def same(got: dict, want: dict, rtol: float) -> None:
    for name, value in got.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_allclose(value, want[name], rtol=rtol, atol=rtol)


@pytest.mark.parametrize("knl", KERNELS, ids=lambda knl: knl.__name__)
def test_a_call_takes_the_arrays_of_the_complex_kernel(knl) -> None:
    schedule = Schedule(knl, target="c").split_complex()
    assert not any(f.outcome is Outcome.REFUTED for f in schedule.facts()
                   if hasattr(f, "outcome"))
    rtol = 1e-6 if knl is single else 1e-13
    runs = schedule.compiled(), schedule.compile_c()
    for size in (0, 1, 7):
        given = inputs(knl, size)
        want = natively(knl, given)
        for run in runs:
            got = fresh(given)
            run(**got)
            same(got, want, rtol)


@pytest.mark.parametrize("knl", KERNELS, ids=lambda knl: knl.__name__)
def test_on_opencl(knl) -> None:
    cl = pytest.importorskip("pyopencl")
    try:
        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error as error:
        pytest.skip(f"no OpenCL device: {error}")
    schedule = Schedule(knl, target="opencl").split_complex()
    given = inputs(knl, 7)
    want = natively(knl, given)
    got = {k: v.numpy() if isinstance(v, Rows) else v for k, v in fresh(given).items()}
    LoopyExecutor(queue=queue).run(schedule, **got)
    same(got, want, 1e-6 if knl is single else 1e-12)


@pytest.mark.parametrize("target", ["c", "opencl", "cuda"])
def test_no_target_computes_with_complex_numbers(target) -> None:
    for knl in KERNELS:
        code = emit_code(Schedule(knl, target=target).split_complex())
        assert "complex" not in code.replace("_split_complex", "")
        assert "cdouble" not in code and "cfloat" not in code


def test_in_parallel_lanes() -> None:
    schedule = Schedule(in_place, target="c").split_complex()
    given = inputs(in_place, 37)
    want = natively(in_place, given)
    for made in (
        schedule.parallel(in_place.i),
        schedule.vectorize(in_place.i, 4),
        schedule.simd(in_place.i),
    ):
        got = fresh(given)
        made.compiled()(**got)
        same(got, want, 1e-13)


def test_a_real_factor_is_two_products() -> None:
    code = emit_code(Schedule(mass, target="c").split_complex())
    body = code[code.index("{"):]
    assert "y_re[i] = d[i] * x_re[i];" in body
    assert "y_im[i] = d[i] * x_im[i];" in body


def test_two_real_arrays_are_not_copied() -> None:
    run = Schedule(mass, target="c").split_complex().compiled()
    d, x = np.array([2.0, 3.0]), np.array([1 + 2j, 3 - 4j])
    y = np.zeros(2), np.zeros(2)
    out = run(d=d, x=(x.real.copy(), x.imag.copy()), y=y)
    np.testing.assert_array_equal(y[0] + 1j * y[1], d * x)
    assert out["y"][0] is y[0] and out["y"][1] is y[1]
    # by name, and one after the other, as the split kernel lists them
    run(d=d, x_re=x.real.copy(), x_im=x.imag.copy(), y_re=y[1], y_im=y[0])
    np.testing.assert_array_equal(y[1] + 1j * y[0], d * x)

    native = Schedule(mass, target="c").split_complex().compile_c()
    native.bind(d, (x.real.copy(), x.imag.copy()), y)()
    np.testing.assert_array_equal(y[0] + 1j * y[1], d * x)
    native(d, x.real.copy(), x.imag.copy(), y[1], y[0])
    np.testing.assert_array_equal(y[1] + 1j * y[0], d * x)


def test_a_part_that_is_not_read_is_not_a_parameter() -> None:
    @kernel
    def halves(a: Arr[Fin[n], Complex], b: Arr[Fin[n], Complex], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = a[i].real * b[i].imag

    schedule = Schedule(halves, target="c").split_complex()
    assert [name for name, _typ in schedule.term.params] == ["a_re", "b_im", "y"]
    a, b, y = np.array([2 + 9j]), np.array([9 + 3j]), np.zeros(1)
    run = schedule.compiled()
    run(a=a, b=(b.real.copy(), b.imag.copy()), y=y)
    assert y == [6.0]
    run(b.real.copy() / 9, b.imag.copy(), y)
    assert y == [3.0]


def test_a_complex_array_may_have_strides() -> None:
    x, y = np.arange(12) * (1 - 1j), np.zeros((6, 2), np.complex128)
    out = Schedule(mass, target="c").split_complex().compiled()(
        d=np.ones(6), x=x[::2], y=y[:, 1]
    )
    np.testing.assert_array_equal(y, np.stack([0 * x[::2], x[::2]], 1))
    assert out["y"].base is y


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"x": np.zeros(2, np.complex64)}, TypeError, r"x\.astype\(np\.complex128\)"),
        ({"x": np.zeros(2)}, TypeError, r"its parts as \(x_re, x_im\)"),
        ({"x": (np.zeros(2),)}, TypeError, "not a tuple of 1"),
        ({"y": "x"}, ValueError, "share storage"),
        ({"z": np.zeros(2)}, TypeError, "no parameter z"),
    ],
)
def test_wrong_arguments(change, error, message) -> None:
    given = inputs(mass, 2)
    change = {k: given[v] if isinstance(v, str) else v for k, v in change.items()}
    with pytest.raises(error, match=message):
        Schedule(mass, target="c").split_complex().compiled()(**{**given, **change})


def test_what_keeps_its_arrays_wants_the_parts() -> None:
    schedule = Schedule(mass, target="c").split_complex()
    given = inputs(mass, 2)
    with pytest.raises(TypeError, match=r"bind\(\) keeps .* x=\(x_re, x_im\)"):
        schedule.compile_c().bind(**given)
    with pytest.raises(TypeError, match=r"prepare\(\) keeps"):
        schedule.compiled().prepare(**given)
    given["y"].flags.writeable = False
    with pytest.raises(ValueError, match="stores into y, and the array is read-only"):
        schedule.compiled()(**given)


def test_what_has_no_formula_is_refused() -> None:
    from loopty.math import sqrt

    @kernel
    def rooted(x: Arr[Fin[n], Complex], y: Arr[Fin[n], Complex]):
        for i in y.dom:
            y[i] = sqrt(x[i])

    with pytest.raises(IllegalCast, match=r"sqrt\(x\[i\]\) .* has no real formula"):
        Schedule(rooted, target="c").split_complex()

    @kernel
    def named(x: Arr[Fin[n], Complex], x_re: Arr[Fin[n], Real]):
        for i in x.dom:
            x[i] = x[i] * x_re[i]

    with pytest.raises(IllegalCast, match="rename one of them"):
        Schedule(named, target="c").split_complex()


def test_a_wrong_formula_is_caught(monkeypatch) -> None:
    from loopty.schedule import split_complex

    good = split_complex._product
    monkeypatch.setattr(  # the parts of a * conj(b)
        split_complex, "_product",
        lambda a, b: good(a, (b[0], split_complex._neg(b[1]))),
    )
    with pytest.raises(IllegalCast, match="do not make its value on test numbers"):
        Schedule(by_sign, target="c").split_complex()


# {{{ infinities, nan and large numbers


def _parts(knl, **given) -> np.ndarray:
    given = {k: np.atleast_1d(v) for k, v in given.items()}
    y = np.zeros(1, np.complex128)
    Schedule(knl, target="c").split_complex().compiled()(**given, y=y)
    return y[0]


def test_an_infinite_or_missing_part() -> None:
    inf, nan = np.inf, np.nan
    x = complex(1.0, inf)
    # a real factor touches each part alone, as in C; numpy makes it complex, and
    # its 0 * inf is nan
    assert _parts(mass, d=2.0, x=np.complex128(x)) == complex(2.0, inf)
    with np.errstate(invalid="ignore"):
        assert np.isnan((np.float64(2.0) * np.complex128(x)).real)

    @kernel
    def product(a: Arr[Fin[n], Complex], b: Arr[Fin[n], Complex],
                y: Arr[Fin[n], Complex]):
        for i in y.dom:
            y[i] = a[i] * b[i]

    # two complex factors give what numpy gives: nan here, where C's rule for
    # complex products recovers an infinity
    for a, b in ((x, 1 + 1j), (complex(inf, inf), 1 + 0j), (complex(nan, 1), 1j)):
        with np.errstate(invalid="ignore"):
            want = np.complex128(a) * np.complex128(b)
        got = _parts(product, a=np.complex128(a), b=np.complex128(b))
        np.testing.assert_array_equal([got.real, got.imag], [want.real, want.imag])


def test_a_quotient_and_abs_do_not_overflow_on_the_way() -> None:
    @kernel
    def over(a: Arr[Fin[n], Complex], b: Arr[Fin[n], Complex],
             y: Arr[Fin[n], Complex]):
        for i in y.dom:
            y[i] = a[i] / b[i] + 1j * abs(a[i])

    for a, b in ((3e200 + 4e200j, 1e200 + 2e200j), (3e-200 - 4e-200j, 2e-200 + 0j)):
        want = np.complex128(a) / np.complex128(b) + 1j * abs(a)
        assert abs(_parts(over, a=a, b=b) - want) <= 1e-15 * abs(want)
    with np.errstate(all="ignore"):
        want = np.complex128(1 - 2j) / np.complex128(0)
    got = _parts(over, a=1 - 2j, b=0j)
    assert (got.real, got.imag) == (want.real, want.imag) == (np.inf, -np.inf)


# }}}


def test_the_imaginary_part_of_a_real_kernel() -> None:
    """A kernel with complex numbers and no complex array (#847)."""

    @kernel
    def part(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = (x[i] * (1j * x[i])).imag

    x, y = np.arange(4.0), np.zeros(4)
    Schedule(part, target="c").split_complex().compiled()(x=x, y=y)
    np.testing.assert_array_equal(y, x * x)
    code = emit_code(Schedule(part, target="opencl"))
    assert "cdouble_rmul(x[i], " in code
    cl = pytest.importorskip("pyopencl")
    try:
        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error as error:
        pytest.skip(f"no OpenCL device: {error}")
    y[:] = 0
    LoopyExecutor(queue=queue).run(part, x=x, y=y)
    np.testing.assert_array_equal(y, x * x)


def test_with_other_steps() -> None:
    schedule = Schedule(mass, target="c").split_complex()
    given = inputs(mass, 5)
    want = natively(mass, given)
    got = fresh(given)
    derive(mass).split_complex().schedule("c").compiled()(**got)
    same(got, want, 1e-13)
    # the report compares the complex arrays, not their parts
    for made in (schedule, schedule.compiled()):
        assert set(check_against_native(made, strict=True, **given).outputs) == {"y"}
    moved = schedule.retarget("opencl")
    assert moved.history == ("split_complex()",)
    assert "cdouble" not in emit_code(moved)
    many = {k: np.stack([v, v if k == "d" else 2 * v], -1) for k, v in given.items()}
    schedule.batch("rhs", 2).compiled()(**many)
    np.testing.assert_allclose(many["y"], np.stack([want["y"], 2 * want["y"]], -1))


def test_the_two_sums_can_share_one_loop() -> None:
    @kernel
    def row(w: RAGGED, v: RAGGED, out: Arr[Fin[n], Complex]):
        for t in out.dom:
            out[t] = reduce_sum(w[t, j] * v[t, j] for j in w.dom[t])

    apart = Schedule(row, target="c").split_complex().simd(row.j)
    assert emit_code(apart).count("#pragma omp simd") == 2
    shared = Schedule(row, target="c").expand_reduction(row.out).split_complex()
    assert emit_code(shared).count("for (") == 2
    given = inputs(row, 7)
    want = natively(row, given)
    for made in (apart, shared):
        got = fresh(given)
        made.compiled()(**got)
        same(got, want, 1e-13)


def test_the_formulas_are_tested_and_the_cells_decided() -> None:
    schedule = Schedule(phased, target="c").split_complex()
    said = {fact.kind: fact for fact in schedule.facts()}
    formulas, cells = said["split-complex"], said["split-complex-cells"]
    assert formulas.status is Status.TESTED
    assert "not proved" in formulas.statement and "exact" not in formulas.statement
    assert cells.status is Status.DECIDED and "formula" not in cells.statement
    step = derive(phased).split_complex().steps[-1]
    assert step.status == "tested"
    assert not derive(phased).split_complex().report().all_proved


def test_the_page_runs() -> None:
    page = (Path(__file__).parents[1] / "docs/split-complex.md").read_text()
    code = "\n".join(re.findall(r"^```python\n(.*?)^```$", page, flags=re.M | re.S))
    exec(compile(code, "split-complex.md", "exec"), {"__name__": "page"})
