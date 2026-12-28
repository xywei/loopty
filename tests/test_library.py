"""Functions of a target's library: ``@library``, and the ones loopty ships.

A kernel for a Helmholtz-type problem needs Bessel and Hankel functions,
which numpy has not and every target's library has: glibc's ``jn`` and
``yn`` on C, pyopencl's ``bessel_jn`` and ``bessel_yn`` on OpenCL. A library
function names the symbol each target calls beside a Python body, scipy's
``jv`` here, which is the native run and the reference. These tests hold the
declaration's refusals, the term a traced call makes, the native run against
the reference, the compiled C run against scipy over the orders and the
arguments a Helmholtz kernel uses, at the agreement each function declares, the
differential fact, which compares a library call at the ``approx`` class,
the code cache key, and, on a device, the OpenCL run.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Complex, Int, Real

from loopty import Arr, Fin, Schedule, TraceError, kernel, library
from loopty.backends.executor import LoopyExecutor, emit_code, exactness_of_output
from loopty.backends.lower import LoweringError
from loopty.ir.library import (
    _REGISTRY,
    _VERSION,
    WIDEST,
    LibraryError,
    hankel1,
    refuse_in_array_function,
    registered,
)
from loopty.math import bessel_j, bessel_y, expm1, log1p
from loopty.verify.faithful import KIND
from loopty.verify.tolerance import TOLERANCE

pytest.importorskip("loopy")


@pytest.fixture(autouse=True)
def _registrations_end_with_the_test():
    """A function a test declares is gone after it, as if never declared."""
    saved = dict(_REGISTRY)
    yield
    _REGISTRY.clear()
    _REGISTRY.update(saved)
    _VERSION[0] += 1


@pytest.fixture
def special():
    """``scipy.special``, which the reference runs and the comparisons need."""
    return pytest.importorskip("scipy.special")


def opencl_context():
    """A context on the device ``PYOPENCL_CTX`` names, or a skip."""
    cl = pytest.importorskip("pyopencl")
    try:
        context = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001 - no platform, no device
        pytest.skip(f"no OpenCL device: {exc}")
    if "cl_khr_fp64" not in context.devices[0].extensions.split():
        pytest.skip("device has no double precision")
    return context


def agreement(got, want, within):
    """The worst ratio of a difference to its allowance, loopty's measure.

    ``|a - b| <= within * (|b| + 1)`` per value (:mod:`loopty.verify.tolerance`), a
    value both sides match, an infinity included, agreeing.
    """
    got = np.asarray(got)
    want = np.asarray(want)
    matched = (got == want) | (np.isnan(got) & np.isnan(want))
    with np.errstate(invalid="ignore", over="ignore"):
        ratio = np.abs(got - want) / (within * (np.abs(want) + 1.0))
    ratio = np.where(matched, 0.0, ratio)
    return float(np.max(ratio)) if ratio.size else 0.0


#: The orders and arguments a Helmholtz-type kernel uses.
ORDERS = np.arange(21)
ARGUMENTS = np.logspace(-6, 3, 61)


def grid():
    """Every order beside every argument, flat."""
    k, x = np.meshgrid(ORDERS, ARGUMENTS, indexing="ij")
    return k.reshape(-1).astype(np.int64), x.reshape(-1)


# {{{ kernels


@kernel
def bessels(
    k: Arr[Fin[n], Int],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    j: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """J and Y of each cell's order and argument."""
    for i in x.dom:
        j[i] = bessel_j(k[i], x[i])
        y[i] = bessel_y(k[i], x[i])


@kernel
def low_orders(x: Arr[Fin[n], Real], out: Arr[Fin[n], Fin[4], Real]):  # noqa: F821
    """J and Y of orders 0 and 1, the literal orders of a 2D Helmholtz kernel."""
    for i in x.dom:
        out[i, 0] = bessel_j(0, x[i])
        out[i, 1] = bessel_j(1, x[i])
        out[i, 2] = bessel_y(0, x[i])
        out[i, 3] = bessel_y(1, x[i])


@kernel
def waves(
    x: Arr[Fin[n], Real],  # noqa: F821
    h: Arr[Fin[n], Fin[2], Complex],  # noqa: F821
):
    """The outgoing waves of orders 0 and 1, complex."""
    for i in x.dom:
        h[i, 0] = hankel1(0, x[i])
        h[i, 1] = hankel1(1, x[i])


@kernel
def exact_output(
    x: Arr[Fin[n], Real],  # noqa: F821
    t: Arr[Fin[n], Real],  # noqa: F821
    u: Arr[Fin[n], Real.exact],  # noqa: F821
    v: Arr[Fin[n], Real.exact],  # noqa: F821
):
    """Outputs whose sort asks for the bits, which a library call cannot keep.

    ``u`` reads what a library call wrote into ``t``; ``v`` reads nothing of it.
    """
    for i in x.dom:
        t[i] = bessel_j(0, x[i])
    for i in x.dom:
        u[i] = 2.0 * t[i]
    for i in x.dom:
        v[i] = 2.0 * x[i]


@kernel
def single(
    x: Arr[Fin[n], np.float32],  # noqa: F821
    j: Arr[Fin[n], np.float32],  # noqa: F821
):
    """J_1 in single precision, glibc's jnf."""
    for i in x.dom:
        j[i] = bessel_j(1, x[i])


@kernel
def small(x: Arr[Fin[n], Real], y: Arr[Fin[n], Fin[3], Real]):  # noqa: F821
    """expm1 and log1p, and numpy's expm1, which a traced body calls as loopty's."""
    for i in x.dom:
        y[i, 0] = expm1(x[i])
        y[i, 1] = log1p(x[i])
        y[i, 2] = np.expm1(x[i])


@kernel
def real_order(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """An order of a real sort, which bessel_j does not take."""
    for i in x.dom:
        y[i] = bessel_j(x[i], x[i])


@kernel
def complex_argument(
    z: Arr[Fin[n], Complex],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A complex argument, which bessel_j does not take."""
    for i in z.dom:
        y[i] = bessel_j(0, z[i])


@kernel
def guard_only(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """A library call in a guard alone, which loopy never types."""
    for i in x.dom:
        if bessel_j(0, x[i]) > 0.5:
            y[i] = x[i]


@kernel
def guard_and_value(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """The same call in a guard and in the value it guards."""
    for i in x.dom:
        if bessel_j(0, x[i]) > 0.5:
            y[i] = bessel_j(0, x[i])


@kernel
def shadowing(jn: Real, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """A scalar named as the symbol bessel_j calls on C."""
    for i in x.dom:
        y[i] = jn * bessel_j(0, x[i])


# }}}


# {{{ declaring one


def test_a_function_of_your_own_is_declared_and_registered() -> None:
    @library(c="tgamma", opencl="tgamma", within=1e-13)
    def gamma(x: Real) -> Real:
        """The gamma function."""
        return 1.0

    assert registered("gamma") is gamma
    assert gamma.name == "gamma" and gamma.within == 1e-13
    assert gamma.__doc__ == "The gamma function."
    assert gamma.symbol("c") == "tgamma" and gamma.symbol("opencl") == "tgamma"
    assert gamma.symbol("c", single=True) is None
    assert "C tgamma" in repr(gamma) and "within 1e-13" in repr(gamma)


def test_library_is_the_decorator_at_the_top_level() -> None:
    import loopty

    assert loopty.library is library and callable(library)
    assert sys.modules["loopty.ir.library"].bessel_j is bessel_j


def test_the_widest_agreement_is_the_approx_class() -> None:
    assert WIDEST == TOLERANCE["approx"]


@pytest.mark.parametrize(
    ("keywords", "message"),
    [
        ({"cuda": "jn", "within": 1e-14}, r"@library has no keyword cuda: it takes c="),
        ({"within": 1e-14}, r"@library names no symbol: give the one it calls"),
        ({"c": "jn"}, r"@library needs within=, the relative agreement"),
        ({"c": "jn", "within": -1.0}, r"within is a positive number"),
        ({"c": "jn", "within": 1e-3}, r"within=0.001\) is looser than loopty compares"),
        ({"c": "j n", "within": 1e-14}, r"a symbol is a C identifier"),
        (
            {"c_float32": "jnf", "opencl": "bessel_jn", "within": 1e-14},
            r"c_float32=...\) names the single-precision symbol beside c=",
        ),
        (
            {"opencl": "f", "opencl_include": "a.cl", "opencl_source": "a.cl",
             "within": 1e-14},
            r"takes opencl_include= or opencl_source=, not both",
        ),
        (
            {"opencl": "f", "opencl_source": "/nonexistent/source.cl",
             "within": 1e-14},
            r"opencl_source='/nonexistent/source.cl'\) names no file",
        ),
    ],
)
def test_a_declaration_is_refused_in_the_users_terms(keywords, message) -> None:
    with pytest.raises(LibraryError, match=message):
        library(**keywords)


def test_bare_library_says_what_it_takes() -> None:
    with pytest.raises(LibraryError, match=r"write @library\(c='jn', within=1e-14\)"):

        @library
        def f(x: Real) -> Real:
            return x


def test_a_parameter_without_a_sort_is_refused() -> None:
    with pytest.raises(LibraryError, match=r"x has no sort; annotate every parameter"):

        @library(c="erf", within=1e-15)
        def f(x) -> Real:
            return x


def test_a_result_without_a_sort_is_refused() -> None:
    with pytest.raises(LibraryError, match=r"its result has no sort; annotate it"):

        @library(c="erf", within=1e-15)
        def f(x: Real):
            return x


def test_a_complex_sort_is_refused_for_now() -> None:
    with pytest.raises(LibraryError, match=r"z is a Complex; a library function takes"):

        @library(c="cabs", within=1e-15)
        def f(z: Complex) -> Real:
            return abs(z)

    with pytest.raises(LibraryError, match=r"returns a Real for now; a complex"):

        @library(c="cexp", within=1e-15)
        def g(x: Real) -> Complex:
            return x


def test_a_name_loopty_math_has_is_refused() -> None:
    with pytest.raises(LibraryError, match=r"loopty.math has a function of that name"):

        @library(c="sqrt", within=1e-15)
        def sqrt(x: Real) -> Real:
            return x


def test_a_name_another_library_function_has_is_refused() -> None:
    with pytest.raises(LibraryError, match=r"bessel_j is a library function already"):

        @library(c="jn", within=1e-14)
        def bessel_j(n: Int, x: Real) -> Real:
            return 0.0


def test_defining_one_again_where_it_was_defined_replaces_it() -> None:
    made = []
    for symbol in ("jn", "yn"):

        @library(c=symbol, within=1e-14)
        def again(n: Int, x: Real) -> Real:
            return 0.0

        made.append(again)
    assert registered("again") is made[1]
    assert made[1].symbol("c") == "yn"


# }}}


# {{{ natively and traced


def test_natively_each_is_its_reference(special) -> None:
    value = bessel_j(3, 2.5)
    assert value == special.jv(3, 2.5) and isinstance(value, np.float64)
    assert bessel_y(2, np.float64(0.75)) == special.yv(2, 0.75)
    narrow = bessel_j(3, np.float32(2.5))
    assert isinstance(narrow, np.float32)
    assert narrow == np.float32(special.jv(3, np.float32(2.5)))
    assert expm1(1e-10) == np.expm1(1e-10) and log1p(1e-10) == np.log1p(1e-10)
    wave = hankel1(1, 2.0)
    assert isinstance(wave, np.complex128)
    assert wave == special.jv(1, 2.0) + 1j * special.yv(1, 2.0)
    assert abs(wave - special.hankel1(1, 2.0)) <= 1e-14 * abs(wave)


def test_natively_a_wrong_sort_is_refused_in_the_users_terms() -> None:
    wrong = r"^bessel_j takes an integer n; got a Real, 2.5$"
    with pytest.raises(LibraryError, match=wrong):
        bessel_j(2.5, 1.0)
    with pytest.raises(LibraryError, match=r"bessel_y takes a real x; got a Complex"):
        bessel_y(0, 1j)
    with pytest.raises(LibraryError, match=r"bessel_j takes an integer n; got a Bool"):
        bessel_j(True, 1.0)


def test_natively_an_array_is_refused_as_loopty_math_refuses_one() -> None:
    with pytest.raises(LibraryError, match=r"bessel_j takes one value per argument, "
                       r"such as bessel_j\(k\[i\], x\[i\]\), and not an array"):
        bessel_j(0, np.ones(3))
    with pytest.raises(LibraryError, match=r"not an array"):
        bessel_j(0, Arr.from_numpy(np.ones(3)))


def test_the_reference_run_without_scipy_says_so(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.special", None)
    with pytest.raises(ModuleNotFoundError, match=(
        r"the reference run of bessel_j needs scipy, which is not installed here"
    )):
        bessel_j(0, 1.0)


def test_traced_a_call_is_a_term_of_the_functions_name() -> None:
    from loopty.ir.expr import CALL_TYPES

    first, second = bessels.term.stmts
    assert isinstance(first.expr, CALL_TYPES)
    assert first.expr.function.name == "bessel_j"
    assert second.expr.function.name == "bessel_y"
    (power,) = [s for s in small.term.stmts if s.assignee.indices[-1] == 2]
    assert power.expr.function.name == "expm1"


def test_traced_a_wrong_sort_is_refused_where_the_body_wrote_it() -> None:
    with pytest.raises(TraceError, match=(
        r"bessel_j\(x\[i\], x\[i\]\) at test_library.py:\d+: bessel_j takes an "
        r"integer n; got a Real, x\[i\]"
    )):
        real_order.trace()
    with pytest.raises(TraceError, match=(
        r"bessel_j takes a real x; got a Complex, z\[i\]; pass real\(z\[i\]\) for "
        r"its real part"
    )):
        complex_argument.trace()


def test_a_claim_naming_a_library_function_is_refused() -> None:
    with pytest.raises(LibraryError, match=(
        r"a claim cannot state bessel_j yet; state it of the kernel's outputs"
    )):

        @kernel
        def stated(
            x: Arr[Fin[n], Real],  # noqa: F821
            j: Arr[Fin[n], Real],  # noqa: F821
        ) -> all(j[i] == bessel_j(0, x[i]) for i in Fin[n]):  # noqa: F821
            for i in j.dom:
                j[i] = bessel_j(0, x[i])

        _ = stated.annotations


def test_an_array_function_cannot_call_one_yet() -> None:
    with pytest.raises(LibraryError, match=r"an array function cannot call bessel_j"):
        refuse_in_array_function("bessel_j")
    refuse_in_array_function("sqrt")  # not a library function: no refusal
    refuse_in_array_function("expm1")  # numpy's, the array namespace's own

    class FromPytato:
        pass

    FromPytato.__module__ = "pytato.array"
    with pytest.raises(LibraryError, match=r"an array function cannot call bessel_y"):
        bessel_y(0, FromPytato())


# }}}


# {{{ compiled on C


def test_c_calls_glibcs_jn_and_yn_declared_from_the_sorts() -> None:
    code = emit_code(bessels)
    assert "jn(" in code and "yn(" in code
    assert "#include <math.h>" in code
    # -std=c99 keeps POSIX's jn and yn out of math.h; the sorts declare them.
    assert "double jn(int, double);" in code
    assert "double yn(int, double);" in code
    assert "loopty_library" not in code


def test_c_runs_of_bessel_j_and_y_agree_with_scipy_within_their_declarations(
    special,
) -> None:
    k, x = grid()
    got = LoopyExecutor().run(
        bessels, k=k, x=x, j=np.zeros_like(x), y=np.zeros_like(x)
    )
    worst_j = agreement(got["j"], special.jv(k, x), bessel_j.within)
    worst_y = agreement(got["y"], special.yv(k, x), bessel_y.within)
    assert worst_j <= 1.0, worst_j
    assert worst_y <= 1.0, worst_y


def test_the_differential_fact_is_tested_at_the_declared_agreement(special) -> None:
    k, x = grid()
    inputs = {
        "k": Arr.from_numpy(k),
        "x": Arr.from_numpy(x),
        "j": Arr.zeros(len(x)),
        "y": Arr.zeros(len(x)),
    }
    fact = LoopyExecutor().differential(bessels, Schedule(bessels), inputs)
    assert fact.status is Status.TESTED, fact.provenance
    for name, function in (("j", bessel_j), ("y", bessel_y)):
        measured = fact.provenance["outputs"][name]
        assert measured["exactness"] == "approx"
        # The closest cell to its allowance is within what the function
        # declares at that cell, a ``within`` share of the class's allowance.
        allowance = function.within * measured["tolerance"] / TOLERANCE["approx"]
        assert measured["difference"] <= allowance, measured


def test_the_literal_orders_agree_and_the_trace_is_faithful(special) -> None:
    x = np.array([1e-6, 0.25, 1.0, 2.404825557695773, 7.5, 40.0, 900.0])
    inputs = {"x": Arr.from_numpy(x), "out": Arr.zeros((len(x), 4))}
    fact = LoopyExecutor().differential(low_orders, Schedule(low_orders), inputs)
    assert fact.status is Status.TESTED, fact.provenance
    (faithful,) = [f for f in low_orders.facts() if f.kind == KIND]
    assert faithful.status is Status.TESTED, faithful.provenance


def test_hankel1_is_complex_on_c(special) -> None:
    x = np.array([1e-3, 0.5, 1.0, 3.0, 10.0, 250.0])
    inputs = {"x": Arr.from_numpy(x), "h": Arr.zeros((len(x), 2), np.complex128)}
    fact = LoopyExecutor().differential(waves, Schedule(waves), inputs)
    assert fact.status is Status.TESTED, fact.provenance
    got = LoopyExecutor().run(waves, x=x, h=np.zeros((len(x), 2), np.complex128))["h"]
    assert got.dtype == np.complex128
    for order in (0, 1):
        want = special.jv(order, x) + 1j * special.yv(order, x)
        assert agreement(got[:, order].real, want.real, bessel_j.within) <= 1.0
        assert agreement(got[:, order].imag, want.imag, bessel_y.within) <= 1.0
    (faithful,) = [f for f in waves.facts() if f.kind == KIND]
    assert faithful.status is Status.TESTED, faithful.provenance


def test_a_library_call_makes_an_exact_output_approx(special) -> None:
    term = exact_output.term
    assert exactness_of_output(term, None, "t") == "approx"
    # u reads what the call wrote; v reads none of it and keeps its bits.
    assert exactness_of_output(term, None, "u") == "approx"
    assert exactness_of_output(term, None, "v") == "exact"
    x = np.linspace(0.5, 30.0, 17)
    inputs = {name: Arr.zeros(len(x)) for name in ("t", "u", "v")}
    inputs["x"] = Arr.from_numpy(x)
    fact = LoopyExecutor().differential(exact_output, Schedule(exact_output), inputs)
    assert fact.status is Status.TESTED, fact.provenance


def test_single_precision_calls_the_float32_symbol(special) -> None:
    code = emit_code(single)
    assert "jnf(" in code and "float jnf(int, float);" in code
    x = np.linspace(0.25, 40.0, 33).astype(np.float32)
    inputs = {"x": Arr.from_numpy(x), "j": Arr.zeros(len(x), np.float32)}
    fact = LoopyExecutor().differential(single, Schedule(single), inputs)
    assert fact.status is Status.TESTED, fact.provenance


def test_expm1_and_log1p_are_the_c_librarys(special) -> None:
    x = np.array([-0.5, -1e-12, 0.0, 1e-300, 1e-10, 1e-5, 0.3, 2.0])
    got = LoopyExecutor().run(small, x=x, y=np.zeros((len(x), 3)))["y"]
    assert agreement(got[:, 0], np.expm1(x), expm1.within) <= 1.0
    assert agreement(got[:, 1], np.log1p(x), log1p.within) <= 1.0
    assert np.array_equal(got[:, 2], got[:, 0])
    # Where exp(x) - 1 keeps a few digits, expm1 keeps them all.
    assert got[4, 0] == pytest.approx(1e-10 + 0.5e-20, rel=1e-15)
    code = emit_code(small)
    assert "expm1(" in code and "log1p(" in code
    inputs = {"x": Arr.from_numpy(x), "y": Arr.zeros((len(x), 3))}
    fact = LoopyExecutor().differential(small, Schedule(small), inputs)
    assert fact.status is Status.TESTED, fact.provenance


def test_a_call_in_a_guard_alone_is_refused_and_beside_a_value_runs(special) -> None:
    with pytest.raises(LoweringError, match=(
        r"a guard in guard_only calls bessel_j, and no statement's value does"
    )):
        emit_code(guard_only)
    x = np.linspace(0.1, 3.0, 13)
    inputs = {"x": Arr.from_numpy(x), "y": Arr.zeros(len(x))}
    fact = LoopyExecutor().differential(
        guard_and_value, Schedule(guard_and_value), inputs
    )
    assert fact.status is Status.TESTED, fact.provenance


def test_a_variable_named_as_the_symbol_is_renamed_in_the_code(special) -> None:
    assert "v_jn * jn(" in emit_code(shadowing)
    x = np.linspace(0.1, 3.0, 13)
    inputs = {"jn": 2.0, "x": Arr.from_numpy(x), "y": Arr.zeros(len(x))}
    fact = LoopyExecutor().differential(shadowing, Schedule(shadowing), inputs)
    assert fact.status is Status.TESTED, fact.provenance


def test_compiled_bessel_is_plain_loopys_glibc_call_to_the_bit(special) -> None:
    # The same glibc jn, called by a kernel written in loopy by hand.
    import loopy as lp

    k, x = grid()
    plain = lp.make_kernel(
        "{ [i] : 0 <= i < n }",
        "out[i] = bessel_jn(k[i], x[i])",
        [
            lp.GlobalArg("k", np.int32, shape="n"),
            lp.GlobalArg("x", np.float64, shape="n"),
            lp.GlobalArg("out", np.float64, shape="n"),
            lp.ValueArg("n", np.int32),
        ],
        target=lp.ExecutableCWithGNULibcTarget(),
        lang_version=(2018, 2),
        # loopy includes math.h, which -std=c99 keeps jn out of.
        preambles=[("09_declare_jn", "double jn(int, double);")],
        name="plain_bessel",
    )
    _event, (by_hand,) = plain.executor()(
        k=k.astype(np.int32), x=x, out=np.zeros_like(x), n=np.int32(len(x))
    )
    ours = LoopyExecutor().run(
        bessels, k=k, x=x, j=np.zeros_like(x), y=np.zeros_like(x)
    )["j"]
    assert np.array_equal(ours, by_hand)


# }}}


# {{{ a function of your own


def test_a_function_of_your_own_runs_on_c(special) -> None:
    @library(c="tgamma", c_float32="tgammaf", opencl="tgamma",
             opencl_float32="tgamma", within=1e-13)
    def gamma(x: Real) -> Real:
        """The gamma function."""
        return special.gamma(x)

    @kernel
    def gammas(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in x.dom:
            y[i] = gamma(x[i])

    x = np.linspace(0.5, 20.0, 40)
    got = LoopyExecutor().run(gammas, x=x, y=np.zeros_like(x))["y"]
    assert agreement(got, special.gamma(x), gamma.within) <= 1.0
    fact = LoopyExecutor().differential(
        gammas, Schedule(gammas), {"x": Arr.from_numpy(x), "y": Arr.zeros(len(x))}
    )
    assert fact.status is Status.TESTED, fact.provenance
    assert "tgamma(" in emit_code(gammas)


def test_a_target_with_no_symbol_is_refused_when_lowered() -> None:
    @library(c="jn", within=1e-14)
    def c_only(n: Int, x: Real) -> Real:
        return 0.0

    @kernel
    def calls(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in x.dom:
            y[i] = c_only(0, x[i])

    assert "jn(" in emit_code(calls)
    with pytest.raises(LoweringError, match=(
        r"^c_only has no OpenCL implementation; give @library\(opencl=...\)$"
    )):
        emit_code(calls, "opencl")


def test_single_precision_without_its_symbol_is_refused() -> None:
    @library(c="jn", within=1e-14)
    def doubles_only(n: Int, x: Real) -> Real:
        return 0.0

    @kernel
    def calls(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], np.float32]):  # noqa: F821
        for i in x.dom:
            y[i] = doubles_only(0, x[i])

    with pytest.raises(LoweringError, match=(
        r"doubles_only has no single-precision C implementation; give "
        r"@library\(c_float32=...\), or call it on doubles"
    )):
        emit_code(calls)


def test_the_code_cache_key_changes_with_the_registration() -> None:
    from loopy.tools import LoopyKeyBuilder

    from loopty.backends.lower import lower

    def declare(symbol):
        @library(c=symbol, within=1e-14)
        def mine(n: Int, x: Real) -> Real:
            return 0.0

        return mine

    mine = declare("jn")

    @kernel
    def calls(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in x.dom:
            y[i] = mine(0, x[i])

    first, again = lower(calls.term), lower(calls.term)
    first_code = emit_code(calls)
    declare("yn")
    other = lower(calls.term)
    key = LoopyKeyBuilder()
    assert key(first) == key(again)
    assert key(first) != key(other)
    name = registered("mine").loopy_name
    identities = {t.callables_table[name].identity for t in (first, other)}
    assert len(identities) == 2
    assert "jn(" in first_code and "yn(" not in first_code
    assert "yn(" in emit_code(calls)


def test_opencl_source_of_your_own_goes_into_the_kernel(tmp_path) -> None:
    source = tmp_path / "affine.cl"
    source.write_text(
        "inline double twice_plus_one(double x) { return 2.0 * x + 1.0; }\n"
    )

    @library(opencl="twice_plus_one", opencl_source=source, within=1e-15)
    def twice_plus_one(x: Real) -> Real:
        return 2.0 * x + 1.0

    @kernel
    def calls(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in x.dom:
            y[i] = twice_plus_one(x[i])

    code = emit_code(calls, "opencl")
    assert "inline double twice_plus_one(double x)" in code
    assert "twice_plus_one(x[i])" in code
    with pytest.raises(LoweringError, match=r"twice_plus_one has no C implementation"):
        emit_code(calls)


# }}}


# {{{ on OpenCL


def test_opencl_code_includes_pyopencls_bessel_source() -> None:
    code = emit_code(bessels, "opencl")
    assert "#include <pyopencl-bessel-j.cl>" in code
    assert "#include <pyopencl-bessel-y.cl>" in code
    assert "bessel_jn(" in code and "bessel_yn(" in code


def test_on_an_opencl_device_bessel_agrees_with_scipy(special) -> None:
    # Run by hand on a device (docs/device-runs.md); CI has none.
    opencl_context()
    k, x = grid()
    executor = LoopyExecutor(target="opencl")
    got = executor.run(
        Schedule(bessels, target="opencl"),
        k=k, x=x, j=np.zeros_like(x), y=np.zeros_like(x),
    )
    worst_j = agreement(got["j"], special.jv(k, x), bessel_j.within)
    worst_y = agreement(got["y"], special.yv(k, x), bessel_y.within)
    assert worst_j <= 1.0, worst_j
    assert worst_y <= 1.0, worst_y
    inputs = {
        "k": Arr.from_numpy(k),
        "x": Arr.from_numpy(x),
        "j": Arr.zeros(len(x)),
        "y": Arr.zeros(len(x)),
    }
    fact = executor.differential(bessels, Schedule(bessels, target="opencl"), inputs)
    assert fact.status is Status.TESTED, fact.provenance


def test_on_an_opencl_device_hankel1_is_a_cdouble(special) -> None:
    opencl_context()
    code = emit_code(waves, "opencl")
    assert "cdouble" in code
    x = np.array([1e-3, 0.5, 1.0, 3.0, 10.0, 250.0])
    executor = LoopyExecutor(target="opencl")
    got = executor.run(
        Schedule(waves, target="opencl"), x=x, h=np.zeros((len(x), 2), np.complex128)
    )["h"]
    assert got.dtype == np.complex128
    for order in (0, 1):
        want = special.jv(order, x) + 1j * special.yv(order, x)
        assert agreement(got[:, order].real, want.real, bessel_j.within) <= 1.0
        assert agreement(got[:, order].imag, want.imag, bessel_y.within) <= 1.0
    inputs = {"x": Arr.from_numpy(x), "h": Arr.zeros((len(x), 2), np.complex128)}
    fact = executor.differential(waves, Schedule(waves, target="opencl"), inputs)
    assert fact.status is Status.TESTED, fact.provenance


def test_on_an_opencl_device_expm1_and_your_own_source_run(tmp_path) -> None:
    opencl_context()
    source = tmp_path / "affine.cl"
    source.write_text(
        "inline double twice_plus_one(double x) { return 2.0 * x + 1.0; }\n"
    )

    @library(opencl="twice_plus_one", opencl_source=source, within=1e-15)
    def twice_plus_one(x: Real) -> Real:
        return 2.0 * x + 1.0

    @kernel
    def calls(x: Arr[Fin[n], Real], y: Arr[Fin[n], Fin[2], Real]):  # noqa: F821
        for i in x.dom:
            y[i, 0] = twice_plus_one(x[i])
            y[i, 1] = expm1(x[i])

    x = np.array([-0.5, 1e-10, 0.3, 2.0])
    inputs = {"x": Arr.from_numpy(x), "y": Arr.zeros((len(x), 2))}
    fact = LoopyExecutor(target="opencl").differential(
        calls, Schedule(calls, target="opencl"), inputs
    )
    assert fact.status is Status.TESTED, fact.provenance
    got = LoopyExecutor(target="opencl").run(
        Schedule(calls, target="opencl"), x=x, y=np.zeros((len(x), 2))
    )["y"]
    assert np.array_equal(got[:, 0], 2.0 * x + 1.0)
    assert agreement(got[:, 1], np.expm1(x), expm1.within) <= 1.0


# }}}
