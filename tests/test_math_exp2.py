"""``loopty.math.exp2`` and the math step ``exp(x) == exp2(x * log2(e))``.

A GPU's special-function unit computes ``exp2`` and no ``exp``, so a kernel
that computes ``exp`` is rewritten into ``exp2`` by a cited identity,
:data:`loopty.stdlib.identities.exp_as_exp2`. Over the real numbers the two are one
function, and the ledger says so: the identity and the rewrite are proved by
Lean where Mathlib is installed, and tested without it. ``log2(e)`` is a
constant the statement computes in its own precision, so a single precision
softmax stays single precision.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Int, Real

from loopty import Arr, Fin, Schedule, TraceError, kernel
from loopty.executor import LoopyExecutor, emit_code
from loopty.math import as_stated, as_traced, exp, exp2
from loopty.stdlib.identities import exp_as_exp2

pytest.importorskip("loopy")


@kernel
def powers(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in x.dom:
        y[i] = exp2(x[i])


@kernel
def powers32(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], np.float32]):  # noqa: F821
    for i in x.dom:
        y[i] = exp2(x[i])


@kernel
def of_integers(k: Arr[Fin[n], Int], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in k.dom:
        y[i] = exp2(k[i])


@kernel
def of_complex(z: Arr[Fin[n], np.complex128], y: Arr[Fin[n], np.complex128]):  # noqa: F821
    for i in z.dom:
        y[i] = exp2(z[i])


@kernel
def weights(s: Arr[Fin[n], Real], p: Arr[Fin[n], Real]):  # noqa: F821
    """A softmax's numerators, as the math writes them."""
    for i in p.dom:
        p[i] = exp(s[i])


@kernel
def weights32(s: Arr[Fin[n], np.float32], p: Arr[Fin[n], np.float32]):  # noqa: F821
    for i in p.dom:
        p[i] = exp(s[i])


POINTS = np.array(
    [-1074.5, -150.0, -10.25, -1.0, -1e-9, 0.0, 0.5, 1.0, 3.0, 52.5, 1023.9]
)


def test_natively_it_is_numpys_exp2() -> None:
    y = Arr.zeros(POINTS.size)
    powers(x=Arr.from_numpy(POINTS), y=y)
    np.testing.assert_array_equal(y.numpy(), np.exp2(POINTS))
    assert isinstance(exp2(np.float32(3.0)), np.float32)
    assert exp2(10) == 1024.0
    with pytest.raises(TypeError, match=r"exp2\(x\[i\]\), and not an array"):
        exp2(Arr.from_numpy(np.ones(3)))


def test_c_agrees_with_numpy() -> None:
    compiled = LoopyExecutor().run(powers, x=POINTS, y=np.zeros(POINTS.size))["y"]
    np.testing.assert_array_max_ulp(compiled, np.exp2(POINTS), 1)
    k = np.array([-3, 0, 1, 10, 62])
    compiled = LoopyExecutor().run(of_integers, k=k, y=np.zeros(5))["y"]
    np.testing.assert_array_equal(compiled, np.exp2(k.astype(np.float64)))
    x = np.linspace(-20, 20, 33).astype(np.float32)
    compiled = LoopyExecutor().run(powers32, x=x, y=np.zeros(33, np.float32))["y"]
    assert compiled.dtype == np.float32
    np.testing.assert_array_max_ulp(compiled, np.exp2(x), 1)


def test_the_code_calls_the_targets_exp2() -> None:
    assert "exp2(x[i])" in emit_code(powers)
    assert "exp2f(x[i])" in emit_code(powers32)
    assert "exp2((double) (k[i]))" in emit_code(of_integers)
    assert "exp2(x[i])" in emit_code(powers32, target="opencl")


def _opencl() -> None:
    cl = pytest.importorskip("pyopencl")
    try:
        if not any(platform.get_devices() for platform in cl.get_platforms()):
            pytest.skip("no OpenCL device")
    except cl.LogicError:
        pytest.skip("no OpenCL device")


def test_opencl_agrees_with_numpy() -> None:
    _opencl()
    run = LoopyExecutor(target="opencl").run
    compiled = run(powers, x=POINTS, y=np.zeros(POINTS.size))["y"]
    np.testing.assert_array_max_ulp(compiled, np.exp2(POINTS), 2)
    x = np.linspace(-20, 20, 33).astype(np.float32)
    compiled = run(powers32, x=x, y=np.zeros(33, np.float32))["y"]
    np.testing.assert_array_max_ulp(compiled, np.exp2(x), 2)


def test_a_complex_operand_is_refused_with_the_fix() -> None:
    fix = r"exp2 takes a real operand.*exp\(z\[i\] \* log"
    with pytest.raises(TraceError, match=fix):
        of_complex.trace()


def test_the_interpreter_knows_it() -> None:
    from loopty.interpret import _FUNCTIONS
    from loopty.promotion import MATH_FUNCTIONS

    assert "exp2" in _FUNCTIONS and "exp2" in MATH_FUNCTIONS
    fact = LoopyExecutor().differential(
        powers, Schedule(powers), {"x": Arr.from_numpy(POINTS), "y": Arr.zeros(11)}
    )
    assert fact.status is Status.TESTED, fact.provenance


# {{{ a theorem's spelling


def test_a_theorem_states_exp2_and_log2_by_what_they_are_over_the_reals() -> None:
    from lanky.terms import Call, Var, render

    x = Var("x")
    stated = as_stated(Call(Var("exp2"), (Call(Var("log2"), (x,)),)))
    assert render(stated) == "exp(log(x) / log(2)*log(2))"
    assert render(as_traced(stated)) == "exp2(log2(x))"


def test_the_identity_is_tested_or_proved_where_it_is_written() -> None:
    from lanky.check import check_path

    import loopty.stdlib.identities

    assert exp_as_exp2.__doc__.startswith("exp(x) is exp2(x * log2(e))")
    ledger = check_path(loopty.stdlib.identities.__file__)
    (claim,) = [fact for fact in ledger if fact.kind == "claim"]
    assert claim.owner == "exp_as_exp2"
    # sympy decides it (heuristic) where Lean is off, as in this test
    assert claim.status in (Status.TESTED, Status.DECIDED, Status.PROVED)
    assert all(fact.status is not Status.REFUTED for fact in ledger), ledger


def test_the_identity_is_not_assumed_for_its_reading_being_declined() -> None:
    """The reading of ``exp2`` and ``log2`` in the claim's annotations is checked, not
    declined: nothing in the ledger is ``DECLINED``, and the claim is worth tested at
    the least, never assumed, with Lean or without."""
    from lanky import faithful
    from lanky.check import check_path

    import loopty.stdlib.identities

    package_code = getattr(faithful, "_package_code", None)
    if package_code is None or package_code(
        {"__name__": "lanky.terms", "__file__": "terms.py"}
    ):
        # lanky 0.6.0 has no _package_code and copies its own functions too.
        pytest.skip("this lanky copies its own functions, which read state it cannot")
    ledger = check_path(loopty.stdlib.identities.__file__)
    (claim,) = [fact for fact in ledger if fact.kind == "claim"]
    assert ledger.support(claim).effective is not Status.ASSUMED
    declined = [fact for fact in ledger if fact.provenance.get("declined")]
    assert declined == [], [fact.provenance["declined"] for fact in declined]


def test_an_arr_and_an_array_are_cells_and_a_term_is_not() -> None:
    """``exp2`` of an array is refused by what it is, not by importing its class."""
    from loopty.math import _holds_cells

    assert _holds_cells(Arr.from_numpy(np.arange(3.0)))
    assert _holds_cells(np.arange(3.0))
    assert not _holds_cells(np.float64(2.0)) and not _holds_cells(2.0)
    with pytest.raises(TypeError, match="takes one value per operand"):
        exp2(np.arange(3.0))


# }}}


# {{{ the math step


def rows(schedule: Schedule) -> dict[str, list]:
    out: dict[str, list] = {}
    for fact in schedule.facts():
        out.setdefault(fact.kind, []).append(fact)
    return out


def inputs(n: int = 9, dtype=np.float64) -> dict:
    s = np.random.default_rng(0).normal(size=n).astype(dtype)
    return {"s": Arr.from_numpy(s), "p": Arr.zeros(n, dtype)}


def test_the_rewrite_row_says_what_became_what_over_the_reals() -> None:
    schedule = Schedule(weights).rewrite(weights.p, by=exp_as_exp2).example(**inputs())
    found = rows(schedule)
    (row,) = found["rewrite"]
    assert row.statement == (
        "rewrite(p, by=exp_as_exp2): over the reals, what p stores is "
        "unchanged: exp(s[i]) becomes exp2(s[i]*log2(exp(1))), in 1 place"
    )
    assert row.status in (Status.TESTED, Status.PROVED), row.provenance
    assert exp_as_exp2.fact_id in row.rests_on
    (compared,) = found["rewrite-compared"]
    assert compared.status is Status.TESTED, compared.provenance


def test_the_rewritten_kernel_calls_exp2_and_agrees() -> None:
    schedule = Schedule(weights).rewrite(weights.p, by=exp_as_exp2)
    code = emit_code(schedule)
    assert "exp2(" in code and "exp(s" not in code, code
    s = inputs()["s"].numpy()
    compiled = LoopyExecutor().run(schedule, s=s, p=np.zeros(9))["p"]
    np.testing.assert_allclose(compiled, np.exp(s), rtol=4e-16)


def test_single_precision_stays_single_with_log2e_in_it() -> None:
    schedule = Schedule(weights32).rewrite(weights32.p, by=exp_as_exp2)
    code = emit_code(schedule)
    assert "exp2f(" in code, code
    body = code.split("{", 1)[1]
    assert "(float) log2(exp(" in body or "(float) (log2(exp(" in body, code
    s = inputs(dtype=np.float32)["s"].numpy()
    compiled = LoopyExecutor().run(schedule, s=s, p=np.zeros(9, np.float32))["p"]
    assert compiled.dtype == np.float32
    np.testing.assert_allclose(compiled, np.exp(s.astype(np.float64)), rtol=1e-6)
    opencl = emit_code(
        Schedule(weights32, target="opencl").rewrite(weights32.p, by=exp_as_exp2)
    )
    assert "exp2(" in opencl, opencl


def test_the_rewritten_kernel_on_opencl() -> None:
    _opencl()
    schedule = Schedule(weights32, target="opencl").rewrite(
        weights32.p, by=exp_as_exp2
    )
    s = inputs(dtype=np.float32)["s"].numpy()
    compiled = LoopyExecutor(target="opencl").run(
        schedule, s=s, p=np.zeros(9, np.float32)
    )["p"]
    np.testing.assert_allclose(compiled, np.exp(s.astype(np.float64)), rtol=1e-6)


def _without_lean(reason: str) -> None:
    if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
        pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def lean(tmp_path_factory: pytest.TempPathFactory):
    """A Lean oracle with an open session and a proof cache of its own."""
    from lanky.oracles.lean import LeanOracle, ProofCache

    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_lean("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "300")))
    available, reason = oracle.availability()
    if not available:
        _without_lean(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        _without_lean(f"the Lean REPL could not be built: {oracle.session.error}")
    oracle.proofs = ProofCache(str(tmp_path_factory.mktemp("proofs")))
    yield oracle
    for session in oracle._pool:
        session.close()
    oracle.session.close()


@pytest.mark.lean
def test_with_mathlib_the_identity_and_the_rewrite_row_are_proved(lean) -> None:
    if not lean._mathlib():
        pytest.skip("Mathlib is not imported here (LANKY_LEAN_MATHLIB)")
    identity = lean.establish(exp_as_exp2.fact())
    assert identity.status is Status.PROVED, identity.provenance.get("lean_reason")
    schedule = Schedule(weights32).rewrite(weights32.p, by=exp_as_exp2)
    (row,) = [
        fact
        for fact in schedule.example(**inputs(dtype=np.float32)).facts()
        if fact.kind == "rewrite"
    ]
    proved = lean.establish(row)
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert exp_as_exp2.fact_id in proved.rests_on
    assert "Real.log 2" in proved.provenance["lean_source"]


# }}}
