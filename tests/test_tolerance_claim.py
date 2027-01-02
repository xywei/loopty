"""A tolerance stated once on the kernel, and the steps that have to stay inside it."""

from __future__ import annotations

import shutil
from fractions import Fraction

import numpy as np
import pytest
from lanky import claim
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, argmin, dims, kernel, reduce_sum, require
from loopty.backends.executor import emit_code
from loopty.backends.lir_lower import lower_schedule_to_lir
from loopty.math import exp, fmax, sqrt
from loopty.verify.allowed_answers import judge_answer
from loopty.verify.decided import waive
from loopty.verify.precision import PrecisionBudgetError
from loopty.verify.rounding_walk import NoBound, format_of
from loopty.verify.tolerance_claim import ToleranceError, standing_of

(n, k, m) = dims("n k m")
UNIT = {"x": (-1, 1), "c": (-1, 1)}
needs_cc = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


@kernel(tie_margin=1e-5, bounds=UNIT)
def nearest(
    x: Arr[Fin[n], Fin[3], Real], c: Arr[Fin[k], Fin[3], Real],
    best: Arr[Fin[n], Fin[k]],
):
    """The nearest of ``k`` centres to each point."""
    require(k >= 1)
    for i in best.dom:
        best[i] = argmin(
            reduce_sum((x[i, d] - c[j, d]) ** 2 for d in Fin[3]) for j in Fin[k]
        )


@kernel(within=1e-3, bounds=UNIT)
def dot(x: Arr[Fin[n], Real], c: Arr[Fin[n], Real], s: Arr[Fin[1], Real]):
    require(n <= 64)
    s[0] = reduce_sum(x[i] * c[i] for i in x.dom)


@kernel(within=1e-4, tie_margin=1e-5, bounds=UNIT)
def choose(x: Arr[Fin[n], Real], c: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """A jump: the two branches are far apart at a tie."""
    for i in y.dom:
        if x[i] < c[i]:
            y[i] = x[i] * c[i]
        else:
            y[i] = 3.0


@kernel(within=1.3e-6, bounds=UNIT)
def square(x: Arr[Fin[n], Real], c: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = (x[i] - c[i]) * (x[i] - c[i])


@kernel(within=1e-3, bounds={"x": (0, 1)})
def no_length(x: Arr[Fin[n], Real], s: Arr[Fin[1], Real]):
    s[0] = reduce_sum(x[i] for i in x.dom)


@kernel(within=1e-3, bounds={"x": (0, 1)})
def exponential(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = exp(x[i])


def row(obj, kind):
    (found,) = (fact for fact in obj.facts() if fact.kind == kind)
    return found


# {{{ the clause


def test_the_clause_is_checked_where_it_is_written() -> None:
    def copy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i]

    with pytest.raises(TypeError, match="within=...\\) takes a number that is 0 or"):
        kernel(within=-1.0)(copy)
    with pytest.raises(TypeError, match="tie_margin=...\\) takes a number"):
        kernel(tie_margin="small")(copy)
    with pytest.raises(TypeError, match="copy has no such argument. It has x, y"):
        kernel(within=1.0, bounds={"z": (0, 1)})(copy)
    for wrong in ((1, 0), "wide", (0, float("inf")), (0, 1, 2)):
        with pytest.raises(TypeError, match="Give the smallest and the largest"):
            kernel(within=1.0, bounds={"x": wrong})(copy)
    with pytest.raises(TypeError, match="State one of them too"):
        kernel(bounds={"x": (0, 1)})(copy)


def test_a_kernel_without_a_claim_is_as_before() -> None:
    @kernel
    def copy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i]

    schedule = Schedule(copy).precision("fp16")
    assert standing_of(schedule) is None
    assert not {"within", "tie-margin"} & {fact.kind for fact in schedule.facts()}
    assert "No tolerance is stated" in schedule.tolerance_report()


# }}}


# {{{ the ledger


def test_the_ledger_has_the_claim_and_who_settled_it() -> None:
    fact = row(nearest, "tie-margin")
    assert fact.status is Status.DECIDED
    assert fact.decided_by == "rounding-intervals"
    assert "either answer is right. Further apart the answer is fixed" in fact.statement
    assert "which no call checks" in fact.provenance["premises"]
    single = row(Schedule(nearest).precision("fp32"), "tie-margin")
    assert single.status is Status.DECIDED
    assert fact.provenance["bound"] < 1e-13 < single.provenance["bound"] < 1e-5


def test_a_claim_without_a_bound_is_not_called_decided() -> None:
    fact = row(exponential, "within")
    assert fact.status is Status.ASSUMED
    assert "no rounding bound is known for exp()" in fact.provenance["reason"]


def test_the_report_has_the_kernel_as_written_beside_the_schedule() -> None:
    text = Schedule(dot).precision("fp32").tolerance_report()
    (line,) = (line for line in text.splitlines() if line.startswith("s:"))
    allowed, written, now = map(float, line.split()[-3:])
    assert written < 1e-12 < now <= allowed == 1e-3


# }}}


# {{{ steps that spend too much


def test_a_precision_that_overspends_is_refused_by_name() -> None:
    with pytest.raises(ToleranceError, match=r"precision\('fp16'\) spends more") as no:
        Schedule(nearest).precision("fp16")
    said = str(no.value)
    assert "the argmin over j in best" in said
    assert "tie_margin=1e-05" in said and "Before this step" in said
    assert isinstance(no.value, PrecisionBudgetError)
    with pytest.raises(ToleranceError, match="s may be .* from its real value"):
        Schedule(dot).precision("fp16")


def test_the_step_that_overspends_is_named_and_not_the_one_before() -> None:
    schedule = Schedule(nearest).precision("fp32").split(nearest.i, 8)
    with pytest.raises(ToleranceError, match=r"^precision\('bf16'\)"):
        schedule.precision("bf16")


def test_stored_numbers_spend_from_the_same_claim() -> None:
    @kernel(within=6e-3, bounds=UNIT)
    def loose(x: Arr[Fin[n], Real], c: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] * c[i]

    half = Schedule(loose).quantize_storage(loose.x, "int8", scale="per_array")
    assert 0.5 / 127 < row(half, "within").provenance["bound"] < 6e-3
    assert Schedule(loose).quantize_storage(loose.c, "int8", scale="per_array")
    # each of the two steps alone stays inside, and the two together do not
    with pytest.raises(ToleranceError, match=r"^quantize_storage\(loose.c, .* spends"):
        half.quantize_storage(loose.c, "int8", scale="per_array")


def test_quantize_is_refused_since_nothing_bounds_it() -> None:
    with pytest.raises(ToleranceError, match=r"quantize\('x', 'Q8_0'\) is refused"):
        Schedule(nearest).quantize("x")


@claim
def expanded(a: Real, b: Real) -> (  # noqa: F821
    (a - b) * (a - b) == a * a - 2 * a * b + b * b  # noqa: F821
):
    """Equal in real numbers, and worse in rounded ones."""


def test_an_identity_that_loses_digits_is_refused() -> None:
    fits = Schedule(square)
    with pytest.raises(ToleranceError, match="rewrite.* spends more than square"):
        fits.precision("fp32").rewrite(square.y, by=expanded)
    # the same identity is fine with digits to spare
    assert row(fits.rewrite(square.y, by=expanded), "within").status is Status.DECIDED


def test_a_reordered_sum_is_bounded_in_any_order() -> None:
    schedule = Schedule(dot).precision("fp32")
    before = row(schedule, "within").provenance["bound"]
    after = schedule.parallel_reduce(dot.i, width=4)
    assert after.reassociated
    assert row(after, "within").provenance["bound"] == before


def test_a_sum_of_unknown_length_has_no_bound() -> None:
    schedule = Schedule(no_length)
    with pytest.raises(ToleranceError, match=r"require\(n <= 1000\)"):
        schedule.precision("fp32")
    with pytest.raises(ToleranceError, match="parallel_reduce.* is refused"):
        schedule.parallel_reduce(no_length.i, width=4)
    assumed = schedule.assume(no_length.n <= 100).precision("fp32")
    assert row(assumed, "within").status is Status.DECIDED


def test_auto_takes_the_narrowest_precision_that_fits() -> None:
    schedule = Schedule(nearest).precision("auto")
    assert schedule.term.array_types["x"].dtype is np.float32

    @kernel(within=0.5, bounds=UNIT)
    def coarse(x: Arr[Fin[n], Real], c: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] * c[i]

    assert "fp16" in str(Schedule(coarse).precision("auto").precision_report())


def test_tol_is_checked_against_the_claim() -> None:
    assert Schedule(dot).precision("fp32", tol=1e-5)
    with pytest.raises(ToleranceError, match="Leave tol out, or pass tol="):
        Schedule(dot).precision("fp32", tol=1e-2)
    with pytest.raises(PrecisionBudgetError, match="exceeds|budget"):
        Schedule(dot).precision("fp32", tol=1e-9)


# }}}


# {{{ builds


@needs_cc
def test_a_build_is_refused_where_the_claim_is_not_shown() -> None:
    loose = Schedule(dot).precision("fp16", strict=False)
    with pytest.raises(ToleranceError, match="accept the claim by name"):
        loose.compiled()
    with pytest.raises(ToleranceError, match="exponential is not shown"):
        exponential.compile_c()
    with waive("within:exponential", reason="measured elsewhere"):
        assert exponential.compile_c()
    # the build that is kept now does not pass without the waiver
    with pytest.raises(ToleranceError, match="exponential is not shown"):
        exponential.compile_c()


@needs_cc
@pytest.mark.parametrize("backend", ["loopy", "lir"])
def test_each_backend_asks_the_claim(backend: str) -> None:
    assert Schedule(nearest).precision("fp32").compile_c(backend=backend)
    loose = Schedule(nearest).precision("fp16", strict=False)
    with pytest.raises(ToleranceError, match="nearest is not shown"):
        loose.compile_c(backend=backend)
    with pytest.raises(ToleranceError, match="nearest is not shown"):
        lower_schedule_to_lir(loose)


def test_generated_code_asks_the_claim() -> None:
    with pytest.raises(ToleranceError, match="exponential is not shown"):
        emit_code(exponential)
    with pytest.raises(ToleranceError, match="exponential is not shown"):
        emit_code(Schedule(exponential))


def test_a_kernel_made_from_it_does_not_inherit_the_claim_in_silence() -> None:
    made = Schedule(square).batch("m")
    with pytest.raises(ToleranceError, match="was not followed into that one"):
        made.compiled()


@needs_cc
def test_fast_math_is_off_and_refused() -> None:
    with pytest.raises(ValueError, match="states a tolerance"):
        square.compile_c(fast_math=True)


@needs_cc
@pytest.mark.parametrize("seed", range(4))
def test_compiled_results_are_allowed_answers(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (20, 3)).astype(np.float32)
    c = rng.uniform(-1, 1, (5, 3)).astype(np.float32)
    best = np.zeros(20, dtype=np.int32)
    Schedule(nearest).precision("fp32").compiled()(x, c, best)
    given = {"x": x, "c": c, "best": np.zeros(20, dtype=np.int32)}
    assert judge_answer(nearest, given, {"best": best}).verdict == "right"

    u, v = (rng.uniform(-1, 1, 64).astype(np.float32) for _ in "uv")
    s = np.zeros(1, dtype=np.float32)
    Schedule(dot).precision("fp32").compiled()(u, v, s)
    given = {"x": u, "c": v, "s": np.zeros(1)}
    assert judge_answer(dot, given, {"s": s}).verdict == "right"


# }}}


# {{{ the bound itself


def check_bound(source, name, compute, samples) -> float:
    """The largest error seen, which the bound has to cover."""
    found = standing_of(Schedule(source).precision(name, strict=False)).found
    (bound,) = (value.off for value in found.outputs.values())
    worst = max(abs(Fraction(float(a)) - b) for a, b in map(compute, samples))
    assert worst <= bound
    return float(worst / bound)


@pytest.mark.parametrize(
    ("name", "kind"), [("fp32", np.float32), ("fp64", np.float64)]
)
def test_measured_errors_stay_below_the_bound(name: str, kind: type) -> None:
    rng = np.random.default_rng(0)
    pairs = rng.uniform(-1, 1, (20_000, 2))

    def squared(pair):
        a, b = map(float, pair)
        d = kind(a) - kind(b)
        return d * d, (Fraction(a) - Fraction(b)) ** 2

    # not empty: the worst of the samples uses a good part of the bound
    assert check_bound(square, name, squared, pairs) > 0.1

    def summed(pair):
        u, v = pair
        total = kind(0)
        for a, b in zip(u.astype(kind), v.astype(kind), strict=True):
            total = total + a * b
        exact = sum(
            Fraction(float(a)) * Fraction(float(b)) for a, b in zip(u, v, strict=True)
        )
        return total, exact

    assert check_bound(dot, name, summed, rng.uniform(-1, 1, (100, 2, 64))) > 1e-3


FORMULAS = {
    "difference": lambda x, c: (x - c) * (x + c),
    "quotient": lambda x, c: x / (c * c + 1) - 3 * c,
    "power": lambda x, c: (x - 2 * c) ** 3 + abs(x),
}


@needs_cc
@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("step", ["fp64", "fp32", "fp16", "int8", "bf16"])
def test_compiled_errors_stay_below_the_bound(formula: str, step: str) -> None:
    body = FORMULAS[formula]

    @kernel(within=1e3, bounds={"x": (-1.5, 1), "c": (0.25, 3)})
    def made(x: Arr[Fin[n], Real], c: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = body(x[i], c[i])

    schedule, kind = Schedule(made), np.float64
    if step in ("int8", "bf16"):
        schedule = schedule.quantize_storage(made.x, step, scale="per_array")
    else:
        schedule = schedule.precision(step)
        kind = {"fp32": np.float32, "fp16": np.float16}.get(step, kind)
    bound = standing_of(schedule).found.outputs["y"].off
    rng = np.random.default_rng(1)
    x = np.append(rng.uniform(-1.5, 1, 199), -1.5)
    c = np.append(rng.uniform(0.25, 3, 199), 3.0)
    y = np.zeros(200, dtype=kind)
    schedule.compiled()(x=x.astype(kind), c=c.astype(kind), y=y)
    for got, a, b in zip(y.tolist(), x.tolist(), c.tolist(), strict=True):
        assert abs(Fraction(got) - body(Fraction(a), Fraction(b))) <= bound


def test_by_hand_one_product() -> None:
    @kernel(within=1.0, bounds={"x": (-3, 2), "c": (1, 4)})
    def product(x: Arr[Fin[n], Real], c: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] * c[i]

    off = standing_of(product).found.outputs["y"].off
    u = Fraction(1, 2**53)
    assert 12 * u <= off <= 12 * u * (1 + Fraction(1, 2**40))
    # float32 rounds both inputs and the product
    off = standing_of(Schedule(product).precision("fp32")).found.outputs["y"].off
    u = Fraction(1, 2**24)
    assert 12 * ((1 + u) ** 3 - 1) <= off <= 12 * 3 * u * (1 + Fraction(1, 2**20))


def test_mixed_formats_are_charged_for_both() -> None:
    """``float64`` work stored in ``float32`` rounds twice."""
    @kernel(within=1.0, bounds={"x": (-1, 1), "c": (-1, 1)})
    def mixed(
        x: Arr[Fin[n], np.float32], c: Arr[Fin[n], np.float64],
        y: Arr[Fin[n], np.float32],
    ):
        for i in y.dom:
            y[i] = x[i] * c[i]

    off = standing_of(mixed).found.outputs["y"].off
    assert off >= (1 + Fraction(1, 2**24)) * (1 + Fraction(1, 2**53)) - 1


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (lambda x: 1.0 / x, "may be 0 within the bounds"),
        (lambda x: sqrt(x * x - x), "may be below 0"),
        (lambda x: 1e30 * (1e30 * (1e30 * x)), "may overflow float32"),
    ],
)
def test_what_has_no_bound_says_why(body, why: str) -> None:
    @kernel(within=1.0, bounds={"x": (-1, 1)})
    def hard(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], np.float32]):
        for i in y.dom:
            y[i] = body(x[i])

    assert why in standing_of(hard).unknown


def test_a_root_at_zero_needs_fmax() -> None:
    @kernel(within=0.1, bounds={"x": (0, 1)})
    def rooted(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], np.float32]):
        for i in y.dom:
            y[i] = sqrt(fmax(x[i] - x[i] * x[i], 0.0))

    found = standing_of(rooted).found
    assert found is not None
    assert Fraction(1, 2**12) < found.outputs["y"].off < Fraction(1, 2**10)


def test_a_recurrence_and_a_missing_range_are_refused() -> None:
    @kernel(within=1.0, bounds={"x": (0, 1)})
    def running(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        require(n >= 1)
        y[0] = x[0]
        for i in Fin[n - 1]:
            y[i + 1] = y[i] * x[i + 1]

    assert "its own earlier values" in standing_of(running).unknown

    @kernel(within=1.0)
    def no_range(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] + x[i]

    assert "@kernel(bounds={'x': (low, high)})" in standing_of(no_range).unknown


def test_a_comparison_without_a_margin_asks_for_one() -> None:
    @kernel(within=1e-3, bounds=UNIT)
    def unsaid(x: Arr[Fin[n], Real], c: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] if x[i] * c[i] < 0.5 else 0.0

    with pytest.raises(ToleranceError, match="does not say what is right there.*tie_m"):
        Schedule(unsaid).precision("fp32")


def test_formats_hold_what_numpy_says() -> None:
    single = format_of("fp32")
    for value in (0.1, 0.5, 1 / 3, 3.0, 2.0**24, 2.0**24 + 1, 1e300):
        with np.errstate(over="ignore"):
            held = float(np.float32(value)) == value
        assert single.holds(Fraction(value)) == held
    with pytest.raises(NoBound):
        format_of("nvfp4_scaled")


# }}}


# {{{ the answers that are allowed


X = np.array([[0.0, 0, 0], [0.5, 0, 0]])
C = np.array([[0.25, 0, 0], [-0.25, 0, 0], [1.0, 0, 0]])


def assigned(*best: int):
    given = {"x": X, "c": C, "best": np.zeros(2, dtype=int)}
    return judge_answer(nearest, given, {"best": np.array(best)})


def test_a_tie_is_accepted_both_ways() -> None:
    for first in (0, 1):
        found = assigned(first, 0)
        assert found.verdict == "right"
        assert "1 of them had more than one" in found.text


def test_a_near_tie_is_accepted_both_ways_and_no_further() -> None:
    for gap, allowed in ((4e-6, {0, 1}), (4e-5, {0})):
        # squared distances to the origin: 1/16 and 1/16 + about gap
        c = np.array([[0.25, 0, 0], [0, np.sqrt(0.0625 + gap), 0]])
        given = {"x": np.zeros((1, 3)), "c": c, "best": np.zeros(1, dtype=int)}
        right = {
            j for j in (0, 1)
            if judge_answer(nearest, given, {"best": np.array([j])}).verdict == "right"
        }
        assert right == allowed


def test_a_wrong_answer_outside_the_margin_is_refused() -> None:
    found = assigned(2, 0)
    assert found.verdict == "wrong"
    assert found.text.startswith("best[0] is 2, and the right answer is 0 or 1")
    assert found.wrong == ((("best", (0,)), 2),)
    assert assigned(0, 1).verdict == "wrong"


def test_a_guard_at_a_tie_allows_either_branch_and_nothing_between() -> None:
    given = {
        "x": np.array([0.5, 0.1]), "c": np.array([0.5, 0.9]), "y": np.full(2, 7.0)
    }

    def verdict(*y: float) -> str:
        return judge_answer(choose, given, {"y": np.array(y)}).verdict

    assert verdict(3.0, 0.09) == verdict(0.25, 0.09) == "right"
    # 7 is what the array held: one of the two branches has to run
    assert verdict(7.0, 0.09) == verdict(1.0, 0.09) == "wrong"
    assert verdict(3.0, 3.0) == "wrong"
    assert verdict(3.0, 0.0900001) == "right"
    assert verdict(3.0, 0.0903) == verdict(3.0, np.nan) == "wrong"


def test_no_verdict_outside_the_range_or_the_fractions() -> None:
    given = {"x": np.array([2.0]), "c": np.array([0.0]), "y": np.zeros(1)}
    found = judge_answer(choose, given, {"y": np.zeros(1)})
    assert found.verdict == "unknown" and "outside [-1, 1]" in found.text
    given = {"x": np.array([0.5]), "y": np.zeros(1)}
    found = judge_answer(exponential, given, {"y": np.array([1.6487])})
    assert found.verdict == "unknown" and "exp()" in found.text


# }}}


# {{{ claims that look settled and are not


def unknown(obj) -> str:
    """Why nothing is known of a claim."""
    found = standing_of(obj)
    assert found.found is None, found.found
    assert all(
        fact.status is Status.ASSUMED
        for fact in obj.facts() if fact.kind in ("within", "tie-margin")
    )
    return found.unknown


def test_a_cell_that_starts_as_it_was_passed_needs_a_range() -> None:
    """``y[1]`` can be ``1e8``, and adding to it in ``float32`` loses ``0.1``."""
    @kernel(within=1e-6, bounds={"x": (-1, 1)})
    def half_set(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], np.float32]):
        require(n >= 2)
        for i in Fin[1]:
            y[i] = 0.0
        for i in y.dom:
            y[i] += x[i]

    @kernel(within=1e-6, bounds={"x": (-1, 1)})
    def set_later(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], np.float32]):
        for i in y.dom:
            y[i] += x[i]
        for i in y.dom:
            y[i] = 0.0

    for made in (half_set, set_later):
        assert "nothing says how large y can be" in unknown(made)


def test_a_cell_set_before_it_is_added_to_needs_no_range() -> None:
    @kernel(within=1e-3, bounds={"a": (-1, 1), "x": (-1, 1)})
    def product(
        a: Arr[Fin[n], Fin[m], np.float32], x: Arr[Fin[m], np.float32],
        y: Arr[Fin[n], np.float32], s: Arr[Fin[1], np.float32],
    ):
        require(m <= 50)
        s[0] = 0.0
        for j in Fin[m]:
            s[0] += x[j]
        for i in Fin[n]:
            y[i] = 0.0
            for j in Fin[m]:
                y[i] += a[i, j] * x[j]

    assert set(standing_of(product).found.outputs) == {"y", "s"}


@pytest.mark.parametrize(
    ("kind", "most", "body"),
    [
        (np.int8, 127, lambda q, x: q * q * x),
        (np.int32, 100_000, lambda q, x: (q + q * q) + x),
        (np.int32, 100_000, lambda q, x: x * q**2),
        (np.uint32, 10, lambda q, x: (q - 2 * q) * x),
    ],
)
def test_integers_that_may_wrap_round_are_refused(kind, most: int, body) -> None:
    @kernel(within=1.0, bounds={"q": (0, most), "x": (0, 1)})
    def wraps(q: Arr[Fin[n], kind], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = body(q[i], x[i])

    assert f"which {np.dtype(kind).name} does not hold" in unknown(wraps)


def test_integers_added_to_a_cell_may_wrap_round_too() -> None:
    """``y[i] += x[i] + q[i] + q[i]`` adds the two ``int8`` numbers first."""
    @kernel(within=1.0, bounds={"q": (0, 127), "x": (0, 1)})
    def adds(q: Arr[Fin[n], np.int8], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = 0.0
            y[i] += x[i] + q[i] + q[i]

    assert "which int8 does not hold" in unknown(adds)


def test_a_sum_of_integers_that_may_wrap_round_is_refused() -> None:
    @kernel(within=1.0, bounds={"q": (0, 100_000)})
    def total(q: Arr[Fin[n], np.int32], s: Arr[Fin[1], Real]):
        require(n <= 100_000)
        s[0] = reduce_sum(q[i] for i in Fin[n])

    assert "which int32 does not hold" in unknown(total)


@needs_cc
def test_the_way_out_of_wrapping_round_works() -> None:
    @kernel(within=1e-3, bounds={"q": (0, 100_000), "x": (0, 1)})
    def real(q: Arr[Fin[n], np.int32], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = 1.0 * q[i] * q[i] * x[i]

    y = np.zeros(1)
    real.compile_c()(np.array([100_000], dtype=np.int32), np.ones(1), y)
    assert y[0] == 1e10


def test_numbers_read_as_zero_are_charged() -> None:
    @kernel(within=1e-12, bounds={"x": (0, 1e-39)})
    def small(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], np.float32]):
        for i in y.dom:
            y[i] = x[i] * 1e30

    plain = Schedule(small)
    hint = plain.with_compiler_hint("c_ftz_daz", allow_fp_relaxed=True)
    assert row(plain, "within").status is Status.DECIDED
    for flushed in (plain.with_ftz(), hint, plain.optimize_lir().with_ftz()):
        assert standing_of(flushed).found.outputs["y"].off >= Fraction(1, 10**9)
        with pytest.raises(ToleranceError, match="small is not shown"):
            flushed.compile_c()


def test_a_hint_that_turns_fast_math_on_is_not_followed() -> None:
    hinted = Schedule(square, target="cuda").with_compiler_hint(
        "cuda_use_fast_math", allow_fp_relaxed=True
    )
    assert "cuda_use_fast_math changes how operations round" in unknown(hinted)


def test_a_kernel_without_a_schedule_is_bounded_for_its_target() -> None:
    """OpenCL may round a quotient and a root more than C does."""
    @kernel(within=4.1e-7, bounds={"x": (0, 1), "c": (1, 2)})
    def rooted(
        x: Arr[Fin[n], np.float32], c: Arr[Fin[n], np.float32],
        y: Arr[Fin[n], np.float32],
    ):
        for i in y.dom:
            y[i] = sqrt(x[i] / c[i] + 1.0)

    assert emit_code(rooted, target="c")
    with pytest.raises(ToleranceError, match="rooted is not shown"):
        emit_code(rooted, target="opencl")


def test_libraries_and_bundles_ask_the_claim(tmp_path) -> None:
    from loopty.backends.aot import build_library
    from loopty.backends.stage_bundle import StageBundle

    loose = Schedule(dot).precision("fp16", strict=False)
    for build in (
        loose.emit_c, loose.to_aot_spec,
        lambda: StageBundle.from_stages([loose]).compile(),
        lambda: build_library([loose], tmp_path, name="loose"),
    ):
        with pytest.raises(ToleranceError, match="dot is not shown"):
            build()
    fast = ("-ffast-math",)
    for build in (
        lambda: StageBundle.from_stages([square]).compile(extra_flags=fast),
        lambda: build_library([square], tmp_path, name="fast", extra_flags=fast),
        lambda: Schedule(square).optimize_lir().compile_c(extra_flags=fast),
    ):
        with pytest.raises(ValueError, match="states a tolerance"):
            build()


def test_cells_that_are_not_written_are_judged_too() -> None:
    @kernel(within=1e-3, bounds={"x": (-1, 1)})
    def first(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        require(n >= 2)
        for i in Fin[1]:
            y[i] = 2.0 * x[i]

    given = {"x": np.ones(3), "y": np.array([0.0, 5.0, np.nan])}
    for y, verdict in (
        ([2.0, 5.0, np.nan], "right"), ([2.0, 6.0, np.nan], "wrong"),
        ([2.0, 5.0], "wrong"),
    ):
        assert judge_answer(first, given, {"y": np.array(y)}).verdict == verdict
    with pytest.raises(ValueError, match="needs the arrays"):
        judge_answer(first, given, {})


# }}}
