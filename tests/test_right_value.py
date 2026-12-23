"""The right value of a small kernel: computed, proved, and used to judge results.

The theorems are in ``verified/Exact.lean`` and ``verified/Judge.lean``. What nobody
proves is tested here: that Python finds the numbers Lean is asked to prove, that the
interpreter and compiled programs return them, and that rounding in any direction and
any grouping does.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import itertools
import random
import shutil
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from loopty import Schedule
from loopty.ir.interpret import interpret
from loopty.verify import lean_files, right_value
from loopty.verify.exact_run import Around, Tally, Undefined
from loopty.verify.right_value import NoRightValue, judge_runs, must_be_exact
from loopty.verify.right_value import right_value as value_of

sys.path.append(str(Path(__file__).resolve().parent / "kernels"))

import lean_programs  # noqa: E402
import right_values  # noqa: E402

VERIFIED = Path(__file__).resolve().parent.parent / "verified"
CASES = right_values.cases()
DOT, SIXTEEN = CASES["dot"]
EXACT_CASES = [name for name in CASES if must_be_exact(*CASES[name])]


def _outputs(kernel: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    """The arguments of a run: copies of the inputs, and NaN where it writes."""
    out = {name: np.array(value) for name, value in inputs.items()}
    if "y" in dict(kernel.term.params) and "y" not in out:
        first = next(iter(out.values()))
        name = kernel.term.name
        shape = 1 if name in ("dot", "mean", "norm") else first.shape[0]
        out["y"] = np.full(
            first.shape if name == "rows" else shape, np.nan, first.dtype
        )
    return out


# {{{ what the user reads


def test_the_message_of_a_value_without_lean() -> None:
    right = value_of(DOT, SIXTEEN, lean=False)
    assert str(right) == (
        "Computed, not proved: dot(x, w) = 272, exactly, in any order of the sum.\n"
        "  Not checked by Lean: it was not asked.\n"
        "  Assumed: a number that float32 holds is not changed by rounding, and the "
        "compiler regroups sums and products, fuses them, folds constants and moves "
        "signs, and does nothing else.\n"
        "  Trusted: loopty's arithmetic with fractions, the export of the kernel, and "
        "the bits of inputs and results."
    )
    assert repr(right) == str(right)


def test_what_clang_21_returned_is_wrong() -> None:
    """The result of #821: ``acc * x + w`` in place of ``acc + x * w``."""
    right = value_of(DOT, SIXTEEN, lean=False)
    judged = right.judge(
        {"y": np.array([326], np.float32)}, by="clang 21.1.8 at -O3 -ffast-math"
    )
    assert judged.verdict == "wrong"
    assert str(judged) == (
        "clang 21.1.8 at -O3 -ffast-math returned 326. That is wrong: it has to be "
        "272. The right value is computed, not proved."
    )
    assert judged.wrong == ((("y", (0,)), np.float32(326)),)
    good = right.judge({"y": np.array([272], np.float32)}, by="gcc 16.2")
    assert str(good).startswith("gcc 16.2 returned 272. That is right.")
    for bad in (np.nan, np.inf, np.nextafter(np.float32(272), np.float32(0))):
        assert right.judge({"y": np.array([bad], np.float32)}).verdict == "wrong"


def test_the_message_of_many_cells() -> None:
    kernel, inputs = CASES["lower"]
    right = value_of(kernel, inputs, lean=False)
    assert right.summary == (
        "Computed, not proved: lower(L, x) gives y[0] = -6, y[1] = 0, y[2] = 8, "
        "y[3] = 20.5, exactly, in any order of its sums."
    )
    found = {"y": np.array([-6, -0.0, 8, 20.5])}
    assert right.judge(found).verdict == "right"  # -0.0 is 0
    found["y"][1:3] = 1
    assert right.judge(found, by="It").text.startswith(
        "It returned y[1] = 1. That is wrong: it has to be 0. 2 of 4 cells are wrong."
    )


MEAN = value_of(*CASES["mean"], lean=False)


def test_the_messages_of_an_interval() -> None:
    assert MEAN.summary == (
        "Computed, not proved: mean(x) = 7/3 in exact arithmetic, and between "
        "2.3333333333333325 and 2.3333333333333342 however it rounds, in any order "
        "of the sum."
    )
    assert "each step returns the float64 number nearest to its exact" in str(MEAN)
    assert value_of(*CASES["norm"], lean=False).summary == (
        "Computed, not proved: norm(x) is between 4.5825756949558387 and "
        "4.5825756949558413, however it rounds, in any order of its sums."
    )
    assert value_of(*CASES["rows"], lean=False).summary == (
        "Computed, not proved: rows(A) gives y[0, 0] between 0.26631175 and "
        "0.26631189, y[0, 1] between -0.53262378 and -0.53262351, y[0, 2] "
        "between 0.79893526 and 0.79893566, y[1, 0] between 0.123419144 "
        "and 0.123419204 and 2 more, however it rounds, in any order of its sums."
    )
    tenths = {"A": np.array([[1, 2], [3, 4]], np.float32), "x": np.full(2, 0.1, "f4")}
    assert value_of(right_values.matvec, tenths, lean=False).summary == (
        "Computed, not proved: matvec(A, x) gives y[0] = 0.30000000447034836, y[1] = "
        "0.7000000104308128, in exact arithmetic. However it rounds, in any order of "
        "its sums, no interval is wider than that of y[1], between 0.69999992 and "
        "0.70000010."
    )


def _y(value: Any, dtype: Any = np.float64) -> dict[str, Any]:
    return {"y": np.array([value], dtype)}


def test_an_interval_judges_a_result() -> None:
    low, high = (float(ends["y", (0,)]) for ends in (MEAN.low, MEAN.high))
    inside = MEAN.judge(_y(7 / 3), by="gcc at -O3")
    assert inside.verdict == "possible"
    assert inside.text.startswith(
        "gcc at -O3 returned 2.3333333333333335. That is possible: rounding explains"
    )
    # The first numbers of the format outside of the interval.
    for outside in (np.nextafter(low, 0), np.nextafter(high, 3), np.nan, np.inf):
        judged = MEAN.judge(_y(outside))
        assert judged.verdict == "wrong", outside
        assert judged.wrong[0][0] == ("y", (0,))
        assert (
            "That is wrong: rounding allows only what is between 2.3333333333333325 "
            "and 2.3333333333333342."
        ) in judged.text


@pytest.mark.parametrize(
    "how", [{"by": "clang -O3 -ffast-math"}, {"flags": ("-O3", "-freciprocal-math")}]
)
def test_a_flag_that_allows_more_gives_no_verdict(how: dict[str, Any]) -> None:
    judged = MEAN.judge(_y(2.0), **how)
    assert judged.verdict == "unknown"
    assert "-math allows more than the interval covers." in judged.text
    # An exact value holds for them too.
    right = value_of(DOT, SIXTEEN, lean=False)
    assert right.judge(_y(326), **how).verdict == "wrong"


def test_a_value_without_an_interval_gives_no_verdict() -> None:
    kernel, inputs = right_values.clipped, {"x": np.array([0.3]), "a": 0.75}
    right = value_of(kernel, inputs, lean=False)
    assert not right.exact and right.low is None and right.high is None
    assert "it chooses between two values. No interval is known for that." in str(right)
    judged = right.judge(_y(0.2))
    assert judged.verdict == "unknown"
    assert "a correct run may round. y[0] is not a sum of products" in str(judged)


def test_a_schedule_proves_its_value() -> None:
    right = Schedule(DOT).prove_value(**SIXTEEN)
    assert right.cells == {("y", (0,)): 272} and right.exact


# }}}


# {{{ several runs


def test_several_runs_are_judged_together(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    monkeypatch.setattr(
        right_value, "right_value",
        lambda *args, lean=True, **kwargs: (
            asked.append(lean), value_of(*args, lean=False, **kwargs)
        )[1],
    )
    good, bad = _y(272, np.float32), _y(326, np.float32)
    agreed = judge_runs(DOT, SIXTEEN, {"gcc at -O3": good, "clang at -O0": good})
    assert agreed.wrong == () and asked == [False]

    both = judge_runs(DOT, SIXTEEN, {"gcc at -O3": good, "clang at -O3": bad})
    # Lean is asked before a run is called wrong.
    assert both.wrong == ("clang at -O3",) and asked == [False, False, True]
    assert str(both) == (
        "Computed, not proved: dot(x, w) = 272, exactly, in any order of the sum.\n"
        "  gcc at -O3 returned 272. That is right. The right value is computed, not "
        "proved.\n"
        "  clang at -O3 returned 326. That is wrong: it has to be 272. The right value "
        "is computed, not proved."
    )


def test_several_runs_with_flags_or_without_a_value() -> None:
    kernel, inputs = CASES["mean"]
    runs = {"gcc": _y(7 / 3), "clang": _y(2.0)}
    loose = {"clang": ("-O3", "-ffast-math")}
    found = judge_runs(kernel, inputs, runs, flags=loose, lean=False)
    verdicts = {name: one.verdict for name, one in found.runs.items()}
    assert verdicts == {"gcc": "possible", "clang": "unknown"} and not found.wrong

    none = judge_runs(kernel, {"x": np.array([np.inf, 0, 0])}, runs)
    assert none.right is None and not none.wrong
    assert str(none) == (
        "No right value: x[0] is inf, and infinities and NaN are outside the model.\n"
        "  gcc: no verdict.\n  clang: no verdict."
    )


# }}}


# {{{ when the result has to be exact


def _pair(*x: Any, w: Any = None, dtype: Any = np.float32) -> dict[str, Any]:
    x = np.array(x, dtype)
    return {"x": x, "w": np.ones_like(x) if w is None else np.array(w, dtype)}


@pytest.mark.parametrize(
    ("inputs", "reason"),
    [
        (_pair(2**24 - 2, 1), ""),
        (_pair(2**24 - 1, 1), "add up to 25 binary digits, and float32 holds 24"),
        # The terms cancel, but a part of the sum may still round.
        (_pair(2**24 - 1, 2 - 2**24, 5), "add up to 26 binary digits"),
        (_pair(2.0**-126, 2.0**-125), ""),
        (_pair(2.0**-130, 2.0**-130), "too small for float32"),
        (_pair(2.0**-70, w=[2.0**-70]), "too small for float32"),
        (_pair(0.1, w=[0.1]), "add up to 48 binary digits"),
        (_pair(np.inf), "x[0] is inf"),
        (_pair(1, np.nan), "x[1] is nan"),
    ],
)
def test_must_be_exact(inputs: dict[str, Any], reason: str) -> None:
    said = must_be_exact(DOT, inputs)
    assert bool(said) == (not reason)
    assert reason in said.reason


@pytest.mark.parametrize(
    ("kernel", "inputs", "reason"),
    [
        (lean_programs.gather, {}, "depends on data"),
        (lean_programs.forward, {"L": np.zeros((2, 2)), "b": np.zeros(2)},
         r"x\[0\] has no right value here: it divides by zero"),
        (lean_programs.nested, {"A": np.ones((2, 2)), "w": np.ones(2)},
         r"it reads z\[0\], which has no value yet"),
        (lean_programs.matvec, {"x": np.ones(2)}, "no argument gives the size m"),
        (DOT, {**SIXTEEN, "x": np.ones(16, np.uint8)}, "uint8, which is not covered"),
        (lean_programs.every_other, {"x": np.full(3, 2**62)}, "may overflow"),
    ],
)
def test_no_right_value_says_why(kernel: Any, inputs: Any, reason: str) -> None:
    with pytest.raises(NoRightValue, match=reason):
        value_of(kernel, inputs, lean=False)
    assert not must_be_exact(kernel, inputs)


def test_an_array_that_is_only_written_may_hold_anything() -> None:
    full = {**SIXTEEN, "y": np.full(1, np.nan, np.float32)}
    assert must_be_exact(DOT, full)
    assert value_of(DOT, full, lean=False).arguments == ("x", "w")
    assert np.isnan(full["y"][0])


def test_an_unknown_argument_is_a_mistake_of_the_caller() -> None:
    with pytest.raises(TypeError, match="dot has no parameter z. It has: x, w, y"):
        value_of(DOT, {**SIXTEEN, "z": 1})


def _rounded(x: Fraction, digits: int, up: bool) -> Fraction:
    """``x`` to ``digits`` binary digits, up or down."""
    if not x:
        return x
    e = 0
    while abs(x) / Fraction(2) ** e >= 2**digits:
        e += 1
    while abs(x) / Fraction(2) ** (e - 1) < 2**digits:
        e -= 1
    n, rest = divmod(x / Fraction(2) ** e, 1)
    return (n + bool(up and rest)) * Fraction(2) ** e


def _any_run(
    terms: list[tuple[int, int]], digits: int, rng: random.Random, nearest: bool = False
) -> Fraction:
    """One of the runs that ``Sums`` and ``Returns`` in ``Rounding.lean`` allow.

    With ``nearest`` it is one that ``Runs`` in ``Standard.lean`` allows.
    """

    def step(x: Fraction) -> Fraction:
        if nearest:
            return min(
                (_rounded(x, digits, up) for up in (False, True)),
                key=lambda number: abs(number - x),
            )
        return _rounded(x, digits, rng.random() < 0.5)

    parts: list[Any] = [*terms, *[Fraction(0)] * rng.randrange(3)]
    while len(parts) > 1:
        a, b = (parts.pop(rng.randrange(len(parts))) for _ in range(2))
        if isinstance(b, tuple):
            b = step(Fraction(b[0] * b[1]))
        fused = isinstance(a, tuple) and rng.random() < 0.5
        if isinstance(a, tuple):
            a = Fraction(a[0] * a[1])
        parts.append(step((a if fused else step(a)) + b))
    (last,) = parts
    return step(Fraction(last[0] * last[1])) if isinstance(last, tuple) else last


def test_every_run_is_exact_below_the_bound_and_not_above_it() -> None:
    """The bound of the theorem, with every direction of rounding."""
    rng = random.Random(5)
    above = 0
    for _ in range(400):
        digits = rng.randrange(4, 12)
        terms = [(rng.randrange(-9, 10), rng.randrange(-9, 10)) for _ in range(6)]
        tally = Tally.number(0, 0)
        for x, w in terms:
            tally = tally + Tally.number(x, 0) * Tally.number(w, 0)
        runs = {_any_run(terms, digits, rng) for _ in range(40)}
        if tally.size < 2**digits:
            assert runs == {tally.value}, (terms, digits)
        else:
            above += runs != {tally.value}
    assert above > 50


# }}}


# {{{ programs that run


@pytest.mark.parametrize("name", CASES)
def test_the_interpreter_returns_the_right_value(name: str) -> None:
    kernel, inputs = CASES[name]
    arrays = _outputs(kernel, inputs)
    interpret(kernel.term, arrays)
    judged = value_of(kernel, inputs, lean=False).judge(arrays)
    assert judged.verdict == ("right" if name in EXACT_CASES else "possible"), judged


def test_every_run_lies_in_its_interval() -> None:
    """Rounding to the nearest, in random orders, with products fused or not."""
    rng = random.Random(8)
    wider = []
    for _ in range(120):
        digits = rng.randrange(4, 12)
        most = 2**digits - 1
        terms = [
            (rng.randint(-most, most), rng.randint(-most, most))
            for _ in range(rng.randrange(1, 9))
        ]
        around = Around.number(digits, 0, 0)
        for x, w in terms:
            around = around + Around.number(digits, x, 0) * Around.number(digits, w, 0)
        value = sum(x * w for x, w in terms)
        runs = [_any_run(terms, digits, rng, nearest=True) for _ in range(60)]
        spread = max(abs(run - value) for run in runs)
        assert around.center == value and spread <= around.radius, (terms, digits)
        sizes = sum(abs(x * w) for x, w in terms)
        assert around.radius <= sizes * ((1 + Fraction(1, 2**digits)) ** len(terms) - 1)
        wider += [float(around.radius / spread)] if spread else []
    # The interval is not empty talk: on half of them it is less than 8 times too wide.
    assert 1 <= min(wider) < 2 and sorted(wider)[len(wider) // 2] < 8


@pytest.mark.parametrize(
    ("kernel", "inputs", "reason"),
    [
        ("mean", {"x": np.array([1, 2, 4], np.int64)}, "it computes with"),
        ("mean", {"x": np.array([1e-200, 0, 0]) ** 1}, ""),
    ],
)
def test_no_interval_says_why(kernel: str, inputs: Any, reason: str) -> None:
    asked = right_value._asked(getattr(right_values, kernel), inputs)
    assert reason in asked.why_open and bool(asked.ends) == (not reason)


@pytest.mark.parametrize(
    ("size", "reason"), [(1e-200, "product or quotient may be too small"),
                         (1e200, "step may overflow")]
)
def test_a_root_outside_of_the_format(size: float, reason: str) -> None:
    with pytest.raises(NoRightValue, match=f"Rounded, for y.0., a {reason}"):
        value_of(right_values.norm, {"x": np.array([size, 0, 0])}, lean=False)


def test_steps_that_may_have_no_result_have_no_interval() -> None:
    one, three = Around.number(24, 1, 0), Around.number(24, 3, 0)
    third = one / three
    assert isinstance(third, Around)
    nearly_zero = third * three + -one
    for result in (one / nearly_zero, nearly_zero.sqrt(), (-one).sqrt()):
        assert isinstance(result, Undefined), result


COMPILERS = [name for name in ("gcc", "clang") if shutil.which(name)]
SETTINGS = [
    {"opt_level": level, "fast_math": fast, "contract": contract, "native": native}
    for level, fast, contract, native in (
        (0, False, False, False), (3, False, False, True), (3, False, True, True),
        (3, True, True, True), (3, True, False, False), (2, True, True, False),
    )
]


@pytest.mark.parametrize("compiler", COMPILERS)
@pytest.mark.parametrize("name", EXACT_CASES)
def test_compiled_programs_return_the_right_value(name: str, compiler: str) -> None:
    kernel, inputs = CASES[name]
    right = value_of(kernel, inputs, lean=False)
    assert right.exact
    for setting in SETTINGS:
        arrays = _outputs(kernel, inputs)
        built = Schedule(kernel).compile_c(explicit_cc=compiler, **setting)
        built(**arrays)
        judged = right.judge(arrays, by=f"{compiler} with {setting}")
        assert judged.verdict == "right", judged


@pytest.mark.parametrize("compiler", COMPILERS)
@pytest.mark.parametrize("name", ["mean", "tenths", "norm", "rows"])
def test_compiled_programs_return_a_possible_value(name: str, compiler: str) -> None:
    kernel, inputs = CASES[name]
    right = value_of(kernel, inputs, lean=False)
    assert right.bounded
    for setting in SETTINGS:
        arrays = _outputs(kernel, inputs)
        built = Schedule(kernel).compile_c(explicit_cc=compiler, **setting)
        built(**arrays)
        judged = right.judge(arrays, by=f"{compiler} with {setting}")
        assert judged.verdict == "possible", judged


def test_the_fault_of_clang_21_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """The faulty module itself, where that compiler is at hand."""
    from loopty import compile_wasm
    from loopty.backends import wasm

    toolchain = wasm.detect_wasm_toolchain()
    if toolchain is None or wasm.detect_wasm_runtime() is None:
        pytest.skip("no WebAssembly toolchain")
    if not wasm._contraction_flags(toolchain):
        pytest.skip("this compiler contracts sums of products rightly")
    right = value_of(DOT, SIXTEEN, lean=False)

    def judged() -> str:
        module = compile_wasm(DOT, relaxed_simd=True, fast_math=True, opt_level=3)
        left = module.run("dot", **_outputs(DOT, SIXTEEN))
        return right.judge(left, by="clang").text

    assert judged().startswith("clang returned 272. That is right.")
    monkeypatch.setattr(wasm, "_contraction_flags", lambda toolchain: ())
    assert judged().startswith("clang returned 326. That is wrong: it has to be 272.")


# }}}


# {{{ Lean


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "verified_export_values", VERIFIED / "export_values.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_values_are_the_exported_ones() -> None:
    assert VERIFIED.joinpath("Values.lean").read_text() == _load().text()


def test_without_lean_the_value_is_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lean_files.shutil, "which", lambda name: None)
    right = value_of(DOT, SIXTEEN)
    assert right.how == "computed" and right.why_computed == "Lean is not installed"
    assert "proved:" not in str(right).lower().replace("not proved:", "")


def test_a_large_case_is_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(right_value, "LEAN_OPERATIONS", 31)
    right = value_of(DOT, SIXTEEN)
    assert right.why_computed == "32 operations are more than the 31 it is given"


@pytest.fixture(scope="module")
def lean() -> None:
    """Lean, or a skip, by the rules of ``tests/test_lean_program.py``."""
    from test_lean_program import _lean_command

    _lean_command()


@pytest.mark.lean
def test_lean_proves_the_value_of_dot(lean: None) -> None:
    right = Schedule(DOT).prove_value(**SIXTEEN)
    assert right.proved, right
    assert set(right.axioms) <= lean_files.AXIOMS
    assert right.summary == (
        "Proved: dot(x, w) = 272, exactly, in any order of the sum."
    )
    assert "Assumed: " in str(right) and "Trusted: Lean's kernel with" in str(right)
    wrong = right.judge({"y": np.array([326], np.float32)}, by="clang")
    assert str(wrong) == "clang returned 326. That is wrong: it has to be 272."


@pytest.mark.lean
def test_lean_refuses_a_value_that_is_not_right(lean: None) -> None:
    kernel, inputs = CASES["mean"]
    text = right_value._asked(kernel, inputs).lean()
    assert lean_files.check(text).accepted
    planted = text.replace("7 / 3", "7 / 2")
    assert planted != text and not lean_files.check(planted).accepted
    # The value is right, and says nothing about other orders.
    stronger = text.replace("program.Gives ", "program.GivesInAnyOrder float64 ")
    stronger = stronger.replace("gives_sound", "givesInAnyOrder_sound")
    assert not lean_files.check(stronger).accepted
    unproved = "theorem no : 1 = 2 := sorry\n#print axioms no"
    assert not lean_files.check(unproved).accepted


@pytest.mark.lean
def test_a_disagreement_is_loud(lean: None, monkeypatch: pytest.MonkeyPatch) -> None:
    run = right_value.run

    def off_by_one(*args: Any, **kwargs: Any) -> Any:
        ran = run(*args, **kwargs)
        for cell, value in ran.cells.items():
            ran.cells[cell] = dataclasses.replace(value, exact=value.exact + 1)
        return ran

    monkeypatch.setattr(right_value, "run", off_by_one)
    with pytest.raises(right_value.LeanDisagrees, match="Please report this"):
        value_of(DOT, SIXTEEN)


def _random_cases() -> list[Any]:
    """Kernels with every operation that fractions have, on random inputs."""
    rng = np.random.default_rng(11)

    def whole(*shape: int) -> Any:
        return rng.integers(-9, 10, shape).astype(float)

    def any_bits(*shape: int) -> Any:
        return rng.standard_normal(shape) * 2.0 ** rng.integers(-30, 30, shape)

    k, out = lean_programs, []
    for made, (m, n) in itertools.product((whole, any_bits), ((0, 2), (3, 4))):
        both = {"A": made(m, n), "w": made(n), "z": made(m)}
        out += [
            (k.nested, both),
            (k.matvec, {"A": both["A"], "x": both["w"]}),
            (k.triangle, {"a": made(n, n)}),
            (k.running, {"x": made(n)}),
            (k.forward, {"L": made(n, n) + 50 * np.eye(n), "b": made(n)}),
            (k.waves, {"u": made(m, n + 1)}),
            (k.accumulated, {"A": both["A"].astype(np.float32)}),
            (right_values.mean, {"x": made(n + 1)}),
            (right_values.norm, {"x": made(n + 1)}),
            (right_values.rows, {"A": both["A"].astype(np.float32)}),
            (right_values.clipped, {"x": made(n), "a": 0.75}),
        ]
    return [*out, (k.every_other, {"x": np.arange(5) - 2})]


@pytest.mark.lean
def test_lean_proves_what_python_computes(lean: None) -> None:
    """The two readings of a program agree, value by value."""
    seen = set()
    for kernel, inputs in _random_cases():
        right = value_of(kernel, inputs)
        assert right.proved, right
        seen.add(right.exact)
    assert seen == {True, False}


# }}}
