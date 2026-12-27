# ruff: noqa: F821
"""Fast math would cancel what an accuracy step corrects, so no build uses it (#943)."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import Arr, Fin, Real, Schedule, derive, kernel, reduce_sum
from loopty.backends import wasm
from loopty.backends.fast_math import math_policy_for, rounding_step
from loopty.derive import accuracy, predicates, series
from loopty.perf.profiler import inspect_compiler_feedback
from loopty.pipeline.arena import Pipeline, Stage


@kernel
def total(x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):
    out[0] = reduce_sum(x[i] for i in x.dom)


needs_wasm = pytest.mark.skipif(
    wasm.detect_wasm_toolchain() is None or wasm.detect_wasm_runtime() is None,
    reason="needs a WebAssembly toolchain and runtime",
)

#: The large numbers cancel, and take 0.75 with them where nothing is corrected.
CANCEL = np.array([1e16, 0.25, -1e16, 1e16, 0.5, -1e16] * 3)
RIGHT = 2.25


def _derived(method: str = "neumaier"):
    return accuracy.compensated_sum(total, method=method)[0]


def _pipeline(stage) -> Pipeline:
    return Pipeline("sums", [Stage(stage)], inputs=("x",), outputs=("out",))


def test_the_numbers_cancel_without_the_correction() -> None:
    out = np.zeros(1)
    Schedule(total, target="c").compile_c()(x=CANCEL, out=out)
    assert out[0] != RIGHT


@pytest.mark.parametrize("method", ["neumaier", "klein"])
def test_compile_c_keeps_the_correction(method: str) -> None:
    out = np.zeros(1)
    Schedule(_derived(method), target="c").compile_c()(x=CANCEL, out=out)
    assert out[0] == RIGHT


@needs_wasm
@pytest.mark.parametrize("method", ["neumaier", "klein"])
def test_compile_wasm_keeps_the_correction(method: str) -> None:
    out = np.zeros(1)
    run = wasm.WasmCompiled(Schedule(_derived(method), target="wasm"))
    assert run(x=CANCEL, out=out)["out"][0] == RIGHT


@needs_wasm
def test_the_module_says_why_fast_math_is_off() -> None:
    made = wasm.compile_wasm(Schedule(_derived(), target="wasm"))
    assert not made.fast_math
    assert made.fast_math_note.startswith("Fast math is off: ")
    assert "the step compensated_sum(neumaier)" in made.fast_math_note
    assert made.fast_math_note in inspect_compiler_feedback(made).summary()
    plain = wasm.compile_wasm(Schedule(total, target="wasm"))
    assert plain.fast_math and not plain.fast_math_note


def test_fast_math_is_refused_by_name() -> None:
    derived = Schedule(_derived(), target="c")
    says = r"comes from the step compensated_sum\(neumaier\), .* cancel the correction"
    with pytest.raises(ValueError, match=says + r"\. Leave out fast_math=True"):
        derived.compile_c(fast_math=True)
    with pytest.raises(ValueError, match=says):
        derived.compile_c(math_policy=math_policy_for("approx"))
    with pytest.raises(ValueError, match=says + r"\. Leave out -ffast-math"):
        derived.compile_c(extra_flags=("-ffast-math",))
    with pytest.raises(ValueError, match=says):
        wasm.compile_wasm(derived.retarget("wasm"), fast_math=True)
    with pytest.raises(ValueError, match=says):
        _pipeline(derived).compile_c(fast_math=True)
    Schedule(total, target="c").compile_c(fast_math=True)


@needs_wasm
def test_a_pipeline_keeps_the_correction() -> None:
    assert not _pipeline(_derived()).compile_wasm(shape_hints={"n": 6}).fast_math
    assert _pipeline(Schedule(total)).compile_wasm(shape_hints={"n": 6}).fast_math


def test_a_later_step_does_not_hide_the_correction() -> None:
    by_verb = derive(total).compensated_sum("out", method="klein")
    assert rounding_step(by_verb.schedule("c"))
    assert rounding_step(by_verb.kernel)
    made = _derived()
    derived = Schedule(made, target="c")
    for later in (derived.assume(made.sizes.n >= 1), derived.retarget("wasm")):
        assert rounding_step(later) == "compensated_sum(neumaier)"
    assert not rounding_step(Schedule(total, target="c"))


def test_the_steps_that_return_a_kernel_of_their_own_say_it_too() -> None:
    assert rounding_step(predicates.shewchuk_predicate("orient2d").schedule())
    assert rounding_step(series.continued_fraction(series.erfc_cf()).schedule())
