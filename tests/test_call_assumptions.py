# ruff: noqa: F821
"""What a kernel needs of its callers: every check refuses what breaks it.

Each kind of assumption is broken on purpose, on each way to call that is said to
check it. The checks of sizes are also read back and compared with the condition.
"""

from __future__ import annotations

import ctypes
import itertools
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Complex,
    Dim,
    Distinct,
    Fin,
    Nat,
    Real,
    Schedule,
    assumptions_of,
    dims,
    kernel,
    require,
)
from loopty.backends.aot import AOTLibrary, build_library
from loopty.backends.entry_check import named_sizes_c, size_check_c
from loopty.backends.wasm import (
    compile_wasm,
    detect_wasm_runtime,
    detect_wasm_toolchain,
)
from loopty.ir.size_conditions import SizeCondition
from loopty.pipeline.arena import IndexView, LoopStage, Pipeline, Stage, SubView
from loopty.verify.check_reading import (
    Unreadable,
    check_of_set,
    implies,
    largest_size_in_64_bits,
    sizes_passing,
)

needs_wasm = pytest.mark.skipif(
    detect_wasm_toolchain() is None or detect_wasm_runtime() is None,
    reason="needs a WebAssembly toolchain and a runtime",
)
needs_cc = pytest.mark.skipif(
    shutil.which("cc") is None, reason="needs a C compiler"
)

n, m = dims("n m")


@kernel
def gather(idx: Arr[Fin[n], Fin[m]], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel
def scatter(
    to: Arr[Fin[n], Distinct[Fin[m]]], x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]
):
    for i in x.dom:
        y[to[i]] = x[i]


@kernel
def double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    require(n >= 1)
    for i in y.dom:
        y[i] = 2 * x[i]


def _gather_schedule(target: str = "c") -> Schedule:
    return Schedule(gather, target=target).assume(gather.m >= 8)


def _good() -> dict[str, np.ndarray]:
    return {
        "idx": np.array([7, 0, 3], dtype=np.int32),
        "x": np.arange(8.0),
        "y": np.zeros(3),
    }


def _broken_size() -> dict[str, np.ndarray]:
    return {**_good(), "idx": np.array([0, 1, 2], dtype=np.int32), "x": np.arange(7.0)}


def _broken_value() -> dict[str, np.ndarray]:
    return {**_good(), "idx": np.array([7, 8, 3], dtype=np.int32)}


def _broken_low_value() -> dict[str, np.ndarray]:
    return {**_good(), "idx": np.array([7, -1, 3], dtype=np.int32)}


def _broken_aliasing() -> dict[str, np.ndarray]:
    both = np.arange(10.0)
    return {**_good(), "x": both[:8], "y": both[6:9]}


PLANTED = {
    "size": (_broken_size, r"m >= 8.*m = 7"),
    "value too large": (_broken_value, r"\b8\b"),
    "value below zero": (_broken_low_value, r"-1"),
    "aliasing": (_broken_aliasing, r"share"),
}


def _refused(call, arguments: dict[str, np.ndarray], says: str) -> None:
    """``call`` refuses the arguments, says why, and writes nothing."""
    before = {name: value.copy() for name, value in arguments.items()}
    with pytest.raises((ValueError, IndexError), match=says):
        call(**arguments)
    for name, value in arguments.items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


# {{{ planted violations, by way of calling


@pytest.mark.parametrize("planted", PLANTED)
def test_the_list_itself_checks_a_call(planted: str) -> None:
    needs = assumptions_of(_gather_schedule())
    needs.check(**_good())
    make, says = PLANTED[planted]
    _refused(needs.check, make(), says)


@pytest.mark.parametrize("planted", PLANTED)
def test_compile_c_refuses(planted: str) -> None:
    run = _gather_schedule().compile_c()
    make, says = PLANTED[planted]
    _refused(run, make(), says)
    good = _good()
    run(**good)
    np.testing.assert_array_equal(good["y"], [7.0, 0.0, 3.0])


@needs_wasm
@pytest.mark.parametrize("planted", PLANTED)
def test_a_wasm_module_refuses(planted: str) -> None:
    module = compile_wasm(_gather_schedule("wasm"))
    make, says = PLANTED[planted]
    _refused(lambda **given: module.run("gather", **given), make(), says)
    good = _good()
    module.run("gather", **good)
    np.testing.assert_array_equal(good["y"], [7.0, 0.0, 3.0])


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> AOTLibrary:
    built = build_library(
        [_gather_schedule(), Schedule(scatter, target="c")],
        tmp_path_factory.mktemp("library"),
        name="calls",
    )
    return AOTLibrary.load(built.shared_lib_path)


@needs_cc
@pytest.mark.parametrize("planted", PLANTED)
def test_a_loaded_library_refuses(library: AOTLibrary, planted: str) -> None:
    make, says = PLANTED[planted]
    _refused(library.gather, make(), says)
    good = _good()
    library.gather(**good)
    np.testing.assert_array_equal(good["y"], [7.0, 0.0, 3.0])


@needs_cc
def test_a_loaded_library_takes_one_array_read_twice() -> None:
    """Only a written array has to be alone."""
    needs = assumptions_of(Schedule(scatter, target="c"))
    shared = np.array([1, 0], dtype=np.int64)
    needs.check(to=shared, x=shared.astype(float), y=np.zeros(3))


def _entry_check(library: AOTLibrary, name: str, arguments: list, sizes: list) -> int:
    check = getattr(library._cdll, f"{name}__loopty_entry_check")
    check.restype = ctypes.c_int32
    pointers = (ctypes.c_size_t * len(arguments))(
        *(each.ctypes.data for each in arguments)
    )
    extents = (ctypes.c_int64 * len(arguments))(*(each.size for each in arguments))
    strides = (ctypes.c_int64 * len(arguments))(
        *(each.strides[0] for each in arguments)
    )
    return check(
        pointers, extents, strides, (ctypes.c_int64 * len(sizes))(*sizes)
    )


@needs_cc
def test_the_exported_entry_check_refuses(library: AOTLibrary) -> None:
    """A C caller gets the size conditions too, which it once did not."""

    def status(given: dict[str, np.ndarray]) -> int:
        arrays = [given["idx"], given["x"], given["y"]]
        return _entry_check(library, "gather", arrays, [3, given["x"].size])

    assert status(_good()) == 0
    assert status(_broken_size()) == 3
    assert status(_broken_value()) == 5
    assert status(_broken_low_value()) == 5
    assert status(_broken_aliasing()) == 4


@needs_cc
def test_an_index_that_occurs_twice(library: AOTLibrary) -> None:
    twice = np.array([1, 1], dtype=np.int32)
    given = {"to": twice, "x": np.ones(2), "y": np.zeros(3)}
    schedule = Schedule(scatter, target="c")
    for call in (schedule.compile_c(), library.scatter, assumptions_of(schedule).check):
        _refused(call, given, "more than one cell|duplicate")
    arrays = [given["to"], given["x"], given["y"]]
    assert _entry_check(library, "scatter", arrays, [2, 3]) == 7


class _ArrayOfAnotherLibrary:
    def __init__(self, held: np.ndarray) -> None:
        self.held, self.shape = held, held.shape

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return self.held


AS_SOMETHING_ELSE = {
    "list": np.ndarray.tolist,
    "memoryview": memoryview,
    "another library": _ArrayOfAnotherLibrary,
}


@pytest.mark.parametrize("held", AS_SOMETHING_ELSE)
def test_an_index_that_is_no_numpy_array_is_checked(held: str) -> None:
    """Each of these runs, so each has to be read by the checks too."""
    given = _broken_value()
    given["idx"] = AS_SOMETHING_ELSE[held](given["idx"])
    for call in (_gather_schedule().compile_c(), assumptions_of(gather).check):
        with pytest.raises((ValueError, AttributeError), match=r"\b8\b|no attribute"):
            call(**given)


@pytest.mark.parametrize("held", ["memoryview", "another library"])
def test_storage_is_found_behind_other_types(held: str) -> None:
    both = np.arange(10.0)
    given = {"x": AS_SOMETHING_ELSE[held](both[:8]), "y": both[1:9]}
    compiled = Schedule(double, target="c").compile_c()
    for call in (compiled, assumptions_of(double).check):
        with pytest.raises(ValueError, match="share"):
            call(**given)
    np.testing.assert_array_equal(both, np.arange(10.0))


@needs_wasm
def test_a_wasm_module_reads_a_list_of_indices() -> None:
    module = compile_wasm(
        _gather_schedule("wasm"), entry_glue="int loopty_other(void) { return 1; }"
    )
    with pytest.raises(ValueError, match=r"\b8\b"):
        module.run("gather", **{**_broken_value(), "idx": [7, 8, 3]})


def test_a_library_without_a_bounds_check_leaves_a_promise() -> None:
    @kernel(non_polyhedral=True)
    def put(
        to: Arr[Fin[n], Nat], z: Arr[Fin[n], Complex], y: Arr[Fin[m], Real]
    ):
        for i in to.dom:
            if z[i] == 0:
                y[to[i]] = 1

    needs = assumptions_of(Schedule(put, target="c"), entry="c")
    (row,) = [each for each in needs.rows if each.kind == "bounds"]
    assert row.by == "promised" and "no bounds check" in row.why


# }}}


# {{{ pipelines


@kernel
def add(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = y[i] + x[i]


#: What a step of a loop reads of ``u``, and the numbers of steps for which that
#: stays inside its four entries.
PARTS = {
    "forward": ("u + t*n", {1, 2}),
    "view": (SubView("u", "t*n"), {1, 2}),
    "backward": (SubView("u", "(1 - t)*n"), {1, 2}),
    "up and down": (SubView("u", "t*(3 - t)*n"), {1}),
    "in the middle": (SubView("u", "t*(2 - t)*n"), {1, 2, 3}),
    "alternating": (SubView("u", "(t % 3)*n"), {1, 2}),
    "row before": (IndexView("u", "t - 1"), set()),
    "row after": (IndexView("u", "t + 1"), {1}),
}


@needs_cc
@pytest.mark.parametrize("part", PARTS)
def test_a_loop_that_leaves_an_array_is_refused(part: str) -> None:
    binding, inside = PARTS[part]
    rows = isinstance(binding, IndexView)
    k = Dim("k")
    pipeline = Pipeline(
        "sums",
        [LoopStage("t", "steps", [Stage(add, {"x": binding, "y": "w"})])],
        inputs={"u": ((k, n) if rows else (k,), np.float64)},
        outputs={"w": ((n,), np.float64)},
    )
    (row,) = [each for each in assumptions_of(pipeline).rows if each.kind == "bounds"]
    assert row.by == "checked" and "x stays inside its array" in row.says
    run = pipeline.compile_c()
    u = np.ones((2, 2) if rows else 4)
    for steps in range(1, 6):
        if steps in inside:
            run(u=u, w=np.zeros(2), steps=steps)
        else:
            with pytest.raises(ValueError, match="x is u.*has entries 0 to 3"):
                run(u=u, w=np.zeros(2), steps=steps)


def test_a_stage_that_gets_one_array_twice_is_a_promise() -> None:
    pipeline = Pipeline(
        "in_place",
        [Stage(add, {"x": "w", "y": "w"}), Stage(add, {"x": "u", "y": "w"})],
        inputs=("u",),
        outputs=("w",),
    )
    (row,) = assumptions_of(pipeline).promised
    assert row.says == "add: y and x are parts of w that do not overlap"


def test_the_ranges_for_a_pipeline_are_checked_on_the_arrays_of_the_call() -> None:
    twice = Schedule(double4, target="c")
    pipeline = Pipeline(
        "four_times",
        [Stage(twice, {"x": "u", "y": "v"}), Stage(twice, {"x": "v", "y": "w"})],
        inputs=("u",),
        outputs=("w",),
    ).precision("fp32", bounds={"u": 3.0})
    needs = assumptions_of(pipeline)
    first, second = needs.promised
    assert first.says.endswith("abs(x[...]) <= 3.0, where x is u")
    assert "does not read it" in second.why
    w = np.zeros(2, np.float32)
    needs.check(u=np.array([3, -3], np.float32), w=w)
    with pytest.raises(ValueError, match=r"<= 3.0, where x is u, and entry 1 is 4"):
        needs.check(u=np.array([3, 4], np.float32), w=w)


@kernel
def double4(x: Arr[Fin[m], Real], y: Arr[Fin[m], Real]):
    for i in y.dom:
        y[i] = 2 * x[i]


def _pipeline() -> Pipeline:
    return Pipeline(
        "twice_then_gather",
        [
            Stage(
                Schedule(double4, target="c").assume(double4.m % 4 == 0),
                {"x": "u", "y": "v"},
            ),
            Stage(_gather_schedule(), {"idx": "at", "x": "v", "y": "w"}),
        ],
        inputs=("u", "at"),
        outputs=("w",),
    )


def _pipeline_call(**changes) -> dict[str, np.ndarray]:
    return {
        "u": np.arange(8.0),
        "at": np.array([7, 0], dtype=np.int32),
        "w": np.zeros(2),
        **changes,
    }


def _shared() -> dict[str, np.ndarray]:
    both = np.arange(10.0)
    return _pipeline_call(u=both[:8], w=both[7:9])


PLANTED_IN_A_PIPELINE = {
    "remainder": (
        lambda: _pipeline_call(u=np.arange(6.0), at=np.array([5, 0], dtype=np.int32)),
        r"m % 4 == 0.*m = 6",
    ),
    "size": (
        lambda: _pipeline_call(u=np.arange(4.0), at=np.array([0, 1], dtype=np.int32)),
        r"m >= 8.*m = 4",
    ),
    "value": (
        lambda: _pipeline_call(at=np.array([0, 8], dtype=np.int32)),
        r"at\[1\] is 8",
    ),
    "aliasing": (_shared, "share"),
}


@needs_cc
@pytest.mark.parametrize("planted", PLANTED_IN_A_PIPELINE)
def test_a_pipeline_in_c_refuses(planted: str) -> None:
    run = _pipeline().compile_c()
    make, says = PLANTED_IN_A_PIPELINE[planted]
    _refused(run, make(), says)
    good = _pipeline_call()
    run(**good)
    np.testing.assert_array_equal(good["w"], [14.0, 0.0])


@needs_wasm
@pytest.mark.parametrize("planted", PLANTED_IN_A_PIPELINE)
def test_a_pipeline_in_wasm_refuses(planted: str) -> None:
    run = _pipeline().compile_wasm(shape_hints={"m": 8, "n": 2}).run
    make, says = PLANTED_IN_A_PIPELINE[planted]
    _refused(run, make(), says)


def test_a_condition_the_pipeline_keeps_is_proved() -> None:
    """Rows of 4 k numbers are always a multiple of 4."""
    k = Dim("k")

    @kernel
    def rows(x: Arr[Fin[4 * k], Real], y: Arr[Fin[4 * k], Real]):
        for i in y.dom:
            y[i] = x[i] + 1

    pipeline = Pipeline(
        "rows_of_four",
        [
            Stage(rows, {"x": "a", "y": "b"}),
            Stage(
                Schedule(double4, target="c").assume(double4.m % 4 == 0),
                {"x": "b", "y": "c"},
            ),
        ],
        inputs=("a",),
        outputs=("c",),
    )
    (proved,) = assumptions_of(pipeline).proved
    assert "m % 4 == 0" in proved.says and proved.why.startswith("isl")


@needs_cc
def test_a_stage_that_reads_a_row_is_checked_row_by_row() -> None:
    steps = Dim("steps")
    pipeline = Pipeline(
        "rows",
        [
            LoopStage(
                "t",
                "steps",
                [Stage(gather, {"idx": IndexView("at", "t"), "x": "u", "y": "w"})],
            )
        ],
        inputs={"u": ((m,), np.float64), "at": ((steps, n), np.int32)},
        outputs={"w": ((n,), np.float64)},
    )
    run = pipeline.compile_c()
    at = np.array([[0, 1], [2, 3]], dtype=np.int32)
    given = {"u": np.arange(4.0), "at": at, "w": np.zeros(2), "steps": 2}
    run(**given)
    np.testing.assert_array_equal(given["w"], [2.0, 3.0])
    at[1, 1] = 4
    with pytest.raises(ValueError, match=r"at\[1\] is 4"):
        run(**given)


@needs_cc
def test_the_switch_leaves_the_checks_out() -> None:
    checked = _pipeline().compile_c()
    trusted = _pipeline().compile_c(check_contract=False)
    # 4 numbers break m >= 8 and no access, so this run is safe
    given = _pipeline_call(u=np.arange(4.0), at=np.array([3, 1], dtype=np.int32))
    with pytest.raises(ValueError, match="m >= 8"):
        checked(**given)
    trusted(**given)
    np.testing.assert_array_equal(given["w"], [6.0, 2.0])


# }}}


# {{{ the list


def test_the_list_says_who_checks_what() -> None:
    needs = assumptions_of(_gather_schedule("opencl"))
    assert str(needs) == (
        "gather, called from Python:\n"
        "  checked   m >= 8  (isl: the check lets nothing else through)\n"
        "  checked   every idx[...] is in 0 <= v < m  (tested)\n"
        "  checked   y shares no storage with another argument  (tested)"
    )
    assert not needs.promised


def test_javascript_checks_nothing_of_it() -> None:
    needs = assumptions_of(_gather_schedule("wasm"), entry="js")
    assert [row.kind for row in needs.promised] == ["size", "values"]
    assert not needs.checked


def test_arrays_on_a_device_are_the_callers_word() -> None:
    needs = assumptions_of(_gather_schedule("cuda"))
    assert [row.says for row in needs.checked] == ["m >= 8"]
    assert {row.kind for row in needs.promised} == {"values", "aliasing"}


def test_a_waived_fact_is_a_promise() -> None:
    @kernel(non_polyhedral=True)
    def put(to: Arr[Fin[n], Nat], y: Arr[Fin[m], Real]):
        for i in to.dom:
            y[to[i]] = 1

    (open_,) = [
        row for row in assumptions_of(Schedule(put, target="c")).rows
        if row.kind == "bounds"
    ]
    assert open_.by == "checked"
    from loopty.verify.decided import basis_of

    schedule = Schedule(put, target="c")
    for fact in basis_of(schedule).open:
        schedule = schedule.waive(fact.id, reason="the mesh generator makes them")
    (waived,) = [row for row in assumptions_of(schedule).promised]
    assert waived.kind == "bounds" and "mesh generator" in waived.why


def test_the_bounds_of_precision_are_a_promise_that_can_be_checked() -> None:
    schedule = Schedule(double4, target="c").precision("fp32", bounds={"x": 3.0})
    needs = assumptions_of(schedule.split(double4.i, 4))
    (row,) = needs.promised
    assert row.says == "abs(x[...]) <= 3.0" and "precision" in row.why
    y = np.zeros(2, np.float32)
    needs.check(x=np.array([3.0, -3.0], np.float32), y=y)
    for bad in (3.5, -3.5, np.nan, np.inf, np.nextafter(np.float32(3), np.float32(4))):
        with pytest.raises(ValueError, match=r"abs\(x\[...\]\) <= 3.0, and entry 1"):
            needs.check(x=np.array([0.0, bad], np.float32), y=y)


def test_the_ranges_of_a_tolerance_are_listed_and_checked() -> None:
    @kernel(within=1e-3, bounds={"x": (-1, 1), "a": (0, 2)})
    def scale(a: Real, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = a * x[i]

    needs = assumptions_of(Schedule(scale, target="c"))
    assert {row.says for row in needs.promised} == {
        "abs(x[...]) <= 1.0", "0.0 <= a <= 2.0",
    }
    y = np.zeros(2)
    needs.check(a=2.0, x=np.array([1.0, -1.0]), y=y)
    with pytest.raises(ValueError, match="entry 1 is 1.5"):
        needs.check(a=2.0, x=np.array([0.0, 1.5]), y=y)
    with pytest.raises(ValueError, match="the call has 2.5"):
        needs.check(a=2.5, x=np.zeros(2), y=y)


def test_a_limit_is_not_rounded_to_the_type_of_the_array() -> None:
    schedule = Schedule(double4, target="c").precision("fp32", bounds={"x": 0.1})
    needs = assumptions_of(schedule)
    above = np.float32(0.1)  # 0.100000001490116...
    with pytest.raises(ValueError, match="entry 0"):
        needs.check(x=np.array([above]), y=np.zeros(1, np.float32))


# }}}


# {{{ a check implies its condition


CONDITIONS = [
    "n >= 1",
    "n % 4 == 0",
    "n % 4 == 3",
    "n == m",
    "2*n + 1 <= m",
    "n // 3 >= 2",
    "(n + m) % 8 == 0",
    "n - m >= -2",
]


def _condition(text: str) -> SizeCondition:
    from pymbolic import parse

    return SizeCondition(parse(text))


@pytest.mark.parametrize("text", CONDITIONS)
def test_both_checks_of_a_size_are_shown_to_imply_it(text: str) -> None:
    condition = _condition(text)
    wanted = condition.constraint()
    assert implies(condition.text, wanted).implied is True
    names = tuple(sorted(condition.names))
    code = size_check_c(condition, names)
    assert code is not None
    assert implies(named_sizes_c(code, names), wanted, language="c").implied is True


@needs_cc
def test_the_c_checks_agree_with_python(tmp_path: Path) -> None:
    from loopty.backends.entry_check import emit_entry_check_c

    source = "".join(
        emit_entry_check_c(
            f"c{at}",
            (),
            size_scalar_names=("m", "n"),
            size_conditions=(_condition(text),),
            emit_trampoline=False,
        ).c_source
        for at, text in enumerate(CONDITIONS)
    )
    (tmp_path / "checks.c").write_text(source)
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-o", "checks.so", "checks.c"],
        cwd=tmp_path,
        check=True,
    )
    checks = ctypes.CDLL(str(tmp_path / "checks.so"))
    large = (2**31, 2**61, 2**62, 2**63 - 1)
    sizes = [*range(18), *large]
    for at, text in enumerate(CONDITIONS):
        check = getattr(checks, f"c{at}__loopty_entry_check")
        for m_at, n_at in itertools.product(sizes, sizes):
            accepted = not check(None, None, None, (ctypes.c_int64 * 2)(m_at, n_at))
            holds = eval(text, {"n": n_at, "m": m_at})  # noqa: S307 - texts above
            assert holds or not accepted, (text, n_at, m_at)
            if max(m_at, n_at) < 2**60:
                assert accepted == holds, (text, n_at, m_at)


def test_a_condition_c_cannot_check_refuses_every_call() -> None:
    from loopty.backends.entry_check import emit_entry_check_c

    made = emit_entry_check_c(
        "k",
        (),
        size_scalar_names=("m", "n"),
        size_conditions=(_condition("n % m == 0"),),
    )
    assert "return 9; /* C cannot check: n % m == 0 */" in made.c_source


@pytest.mark.parametrize(
    ("check", "condition", "language", "broken"),
    [
        ("n >= 7", "n >= 8", "python", "n = 7"),
        ("n % 2 == 0", "n mod 4 = 0", "python", None),
        # C rounds toward zero, and this holds for n = -1
        ("n / 2 >= 0", "floor(n/2) >= 0", "c", "n = -1"),
        ("n >= 8 || n == 3", "n >= 8", "c", "n = 3"),
        ("!(n < 8 && n != 3)", "n >= 8", "c", "n = 3"),
    ],
)
def test_a_check_that_lets_too_much_through_is_found(
    check: str, condition: str, language: str, broken: str | None
) -> None:
    found = implies(check, condition, language=language)
    assert found.implied is False
    assert broken is None or found.why == broken


def test_text_that_cannot_be_read_decides_nothing() -> None:
    for check in ("n * m >= 3", "n / 2 >= 3", "f(n) >= 3", "n if m else 3", "n"):
        assert implies(check, "n >= 3").implied is None
        with pytest.raises(Unreadable):
            sizes_passing(check)
    assert implies("0 < n < 3", "n >= 1", language="c").implied is None
    # C applies ! to n alone, so these always hold
    for check in ("!n >= 0", "!(n) >= 0"):
        assert implies(check, "n < 0", language="c").implied is None


def test_sizes_may_be_named_alike_on_both_sides() -> None:
    import islpy as isl

    swapped = sizes_passing("n <= m", values={"n": "m", "m": "n"})
    assert swapped.is_equal(isl.Set("[m, n] -> { : m <= n }"))


def test_no_step_of_a_c_check_leaves_64_bits() -> None:
    assert largest_size_in_64_bits("n >= 8") == 2**63 - 1
    for text, step in (("2*n + m >= 8", 3), ("3*n - 1 >= 0", 3)):
        largest = largest_size_in_64_bits(text)
        assert largest is not None
        assert step * largest + 1 < 2**63 <= step * (2 * largest + 1) + 1
    assert largest_size_in_64_bits("n*m >= 8") == 2**31 - 1
    assert largest_size_in_64_bits("n >= 9223372036854775808") is None


def test_the_check_of_a_driver_is_read_back() -> None:
    import islpy as isl

    for text in ("n mod 4 = 0", "2n + 3m <= 100", "n >= 8 or n = 3"):
        wanted = isl.Set(f"[n, m] -> {{ : {text} }}")
        assert implies(check_of_set(wanted), wanted, language="c").implied is True


# }}}
