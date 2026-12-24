# ruff: noqa: F821
"""``Schedule.cross_check()``, ``LOOPTY_CROSS_CHECK`` and random kernels (#824)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, reduce_sum
from loopty.backends import (
    cross_check,
    doctor,
    known_faults,
    native_c,
    standalone,
    trial,
    wasm,
    who_is_at_fault,
)
from loopty.backends.hooks import cross_check_asked
from loopty.backends.known_faults import FaultyCompilerError
from loopty.backends.standalone import Call, CTool, NotCovered, Program
from loopty.backends.who_is_at_fault import Answer, find
from loopty.cli import main
from loopty.math import exp
from planted_optimizer import FLAG, commands_of, plant

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not (shutil.which("gcc") or shutil.which("cc")),
    reason="needs a C compiler",
)

n, m = dims("n m")


@kernel
def dot(
    x: Arr[Fin[n], np.float32], w: Arr[Fin[n], np.float32],
    y: Arr[Fin[1], np.float32],
):
    y[0] = reduce_sum(x[i] * w[i] for i in x.dom)


@kernel
def thirds(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = x[i] / 3.0


@kernel
def growth(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = exp(x[i])


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine with the real compiler alone, and a folder for the files."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("LOOPTY_CROSS_CHECK", raising=False)
    monkeypatch.delenv("LOOPTY_CC", raising=False)
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.setattr(wasm, "detect_wasm_toolchain", lambda: None)
    monkeypatch.setattr(known_faults, "opencl_devices", lambda: ([], "done"))
    monkeypatch.setattr(standalone, "RUN_LIMIT", 3.0)
    monkeypatch.setattr(who_is_at_fault, "QUICK_LIMIT", 0.5)
    monkeypatch.setattr(who_is_at_fault, "SHRINK_LIMIT", 5.0)
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    return here


@pytest.fixture
def only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Makes planted compilers the only ones here, each by its name and kind."""

    def make(**kinds: str) -> dict[str, CTool]:
        tools = {}
        for name, kind in kinds.items():
            path = plant(tmp_path / "bin" / name, kind)
            tools[name] = CTool(f"{name} 21.1.8", "clang", str(path))
        monkeypatch.setattr(cross_check, "tools_here", lambda: list(tools.values()))
        return tools

    return make


def states(found: Any) -> dict[str, str]:
    return {row.name: row.state for row in found.rows}


# {{{ what it says


def test_all_right(only: Any) -> None:
    only(clang="good")
    found = Schedule(dot, target="c").cross_check()
    assert found and not found.wrong and not found.faults and found.exact
    assert str(found) == """\
dot, at n = 0, 1, 2, 3, 4 and 17:
  plain Python      right
  the interpreter   right
  clang 21.1.8      right
Nothing rounds on these numbers, so all results have to be equal to the last digit.
That is evidence, not a proof."""


def test_a_wrong_compiler_is_named_with_the_flag(only: Any, folder: Path) -> None:
    tools = only(clang="wrong", other="good")
    found = Schedule(dot, target="c").cross_check()
    assert not found
    assert found.wrong == ("clang 21.1.8",)
    assert states(found)["other 21.1.8"] == "right"
    (fault,) = found.faults
    assert fault.whose == "compiler" and fault.avoided_by == FLAG
    said = str(fault).splitlines()
    assert said[0].startswith("clang 21.1.8 computes dot wrongly at -O3. Loopty's C is")
    assert "the same C gives y[0] = " in said[0]
    assert said[1] == (
        f'What to do: sched.compile_c(extra_flags=("{FLAG}",)) avoids it.'
    )
    assert said[2] == "Example without loopty: ./fault_clang_21.1.8_dot.c"
    # the file shows the fault, and the real compiler gets it right
    text = (folder / "fault_clang_21.1.8_dot.c").read_text()
    assert f"It is right with {FLAG}." in text and "loopty.h" not in text
    assert len(text.splitlines()) < 40

    def prints(compiler: str) -> str:
        subprocess.run([compiler, "-O3", fault.example, "-lm"], check=True)
        return subprocess.run(["./a.out"], capture_output=True, text=True).stdout

    def ends(said: str) -> bool:
        is_, right = said.removeprefix("y[0] is ").split(" and has to be ")
        return is_.strip() == right.strip()

    assert ends(prints(tools["other"].path))
    assert not ends(prints(tools["clang"].path))


@pytest.mark.parametrize(
    ("kind", "says"), [("crashing", "crashes"), ("endless", "does not end")]
)
def test_a_program_that_does_not_come_back(only: Any, kind: str, says: str) -> None:
    only(clang=kind)
    found = Schedule(dot, target="c").cross_check()
    (fault,) = found.faults
    assert fault.whose == "compiler" and fault.avoided_by == FLAG
    assert f"makes a program that {says} of dot at -O3" in fault.sentence
    assert Path(fault.example).exists()


def test_no_flag_avoids_it(only: Any) -> None:
    tools = only(clang="hopeless", other="good")
    (fault,) = Schedule(dot, target="c").cross_check().faults
    assert fault.whose == "compiler" and not fault.avoided_by
    assert "computes dot wrongly at every level" in fault.sentence
    assert "other 21.1.8 is right for the same C" in fault.sentence
    assert f"set CC={tools['other'].path}" in fault.what_to_do


def test_a_compiler_that_is_alone_and_always_wrong_is_not_blamed(only: Any) -> None:
    """The C may be at fault as well, and the message must not say otherwise."""
    only(clang="hopeless")
    (fault,) = Schedule(dot, target="c").cross_check().faults
    assert fault.whose == "loopty"
    assert "also at -O0" in fault.sentence and "loopty's fault" in fault.sentence


def test_what_could_not_be_checked_is_named(only: Any) -> None:
    only(clang="refusing", other="good")
    found = Schedule(dot, target="c").cross_check()
    assert found, "a compiler that builds nothing is no wrong result"
    assert "clang 21.1.8      not checked: the program does not build." in str(found)


def test_a_compiler_whose_programs_do_not_start_is_not_blamed(only: Any) -> None:
    only(clang="unstartable", other="good")
    found = Schedule(dot, target="c").cross_check()
    assert found and not found.faults
    assert states(found)["clang 21.1.8"] == "not checked"
    assert "no libgomp.so.1" in str(found)


def test_a_missing_backend_is_named() -> None:
    pytest.importorskip("pyopencl", reason="without it OpenCL is not looked for")
    found = Schedule(dot, target="c").cross_check()
    assert states(found)["OpenCL"] == "not checked"
    assert "pip install 'pyopencl[pocl]'" in str(found)


# }}}


# {{{ rounding and inputs


def test_where_steps_round_an_interval_is_printed(only: Any) -> None:
    only(clang="good")
    found = Schedule(thirds, target="c").cross_check()
    assert found and not found.exact
    assert set(states(found).values()) == {"agrees"}
    assert "Results may differ by rounding" in found.rule
    assert "may be between" in found.rule


def test_where_no_interval_is_known_the_part_is_printed(only: Any) -> None:
    only(clang="good")
    found = Schedule(growth, target="c").cross_check()
    assert found
    assert found.rule.startswith("Results may differ by 1e-06 of their size")
    assert "exp" in found.rule


def test_the_numbers_are_whole_and_neighbours_differ() -> None:
    schedule = Schedule(dot, target="c")
    cases, sizes = cross_check._cases(schedule, dot, {})
    assert [at["n"] for at in sizes] == [0, 1, 2, 3, 4, 17]
    for case in cases:
        x = np.asarray(case.inputs["x"].numpy())
        assert case.exact, case.why_not
        assert np.all(x == np.rint(x)) and np.all(x != 0)
        assert np.all(x[1:9] != x[: len(x[1:9])])


@kernel
def by_sixteen(x: Arr[Fin[16 * n], Real], y: Arr[Fin[16 * n], Real]):
    for i in x.dom:
        y[i] = 2.0 * x[i]


@kernel
def picked(ix: Arr[Fin[n], Fin[m]], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    for i in ix.dom:
        y[i] = x[ix[i]]


@kernel
def squares(x: Arr[Fin[n], np.complex128], y: Arr[Fin[n], np.complex128]):
    for i in x.dom:
        y[i] = y[i] + x[i] * x[i]


@kernel
def counts(x: Arr[Fin[n], np.int64], y: Arr[Fin[n], np.int64]):
    for i in x.dom:
        y[i] = 4611686018427387904 + x[i]


@kernel
def through_a_local(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[n], Real]
    for i in x.dom:
        t[i] = 2.0 * x[i]
    for i in x.dom:
        y[i] = t[n - 1 - i]


#: Names that C's own headers have.
@kernel
def rename(y1: Arr[Fin[n], Real], kernel: Arr[Fin[n], Real]):
    for i in y1.dom:
        kernel[i] = 2.0 * y1[i]


@pytest.mark.parametrize(
    "made",
    [by_sixteen, picked, squares, counts, through_a_local, rename],
    ids=lambda made: made.term.name,
)
def test_every_kind_of_argument(only: Any, made: Any) -> None:
    only(clang="good")
    found = Schedule(made, target="c").cross_check()
    assert found, found
    assert states(found)["clang 21.1.8"] in ("right", "agrees"), found


def test_a_schedule_is_checked_as_it_is_scheduled(only: Any) -> None:
    tools = only(clang="good")
    assert Schedule(thirds, target="c").split(thirds.i, 8).cross_check()
    assert commands_of(Path(tools["clang"].path))


def test_own_numbers(only: Any) -> None:
    only(clang="wrong")
    x, w = np.arange(1, 4, dtype=np.float32), np.full(3, 2, np.float32)
    y = np.zeros(1, np.float32)
    found = Schedule(dot, target="c").cross_check(x=x, w=w, y=y)
    assert str(found).startswith("dot:\n")
    assert "y[0] = 20, and it has to be 12" in str(found)
    assert y[0] == 0, "the caller's arrays stay as they are"


def test_a_kernel_for_any_type(only: Any) -> None:
    only(clang="good")
    T = DType("T", kind="floating")

    @kernel
    def twice(x: Arr[Fin[n], T], y: Arr[Fin[n], T]):
        for i in x.dom:
            y[i] = x[i] + x[i]

    assert Schedule(twice, target="c").cross_check()


# }}}


# {{{ who is at fault


def _program(code: str) -> Program:
    call = Call(("n", "x", "y"), (3, np.array([1.0, 2.0, 4.0]), np.zeros(1)))
    return Program("c", "f", code, (call,), ("y",))


def _seven(outputs: Any, flags: Any) -> Answer:
    got = outputs["y"][0]
    return Answer("right") if got == 7 else Answer("wrong", f"y[0] = {got:g}", "7")


SUM = """\
void f(int n, double const *restrict x, double *restrict y)
{
  double s = 0;
  for (int i = 0; i < n; ++i)
    s = s + x[i];
  y[0] = s;
}
"""


@pytest.fixture
def real() -> CTool:
    path = shutil.which("gcc") or shutil.which("cc")
    assert path is not None
    return CTool("the compiler", "gcc", path)


def _slow_sanitizers(folder: Path, real: CTool, seconds: float) -> CTool:
    """The compiler, whose programs with sanitizers take ``seconds`` more."""
    path = folder / "slow"
    path.write_text(f"""#!/bin/sh
'{real.path}' "$@" || exit
case "$*" in *-fsanitize=*) ;; *) exit;; esac
for arg; do [ "$last" = -o ] && built="$arg"; last="$arg"; done
mv "$built" "$built.real"
printf '#!/bin/sh\nsleep {seconds}; exec "$0.real"\n' > "$built"
chmod +x "$built"
""")
    path.chmod(0o755)
    return CTool("the slow compiler", "gcc", str(path))


def test_the_sanitizers_get_more_time_than_the_other_runs(
    real: CTool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(standalone, "RUN_LIMIT", 20.0)
    if real.run(_program(SUM), who_is_at_fault._SANITIZE).state != "done":
        pytest.skip("no sanitizers here")
    slow = _slow_sanitizers(tmp_path, real, 2 * who_is_at_fault.QUICK_LIMIT)
    program = _program(SUM.replace("i < n", "i <= n + 20"))
    fault = find(slow, program, ["-O3"], _seven, kernel="f")
    assert fault.whose == "loopty"
    assert "has an error: " in fault.sentence


def test_a_fault_says_when_the_sanitizers_did_not_finish(
    real: CTool, tmp_path: Path
) -> None:
    if real.run(_program(SUM), who_is_at_fault._SANITIZE).state == "not built":
        pytest.skip("no sanitizers here")
    slow = _slow_sanitizers(tmp_path, real, 60)
    late = (
        " The sanitizers of the slow compiler did not finish in time, so an error in "
        "loopty's C is not ruled out."
    )
    fault = find(slow, _program(SUM), ["-O3"], _seven, kernel="f")
    assert fault.whose == "unknown"
    assert fault.sentence == (
        "the slow compiler gave a wrong result for f once, and a right one when it was "
        "tried again." + late
    )
    # wrong with optimization alone
    code = SUM.replace("  y[0] = s;", """\
#ifdef __OPTIMIZE__
  s = 8;
#endif
  y[0] = s;""")
    fault = find(slow, _program(code), ["-O3"], _seven, kernel="f")
    assert fault.whose == "compiler"
    assert fault.sentence.endswith(" at -O0 and 8 at -O3." + late)


def test_loopty_is_at_fault_when_the_sanitizers_say_so(
    real: CTool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(standalone, "RUN_LIMIT", 20.0)
    program = _program(SUM.replace("i < n", "i <= n + 20"))
    probe = real.run(_program(SUM), who_is_at_fault._SANITIZE)
    if probe.state != "done":
        pytest.skip("no sanitizers here")
    fault = find(real, program, ["-O3"], _seven, kernel="f")
    assert fault.whose == "loopty"
    assert "has an error: " in fault.sentence
    assert "not the compiler's" in fault.sentence


def test_loopty_is_at_fault_when_no_optimization_is_wrong_too(real: CTool) -> None:
    fault = find(real, _program(SUM.replace("s + ", "")), ["-O3"], _seven, kernel="f")
    assert fault.whose == "loopty"
    assert fault.sentence == (
        "Loopty's C for f is wrong: y[0] = 4 also at -O0, and it has to be 7. "
        "That is loopty's fault, not the compiler's."
    )


def test_the_code_gets_smaller(real: CTool) -> None:
    code = SUM.replace("  y[0] = s;", "  if (n > 100)\n    y[0] = 1;\n  y[0] = s;")
    left = list(who_is_at_fault._smaller(code))
    assert any("n > 100" not in each and "y[0] = s" in each for each in left)
    assert all(each.count("{") == each.count("}") for each in left)


@pytest.mark.parametrize("relaxed", [False, True])
def test_a_webassembly_module_runs_the_same_program(
    monkeypatch: pytest.MonkeyPatch, relaxed: bool
) -> None:
    from loopty.backends import wasm

    monkeypatch.undo()
    here = wasm.detect_wasm_toolchain()
    if here is None or wasm.detect_wasm_runtime() is None:
        pytest.skip("no WebAssembly here")
    tool = standalone.WasmTool("wasm", "clang", here)
    cases, _ = cross_check._cases(Schedule(dot, target="c"), dot, {})
    stage = standalone.Stage.of(Schedule(dot, target="c"), "wasm")
    program = standalone.program_for(stage, [case.inputs for case in cases])
    ran = tool.run(program, ["-O3", *["-mrelaxed-simd"] * relaxed])
    if ran.state == "not run":
        pytest.skip("the runtime has no relaxed operations")
    assert ran.state == "done", ran
    for case, outputs in zip(cases, ran.outputs, strict=True):
        assert case.judge(stage.left(case.inputs, outputs)).state == "right"


def test_an_opencl_device_runs_the_same_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("pyopencl")
    monkeypatch.undo()
    devices, _ = known_faults.opencl_devices()
    devices = [device for device in devices if device.has_doubles]
    if not devices:
        pytest.skip("no OpenCL device")
    tool = standalone.OpenCLTool(devices[0])
    found = cross_check.cross_check(
        Schedule(through_a_local, target="opencl"), tools=[tool]
    )
    assert states(found)[tool.name] == "right", found


# }}}


# {{{ LOOPTY_CROSS_CHECK


def _arrays() -> dict[str, np.ndarray]:
    ones = np.ones(3, np.float32)
    return {"x": ones, "w": 2 * ones, "y": np.zeros(1, np.float32)}


def test_nothing_happens_without_the_variable() -> None:
    made = Schedule(dot, target="c").compile_c()
    assert made._before_first is None
    assert Schedule(dot, target="c").compiled()._before_first is None


@pytest.mark.parametrize("value", ["", "0", "false", "off", " OFF "])
def test_the_variable_can_be_off(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("LOOPTY_CROSS_CHECK", value)
    dot.compile_c()  # is kept from here on
    assert not cross_check_asked()

    def no(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a check was prepared, or a kept kernel built again")

    monkeypatch.setattr(cross_check, "at_first_call", no)
    assert Schedule(dot, target="c").compiled()._before_first is None
    assert Schedule(dot, target="c").compile_c()._before_first is None
    monkeypatch.setattr(native_c, "compile_native_c", no)
    assert dot.compile_c()._before_first is None


@pytest.mark.parametrize("value", ["1", "true", "on", "yes"])
def test_the_variable_can_be_on(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("LOOPTY_CROSS_CHECK", value)
    assert cross_check_asked()


@pytest.mark.parametrize("way", ["compiled", "compile_c", "kernel"])
def test_the_first_call_checks_once(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture, way: str
) -> None:
    monkeypatch.setenv("LOOPTY_CROSS_CHECK", "1")
    for _process in range(2):
        run: Any = (
            dot.compile_c() if way == "kernel"
            else getattr(Schedule(dot, target="c"), way)()
        )
        assert "LOOPTY_CROSS_CHECK" not in capfd.readouterr().err
        given = _arrays()
        run(**given)
        assert given["y"][0] == 6
        said = capfd.readouterr().err
        assert said.startswith("LOOPTY_CROSS_CHECK: dot is right on ")
        assert said.count("\n") == 1
        run(**_arrays())
        assert not capfd.readouterr().err


def test_a_wrong_compiler_stops_the_first_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LOOPTY_CROSS_CHECK", "1")
    faulty = plant(tmp_path / "bin" / "clang", "wrong")
    run = Schedule(dot, target="c").compile_c(explicit_cc=str(faulty))
    given = _arrays()
    with pytest.raises(FaultyCompilerError, match="What to do: "):
        run(**given)
    assert given["y"][0] == 0
    # what the message says to do works
    good = Schedule(dot, target="c").compile_c(
        explicit_cc=str(faulty), extra_flags=(FLAG,)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        good(**given)
    assert given["y"][0] == 6


def test_another_wrong_compiler_is_a_warning(
    monkeypatch: pytest.MonkeyPatch, only: Any
) -> None:
    monkeypatch.setenv("LOOPTY_CROSS_CHECK", "1")
    only(clang="wrong")
    run = Schedule(dot, target="c").compile_c()
    given = _arrays()
    with pytest.warns(cross_check.WrongResult, match="computes dot wrongly"):
        run(**given)
    assert given["y"][0] == 6


def test_a_kernel_that_cannot_be_checked_still_runs(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("LOOPTY_CROSS_CHECK", "1")

    def no(*args: Any, **kwargs: Any) -> Any:
        raise NotCovered("no numbers fit")

    monkeypatch.setattr(cross_check, "cross_check", no)
    given = _arrays()
    Schedule(dot, target="c").compiled()(**given)
    assert given["y"][0] == 6
    assert "dot is not checked. no numbers fit" in capfd.readouterr().err


# }}}


# {{{ random kernels


def test_random_kernels_are_right(only: Any) -> None:
    tools = only(clang="good")
    found = trial.run(list(tools.values()), 60, seeds=range(8))
    assert not found.faults, found.faults
    assert found.kernels == found.results >= 4
    assert str(found).endswith("all right.")


def test_time_can_end_before_a_kernel_is_found(
    only: Any, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture
) -> None:
    refused = (
        "@kernel\ndef f(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        "    for i in Fin[n]:\n        y[i] = x[i + 1]\n        break\n"
    )
    clock = iter(range(100))
    monkeypatch.setattr(trial, "kernel_of", lambda seed: refused)
    monkeypatch.setattr(trial.time, "monotonic", lambda: next(clock))
    found = trial.run(list(only(clang="good").values()), 5)
    assert str(found) == "Random kernels: nothing here ran one."
    assert not capfd.readouterr().err


def test_random_kernels_find_a_fault(
    only: Any, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    tools = only(clang="wrong", other="good")
    source = (
        "@kernel\ndef f(x: Arr[Fin[n], Real], w: Arr[Fin[n], Real], "
        "y: Arr[Fin[1], Real], z: Arr[Fin[n], Real]):\n"
        "    for i in z.dom:\n        z[i] = 2.0 * x[i]\n"
        "    y[0] = reduce_sum(x[k] * w[k] for k in x.dom)\n"
    )
    monkeypatch.setattr(trial, "SIZES", ((3, 0), (5, 0)))
    monkeypatch.setattr(trial, "kernel_of", lambda seed: source)
    said: list[Any] = []
    found = trial.run(list(tools.values()), 60, seeds=range(3), say=said.append)
    assert found.faults == said and len(said) == 1
    assert said[0].tool == "clang 21.1.8" and said[0].avoided_by == FLAG
    assert "wrong ones on clang 21.1.8" in str(found)
    assert Path(said[0].example).exists()


def test_the_doctor_tries_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    asked = []

    def run(tools: Any, seconds: float, say: Any) -> trial.Trial:
        asked.append((tools, seconds))
        return trial.Trial(3, 3)

    monkeypatch.setattr(trial, "run", run)
    assert main(["doctor", "--minutes", "0.5"]) in (0, 1)
    assert "3 random kernels, 3 results: all right." in capsys.readouterr().out
    (tools, seconds) = asked[0]
    assert seconds == 30
    main(["doctor", "--minutes", "0.5", "--json"])
    record = json.loads(capsys.readouterr().out)
    assert record["random_kernels"] == {"kernels": 3, "results": 3, "faults": []}


def test_a_fault_of_a_random_kernel_is_a_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    fault = who_is_at_fault.Fault("f", "clang", "c", "compiler", "clang is wrong.")
    monkeypatch.setattr(trial, "run", lambda *a, **k: trial.Trial(1, 1, [fault]))
    monkeypatch.setattr(doctor, "tools", lambda: iter(()))
    assert main(["doctor", "--minutes", "1", "--json"]) == 1
    record = json.loads(capsys.readouterr().out)
    assert not record["ok"]
    assert record["random_kernels"]["faults"][0]["says"].startswith("clang is wrong.")


# }}}
