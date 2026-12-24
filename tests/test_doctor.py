"""``loopty doctor`` and the OpenCL entries of the registry (#824, #764)."""

from __future__ import annotations

import json
import shutil
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from loopty import Arr, Fin, Real, Schedule, dims, kernel
from loopty.backends import doctor, known_faults
from loopty.backends.known_faults import (
    KNOWN_FAULTS,
    FaultyCompilerError,
    OpenCLDevice,
    Outcome,
    UncheckedCompiler,
    examine_opencl_device,
)
from loopty.cli import main
from planted_compiler import plant

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not (shutil.which("gcc") or shutil.which("cc")),
    reason="needs a C compiler",
)

TWICE, HELD_LOOP = (fault for fault in KNOWN_FAULTS if fault.target == "opencl")

POCL = OpenCLDevice(
    platform=0,
    index=0,
    runtime="Portable Computing Language",
    version="OpenCL 3.0 PoCL 7.0  Linux, Release, LLVM 19.1.7",
    name="cpu-somewhere",
    driver="7.0",
    is_cpu=True,
)

n, m = dims("n m")


@pytest.fixture(autouse=True)
def nothing_else_here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine with no compiler and no device but what a test plants."""
    from loopty.backends import wasm

    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(known_faults, "_FOUND", {})
    monkeypatch.delenv("LOOPTY_CC", raising=False)
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.setattr(wasm, "detect_wasm_toolchain", lambda: None)
    monkeypatch.setattr(known_faults, "opencl_devices", lambda: ([], "done"))
    folder = tmp_path / "bin"
    which = shutil.which

    def only_planted(name: str, *rest, **more) -> str | None:
        if name in ("gcc", "clang", "cc", "nvcc"):
            name = str(folder / name)
        return which(name, *rest, **more)

    # not shutil.which itself, which finds the real compiler behind a planted one
    for module in (known_faults, doctor):
        monkeypatch.setattr(module, "shutil", SimpleNamespace(which=only_planted))
    return folder


def _a_device(monkeypatch: pytest.MonkeyPatch, states, device=POCL) -> None:
    """Plant ``device``. ``states`` has what a program does there, by its flags."""

    def runner(_, faults):
        def run(fault, flags):
            state = states.get((fault.name, "-cl-opt-disable" in flags), "right")
            return Outcome(state, (0,) if state == "wrong" else fault.expected)

        return run

    monkeypatch.setattr(known_faults, "opencl_devices", lambda: ([device], "done"))
    monkeypatch.setattr(known_faults, "_device_runner", runner)


POCL_72 = {(TWICE.name, False): "wrong"}
POCL_70 = {
    **POCL_72,
    (HELD_LOOP.name, False): "wrong",
    (HELD_LOOP.name, True): "wrong",
}


def _said(capsys) -> dict[str, str]:
    lines = capsys.readouterr().out.split("\n\n")[0].splitlines()
    return {line[:30].strip(): line[30:].strip() for line in lines}


# {{{ what it says


def test_a_good_compiler(nothing_else_here: Path, capsys) -> None:
    cc = plant(nothing_else_here / "gcc", "good")
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"cc 14.2.0, {cc} ")
    assert out.splitlines()[0].endswith("  good")
    assert "does not prove" in out


def test_a_compiler_with_a_workaround_is_good(nothing_else_here: Path, capsys) -> None:
    plant(nothing_else_here / "gcc", "faulty")
    assert main(["doctor"]) == 0
    said = capsys.readouterr().out.splitlines()[0]
    good = "good, with a workaround that loopty uses (loop splitting, #777)"
    assert said.endswith(good)


def test_a_compiler_that_is_wrong_gives_exit_code_1(
    nothing_else_here: Path, capsys
) -> None:
    plant(nothing_else_here / "gcc", "hopeless")
    clang = plant(nothing_else_here / "clang", "good", version="clang version 19.1.1")
    assert main(["doctor"]) == 1
    first, second = capsys.readouterr().out.splitlines()[:2]
    assert "wrong numbers in 1 of 1 check (loop splitting, #777). " in first
    assert f"Use {clang}: set CC={clang}" in first
    assert second.endswith("good")


def test_a_fault_that_loopty_did_not_know_of_a_compiler_is_wrong(
    nothing_else_here: Path, capsys
) -> None:
    """A build takes the workaround only for the kinds that the entry names."""
    clang = plant(nothing_else_here / "clang", "faulty")
    text = clang.read_text().replace("cc (Packager 1.2) 14.2.0", "clang version 30.0.0")
    clang.write_text(text)
    assert main(["doctor"]) == 1
    said = capsys.readouterr().out.splitlines()[0]
    assert "wrong numbers in 1 of 1 check" in said
    assert "Set CC to another compiler" in said and "issues/777" in said


@pytest.mark.parametrize(
    ("kind", "why"),
    [("hanging", "did not finish"), ("foreign", "this machine cannot run")],
)
def test_a_check_that_does_not_end(
    kind: str, why: str, nothing_else_here: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(known_faults, "BUILD_LIMIT", 1.0 if kind == "hanging" else 5.0)
    plant(nothing_else_here / "gcc", kind)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert main(["doctor"]) == 0
    said = capsys.readouterr().out.splitlines()[0]
    assert "not known: 1 of 1 check" in said and why in said


def test_a_machine_with_nothing(capsys) -> None:
    assert main(["doctor"]) == 0
    assert _said(capsys)["C compiler"].startswith("not checked: none here. Install gcc")


def test_a_compiler_that_CC_names_and_is_not_there(monkeypatch, capsys) -> None:
    monkeypatch.setenv("CC", "no-such-cc")
    assert main(["doctor"]) == 0
    assert "CC is set to it, and it is not there" in _said(capsys)["no-such-cc"]


def test_one_compiler_with_three_names_is_tried_once(nothing_else_here: Path) -> None:
    gcc = plant(nothing_else_here / "gcc", "good")
    (nothing_else_here / "cc").symlink_to(gcc)
    assert len([tool for tool in doctor.tools() if tool.target == "c"]) == 1


def test_nvcc_is_named_and_not_checked(nothing_else_here: Path, capsys) -> None:
    plant(nothing_else_here / "nvcc", "good")
    assert main(["doctor"]) == 0
    assert "not checked: loopty has no check for it yet" in capsys.readouterr().out


def test_the_json_has_every_number(nothing_else_here: Path, capsys) -> None:
    plant(nothing_else_here / "gcc", "hopeless")
    assert main(["doctor", "--json"]) == 1
    record = json.loads(capsys.readouterr().out)
    assert record["ok"] is False
    (tool, *_) = record["tools"]
    assert (tool["target"], tool["verdict"]) == ("c", "wrong")
    (check,) = tool["checks"]
    assert check["issue"].endswith("/777")
    assert check["numbers"] != check["expected"]
    assert check["with_workaround"] == "wrong"


def test_it_tries_again_and_a_build_uses_what_it_found(nothing_else_here: Path) -> None:
    from loopty.backends.toolchain import compiler_workarounds
    from planted_compiler import FLAG, commands_of

    gcc = plant(nothing_else_here / "gcc", "faulty")
    main(["doctor"])
    tried = len(commands_of(gcc))
    main(["doctor"])
    assert len(commands_of(gcc)) == 2 * tried
    known_faults._FOUND.clear()
    assert compiler_workarounds(str(gcc)) == (FLAG,)
    assert len(commands_of(gcc)) == 2 * tried


def test_a_module_that_was_only_read(monkeypatch, capsys) -> None:
    from loopty.backends import wasm

    here = wasm.WasmToolchain("clang+wasm-ld", "/not/here/clang", "wasm-ld")
    wasm_fault = next(fault for fault in KNOWN_FAULTS if fault.target == "wasm")
    found = (known_faults.Finding(wasm_fault, Outcome("right"), ()),)
    monkeypatch.setattr(wasm, "detect_wasm_toolchain", lambda: here)
    monkeypatch.setattr(wasm, "detect_wasm_runtime", lambda: None)
    monkeypatch.setattr(wasm, "examine_wasm_toolchain", lambda *_, **__: ("", found))
    assert main(["doctor"]) == 0
    said = _said(capsys)["clang for WebAssembly"]
    assert said == "good. Nothing here runs a module, so loopty read it."


# }}}


# {{{ OpenCL


def test_pocl_with_and_without_a_workaround(monkeypatch, capsys) -> None:
    pytest.importorskip("pyopencl", reason="without it OpenCL is not looked for")
    _a_device(monkeypatch, POCL_72)
    assert main(["doctor"]) == 0
    said = _said(capsys)["PoCL 7.0, CPU"]
    assert said == (
        "good, with a workaround that loopty uses (stores that run twice, #764)"
    )
    _a_device(monkeypatch, POCL_70)
    assert main(["doctor"]) == 1
    said = _said(capsys)["PoCL 7.0, CPU"]
    assert said.startswith(
        "wrong numbers in 1 of 2 checks (a loop under a condition, #764). "
        "Use target='c', another OpenCL device, or PoCL 7.2: "
    )


def test_pocl_on_a_gpu_gets_the_same_checks_and_workaround(monkeypatch, capsys) -> None:
    pytest.importorskip("pyopencl", reason="without it OpenCL is not looked for")
    from dataclasses import replace

    gpu = replace(POCL, index=1, name="a GPU", is_cpu=False)
    _a_device(monkeypatch, POCL_72, gpu)
    assert main(["doctor"]) == 0
    assert _said(capsys)["PoCL 7.0, a GPU"] == (
        "good, with a workaround that loopty uses (stores that run twice, #764)"
    )
    assert [finding.fault for finding in examine_opencl_device(gpu)] == [
        TWICE, HELD_LOOP
    ]
    other = replace(gpu, runtime="Another OpenCL")
    assert examine_opencl_device(other) == ()


def test_a_device_without_doubles_is_not_checked(monkeypatch, capsys) -> None:
    pytest.importorskip("pyopencl", reason="without it OpenCL is not looked for")
    from dataclasses import replace

    _a_device(monkeypatch, {}, replace(POCL, has_doubles=False))
    assert main(["doctor"]) == 0
    assert "no double precision" in _said(capsys)["PoCL 7.0, CPU"]


@pytest.mark.parametrize(
    ("state", "says"), [("timed out", "does not answer"), ("crashed", "crashes")]
)
def test_a_driver_that_does_not_answer(state, says, monkeypatch, capsys) -> None:
    monkeypatch.setattr(known_faults, "opencl_devices", lambda: ([], state))
    pytest.importorskip("pyopencl")
    assert main(["doctor"]) == 0
    assert f"a driver {says}" in _said(capsys)["OpenCL"]


def _asked(monkeypatch, body: str, tmp_path: Path) -> None:
    program = tmp_path / "check.py"
    start = "import json, os, sys, time\njobs = json.loads(sys.argv[4])\n"
    program.write_text(start + body)
    monkeypatch.setattr(known_faults, "_OPENCL_CHECK", program)


def test_the_checks_go_on_after_one_that_crashes(monkeypatch, tmp_path: Path) -> None:
    body = (
        "for job in jobs:\n"
        "    if not job[1]: os.abort()\n"
        "    print('a driver talks', flush=True)\n"
        "    print('loopty []', flush=True)\n"
    )
    _asked(monkeypatch, body, tmp_path)
    found = examine_opencl_device(POCL)
    assert [finding.outcome.state for finding in found] == ["crashed", "crashed"]
    assert found[0].avoided is not None


def test_a_device_that_hangs_is_said_once(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(known_faults, "DEVICE_LIMIT", 1.0)
    starts = tmp_path / "starts"
    body = f"open({str(starts)!r}, 'a').write('x')\ntime.sleep(60)"
    _asked(monkeypatch, body, tmp_path)
    with pytest.warns(UncheckedCompiler, match="did not finish") as said:
        examine_opencl_device(POCL)
    texts = [str(entry.message) for entry in said]
    assert starts.read_text() == "x"
    assert "loopty builds with -cl-opt-disable" in texts[0]
    assert "If it has the fault, it can run an update twice" in texts[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        examine_opencl_device(POCL)


def test_the_programs_are_right_on_every_device_here(monkeypatch) -> None:
    """Every device gives the right numbers, or one that its issue names is wrong."""
    pytest.importorskip("pyopencl")
    monkeypatch.undo()
    devices, state = known_faults.opencl_devices()
    if state != "done" or not devices:
        pytest.skip("no OpenCL device here")
    for device in filter(lambda device: device.has_doubles, devices):
        for finding in examine_opencl_device(device, again=True):
            right = finding.outcome.state == "right"
            assert right or device.kind in finding.fault.kinds, (device, finding)


# }}}


# {{{ builds for a device

_LOOP = """{
  for (int i = 0; i < n; ++i)
  {
    BODY
  }
}
"""
_HELD = "if (i > 0)\n      for (int j = 0; j < n; ++j)\n        y[i] = 1;"


@pytest.mark.parametrize(
    ("body", "answer"),
    [
        (_HELD, False),
        (f"{_HELD}\n    y[i] = y[i] + 2;", True),
        (f"y[i] = y[i] + 2;\n    {_HELD}", True),
        (f"x[i] = y[i];\n    {_HELD}", True),
        # twice is as good as once
        (f"{_HELD}\n    y[i] = 2;", False),
        # the condition that loopy puts around a loop
        (f"{_HELD}\n    y[i] = y[i] + 2;".replace("i > 0", "as_int(n) >= 0"), False),
        ("y[i] = y[i] + 2;\n    if (i > 0)\n      y[i] = 1;", False),
        ("y[i] = y[i] + 2;\n    for (int j = 0; j < n; ++j)\n      y[i] = 1;", False),
        (
            "y[i] = y[i] + 2;\n    if (n > 0)\n      y[i] = 1;\n    else\n"
            "      for (int j = 0; j < i; ++j)\n        y[i] = 1;",
            True,
        ),
    ],
)
def test_the_code_that_the_second_fault_needs(body: str, answer: bool) -> None:
    signature = "__kernel void f(int const n, __global double *x)\n"
    assert HELD_LOOP.can_hit(signature + _LOOP.replace("BODY", body)) is answer


def test_a_group_of_open_size_can_hit_the_first_fault() -> None:
    fixed = "__kernel void __attribute__ ((reqd_work_group_size(8, 1, 1))) f(int n)\n"
    body = "{\n  y[lid(0)] = 1;\n}"
    assert not TWICE.can_hit(fixed + body)
    assert TWICE.can_hit("__kernel void f(int n)\n" + body)
    assert TWICE.can_hit(fixed + "{\n  if (n > 0)\n    y[lid(0)] = 1;\n}")


def test_the_programs_have_what_their_fault_needs() -> None:
    assert TWICE.can_hit(TWICE.code)
    assert HELD_LOOP.can_hit(HELD_LOOP.code)


@kernel
def plain(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = 2 * x[i]


@kernel
def guarded(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        if x[i] > 0:
            y[i] = 2 * x[i]


@kernel
def loop_under_guard(a: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = 2 * y[i]
        if i > 0:
            for j in Fin[m]:
                y[i] += a[i, j]


@kernel
def nest(a: Arr[Fin[n], Fin[m], Real], b: Arr[Fin[n], Fin[m], Real]):
    """loopy puts a condition on ``m`` between the loops, and nothing beside it."""
    for i in Fin[n]:
        for j in Fin[m]:
            b[i, j] = 2 * a[i, j]


def _options(states, function, monkeypatch) -> list[str]:
    from loopty.backends import executor
    from loopty.backends.wasm import _resolve_stage_for_target

    _a_device(monkeypatch, states)
    found = examine_opencl_device(POCL, again=True)
    monkeypatch.setattr(executor, "_device_faults", lambda device: (POCL.title, found))
    schedule = Schedule(function, target="opencl")
    _, lowered, lowering = _resolve_stage_for_target(schedule, "opencl")
    built = executor.for_device(lowered, lowering, SimpleNamespace())
    return list(built.default_entrypoint.options.build_options)


def test_only_a_kernel_with_a_condition_gets_the_flag(monkeypatch) -> None:
    assert _options(POCL_72, plain, monkeypatch) == []
    assert _options(POCL_72, guarded, monkeypatch) == ["-cl-opt-disable"]
    assert _options({}, guarded, monkeypatch) == []


def test_only_a_loop_under_a_condition_is_refused(monkeypatch) -> None:
    assert _options(POCL_70, plain, monkeypatch) == []
    assert _options(POCL_70, guarded, monkeypatch) == ["-cl-opt-disable"]
    assert _options(POCL_70, nest, monkeypatch) == ["-cl-opt-disable"]
    assert _options(POCL_72, loop_under_guard, monkeypatch) == ["-cl-opt-disable"]
    with pytest.raises(FaultyCompilerError) as refusal:
        _options(POCL_70, loop_under_guard, monkeypatch)
    assert str(refusal.value) == (
        "PoCL 7.0, CPU can run an update twice in a loop that also has a condition "
        "with another loop in it, and no flag avoids it. "
        "loop_under_guard is such a kernel, so loopty does not build it there. "
        "Use target='c', another OpenCL device, or PoCL 7.2: pip install "
        "'pyopencl[pocl]'. The fault: https://github.com/xywei/loopty/issues/764"
    )


# }}}
