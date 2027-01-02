"""The verdict of a build: what it lists, that it repeats, and what makes it weaker."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, Dim, Fin, Int, Real, Schedule, dims, kernel, reduce_sum, waive
from loopty.backends.verdict import (
    SUFFIX,
    Verdict,
    VerdictError,
    VerdictWeaker,
    compare,
    read,
    require_no_weaker,
    verdict_of,
)
from loopty.backends.verdict.gather import VerdictNotWritten
from loopty.backends.wasm import compile_wasm, detect_wasm_toolchain
from loopty.cli import main
from loopty.ir.size_conditions import require
from loopty.math import exp
from loopty.pipeline.arena import Pipeline, Stage

n, m = dims("n m")
N = Dim("N")
HAS_WASM = detect_wasm_toolchain() is not None
needs_wasm = pytest.mark.skipif(not HAS_WASM, reason="needs a wasm32 toolchain")


@kernel
def twofold(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 2 * x[i]


@kernel
def gather(idx: Arr[Fin[n], Fin[m]], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    require(n >= 1)
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel(non_polyhedral=True)
def open_gather(
    idx: Arr[Fin[n], Int], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]
):
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel
def exps(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = exp(x[i])


@kernel
def scale(x: Arr[N, np.float32], alpha: np.float32, out: Arr[N, np.float32]):
    for i in out.dom:
        out[i] = x[i] * alpha


@kernel
def total(x: Arr[N, np.float32], out: Arr[Fin[1], np.float32]):
    for i in out.dom:
        out[i] = reduce_sum(x[j] for j in x.dom)


def _pipeline() -> Pipeline:
    return Pipeline(
        "twice",
        [
            Stage(scale, {"x": "inp", "alpha": "gain", "out": "mid"}),
            Stage(scale, {"x": "mid", "alpha": "gain", "out": "res"}),
        ],
        inputs=["inp", "gain"],
        outputs=["res"],
        size_hints={"N": 8},
    )


def _kernel(verdict: Verdict, name: str | None = None) -> dict:
    found = [k for k in verdict.kernels if name is None or k["name"] == name]
    return found[0]


def _by_id(entries: list) -> dict:
    return {each["id"]: each for each in entries}


def _weaker(old: Verdict, new: Verdict, **options) -> list[str]:
    return [str(each) for each in compare(old, new, **options) if each.weaker]


# {{{ what it lists


def test_it_lists_what_the_kernel_requires_and_the_schedule_assumes() -> None:
    sched = Schedule(gather, target="c").assume(gather.m >= 4)
    found = _by_id(_kernel(verdict_of(sched))["assumes"])
    assert found["assume:n >= 1"]["text"] == "n >= 1, which the kernel requires"
    assert found["assume:m >= 4"]["text"] == "m >= 4, which the schedule assumes"
    assert found["assume:m >= 4"]["isl"] == "m >= 4"
    assert "idx" in found["values:idx"]["text"]
    assert "arguments" in found
    # A schedule is text. Nobody runs it, so nobody checks.
    assert {each["checked_by"] for each in found.values()} == {"nobody"}


def test_it_says_who_checks_a_condition_when_the_code_runs() -> None:
    sched = Schedule(gather, target="c").assume(gather.m >= 4)
    found = _by_id(_kernel(verdict_of(sched.compile()))["assumes"])
    assert {each["checked_by"] for each in found.values()} == {"every call"}
    built = sched.compile_c()
    once = _by_id(_kernel(verdict_of(built))["assumes"])
    assert once["values:idx"]["checked_by"] == "first call with each array"
    assert once["assume:m >= 4"]["checked_by"] == "every call"
    trusting = sched.compile_c(check_contract=False)
    assert (
        _by_id(_kernel(verdict_of(trusting))["assumes"])["values:idx"]["checked_by"]
        == "nobody"
    )


def _every_way(folder: Path):
    """Each build of ``gather`` whose calls are checked, and its index type."""
    from loopty.backends.aot import build_library

    sched = Schedule(gather, target="c").assume(gather.m >= 4)
    for built in (
        sched.compile(),
        sched.compile(backend="lir"),
        sched.compiled(),
        sched.compile_c(),
    ):
        yield built, verdict_of(built), np.int64
    art = build_library([sched], folder, name="lib")
    yield art.load().gather, art.verdict, np.int32


def test_what_it_says_is_checked_is_checked(tmp_path) -> None:
    for fast, told, index in _every_way(tmp_path):
        found = _by_id(_kernel(told)["assumes"])
        unchecked = {i for i, each in found.items() if each["checked_by"] == "nobody"}
        assert not unchecked
        x, y = np.arange(5.0), np.zeros(2)
        fast(np.array([1, 4], dtype=index), x, y)
        assert y.tolist() == [1.0, 4.0]
        broken = {
            "the values of idx": ([1, 9], x, np.zeros(2)),
            "m >= 4": ([1, 2], x[:3].copy(), np.zeros(2)),
            "n >= 1": ([], x, np.zeros(0)),
            "the shapes": ([1, 2], x, np.zeros(3)),
            "the overlap": ([1, 2], x, x[1:3]),
        }
        for what, (idx, given, out) in broken.items():
            with pytest.raises(Exception):  # noqa: B017, PT011 - each has its own
                fast(np.array(idx, dtype=index), given, out)
                pytest.fail(f"{fast!r} did not check {what}")


def test_a_build_without_its_contract_says_what_nobody_checks() -> None:
    fast = Schedule(gather, target="c").compile_c(check_contract=False)
    who = {i: each["checked_by"] for i, each in
           _by_id(_kernel(verdict_of(fast))["assumes"]).items()}
    assert who["overlap"] == who["values:idx"] == "nobody"
    assert who["arguments"] == who["assume:n >= 1"] == "every call"
    idx, x = np.array([1, 4]), np.arange(5.0)
    fast(idx, x, x[1:3])  # the overlap passes
    with pytest.raises(ValueError):
        fast(idx, x, np.zeros(3))
    with pytest.raises(ValueError):
        fast(idx[:0], x, np.zeros(0))


@needs_wasm
def test_what_wasm_says_is_checked_is_checked() -> None:
    from loopty.backends.wasm import detect_wasm_runtime

    if detect_wasm_runtime() is None:
        pytest.skip("needs a WebAssembly runtime")
    module = compile_wasm(Schedule(gather, target="wasm"))
    idx, x = np.array([1, 4], dtype=np.int32), np.arange(5.0)
    out = module.run("gather", idx=idx, x=x, y=np.zeros(2))
    assert out["y"].tolist() == [1.0, 4.0]
    for idx_, y in (
        (idx[:0], np.zeros(0)), (idx, np.zeros(3)), (idx + 1, np.zeros(2)),
        (idx, x[1:3]),
    ):
        with pytest.raises(ValueError):
            module.run("gather", idx=idx_, x=x, y=y)


def test_an_undecided_access_is_listed_and_so_is_its_waiver() -> None:
    plain = _kernel(verdict_of(Schedule(open_gather, target="c").compile()))
    (entry,) = plain["not_proved"]
    assert entry["outcome"] == "undecided"
    assert entry["needed"] is True
    assert entry["checked_by"] == "every call"
    assert "accepted" not in entry
    with waive(entry["id"], reason="the caller sorts idx"):
        built = Schedule(open_gather, target="c").compile()
    # The waiver was in force at the build, and not when the verdict is asked for.
    (entry,) = _kernel(verdict_of(built))["not_proved"]
    assert entry["accepted"] == "the caller sorts idx"


def test_it_lists_the_ranges_that_a_tolerance_takes_as_given() -> None:
    def twice(**claim):
        @kernel(**claim)
        def double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
            for i in y.dom:
                y[i] = 2 * x[i] + 0.1

        return double

    small = twice(within=1e-6, bounds={"x": (-1, 1)})
    for built in (small, Schedule(small, target="c").compile_c()):
        found = _kernel(verdict_of(built))
        given = _by_id(found["assumes"])
        assert given["range:x"]["condition"] == "-1.0 <= x <= 1.0"
        assert given["range:x"]["checked_by"] == "nobody"
        assert given["rounding"]["checked_by"] == "nobody"
        assert _by_id(found["facts"])[f"within:{small.qualname}"]["tier"] == "decided"
    wide = twice(within=1e-6, bounds={"x": (-2, 2)})
    assert any("2.0 <= x" in each
               for each in _weaker(verdict_of(small), verdict_of(wide)))

    tight = twice(within=1e-30, bounds={"x": (-1, 1)})
    with waive(f"within:{tight.qualname}", reason="only a sketch"):
        rough = Schedule(tight, target="c").compile_c()
    entry = _by_id(_kernel(verdict_of(rough))["not_proved"])[f"within:{tight.qualname}"]
    assert entry["needed"] is True
    assert entry["accepted"] == "only a sketch"


def test_a_waiver_made_after_the_build_is_not_said_of_it() -> None:
    built = Schedule(open_gather, target="c").compile()
    (entry,) = _kernel(verdict_of(built))["not_proved"]
    with waive(entry["id"], reason="too late"):
        (entry,) = _kernel(verdict_of(built))["not_proved"]
    assert "accepted" not in entry


@pytest.mark.parametrize("name", ["cast", "min", "where"])
def test_a_library_function_cannot_hide_behind_an_operator(name, monkeypatch) -> None:
    from loopty.ir import library as libraries

    monkeypatch.setattr(libraries, "_REGISTRY", dict(libraries._REGISTRY))

    def size(v: float) -> float:
        return abs(v)

    size.__name__ = size.__qualname__ = name
    trusted = libraries.library(c="fabs", within=1e-12)(size)

    @kernel
    def sizes(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = trusted(x[i])

    (call,) = _kernel(verdict_of(sizes))["calls"]
    assert (call["name"], call["kind"]) == (name, "library function")


def test_a_flag_does_not_name_a_folder() -> None:
    from loopty.backends.verdict.kernels import plain_flag

    for flag, said in {
        "-I/home/me/inc": "-Iinc",
        "-L/home/me/lib": "-Llib",
        "-isystem/home/me/inc": "-isysteminc",
        "--sysroot=/home/me/root": "--sysroot=root",
        "-O3": "-O3",
        "-ffp-contract=off": "-ffp-contract=off",
    }.items():
        assert plain_flag(flag) == said


def test_a_cuda_kernel_names_the_flags_of_nvcc() -> None:
    from types import SimpleNamespace

    from loopty.backends.verdict.gather import _cuda

    flags = ("-std=c++17", "-use_fast_math")
    made = _cuda(SimpleNamespace(diagnostics=SimpleNamespace(compile_flags=flags)))
    assert made.compiler is not None
    assert made.compiler["flags"] == list(flags)


def test_it_lists_the_functions_that_are_trusted_as_they_are() -> None:
    found = verdict_of(Schedule(exps, target="c").compile())
    assert _kernel(found)["calls"] == [{"kind": "math function", "name": "exp"}]
    roles = {tool["role"] for tool in found.content["tools"]}
    assert "computes the math functions" in roles
    assert _kernel(verdict_of(twofold))["calls"] == []


def test_it_names_the_tools_their_versions_and_the_flags() -> None:
    from loopty import __version__

    found = verdict_of(Schedule(twofold, target="c").compile_c())
    tools = {tool["name"]: tool for tool in found.content["tools"]}
    assert {"loopty", "lanky", "islpy", "loopy", "pymbolic"} <= set(tools)
    assert tools["loopty"]["version"]
    assert __version__
    (compiler,) = (t for t in tools.values() if t["role"] == "compiles the code")
    assert "-std=c99" in compiler["flags"]
    assert compiler["version"]


def test_a_step_adds_its_facts_and_its_text() -> None:
    kernel_only = _kernel(verdict_of(twofold))
    split = _kernel(verdict_of(Schedule(twofold, target="c").split(twofold.i, 4)))
    assert split["steps"]
    assert split["kernel_sha256"] == kernel_only["kernel_sha256"] or split["steps"]
    added = {f["id"] for f in split["facts"]} - {f["id"] for f in kernel_only["facts"]}
    assert any(each.startswith("cast:twofold") for each in added)
    assert all(f["tier"] == "decided" for f in split["facts"] if f["id"] in added)


def test_what_a_verdict_cannot_be_made_of_is_refused() -> None:
    with pytest.raises(VerdictError, match="needs a kernel"):
        verdict_of(3)


# }}}


# {{{ it repeats


_IN_ANOTHER_PROCESS = """
import sys
sys.path.insert(0, {folder!r})
import it
from loopty import Schedule
from loopty.backends.verdict import verdict_of
print(verdict_of(Schedule(it.gather, target="c").assume(it.gather.m >= 4)).digest)
"""

_SOURCE = '''
from loopty import Arr, Fin, Real, dims, kernel
n, m = dims("n m")
@kernel
def gather(idx: Arr[Fin[n], Fin[m]], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[idx[i]]
'''


def _digest_of_source(folder: Path, source: str, seed: str) -> str:
    folder.mkdir()
    (folder / "it.py").write_text(source, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-c", _IN_ANOTHER_PROCESS.format(folder=str(folder))],
        capture_output=True, text=True, check=False, timeout=300,
        env={**os.environ, "PYTHONHASHSEED": seed},
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_the_digest_is_that_of_the_build_and_not_of_the_process(tmp_path) -> None:
    first = _digest_of_source(tmp_path / "a", _SOURCE, "1")
    # Another folder, another order of sets, and ten lines further down.
    assert _digest_of_source(tmp_path / "b", "\n" * 10 + _SOURCE, "2") == first
    other = _SOURCE.replace("x[idx[i]]", "x[idx[i]] + 1")
    assert _digest_of_source(tmp_path / "c", other, "1") != first


def test_the_values_of_a_table_are_part_of_the_kernel() -> None:
    from loopty import table

    def made(values):
        weights = table(np.array(values))

        @kernel
        def weigh(x: Arr[Fin[2], Real], y: Arr[Fin[2], Real]):
            for i in y.dom:
                y[i] = weights[i] * x[i]

        return _kernel(verdict_of(weigh))["kernel_sha256"]

    assert made([1.0, 2.0]) is not None
    assert made([1.0, 2.0]) == made([1.0, 2.0]) != made([1.0, 3.0])


def test_the_file_has_no_folder_and_reads_back(tmp_path) -> None:
    found = verdict_of(Schedule(gather, target="c").compile_c())
    path = found.save(tmp_path)
    assert path.name == f"gather{SUFFIX}"
    text = path.read_text()
    assert str(Path(__file__).parent) not in text
    assert str(Path.home()) not in text
    assert read(path) == found
    assert path.read_bytes() == found.save(tmp_path).read_bytes()


def test_a_file_that_was_edited_is_refused(tmp_path) -> None:
    path = verdict_of(gather).save(tmp_path)
    whole = json.loads(path.read_text())
    whole["verdict"]["kernels"][0]["assumes"] = []
    path.write_text(json.dumps(whole))
    with pytest.raises(VerdictError, match="changed after it was written"):
        read(path)
    for key in ("assumes", "steps"):
        cut = json.loads(json.dumps(whole))
        del cut["verdict"]["kernels"][0][key]
        path.write_text(json.dumps(cut))
        with pytest.raises(VerdictError, match="not a whole verdict"):
            read(path)
    whole["verdict"] = []
    path.write_text(json.dumps(whole))
    with pytest.raises(VerdictError, match="not a whole verdict"):
        read(path)
    path.write_text("{}")
    with pytest.raises(VerdictError, match="not a verdict file"):
        read(path)


# }}}


# {{{ every way to build


@pytest.mark.parametrize("how", ["compiled", "compile", "compile_c", "lir"])
def test_every_build_for_this_process_has_one(how: str) -> None:
    sched = Schedule(twofold, target="c")
    built = {
        "compiled": sched.compiled,
        "compile": sched.compile,
        "compile_c": sched.compile_c,
        "lir": lambda: sched.compile(backend="lir"),
    }[how]()
    found = verdict_of(built)
    assert found.name == "twofold"
    assert found.target == "c"
    assert _kernel(found)["not_proved"] == []
    assert {fact["tier"] for fact in _kernel(found)["facts"]} <= {"decided", "proved"}


def test_a_view_that_checks_once_keeps_its_verdict() -> None:
    for built in (
        Schedule(gather, target="c").compile(),
        Schedule(gather, target="c").compiled(),
        Schedule(gather, target="c").compile(backend="lir"),
        Schedule(gather, target="c").compile_c(checking_once=False),
    ):
        assert (
            _by_id(_kernel(verdict_of(built))["assumes"])["values:idx"]["checked_by"]
            == "every call"
        )
        once = verdict_of(built.checking_once("idx"))
        assert (
            _by_id(_kernel(once)["assumes"])["values:idx"]["checked_by"]
            == "first call with each array"
        )


def test_a_kernel_that_an_earlier_process_built_has_one(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
    first = verdict_of(gather.compile_c())
    again = verdict_of(gather.compile_c())
    assert _kernel(again)["facts"] == _kernel(first)["facts"]
    assert not _weaker(first, again)


def test_a_library_writes_it_beside_its_files(tmp_path) -> None:
    from loopty.backends.aot import build_library

    art = build_library([Schedule(gather, target="c")], tmp_path, name="both")
    assert art.verdict_path == tmp_path / f"both{SUFFIX}"
    found = read(art.verdict_path)
    assert found == art.verdict == verdict_of(art)
    who = {i: each["checked_by"] for i, each in
           _by_id(_kernel(found)["assumes"]).items()}
    assert set(who.values()) == {"calls through loopty"}
    assert found.outputs == art.manifest.artifacts
    plain = build_library([gather], tmp_path, name="both", verdict=False)
    assert plain.verdict is None
    assert not art.verdict_path.exists()
    with pytest.raises(VerdictError, match="verdict=False"):
        verdict_of(plain)


def test_a_library_lists_the_c_it_was_given(tmp_path) -> None:
    from loopty.backends.aot import (
        AOTExternalCFunc,
        AOTExternalCModule,
        AOTKernelSpec,
        build_library,
    )

    helper = AOTExternalCModule(
        name="helpers",
        c_source="int64_t twice(int64_t a) { return 2 * a; }\n",
        functions=[AOTExternalCFunc("twice", ("a",), ("int64",), "int64")],
    )
    clean = build_library([twofold], tmp_path / "a", name="lib").verdict
    mixed = build_library(
        [twofold], tmp_path / "b", name="lib", external_modules=helper
    ).verdict
    assert any("foreign function, twice" in each for each in _weaker(clean, mixed))
    given = """
void twofold(const double *__restrict__ x, double *__restrict__ y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) y[i] = 2.0 * x[i];
}
"""
    spec = AOTKernelSpec(source=twofold, c_source_override=given, verify_readback=False)
    by_hand = build_library([spec], tmp_path / "c", name="lib").verdict
    found = _weaker(clean, by_hand)
    assert any("one more given C function, twofold" in each for each in found)
    assert any("not proved: the C that was given" in each for each in found)


def test_a_program_writes_it_and_nobody_checks(tmp_path) -> None:
    from loopty.backends.aot import build_binary

    art = build_binary(
        [gather], "int main(void) { return 0; }\n", tmp_path / "prog", name="prog"
    )
    found = read(tmp_path / f"prog{SUFFIX}")
    assert found == art.verdict
    assert {each["checked_by"] for each in _kernel(found)["assumes"]} == {"nobody"}
    other = build_binary(
        [gather], "int main(void) { return 0 * 1; }\n", tmp_path / "prog", name="prog"
    ).verdict
    assert ["main is another given C program" in each
            for each in _weaker(found, other)] == [True]


def test_a_build_does_not_fail_for_its_verdict(tmp_path, monkeypatch) -> None:
    from loopty.backends.aot import build_library
    from loopty.backends.verdict import gather as gathering

    build_library([twofold], tmp_path, name="lib")

    def broken(*args: object, **rest: object) -> Verdict:
        raise RuntimeError("no")

    monkeypatch.setattr(gathering, "_of_sources", broken)
    with pytest.warns(VerdictNotWritten, match="lib was built"):
        art = build_library([twofold], tmp_path, name="lib")
    assert art.verdict is None
    # The one of the build before is not left to speak for this one.
    assert not (tmp_path / f"lib{SUFFIX}").exists()


@needs_wasm
def test_wasm_writes_it_and_says_what_it_does_not_check(tmp_path) -> None:
    module = compile_wasm(Schedule(gather, target="wasm").assume(gather.m >= 4))
    saved = module.save(tmp_path)
    found = read(saved["verdict"])
    assert found == Verdict(
        verdict_of(module).content, verdict_of(module).places, found.outputs
    )
    who = {i: each["checked_by"] for i, each in
           _by_id(_kernel(found)["assumes"]).items()}
    assert who["assume:n >= 1"] == "calls through loopty"
    assert who["assume:m >= 4"] == who["values:idx"] == "calls through loopty"
    trusting = compile_wasm(
        Schedule(gather, target="wasm").assume(gather.m >= 4), check_contract=False
    )
    who = {i: each["checked_by"] for i, each in
           _by_id(_kernel(verdict_of(trusting))["assumes"]).items()}
    assert who["assume:m >= 4"] == who["values:idx"] == "nobody"
    assert "verdict" not in module.save(tmp_path, verdict=False)


@needs_wasm
def test_a_wasm_library_writes_it(tmp_path) -> None:
    from loopty.backends.aot import build_library

    art = build_library([twofold], tmp_path, name="lib", target="wasm")
    assert read(art.verdict_path).target == "wasm"


def test_a_pipeline_has_its_stages_and_what_is_between_them(tmp_path) -> None:
    pipe = _pipeline()
    found = verdict_of(pipe.compile_c())
    names = [each["name"] for each in found.kernels]
    # The two stages run one kernel, which is listed once.
    assert names == ["scale", "twice (between its stages)"]
    assert found.kernels[1]["not_proved"][0]["id"] == "pipeline:memory"
    assert _compiler(dict(found.content))["version"]
    who = _by_id(found.kernels[0]["assumes"])
    assert who["arguments"]["checked_by"] == "every call"
    assert who["overlap"]["checked_by"] == "every call"
    trusting = verdict_of(pipe.compile_c(check_contract=False))
    who = _by_id(trusting.kernels[0]["assumes"])
    assert who["overlap"]["checked_by"] == "nobody"
    with pytest.raises((ValueError, TypeError)):
        pipe.compile_c().run(
            inp=np.zeros(8, np.float32), gain=np.float32(2),
            res=np.zeros(5, np.float32),
        )

    driver = pipe.emit_cuda_driver(arch="sm_80")
    path = driver.save(tmp_path)
    beside = read(path.with_name(f"{path.stem}{SUFFIX}"))
    assert beside.target == "cuda"
    assert beside.outputs[path.name]
    assert beside.content == verdict_of(driver).content


@needs_wasm
def test_a_wasm_pipeline_writes_it(tmp_path) -> None:
    module = _pipeline().compile_wasm(shape_hints={"N": 8})
    saved = module.save(tmp_path)
    found = read(saved["verdict"])
    assert found.name == "run_pipeline"
    assert saved["layout"].name in found.outputs


# }}}


# {{{ weaker or not


@pytest.fixture(scope="module")
def base() -> Verdict:
    sched = Schedule(gather, target="c").assume(gather.m >= 4)
    return verdict_of(sched.compile_c(opt_level=2))


def _changed(verdict: Verdict, change) -> Verdict:
    content = copy.deepcopy(dict(verdict.content))
    change(content)
    return Verdict(content)


def _compiler(content: dict) -> dict:
    return next(t for t in content["tools"] if t["role"] == "compiles the code")


def _drop_tier(content: dict) -> None:
    content["kernels"][0]["facts"][0]["tier"] = "tested"


def _lose_fact(content: dict) -> None:
    content["kernels"][0]["facts"].pop(0)


def _say_less(content: dict) -> None:
    content["kernels"][0]["facts"][0]["text"] = "n is a number"


def _rest_on_more(content: dict) -> None:
    content["kernels"][0]["facts"][0]["under"].append("something else")


def _check_less(content: dict) -> None:
    content["kernels"][0]["assumes"][0]["checked_by"] = "nobody"


def _new_open(content: dict) -> None:
    content["kernels"][0]["not_proved"].append({
        "id": "x", "text": "x is fine", "outcome": "undecided", "why": "",
        "needed": True,
    })


_WEAKENINGS = {
    "evidence": (_drop_tier, "tested, and was decided"),
    "fact gone": (_lose_fact, "this fact is gone"),
    "fact says less": (_say_less, "says 'n is a number'"),
    "rests on more": (_rest_on_more, "now rests on something else"),
    "checked less": (_check_less, "is checked by nobody"),
    "new open": (_new_open, "this is not proved: x is fine"),
    "template": (
        lambda c: c["kernels"][0]["templates"].append({"name": "asm"}),
        "one more template, asm",
    ),
    "library": (
        lambda c: c["kernels"][0]["calls"].append(
            {"name": "f", "kind": "foreign function"}
        ),
        "one more foreign function, f",
    ),
    "axiom": (lambda c: c["lean_axioms"].append("mine"), "one more axiom, mine"),
    "tool": (
        lambda c: c["tools"].append({"role": "guesses", "name": "oracle"}),
        "one more tool, oracle",
    ),
    "fast math": (
        lambda c: _compiler(c)["flags"].append("-ffast-math"),
        "is given -ffast-math",
    ),
    "another standard": (
        lambda c: _compiler(c)["flags"].append("-std=gnu99"),
        "is given -std=gnu99",
    ),
    "oracle that guesses": (
        lambda c: c["kernels"][0]["facts"].append({
            "id": "x", "text": "x is 1", "tier": "decided (heuristic)",
            "by": "sympy", "under": [],
        }),
        "only sympy, which may be wrong, decides that x is 1",
    ),
    "kernel gone": (lambda c: c["kernels"].clear(), "the kernel is gone"),
    "target": (lambda c: c.update(target="wasm"), "it is for wasm"),
}


@pytest.mark.parametrize("name", sorted(_WEAKENINGS))
def test_each_way_to_be_weaker_fails(base: Verdict, name: str) -> None:
    change, said = _WEAKENINGS[name]
    new = _changed(base, change)
    found = _weaker(base, new)
    assert any(said in each for each in found), found
    with pytest.raises(VerdictWeaker, match="is weaker"):
        require_no_weaker(base, new)


@pytest.mark.parametrize(
    "name",
    sorted(set(_WEAKENINGS) - {
        "fact says less", "target", "kernel gone", "oracle that guesses",
    }),
)
def test_the_other_way_round_passes(base: Verdict, name: str) -> None:
    change, _said = _WEAKENINGS[name]
    stronger = base
    old = _changed(base, change)
    assert _weaker(old, stronger) == []


def test_equal_passes_and_so_do_a_new_version_and_a_new_processor(
    base: Verdict,
) -> None:
    assert compare(base, base) == ()

    def other_tools(content: dict) -> None:
        _compiler(content)["version"] = "99"
        _compiler(content)["flags"].append("-mtune=other")

    new = _changed(base, other_tools)
    assert _weaker(base, new) == []
    assert len(compare(base, new)) == 2
    assert len(_weaker(base, new, same_tools=True)) == 2


def test_it_says_where_another_kernel_passes(base: Verdict) -> None:
    def times(factor: float) -> Verdict:
        @kernel
        def scaled(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
            for i in y.dom:
                y[i] = factor * x[i]

        return verdict_of(scaled)

    (note,) = compare(times(2.0), times(3.0))
    assert not note.weaker
    assert note.text == "the kernel is another one"

    def nameless(content: dict) -> None:
        content["kernels"][0]["kernel_sha256"] = None

    (note,) = compare(_changed(base, nameless), _changed(base, nameless))
    assert "nobody can tell" in note.text


def test_the_last_of_two_flags_that_disagree_counts(base: Verdict) -> None:
    def both(content: dict) -> None:
        _compiler(content)["flags"] += ["-ffast-math", "-fno-fast-math"]

    def turned(content: dict) -> None:
        _compiler(content)["flags"] += ["-fno-fast-math", "-g", "-ffast-math"]

    found = _weaker(_changed(base, both), _changed(base, turned))
    assert any("another order" in each for each in found)


def test_a_driver_can_still_be_pickled() -> None:
    import pickle

    driver = _pipeline().emit_cuda_driver(arch="sm_80")
    again = pickle.loads(pickle.dumps(driver))
    assert again.cuda_source == driver.cuda_source
    with pytest.raises(VerdictError, match="does not know the schedule"):
        verdict_of(again)


def test_real_schedules_that_assume_more_fail() -> None:
    plain = Schedule(gather, target="c")
    assert any(
        "m >= 4" in each
        for each in _weaker(verdict_of(plain), verdict_of(plain.assume(gather.m >= 4)))
    )
    assert _weaker(verdict_of(plain.assume(gather.m >= 4)), verdict_of(plain)) == []
    # Another schedule of the same kernel proves the same of the kernel.
    split = verdict_of(plain.split(gather.i, 4))
    assert _weaker(verdict_of(plain), split) == []
    assert _weaker(split, verdict_of(plain)) == []


# }}}


def test_the_page_runs() -> None:
    page = Path(__file__).parents[1] / "docs" / "verdict.md"
    blocks = page.read_text(encoding="utf-8").split("```python\n")[1:]
    names: dict = {}
    for block in blocks:
        exec(block.split("```")[0], names)
    shown = str(names["verdict_of"](names["fast"]))
    told = page.read_text(encoding="utf-8").split("```text\n")[1].split("```")[0]
    assert told in shown


# {{{ the command


def test_the_command_prints_the_assumptions_first(tmp_path, capsys) -> None:
    verdict_of(Schedule(gather, target="c").compile_c()).save(tmp_path)
    for name in ("gather", f"gather{SUFFIX}", ""):
        assert main(["verdict", str(tmp_path / name)]) == 0
        text = capsys.readouterr().out
        places = [
            text.index(each)
            for each in (
                "Takes as given", "Not proved", "Trusted as it is", "Decided or",
            )
        ]
        assert places == sorted(places)
        assert "n >= 1, which the kernel requires" in text


def test_the_command_compares_files_and_folders(tmp_path, capsys) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    plain = Schedule(gather, target="c")
    verdict_of(plain).save(old)
    verdict_of(plain).save(new)
    assert main(["verdict", str(new), "--against", str(old)]) == 0
    assert "gather: the same" in capsys.readouterr().out
    verdict_of(plain.assume(gather.m >= 4)).save(new)
    assert main(["verdict", str(new), "--against", str(old)]) == 1
    assert "it assumes one more condition: m >= 4" in capsys.readouterr().out
    # A kernel that nobody committed a verdict for does not pass in silence.
    verdict_of(plain).save(new)
    verdict_of(twofold).save(new)
    assert main(["verdict", str(new), "--against", str(old)]) == 1
    assert "twofold: nothing to compare it with" in capsys.readouterr().out
    assert main(["verdict", str(tmp_path / "no"), "--against", str(old)]) == 2
    assert "there is no" in capsys.readouterr().err


def test_the_command_refuses_a_verdict_of_another_build(tmp_path, capsys) -> None:
    from loopty.backends.aot import build_library

    art = build_library([twofold], tmp_path, name="lib")
    assert main(["verdict", str(tmp_path / "lib")]) == 0
    capsys.readouterr()
    with art.source_path.open("a") as stream:
        stream.write("/* changed */\n")
    assert main(["verdict", str(tmp_path / "lib")]) == 2
    assert "from another build" in capsys.readouterr().err


# }}}
