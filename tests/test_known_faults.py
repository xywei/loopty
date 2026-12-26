"""The registry of known compiler faults (#824)."""

from __future__ import annotations

import itertools
import random
import shutil
import struct
import subprocess
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import pytest

from loopty.backends import known_faults, wasm
from loopty.backends.disk_cache import compiler_identity
from loopty.backends.known_faults import (
    KNOWN_FAULTS,
    FaultyCompilerError,
    UncheckedCompiler,
    cannot_round,
    examine_c_compiler,
)
from loopty.backends.toolchain import compiler_workarounds
from planted_compiler import FLAG, commands_of, plant

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not (shutil.which("gcc") or shutil.which("cc")),
    reason="needs a C compiler",
)


@pytest.fixture(autouse=True)
def no_answers_yet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(known_faults, "_FOUND", {})


# {{{ the entries

#: An OpenCL entry as C: one work item is one call.
_OPENCL_MAIN = """
#define __kernel
#define __global
{code}
#include <stdio.h>
int main(void)
{{
  for (int i = 0; i < {count}; ++i) {{
    double y[8] = {{0}}, z[8] = {{0}}, s = 0;
    check(i, y, z);
    for (int k = 0; k < 8; ++k) s += y[k] + z[k];
    printf("%d\\n", (int) s);
  }}
}}
"""


def _as_c(fault) -> str:
    count = len(fault.terms)
    if fault.target == "opencl":
        return _OPENCL_MAIN.format(code=fault.code, count=count)
    return fault.code + known_faults._MAIN.format(count=count)


@pytest.mark.parametrize("fault", KNOWN_FAULTS, ids=lambda fault: fault.name)
def test_the_program_of_an_entry_is_right(fault, tmp_path: Path) -> None:
    """Without optimization and under the sanitizers it gives the sums of its terms."""
    source, program = tmp_path / "check.c", tmp_path / "check"
    source.write_text(_as_c(fault))
    sanitizers = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    ran = 0
    for cc in filter(shutil.which, ("gcc", "clang")):
        command = [cc, "-std=c99", "-w", "-O0", "-g", str(source), "-o", str(program)]
        built = subprocess.run([*command, *sanitizers], capture_output=True)
        if built.returncode != 0:
            subprocess.run(command, check=True)
        done = subprocess.run([str(program)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert tuple(map(int, done.stdout.split())) == fault.expected
        ran += built.returncode == 0
    if not ran:
        pytest.skip("no compiler here has the sanitizers; right without them")


@pytest.mark.parametrize("fault", KNOWN_FAULTS, ids=lambda fault: fault.name)
def test_no_sum_of_an_entry_can_round(fault) -> None:
    assert all(cannot_round(terms, 24) for terms in fault.terms)


def _single(value: Fraction) -> Fraction:
    return Fraction(struct.unpack("f", struct.pack("f", float(value)))[0])


def test_a_sum_that_cannot_round_is_exact_in_every_order() -> None:
    random.seed(824)
    accepted = 0
    for _ in range(300):
        step = Fraction(2) ** random.randint(-30, 30)
        bits = random.choice([4, 21, 23, 24])
        terms = [step * random.randint(-(2**bits), 2**bits) for _ in range(4)]
        if not cannot_round(terms, 24):
            continue
        accepted += 1
        for order in itertools.permutations(terms):
            total = Fraction(0)
            for term in order:
                total = _single(total + term)
            assert total == sum(terms)
    assert accepted > 100


@pytest.mark.parametrize(
    ("terms", "digits", "answer"),
    [
        ((), 24, True),
        ((0, 0.0), 24, True),
        ((2**24 - 1,), 24, True),
        ((2**24 - 1, 1), 24, False),
        ((2**24, 1, -(2**24)), 24, False),
        ((2**24, 1, -(2**24)), 53, True),
        ((2**30, 2**29), 24, True),
        ((0.5, 0.25, 3), 24, True),
        ((1, 2.0**-24), 24, False),
        ((Fraction(1, 3),), 53, False),
        ((0.1,), 53, True),
        ((0.1, 0.2), 53, False),
    ],
)
def test_where_a_sum_can_round(terms, digits: int, answer: bool) -> None:
    assert cannot_round(terms, digits) is answer


# }}}


# {{{ C compilers


@pytest.mark.parametrize("number", range(10, 17))
def test_the_fault_is_found_on_a_real_gcc(number: int) -> None:
    """GCC 14, 15 and 16 have the fault of #777, and 10 to 13 do not."""
    cc = shutil.which(f"gcc-{number}")
    if cc is None or compiler_identity(cc)[1].startswith("Apple"):
        pytest.skip(f"no gcc-{number} here")
    assert compiler_workarounds(cc) == ((FLAG,) if number >= 14 else ())


@pytest.mark.parametrize("number", range(14, 17))
def test_each_build_of_the_entry_shows_the_fault_where_it_can(number: int) -> None:
    cc = shutil.which(f"gcc-{number}")
    if cc is None:
        pytest.skip(f"no gcc-{number} here")
    fault = KNOWN_FAULTS[0]
    assert known_faults._run_c(cc, fault, fault.builds[0]).state == "wrong"
    # compile_c()'s own flags, where a vectorized loop may hide it
    assert known_faults._run_c(cc, fault, fault.builds[1]).state in ("wrong", "right")


def test_a_good_compiler_gets_no_flag(tmp_path: Path) -> None:
    cc = plant(tmp_path / "cc", "good")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compiler_workarounds(str(cc)) == ()


def test_a_faulty_compiler_gets_the_flag_without_a_word(tmp_path: Path) -> None:
    cc = plant(tmp_path / "cc", "faulty")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compiler_workarounds(str(cc)) == (FLAG,)
    (finding,) = examine_c_compiler(str(cc))
    assert finding.outcome.state == "wrong"
    assert finding.outcome.numbers != finding.fault.expected


def test_another_kind_of_compiler_is_not_tried(tmp_path: Path) -> None:
    cc = plant(tmp_path / "cc", "faulty", version="clang version 19.1.1")
    cc.write_text(cc.read_text().replace("cc (Packager 1.2) ", ""))
    assert compiler_workarounds(str(cc)) == ()
    assert commands_of(cc) == []


def test_a_compiler_that_is_not_there_gets_no_flag() -> None:
    assert compiler_workarounds("no-such-compiler") == ()


@pytest.mark.parametrize(
    ("kind", "why"),
    [
        ("crashing", "crashed"),
        ("hanging", "did not finish"),
        ("foreign", "cannot run here"),
        ("unstartable", "cannot run here"),
    ],
)
def test_a_check_that_does_not_finish_is_said_once(
    kind: str, why: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(known_faults, "BUILD_LIMIT", 5.0 if kind != "hanging" else 1.0)
    cc = str(plant(tmp_path / "cc", kind))
    with pytest.warns(UncheckedCompiler, match=why) as said:
        assert compiler_workarounds(cc) == (FLAG,)
    assert "You need to do nothing" in str(said[0].message)
    assert Path(said[0].filename) == Path(__file__)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compiler_workarounds(cc) == (FLAG,)


def test_the_warning_points_at_the_line_that_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loopty import Schedule
    from test_gcc_split_loops import two_starts

    monkeypatch.setenv("CC", str(plant(tmp_path / "cc", "crashing")))
    monkeypatch.delenv("LOOPTY_CC", raising=False)
    with pytest.warns(UncheckedCompiler, match="crashed") as said:
        Schedule(two_starts, target="c").compile_c()
    (ours,) = [entry for entry in said if entry.category is UncheckedCompiler]
    assert Path(ours.filename) == Path(__file__)


def test_an_answer_that_may_change_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(known_faults, "BUILD_LIMIT", 1.0)
    with pytest.warns(UncheckedCompiler):
        compiler_workarounds(str(plant(tmp_path / "cc", "hanging")))
    assert not list((tmp_path / "cache").glob("compiler_checks/*"))


def test_a_fault_that_no_flag_avoids_refuses_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "bin"
    bad, good = plant(folder / "gcc", "hopeless"), plant(folder / "cc", "good")
    monkeypatch.setattr(
        known_faults.shutil,
        "which",
        lambda name: next(
            (str(p) for p in (bad, good) if name in (p.name, str(p))), None
        ),
    )
    with pytest.raises(FaultyCompilerError) as refusal:
        compiler_workarounds("gcc")
    text = str(refusal.value)
    assert text.startswith("gcc computes a recurrence with two starting values wrongly")
    assert f"Use {good}: set CC={good} and build with compile_c()" in text
    assert "issues/777" in text
    good.unlink()
    monkeypatch.setattr(known_faults, "another_c_compiler", lambda cc: None)
    with pytest.raises(FaultyCompilerError, match="Install clang, or another version"):
        compiler_workarounds("gcc")


def test_a_compiler_whose_programs_always_crash_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(known_faults, "another_c_compiler", lambda cc: None)
    cc = plant(tmp_path / "cc", "crashing")
    cc.write_text(cc.read_text().replace("avoided=1", "avoided=0"))
    with pytest.raises(FaultyCompilerError, match="makes a program that crashes"):
        compiler_workarounds(str(cc))


def test_a_compiler_that_builds_nothing_reports_its_own_error(tmp_path: Path) -> None:
    cc = tmp_path / "cc"
    cc.write_text("#!/bin/sh\n[ \"$1\" = --version ] && echo 'cc (X) 14.1.0'\nexit 1\n")
    cc.chmod(0o755)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compiler_workarounds(str(cc)) == ()


_ASK = (
    "import sys; from loopty.backends.toolchain import compiler_workarounds;"
    "print(*compiler_workarounds(sys.argv[1]))"
)


def _ask(cc: Path) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", _ASK, str(cc)], stdout=subprocess.PIPE, text=True
    )


def test_the_next_process_does_not_try_again(tmp_path: Path) -> None:
    cc = plant(tmp_path / "cc", "faulty")
    assert _ask(cc).communicate()[0].split() == [FLAG]
    tried = commands_of(cc)
    assert tried
    assert _ask(cc).communicate()[0].split() == [FLAG]
    assert commands_of(cc) == tried


def test_processes_that_ask_together_agree(tmp_path: Path) -> None:
    cc = plant(tmp_path / "cc", "faulty")
    asked = [_ask(cc) for _ in range(4)]
    assert [process.communicate()[0].split() for process in asked] == [[FLAG]] * 4
    assert len(list((tmp_path / "cache" / "compiler_checks").iterdir())) == 1


def test_a_damaged_answer_is_asked_again(tmp_path: Path) -> None:
    cc = plant(tmp_path / "cc", "faulty")
    compiler_workarounds(str(cc))
    (kept,) = (tmp_path / "cache" / "compiler_checks").iterdir()
    kept.write_text('[{"state": "right"')
    known_faults._FOUND.clear()
    assert compiler_workarounds(str(cc)) == (FLAG,)


def test_a_compiler_updated_in_place_is_tried_again(tmp_path: Path) -> None:
    cc = plant(tmp_path / "cc", "faulty")
    assert compiler_workarounds(str(cc)) == (FLAG,)
    plant(cc, "good", version="14.9.0")
    assert compiler_workarounds(str(cc)) == ()


def test_a_compiler_updated_behind_a_script_is_tried_again(tmp_path: Path) -> None:
    """The script itself, and its size and time, stay the same."""
    real = plant(tmp_path / "real" / "cc", "faulty")
    script = tmp_path / "cc"
    script.write_text(f"#!/bin/sh\nexec '{real}' \"$@\"\n")
    script.chmod(0o755)
    assert _ask(script).communicate()[0].split() == [FLAG]
    plant(real, "good", version="17.1.0")
    assert _ask(script).communicate()[0].split() == []


# }}}


# {{{ WebAssembly


@pytest.fixture
def swapping(tmp_path: Path) -> wasm.WasmToolchain:
    """The toolchain here, with the fault of clang 21 planted in it."""
    here = wasm.detect_wasm_toolchain()
    if here is None:
        pytest.skip("needs a wasm32 C toolchain")
    if wasm._contraction_flags(here):
        pytest.skip("the toolchain has the fault itself, and two of them cancel")
    known_faults._FOUND.clear()
    program = tmp_path / "compiler"
    program.write_text(f"""#!/bin/sh
case " $* " in
  *" -ffp-contract=off "*) ;;
  *) for arg; do case "$arg" in
       *.c) sed -i.bak "s/return acc op x \\* w/return acc * x op w/" "$arg";;
     esac; done;;
esac
exec '{here.compiler}' "$@"
""")
    program.chmod(0o755)
    return wasm.WasmToolchain(here.kind, str(program), here.linker)


@pytest.mark.parametrize("runtime", ["wasmtime", "node", None])
def test_swapped_operands_are_found_with_and_without_a_runtime(
    runtime: str | None, swapping, monkeypatch: pytest.MonkeyPatch
) -> None:
    if runtime and wasm.detect_wasm_runtime(runtime) is None:
        pytest.skip(f"needs {runtime}")
    monkeypatch.setattr(wasm, "detect_wasm_runtime", lambda: runtime)
    assert wasm._contraction_flags(swapping) == ("-ffp-contract=off",)
    (found,) = known_faults._FOUND.values()
    assert [finding.outcome.state for finding in found] == ["wrong"]
    assert bool(found[0].outcome.numbers) == (runtime is not None)


def test_running_and_reading_a_module_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    here = wasm.detect_wasm_toolchain()
    if here is None or wasm.detect_wasm_runtime() is None:
        pytest.skip("needs a wasm32 C toolchain and a runtime")
    ran = wasm._contraction_flags(here)
    known_faults._FOUND.clear()
    monkeypatch.setenv("LOOPTY_NO_DISK_CACHE", "1")
    monkeypatch.setattr(wasm, "detect_wasm_runtime", lambda: None)
    assert wasm._contraction_flags(here) == ran


def test_known_faults_pocl_72_does_not_recommend_pocl_72() -> None:
    """Issue #985: firing on PoCL 7.2 must not recommend installing PoCL 7.2."""
    from loopty.backends import doctor
    from loopty.backends.known_faults import (
        Finding,
        OpenCLDevice,
        Outcome,
        flags_that_avoid,
    )

    held_loop = next(
        f for f in KNOWN_FAULTS if f.name == "a loop under a condition"
    )
    finding = Finding(held_loop, Outcome("wrong", (0,)), ())

    # On PoCL 7.2 (and newer), never recommend PoCL 7.2 / pip install pyopencl[pocl].
    for dev_name in ("PoCL 7.2, CPU", "PoCL 7.3, CPU", "PoCL 8.0, a GPU"):
        with pytest.raises(FaultyCompilerError) as exc_info:
            flags_that_avoid((finding,), dev_name)
        msg = str(exc_info.value)
        assert "Use target='c' or another OpenCL device." in msg
        assert "or PoCL 7.2" not in msg
        assert "pyopencl[pocl]" not in msg

        # doctor.advice matches the same non-confusing guidance.
        tool = doctor.Tool(
            target="opencl",
            name=dev_name,
            kind="pocl",
            found=(finding,),
        )
        adv = doctor.advice(tool)
        assert adv == "Use target='c' or another OpenCL device."
        assert "PoCL 7.2" not in adv

    # Unfinished check warning on PoCL 7.2 also omits the PoCL 7.2 recommendation.
    timeout_finding = Finding(held_loop, Outcome("timed out"), ())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        known_faults._say_what_did_not_finish("PoCL 7.2, CPU", (timeout_finding,))
    assert len(caught) == 1
    assert issubclass(caught[0].category, UncheckedCompiler)
    warn_text = str(caught[0].message)
    assert "Use target='c' or another OpenCL device." in warn_text
    assert "or PoCL 7.2" not in warn_text

    # On older PoCL 7.0, upgrading to PoCL 7.2 is still recommended.
    pocl_70 = OpenCLDevice(
        platform=0,
        index=0,
        runtime="Portable Computing Language",
        version="OpenCL 3.0 PoCL 7.0  Linux",
        name="cpu",
        driver="7.0",
        is_cpu=True,
    )
    with pytest.raises(FaultyCompilerError) as exc_70:
        flags_that_avoid((finding,), pocl_70.title)
    assert "or PoCL 7.2: pip install 'pyopencl[pocl]'." in str(exc_70.value)


# }}}
