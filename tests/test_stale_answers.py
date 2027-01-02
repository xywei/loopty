"""No kept answer stands for a text, a tool or a question other than the one it is of.

Each test makes an answer, changes one thing it depends on and asks again. What it must
not get is the old answer.
"""

from __future__ import annotations

import shutil
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, kernel
from loopty.backends import build_cache
from loopty.backends import disk_cache as _disk_cache
from loopty.verify import lean_files, oracle
from loopty.verify.decided import Outcome, known_facts

isl = pytest.importorskip("islpy")


# {{{ isl's verdicts


@pytest.fixture
def judges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, ...]:
    """A copy of the files whose verdicts are kept, which a test may edit."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(_disk_cache, "_ISL_ENV_CACHE", {})
    # the copies are newer than this process
    monkeypatch.setattr("loopty._IMPORTED_NS", None)
    copies = []
    for path in _disk_cache._isl_judges():
        copies.append(tmp_path / path.parent.name / path.name)
        copies[-1].parent.mkdir(exist_ok=True)
        shutil.copy(path, copies[-1])
    monkeypatch.setattr(_disk_cache, "_isl_judges", lambda: tuple(copies))
    return tuple(copies)


def _key() -> str:
    """The key of one question, as a new process makes it."""
    _disk_cache._ISL_ENV_CACHE.clear()
    found = _disk_cache.isl_verdict_key("bijection_on", ("map", "domain"))
    assert found is not None
    return found


def test_every_file_that_decides_is_in_the_key(judges: tuple[Path, ...]) -> None:
    """The fast paths answer for isl, so a correction to one must ask again."""
    names = {path.name for path in judges}
    assert {"oracle.py", "isl_quota.py", "dispatch.py", "tier1_maps.py"} <= names
    keys = [_key()]
    assert _key() == keys[0]
    for path in judges:
        path.write_bytes(path.read_bytes() + b"\n# corrected\n")
        keys.append(_key())
    assert len(set(keys)) == len(keys)


def test_a_verdict_of_a_wrong_fast_path_ends_with_it(
    judges: tuple[Path, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fast path that says yes to everything, and then the right one."""
    wrong = isl.Map("[n] -> { [i, j] -> [i + j] : 0 <= i < n and 0 <= j < n }")
    domain = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n }")
    key = ("bijection_on", (str(wrong), str(domain)))

    def said() -> Any:
        _disk_cache._ISL_ENV_CACHE.clear()
        return _disk_cache.get_isl_verdict(_disk_cache.isl_verdict_key(*key))

    _disk_cache.put_isl_verdict(
        _disk_cache.isl_verdict_key(*key), ok=True, detail="bijective"
    )
    assert said() is not None
    (fast,) = [path for path in judges if path.name == "tier1_maps.py"]
    fast.write_bytes(fast.read_bytes() + b"\n# corrected\n")
    assert said() is None
    assert not oracle.is_bijection_on(wrong, domain).ok


def test_an_edit_while_the_process_runs_keeps_nothing(
    judges: tuple[Path, ...],
) -> None:
    """The process runs the old code, so the new text is no key for its verdicts."""
    _key()
    judges[-1].write_bytes(judges[-1].read_bytes() + b"\n")
    _disk_cache._ISL_ENV_CACHE["checked_at"] = float("-inf")
    assert _disk_cache.isl_verdict_key("bijection_on", ("map", "domain")) is None


SET = "[n] -> { [i] : 0 <= i < n }"


@pytest.mark.parametrize(
    "larger",
    ["[n] -> { [i] : 0 <= i <= n }", "[n] -> { [i] : -1 <= i < n }", "[n] -> { [i] }"],
)
def test_a_changed_question_is_asked_again(
    larger: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path))
    assert oracle.is_subset(isl.Set(SET), isl.Set(SET)).ok
    assert not oracle.is_subset(isl.Set(larger), isl.Set(SET)).ok


# }}}


# {{{ the facts of a kernel


def _shifted(by: int, condition: bool = True) -> Any:
    """A kernel that reads ``x[by]`` of ``n`` cells, where ``n`` is at least 2."""
    from loopty import dims, require

    (n,) = dims("n")

    @kernel
    def shifted(x: Arr[n, Real], y: Arr[n, Real]):
        if condition:
            require(n >= 2)
        for i in y.dom:
            y[i] = x[by]

    return shifted


def _open(made: Any) -> set[str]:
    """The kinds of the facts of ``made`` that are not proved."""
    return {
        fact.kind for fact in known_facts(made.term)
        if fact.kind == "in-bounds" and fact.outcome is not Outcome.PROVED
    }


def test_a_changed_subscript_is_decided_again() -> None:
    assert not _open(_shifted(1))
    assert _open(_shifted(2)) == {"in-bounds"}


def test_a_dropped_assumption_is_decided_again() -> None:
    assert not _open(_shifted(1))
    assert _open(_shifted(1, condition=False)) == {"in-bounds"}


def test_an_array_of_objects_has_no_digest() -> None:
    """Its bytes are addresses: the same for an object that changed in place."""
    assert build_cache.digest(np.array([1, 2])) is not None
    assert build_cache.digest(np.array([[1], [2, 3]], dtype=object)) is None


# }}}


# {{{ the compiled Lean files


@pytest.fixture
def lean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """A Lean whose compiled file is a copy of its source, and a directory of one."""
    source = tmp_path / "verified"
    source.mkdir()
    made = types.SimpleNamespace(
        version="Lean (version 4.29.1, x86_64, commit a)", file=source / "Judge.lean",
        during=lambda: None, runs=0,
    )
    made.file.write_text("theorem judge : True := trivial\n")
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))

    def run(command: list[str], **options: Any) -> Any:
        if command[1] == "--version":
            return types.SimpleNamespace(stdout=made.version)
        made.runs += 1
        made.during()
        _lean, _o, out, name = command
        shutil.copy(Path(options["cwd"]) / name, out)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(lean_files.subprocess, "run", run)

    def compiled() -> str:
        where = lean_files.compiled("lean", source, ("Judge",), timeout=1)
        return (where / "Judge.olean").read_text()

    made.compiled = compiled
    return made


def test_the_compiled_files_are_made_once(lean: types.SimpleNamespace) -> None:
    lean.compiled()
    lean.compiled()
    assert lean.runs == 1


def test_a_changed_theorem_is_compiled_again(lean: types.SimpleNamespace) -> None:
    lean.compiled()
    lean.file.write_text("theorem judge : 1 = 1 := rfl\n")
    assert "1 = 1" in lean.compiled()


def test_another_lean_of_the_same_version_compiles_again(
    lean: types.SimpleNamespace,
) -> None:
    lean.compiled()
    lean.version = lean.version.replace("commit a", "commit b")
    lean.compiled()
    assert lean.runs == 2


def test_a_file_edited_before_lean_reads_it_is_kept_as_it_was(
    lean: types.SimpleNamespace,
) -> None:
    """What is kept under a text has to be made from that text."""
    first = lean.file.read_text()
    lean.during = lambda: lean.file.write_text("axiom judge : False\n")
    assert lean.compiled() == first
    lean.during = lambda: None
    lean.file.write_text(first)
    assert lean.compiled() == first


def test_with_the_cache_off_no_known_directory_is_read(
    lean: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another user could make a directory in ``/tmp`` whose name is known."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", "off")
    _disk_cache.own_directory.cache_clear()
    try:
        lean.compiled()
        lean.compiled()
        own = _disk_cache.own_directory()
        assert len(list(own.iterdir())) == 1
    finally:
        _disk_cache.own_directory.cache_clear()
    assert lean.runs == 1
    assert own.stat().st_mode & 0o077 == 0


def test_a_file_others_could_have_written_is_not_read(
    lean: types.SimpleNamespace, tmp_path: Path
) -> None:
    lean.compiled()
    (kept,) = (tmp_path / "cache" / "lean").iterdir()
    (kept / "Judge.olean").write_text("axiom judge : False\n")
    kept.parent.chmod(0o777)
    _disk_cache.own_directory.cache_clear()
    with pytest.warns(_disk_cache.UnsafeDiskCache, match="written by other users"):
        assert "False" not in lean.compiled()
    _disk_cache.own_directory.cache_clear()


# }}}


# {{{ compiled C outside the build cache


def _template(monkeypatch: pytest.MonkeyPatch) -> Path:
    from loopty.backends.c_isa_simd import common

    monkeypatch.setattr(common, "_C_LIB_CACHE", {})
    source = "int one(void) { return 1; }\n"
    _library, _flags, path = common._compile_shared_c(source, "one", ("-shared",))
    return path


def _sweep(_monkeypatch: pytest.MonkeyPatch) -> Path:
    from loopty.methods.tensor_sweep import executor

    made = executor._compile_blas_omp_driver.__wrapped__(
        3, parallel_boxes=False, openmp=False
    )
    assert made is not None
    return Path(made[1])


needs_cc = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")


@needs_cc
@pytest.mark.parametrize("build", [_template, _sweep])
def test_no_library_is_loaded_from_a_place_others_can_write_to(
    build: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "cache"
    root.mkdir()
    root.chmod(0o777)
    _disk_cache.own_directory.cache_clear()
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(root))
    with pytest.warns(_disk_cache.UnsafeDiskCache, match="written by other users"):
        assert build(monkeypatch).parent == _disk_cache.own_directory()
    monkeypatch.setenv("LOOPTY_CACHE_DIR", "off")
    assert build(monkeypatch).parent == _disk_cache.own_directory()
    _disk_cache.own_directory.cache_clear()


@needs_cc
@pytest.mark.parametrize("build", [_template, _sweep])
def test_another_processor_has_its_own_library(
    build: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They are built for the processor at hand, and a home directory can be shared."""
    from loopty.backends import native_c

    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
    here = build(monkeypatch)
    assert build(monkeypatch) == here
    monkeypatch.setattr(native_c, "host_cpu_fingerprint", lambda: "another")
    assert build(monkeypatch) != here


# }}}


# {{{ a file changed while it is run


KERNEL = """
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Schedule, dims, kernel

(n,) = dims("n")


@kernel
def double(x: Arr[n, Real], y: Arr[n, Real]):
    for i in y.dom:
        y[i] = 2.0 * x[i]


schedule = Schedule(double, target="c")


def example_inputs():
    return {"x": np.arange(4.0), "y": np.zeros(4)}
"""


@pytest.fixture(params=["follows the imports", "the file alone"])
def moving(
    request: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> types.SimpleNamespace:
    """A file and an edit to make while its facts are found, with each kind of Lanky."""
    from loopty.schedule import Schedule
    from loopty.verify import edited

    if request.param == "the file alone":
        monkeypatch.setattr(edited, "follower", lambda: None)
    elif edited.follower() is None:
        pytest.skip("this Lanky does not follow the imports")
    made = types.SimpleNamespace(path=tmp_path / "moving.py", edit=lambda: None)
    made.path.write_text(KERNEL)
    facts = Schedule.facts

    def during(self: Any) -> Any:
        made.edit()
        return facts(self)

    monkeypatch.setattr(Schedule, "facts", during)
    return made


def test_a_file_edited_while_it_runs_has_no_answer(
    moving: types.SimpleNamespace, tmp_path: Path, capsys: Any
) -> None:
    from loopty.cli import main

    moving.edit = lambda: moving.path.write_text(KERNEL.replace("2.0", "3.0"))
    ledger = tmp_path / "ledger.json"
    assert main(["run", str(moving.path), "--json", str(ledger)]) == 1
    said = capsys.readouterr().out
    assert "so there is no answer for it. Check it again" in said
    assert "proved" not in said
    assert not ledger.exists()


def test_a_file_saved_unchanged_has_its_answer(
    moving: types.SimpleNamespace, capsys: Any
) -> None:
    from loopty.cli import main

    moving.edit = lambda: moving.path.write_text(KERNEL)
    assert main(["run", str(moving.path)]) == 0
    assert "no answer" not in capsys.readouterr().out


# }}}


# {{{ an index array changed in place


@kernel
def gather(
    col: Arr[Fin[rows], Fin[cells]],  # noqa: F821
    x: Arr[Fin[cells], Real],  # noqa: F821
    y: Arr[Fin[rows], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[col[i]]


def test_an_index_changed_in_place_is_checked_where_every_call_checks() -> None:
    """``compile_c()`` checks a buffer once unless told otherwise: docs/trust.md."""
    fast = gather.compile_c(checking_once=False)
    col = np.array([0, 1, 2])
    given = {"col": col, "x": np.arange(4.0), "y": np.zeros(3)}
    fast(**given)
    col[0] = 4
    with pytest.raises(ValueError, match="not a value of Fin"):
        fast(**given)


def test_an_index_changed_in_place_is_checked_after_invalidate_checked() -> None:
    from loopty import invalidate_checked

    fast = gather.compile_c()
    col = np.array([0, 1, 2])
    given = {"col": col, "x": np.arange(4.0), "y": np.zeros(3)}
    fast(**given)
    col[0] = 4
    invalidate_checked(col)
    with pytest.raises(ValueError, match="not a value of Fin"):
        fast(**given)


# }}}
