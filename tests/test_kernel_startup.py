"""``Kernel.compile_c``: a kernel checked by one process and loaded by the next.

The kept check must never outlive what it was made from, so most of these tests
change one thing a kernel depends on and ask that the check runs again.
"""

from __future__ import annotations

import importlib.util
import json
import linecache
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from loopty.backends import build_cache
from loopty.backends import kernel_key as _kernel_key
from loopty.backends.native_c import native_c_available

pytest.importorskip("loopy")
pytestmark = pytest.mark.skipif(
    not native_c_available(), reason="needs a C compiler"
)

#: A kernel with a work array, a constant, a helper and a helper's helper.
SOURCE = """
import numpy as np
from loopty import Arr, Fin, Real, dims, kernel, scratch
from loopty.math import sqrt
import helpers

n, m = dims("n m")
SHIFT = 0.5
WEIGHTS = np.array([1.0, 2.0])
Values = Arr[Fin[m], Fin[n], Real]

def smooth(v):
    return sqrt(v * v + SHIFT) + helpers.offset(v)

@kernel
def run(x: Values, out: Values, scale: Real = 1.0) -> None:
    work: Arr[Fin[m], Fin[n], Real]
    for s in Fin[m]:
        for i in Fin[n]:
            work[s, i] = smooth(x[s, i]) * WEIGHTS[1]
        for i in Fin[n]:
            out[s, i] = work[s, i] + scale

def unrelated():
    return 1

def build():
    return run.compile_c(lambda s: s.contract(run.work, lambda s, i: (i,)))
"""
HELPERS = """
STEP = 0.25

def offset(v):
    return v * STEP
"""


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(root))
    for name in ("LOOPTY_NO_DISK_CACHE", "LOOPTY_BUILD_CACHE", "LOOPTY_CACHE_MAX_MB"):
        monkeypatch.delenv(name, raising=False)
    return root


class Files:
    """Modules on disk, loaded anew as a new process loads them."""

    def __init__(self, where: Path) -> None:
        self.where = where

    def load(self, **sources: str):
        for name, text in sources.items():
            path = self.where / f"{name}.py"
            path.write_text(textwrap.dedent(text), encoding="utf-8")
            linecache.clearcache()
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module


@pytest.fixture
def files(tmp_path: Path, cache: Path):
    yield Files(tmp_path)
    for name in ("helpers", "written"):
        sys.modules.pop(name, None)


class Startup(str):
    """What a kernel says of its start, true where it was loaded."""

    def __bool__(self) -> bool:
        return self.startswith("loaded")


def loaded(kernel) -> Startup:
    return Startup(kernel.startup)


def values(kernel) -> np.ndarray:
    x = np.arange(6.0).reshape(2, 3)
    out = np.zeros_like(x)
    kernel(x=x, out=out, scale=1.0, work=np.zeros(3))
    return out


# {{{ it starts fast, and gives the same kernel


def test_the_second_process_neither_traces_nor_checks(
    tmp_path: Path, cache: Path
) -> None:
    (tmp_path / "written.py").write_text(SOURCE)
    (tmp_path / "helpers.py").write_text(HELPERS)
    probe = """
    import json, sys
    import numpy as np
    import written
    fast = written.build()
    x, out = np.arange(6.0).reshape(2, 3), np.zeros((2, 3))
    fast(x=x, out=out, scale=1.0, work=np.zeros(3))
    print(json.dumps([fast.startup, "loopy" in sys.modules, out.tolist()]))
    """

    # loopty may be on the path of this process only, and not installed
    path = os.pathsep.join([str(tmp_path), *filter(None, sys.path)])

    def process():
        done = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(probe)],
            env={**os.environ, "PYTHONPATH": path},
            capture_output=True, text=True, timeout=180, check=False,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout.splitlines()[-1])

    first, traced, expected = process()
    assert first.startswith("checked") and traced
    second, traced, found = process()
    assert second.startswith("loaded") and not traced
    assert found == expected


def test_a_change_elsewhere_in_the_file_keeps_the_check(files: Files) -> None:
    before = values(files.load(helpers=HELPERS, written=SOURCE).build())
    moved = SOURCE.replace("return 1", "return 2").replace(
        "SHIFT = 0.5", "# a comment\n\nSHIFT = 0.5"
    )
    after = files.load(helpers=HELPERS, written=moved).build()
    assert loaded(after)
    np.testing.assert_array_equal(values(after), before)


def test_a_loaded_kernel_still_checks_its_arguments(files: Files) -> None:
    source = """
    from loopty import Arr, Fin, Real, dims, kernel
    n, m = dims("n m")

    @kernel
    def gather(x: Arr[Fin[n], Real], at: Arr[Fin[m], Fin[n]],
               out: Arr[Fin[m], Real]) -> None:
        for j in Fin[m]:
            out[j] = x[at[j]]
    """
    assert not loaded(files.load(written=source).gather.compile_c())
    fast = files.load(written=source).gather.compile_c()
    assert loaded(fast)
    x, out = np.arange(4.0), np.zeros(2)
    fast(x=x, at=np.array([3, 1]), out=out)
    np.testing.assert_array_equal(out, [3.0, 1.0])
    with pytest.raises(ValueError, match="at"):
        fast(x=x, at=np.array([4, 1]), out=out)


@pytest.mark.parametrize(
    ("source", "arguments"),
    [
        (
            """
            from loopty import Arr, Fin, Ragged, Real, dims, kernel, reduce_sum
            (n,) = dims("n")
            @kernel
            def run(rows: Arr[Fin[n], Ragged, Real], out: Arr[Fin[n], Real]) -> None:
                for i in Fin[n]:
                    out[i] = reduce_sum(rows[i, j] for j in rows.dom[i])
            """,
            "ragged",
        ),
        (
            """
            from loopty import Arr, Complex, Fin, dims, kernel
            (n,) = dims("n")
            @kernel
            def run(x: Arr[Fin[n], Complex], z: Complex,
                    out: Arr[Fin[n], Complex]) -> None:
                for i in Fin[n]:
                    out[i] = z * x[i]
            """,
            "complex",
        ),
    ],
    ids=["rows", "complex"],
)
def test_rows_and_complex_scalars_come_back(
    files: Files, source: str, arguments: str
) -> None:
    from loopty import Rows

    def results(kernel):
        if arguments == "ragged":
            rows = Rows(np.arange(5.0), offsets=np.array([0, 2, 5]))
            out = np.zeros(2)
            kernel(rows=rows, out=out)
        else:
            out = np.zeros(3, complex)
            kernel(x=np.arange(3) + 1j, z=2.0 - 1j, out=out)
        return out

    first = files.load(written=source).run.compile_c()
    second = files.load(written=source).run.compile_c()
    assert not loaded(first)
    assert loaded(second)
    np.testing.assert_array_equal(results(first), results(second))


# }}}


# {{{ it never starts from a stale check

CHANGES = {
    "the kernel's body": (SOURCE.replace("+ scale", "- scale"), HELPERS),
    "a helper": (SOURCE.replace("v * v +", "v * v * v +"), HELPERS),
    "a helper's helper in another module": (SOURCE, HELPERS.replace("v *", "v + ")),
    "a constant": (SOURCE.replace("SHIFT = 0.5", "SHIFT = 0.75"), HELPERS),
    "a helper module's constant": (SOURCE, HELPERS.replace("0.25", "0.125")),
    "an entry of a constant array": (SOURCE.replace("[1.0, 2.0]", "[1.0, 3.0]"),
                                     HELPERS),
    "a default": (SOURCE.replace("scale: Real = 1.0", "scale: Real = 2.0"), HELPERS),
    "a named type": (SOURCE.replace("Values = Arr[Fin[m], Fin[n], Real]",
                                    "Values = Arr[Fin[m], Fin[n + 0 * m], Real]"),
                     HELPERS),
    "the type of a local array": (SOURCE.replace("work: Arr[Fin[m], Fin[n], Real]",
                                                 "work: Arr[Fin[m], Fin[n + 1], Real]"),
                                  HELPERS),
    "the rule of a contract": (SOURCE.replace("lambda s, i: (i,)",
                                              "lambda s, i: (0 * s + i,)"), HELPERS),
    "the schedule": (SOURCE.replace("(i,)))", "(i,)).simd(run.i))"), HELPERS),
    "the build": (SOURCE.replace("(i,)))", "(i,)), opt_level=2)"), HELPERS),
}


@pytest.mark.parametrize("what", CHANGES)
def test_a_change_has_another_key(files: Files, what: str) -> None:
    def key(source, helpers):
        module = files.load(helpers=helpers, written=source)
        found = []
        module.run.__class__ = type(
            "Asked", (type(module.run),),
            {"compile_c": lambda self, *a, **k: found.append((a, k))},
        )
        module.build()
        module.run.__class__ = type(module.run).__mro__[1]
        ((schedule,), options), = found
        return _kernel_key.kernel_key(module.run, schedule, options, "cc")

    original = key(SOURCE, HELPERS)
    assert key(SOURCE, HELPERS) == original
    source, helpers = CHANGES[what]
    assert (source, helpers) != (SOURCE, HELPERS)
    assert key(source, helpers) != original


@pytest.mark.parametrize(
    "what", ["a constant", "a helper's helper in another module", "a helper"]
)
def test_a_change_is_checked_again_and_computed(files: Files, what: str) -> None:
    before = values(files.load(helpers=HELPERS, written=SOURCE).build())
    source, helpers = CHANGES[what]
    after = files.load(helpers=helpers, written=source).build()
    assert not loaded(after)
    assert not np.allclose(values(after), before)


def test_a_contract_that_stopped_being_true_is_refused(files: Files) -> None:
    """The kept proof is of the old rule; the new one overwrites live values."""
    from loopty import IllegalCast

    source = """
    from loopty import Arr, Fin, Real, dims, kernel
    (n,) = dims("n")
    BACK = 1

    def previous(work, k):
        return work[k - BACK]

    def slot(k):
        return k % 2

    @kernel
    def run(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        work: Arr[Fin[n], Real]
        for k in Fin[n]:
            work[k] = x[k]
            if k >= 2:
                out[k] = previous(work, k)
    """
    build = "\n    fast = run.compile_c(lambda s: s.contract(run.work, slot))\n"
    files.load(written=source + build)
    assert loaded(files.load(written=source + build).fast)
    with pytest.raises(IllegalCast):
        files.load(written=source.replace("BACK = 1", "BACK = 2") + build)
    with pytest.raises(IllegalCast):
        files.load(written=source.replace("return k % 2", "return k % 1") + build)


@pytest.mark.parametrize("package", ["loopty", "islpy", "loopy", "numpy"])
def test_another_version_of_a_package_is_checked_again(
    files: Files, monkeypatch: pytest.MonkeyPatch, package: str
) -> None:
    files.load(helpers=HELPERS, written=SOURCE).build()
    versions = build_cache._versions()
    assert versions is not None
    assert package in [part[0] for part in versions if isinstance(part, tuple)]
    changed = tuple(
        (part[0], "another") if isinstance(part, tuple) and part[0] == package else part
        for part in versions
    )
    monkeypatch.setattr(build_cache, "_versions", lambda: changed)
    assert not loaded(files.load(helpers=HELPERS, written=SOURCE).build())


def test_a_setting_is_checked_again(
    files: Files, monkeypatch: pytest.MonkeyPatch
) -> None:
    files.load(helpers=HELPERS, written=SOURCE).build()
    monkeypatch.setenv("LOOPTY_ISL_FASTPATHS", "0")
    assert not loaded(files.load(helpers=HELPERS, written=SOURCE).build())


def test_a_constant_changed_after_the_first_use_is_not_kept(files: Files) -> None:
    """The kernel is traced once: what it was made from is the old constant."""
    module = files.load(helpers=HELPERS, written=SOURCE)
    module.run.term
    module.SHIFT = 0.75
    fast = module.build()
    assert "changed after its first use" in fast.startup
    fresh = files.load(helpers=HELPERS, written=CHANGES["a constant"][0])
    assert not loaded(fresh.build())


# }}}


# {{{ what cannot be read is checked every time, and the message says why


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ("import os\ndef extra(): return len(os.environ) * 0.0", "os.environ"),
        ("import time\ndef extra(): return time.time() * 0.0", "time.time"),
        ("def extra():\n    import math\n    return math.pi", "imports math"),
        ("import helpers\ndef extra(): return getattr(helpers, 'STEP')",
         "helpers.something"),
        ("class Config:\n    a = 1.0\ndef extra(): return Config.a", "Config"),
        ("class Config:\n    a = 1.0\nc = Config()\ndef extra(): return c.a", "Config"),
        ("extra = (lambda f: lambda: f.__globals__['n'] is None)(lambda: 0)",
         "__globals__"),
    ],
)
def test_what_cannot_be_read_is_not_kept(files: Files, line: str, why: str) -> None:
    source = f"""
from loopty import Arr, Fin, Real, dims, kernel
(n,) = dims("n")
{line}

@kernel
def run(out: Arr[Fin[n], Real]) -> None:
    for i in Fin[n]:
        out[i] = 1.0 + extra()
"""
    for _ in range(2):
        fast = files.load(helpers=HELPERS, written=source).run.compile_c()
        assert not loaded(fast)
        assert "cannot be kept" in fast.startup
        assert why in fast.startup


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ("lambda s: s.split('i', int(open('/tmp/size').read()))", "open"),
        ("lambda s: s.split('i', np.random.randint(9))", "np.random.randint"),
        ("lambda s: s.split('i', np.load('sizes.npy')[0])", "np.load"),
        ("lambda s: eval('s')", "eval"),
        ("lambda s: s.split('i', id(s) % 7)", "id"),
    ],
)
def test_a_schedule_read_from_elsewhere_is_not_kept(
    files: Files, line: str, why: str
) -> None:
    module = files.load(helpers=HELPERS, written=f"{SOURCE}\nplan = {line}\n")
    with pytest.raises(_kernel_key.NoKey, match=why):
        _kernel_key.kernel_key(module.run, module.plan, {}, "cc")


def test_a_schedule_that_measures_the_machine_is_not_kept(files: Files) -> None:
    module = files.load(helpers=HELPERS, written=SOURCE)
    with pytest.raises(_kernel_key.NoKey, match="auto_tile"):
        _kernel_key.kernel_key(module.run, lambda s: s.auto_tile(), {}, "cc")


def test_the_cache_switched_off(files: Files, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOPTY_NO_DISK_CACHE", "1")
    fast = files.load(helpers=HELPERS, written=SOURCE).build()
    assert "the disk cache is off" in fast.startup
    values(fast)


@pytest.mark.parametrize("given", ["a schedule", "nothing returned"])
def test_what_compile_c_takes(files: Files, given: str) -> None:
    from loopty import Schedule

    module = files.load(helpers=HELPERS, written=SOURCE)
    with pytest.raises(TypeError, match="compile_c"):
        if given == "a schedule":
            module.run.compile_c(Schedule(module.run, target="c"))
        else:
            module.run.compile_c(lambda s: None)


# }}}


# {{{ a damaged file is as good as none


def _kept(cache: Path) -> Path:
    (entry,) = (cache / "checked_kernels").glob("*.kernel")
    return entry


@pytest.mark.parametrize("damage", ["empty", "cut", "one bit", "another key"])
def test_a_damaged_entry_is_checked_again(
    files: Files, cache: Path, damage: str
) -> None:
    expected = values(files.load(helpers=HELPERS, written=SOURCE).build())
    entry = _kept(cache)
    whole = entry.read_bytes()
    if damage == "empty":
        entry.write_bytes(b"")
    elif damage == "cut":
        entry.write_bytes(whole[:-7])
    elif damage == "one bit":
        at = len(whole) - 40
        entry.write_bytes(whole[:at] + bytes([whole[at] ^ 1]) + whole[at + 1:])
    else:
        entry.write_bytes(whole.replace(entry.stem.encode(), b"0" * len(entry.stem)))
    fast = files.load(helpers=HELPERS, written=SOURCE).build()
    assert not loaded(fast)
    np.testing.assert_array_equal(values(fast), expected)
    assert loaded(files.load(helpers=HELPERS, written=SOURCE).build())


@pytest.mark.parametrize("damage", ["gone", "cut"])
def test_a_damaged_library_is_built_again(
    files: Files, cache: Path, tmp_path: Path, damage: str
) -> None:
    from loopty.backends.native_c import _load_kept

    files.load(helpers=HELPERS, written=SOURCE).build()
    entry = _kept(cache)
    (library,) = (
        p for p in (cache / "native_libs").iterdir()
        if p.suffix not in (".json", ".tmp")
    )
    whole = library.read_bytes()
    library.unlink()  # a new file: this process still runs the old one
    if damage == "cut":
        library.write_bytes(whole[: len(whole) // 2])
        library.chmod(0o700)
    assert _load_kept(entry.stem) is None
    assert not library.exists()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="files have no POSIX owner")
def test_an_entry_others_can_write_is_not_read(files: Files, cache: Path) -> None:
    files.load(helpers=HELPERS, written=SOURCE).build()
    entry = _kept(cache)
    entry.chmod(entry.stat().st_mode | stat.S_IWOTH)
    assert not loaded(files.load(helpers=HELPERS, written=SOURCE).build())


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="files have no POSIX owner")
def test_the_cache_works_where_new_directories_are_shared_with_a_group(
    files: Files, cache: Path
) -> None:
    """Debian's default umask, 002, left loopty's own directory unsafe to use."""
    old = os.umask(0o002)
    try:
        files.load(helpers=HELPERS, written=SOURCE).build()
        assert loaded(files.load(helpers=HELPERS, written=SOURCE).build())
    finally:
        os.umask(old)
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700


# }}}
