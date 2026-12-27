"""Make ``tests/`` importable, so that ``import hand_terms`` says what it means.

Several test modules share the hand-written terms in :mod:`hand_terms`, and
import it by bare name. That works by accident under pytest's default
``rootdir`` insertion, and stops working the moment ``tests/`` gains an
``__init__.py``, is collected through a different ``importmode``, or is run from
another directory. Putting the directory on ``sys.path`` here makes the
dependency explicit and local to the test suite rather than a property of how
pytest happened to be invoked.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def pytest_configure(config: pytest.Config) -> None:
    """Keep the run's builds in a directory of its own, unless one is named.

    The build cache (:mod:`loopty.backends.build_cache`) is on by default and kept in
    the user's cache directory; a test run starts from an empty one, so that
    it does not read what another run, of other sources, wrote. Name one in
    ``LOOPTY_BUILD_CACHE`` to run against it, or ``off``.
    """
    import os
    import tempfile

    # Under pytest-xdist, let each worker allocate its own isolated cache dirs
    # instead of inheriting a single controller temp directory.
    is_xdist_controller = (
        not hasattr(config, "workerinput")
        and getattr(config.option, "numprocesses", None) not in (None, 0)
    )
    if is_xdist_controller:
        return

    if not os.environ.get("LOOPTY_BUILD_CACHE", "").strip():
        _MADE.append(tempfile.mkdtemp(prefix="loopty-builds-"))
        os.environ["LOOPTY_BUILD_CACHE"] = _MADE[-1]


def pytest_unconfigure(config: pytest.Config) -> None:
    """Remove the run's own build directory."""
    import os
    import shutil

    for directory in _MADE:
        shutil.rmtree(directory, ignore_errors=True)
        if os.environ.get("LOOPTY_BUILD_CACHE") == directory:
            del os.environ["LOOPTY_BUILD_CACHE"]
    _MADE.clear()


def _skip_what_a_faulty_compiler_refuses() -> Iterator[None]:
    from loopty.backends.known_faults import FaultyCompilerError

    try:
        return (yield)
    except FaultyCompilerError as refusal:
        pytest.skip(str(refusal))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup() -> Iterator[None]:
    return (yield from _skip_what_a_faulty_compiler_refuses())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call() -> Iterator[None]:
    """Skip a test whose kernel loopty refuses because of the compiler here (#824).

    PoCL 7.0 is one. CI has a version that gets every kernel right.
    """
    return (yield from _skip_what_a_faulty_compiler_refuses())


#: The build directory this run made, which it removes.
_MADE: list[str] = []


def close_lean(oracle) -> None:
    """Stop the Lean REPLs a test module's oracle took, at the end of the module.

    ``LeanOracle.close`` stops its sessions and the twins it checked parts in,
    which the oracles of a process share, so the next module's oracle starts
    them again rather than opening more beside them; a lanky without it
    leaves the twins of a Mathlib session open, and they are closed by hand
    as before.
    """
    close = getattr(oracle, "close", None)
    if callable(close):
        close()
        return
    for session in getattr(oracle, "_pool", ()):
        session.close()
    oracle.session.close()


@pytest.fixture(autouse=True)
def _silence_loopys_own_deprecations() -> Iterator[None]:
    """Let a deprecation from loopty fail the run, and only from loopty.

    The same two exemptions as ``filterwarnings`` in ``pyproject.toml``, applied
    again here because a ``-W error::DeprecationWarning`` on the command line
    takes precedence over the ini file and would otherwise turn loopy's own
    warnings into failures of loopty's tests. A filter installed inside the test
    is installed last, so it wins, and it wins over nothing else: every other
    deprecation, including any that loopty causes, is still an error.

    Both exemptions are described in ``docs/loopy-notes.md``.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="'GCCToolchain.copy' is deprecated",
            category=DeprecationWarning,
        )
        # Fires only on a cold code-generation cache (loopy's persistent dict
        # under the user cache directory): a warm machine never reaches
        # simplify_pw_aff, a fresh CI runner always does.
        warnings.filterwarnings(
            "ignore",
            message="Aff.is_equal with implicit conversion",
            category=DeprecationWarning,
        )
        # Loopy 2025.2's combine_domains calls BasicSet.find_dim_by_name when
        # a domain carries another root domain's iname as a parameter (islpy 2026.1+).
        warnings.filterwarnings(
            "ignore",
            message="BasicSet.find_dim_by_name with implicit conversion",
            category=DeprecationWarning,
        )
        yield


@pytest.fixture(autouse=True)
def _isl_decides_unless_lean_is_tested(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run every test with lanky's Lean oracle off, as CI does, but Lean's own.

    Where Lean is installed it proves the facts isl decides, and they read
    ``proved lean`` where these tests read isl's ``decided``, its detail and
    its notes (``docs/lean-checks.md``). The tests of what Lean proves, marked
    ``lean`` (``tests/test_lean_checks.py``), see the oracle as installed, and
    skip without it.
    """
    if request.node.get_closest_marker("lean") is None:
        monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")


@pytest.fixture
def without_pyopencl(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """pyopencl unimportable, as where loopty's ``opencl`` extra is not installed.

    CI installs no pyopencl, and a test of what loopty says without it checks
    something else where it is installed (#179). A ``None`` in
    ``sys.modules`` makes ``import pyopencl`` fail and
    ``importlib.util.find_spec`` find nothing, and
    :func:`loopty.backends.lower.pyopencl_installed`, which keeps its answer, is asked
    again here and after the test.
    """
    from loopty.backends import lower

    monkeypatch.setitem(sys.modules, "pyopencl", None)
    lower.pyopencl_installed.cache_clear()
    yield
    lower.pyopencl_installed.cache_clear()


@pytest.fixture
def plain_opencl(monkeypatch):
    """loopy's plain OpenCL target in place of the pyopencl one; loopy itself.

    ``lower.target_for("opencl")`` builds loopy's PyOpenCL target, which
    cannot be built without pyopencl, and CI has neither pyopencl nor a
    device. Code generation is all a buildability test asks of the target,
    and the plain one generates the same OpenCL C.
    """
    lp = pytest.importorskip("loopy")
    from loopty.backends import lower

    plain = lower.target_for
    monkeypatch.setattr(
        lower,
        "target_for",
        lambda target="c": lp.OpenCLTarget() if target == "opencl" else plain(target),
    )
    return lp
