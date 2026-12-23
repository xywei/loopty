"""The module paths of 0.15.0 still import, warn, and give the module that moved.

Remove this file with ``_MOVED`` and ``_MovedModules`` in ``src/loopty/__init__.py``.
"""

from __future__ import annotations

import importlib
import importlib.util
import pickle
import subprocess
import sys
import tomllib
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest

import loopty
from loopty import _EXPORTS, _MOVED, _MOVED_UNTIL

#: Every way to name a moved module, each on line 2 of the calling file.
SPELLINGS = {
    "import": "\nimport loopty.{0}\ngot = __import__('sys').modules['loopty.{0}']",
    "from-module": "\nfrom loopty.{0} import __name__ as _\n"
    "got = __import__('sys').modules['loopty.{0}']",
    "import_module": "import importlib\ngot = importlib.import_module('loopty.{0}')",
    "from-loopty": "\nfrom loopty import {0} as got",
    "attribute": "import loopty\ngot = loopty.{0}",
}


def _forget() -> None:
    """Undo every import by an old path that this process has made."""
    for path in list(sys.modules):
        root, _, rest = path.partition(".")
        if root == "loopty" and rest.partition(".")[0] in _MOVED:
            del sys.modules[path]
    for name in _MOVED.keys() - _EXPORTS.keys():
        vars(loopty).pop(name, None)


@pytest.fixture(autouse=True)
def _fresh() -> Iterator[None]:
    _forget()
    yield
    _forget()


def _run(source: str) -> tuple[object, list[warnings.WarningMessage]]:
    """What ``got`` is after ``source``, and the warnings on the way."""
    scope: dict[str, object] = {"__name__": "caller"}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        exec(compile(source, "caller.py", "exec"), scope)
    return scope["got"], [w for w in seen if "the old path" in str(w.message)]


def _python(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True)


def test_the_aliases_go_in_the_release_they_name() -> None:
    project = Path(__file__).parents[1] / "pyproject.toml"
    declared = tomllib.loads(project.read_text())["project"]["version"]
    for version in (declared, loopty.__version__):
        now, until = (
            tuple(int(part) for part in text.split(".")[:2])
            for text in (version, _MOVED_UNTIL)
        )
        assert now < until, (
            f"loopty {version} drops the old module paths: delete _MOVED, "
            "_MOVED_UNTIL and _MovedModules in src/loopty/__init__.py, and this file"
        )


@pytest.mark.parametrize("name", sorted(_MOVED))
def test_every_target_exists_and_no_old_module_is_left(name: str) -> None:
    assert importlib.util.find_spec(_MOVED[name]) is not None
    root = Path(loopty.__file__).parent
    assert not (root / name).exists()
    assert not (root / f"{name}.py").exists()


@pytest.mark.parametrize("spelling", SPELLINGS)
@pytest.mark.parametrize("name", sorted(_MOVED))
def test_an_old_path_is_the_new_module_and_warns_once(name: str, spelling: str) -> None:
    source = SPELLINGS[spelling].format(name)
    new = importlib.import_module(_MOVED[name])
    spec = new.__spec__
    if name in _EXPORTS and spelling in ("from-loopty", "attribute"):
        # ``loopty.kernel`` is the decorator, as in 0.15.0.
        got, seen = _run(source)
        assert got is getattr(new, name)
        assert not seen
        return

    got, seen = _run(source)
    assert got is new
    assert new.__spec__ is spec
    assert new.__name__ == _MOVED[name]
    assert [(w.category, w.filename, w.lineno) for w in seen] == [
        (DeprecationWarning, "caller.py", 2)
    ]
    assert str(seen[0].message) == (
        f"loopty.{name} is now {_MOVED[name]}; "
        f"the old path stops working in loopty {_MOVED_UNTIL}"
    )

    again, seen = _run(source)
    assert again is new
    assert not seen


def test_importing_an_old_module_leaves_the_exported_function() -> None:
    kernel = loopty.kernel
    _run("import loopty.kernel\ngot = None")
    assert loopty.kernel is kernel
    assert callable(kernel)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("loopty.tools.bench", "loopty.perf.tools.bench"),
        ("loopty.cuda.hw_layout", "loopty.backends.cuda.hw_layout"),
        (
            "loopty.proofs.pipeline_protocol",
            "loopty.verify.proofs.pipeline_protocol",
        ),
    ],
)
def test_a_submodule_of_a_moved_package_is_no_second_copy(old: str, new: str) -> None:
    got, seen = _run(f"import importlib\ngot = importlib.import_module({old!r})")
    assert got is importlib.import_module(new)
    # The package has an old path of its own, and is imported first.
    assert [str(w.message).split(";")[0] for w in seen] == [
        f"{old.rpartition('.')[0]} is now {new.rpartition('.')[0]}",
        f"{old} is now {new}",
    ]
    assert {(w.filename, w.lineno) for w in seen} == {("caller.py", 2)}


def test_what_never_existed_is_not_found_by_its_old_name() -> None:
    with pytest.raises(ModuleNotFoundError, match=r"loopty\.nothing"):
        importlib.import_module("loopty.nothing")
    with (
        pytest.warns(DeprecationWarning, match=r"loopty\.tools is now"),
        pytest.raises(ModuleNotFoundError, match=r"loopty\.tools\.nothing"),
    ):
        importlib.import_module("loopty.tools.nothing")


def test_find_spec_finds_an_old_path_without_a_warning() -> None:
    # Warnings are errors here (pyproject.toml).
    spec = importlib.util.find_spec("loopty.executor")
    assert spec is not None
    assert spec.name == "loopty.executor"
    assert spec.origin == importlib.import_module("loopty.backends.executor").__file__
    assert "loopty.executor" not in sys.modules


def test_a_pickle_that_names_an_old_path_loads() -> None:
    from loopty.ir.term import Term

    with pytest.warns(DeprecationWarning, match=r"loopty\.term is now"):
        assert pickle.loads(b"cloopty.term\nTerm\n.") is Term


def test_patching_by_the_old_path_patches_the_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loopty.backends import executor

    with pytest.warns(DeprecationWarning, match=r"loopty\.executor is now"):
        monkeypatch.setattr("loopty.executor.emit_code", None)
    assert executor.emit_code is None


def test_reload_reloads_the_module_that_moved() -> None:
    # In a process of its own: a reloaded module has new classes.
    done = _python(
        "-c",
        "import importlib, sys, loopty, loopty.hooks as old\n"
        "import loopty.backends.hooks as new\n"
        "before = new.PerformanceWarning\n"
        "assert importlib.reload(old) is new is sys.modules['loopty.hooks']\n"
        "assert new.PerformanceWarning is not before\n"
        "importlib.reload(loopty)\n"
        "names = [getattr(f, '__name__', '') for f in sys.meta_path]\n"
        "assert names.count('_MovedModules') == 1\n"
        "import loopty.xp, loopty.ir.xp\n"
        "assert sys.modules['loopty.xp'] is loopty.ir.xp\n",
    )
    assert done.returncode == 0, done.stderr


def test_with_warnings_as_errors_the_import_fails_and_says_where_to_go() -> None:
    for line in ("import loopty.executor", "from loopty import executor"):
        done = _python("-W", "error::DeprecationWarning:__main__", "-c", line)
        assert done.returncode != 0
        assert "loopty.executor is now loopty.backends.executor" in done.stderr
    # And fails again, rather than leave half an import behind.
    done = _python(
        "-W",
        "error::DeprecationWarning:__main__",
        "-c",
        "import sys\n"
        "for _ in range(2):\n"
        "    try:\n"
        "        import loopty.executor\n"
        "    except DeprecationWarning:\n"
        "        assert 'loopty.executor' not in sys.modules\n"
        "    else:\n"
        "        raise SystemExit('imported')\n",
    )
    assert done.returncode == 0, done.stderr


def test_import_loopty_loads_no_moved_module() -> None:
    done = _python(
        "-X",
        "importtime",
        "-c",
        "import loopty, sys\n"
        "print([m for m in sys.modules if m.startswith('loopty.')])",
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
