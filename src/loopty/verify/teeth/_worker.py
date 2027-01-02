"""The child process that checks a file under each change, one at a time.

Run as ``python -m loopty.verify.teeth._worker SPEC FIRST``. It prints one line of
JSON for the file as it is, and one for each task from ``FIRST`` on. A process of its
own means that a change which never ends can be stopped, and that nothing a changed
file does at import reaches the caller. The file on disk is never written.
"""

from __future__ import annotations

import contextlib
import faulthandler
import importlib.machinery
import inspect
import json
import linecache
import os
import sys
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import Any

from lanky.ledger import Status

__all__ = ["check_file", "main", "reading_as"]

_POSTS = ("postcondition", "real-postcondition", "binary64-postcondition")


@contextlib.contextmanager
def reading_as(path: Path, source: str) -> Iterator[list[Path]]:
    """Have an import of ``path``, and whoever asks for its lines, read ``source``.

    Gives a list that names the file once its text was compiled. An import that never
    reads ``source`` would check the file as it is, and find no claim with teeth.
    """
    loader = importlib.machinery.SourceFileLoader
    plain = {
        name: getattr(loader, name)
        for name in ("path_stats", "get_data", "source_to_code")
    }
    found = path.stat()
    name = str(path)
    # with the size and time of the file, so that linecache keeps the entry
    lines = (found.st_size, found.st_mtime, source.splitlines(True), name)
    read: list[Path] = []

    def path_stats(self: Any, file: str) -> Any:
        if Path(file).resolve() == path:
            raise OSError("a changed file has no compiled copy")
        return plain["path_stats"](self, file)

    def get_data(self: Any, file: str) -> bytes:
        if Path(file).resolve() == path:
            return source.encode()
        return plain["get_data"](self, file)

    def source_to_code(self: Any, *args: Any, **options: Any) -> Any:
        code = plain["source_to_code"](self, *args, **options)
        if Path(self.path).resolve() == path:
            linecache.cache[name] = lines
            read.append(path)
        return code

    own = {name: vars(loader).get(name) for name in plain}
    for patched in (path_stats, get_data, source_to_code):
        setattr(loader, patched.__name__, patched)
    try:
        yield read
    finally:
        for name_, was in own.items():
            if was is None:
                delattr(loader, name_)
            else:
                setattr(loader, name_, was)
        linecache.cache.pop(name, None)


def check_file(
    path: Path,
    source: str,
    kernels: Collection[str],
    tests: Collection[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the named kernels and tests of ``source`` say, and the kernels by name."""
    from lanky.check import establish, import_path
    from lanky.plugins import registry

    from loopty.ir.kernel import Kernel, kernel_theory
    from loopty.ir.trace import TraceError

    said: dict[str, Any] = {"facts": {}, "posts": {}, "tests": {}, "unread": {}}
    module = None
    with registry.collecting() as decorated:
        try:
            module = import_path(path)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - the change did this
            said["import"] = _told(exc)
            # a step Loopty refuses, and not a spelling it cannot read
            ours = type(exc).__module__.partition(".")[0] == "loopty"
            said["refused"] = ours and not isinstance(exc, TraceError)
    found: dict[str, Any] = {}
    for obj in decorated:
        if isinstance(obj, Kernel) and obj.__name__ in kernels:
            if Path(obj.fn.__code__.co_filename).resolve() == path:
                found[obj.__name__] = obj
    for name, kernel in found.items():
        try:
            facts = [establish(fact) for fact in kernel_theory.facts(kernel)]
            _ = kernel.term
        except Exception as exc:  # noqa: BLE001 - said, and nothing is judged by it
            said["unread"][name] = _told(exc)
            continue
        for fact in facts:
            why = str(
                fact.provenance.get("reason")
                or fact.provenance.get("counterexample")
                or fact.statement
            ).partition("\n")[0]
            if fact.kind == "trace" and fact.status is Status.REFUTED:
                said["unread"][name] = why
            elif fact.kind in _POSTS:
                post = said["posts"].setdefault(name, {})
                post[fact.id] = [fact.status.value, why]
            else:
                said["facts"][fact.id] = [fact.status.value, fact.statement]
    for name in tests:
        test = getattr(module, name, None)
        if callable(test):
            said["tests"][name] = _failure_of(test)
    return said, found


def _told(exc: BaseException) -> str:
    text = str(exc).strip().partition("\n")[0]
    if len(text) > 120:
        text = text[:117] + "..."
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _failure_of(test: Any) -> str:
    """What a reference test raised, or the empty string."""
    parameters = inspect.signature(test).parameters.values()
    if any(parameter.default is parameter.empty for parameter in parameters):
        return "takes arguments"
    try:
        test()
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # noqa: BLE001 - pytest's failures are no Exception
        return "skipped" if type(exc).__name__ == "Skipped" else _told(exc)
    return ""


def _compared(before: Any, after: Any) -> dict[str, Any]:
    """Whether a changed kernel computes what it did, on drawn inputs."""
    from loopty.verify.same_values import compare

    if repr(before.term.params) != repr(after.term.params):
        return {"differs": True, "why": "its arguments have other types"}
    try:
        seen = compare(before.term, after.term)
    except Exception as exc:  # noqa: BLE001 - said, and counted for neither
        return {"differs": None, "why": _told(exc)}
    if not seen.runs:
        return {"differs": None, "why": f"its results were not compared: {seen.reason}"}
    if not seen.agree:
        return {"differs": True, "why": "its result differs on a drawn input"}
    if seen.worst:
        why = f"its results differ by {seen.worst:.1e}, as roundoff may"
        return {"differs": False, "why": why}
    return {"differs": False, "why": "its results agree on the drawn inputs"}


def _must_have(read: list[Path]) -> None:
    if not read:
        raise RuntimeError("the import did not read the text it was given")


def main(argv: list[str]) -> int:
    """Answer each task of the spec named in ``argv``, a line of JSON for each."""
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    sys.path[:] = spec["path"]
    # answers go out on a copy of stdout, and what the file prints goes nowhere
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)

    def answer(said: dict[str, Any]) -> None:
        answers.write(json.dumps(said, default=str) + "\n")
        answers.flush()

    import lanky.oracles  # noqa: F401 - registers the built-in oracles
    from lanky.check import oracle_env
    from lanky.plugins import registry

    registry.load_entry_points()
    path = Path(spec["file"])
    with oracle_env(no_lean=True):
        with reading_as(path, spec["source"]) as read:
            plain, before = check_file(
                path, spec["source"], spec["kernels"], spec["tests"]
            )
        _must_have(read)
        answer(plain)
        for task in spec["tasks"][int(argv[1]) :]:
            # the caller stops a slow task; if the caller is gone, this does
            faulthandler.dump_traceback_later(spec["seconds"] + 10, exit=True)
            source = task["source"]
            with reading_as(path, source) as read:
                said, after = check_file(path, source, task["kernels"], task["tests"])
                if not task["schedule"]:
                    said["compared"] = {
                        name: _compared(before[name], kernel)
                        for name, kernel in after.items()
                        if name in before and name not in said["unread"]
                    }
            _must_have(read)
            answer(said)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
