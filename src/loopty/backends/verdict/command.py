"""``loopty verdict``: verdict files by name or by folder, printed or compared."""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loopty.backends.verdict.compare import compare
from loopty.backends.verdict.record import SUFFIX, Verdict, VerdictError, read

__all__ = ["add_parser", "against", "found", "run"]


def found(name: str | Path, *, its_build: bool = True) -> dict[str, Verdict]:
    """The verdicts ``name`` stands for, by their name.

    ``name`` is a file, a file without its suffix, or a folder, whose own files are
    read and not those of the folders in it. With ``its_build`` the files next to a
    verdict have to be those it was written with.
    """
    path = Path(name)
    beside = path.with_name(path.name + SUFFIX)
    if path.is_dir():
        files = sorted(path.glob(f"*{SUFFIX}"))
        if not files:
            raise VerdictError(f"there is no *{SUFFIX} file in {path}")
    elif path.is_file() and path.name.endswith(SUFFIX):
        files = [path]
    elif beside.is_file():
        files = [beside]
    else:
        raise VerdictError(f"there is no {beside}, and no folder {path}")
    out = {}
    for file in files:
        verdict = read(file)
        if its_build:
            _same_build(file, verdict)
        out[file.name.removesuffix(SUFFIX)] = verdict
    return out


def _same_build(file: Path, verdict: Verdict) -> None:
    """Refuse a verdict next to files of another build."""
    for name, digest in sorted(verdict.outputs.items()):
        output = file.parent / name
        if Path(name).name != name or not output.is_file():
            continue
        if hashlib.sha256(output.read_bytes()).hexdigest() != digest:
            raise VerdictError(
                f"{file} is not about the {name} beside it, which is from another "
                "build. Build both again"
            )


def against(
    old: Mapping[str, Verdict],
    new: Mapping[str, Verdict],
    *,
    same_tools: bool = False,
) -> tuple[str, bool]:
    """What changed from ``old`` to ``new`` as text, and whether it is weaker.

    One file is compared with one file, whatever they are called. In two folders
    every verdict needs its partner of the same name.
    """
    if len(old) == len(new) == 1:
        pairs = [(*new, next(iter(old.values())), next(iter(new.values())))]
    else:
        pairs = [
            (name, old.get(name), new.get(name)) for name in sorted({*old, *new})
        ]
    out, weaker = [], False
    for name, before, after in pairs:
        if before is None or after is None:
            out.append(
                f"{name}: {'nothing to compare it with' if after else 'not built'}"
            )
            weaker = True
            continue
        changes = compare(before, after, same_tools=same_tools)
        worse = any(each.weaker for each in changes)
        weaker |= worse
        said = "weaker" if worse else "as strong" if changes else "the same"
        out.append(f"{name}: {said}")
        out += [f"  {each}" for each in changes]
    return "\n".join(out), weaker


def add_parser(verbs: Any) -> None:
    """Register ``verdict`` among the verbs of the ``loopty`` command."""
    parser = verbs.add_parser(
        "verdict", help="print what a build assumes, trusts and has checked"
    )
    parser.add_argument(
        "name",
        help="a .verdict.json file, its name without the suffix, or a folder of them",
    )
    parser.add_argument(
        "--against",
        metavar="OLD",
        help="compare with this file or folder instead, and exit with 1 where the "
        "new verdict is weaker",
    )
    parser.add_argument(
        "--same-tools",
        action="store_true",
        help="with --against, also fail on another compiler, version or flag",
    )


def run(args: argparse.Namespace) -> int:
    """Print a verdict, or compare it with an earlier one."""
    try:
        new = found(args.name)
        if args.against is None:
            print("\n\n".join(str(each) for each in new.values()))
            return 0
        text, weaker = against(
            found(args.against, its_build=False), new, same_tools=args.same_tools
        )
    except VerdictError as exc:
        print(f"loopty verdict: {exc}", file=sys.stderr)
        return 2
    print(text)
    return int(weaker)
