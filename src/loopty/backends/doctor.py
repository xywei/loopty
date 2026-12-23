"""``loopty doctor``: do the compilers and drivers here give right numbers?

It tries every program of :data:`~loopty.backends.known_faults.KNOWN_FAULTS` on every
C compiler, WebAssembly toolchain and OpenCL device that loopty can use. It always
tries again, and a build uses what it finds.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from loopty import __version__
from loopty.backends import known_faults
from loopty.backends.known_faults import KNOWN_FAULTS, Finding

__all__ = ["Tool", "as_json", "footer", "is_ok", "line", "tools"]


@dataclass(frozen=True)
class Tool:
    """A compiler or a device here, and what the checks found."""

    #: ``"c"``, ``"wasm"``, ``"opencl"`` or ``"cuda"``.
    target: str
    name: str
    #: :attr:`~loopty.backends.known_faults.KnownFault.kinds`.
    kind: str = ""
    path: str = ""
    found: tuple[Finding, ...] = ()
    #: Why there is nothing to say about it, or what else to know.
    note: str = ""

    @property
    def wrong(self) -> list[Finding]:
        """The faults that a build here would hit."""
        return [f for f in self.found if _shows(f) and not self._is_avoided(f)]

    @property
    def avoided(self) -> list[Finding]:
        return [f for f in self.found if _shows(f) and self._is_avoided(f)]

    @property
    def unknown(self) -> list[Finding]:
        """The checks that did not come to an end."""
        return [f for f in self.found if not _shows(f) and f.outcome.state != "right"]

    @property
    def verdict(self) -> str:
        """``"good"``, ``"workaround"``, ``"wrong"``, ``"unknown"`` or
        ``"not checked"``.
        """
        if not self.found:
            return "not checked"
        if self.wrong:
            return "wrong"
        if self.unknown:
            return "unknown"
        return "workaround" if self.avoided else "good"

    def _is_avoided(self, finding: Finding) -> bool:
        # A build uses the workaround only on the kinds that the entry names.
        return not finding.is_refused and self.kind in finding.fault.kinds


def _shows(finding: Finding) -> bool:
    return finding.outcome.state in ("wrong", "crashed")


# {{{ what is here


def _version_number(line: str) -> str:
    """``13.3.0`` of ``gcc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0``."""
    number = re.search(r"\d+(\.\d+)+", re.sub(r"\([^)]*\)", "", line))
    return number[0] if number else ""


def _c_compilers() -> Iterator[Tool]:
    from loopty.backends.disk_cache import compiler_identity
    from loopty.backends.toolchain import compiler_kind

    asked = [(name, os.environ.get(name)) for name in ("LOOPTY_CC", "CC")]
    names = [(value, name) for name, value in asked if value]
    seen = set()
    for program, variable in [*names, ("gcc", ""), ("clang", ""), ("cc", "")]:
        path = shutil.which(program)
        if path is None:
            if variable:
                note = f"{variable} is set to it, and it is not there."
                yield Tool("c", program, note=note)
            continue
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        version = compiler_identity(path)[1]
        kind = compiler_kind(version)
        name = f"{kind} {_version_number(version)}".strip()
        found = known_faults.examine_c_compiler(path, again=True)
        yield Tool("c", f"{name}, {path}", kind, path, found)
    if not seen:
        yield Tool(
            "c", "C compiler", note="none here. Install gcc or clang for target='c'."
        )


def _wasm_toolchain() -> Tool | None:
    from loopty.backends import wasm
    from loopty.backends.disk_cache import compiler_identity

    here = wasm.detect_wasm_toolchain()
    if here is None:
        return None
    _, found = wasm.examine_wasm_toolchain(here, again=True)
    if here.kind == "zig":
        name = "zig"
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            said = known_faults.limited_run([here.compiler, "version"], timeout=10)
            name = f"zig {said.stdout.strip()}"
    else:
        program = here.kind.partition("+")[0]
        name = f"{program} {_version_number(compiler_identity(here.compiler)[1])}"
    runtime = wasm.detect_wasm_runtime()
    note = "" if runtime else "Nothing here runs a module, so loopty read it."
    title = f"{name.strip()} for WebAssembly"
    return Tool("wasm", title, "clang", here.compiler, found, note)


def _opencl_devices() -> Iterator[Tool]:
    from importlib.util import find_spec

    if find_spec("pyopencl") is None:
        return
    devices, state = known_faults.opencl_devices()
    for device in devices:
        if not device.has_doubles:
            note = "it has no double precision, which the checks need."
            yield Tool("opencl", device.title, device.kind, note=note)
            continue
        found = known_faults.examine_opencl_device(device, again=True)
        yield Tool("opencl", device.title, device.kind, found=found)
    if state != "done":
        how = "does not answer" if state == "timed out" else "crashes"
        yield Tool(
            "opencl",
            "OpenCL",
            note=f"a driver {how} when it is asked for its devices. `clinfo` shows "
            "which one it is.",
        )
    elif not devices:
        yield Tool(
            "opencl",
            "OpenCL",
            note="no device here. For one on the CPU: pip install 'pyopencl[pocl]'.",
        )


def tools() -> Iterator[Tool]:
    """Each compiler and device that loopty can use here, as soon as it is tried."""
    yield from _c_compilers()
    if (wasm := _wasm_toolchain()) is not None:
        yield wasm
    yield from _opencl_devices()
    if (nvcc := shutil.which("nvcc")) is not None:
        note = "loopty has no check for it yet."
        yield Tool("cuda", f"nvcc, {nvcc}", path=nvcc, note=note)


# }}}


# {{{ what it says


def _named(found: Sequence[Finding]) -> str:
    return ", ".join(f"{f.fault.name}, #{f.fault.issue}" for f in found)


_ENDED = {
    "timed out": "did not finish",
    "not run": "made a program that this machine cannot run",
    "not built": "did not build",
}


def advice(tool: Tool) -> str:
    """What to do about a tool that is wrong. Empty for the others."""
    if not tool.wrong:
        return ""
    fault = tool.wrong[0].fault
    if tool.kind in fault.kinds:
        if fault.otherwise:
            return fault.otherwise
        return known_faults._what_to_do(fault, tool.path)
    other = {
        "c": "Set CC to another compiler",
        "wasm": "Use another WebAssembly toolchain",
        "opencl": "Use target='c' or another OpenCL device",
    }[tool.target]
    return (
        f"{other}. loopty did not know this of {tool.name}. Please say so "
        f"on {known_faults._issue(fault)}."
    )


def summary(tool: Tool) -> str:
    """The words after the name of the tool."""
    if not tool.found:
        return f"not checked: {tool.note}"
    tried = f"{len(tool.found)} check" + "s" * (len(tool.found) > 1)
    if tool.wrong:
        crashed = all(f.outcome.state == "crashed" for f in tool.wrong)
        what = "crashes" if crashed else "wrong numbers"
        text = f"{what} in {len(tool.wrong)} of {tried} ({_named(tool.wrong)})."
        text += f" {advice(tool)}"
    elif tool.unknown:
        states = dict.fromkeys(_ENDED[f.outcome.state] for f in tool.unknown)
        text = f"not known: {len(tool.unknown)} of {tried} {' or '.join(states)}."
    elif tool.avoided:
        text = f"good, with a workaround that loopty uses ({_named(tool.avoided)})"
    else:
        text = "good"
    return f"{text.rstrip('.')}. {tool.note}" if tool.note else text


def line(tool: Tool) -> str:
    return f"{tool.name:<30}  {summary(tool)}"


def footer() -> str:
    count = len(KNOWN_FAULTS)
    return (
        f"good: has none of the {count} faults loopty knows of such tools. That does "
        "not prove that it has no others."
    )


def as_json(found: Sequence[Tool]) -> str:
    def one(finding: Finding) -> dict[str, Any]:
        return {
            "name": finding.fault.name,
            "issue": known_faults._issue(finding.fault),
            "state": finding.outcome.state,
            "numbers": finding.outcome.numbers,
            "expected": finding.fault.expected,
            "build": finding.build,
            "workaround": finding.fault.workaround,
            "with_workaround": finding.avoided and finding.avoided.state,
        }

    record = {
        "loopty": __version__,
        "ok": is_ok(found),
        "tools": [
            {
                "target": tool.target,
                "name": tool.name,
                "path": tool.path,
                "verdict": tool.verdict,
                "says": summary(tool),
                "checks": [one(finding) for finding in tool.found],
            }
            for tool in found
        ],
    }
    return json.dumps(record, indent=2)


def is_ok(found: Sequence[Tool]) -> bool:
    return all(tool.verdict != "wrong" for tool in found)


# }}}
