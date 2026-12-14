"""The compiled-artifact check: what the C build of a schedule actually does.

The design idea. A schedule's facts are about its term, and the term is
lowered to C and compiled. A property that holds of the term can be broken
by the compiler: a sum the term keeps in source order, reassociated by a
vectorizer; a product and a sum the kernel keeps apart, fused into one
multiply-add; a library function replaced by a vector or finite-only
variant. Proof-gated systems that verify down to machine code (Selune is
one) found exactly this: a property proved of the source and broken by the
compiler, caught only by reading its intermediate code and its machine
code. :func:`artifact_facts` reads them.

*What it reads.* The schedule is compiled on its example inputs as the
executor compiles it, and the shared library loaded for the call, its
source and its kernel symbol are found in loopy's executor. The same source
is built again in a scratch directory with the identical command and a dump
option: GCC's optimized GIMPLE (``-fdump-tree-optimized``), or clang's LLVM
IR (``-S -emit-llvm``). The rebuilt kernel symbol's machine code is compared
with the loaded one's, so that the dump is bound to the build that runs;
where they differ, the check declines. Then, in the kernel's function only:

* a floating reduction GCC reassociates (``.REDUC_PLUS``, ``REDUC_PLUS_EXPR``,
  ``.REDUC_FMAX``, ``.REDUC_FMIN``; ``.FOLD_LEFT_PLUS`` keeps the order and
  is allowed), or an LLVM ``fadd``, ``fsub``, ``fmul`` or vector reduction
  carrying ``reassoc`` or ``fast``;
* a fused multiply-add: GCC's ``.FMA``, ``.FMS``, ``.FNMA``, ``.FNMS``,
  LLVM's ``llvm.fmuladd``, ``llvm.fma`` or a ``contract`` flag, and in the
  machine code of the kernel symbol the x86-64 ``vfmadd``, ``vfmsub``,
  ``vfnmadd``, ``vfnmsub`` and the AArch64 ``fmadd``, ``fmsub``,
  ``fnmadd``, ``fnmsub``, ``fmla``, ``fmls`` (a call into the C library is
  outside the symbol);
* the effective flags, ``-Q --help=optimizers`` under the command (GCC):
  ``-fassociative-math``, ``-freciprocal-math``,
  ``-funsafe-math-optimizations`` or ``-ffinite-math-only`` enabled, or
  ``-ffp-contract=fast`` where the kernel pins contraction off;
* the imports, ``nm -D --undefined-only``: a ``*_finite`` variant or a
  vector variant (``_ZGV*``) of a library function.

*What it states.* One fact of kind ``compiled-artifact``: the build keeps
every exact accumulation in source order (where the kernel has one), fuses
no multiply-add (where the kernel pins contraction off), enables no unsafe
floating-point optimization, and calls the library functions it names in
their scalar, IEEE form; a function the build computes in its own code, as
``sqrt`` is an instruction where a call sets no ``errno``, is named apart
and not said to be called. ``decided`` by ``loopty-artifact`` at the trust
class of a decision procedure for the fragment it reads, resting on one
``assumed`` fact about the compilers: GCC reassociates floating-point
operations only under ``-fassociative-math`` and LLVM only where an
instruction carries ``reassoc``, and neither fuses where its intermediate
code shows no fused operation. ``refuted`` with the offending line as the
witness. ``assumed`` where it declines: an OpenCL build, whose device
compiler is not read in this pass; a build loopy's executor does not expose;
a dump that cannot be bound to the build; a reassociating construct in a
kernel that also has an accumulation allowed to reassociate, which this
check cannot attribute.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from lanky.ledger import Fact, Status, fact_id

__all__ = [
    "KIND",
    "artifact_facts",
    "assumption_fact",
    "scan_gimple",
    "scan_llvm",
    "scan_machine_code",
]

#: The kind of the fact this module states.
KIND = "compiled-artifact"

#: Flags appended to the rebuild that binds the dump to the loaded library,
#: and to nothing else: a test sets it to show a rebuild that does not match.
_REBUILD_EXTRA: tuple[str, ...] = ()

#: GIMPLE internal functions and codes that reassociate a floating reduction.
_GIMPLE_REASSOCIATING = (".REDUC_PLUS", "REDUC_PLUS_EXPR", ".REDUC_FMAX", ".REDUC_FMIN")

#: GIMPLE internal functions that are fused multiply-adds.
_GIMPLE_FUSED = (".FMA (", ".FMS (", ".FNMA (", ".FNMS (")

#: Machine instructions that are fused multiply-adds.
_MACHINE_FUSED = re.compile(
    r"\b(v?fn?madd\w*|v?fn?msub\w*|fmla\w*|fmls\w*)\b", re.IGNORECASE
)

#: Optimizations that make floating-point arithmetic other than IEEE's.
_UNSAFE = (
    "-fassociative-math",
    "-freciprocal-math",
    "-funsafe-math-optimizations",
    "-ffinite-math-only",
)


# {{{ scans


def _function_blocks(text: str, start: re.Pattern[str], end: Any) -> str | None:
    """The lines of every function ``start`` matches the header of, or ``None``."""
    out: list[str] = []
    inside = False
    for line in text.splitlines():
        if start.search(line):
            inside = True
            out.append(line)
            continue
        if inside and end(line):
            inside = False
            continue
        if inside:
            out.append(line)
    return "\n".join(out) if out else None


def gimple_function(dump: str, symbol: str) -> str | None:
    """``symbol``'s function in GCC's optimized GIMPLE dump, and its clones.

    A part GCC splits out of it, ``symbol.part.0``, or a clone of it, is
    read with it: the code moved there is the kernel's too.
    """
    name = re.escape(symbol)
    return _function_blocks(
        dump,
        re.compile(rf"^;; Function {name}(\.[\w.]+)?\b"),
        lambda line: line.startswith(";; Function "),
    )


def llvm_function(ir: str, symbol: str) -> str | None:
    """``symbol``'s definition in LLVM IR text, and its clones."""
    name = re.escape(symbol)
    return _function_blocks(
        ir,
        re.compile(rf"^define\b.*@{name}(\.[\w.]+)?\("),
        lambda line: line.startswith("}"),
    )


def _declared_types(block: str) -> dict[str, str]:
    """Each variable a GIMPLE function declares, with its type."""
    out = {}
    for line in block.splitlines():
        found = re.match(r"^\s+(.+?)\s+([\w.]+);\s*$", line)
        if found and "=" not in line:
            out[found.group(2)] = found.group(1)
    return out


def scan_gimple(block: str) -> tuple[list[str], list[str]]:
    """The reassociating reductions and the fused multiply-adds of a GIMPLE function.

    A reduction is counted where its operand is declared floating, or where
    its type is not found (a construct of unknown type is not assumed
    harmless).
    """
    types = _declared_types(block)
    reassociating = []
    fused = []
    for line in block.splitlines():
        text = line.strip()
        if any(name in text for name in _GIMPLE_REASSOCIATING):
            operand = re.search(r"\(([\w.]+)\)", text)
            declared = types.get(operand.group(1), "") if operand else ""
            if not declared or re.search(r"double|float|_Float", declared):
                reassociating.append(text)
        if any(name in text for name in _GIMPLE_FUSED):
            fused.append(text)
    return reassociating, fused


def scan_llvm(block: str) -> tuple[list[str], list[str]]:
    """The reassociating operations, and the fused or fusable ones, of LLVM IR."""
    reassociating = []
    fused = []
    for line in block.splitlines():
        text = line.strip()
        floating = re.search(r"\b(fadd|fsub|fmul|fdiv)\b", text) or (
            "llvm.vector.reduce.fadd" in text or "llvm.vector.reduce.fmul" in text
        )
        if floating and re.search(r"\b(reassoc|fast)\b", text):
            reassociating.append(text)
        if "llvm.fmuladd" in text or "llvm.fma" in text:
            fused.append(text)
        elif floating and re.search(r"\bcontract\b", text):
            fused.append(text)
    return reassociating, fused


def scan_machine_code(disassembly: str) -> list[str]:
    """The fused multiply-add instructions of a symbol's disassembly."""
    found = []
    for line in disassembly.splitlines():
        parts = line.split("\t")
        instruction = parts[-1] if len(parts) > 1 else line
        if _MACHINE_FUSED.search(instruction):
            found.append(line.strip())
    return found


def unsafe_flags(report: str, contraction_off: bool) -> list[str]:
    """The unsafe optimizations ``-Q --help=optimizers`` reports enabled."""
    found = []
    for line in report.splitlines():
        text = line.strip()
        for flag in _UNSAFE:
            if text.startswith(flag) and "[enabled]" in text:
                found.append(text)
        if contraction_off and text.startswith("-ffp-contract"):
            value = text.split()[-1]
            if value == "fast":
                found.append(text)
    return found


def unsafe_flags_given(flags: Sequence[str], contraction_off: bool) -> list[str]:
    """The unsafe optimizations a command line asks for, where no report is read."""
    found = []
    for flag in flags:
        if flag in ("-ffast-math", "-Ofast") or flag in _UNSAFE:
            found.append(flag)
        if contraction_off and flag == "-ffp-contract=fast":
            found.append(flag)
    return found


def bad_imports(symbols: Sequence[str]) -> list[str]:
    """Imports of a finite-only or a vector variant of a library function."""
    return [
        name
        for name in symbols
        if name.split("@", 1)[0].endswith("_finite") or name.startswith("_ZGV")
    ]


# }}}


# {{{ running tools


def _run(command: Sequence[str], *, cwd: str | None = None) -> tuple[int, str, str]:
    try:
        done = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            cwd=cwd,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)
    return done.returncode, done.stdout, done.stderr


def disassembly(library: str, symbol: str) -> str | None:
    """The instruction lines of ``symbol`` in ``library``, and of its clones.

    Addresses and bytes are kept, so that two libraries built alike give the
    same text; a part the compiler split out of the symbol
    (``symbol.part.0``, a local symbol) is read with it.
    """
    code, out, _err = _run(["objdump", "-d", library])
    if code != 0:
        return None
    header = re.compile(rf"^[0-9a-f]+ <{re.escape(symbol)}(\.[\w.]+)?>:")
    block: list[str] = []
    inside = False
    for line in out.splitlines():
        if header.match(line):
            inside = True
            block.append(line)
            continue
        if inside and not line.strip():
            inside = False
            continue
        if inside:
            block.append(line)
    return "\n".join(block) if block else None


def imports(library: str) -> list[str] | None:
    code, out, _err = _run(["nm", "-D", "--undefined-only", library])
    if code != 0:
        return None
    return sorted({line.split()[-1] for line in out.splitlines() if line.split()})


def _sha256(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


# }}}


# {{{ the build


@dataclass
class Build:
    """What the check found of one build, and how."""

    compiler: str = ""
    version: str = ""
    command: list[str] = field(default_factory=list)
    link: list[str] = field(default_factory=list)
    libraries: list[str] = field(default_factory=list)
    library: str = ""
    symbols: list[str] = field(default_factory=list)
    code: str = ""
    declined: str | None = None


def loaded_build(schedule: Any, arguments: Mapping[str, Any]) -> Build:
    """Read the exact library that handled a checked call on private inputs."""
    from loopty.executor import LoopyExecutor, _copy
    from loopty.toolchain import compiler_kind

    class Capture(LoopyExecutor):
        def _run_c(self, executor, lowering, call):
            self.executor = executor
            self.arguments = call
            return super()._run_c(executor, lowering, call)

    capture = Capture(target="c")
    capture.run(schedule, **{name: _copy(value) for name, value in arguments.items()})
    build = Build()
    executor = capture.executor
    try:
        info = executor.translation_unit_info(executor.arg_to_dtype(capture.arguments))
        options = list(executor.t_unit.default_entrypoint.options.build_options or [])
        compiled = list(info.c_kernels)
        first = compiled[0]
        build.code = first.code
        build.library = first.dll._name
        build.symbols = [kernel._fn.__name__ for kernel in compiled]
        toolchain = first.comp.toolchain
    except Exception as exc:  # noqa: BLE001 - said as the reason
        build.declined = (
            "loopy's executor does not expose the library it built here "
            f"({type(exc).__name__}: {exc})"
        )
        return build
    cc = toolchain.cc
    cc = list(cc) if isinstance(cc, list | tuple) else [str(cc)]
    _code, out, err = _run([*cc, "--version"])
    build.version = (out or err).splitlines()[0].strip() if (out or err) else ""
    build.compiler = compiler_kind(build.version)
    build.command = [
        *cc,
        *[str(flag) for flag in toolchain.cflags],
        *[str(flag) for flag in options],
    ]
    build.link = [
        *[str(flag) for flag in getattr(toolchain, "ldflags", [])],
        *[f"-D{define}" for define in getattr(toolchain, "defines", [])],
        *[f"-U{undefine}" for undefine in getattr(toolchain, "undefines", [])],
        *[f"-I{directory}" for directory in getattr(toolchain, "include_dirs", [])],
    ]
    build.libraries = [
        *[f"-L{directory}" for directory in getattr(toolchain, "library_dirs", [])],
        *[f"-l{library}" for library in getattr(toolchain, "libraries", [])],
    ]
    return build


@dataclass(frozen=True)
class VectorizationReport:
    """Compiler remarks for a diagnostic rebuild of the emitted C source."""

    compiler: str
    flags: tuple[str, ...]
    source: str
    remarks: str

    def __str__(self) -> str:
        return self.remarks or "The compiler produced no vectorization remarks."


def vectorization_report(
    schedule: Any, arguments: Mapping[str, Any]
) -> VectorizationReport:
    """Run a checked host call on copies, then replay the build with diagnostics.

    Locations in the compiler output refer to ``source``. A compiler can
    report several attempts for the same line, including failed alternatives.
    """
    if schedule.target != "c":
        raise ValueError("vectorization remarks require a host C schedule")
    build = loaded_build(schedule, arguments)
    if build.declined:
        raise ValueError(build.declined)
    if len(build.symbols) != 1:
        raise ValueError("inspect one compiled C function at a time")
    if build.compiler == "clang":
        flags = ["-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize",
                 "-Rpass-analysis=loop-vectorize"]
    elif build.compiler == "gcc":
        flags = ["-fopt-info-vec-all"]
    else:
        raise ValueError(f"expected GCC or Clang, got {build.version}")
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "kernel.c").write_text(build.code)
        cmd = _shared(build, "kernel.c", "diagnostic.so", flags)
        status, _, diagnostics = _run(cmd, cwd=directory)
    if status:
        raise RuntimeError(f"diagnostic build failed: {diagnostics}")
    return VectorizationReport(build.version, tuple(cmd), build.code, diagnostics)


def _shared(build: Build, source: str, out: str, extra: Sequence[str]) -> list[str]:
    """The command building ``source`` into the library ``out``, as codepy does."""
    return [*build.command, *extra, *build.link, source, *build.libraries, "-o", out]


# }}}


# {{{ the facts


def assumption_fact(compiler: str) -> Fact:
    """The assumption about the compilers' semantics a decided artifact rests on."""
    return Fact(
        id=fact_id(
            "assumption", "loopty.artifact", detail=f"compiler-semantics:{compiler}"
        ),
        kind="assumption",
        statement=(
            "GCC reassociates floating-point operations only under "
            "-fassociative-math, and LLVM only where an instruction carries "
            "reassoc; neither fuses a multiply and an add where its intermediate "
            "code shows no fused operation"
        ),
        status=Status.ASSUMED,
        provenance={
            "reason": "the compilers' documented semantics, taken on their word",
            "label": "compiler semantics",
        },
        owner="loopty.artifact",
    )


def _accumulations(term: Any) -> tuple[bool, bool]:
    """Whether the term has an order-dependent floating accumulation, and a free one."""
    from loopty.promotion import Promotion
    from loopty.trace import reductions_in

    promotion = Promotion(term)
    exact = free = False

    def floating(node: Any) -> bool:
        try:
            dtype = promotion.types(node)[1]
        except Exception:  # noqa: BLE001 - unknown is counted as floating
            return True
        return dtype is None or np.dtype(dtype).kind in "fc"

    for stmt in term.stmts:
        for reduction in reductions_in(stmt.expr):
            if reduction.op != "sum" or not floating(reduction):
                continue
            if reduction.exactness == "exact":
                exact = True
            else:
                free = True
        if stmt.exactness is not None and floating(stmt.expr):
            if stmt.exactness == "exact":
                exact = True
            else:
                free = True
    return exact, free


def _library_calls(term: Any) -> list[str]:
    """The C library's functions the term calls, by the names the C library has.

    A function of :mod:`loopty.math` by its own name, and a library function
    (:mod:`loopty.library`) by the symbol it calls on the C target.
    """
    import pymbolic.primitives as prim

    from loopty.library import registered
    from loopty.lower import _C_LIBRARY_FUNCTIONS, walk

    names = set()
    for stmt in term.stmts:
        for node in walk((stmt.expr, stmt.guard)):
            if isinstance(node, prim.Call) and isinstance(node.function, prim.Variable):
                name = node.function.name
                entry = registered(name)
                if entry is not None:
                    name = entry.symbol("c")
                if name in _C_LIBRARY_FUNCTIONS:
                    names.add(name)
    return sorted(names)


def _imported(name: str, listed: Sequence[str]) -> bool:
    """Whether a library imports ``name``: itself, its ``float`` or complex
    form, or ``sincos`` for ``sin`` and ``cos``."""
    symbols = {symbol.split("@", 1)[0] for symbol in listed}
    forms = {name, f"{name}f", f"c{name}"}
    if name in ("sin", "cos"):
        forms.add("sincos")
    return bool(symbols & forms)


def _call_parts(calls: Sequence[str], listed: Sequence[str] | None) -> list[str]:
    """What the statement says of the library functions the kernel calls.

    Those the build imports are called from the C library; the rest it
    computes in its own code, as ``sqrt`` is an instruction where a call sets
    no ``errno`` (:data:`loopty.lower.MATH_ERRNO_FLAG`). Where the imports are
    not read, the statement says either.
    """
    if not calls:
        return []
    if listed is None:
        return [
            f"computes {', '.join(calls)} by the C library's scalar IEEE "
            "functions or in its own code"
        ]
    called = [name for name in calls if _imported(name, listed)]
    own = [name for name in calls if name not in called]
    parts = []
    if called:
        parts.append(
            f"calls {', '.join(called)} from the C library in scalar IEEE form"
        )
    if own:
        parts.append(
            f"computes {', '.join(own)} in its own code, with no library call"
        )
    return parts


def artifact_facts(
    schedule: Any,
    arguments: Mapping[str, Any] | None = None,
    *,
    build_flags: Sequence[str] | None = None,
) -> tuple[Fact, ...]:
    """The ``compiled-artifact`` fact of ``schedule``'s C build, and its assumption.

    ``arguments`` are the call the schedule is compiled for, its example
    inputs (or its file's) when none are given. ``build_flags`` reads a
    build of the same source with those flags added, instead of the library
    the executor loaded, which is how a test shows a build that breaks the
    fact; the fact then says so.
    """
    from loopty.lower import allows_contraction
    from loopty.rewriting import examples_of

    owner = schedule.term.name
    identifier = schedule.fact_id(KIND)
    where = schedule.where

    def fact(status: Status, statement: str, **provenance: Any) -> Fact:
        return Fact(
            id=identifier,
            kind=KIND,
            statement=statement,
            status=status,
            decided_by=None if status is Status.ASSUMED else "loopty-artifact",
            provenance={"trust_class": "decision-procedure", **provenance},
            where=where,
            owner=owner,
            rests_on=(assumption.id,) if status is not Status.ASSUMED else (),
        )

    assumption = assumption_fact("cc")
    head = f"the C build of {owner}"
    if schedule.target != "c":
        return (
            fact(
                Status.ASSUMED,
                f"the {schedule.target} build of {owner} computes what its source says",
                reason=(
                    "the device compiler's intermediate code is not read in this "
                    "pass"
                ),
            ),
            assumption,
        )
    if arguments is None:
        arguments = examples_of(schedule)
    if arguments is None:
        return (
            fact(
                Status.ASSUMED,
                f"{head} computes what its source says",
                reason="no example inputs to compile the schedule for",
            ),
            assumption,
        )
    build = loaded_build(schedule, arguments)
    if build.declined is not None:
        return (
            fact(
                Status.ASSUMED,
                f"{head} computes what its source says",
                reason=build.declined,
            ),
            assumption,
        )
    assumption = assumption_fact(build.compiler)
    exact, free = _accumulations(schedule.term)
    contraction_off = (
        not allows_contraction(schedule.term)
        or "-ffp-contract=off"
        in (schedule.kernel.default_entrypoint.options.build_options or ())
    )
    calls = _library_calls(schedule.term)
    parts = []
    if exact:
        parts.append("keeps every exact accumulation in source order")
    if contraction_off:
        parts.append("fuses no multiply-add")
    parts.append("enables no unsafe floating-point optimization")
    extra = list(build_flags or ())
    flags_text = " ".join(build.command[1:] + extra)

    def stated(listed: Sequence[str] | None) -> tuple[str, list[str]]:
        said = [*parts, *_call_parts(calls, listed)]
        return f"{head} ({build.version}, {flags_text}) " + ", ".join(said), said

    statement, said = stated(None)
    provenance: dict[str, Any] = {
        "compiler": build.version,
        "command": " ".join(build.command + extra),
        "parts": said,
        "symbols": build.symbols,
        "versions": _versions(),
    }
    if build_flags is not None:
        provenance["build"] = (
            "a build of the same source with the flags added, not the library "
            "the executor loaded"
        )
    with tempfile.TemporaryDirectory(prefix="loopty_artifact_") as scratch:
        source = str(Path(scratch) / "code.c")
        Path(source).write_text(build.code)
        rebuilt = str(Path(scratch) / "rebuilt.so")
        dump_text = ""
        if build.compiler == "gcc":
            dump = str(Path(scratch) / "code.optimized")
            command = _shared(
                build,
                source,
                rebuilt,
                [*extra, *_REBUILD_EXTRA, f"-fdump-tree-optimized={dump}"],
            )
            code, _out, err = _run(command, cwd=scratch)
            if code != 0:
                return (
                    fact(
                        Status.ASSUMED,
                        statement,
                        reason=f"the rebuild failed: {err.strip()[:300]}",
                        **provenance,
                    ),
                    assumption,
                )
            dump_text = Path(dump).read_text() if Path(dump).exists() else ""
        elif build.compiler == "clang":
            command = _shared(build, source, rebuilt, [*extra, *_REBUILD_EXTRA])
            code, _out, err = _run(command, cwd=scratch)
            if code != 0:
                return (
                    fact(
                        Status.ASSUMED,
                        statement,
                        reason=f"the rebuild failed: {err.strip()[:300]}",
                        **provenance,
                    ),
                    assumption,
                )
            ir = str(Path(scratch) / "code.ll")
            code, _out, err = _run(
                [*build.command, *extra, "-S", "-emit-llvm", source, "-o", ir],
                cwd=scratch,
            )
            if code != 0:
                return (
                    fact(
                        Status.ASSUMED,
                        statement,
                        reason=f"the IR could not be written: {err.strip()[:300]}",
                        **provenance,
                    ),
                    assumption,
                )
            dump_text = Path(ir).read_text()
        else:
            return (
                fact(
                    Status.ASSUMED,
                    statement,
                    reason=f"the compiler {build.version!r} is neither GCC nor clang",
                    **provenance,
                ),
                assumption,
            )
        provenance["dump_sha256"] = _sha256(dump_text)
        inspected = rebuilt if build_flags is not None else build.library
        try:
            provenance["library_sha256"] = _sha256(Path(inspected).read_bytes())
        except OSError as exc:
            return (
                fact(
                    Status.ASSUMED,
                    statement,
                    reason=f"the library could not be read: {exc}",
                    **provenance,
                ),
                assumption,
            )
        machine: dict[str, str] = {}
        for symbol in build.symbols:
            loaded = disassembly(inspected, symbol)
            again = disassembly(rebuilt, symbol)
            if loaded is None or again is None:
                return (
                    fact(
                        Status.ASSUMED,
                        statement,
                        reason=f"objdump could not read the symbol {symbol}",
                        **provenance,
                    ),
                    assumption,
                )
            if build_flags is None and loaded != again:
                return (
                    fact(
                        Status.ASSUMED,
                        statement,
                        reason=(
                            f"the dump could not be bound to the build: the rebuilt "
                            f"{symbol} differs from the loaded one"
                        ),
                        **provenance,
                    ),
                    assumption,
                )
            machine[symbol] = loaded
        provenance["symbol_sha256"] = {
            name: _sha256(text) for name, text in machine.items()
        }
        reassociating: list[str] = []
        fused: list[str] = []
        for symbol in build.symbols:
            if build.compiler == "gcc":
                block = gimple_function(dump_text, symbol)
                found = scan_gimple(block) if block is not None else ([], [])
            else:
                block = llvm_function(dump_text, symbol)
                found = scan_llvm(block) if block is not None else ([], [])
            if block is None:
                return (
                    fact(
                        Status.ASSUMED,
                        statement,
                        reason=f"the dump has no function {symbol}",
                        **provenance,
                    ),
                    assumption,
                )
            reassociating += found[0]
            fused += found[1]
            fused += scan_machine_code(machine[symbol])
        if build.compiler == "gcc":
            _code, report, _err = _run(
                [*build.command, *extra, "-Q", "--help=optimizers"]
            )
            unsafe = unsafe_flags(report, contraction_off)
            provenance["flags_report"] = [
                line.strip()
                for line in report.splitlines()
                if any(
                    line.strip().startswith(flag)
                    for flag in (*_UNSAFE, "-ffp-contract")
                )
            ]
        else:
            unsafe = unsafe_flags_given([*build.command, *extra], contraction_off)
        listed = imports(inspected)
        provenance["imports"] = listed
        if listed is not None:
            statement, provenance["parts"] = stated(listed)
        provenance["libm"] = _libm()
    bad = bad_imports(listed or [])
    witnesses: list[str] = []
    undecided: list[str] = []
    if reassociating:
        if exact and not free:
            witnesses.append(f"reassociates: {reassociating[0][:160]}")
        elif exact and free:
            undecided.append(
                f"{reassociating[0][:160]} reassociates a floating reduction, and "
                "the kernel has accumulations both exact and free to reassociate, "
                "which this check cannot tell apart"
            )
        else:
            provenance["reassociated"] = reassociating[:4]
    if fused and contraction_off:
        witnesses.append(f"fuses: {fused[0][:160]}")
    elif fused:
        provenance["fused"] = fused[:4]
    if unsafe:
        witnesses.append(f"enables: {unsafe[0]}")
    if bad:
        witnesses.append(f"imports: {bad[0]}")
    if witnesses:
        return (
            fact(
                Status.REFUTED,
                statement,
                witness=witnesses[0],
                reason=f"{statement}: {witnesses[0]}",
                witnesses=witnesses,
                **provenance,
            ),
            assumption,
        )
    if undecided:
        return (
            fact(Status.ASSUMED, statement, reason=undecided[0], **provenance),
            assumption,
        )
    return (fact(Status.DECIDED, statement, **provenance), assumption)


def _versions() -> dict[str, str]:
    from loopty.toolchain import versions

    return versions()


def _libm() -> str:
    from loopty.toolchain import libm

    return libm()


# }}}

# vim: foldmethod=marker
