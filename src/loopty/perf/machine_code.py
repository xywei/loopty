"""What the C compiler made of a kernel's innermost loops.

:func:`read_machine_code` takes a kernel that ``compile_c()`` built, disassembles the
library that its calls run, and says in plain sentences what slows a loop down: numbers
gathered one by one, calls, values on the stack, a loop without vectors. What stays the
same in a loop and is computed in it all the same is read from Loopty's own kernel.

The compiler is run once more with ``-g1``, for the line of the C that each
instruction comes from. The two builds have to have the same instructions. Where
anything is missing, the report says ``not checked`` and why, and is not
:attr:`~MachineCodeReport.clean`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

__all__ = [
    "Finding", "Instruction", "Loop", "MachineCodeReport", "NotRead", "loops_of",
    "read_disassembly", "read_machine_code", "report_of",
]


class NotRead(RuntimeError):
    """The machine code could not be read; the message says why."""


# {{{ the text of objdump


@dataclass(frozen=True)
class Instruction:
    """One line of a disassembly, with the line of the C that it comes from."""

    address: int
    name: str
    operands: tuple[str, ...]
    line: int | None = None
    #: The name in ``call 1030 <exp@plt>``, and the address a jump goes to.
    symbol: str | None = None
    target: int | None = None


_FUNCTION = re.compile(r"^[0-9a-f]+ <(.+)>:$")
_LINE = re.compile(r"^(?:; )?(\S.*):(\d+)(?: \(discriminator \d+\))?$")
_CODE = re.compile(r"^\s*([0-9a-f]+):\s+(\S.*)$")
_TARGET = re.compile(r"^(?:0x)?([0-9a-f]+)\s*<([^>]+)>$")
#: What may stand before the name of an instruction.
_PREFIXES = ("lock", "rep", "repz", "repnz", "bnd", "notrack", "data16", "cs", "ds")


def _operands(text: str) -> tuple[str, ...]:
    """The operands of an instruction: the commas outside the brackets part them."""
    return tuple(p.strip() for p in re.split(r",(?![^(]*\))", text) if p.strip())


def read_disassembly(text: str) -> dict[str, tuple[Instruction, ...]]:
    """The functions in what ``objdump -d -l --no-show-raw-insn`` prints.

    The text is that of GNU or LLVM for x86-64, with the operands in AT&T order. Another
    machine is refused.
    """
    form = re.search(r"file format (\S+)", text)
    if form is None or form[1] not in ("elf64-x86-64", "elf64-x86_64"):
        raise NotRead(
            "only x86-64 code in an ELF file can be read, and this is "
            f"{form[1] if form else 'no disassembly'}"
        )
    functions: dict[str, list[Instruction]] = {}
    found: list[Instruction] | None = None
    line: int | None = None
    for raw in text.splitlines():
        if start := _FUNCTION.match(raw):
            found = functions[start[1]] = []
            line = None
        elif code := _CODE.match(raw):
            if found is None:
                continue
            words = code[2].split("#", 1)[0].split()
            while len(words) > 1 and words[0] in _PREFIXES:
                words = words[1:]
            if not words:
                continue
            rest = " ".join(words[1:])
            goes = _TARGET.match(rest)
            found.append(
                Instruction(
                    address=int(code[1], 16),
                    name=words[0],
                    operands=(rest,) if goes else _operands(rest),
                    line=line,
                    symbol=goes[2] if goes else None,
                    target=int(goes[1], 16) if goes else None,
                )
            )
        elif said := _LINE.match(raw):
            line = int(said[2]) if said[1].endswith(".c") else None
    return {name: tuple(code) for name, code in functions.items()}


# }}}


# {{{ loops


def _is_jump(ins: Instruction) -> bool:
    return ins.name.startswith("j") or ins.name.startswith("loop")


def _ends(ins: Instruction) -> bool:
    """Whether what stands after ``ins`` is not run after it."""
    return ins.name in ("jmp", "jmpq", "ret", "retq", "ud2", "hlt")


def _cycles(nodes: set[int], after: Mapping[int, Sequence[int]]) -> list[set[int]]:
    """The largest sets of ``nodes`` in which each can be reached from each other."""
    before: dict[int, list[int]] = {b: [] for b in nodes}
    for b in nodes:
        for c in after[b]:
            if c in nodes:
                before[c].append(b)
    done: list[int] = []  # each node after all that is reached from it
    seen: set[int] = set()
    for start in nodes:
        stack = [(start, iter(after[start]))] if start not in seen else []
        seen.add(start)
        while stack:
            b, rest = stack[-1]
            for c in rest:
                if c in nodes and c not in seen:
                    seen.add(c)
                    stack.append((c, iter(after[c])))
                    break
            else:
                done.append(b)
                stack.pop()
    out = []
    left = set(nodes)
    for start in reversed(done):
        if start not in left:
            continue
        some, todo = set(), [start]
        while todo:
            b = todo.pop()
            if b in left:
                left.discard(b)
                some.add(b)
                todo.extend(before[b])
        if len(some) > 1 or start in after[start]:
            out.append(some)
    return out


def _nest(
    cycle: set[int], after: Mapping[int, Sequence[int]], entered: set[int]
) -> list[tuple[set[int], set[int]]]:
    """The cycles in ``cycle``, itself the last, each with what smaller ones it holds.

    ``entered`` is where the cycle is entered. A turn of a loop starts there, so without
    the jumps to that place only the loops inside are left. gcc also makes outer loops
    that are entered in two places; then each of the two is tried.
    """
    found: list[tuple[set[int], set[int]]] = []
    for top in sorted(entered):
        cut = {b: [c for c in after[b] if c != top] for b in cycle}
        for inner in _cycles(cycle, cut):
            doors = {c for b in cycle - inner for c in after[b] if c in inner}
            doors |= entered & inner
            for each in _nest(inner, cut, doors or {min(inner)}):
                if each not in found:
                    found.append(each)
    return [*found, (cycle, set().union(*(some for some, _ in found)))]


def _nested_loops(
    code: Sequence[Instruction]
) -> list[tuple[tuple[Instruction, ...], bool]]:
    """Each loop of a function without the loops in it, and whether it held any."""
    if not code:
        return []
    at = {ins.address: n for n, ins in enumerate(code)}
    after: list[list[int]] = []
    for n, ins in enumerate(code):
        to = []
        if _is_jump(ins):
            if ins.target is None:
                raise NotRead("a jump goes to an address in a register")
            if ins.target in at:
                to.append(at[ins.target])
        if not _ends(ins) and n + 1 < len(code):
            to.append(n + 1)
        after.append(to)

    # Runs of instructions without a jump, so that the search is short.
    starts = {0} | {m for n, to in enumerate(after) if _is_jump(code[n]) for m in to}
    starts |= {n + 1 for n in range(len(code) - 1) if len(after[n]) != 1}
    first = sorted(starts)
    last = [m - 1 for m in first[1:]] + [len(code) - 1]
    run = {n: b for b, n in enumerate(first)}
    follow = {b: [run[m] for m in after[n]] for b, n in enumerate(last)}
    reached, todo = set(), [0]
    while todo:
        if (b := todo.pop()) not in reached:
            reached.add(b)
            todo.extend(follow[b])
    found = []
    for cycle in _cycles(reached, follow):
        doors = {c for b in reached - cycle for c in follow[b] if c in cycle}
        found.extend(_nest(cycle, follow, doors or {min(cycle)}))
    return [
        (
            tuple(
                ins for b in sorted(body - inner)
                for ins in code[first[b] : last[b] + 1]
            ),
            bool(inner),
        )
        for body, inner in sorted(found, key=lambda pair: (min(pair[0]), len(pair[0])))
    ]


def loops_of(code: Sequence[Instruction]) -> list[tuple[Instruction, ...]]:
    """The innermost loops of one function, each with its instructions in order.

    A loop is a set of instructions that run round and round, and an innermost one holds
    no smaller one. A jump to an address in a register is refused, since a loop could be
    missed there.
    """
    return [body for body, around in _nested_loops(code) if not around]


# }}}


# {{{ what the instructions of a loop do

_VECTOR = re.compile(r"%([xyz])mm(\d+)")
_BITS = {"x": 128, "y": 256, "z": 512}
_GATHER = re.compile(r"^vp?gather[dq]\w+$")
_SCATTER = re.compile(r"^vp?scatter[dq]\w+$")
#: Loads one number into a part of a vector: what compilers write for a gather on
#: processors where the gather instruction is slow.
_ONE_LANE = re.compile(r"^v?(mov[hl]p[sd]|insertps|pinsr[dq])$")
_ARITHMETIC = re.compile(
    r"^v?(?P<op>add|sub|mul|div|sqrt|min|max|addsub|hadd|rcp\w*|rsqrt\w*|"
    r"fn?m(?:add|sub)\w*|rndscale|round|scalef|range|reduce|fixupimm)(?P<of>[ps][sdh])$"
)
_WHOLE = re.compile(r"^vp(add|sub|mul|min|max|dp|sad|madd)\w*$|^p(add|sub|mul)\w+$")
#: Compares, and stores nothing in its last operand.
_COMPARES = re.compile(r"^v?u?comis[sd]$|^v?ptest\w*$")
_NEW = re.compile(r"%[xyz]mm(1[6-9]|2\d|3[01])\b|\{%k[1-7]\}|\{1to\d+\}|%k[0-7]\b")

_MATH = frozenset(
    "acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh cospi erf erfc "
    "exp exp10 exp2 expm1 fabs fdim floor fma fmax fmin fmod frexp hypot j0 j1 jn "
    "ldexp lgamma llrint llround log log10 log1p log2 logb lrint lround modf nearbyint "
    "nextafter pow remainder remquo rint round scalbn sin sincos sinh sinpi sqrt tan "
    "tanh tgamma trunc y0 y1 yn cabs carg cexp clog conj ccos csin cpow csqrt".split()
)
_VECTOR_MATH = re.compile(
    r"^_ZGV[a-zA-Z]+\d+\w*?_(?P<gnu>\w+)$|^__svml_(?P<intel>[a-z]+\d*[a-z]*?)\d+\w*$|"
    r"^Sleef_(?P<sleef>[a-z]+\d*?)[df]\d+\w*$|^amd_vr[sd]\d+_(?P<amd>\w+)$"
)


def _plain_name(symbol: str) -> str:
    return re.sub(r"(@.*|\+0x[0-9a-f]+)$", "", symbol)


def _math_name(name: str) -> str | None:
    """``exp`` for ``expf`` or ``__exp_finite``; None if it is no function of libm."""
    if inner := re.match(r"^__(\w+)_finite$", name):
        name = inner[1]
    for tried in (name, name[:-1] if name[-1:] in ("f", "l") else name):
        if tried in _MATH:
            return tried
    return None


def _on_the_stack(operand: str, frame: bool) -> bool:
    """Whether an address is a fixed distance from the stack pointer."""
    bases = r"(?:%rsp|%rbp)" if frame else "%rsp"
    return re.match(rf"^-?(?:0x)?[0-9a-f]*\({bases}\)", operand) is not None


@dataclass(frozen=True, eq=False)
class Loop:
    """What one innermost loop of the machine code does."""

    function: str
    instructions: int
    #: The bits of the widest vector it computes with; 0 where it has no vector.
    bits: int
    #: Whether it computes with floating-point numbers.
    computes: bool
    gathers: int
    scatters: int
    #: Loads of one number into a part of a vector.
    lane_loads: int
    #: Additions of one number to one other.
    single_adds: int
    #: How often the loop calls each function of the scalar or of a vector math
    #: library, or any other.
    math_calls: Mapping[str, int]
    vector_math_calls: Mapping[str, int]
    other_calls: Mapping[str, int]
    #: Vector registers read from and written to the stack: a guess at spills.
    stack_loads: int
    stack_stores: int
    #: How many instructions come from each line of the C.
    lines: Mapping[int, int] = field(default_factory=dict)
    #: The lines of what is counted above: ``{"gathers": (12,), "exp": (14,)}``.
    where: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    avx512: bool = False
    #: Narrower loops for the same loop of the C, left out of the report.
    copies: int = 0
    #: Whether the compiler wrote all turns one after the other, in the loop around.
    unrolled: bool = False

    @property
    def line(self) -> int | None:
        """The line of the C that most of the loop comes from."""
        return max(self.lines, key=lambda n: (self.lines[n], n), default=None)


def _loop(function: str, code: Sequence[Instruction], frame: bool) -> Loop:
    wide = packed = 0
    counts: Counter[str] = Counter()
    calls: dict[str, Counter[str]] = {
        "math": Counter(), "vector": Counter(), "other": Counter()
    }
    where: dict[str, set[int]] = {}
    lines: Counter[int] = Counter()

    def count(what: str, ins: Instruction) -> None:
        counts[what] += 1
        if ins.line is not None:
            where.setdefault(what, set()).add(ins.line)

    for ins in code:
        if ins.line is not None:
            lines[ins.line] += 1
        if ins.name == "(bad)":
            raise NotRead("objdump does not know an instruction of the kernel")
        registers = [r for op in ins.operands for r in _VECTOR.findall(op)]
        bits = max((_BITS[kind] for kind, _ in registers), default=0)
        wide = max(wide, bits if bits > 128 else 0)
        if m := _ARITHMETIC.match(ins.name):
            counts["computes"] += 1
            if m["of"][0] == "p":
                packed = max(packed, bits)
            elif m["op"] == "add":
                counts["single adds"] += 1
        elif _WHOLE.match(ins.name):
            packed = max(packed, bits)
        if any(_NEW.search(op) for op in ins.operands) or bits == 512:
            counts["avx512"] += 1
        memory = [
            n for n, op in enumerate(ins.operands)
            if op.split("{")[0].strip().endswith(")")
        ]
        last = len(ins.operands) - 1
        if _GATHER.match(ins.name):
            count("gathers", ins)
        elif _SCATTER.match(ins.name):
            count("scatters", ins)
        elif _ONE_LANE.match(ins.name) and memory and memory[-1] < last:
            count("lane loads", ins)
        if registers and any(_on_the_stack(ins.operands[n], frame) for n in memory):
            writes = memory[-1] == last and not _COMPARES.match(ins.name)
            count("stack stores" if writes else "stack loads", ins)
        if ins.name in ("call", "callq"):
            name = _plain_name(ins.symbol) if ins.symbol else "a function in a register"
            if m := _VECTOR_MATH.match(name):
                kind, name = "vector", next(filter(None, m.groups()))
                name = _math_name(name) or name
            elif known := _math_name(name):
                kind, name = "math", known
            else:
                kind = "other"
            calls[kind][name] += 1
            if ins.line is not None:
                where.setdefault(name, set()).add(ins.line)
    return Loop(
        function=function,
        instructions=len(code),
        bits=max(packed, wide) if packed or not counts["computes"] else 0,
        computes=bool(counts["computes"]),
        gathers=counts["gathers"],
        scatters=counts["scatters"],
        lane_loads=counts["lane loads"],
        single_adds=counts["single adds"],
        math_calls=dict(calls["math"]),
        vector_math_calls=dict(calls["vector"]),
        other_calls=dict(calls["other"]),
        stack_loads=counts["stack loads"],
        stack_stores=counts["stack stores"],
        lines=dict(lines),
        where={key: tuple(sorted(some)) for key, some in where.items()},
        avx512=bool(counts["avx512"]),
    )


# }}}


# {{{ the C text


@dataclass(frozen=True)
class _CLoop:
    """A ``for`` of the C: its variable, its first and its last line."""

    var: str
    first: int
    last: int


def _loops_in_c(source: str) -> list[_CLoop]:
    """The ``for`` loops of generated C, outer ones first.

    Loopty prints one statement a line, so a body is a block or the next statement.
    """
    text = re.sub(
        r"(?m)^[ \t]*#(?:.*\\\n)*.*$|//.*$|/\*(?s:.)*?\*/|\"(?:\\.|[^\"\\\n])*\"",
        lambda m: re.sub(r"[^\n]", " ", m[0]),
        source,
    )
    ends: list[_CLoop] = []

    def closing(start: int, opens: str, closes: str) -> int:
        depth = 0
        for n in range(start, len(text)):
            depth += (text[n] == opens) - (text[n] == closes)
            if depth == 0:
                return n
        return len(text) - 1

    def statement_end(start: int) -> int:
        """Where the statement that starts at ``start`` ends."""
        while start < len(text) and text[start].isspace():
            start += 1
        if text[start : start + 1] == "{":
            return closing(start, "{", "}")
        if m := re.compile(r"(for|if|while|else)\b\s*").match(text, start):
            at = m.end()
            if text[at : at + 1] == "(":
                at = closing(at, "(", ")") + 1
            return statement_end(at)
        end = text.find(";", start)
        return end if end >= 0 else len(text) - 1

    for m in re.finditer(r"\bfor\s*\(", text):
        head = closing(m.end() - 1, "(", ")")
        start = text[m.end() : head]
        var = re.match(r"\s*(?:[A-Za-z_]\w*\s+)*([A-Za-z_]\w*)\s*=", start)
        ends.append(
            _CLoop(
                var[1] if var else "",
                text.count("\n", 0, m.start()) + 1,
                text.count("\n", 0, statement_end(head + 1)) + 1,
            )
        )
    return ends


#: The C of a line that stores something; the rest are loops, tests and brackets.
_STORES = re.compile(
    r"^\s*(?:(?!for\b|if\b)[A-Za-z_]\w*\s+)*?([A-Za-z_]\w*)\s*(?:\[.*?\])?\s*=(?!=)"
)


def _of_statements(loop: Loop, source: Sequence[str]) -> Loop:
    """``loop`` with the lines of statements only, if it has any."""
    kept = {
        n: k for n, k in loop.lines.items()
        if n <= len(source) and _STORES.match(source[n - 1])
    }
    return replace(loop, lines=kept or loop.lines)


def _innermost_in_c(source: str) -> list[_CLoop]:
    loops = _loops_in_c(source)
    return [
        c for c in loops
        if not any(c.first < d.first and d.last <= c.last for d in loops)
    ]


def _of_c_loops(lines: Mapping[int, int], inner: Sequence[_CLoop]) -> Mapping[int, int]:
    """The lines in an innermost loop of the C, if there are any; else all."""
    kept = {
        n: k for n, k in lines.items() if any(c.first <= n <= c.last for c in inner)
    }
    return kept or lines


def _main_loops(loops: Sequence[Loop], source: str) -> tuple[Loop, ...]:
    """The loops of the machine code, without the narrower copies of each.

    A compiler makes several loops of one: the vector loop, a narrower one or a scalar
    one for the rest, and a copy for inputs that the vector loop cannot take. They come
    from the same statements, and a statement has its line for itself. Where the
    compiler unrolled a short loop, a copy also has statements of the loop around, and
    those do not count.
    """
    text = source.splitlines()
    inner = _innermost_in_c(source)
    kept: list[Loop] = []
    for loop in sorted(
        (_of_statements(o, text) for o in loops),
        key=lambda o: (-o.bits, o.unrolled, -o.instructions),
    ):
        for n, wider in enumerate(kept):
            # One or two stray instructions of a line do not stand for its statement.
            if all(
                wider.lines.get(line, 0) >= (1 if loop.unrolled else min(count, 3))
                for line, count in _of_c_loops(loop.lines, inner).items()
            ):
                kept[n] = replace(wider, copies=wider.copies + 1)
                break
        else:
            kept.append(loop)
    return tuple(sorted(kept, key=lambda o: o.line or 0))


def _loops_in(function: str, code: Sequence[Instruction], source: str) -> list[Loop]:
    """The innermost loops of one function, and what became of those unrolled away.

    A loop of the C with few turns becomes a run of instructions in the loop around it.
    Those are found by their lines.
    """
    frame = _has_frame(code)
    inner = _innermost_in_c(source)
    out = []
    for body, around in _nested_loops(code):
        if not around:
            out.append(_loop(function, body, frame))
            continue
        for c in inner:
            part = [
                ins for ins in body
                if ins.line is not None and c.first <= ins.line <= c.last
            ]
            if part and (loop := _loop(function, part, frame)).computes:
                out.append(replace(loop, unrolled=True))
    return out


# }}}


# {{{ the report


@dataclass(frozen=True)
class Finding:
    """One thing that slows a loop down, and what to do about it."""

    #: ``gathers``, ``math calls``, ``calls``, ``stack``, ``scalar`` or ``invariant``.
    kind: str
    text: str
    #: The line of the generated C, and the statement of the kernel, where known.
    line: int | None = None
    statement: str | None = None

    def __str__(self) -> str:
        return self.text


_BLIND = (
    "No run was timed. A loop is judged by its instructions, not by how often it runs.",
    "Of several copies of a loop only the widest is read. Which one runs is not known.",
    "What goes to the stack is a guess from the stack pointer.",
)


@dataclass(frozen=True)
class MachineCodeReport:
    """What :func:`read_machine_code` found; ``print`` it."""

    kernel_name: str
    compiler: str = ""
    #: The widest vector, in bits, of the processor that the flags name.
    vector_bits: int = 0
    loops: tuple[Loop, ...] = ()
    findings: tuple[Finding, ...] = ()
    #: Why the machine code was not read; empty where it was.
    not_checked: str = ""
    #: Why the search for what stays the same in a loop was left out.
    invariants_not_checked: str = ""
    c_source: str = ""
    statements: Mapping[int, str] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        """Whether all was read, with a loop in it, and nothing was found."""
        return bool(self.loops) and not (
            self.findings or self.not_checked or self.invariants_not_checked
        )

    def hot(self) -> tuple[Loop, ...]:
        """The loops that compute; every innermost loop where none does."""
        return tuple(o for o in self.loops if o.computes) or self.loops

    def __str__(self) -> str:
        head = f"MachineCodeReport({self.kernel_name}): "
        if self.not_checked:
            return head + f"not checked. {self.not_checked}"
        lines = [f"{head}{self.compiler}, vectors of up to {self.vector_bits} bits"]
        if not self.loops:
            lines.append("  No loop is left in the machine code, so none was checked.")
        for loop in self.hot():
            does = f"{loop.bits}-bit vectors" if loop.bits else "no vectors"
            more = f", narrower copies left out: {loop.copies}" if loop.copies else ""
            line = "?" if loop.line is None else loop.line
            lines.append(
                f"  {'Unrolled' if loop.unrolled else 'Innermost'} loop at line {line} "
                f"of the C: {does}, "
                f"{loop.instructions} instructions{more}"
            )
            if loop.line in self.statements:
                lines.append(f"    {self.statements[loop.line]}")
        if idle := len(self.loops) - len(self.hot()):
            lines.append(f"  Innermost loops that compute nothing: {idle}")
        if self.invariants_not_checked:
            lines.append(
                "  Not checked: what stays the same in a loop. "
                + self.invariants_not_checked
            )
        if self.findings:
            lines.append(f"  Findings ({len(self.findings)}):")
            lines.extend(f"    - {found}" for found in self.findings)
        else:
            lines.append("  Findings: none")
        lines.append("  What this report cannot tell:")
        lines.extend(f"    - {text}" for text in _BLIND)
        return "\n".join(lines)


def _names(calls: Iterable[str]) -> str:
    return ", ".join(sorted(calls))


#: ``y = y + ...``: a line that adds to what it stores.
_ADDS_UP = re.compile(r"^\s*(\S.*?) = \1 \+ ")


def _adds_up(source: str, line: int) -> bool:
    """Whether a line of the C adds each turn of its innermost loop to one number."""
    text = source.splitlines()
    into = _ADDS_UP.match(text[line - 1]) if line <= len(text) else None
    around = [c for c in _loops_in_c(source) if c.first <= line <= c.last]
    if into is None or not around:
        return False
    var = max(around, key=lambda c: c.first).var
    return re.search(rf"\b{re.escape(var)}\b", into[1]) is None


_FOR_A_SUM = (
    "Schedule.tile_sums keeps the order and runs several sums side by side; if the "
    "order may change, realize(..., tree=True) and simd(...) add with vectors."
)


_NO_CALL = (
    "Write a polynomial for the interval that occurs. Schedule.tabulate does that with "
    "an error bound, but still calls the function outside of the interval."
)


def _index_array(source: str, line: int | None) -> str | None:
    """The array ``p`` of ``x[p[i]]`` at a line of the C, for its innermost loop ``i``.

    An index array that is read by an outer loop alone moves the whole row, and gathers
    nothing.
    """
    text = source.splitlines()
    if line is None or line > len(text):
        return None
    around = [c for c in _loops_in_c(source) if c.first <= line <= c.last]
    if not around:
        return None
    turns = re.compile(rf"\b{re.escape(max(around, key=lambda c: c.first).var)}\b")
    for index in re.finditer(r"([A-Za-z_]\w*)\[([^\[\]]*)\]", text[line - 1]):
        before = text[line - 1][: index.start()]
        if before.count("[") > before.count("]") and turns.search(index[2]):
            return index[1]
    return None


def _findings_of(
    loop: Loop, machine_bits: int, source: str, statements: Mapping[int, str], hot: bool
) -> list[Finding]:
    """What the instructions of one loop say, and what to do.

    A loop that is not ``hot`` computes nothing, and only what it calls or gathers
    counts.
    """
    out: list[Finding] = []

    def add(kind: str, says: str, *where: str) -> None:
        """A finding on the statement at the first line of ``where`` that has one."""
        at = [n for what in where for n in loop.where.get(what, ())] or (
            [] if loop.line is None else [loop.line]
        )
        line = next((n for n in at if n in statements), at[0] if at else None)
        said = statements.get(line) if line is not None else None
        if said:
            subject = f"{said}, line {line} of the C,"
        elif line is not None:
            subject = f"The loop at line {line} of the C"
        else:
            subject = f"A loop of {loop.function}"
        out.append(Finding(kind, f"{subject} {says}", line, said))

    parts = [
        f"{n} {one}{'s' * (n > 1)}{rest}"
        for n, one, rest in (
            (loop.gathers, "gather instruction", ""),
            (loop.scatters, "scatter instruction", ""),
            (loop.lane_loads, "load", " of one number into a vector"),
        )
        if n
    ]
    if parts:
        where = ("gathers", "scatters", "lane loads")
        lines = [n for what in where for n in loop.where.get(what, ())] or [loop.line]
        index = next(filter(None, (_index_array(source, n) for n in lines)), None)
        add(
            "gathers",
            f"moves its numbers one by one ({', '.join(parts)}), "
            + (
                f"since the index comes from the array {index}. Copy the numbers it "
                "selects into a small array before the loop, or sort the data."
                if index
                else "since they are not neighbours in memory. Choose a layout with "
                "the index of this loop last, or make another loop the inner one."
            ),
            *where,
        )
    if calls := loop.math_calls:
        add(
            "math calls",
            f"calls {_names(calls)} of the math library for one number at a time. "
            + _NO_CALL,
            *calls,
        )
    if calls := loop.vector_math_calls:
        add(
            "math calls",
            f"calls {_names(calls)} of a vector math library. {_NO_CALL}",
            *calls,
        )
    if calls := loop.other_calls:
        add(
            "calls",
            f"calls {_names(calls)}, which the compiler did not put into the loop. A "
            "loop with a call has no vectors.",
            *calls,
        )
    called = loop.math_calls or loop.vector_math_calls or loop.other_calls
    if hot and (loop.stack_loads or loop.stack_stores):
        moved = " and ".join(
            f"{n} {one}{'s' * (n > 1)}"
            for n, one in ((loop.stack_loads, "load"), (loop.stack_stores, "store"))
            if n
        )
        out.append(
            Finding(
                "stack",
                ("A loop" if loop.line is None else f"The loop at line {loop.line}")
                + f" of the C keeps numbers on the stack ({moved}). It is a guess that "
                "these are spills; a scratch array looks the same. "
                + (
                    "No vector register survives a call, so remove the call first."
                    if called
                    else "Use a smaller tile, or two loops in place of one."
                ),
                loop.line,
            )
        )
    sums = any(_adds_up(source, n) for n in loop.lines)
    if loop.bits and loop.single_adds >= loop.bits // 128:
        add(
            "scalar",
            f"adds its terms one after the other ({loop.single_adds} single additions "
            f"beside the vectors). {_FOR_A_SUM}",
        )
    elif loop.computes and not (loop.bits or loop.math_calls or loop.other_calls):
        add(
            "scalar",
            "computes one number at a time, and the processor has vectors of "
            f"{machine_bits} bits. "
            + (
                _FOR_A_SUM
                if sums
                else "Schedule.simd asks for vectors; inspect_compiler_feedback says "
                "what keeps clang from using them."
            ),
        )
    return out


def report_of(
    disassembly: str,
    c_source: str = "",
    *,
    kernel_name: str = "kernel",
    compiler: str = "",
    vector_bits: int = 512,
    statements: Mapping[int, str] | None = None,
) -> MachineCodeReport:
    """The report on the text of a disassembly, without a compiler or a processor.

    ``c_source`` is the C that the line numbers of the text belong to, and
    ``statements`` names the kernel's statement at a line of it.
    """
    statements = statements or {}
    try:
        functions = read_disassembly(disassembly)
        loops = [
            loop
            for name, code in functions.items()
            if name not in _RUNTIME and "@plt" not in name and not name.startswith(".")
            or name.startswith(".omp_outlined")
            for loop in _loops_in(name, code, c_source)
        ]
    except NotRead as why:
        return MachineCodeReport(
            kernel_name, compiler, vector_bits,
            not_checked=f"{str(why)[0].upper()}{str(why)[1:]}.", c_source=c_source,
        )
    main = _main_loops(loops, c_source)
    report = MachineCodeReport(
        kernel_name, compiler, vector_bits, main,
        c_source=c_source, statements=statements,
    )
    return replace(
        report,
        findings=tuple(
            found
            for loop in main
            for found in _findings_of(
                loop, vector_bits, c_source, statements, loop in report.hot()
            )
        ),
    )


#: The functions that the linker adds to every library.
_RUNTIME = frozenset(
    {"_init", "_fini", "_start", "deregister_tm_clones", "register_tm_clones",
     "__do_global_dtors_aux", "frame_dummy"}
)


def _has_frame(code: Sequence[Instruction]) -> bool:
    """Whether the function keeps the stack pointer of its start in ``rbp``."""
    return any(
        ins.name in ("mov", "movq") and ins.operands == ("%rsp", "%rbp") for ins in code
    )


# }}}


# {{{ from a compiled kernel to its report


def _run(command: Sequence[str], **options: Any) -> str:
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=120, **options
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise NotRead(f"{Path(command[0]).name} did not run: {error}") from error
    if done.returncode:
        said = (done.stderr.strip().splitlines() or ["no message"])[0]
        raise NotRead(f"{Path(command[0]).name} failed: {said}")
    return done.stdout


def _disassembled(library: Path) -> str:
    tool = shutil.which("objdump") or shutil.which("llvm-objdump")
    if tool is None:
        raise NotRead("there is no objdump on PATH; it comes with binutils or LLVM")
    return _run([tool, "-d", "-l", "--no-show-raw-insn", str(library)])


def _vector_bits(compiler: str, flags: Sequence[str]) -> int:
    """The widest vector that ``flags`` allow, by the macros the compiler defines."""
    macros = _run([compiler, *flags, "-dM", "-E", "-x", "c", "-"], input="")
    if "__x86_64__" not in macros:
        raise NotRead(
            "only x86-64 code can be read, and the compiler builds for another "
            "processor"
        )
    return 512 if "__AVX512F__" in macros else 256 if "__AVX__" in macros else 128


def _build_of(compiled: Any) -> tuple[str, str, Any]:
    """The compiler of a kernel, the C it was given, and the schedule if known."""
    from loopty.backends.native_c import _called

    if (unit := compiled._unit) is not None:
        return unit.compiler.compiler, unit.compiled_source, unit.schedule
    try:
        meta = json.loads(compiled.so_path.with_suffix(".meta.json").read_text("utf-8"))
        compiler = str(meta["cc"])
    except (OSError, ValueError, KeyError):
        raise NotRead(
            "the kernel was loaded from the cache, and its compiler is not recorded; "
            "Schedule.compile_c() of its schedule can be read"
        ) from None
    _symbol, shim, _types = _called(compiled.name, compiled.c_params)
    source = compiled.c_source + shim
    ec = getattr(compiled, "_entry_check_artifact", None)
    if ec is not None and getattr(ec, "c_source", ""):
        source = source + "\n" + ec.c_source
    return compiler, source, None


def _with_lines(compiled: Any, compiler: str, source: str) -> str:
    """The disassembly of the library in use, with the lines of the C.

    They come from a second build with ``-g1``, which has to have the same code.
    """
    used = _disassembled(compiled.so_path)
    with tempfile.TemporaryDirectory(prefix="loopty_machine_code_") as where:
        path = Path(where) / "kernel.c"
        path.write_text(source, encoding="utf-8")
        built = path.with_suffix(".so")
        _run([compiler, *compiled.compile_flags, "-g1", str(path), "-o", str(built),
              "-lm"], cwd=where)
        lined = _disassembled(built)

    def plain(text: str) -> dict[str, list[Instruction]]:
        return {
            name: [replace(ins, line=None) for ins in code]
            for name, code in read_disassembly(text).items()
        }

    if plain(used) != plain(lined):
        raise NotRead(
            "a second build, for the line numbers, has other instructions than the "
            "library in use. A library that holds several kernels is not read; "
            "compile_c() of one schedule makes one alone"
        )
    return lined


def read_machine_code(compiled: Any) -> MachineCodeReport:
    """Read the machine code of a kernel that ``compile_c()`` built.

    ``loopty.perf.tools.inspect(compiled)`` is the same. Nothing is run or timed.
    """
    from loopty.backends.native_c import NativeCKernel

    while not isinstance(compiled, NativeCKernel) and hasattr(compiled, "_inner"):
        compiled = compiled._inner
    if not isinstance(compiled, NativeCKernel):
        return MachineCodeReport(
            getattr(compiled, "name", type(compiled).__name__),
            not_checked=f"A {type(compiled).__name__} is not a kernel that compile_c() "
            "of a schedule built from C.",
        )
    try:
        compiler, source, schedule = _build_of(compiled)
        bits = _vector_bits(compiler, compiled.compile_flags)
        text = _with_lines(compiled, compiler, source)
    except NotRead as why:
        said = str(why)
        return MachineCodeReport(
            compiled.name, not_checked=f"{said[0].upper()}{said[1:]}.", c_source=source
            if "source" in locals() else compiled.c_source,
        )
    from loopty.backends.toolchain import compiler_kind

    version = _run([compiler, "--version"]).splitlines()[0]
    number = re.search(r"\d+(?:\.\d+)+", version)
    called = f"{compiler_kind(version)}{' ' + number[0] if number else ''}"
    names = _Statements(schedule, source)
    report = report_of(
        text, source, kernel_name=compiled.name, compiler=called, vector_bits=bits,
        statements=names.at_line,
    )
    if report.not_checked:
        return report
    if names.failure:
        return replace(report, invariants_not_checked=names.failure)
    return replace(report, findings=(*report.findings, *names.invariants(
        report.loops, any(f in ("-ffast-math", "-Ofast", "-fassociative-math")
                          for f in compiled.compile_flags)
    )))


# }}}


# {{{ Loopty's own kernel: the statement of a line, and what stays the same in a loop


class _Statements:
    """What Loopty knows of the statements behind the C of ``schedule``."""

    def __init__(self, schedule: Any, source: str) -> None:
        self.failure = ""
        self.at_line: dict[int, str] = {}
        if schedule is None:
            self.failure = (
                "The kernel was loaded from the cache, without its schedule. "
                "Schedule.compile_c() keeps it."
            )
            return
        from loopty.backends.executor import _resolve
        from loopty.verify.execution_evidence import _linearized

        try:
            term, kernel, _lowering, _target = _resolve(schedule, "c", running=False)
            self.unit = _linearized(kernel)
        except Exception as error:  # noqa: BLE001 - said in the report
            said = (str(error).splitlines() or [""])[0]
            self.failure = f"The loops could not be put in order: {said}"
            return
        self.entry = self.unit.default_entrypoint
        self.stmts = term.stmts
        self._read_lines(source)

    def of(self, insn_id: str) -> Any:
        """The statement that an instruction of loopy's was made from."""
        from loopty.backends.lower import _sanitize

        ids = {_sanitize(stmt.id): stmt for stmt in self.stmts}
        for name in sorted(ids, key=len, reverse=True):
            if insn_id == name or insn_id.startswith(f"{name}_"):
                return ids[name]
        return None

    def shown(self, stmt: Any) -> str | None:
        if stmt is None or not stmt.text:
            return None
        text = " ".join(stmt.text.split())
        text = text if len(text) <= 60 else text[:57] + "..."
        return f"`{text}`" + (f" ({stmt.where})" if stmt.where else "")

    def _read_lines(self, source: str) -> None:
        """The statement of each line of the C that stores into something."""
        writes: dict[str, list[Any]] = {}
        for insn in self.entry.instructions:
            for name in insn.assignee_var_names():
                writes.setdefault(name, []).append(insn)
        c_loops = _loops_in_c(source)
        inames = self.entry.all_inames()
        for number, line in enumerate(source.splitlines(), start=1):
            if (m := _STORES.match(line)) is None:
                continue
            around = {
                c.var for c in c_loops if c.first < number <= c.last and c.var in inames
            }
            found = {
                self.shown(self.of(insn.id))
                for insn in writes.get(m[1], ())
                if around <= insn.within_inames
            }
            if len(found) == 1 and (said := found.pop()):
                self.at_line[number] = said

    def invariants(self, loops: Sequence[Loop], reorders: bool) -> list[Finding]:
        """What Loopty's code computes again and again, and the compiler left there."""
        from loopty.schedule.hoist import left_inside

        called = {name for o in loops for name in (*o.math_calls, *o.vector_math_calls)}
        out = []
        for left in left_inside(self.unit):
            if left.factor:
                if reorders:  # then the compiler may do it
                    continue
            elif not {_math_name(name) or name for name in left.calls} & called:
                continue  # the compiler moved it out
            stmt = self.of(left.insn_id)
            said = self.shown(stmt)
            subject = said or f"A statement in the loop over {left.loop}"
            turn = f"in each turn of the loop over {left.loop}, and it stays the same."
            shown = left.shown.replace("\u0332", "")  # loopy underlines a function
            if left.factor:
                text = f"{subject} multiplies by {shown} {turn} " + (
                    f"Take it out of the sum over {left.loop}. The last bits may "
                    "change."
                    if left.of_a_sum
                    else "Write these factors first, so that Loopty or the compiler "
                    "moves them. The last bits may change."
                )
            else:
                over = "".join(f"k.{name}, " for name in left.over).rstrip()
                array = stmt.assignee.array if stmt is not None else "y"
                text = f"{subject} computes {shown} {turn} " + (
                    f"Schedule.precompute(k.{array}, over=({over}), name='t') computes "
                    "it once and stores it."
                    if left.over
                    else "Give it a name before the loops."
                )
            out.append(Finding("invariant", text, None, said))
        return out


# }}}
