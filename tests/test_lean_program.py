"""The Lean meaning of a kernel: its checks, its axioms, and its agreement.

``verified/Program.lean`` says what a kernel means and ``verified/Reorder.lean``
proves what a legal reordering preserves. That the definitions there mean what
``interpret()`` computes is not proved. It is tested here: Lean runs the exported
program on symbols, and the value it leaves in each cell, computed with numpy,
has to be the interpreter's, bit for bit.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import json
import math
import operator
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import islpy as isl
import numpy as np
import pytest

from loopty import Arr
from loopty.ir import interpret as interpreter
from loopty.ir.contract import convert_scalar
from loopty.ir.lean_program import NotExpressible, export
from loopty.ir.term import ArrType

VERIFIED = Path(__file__).resolve().parent.parent / "verified"

#: Lean's own axioms. ``sorryAx`` and ``Lean.ofReduceBool`` are not among them.
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "verified_export", VERIFIED / "export.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exported = _load()
kernels = exported.lean_programs


# {{{ the exporter


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("gather", r"subscript x\[ix\[i\]\].*depends on data, ix\[i\]"),
        ("rows", "val is ragged"),
        ("chosen", r"the condition x\[i\] > 0 .* depends on data, x\[i\]"),
        ("nearest", "takes an argmin"),
    ],
)
def test_the_exporter_names_what_it_cannot_say(name: str, reason: str) -> None:
    with pytest.raises(NotExpressible, match=reason):
        export(getattr(kernels, name).term)


def test_the_committed_kernels_are_the_exported_ones() -> None:
    pytest.importorskip("loopy")
    assert VERIFIED.joinpath("Kernels.lean").read_text() == exported.text()


def test_a_condition_that_follows_from_the_others_is_left_out() -> None:
    term = kernels.triangle.term
    more = tuple(
        dataclasses.replace(
            stmt, domain=stmt.domain.intersect_params(isl.Set("[n] -> { : n >= 0 }"))
        )
        for stmt in term.stmts
    )
    program = export(dataclasses.replace(term, stmts=more))
    assert program.text == export(term).text
    assert "(.le (.const 0) (.var 0))" not in program.text


def test_an_accumulator_belongs_to_the_loops_around_it() -> None:
    program = export(kernels.nested.term)
    assert program.sizes == ("m", "n")
    assert program.scratch == ("S0.sum0", "S0.sum1", "S0.sum2")
    assert [role for _, role in program.statements].count("start") == 3
    assert program.statements[-1] == ("S0", "store")


# }}}


# {{{ Lean


def _lean_command() -> str:
    found = shutil.which("lean")
    if found is None or os.environ.get("LANKY_LEAN_DISABLE"):
        reason = "Lean is disabled" if found else "no lean on PATH"
        if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
        pytest.skip(reason)
    return found


@pytest.fixture(scope="module")
def lean(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Run a Lean text against the compiled files of ``verified/``."""
    command = _lean_command()
    built = tmp_path_factory.mktemp("verified")
    environment = {**os.environ, "LEAN_PATH": str(built)}

    def run(*arguments: str, text: str | None = None) -> str:
        done = subprocess.run(
            [command, *arguments], cwd=VERIFIED, env=environment, input=text,
            capture_output=True, text=True, timeout=600,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    modules = ("Program", "Reorder", "Sums", "Certificate", "Remap", "Batch",
               "Kernels", "Examples",
               "Storage", "Value", "Rounding", "Run", "Exact", "Judge", "Standard",
               "Within", "Enclose", "Written", "Values")
    for name in modules:
        said = run("-o", str(built / f"{name}.olean"), f"{name}.lean")
        # A sorry is a warning, and so would be a proof that no longer closes.
        assert not said, said
    return run


@pytest.mark.lean
def test_lean_accepts_the_examples_with_no_axioms_of_their_own(lean: Any) -> None:
    """Examples.lean holds the accepted reorderings and the refused ones."""
    said = " ".join(lean("Axioms.lean").split())
    wanted = re.findall(r"#print axioms (\S+)", VERIFIED.joinpath("Axioms.lean")
                        .read_text())
    found = re.findall(r"'Loopty\.(\S+)' (?:depends on axioms: \[([^\]]*)\]|does not)",
                       said)
    assert [name for name, _ in found] == wanted
    assert {"check_sound", "Legal.same_memory", "same_memory"} <= set(wanted)
    for name, axioms in found:
        assert set(axioms.split(", ")) <= ALLOWED | {""}, name


@pytest.mark.lean
def test_lean_refuses_a_false_acceptance(lean: Any) -> None:
    """The kernel evaluates ``check``: a wrong claim about it does not compile."""
    with pytest.raises(AssertionError, match="false"):
        lean("--stdin", text=(
            "import Examples\nopen Loopty Loopty.Examples Loopty.Kernels\n"
            "example : check waves (skewed 0 false) [6, 4] = true := by "
            "decide +kernel\n"
        ))


# }}}


# {{{ the Lean meaning beside interpret()

#: Runs a program on symbols: every value is the JSON text of how it was made.
SYMBOLS = """\
import Program
open Loopty

def list (l : List String) : String := "[" ++ ", ".intercalate l ++ "]"
def ints (l : List Int) : String := list (l.map toString)

def symbols : Interp String where
  index i := list ["\\"index\\"", toString i]
  lit t := list ["\\"lit\\"", t.quote]
  un op a := list ["\\"op\\"", op.quote, a]
  bin op a b := list ["\\"op\\"", op.quote, a, b]
  tern op a b c := list ["\\"op\\"", op.quote, a, b, c]
  store array v := list ["\\"store\\"", array.quote, v]

def cell (c : Cell) : String := list [c.array.quote, ints c.index]

/-- One line for each instance in the order of the trace, then one for each cell
    written, with the value `exec` leaves there. -/
def report (k : Kernel) (e : Env) : IO Unit := do
  let events := (k.code.trace e).map (·.2)
  for x in events do
    IO.println <| list
      ["\\"ran\\"", toString x.label, cell x.write, list (x.value.reads.map cell)]
  let start : Mem String := fun c => list ["\\"read\\"", cell c]
  let final := k.code.exec symbols e start
  for c in (events.map (·.write)).eraseDups do
    IO.println <| list ["\\"left\\"", cell c, final c]
  IO.println "\\"done\\""
"""


def _random(shape: tuple[int, ...], dtype: Any = np.float64) -> Arr:
    values = np.random.default_rng(7).standard_normal(shape)
    if np.dtype(dtype).kind == "i":
        return Arr.from_numpy(np.arange(1, values.size + 1).reshape(shape))
    return Arr.from_numpy((values + 0.1).astype(dtype))


def _taylor(p: int) -> dict[str, Arr]:
    example = importlib.import_module("taylor_reconstruction")
    return {"c": example.stored(p), "R": Arr.zeros(example.TRIANGLE, p=p)}


def _mixed(n: int) -> dict[str, Any]:
    arrays = {name: _random((n,)) for name in "xy"}
    return {"a": 0.25, "w": _random((n,), np.float32), **arrays}


def _cases() -> dict[str, tuple[Any, dict[str, int], Callable[[], dict[str, Arr]]]]:
    """Each kernel at a few sizes, with a function that makes its arguments anew."""
    out = {}

    def add(kernel: Any, sizes: dict[str, int], arguments: Any) -> None:
        shown = "_".join(f"{key}{value}" for key, value in sizes.items())
        out[f"{kernel.term.name}_{shown}"] = (kernel, sizes, arguments)

    def arrays(dtype: Any = np.float64, **shapes: Any) -> Any:
        return lambda: {
            name: _random(shape, dtype) for name, shape in shapes.items()
        }

    for m, n in ((0, 0), (0, 2), (2, 0), (1, 1), (3, 4)):
        both = {"m": m, "n": n}
        add(kernels.matvec, both, arrays(A=(m, n), x=(n,), y=(m,)))
        add(kernels.nested, both, arrays(A=(m, n), w=(n,), z=(m,)))
        add(kernels.largest, both, arrays(A=(m, n + 1), y=(m,)))
        add(kernels.accumulated, both, arrays(np.float32, A=(m, n), y=(m,)))
    for n, t in ((0, 0), (1, 1), (4, 1), (6, 4)):
        add(kernels.waves, {"n": n, "t": t}, arrays(u=(t, n)))
    for n in (0, 1, 4):
        size = {"n": n}
        add(kernels.triangle, size, arrays(a=(n, n), b=(n, n)))
        add(kernels.forward, size, arrays(L=(n, n), b=(n,), x=(n,)))
        add(kernels.running, size, arrays(x=(n,), y=(n,)))
        add(kernels.mixed, size, functools.partial(_mixed, n))
        add(kernels.every_other, size, arrays(np.int64, x=(n,), y=(n,)))
    reconstruct = importlib.import_module("taylor_reconstruction").reconstruct
    for p in (1, 2, 5):
        add(reconstruct, {"p": p}, functools.partial(_taylor, p))
    return out


CASES = _cases()


@pytest.fixture(scope="module")
def reports(lean: Any) -> dict[str, list[Any]]:
    """What Lean says of every case, from one run of Lean."""
    text = [SYMBOLS]
    for name, (kernel, sizes, _) in CASES.items():
        program = export(kernel.term)
        text.append(program.definition(name))
        env = ", ".join(str(sizes[size]) for size in program.sizes)
        text.append(f"#eval report {name} [{env}]\n")
    out, lines = {}, []
    names = iter(CASES)
    for line in lean("--stdin", text="\n".join(text)).splitlines():
        # the first line of a message starts with the place it is about
        said = json.loads(re.sub(r"^\S+: info: ", "", line))
        if said == "done":
            out[next(names)] = lines
            lines = []
        else:
            lines.append(said)
    assert list(out) == list(CASES)
    return out


#: The operations of a term by the names the exporter gives them.
OPERATIONS = {
    ("+", 2): operator.add,
    ("-", 2): operator.sub,
    ("*", 2): operator.mul,
    ("/", 2): operator.truediv,
    ("-", 1): operator.neg,
    ("**", 2): operator.pow,
    (">", 2): operator.gt,
    ("abs", 1): abs,
    ("sqrt", 1): np.sqrt,
    ("reduce_max", 2): np.fmax,
    ("cast", 2): lambda value, sort: convert_scalar(sort.dtype, value),
}


class _Values:
    """The values of Lean's symbols, on one kernel's arguments."""

    def __init__(self, arguments: dict[str, Arr]) -> None:
        self.arguments = arguments

    def of(self, said: list[Any]) -> Any:
        kind, *rest = said
        if kind == "index":
            return rest[0]
        if kind == "lit":
            named = {"np": np, "inf": math.inf}
            return eval(rest[0], {"__builtins__": {}}, named)  # noqa: S307
        if kind == "read":
            (array, index), = rest
            if not index:
                return np.float64(self.arguments[array])
            return self.arguments[array][index[0] if len(index) == 1 else tuple(index)]
        if kind == "store":
            array, value = rest
            value = self.of(value)
            if array not in self.arguments:
                return value
            return self.arguments[array].numpy().dtype.type(value)
        op, *operands = rest
        if op == "?:":
            condition, then, otherwise = operands
            return self.of(then if self.of(condition) else otherwise)
        return OPERATIONS[op, len(operands)](*map(self.of, operands))


@pytest.mark.lean
@pytest.mark.parametrize("case", CASES)
def test_the_lean_meaning_is_the_interpreters(
    case: str, reports: dict[str, list[Any]]
) -> None:
    kernel, _, arguments = CASES[case]
    term = kernel.term
    program = export(term)
    log: list[Any] = []
    run = arguments()
    interpreter.interpret(term, run, log=log)
    ran = [said[1:] for said in reports[case] if said[0] == "ran"]

    # The same stores, in the same order.
    stores = [(array, tuple(index)) for label, (array, index), _ in ran
              if program.statements[label][1] == "store"]
    assert stores == [(t.array, t.cell) for t in log if t.kind == "write"]

    # The same reads, the accumulators left out.
    own = {name for name, typ in term.array_types.items() if isinstance(typ, ArrType)}
    reads = sorted(
        (program.statements[label][0], array, tuple(index))
        for label, _, cells in ran for array, index in cells if array in own
    )
    logged = sorted((t.stmt, t.array, t.cell) for t in log if t.kind == "read")
    if '"?:"' in program.text:
        # Lean counts the reads of both branches of a choice.
        assert set(logged) <= set(reads)
    else:
        assert logged == reads

    # The same values, and nothing else changed.
    values = _Values(arguments())
    expected = arguments()
    for said in reports[case]:
        if said[0] == "left" and said[1][0] in expected:
            (array, index), value = said[1:]
            key = index[0] if len(index) == 1 else tuple(index)
            expected[array][key] = values.of(value)
    for name in term.array_types.keys() & expected.keys():
        value = expected[name]
        assert value.numpy().tobytes() == run[name].numpy().tobytes(), name


@pytest.mark.lean
def test_the_comparison_can_fail(lean: Any) -> None:
    """A program with one subscript changed leaves other values."""
    kernel, _, arguments = CASES["matvec_m3_n4"]
    text = export(kernel.term).definition("changed")
    changed = text.replace('⟨"x", [(.var 3)]⟩', '⟨"x", [(.const 0)]⟩')
    assert changed != text
    said = lean("--stdin", text=f"{SYMBOLS}\n{changed}\n#eval report changed [3, 4]\n")
    left = {}
    for line in said.splitlines():
        entry = json.loads(re.sub(r"^\S+: info: ", "", line))
        if entry[0] == "left" and entry[1][0] == "y":
            left[entry[1][1][0]] = _Values(arguments()).of(entry[2])
    run = arguments()
    interpreter.interpret(kernel.term, run)
    assert not np.allclose([left[i] for i in range(3)], run["y"].numpy())


# }}}
