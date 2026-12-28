"""isl decides, Lean checks: loopty's facts stated for Lean from its own description.

Every set loopty builds keeps the text it was written from
(:mod:`loopty.ir.description`), and every schedule step a record of its maps as
written; the statements Lean proves are built from those
(:mod:`loopty.verify.obligations`). The first half of this module needs no Lean:
the text is kept and read back as isl reads it (a differential against isl's
membership at points), the statements say what they should, the facts this
track adds are there (mixed subscripts, definedness inside one kernel, a
schedule's assumptions). The second half runs Lean, and skips without it (or
fails where ``LANKY_LEAN_TEST_REQUIRED`` promises it): every fact of the
examples isl decides is proved, the counterexample of every refused cast is
proved false, and the printer is held to three safeguards, non-vacuity,
mutations Lean has to refuse exactly where isl does, and the printed
predicates against isl at points.
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import queue
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import islpy as isl
import numpy as np
import pytest

pytest.importorskip("loopy")

#: Lean is left on for these, where it is installed (tests/conftest.py).
pytestmark = pytest.mark.lean

from lanky import obligations as lanky_obligations  # noqa: E402
from lanky.lean import statement_of  # noqa: E402
from lanky.ledger import Status  # noqa: E402
from lanky.prelude import Real  # noqa: E402
from lanky.terms import Var, evaluate, render  # noqa: E402

from conftest import close_lean  # noqa: E402
from lines import named, said, where  # noqa: E402
from loopty import Arr, Fin, Schedule, kernel, reduce_sum  # noqa: E402
from loopty.ir.description import (  # noqa: E402
    Unstatable,
    description_of,
    map_text,
    map_text_of,
    parse,
)
from loopty.ir.handles import scope  # noqa: E402
from loopty.schedule import IllegalCast  # noqa: E402
from loopty.verify.array_witness import sample_tables  # noqa: E402
from loopty.verify.obligations import (  # noqa: E402
    cast_obligation,
    lexicographically_before,
)
from loopty.verify.oracle import decide  # noqa: E402
from loopty.verify.typing import RestatedPostcondition  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
KERNELS = ROOT / "tests" / "kernels"

#: Driver/benchmark scripts in ``examples/`` that import kernels from other
#: example modules rather than defining their own ``@kernel`` / ``@program``.
_DRIVER_EXAMPLES = frozenset({"bench_attention.py", "bench_wasm_llm.py"})


def _files(*directories: Path) -> list[Path]:
    """The ``.py`` files of ``directories`` that define kernels or programs."""
    return [
        path
        for where in directories
        for path in sorted(where.glob("*.py"))
        if not (where == EXAMPLES and path.name in _DRIVER_EXAMPLES)
    ]


@pytest.fixture
def path(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """Read frontend examples through the kernels they generate."""
    source = request.param
    if source != EXAMPLES / "array_weak_gradient.py":
        return source
    pytest.importorskip("pytato.transform.lower_to_index_lambda")
    from loopty.ir.xp import program_source

    example = load(source).weak_gradient
    factor = np.ones((3, 1, 1))
    generated = tmp_path / source.name
    generated.write_text(
        program_source(
            example,
            G=np.ones((3, 3, 1, 1, 1, 1)),
            u=np.ones((1, 1, 1, 1)),
            Fr=factor,
            Fs=factor,
            Ft=factor,
        )
    )
    return generated


def load(path: Path) -> Any:
    """Import an example or a test kernel's file as a module of its own.

    A file that cites ``lanky.known`` is skipped where the lanky installed has
    no library of known facts, as the released lanky CI also tests against,
    one that cites the online softmax where that lanky has no
    ``lanky.known.one_more_block``, which the claim rests on, and one that
    tabulates where mpmath, the precision extra, is not installed.
    """
    text = path.read_text(encoding="utf-8")
    if "from lanky.known import" in text and (
        importlib.util.find_spec("lanky.known") is None
    ):
        pytest.skip(f"{path.name} cites lanky.known, which this lanky does not have")
    if "online_softmax" in text and "from loopty.stdlib.attention import" in text:
        import lanky.known

        if not hasattr(lanky.known, "one_more_block"):
            pytest.skip(
                f"{path.name} cites the online softmax, which needs "
                "lanky.known.one_more_block, which this lanky does not have"
            )
    if ".tabulate(" in text and importlib.util.find_spec("mpmath") is None:
        pytest.skip(
            f"{path.name} tabulates, which needs mpmath (loopty's precision extra)"
        )
    name = f"lean_checks_{path.parent.name}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def kernels_of(module: Any) -> list[Any]:
    """The kernels a module defines, in the order it defines them."""
    from loopty.ir.kernel import Kernel

    return [value for value in vars(module).values() if isinstance(value, Kernel)]


def stencil() -> Any:
    return load(EXAMPLES / "stencil_skew.py")


# {{{ the description, kept and read back


def test_a_statements_domain_keeps_the_text_isl_was_given() -> None:
    (stmt,) = stencil().jacobi.term.stmts
    described = description_of(stmt.domain)
    assert described is not None
    assert described.dims == ("t", "i")
    (disjunct,) = described.disjuncts
    # the guard as the trace wrote it, and the loops' bounds
    assert "(t + 1) < nt" in disjunct.constraints
    assert "0 <= i < nx" in disjunct.constraints
    assert set(disjunct.nonneg) == {"nt", "nx"}
    # a set isl computed from it has none: nothing is stated from one
    assert description_of(stmt.domain.coalesce()) is None
    assert description_of(stmt.domain.project_out(isl.dim_type.set, 1, 1)) is None


def test_a_call_renames_the_description_with_the_set() -> None:
    module = load(EXAMPLES / "composition.py")
    term = module.burgers_rhs.term
    for stmt in term.stmts:
        if stmt.id == "f.zeros":
            continue
        described = description_of(stmt.domain)
        assert described is not None, stmt.id
        assert described.renamings, stmt.id


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0 <= i < n", "0 <= i and i < n"),
        ("(t + 1) < nt", "t + 1 < nt"),
        ("floord((a + b), 2) >= 0", "(a + b) // 2 >= 0"),
        ("((i) % 4) = 0", "i % 4 == 0"),
        ("i - j > -3", "i - j > -3"),
        ("(0 <= i) or i >= n", "0 <= i or i >= n"),
        ("2 * i + 1 <= n", "2*i + 1 <= n"),
        # isl's own spellings, which a map given to affine() uses
        ("b0 = 2 a0 + a1", "b0 == 2*a0 + a1"),
        ("2 b1 <= a1 < 2 b1 + 2", "2*b1 <= a1 and a1 < 2*b1 + 2"),
        ("b1 = floor((a1) / 4)", "b1 == a1 // 4"),
        ("-2 (i + 1) >= n", "-2*(i + 1) >= n"),
    ],
)
def test_the_reader_reads_the_text_loopty_writes(text: str, expected: str) -> None:
    assert render(parse(text)) == expected


@pytest.mark.parametrize(
    "text",
    [
        "exists e: i = 2e",
        "i * j < n",
        "i % n = 0",
        "i <",
        "i 2 < n",
        "floor(i / n) = 0",
    ],
)
def test_the_reader_refuses_what_loopty_does_not_write(text: str) -> None:
    with pytest.raises(Unstatable):
        parse(text)


def _member(obj: Any, point: dict[str, int], params: dict[str, int]) -> bool:
    """Whether isl's set holds the point at the parameters."""
    fixed = obj
    for k, name in enumerate(obj.get_var_names(isl.dim_type.param)):
        fixed = fixed.fix_val(
            isl.dim_type.param, k, isl.Val.int_from_si(obj.get_ctx(), params[name])
        )
    for k, name in enumerate(obj.get_var_names(isl.dim_type.set)):
        fixed = fixed.fix_val(
            isl.dim_type.set, k, isl.Val.int_from_si(obj.get_ctx(), point[name])
        )
    return not fixed.is_empty()


#: The most points of a box a domain is compared with isl at, per size.
_POINTS = 64


def _domains(path: Path) -> Iterator[tuple[str, Any, Any]]:
    """Every domain of a file's kernels and programs, a program's in its calls' names.

    Each with the term it belongs to, whose reflections say what a parameter
    a call renamed stands for.
    """
    from loopty.ir.kernel import Kernel
    from loopty.ir.trace import reductions_in

    module = load(path)
    # a program's, for the examples: tracing the test kernels' many programs
    # takes half a minute, and the examples' have the calls' renamings
    programs = [
        value
        for value in vars(module).values()
        if isinstance(value, Kernel)
        and getattr(value, "_is_composition", False)
        and path.parent == EXAMPLES
    ]
    seen_ids: set[int] = set()
    unique_found = []
    for found in [*kernels_of(module), *programs]:
        if id(found) not in seen_ids:
            seen_ids.add(id(found))
            unique_found.append(found)
    for found in unique_found:
        term = found.term
        for stmt in term.stmts:
            yield f"{found.__name__}.{stmt.id}", stmt.domain, term
            if stmt.loop_domain is not None:
                yield f"{found.__name__}.{stmt.id} loops", stmt.loop_domain, term
            for reduction in reductions_in(stmt.expr):
                yield f"{found.__name__}.{stmt.id} sum", reduction.domain, term
        for call in term.calls:
            # the points a call of another kernel is made at, which its
            # arguments' facts are stated over (loopty.ir.calls)
            yield f"{found.__name__} call {call.label}", call.domain, term
            if call.loop_domain is not None:
                label = f"{found.__name__} call {call.label} loops"
                yield label, call.loop_domain, term


@pytest.mark.parametrize(
    "path",
    _files(EXAMPLES, KERNELS),
    indirect=True,
    ids=lambda path: f"{path.parent.name}/{path.name}",
)
def test_the_description_reads_back_as_isl_reads_it(path: Path) -> None:
    """The predicate built from loopty's text holds exactly where isl's set does.

    The differential of the printed predicates against isl's membership:
    every domain of every kernel and program, a program's after its calls'
    renamings, at every point of a box around it, at a few sizes, with each
    array cell a bound reads given a value of its own. The points are read
    by position, since a call renames isl's dimensions and the description
    keeps the callee's names until it is read.
    """
    rng = np.random.default_rng(0)
    checked = 0
    renamed = 0
    for label, domain, term in _domains(path):
        described = description_of(domain)
        if described is None and term.checks:
            # the check a program puts before a call, a statement of its own
            # built from isl's sets, which no fact is stated over for Lean
            continue
        assert described is not None, label
        dims = list(domain.get_var_names(isl.dim_type.set))
        names = list(domain.get_var_names(isl.dim_type.param))
        reflected = {**dict(described.reflected), **dict(term.reflected)}
        arrays: dict[str, Any] = {}
        for expr in reflected.values():
            aggregate = getattr(expr, "aggregate", None)
            if aggregate is not None and aggregate.name not in arrays:
                rank = len(expr.index) if isinstance(expr.index, tuple) else 1
                arrays[aggregate.name] = rng.integers(0, 4, size=(8,) * rank)
        coords = [Var(f"__x{k}") for k in range(len(dims))]
        predicate = described.predicate(coords)
        renamed += bool(described.renamings)
        box = list(itertools.product(range(-1, 4), repeat=len(dims)))
        if len(box) > _POINTS:
            # a seeded sample of a large box, which keeps the test quick
            box = [box[k] for k in sorted(rng.choice(len(box), _POINTS, replace=False))]
        for size in (0, 1, 3):
            sizes = {name: size + 2 for name in names if name not in reflected}
            for point in box:
                where = dict(zip(dims, point, strict=True))
                at = {**dict(zip(described.dims, point, strict=True)), **where, **sizes}
                params = dict(sizes)
                for name in names:
                    if name in reflected:
                        params[name] = int(evaluate(reflected[name], {**at, **arrays}))
                values = {f"__x{k}": v for k, v in enumerate(point)}
                expected = _member(domain, where, params)
                got = bool(evaluate(predicate, {**values, **sizes, **arrays}))
                assert got == expected, (label, point, params, render(predicate))
                checked += 1
    assert checked
    if path.parent == EXAMPLES and path.name in ("composition.py", "travel.py"):
        assert renamed, "a program's domains, after its calls' renamings"


# {{{ the statements


def test_an_in_bounds_fact_is_stated_from_the_kernels_text() -> None:
    from loopty.verify.typing import in_bounds_facts

    term = stencil().jacobi.term
    facts = in_bounds_facts(term, "jacobi")
    fact = next(f for f in facts if "u[t + 1, i]" in f.statement)
    obligation = fact.term.lean_obligation()
    (part,) = obligation.parts
    statement = statement_of(part.term, "jacobi_S0", mathlib=False)
    assert [name for name, _ in statement.binders] == ["nt", "nx", "t", "i"]
    hypotheses = [text for _, text in statement.hypotheses]
    assert hypotheses == [
        "nt ≥ 0",
        "nx ≥ 0",
        "t + 1 < nt",
        "i > 0",
        "i + 1 < nx",
        "0 ≤ t",
        "t < nt",
        "0 ≤ i",
        "i < nx",
    ]
    assert statement.goal == "0 ≤ t + 1 ∧ t + 1 < nt ∧ 0 ≤ i ∧ i < nx"
    assert obligation.decider == "isl"


def test_a_question_isl_alone_is_given_says_so() -> None:
    from loopty.verify.oracle import Empty

    obligation = Empty(isl.Set("{ [i] : 0 <= i < 3 }")).lean_obligation()
    said = "loopty states this kind of fact for isl only"
    assert obligation.declined.startswith(said)


def test_a_set_isl_computed_is_not_stated() -> None:
    from loopty.verify.obligations import in_bounds_obligation

    (stmt,) = stencil().jacobi.term.stmts
    from loopty.ir import flow

    term = stencil().jacobi.term
    cells = flow.cell_set(term.array_types["u"], stmt.assignee.indices)
    places = ((tuple(stmt.assignee.indices), stmt.inames, stmt.domain.coalesce()),)
    verdict = decide(_trivial())
    obligation = in_bounds_obligation(term, places, cells, "u", "u[t + 1, i]", verdict)
    assert "a set isl computed" in obligation.declined


def _trivial() -> Any:
    from loopty.verify.oracle import Empty

    return Empty(isl.Set("{ [i] : 1 = 0 }"))


def test_the_time_vectors_are_compared_with_their_constants_settled() -> None:
    a, b = Var("a"), Var("b")
    assert lexicographically_before([0, a, 1], [1, b, 0]) is True
    assert lexicographically_before([1, a, 0], [0, b, 1]) is False
    assert render(lexicographically_before([0, a, 0], [0, b, 1])) == "a < b or a == b"


def test_a_step_keeps_its_map_as_written() -> None:
    schedule = stencil().skewed()
    skew, tile = schedule._records
    assert skew.text == "skew(jacobi.i, by=jacobi.t)"
    written = skew.maps["S0"]
    assert written.inputs == ("t", "i") and written.outputs == ("t", "i")
    assert written.constraints == ("b0 = a0", "b1 = a1 + 1 * a0")
    assert tile.old["S0"] == ("t", "i")
    assert tile.new["S0"] == ("t_outer", "t_inner", "i_outer", "i_inner")
    assert map_text_of(tile.isl_maps["S0"]) is tile.maps["S0"]


def test_an_affine_map_given_as_text_keeps_its_pieces() -> None:
    found = map_text(
        "{ S0[t, i] -> [a, b] : a = t + i and b = t - i; "
        "S1[t, i] -> [a, b] : a = t + i and b = t - i + 1 }"
    )
    assert set(found) == {"S0", "S1"}
    assert found["S1"].constraints == ("b0 = a0 + a1 and b1 = a0 - a1 + 1",)
    kept = map_text("{ [t, i] -> [t, b] : b = i + t }")[None]
    assert kept.constraints == ("b0 = a0", "b1 = a1 + b0")
    # Codex: pieces of one statement are one piecewise map, every piece kept
    piecewise = map_text(
        "{ [t, i] -> [a, b] : a = t and b = i and i < 4; "
        "[t, i] -> [a, b] : a = t + 1 and b = i and i >= 4 }"
    )[None]
    assert piecewise.constraints == (
        "((b0 = a0 and b1 = a1 and a1 < 4)) or ((b0 = a0 + 1 and b1 = a1 and a1 >= 4))",
    )
    with pytest.raises(Unstatable, match="name its loops differently"):
        map_text(
            "{ [t, i] -> [a, b] : a = t and b = i; [t, j] -> [a, b] : a = t and b = j }"
        )


def test_a_size_called_like_a_coordinate_stays_a_size() -> None:
    # Codex: a size a0 read as the map's first input, and a size called like
    # the reader's placeholder read as the coordinate it stands for
    from loopty.ir.description import Description, Disjunct

    found = map_text("[a0] -> { [i] -> [j] : j = a0 - i }")[None]
    assert found.stems == ("a_", "b")
    relation = render(found.relation({"i": Var("x")}, {"j": Var("y")}))
    assert "a0" in relation and "x" in relation and "y" in relation, relation
    described = Description(
        dims=("i",), disjuncts=(Disjunct(("0 <= i < __loopty_dim0",)),)
    )
    assert render(described.predicate([Var("x")])) == "0 <= x and x < __loopty_dim0"


def test_a_cast_is_stated_one_part_per_dependence_class() -> None:
    module = stencil()
    schedule = module.skewed()
    monotone = schedule.facts()[-1]
    obligation = monotone.term.lean_obligation()
    labels = [part.label for part in obligation.parts]
    # jacobi writes u[t + 1, i] and reads u[t, i - 1] and u[t, i + 1]
    assert len(labels) == 5
    stmt = named(module.jacobi.term, "S0")
    assert (
        f"u[t, i - 1] read by {stmt} after u[t + 1, i] is written by the same "
        "statement"
    ) in labels
    bijective = schedule.facts()[-2]
    names = [part.name for part in bijective.term.lean_obligation().parts]
    assert names == ["S0_total", "S0_single_valued", "S0_injective"]
    # isl's functional form of the tile is the witness of its totality, over
    # the instance as the skew left it, which kept t (no copy t_a1 of it)
    (piece,) = bijective.term.lean_obligation().parts[0].hints.witness
    assert [render(value) for value in piece.values] == [
        "t_a // 8",
        "t_a + -8*(t_a // 8)",
        "i_a1 // 8",
        "i_a1 + -8*(i_a1 // 8)",
    ]


def test_a_cast_states_no_copy_of_a_loop_a_step_keeps() -> None:
    """A stage's loop that the step's map equates with a loop before it is that loop.

    Every step gave each loop of a statement a fresh variable, and the
    equation ``t_a1 = t_a`` for a loop it keeps, so a chain of eight steps
    stated eight copies of every loop, and Lean elaborated each copy and
    searched with it. The step's map as written still relates the stages:
    only the copies it equates are gone, here the skew's ``t``.
    """
    from lanky.terms import Comparison, conjuncts

    module = stencil()
    schedule = module.skewed()
    skew, _tile = schedule._records
    assert skew.maps["S0"].constraints[0] == "b0 = a0"
    monotone = schedule.facts()[-1]
    for part in monotone.term.lean_obligation().parts:
        names = {var.name for var, _ in part.term.binders}
        # the skew keeps t and moves i
        assert {"t_a", "i_a", "i_a1"} <= names, names
        assert not names & {"t_a1", "t_b1"}, names
        copies = [
            render(hypothesis)
            for hypothesis in conjuncts(part.term.guard)
            if isinstance(hypothesis, Comparison)
            and hypothesis.operator == "=="
            and {render(hypothesis.left), render(hypothesis.right)} <= names
            and {render(hypothesis.left)[:1], render(hypothesis.right)[:1]} == {"t"}
        ]
        assert not copies, copies


def test_a_bound_stated_twice_is_one_hypothesis() -> None:
    """``x >= 0`` beside ``0 <= x`` is one hypothesis, kept as first written."""
    from lanky.terms import Comparison, conjuncts

    from loopty.verify.obligations import Claim

    claim = Claim(None)
    (x,) = claim.coordinates(["x"])
    claim.hypotheses += [
        Comparison(x, ">=", 0),
        Comparison(0, "<=", x),
        Comparison(x, ">", 1),
        Comparison(1, "<", x),
        Comparison(x, "<", 9),
    ]
    closed = claim.close(Comparison(x, ">=", 2))
    assert [render(part) for part in conjuncts(closed.guard)] == [
        "x >= 0",
        "x > 1",
        "x < 9",
    ]


def _device_launches() -> list[tuple[str, Any]]:
    """The demos' casts that put loops on hardware axes, each with its schedule."""
    hexahedra = load(EXAMPLES / "hexahedra.py")
    qbx = load(EXAMPLES / "layer_potential.py")
    assembly = load(EXAMPLES / "assembly.py")
    out = [
        (f"{operator} {schedule.term.name}", schedule)
        for operator in ("grad", "div")
        for schedule in hexahedra.passes_on_a_device(operator)
    ]
    out.append(("sumpy's tile", qbx.sumpy_tile("c")))
    out.append(("Kulkarni's split", assembly.kulkarni(atomic=True)))
    advection = load(EXAMPLES / "advection.py")
    out += [
        (f"advection {split} {schedule.term.name}", schedule)
        for split in advection.SPLITS
        for schedule in advection.launches(split)
    ]
    out.append(
        (
            "libParanumal's lift, atomic",
            Schedule(advection.lift_on_faces)
            .atomic(advection.lift_on_faces.rhs)
            .tag(
                {
                    advection.lift_on_faces.e: "g.0",
                    advection.lift_on_faces.a: "l.1",
                    advection.lift_on_faces.b: "l.0",
                }
            ),
        )
    )
    return out


def test_a_cast_on_a_hardware_axis_keeps_each_class_on_one_work_item() -> None:
    hexahedra = load(EXAMPLES / "hexahedra.py")
    _first, along_s, _last = hexahedra.passes_on_a_device()
    (monotone,) = [fact for fact in along_s.facts() if fact.kind == "monotone"]
    assert monotone.statement.endswith("forward, within one work item")
    obligation = monotone.term.lean_obligation()
    assert not obligation.declined
    names = [part.name for part in obligation.parts]
    assert names == ["dependence_0", "dependence_0_work_item"]
    together = obligation.parts[1]
    stmt = named(hexahedra.along_s.term, "S0")
    assert together.label == (
        f"vs[q, e, k, j, i] written again by {stmt} after vs[q, e, k, j, i] is "
        "written by the same statement, on one work item"
    )
    # each axis's loop, less where loopy starts it, is the work item; the
    # step keeps every loop, so they are the instance's own, with no copy
    assert render(together.term.body) == (
        "e_a == e_b and i_a == i_b and j_a == j_b and k_a == k_b"
    )


def test_a_programs_cast_names_each_cell_by_the_loops_the_source_names() -> None:
    # A program renames its calls' loops apart (box_0, a_0); a part's label
    # names each cell with the loops the source writes (#307), as a fact does
    l2p = load(EXAMPLES / "l2p.py")
    labels = []
    for schedule in (l2p.fused, l2p.contracted):
        for fact in schedule.facts():
            if fact.kind == "monotone":
                labels += [part.label for part in cast_obligation(fact.term).parts]
    assert labels
    renamed = [label for label in labels if re.search(r"\b[a-z]+_[0-9]+\b", label)]
    assert not renamed, renamed
    assert any(label.startswith("R[box, a, b] written again by ") for label in labels)
    # no read sees the zeros R and C are made with, so the schedules run
    # without them (#290), and no part names them
    assert not any("zeros" in label for label in labels), labels


@kernel
def doubled_inner(x: Arr[Fin[n], Real], f: Arr[Fin[n], Real]):  # noqa: F821
    """Each cell but the first twice ``x``'s; the first keeps its zero."""
    for i in f.dom:
        if i > 0:
            f[i] = 2.0 * x[i]


@kernel
def one_more(f: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """Each cell one more than ``f``'s, the zero at ``f[0]`` included."""
    for i in y.dom:
        y[i] = f[i] + 1.0


@kernel
def padded_once_more(x, y):
    """``f[0]`` is the zero ``f`` is made with, which ``one_more`` reads."""
    f = Arr.zeros_like(x)
    doubled_inner(x, f)
    one_more(f, y)


def test_a_cast_names_the_zeros_a_read_sees_by_the_array_they_zero() -> None:
    # one_more reads the zero at f[0], so the zeros are kept (#290); they run
    # in loops the program made, and a part names them as what they are, the
    # cell they write as a cell of f, and the cell the other statement
    # reaches as the same cell (#307)
    fused = Schedule(padded_once_more).fuse(
        padded_once_more.doubled_inner.i, padded_once_more.one_more.i
    )
    labels = [
        part.label
        for fact in fused.facts()
        if fact.kind == "monotone"
        for part in cast_obligation(fact.term).parts
    ]
    zeros = (
        "the zeros of padded_once_more.f "
        f"({where(padded_once_more, 'f = Arr.zeros_like')})"
    )
    stored = said(doubled_inner, "f[i] = 2.0 * x[i]")
    assert (
        f"a cell of f written again by {zeros} after f[i] is written by {stored}"
    ) in labels, labels
    assert (
        f"f[i] written again by {stored} after the same cell is written by {zeros}"
    ) in labels, labels


def test_a_refused_cast_is_stated_with_isls_pair() -> None:
    module = stencil()
    with pytest.raises(IllegalCast) as refused:
        Schedule(module.jacobi, target="c", sizes={"nt": 16, "nx": 16}).tile(
            module.jacobi.t, module.jacobi.i, 8, 8
        )
    obligation = refused.value.fact.term.lean_obligation()
    counter = obligation.counterexample
    assert counter is not None
    # the pair as the refusal names it
    assert counter.text == (
        f"{named(module.jacobi.term, 'S0')} at t=0, i=8 and the same statement at "
        "t=1, i=7, where nt=16, nx=16"
    )
    assert counter.point["t_a"] == 0 and counter.point["i_b"] == 7
    assert counter.point["t_outer_a1"] == 0 and counter.point["i_outer_a1"] == 1


def test_a_refused_cast_with_no_pair_is_not_offered_to_lean_as_a_claim() -> None:
    # A refused cast is checked at isl's pair; with no pair to check (a
    # refused bijection, or a reversal isl did not attribute), its parts are
    # not offered as a claim, which would read proved where isl refused.
    from dataclasses import replace

    from loopty.verify.obligations import REFUTED_UNSTATED

    with pytest.raises(IllegalCast) as refused:
        Schedule(stencil().jacobi, sizes={"nt": 8, "nx": 8}).affine(
            "{ [t, i] -> [a, b] : a = t + i and b = 0 }"
        )
    fact = refused.value.fact
    assert fact.kind == "bijective" and fact.term.refuted
    assert fact.term.lean_obligation().declined == REFUTED_UNSTATED
    jacobi = stencil().jacobi
    with pytest.raises(IllegalCast) as reversed_:
        Schedule(jacobi, sizes={"nt": 8, "nx": 8}).tile(jacobi.t, jacobi.i, 4, 4)
    cast = reversed_.value.fact.term
    assert cast.refuted and cast.lean_obligation().counterexample is not None
    unattributed = replace(cast, refusal=None)
    assert unattributed.lean_obligation().declined == REFUTED_UNSTATED


def test_a_cast_after_a_substitution_states_the_reads_it_computes_again() -> None:
    # After substitute("f"), divergence reads u where it read f, at the cell
    # the flux's instance that stored f read: a class per write of u (bump's),
    # in the order of the write and that instance (#187). The producer and
    # the zeros run no more and are in no class.
    windows = load(KERNELS / "windows.py")
    monotone = windows.substituted.facts()[-1]
    obligation = cast_obligation(monotone.term)
    assert not obligation.declined
    carried = [part for part in obligation.parts if part.name.startswith("carried_")]
    term = windows.bumped_after.term
    bump, divergence, flux = (
        named(term, stmt_id) for stmt_id in ("bump.S0", "divergence.S0", "flux.S0")
    )
    assert [part.label for part in carried] == [
        f"u[k] overwritten by {bump} after u[i + 1] is read by {divergence}, "
        f"through {flux}",
        f"u[i + 1] read by {divergence} after u[k] is written by {bump}, "
        f"through {flux}",
        f"u[k] overwritten by {bump} after u[i - 1] is read by {divergence}, "
        f"through {flux}",
        f"u[i - 1] read by {divergence} after u[k] is written by {bump}, "
        f"through {flux}",
    ]
    assert not any(
        flux in part.label or "the zeros of" in part.label
        for part in obligation.parts
        if not part.name.startswith("carried_")
    )


def test_a_substitutions_definedness_is_stated_with_its_last_writer() -> None:
    # Every read of f is of a cell flux.S0 stored before it, a ∀∃ whose
    # witness is isl's last writer, as a kernel's definedness is (#187).
    module = load(EXAMPLES / "fusion.py")
    (fact,) = [
        fact for fact in module.substituted.facts() if fact.kind == "definedness"
    ]
    assert (fact.status, fact.decided_by) == (Status.DECIDED, "isl")
    obligation = fact.term.lean_obligation()
    assert not obligation.declined
    assert [part.name for part in obligation.parts] == ["read_0", "read_1"]
    assert all(part.hints.witness for part in obligation.parts)


def test_a_rewritten_layout_is_stated_as_the_induction_step() -> None:
    # The row starts: each write of off stores the value its cell holds,
    # where off starts at 0 and steps by cnt, with the step taken at the
    # cell written. By induction: each write's discharge question (#186).
    travel = load(EXAMPLES / "travel.py")
    (fact,) = [f for f in travel.through.facts() if f.kind == "layout"]
    parts = fact.term.lean_obligation().parts
    assert [part.name for part in parts] == ["scan_S0_keeps", "scan_S1_keeps"]
    assert parts[1].hints.instances
    wrong = load(KERNELS / "travel_wrong.py")
    (fact,) = [
        f
        for f in wrong.two_buffers.facts()
        if f.kind == "layout" and "wt2" in f.statement
    ]
    parts = fact.term.lean_obligation().parts
    assert [part.name for part in parts] == [
        "scan_flat_2_S0_claim",
        "scan_flat_2_S1_claim",
    ]


def _pugh() -> Any:
    from lanky.prelude import Int
    from lanky.terms import Forall, LogicalAnd

    x, y = Var("x"), Var("y")
    hypotheses = (
        11 * x + 13 * y >= 27,
        11 * x + 13 * y <= 45,
        7 * x - 9 * y >= -10,
        7 * x - 9 * y <= 4,
    )
    return Forall(((x, Int), (y, Int)), False, LogicalAnd(hypotheses))


def test_isl_splits_a_part_by_the_rational_bounds_of_a_variable() -> None:
    """Pugh's example: rational points, no integer ones, which omega cannot tell.

    The split is on the variable the rational relaxation confines to the
    fewest integers, read off isl's set scaled by 64 and rounded outward.
    """
    from loopty.verify.obligations import shadow_hints

    (split,) = shadow_hints(_pugh()).splits
    text = render(split)
    assert text in ("x == 0 or x == 1 or x == 2 or x == 3", "x == 1 or x == 2"), text


def test_isl_splits_a_disjunctive_hypothesis_on_the_disjuncts_it_allows() -> None:
    """The level that carries a dependence: the source order's disjuncts isl allows."""
    from lanky.prelude import Int
    from lanky.terms import Forall, LogicalAnd, LogicalOr

    from loopty.verify.obligations import shadow_hints

    a, b = Var("a"), Var("b")
    source = LogicalOr((a < b, LogicalAnd((a == b, a + 1 < b))))
    term = Forall(((a, Int), (b, Int)), a <= b, LogicalAnd((a >= 0, source)))
    splits = shadow_hints(term).splits
    assert [render(split) for split in splits] == ["a < b"]


# }}}


# {{{ what this track adds to the ledger


@kernel
def gather(
    cell: Arr[Fin[nc], Fin[3], Fin[nv]],  # noqa: F821
    X: Arr[Fin[nv], Fin[2], Real],  # noqa: F821
    g: Arr[Fin[nc], Fin[3], Fin[2], Real],  # noqa: F821
):
    """Gather each cell's vertex coordinates, PyOP2's pack."""
    for c in g.dom:
        for k in g.dom[c]:
            for d in g.dom[c, k]:
                g[c, k, d] = X[cell[c, k], d]


def test_a_mixed_subscript_is_in_bounds_by_type_and_isl() -> None:
    """``X[cell[c, k], d]``: the vertex by its sort, the coordinate by isl (#17).

    It used to be ``assumed``: the by-type rule wanted every axis typed, and
    isl was not asked of an index that is not affine.
    """
    from loopty.verify.oracle import IslOracle

    fact = next(
        f for f in gather.facts() if f.statement.startswith("X[cell[c, k], d]")
    )
    assert fact.statement == (
        "X[cell[c, k], d] is in bounds for every instance of "
        f"{said(gather, 'g[c, k, d] = X[cell[c, k], d]')} "
        "(cell[c, k] : Fin(nv), by type)"
    )
    decided = IslOracle().establish(fact)
    assert decided.status is Status.DECIDED and decided.decided_by == "isl"
    obligation = fact.term.lean_obligation()
    (part,) = obligation.parts
    text = render(part.term)
    assert "0 <= cell[c, k]" in text and "cell[c, k] < nv" in text


@kernel
def shifted_gather(
    cell: Arr[Fin[nc], Fin[3], Fin[nv]],  # noqa: F821
    X: Arr[Fin[nv], Fin[2], Real],  # noqa: F821
    g: Arr[Fin[nc], Fin[3], Fin[2], Real],  # noqa: F821
):
    for c in g.dom:
        for k in g.dom[c]:
            for d in g.dom[c, k]:
                g[c, k, d] = X[cell[c, k], d + 1]


def test_lean_confirms_isls_counterexample_to_a_mixed_gather(lean: Any) -> None:
    from lanky.obligations import Counterexample

    from loopty.verify.oracle import IslOracle

    if "tables" not in Counterexample.__dataclass_fields__:
        pytest.skip("this lanky does not accept array-valued counterexamples")
    fact = next(f for f in shifted_gather.facts() if f.statement.startswith("X[cell["))
    refuted = IslOracle().establish(fact)
    assert refuted.status is Status.REFUTED
    counter = fact.term.lean_obligation().counterexample
    assert counter is not None
    row = counter.point
    assert row["d"] == 1 and 0 <= counter.tables["cell"][row["c"], row["k"]] < row["nv"]
    checked = lean.establish(refuted)
    assert checked.provenance.get("lean_refuted_by") == "decide", checked.provenance


def test_a_sampled_array_keeps_one_value_at_equal_indices() -> None:
    from lanky.prelude import Fn, Int
    from lanky.terms import Forall

    table, nested, i, j = (Var(name) for name in ("table", "nested", "__cell0", "j"))
    variables = ((table, Fn[Int, Int]), (nested, Fn[Int, Int]), (i, Int), (j, Int))
    part = lanky_obligations.Part("cell", "two reads", Forall(variables, True, i == j))
    assert sample_tables(part, [table[i] != table[j]]) is None
    point, tables = sample_tables(part, [i == -1, table[i] == 3, nested[table[j]] == 9])
    assert point["__cell0"] == point["j"] == -1
    assert tables == {"table": {(-1,): 3}, "nested": {(3,): 9}}


@kernel
def gather_twice(
    face: Arr[Fin[nf], Fin[3], Fin[n]],  # noqa: F821
    u: Arr[Fin[ne], Fin[n], Real],  # noqa: F821
    g: Arr[Fin[ne], Fin[nf], Fin[3], Real],  # noqa: F821
):
    """Each element's values at its face nodes, read twice: an upwind flux's shape."""
    for e in g.dom:
        for f in g.dom[e]:
            for k in g.dom[e, f]:
                g[e, f, k] = u[e, face[f, k]] * u[e, face[f, k]] + u[e, face[f, k]]


def test_a_mixed_subscript_read_twice_in_a_statement_is_one_place() -> None:
    """``u[e, face[f, k]]`` three times in one statement: one fact, decided.

    It used to be ``assumed`` ("the index is not quasi-affine"): the rule for
    mixed subscripts took only an access made once, and a flux reads the
    value inside the element twice, in its average and in its jump.
    """
    from loopty.verify.oracle import IslOracle

    (fact,) = [f for f in gather_twice.facts() if f.statement.startswith("u[")]
    assert fact.statement == (
        "u[e, face[f, k]] is in bounds for every instance of "
        f"{said(gather_twice, 'g[e, f, k] = ...', 'g[e, f, k] =')} "
        "(face[f, k] : Fin(n), by type)"
    )
    decided = IslOracle().establish(fact)
    assert decided.status is Status.DECIDED and decided.decided_by == "isl"
    (part,) = fact.term.lean_obligation().parts
    assert "face[f, k] < n" in render(part.term)


@kernel
def jacobian(
    cell: Arr[Fin[nc], Fin[3], Fin[nv]],  # noqa: F821
    X: Arr[Fin[nv], Fin[2], Real],  # noqa: F821
    J: Arr[Fin[nc], Real],  # noqa: F821
):
    """Each cell's Jacobian determinant: the first corner is read twice per axis."""
    for c in J.dom:
        J[c] = (X[cell[c, 1], 0] - X[cell[c, 0], 0]) * (
            X[cell[c, 2], 1] - X[cell[c, 0], 1]
        ) - (X[cell[c, 2], 0] - X[cell[c, 0], 0]) * (
            X[cell[c, 1], 1] - X[cell[c, 0], 1]
        )


def test_a_mixed_subscript_a_statement_reads_twice_is_one_place() -> None:
    """``X[cell[c, 0], 0]`` twice in one statement is one access, decided by isl.

    It was ``assumed``: the places of one access were one each only where the
    statement read it once, and an inlined element kernel reads a corner for
    two entries of its Jacobian.
    """
    from loopty.verify.oracle import IslOracle

    statement = (
        "X[cell[c, 0], 0] is in bounds for every instance of "
        f"{said(jacobian, 'J[c] = ...', 'J[c] =')} (cell[c, 0] : Fin(nv), by type)"
    )
    (fact,) = [f for f in jacobian.facts() if f.statement == statement]
    decided = IslOracle().establish(fact)
    assert decided.status is Status.DECIDED and decided.decided_by == "isl"
    assert not [
        f for f in jacobian.facts() if f.kind == "in-bounds" and "X[" in f.statement
        and "by type" not in f.statement
    ]


def test_an_array_the_kernel_reads_where_it_wrote_it_has_a_definedness_fact() -> None:
    spmv = load(EXAMPLES / "spmv.py")
    facts = [f for f in spmv.scan.facts() if f.kind == "definedness"]
    term = spmv.scan.term
    assert [f.statement for f in facts] == [
        f"every cell of off that {named(term, 'S1')} reads was written before the "
        f"read, by {named(term, 'S0')} or itself"
    ]
    assert decide(facts[0].term).ok
    obligation = facts[0].term.lean_obligation()
    (part,) = obligation.parts
    pieces = part.hints.witness
    assert [piece.disjunct for piece in pieces] == [0, 1]
    # jacobi reads what u held at its first time level: no fact
    assert not [f for f in stencil().jacobi.facts() if f.kind == "definedness"]


GUARDED = """
from __future__ import annotations

from lanky.prelude import Real
from loopty import Arr, Fin, kernel


@kernel
def guarded(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    for i in y.dom:
        if x[i] > 0:
            y[i] = 1.0
    for j in z.dom:
        z[j] = y[j]
"""


def test_a_write_under_a_guard_isl_cannot_state_shows_nothing_defined(
    tmp_path: Path,
) -> None:
    # S0 stores y[i] only where x[i] > 0, which isl cannot state, so its
    # domain is every i: an instance there is no witness that y[i] was
    # stored, and S1's read of y is not claimed defined (it was, wrongly,
    # decided by isl and proved by Lean from the wide domain).
    path = tmp_path / "guarded.py"
    path.write_text(GUARDED)
    module = load(path)
    first, _second = module.guarded.term.stmts
    assert first.unnarrowed
    assert not [f for f in module.guarded.facts() if f.kind == "definedness"]


def test_a_ragged_rows_bound_reads_back_whatever_the_loops_are_called() -> None:
    # The bound of row r + 1 is cnt[r + 1], in the access's loops; a loop
    # called like a dimension of the cell set (a0) was read as that
    # dimension, which stated cnt[a0 + 2] for Lean where isl had cnt[a0 + 1].
    import pymbolic.primitives as prim

    from loopty.ir import flow
    from loopty.ir.idx import Reflections
    from loopty.ir.term import ArrType

    arrtype = ArrType(
        axes=(prim.Variable("n"), prim.Variable("cnt")),
        dtype=Real,
        ragged=(False, True),
    )
    for row in ("r", "a0", "a1"):
        indices = (Var(row) + 1, Var("j"))
        cells = flow.cell_set(arrtype, indices, reflections=Reflections())
        described = description_of(cells)
        predicate = described.predicate([Var("c0"), Var("c1")], others={row: Var(row)})
        assert f"c1 < cnt[{row} + 1]" in render(predicate), row


def _cell_sets(path: Path) -> Iterator[tuple[str, Any]]:
    """Every set of cells an in-bounds fact of a file states its goal over."""
    module = load(path)
    for found in kernels_of(module):
        for fact in found.facts():
            state = getattr(getattr(fact.term, "lean", None), "state", None)
            if fact.kind != "in-bounds" or state is None:
                continue
            for arg in getattr(state, "args", ()):
                if isinstance(arg, isl.Set) and description_of(arg) is not None:
                    yield f"{found.__name__}: {fact.statement}", arg


@pytest.mark.parametrize(
    "path",
    _files(EXAMPLES, KERNELS),
    indirect=True,
    ids=lambda path: f"{path.parent.name}/{path.name}",
)
def test_the_cells_an_access_is_checked_against_read_back_as_isl_reads_them(
    path: Path,
) -> None:
    """The differential of the goals: an in-bounds fact's cells against isl's.

    The goal of an in-bounds part is the array's cells, read back from
    loopty's text; one weaker than isl's set would let Lean prove an access
    in bounds that is not. At every point of a box, at a few sizes, at a few
    values of the loops a ragged row's bound is written in, and with each
    array a bound reads given values of its own, the predicate holds exactly
    where isl's set does.
    """
    from loopty.ir.description import substitute as _substitute
    from loopty.verify.obligations import _names

    rng = np.random.default_rng(0)
    checked = 0
    for label, cells in _cell_sets(path):
        described = description_of(cells)
        reflected: dict[str, Any] = {}
        for name, expr in described.reflected:
            renamed_name: Any = Var(name)
            renamed_expr = expr
            for keyed in described.renamings:
                mapping = dict(keyed)
                renamed_name = _substitute(renamed_name, mapping)
                renamed_expr = _substitute(renamed_expr, mapping)
            key = renamed_name.name if hasattr(renamed_name, "name") else name
            reflected[key] = renamed_expr
        params = list(cells.get_var_names(isl.dim_type.param))
        dims = list(cells.get_var_names(isl.dim_type.set))
        found: dict[str, int] = {}
        _names(tuple(reflected.values()), found)
        arrays = {
            name: rng.integers(0, 4, size=(8,) * rank)
            for name, rank in found.items()
            if rank
        }
        loops = [
            name
            for name, rank in found.items()
            if not rank and name not in params and name not in dims
        ]
        coords = [Var(f"__x{k}") for k in range(len(dims))]
        for size in (0, 1, 3):
            sizes = {name: size + 2 for name in params if name not in reflected}
            for values in itertools.product(range(3), repeat=len(loops)):
                at = dict(zip(loops, values, strict=True))
                predicate = described.predicate(coords, others=at)
                for point in itertools.product(range(-1, 4), repeat=len(dims)):
                    where = dict(zip(dims, point, strict=True))
                    known = dict(sizes)
                    for name, expr in reflected.items():
                        known[name] = int(
                            evaluate(expr, {**at, **where, **sizes, **arrays})
                        )
                    expected = _member(cells, where, known)
                    values_at = {f"__x{k}": v for k, v in enumerate(point)}
                    got = bool(evaluate(predicate, {**values_at, **sizes, **arrays}))
                    assert got == expected, (label, point, known, render(predicate))
                    checked += 1
    assert checked


@kernel
def axpy(a: Real, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """``y := a x + y``."""
    for i in y.dom:
        y[i] = a * x[i] + y[i]


def test_an_assumption_is_a_fact_the_casts_rest_on() -> None:
    schedule = Schedule(axpy).assume(axpy.n % 4 == 0).split(axpy.i, 4)
    assumption, bijective, monotone = schedule.facts()
    assert assumption.kind == "assumption"
    assert assumption.status is Status.ASSUMED
    assert assumption.statement == (
        "axpy.n % 4 == 0, which axpy is scheduled assuming"
    )
    assert bijective.rests_on == (assumption.id,)
    assert monotone.rests_on == (assumption.id,)
    (part, *_rest) = monotone.term.lean_obligation().parts
    assert "n % 4 == 0" in render(part.term)
    assert schedule.history == ("assume(axpy.n % 4 == 0)", "split(axpy.i, 4)")
    # the casts' status names it shortly, ``decided under assume(axpy.n % 4 == 0)``
    assert assumption.provenance["label"] == "assume(axpy.n % 4 == 0)"


@pytest.mark.parametrize(
    ("condition", "why"),
    [
        (lambda: axpy.n * axpy.n > 4, "isl states affine expressions"),
        (lambda: axpy.n != 4, "an assumption is a comparison of sizes"),
    ],
)
def test_an_assumption_isl_cannot_state_is_refused(condition, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        Schedule(axpy).assume(condition())


def test_an_assumption_is_of_the_kernels_sizes_written_with_their_handles() -> None:
    with pytest.raises(AttributeError, match="axpy has no loop, array, call or size"):
        axpy.m  # noqa: B018
    with pytest.raises(TypeError) as caught:
        Schedule(axpy).assume("n % 4 == 0")
    assert str(caught.value) == (
        "assume() takes a condition of the sizes, written with their handles, "
        "such as axpy.n % 4 == 0, not the string 'n % 4 == 0'"
    )
    both = Schedule(axpy).assume((axpy.n % 4 == 0) & (axpy.n >= 8))
    assert both.history == ("assume((axpy.n % 4 == 0) & (axpy.n >= 8))",)
    with pytest.raises(TypeError, match="Join two with &"):
        Schedule(axpy).assume(4 <= axpy.n <= 8)


def test_a_call_that_breaks_the_assumption_is_refused() -> None:
    from loopty.backends.executor import LoopyExecutor

    schedule = Schedule(axpy).assume(axpy.n % 4 == 0).split(axpy.i, 4)
    run = LoopyExecutor().run
    out = run(schedule, a=2.0, x=np.arange(8.0), y=np.ones(8))
    assert np.allclose(out["y"], 2.0 * np.arange(8.0) + 1)
    refusal = "assumes n % 4 == 0 of its sizes, and here n = 10"
    with pytest.raises(ValueError, match=refusal):
        run(schedule, a=2.0, x=np.arange(10.0), y=np.ones(10))


# }}}


# {{{ with Lean


def _without_lean(reason: str) -> None:
    if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
        pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def lean(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    """A Lean oracle with an open session and a proof cache of its own."""
    from lanky.oracles.lean import LeanOracle, ProofCache

    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_lean("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")))
    available, reason = oracle.availability()
    if not available:
        _without_lean(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        _without_lean(f"the Lean REPL could not be built: {oracle.session.error}")
    oracle.proofs = ProofCache(str(tmp_path_factory.mktemp("proofs")))
    yield oracle
    close_lean(oracle)


#: The facts of each file, collected once for the module: isl decides every
#: fact of a file when it is collected, which for the examples and the test
#: kernels together is minutes, and several tests here walk them all.
_COLLECTED: dict[str, list[Any]] = {}


def _isl_facts(path: Path) -> list[Any]:
    """Every fact of a file with a statement for Lean: kernels', programs', casts'."""
    key = str(path)
    if key not in _COLLECTED:
        _COLLECTED[key] = _collect_isl_facts(path)
    return list(_COLLECTED[key])


def _collect_isl_facts(path: Path) -> list[Any]:
    """:func:`_isl_facts`, collected afresh."""
    from loopty.cli import collect
    from loopty.ir.layout import Layout, SameLayout

    module = load(path)
    facts = []
    for found in kernels_of(module):
        facts.extend(found.facts())
    for value in vars(module).values():
        if isinstance(value, Layout | SameLayout):
            facts.extend(value.facts())
    schedules, _ = collect(module, [])
    for schedule in schedules:
        facts.extend(schedule.facts())
    seen: dict[str, Any] = {}
    for fact in facts:
        seen.setdefault(fact.id, fact)
    for fact in seen.values():
        if isinstance(fact.term, RestatedPostcondition):
            # left out below because Lean declines it, pointing at the callee
            declined = fact.term.lean_obligation().declined
            assert declined and fact.term.kernel in declined, (fact.id, declined)
    return [
        fact
        for fact in seen.values()
        if callable(getattr(fact.term, "lean_obligation", None))
        and fact.status is not Status.REFUTED
        # a program's restatement of a callee's postcondition at its call
        # (#366) is not isl's: its status is the callee's, and Lean declines
        # it by design, pointing at the callee's row
        and not isinstance(fact.term, RestatedPostcondition)
    ]


#: What loopty states for isl alone in the examples, by the words of the
#: statement: nothing, since a rewritten layout (#186), a substitution's
#: definedness and the casts after it (#187), and a cast's work items (#188)
#: are stated. The coverage report lists what is left with the reason
#: (docs/lean-checks.md).
NOT_STATED: tuple[str, ...] = ()

#: The words of a rewrite's row that cites a claim into a program without
#: checking the program against it (``rewrite(..., by=claim, into=program)``).
CITED_NOT_CHECKED = "not checked against"


def test_lean_tracks_input_versions_across_two_intermediates(lean):
    from test_fusion import bump_between_intermediates_and_consumer, chained_then_bump

    safe = chained_then_bump
    for f, g in ((safe.f, safe.g), (safe.g, safe.f)):
        removed = Schedule(safe).substitute(f).substitute(g)
        accepted = removed.fuse(safe.divergence.i, safe.bump.k, shift=1)
        for fact in (*removed.facts()[-3:], *accepted.facts()[-2:]):
            checked = lean.establish(fact)
            assert checked.status is Status.PROVED, (fact.statement, checked.provenance)
        with pytest.raises(IllegalCast) as caught:
            removed.fuse(safe.divergence.i, safe.bump.k)
        assert lean.establish(caught.value.fact).status is Status.REFUTED
    early = bump_between_intermediates_and_consumer
    with pytest.raises(IllegalCast) as caught:
        Schedule(early).substitute(early.g).substitute(early.f)
    assert lean.establish(caught.value.fact).status is Status.REFUTED


def test_lean_checks_the_window_of_a_moved_lagged_read(lean):
    from test_window import fused_through_g, through_g

    fused = fused_through_g()
    f, g = through_g.f, through_g.g
    moved = fused.substitute(g)
    kept = moved.contract(f)
    latest = kept.split(through_g.stored_and_shifted.j, 3)
    for fact in [*kept.facts()[-2:], *latest.facts()[-2:]]:
        checked = lean.establish(fact)
        assert checked.status is Status.PROVED, (fact.statement, checked.provenance)
    with pytest.raises(IllegalCast) as caught:
        fused.contract(f).substitute(g)
    assert lean.establish(caught.value.fact).status is Status.REFUTED
    on_device = fused_through_g("opencl").substitute(g).contract(f)
    with pytest.raises(IllegalCast) as apart:
        on_device.tag(through_g.stored_and_shifted.j, "g.0")
    first, last, _ = apart.value.witness
    assert first[0] == "stored_and_shifted.S0" and last[0] == "lagged.S0"
    assert last[1]["k"] - first[1]["j"] == 3
    assert lean.establish(apart.value.fact).status is Status.REFUTED


def test_lean_checks_visible_initializers_after_owner_coordinates_change(lean):
    from test_work_items import padded_plus_one, reads_neighbor

    k = padded_plus_one
    i = k.doubled_inside.i
    split = Schedule(k, target="opencl").fuse(i, k.plus_one.i).split(i, 4)
    tagged = split.tag({i.outer: "g.0", i.inner: "l.0"})
    for fact in (*split.facts()[-2:], *tagged.facts()[-2:]):
        found = lean.establish(fact)
        assert found.status is Status.PROVED, (fact.statement, found.provenance)
    k = reads_neighbor
    i = k.doubled_inside.i
    split = Schedule(k, target="opencl").fuse(i, k.padded_neighbor.i).split(i, 4)
    with pytest.raises(IllegalCast) as caught:
        split.tag({i.outer: "g.0", i.inner: "l.0"})
    assert lean.establish(caught.value.fact).status is Status.REFUTED



def test_lean_proves_the_windows_and_the_substitution_of_the_test_kernels(
    lean: Any,
) -> None:
    unproved = []
    for path, words in (
        (KERNELS / "windows.py", ""),
        # a window over the statements of called kernels, inlined
        (KERNELS / "calls.py", "sees its slot overwritten"),
        (KERNELS / "travel.py", "stay inside their buffers"),
        (KERNELS / "travel_wrong.py", "stay inside their buffers"),
    ):
        for fact in _isl_facts(path):
            if words not in fact.statement:
                continue
            result = lean.establish(fact)
            if result.status is not Status.PROVED:
                unproved.append((path.name, fact.statement))
    assert not unproved


@pytest.mark.parametrize("path", _files(EXAMPLES), indirect=True, ids=lambda p: p.name)
def test_lean_proves_what_isl_decides_in_every_example(lean: Any, path: Path) -> None:
    unproved = []
    for fact in _isl_facts(path):
        if CITED_NOT_CHECKED in fact.statement:
            # a rewrite into a program that cites a claim it does not check
            # says so in its row, which is worth its runs and not a proof
            continue
        result = lean.establish(fact)
        if result.status is not Status.PROVED:
            why = result.provenance.get("lean_reason") or result.provenance.get(
                "lean_declined"
            )
            unproved.append((fact.statement, why))
    unexpected = [
        (statement, why)
        for statement, why in unproved
        if not any(text in statement for text in NOT_STATED)
        and not _about_reals_without_mathlib(why)
    ]
    assert not unexpected


def _about_reals_without_mathlib(why: Any) -> bool:
    """Whether Lean declined a claim about reals only because Mathlib is not here.

    A kernel's postcondition over a ``Real`` array, and a theorem applied to
    it, are stated in Mathlib's dialect; core Lean has no real numbers, and
    says so. With ``LANKY_LEAN_MATHLIB`` set, they are proved like the rest.
    """
    return not os.environ.get("LANKY_LEAN_MATHLIB") and "real numbers" in str(why)


def _refused_casts() -> list[tuple[str, IllegalCast]]:
    """Every cast the examples refuse, with isl's pair."""
    stencil_module = stencil()
    wave = load(EXAMPLES / "wavefront_acoustic.py")
    fusion = load(EXAMPLES / "fusion.py")
    windows = load(KERNELS / "windows.py")
    sizes = {"nt": wave.NT, "nx": wave.NX}
    asks = [
        (
            "the stencil's rectangular tile",
            lambda: Schedule(
                stencil_module.jacobi, target="c", sizes={"nt": 16, "nx": 16}
            ).tile(stencil_module.jacobi.t, stencil_module.jacobi.i, 8, 8),
        ),
        (
            "the wavefront's rectangular tile",
            lambda: Schedule(wave.acoustic, target="c", sizes=sizes).tile(
                wave.acoustic.t, wave.acoustic.i, 4, 8
            ),
        ),
        (
            "the space-first diamond",
            lambda: Schedule(wave.acoustic, target="c", sizes=sizes).affine(
                wave.DIAMOND_SPACE_FIRST
            ),
        ),
        (
            "the diamond's tile",
            lambda: _diamond_tile(wave),
        ),
        (
            "a fusion one step early",
            lambda: Schedule(fusion.burgers_rhs, sizes={"n": fusion.N}).fuse(
                fusion.burgers_rhs.flux.j, fusion.burgers_rhs.divergence.i
            ),
        ),
        (
            "a window of two cells",
            lambda: windows.fused.contract(windows.burgers.f, lambda j: j % 2),
        ),
        (
            "a step after the window, past the slot it reads",
            lambda: windows.windowed.affine(
                "{ flux_S0[j] -> [k] : k = j; divergence_S0[j] -> [k] : k = j + 1 }"
            ),
        ),
        (
            "a window one cell short of the second reader",
            lambda: (
                Schedule(windows.two_readers, sizes=windows.SIZES)
                .fuse(
                    windows.two_readers.flux.j,
                    windows.two_readers.divergence_and_lag.i,
                    shift=1,
                )
                .contract(windows.two_readers.f, lambda j: j % 3)
            ),
        ),
        (
            "the loop run backwards after the window",
            lambda: windows.windowed.affine(windows.REVERSED),
        ),
        (
            "a row of the triangle, which the recurrence reads two rows up",
            lambda: windows.boxed.contract(windows.triangles.R, lambda i, a, b: b),
        ),
    ]
    out = []
    for label, ask in asks:
        with pytest.raises(IllegalCast) as refused:
            ask()
        out.append((label, refused.value))
    return out


def test_run_proves_the_casts_and_shows_their_lean(
    lean: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # loopty run asks Lean about every cast isl decided as the steps were
    # taken: they read proved by lean, a LEAN line says what that means, and
    # --show-lean prints the theorems of the rows whose statement has the text.
    from lanky.oracles.lean import LeanOracle, ProofCache
    from lanky.plugins import registry

    from loopty.cli import main

    for oracle in registry.sorted_oracles():
        if isinstance(oracle, LeanOracle):
            monkeypatch.setattr(oracle, "proofs", ProofCache(str(tmp_path)))
    path = EXAMPLES / "stencil_skew.py"
    assert main(["run", str(path), "--show-lean", "tile("]) == 0
    out = capsys.readouterr().out
    rows = [
        line
        for line in out.splitlines()
        if "tile(jacobi.t, jacobi.i, 8, 8)" in line
    ]
    assert any(line.startswith("proved") and " lean " in line for line in rows)
    assert not any(line.startswith("decided") for line in rows)
    assert "LEAN proved" in out
    shown = [line for line in out.splitlines() if line.startswith("LEAN jacobi at")]
    assert shown and all("tile(" in line for line in shown)
    assert "theorem Lanky." in out


#: A tile of two loops, one statement in the first only: the part of the
#: tile's map over that loop has its own split equation (#189).
TILE_PART = """
from __future__ import annotations

from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel


@kernel
def scale_rows(a: Arr[Fin[n], Fin[m], Real], s: Arr[Fin[n], Real]):
    for i in a.dom:
        s[i] = 2.0
        for j in a.dom[i]:
            a[i, j] = a[i, j] * 3.0


tiled = (
    Schedule(scale_rows, sizes={"n": 4, "m": 4})
    .tile(scale_rows.i, scale_rows.j, 2, 2)
    .interchange(scale_rows.i.inner, scale_rows.j.outer)
)
"""


def test_lean_proves_a_cast_through_one_part_of_a_tile(
    lean: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # Both the tile and the later interchange include the one-axis statement.
    # Use the CLI to ask Lean about the same casts a user sees.
    from lanky.oracles.lean import LeanOracle, ProofCache
    from lanky.plugins import registry

    from loopty.cli import main

    for oracle in registry.sorted_oracles():
        if isinstance(oracle, LeanOracle):
            monkeypatch.setattr(oracle, "proofs", ProofCache(str(tmp_path)))
    path = tmp_path / "tile_part.py"
    path.write_text(TILE_PART, encoding="utf-8")
    assert main(["run", str(path), "--verbose", "--show-lean"]) == 0
    out = capsys.readouterr().out
    assert "NOT PROVED scale_rows" not in out
    rows = [
        line
        for line in out.splitlines()
        if line.startswith("proved") and " lean " in line
    ]
    assert any("tile(" in line for line in rows), out
    assert any("interchange(" in line for line in rows), out


@kernel
def mirrored_updates(a: Arr[Fin[4], Real], y: Arr[Fin[4], Real]):
    for i in a.dom:
        y[i] += a[i]
    for j in a.dom:
        y[3 - j] += a[j]


def test_lean_confirms_affine_update_collisions_in_time_and_on_work_items(lean) -> None:
    from loopty import IllegalCast, Schedule
    from test_scatter import rowsum

    for tag in ("ilp", "vec"):
        split = Schedule(rowsum).split(rowsum.j, 2)
        with pytest.raises(IllegalCast) as caught:
            split.tag(rowsum.j.inner, tag)
        fact = caught.value.fact
        assert fact.kind == "disjoint-writes"
        assert fact.decided_by == "isl"
        ob = fact.term.lean_obligation()
        point = ob.counterexample.point
        assert point["r_a"] == point["r_b"]
        # the tag keeps the split's j_inner: one variable through both steps
        assert "j_inner_a2" not in point
        assert point["j_inner_a1"] != point["j_inner_b1"]
        answer = lean.establish(fact).provenance["lean_counterexample"]
        assert "Lean confirmed" in answer

    # A planted pair of one instance twice violates the original-order
    # hypothesis. Lean must not confirm it as a real race.
    from dataclasses import replace

    source, sink, params = caught.value.witness
    bad = replace(fact.term, refusal=(fact.term.refusal[0], (source, source, params)))
    assert source != sink
    planted = lean.establish(replace(fact, term=bad))
    assert "Lean confirmed" not in planted.provenance["lean_counterexample"]

    first = Schedule(mirrored_updates, target="opencl")
    with pytest.raises(IllegalCast) as caught:
        first.tag({mirrored_updates.i: "g.0", mirrored_updates.j: "g.0"})
    fact = caught.value.fact
    (one, source), (two, sink), _sizes = caught.value.witness
    assert one != two
    assert source["i"] == 3 - sink["j"]
    assert source["i"] != sink["j"]
    assert "Lean confirmed" in lean.establish(fact).provenance["lean_counterexample"]


def test_every_refused_cast_is_proved_false_at_isls_pair(lean: Any) -> None:
    for label, exc in _refused_casts():
        fact = lean.establish(exc.fact)
        said = fact.provenance.get("lean_counterexample", "")
        assert said.startswith("Lean confirmed the counterexample"), (label, said)
        assert fact.provenance["lean_refuted_by"] in ("decide", "omega"), label


def test_typed_physical_accesses_rest_on_separately_proved_layout_facts(lean):
    from loopty import IslOracle
    from test_typed_layouts import add_coefficients

    oracle = IslOracle()
    facts = {f.id: f for f in add_coefficients.facts()}
    uses = [f for f in facts.values() if f.kind in ("in-bounds", "disjoint-writes")]
    assert len(uses) == 3
    for fact in uses:
        (dep,) = fact.rests_on
        assert lean.establish(oracle.establish(facts[dep])).status is Status.PROVED
        assert lean.establish(oracle.establish(fact)).status is Status.PROVED


def test_rectangular_layout_proves_and_refutes_actual_physical_coordinates(lean):
    from loopty import IslOracle
    from test_layout_buffers import carried, dof_rows

    oracle = IslOracle()
    for fact in (*dof_rows.facts(), *dof_rows.same_as("N3,N0,N1,N2").facts()):
        established = lean.establish(oracle.establish(fact))
        assert established.status is Status.PROVED, established.provenance
    bounds, _, onto = carried.facts()
    for fact in (bounds, onto, *carried.same_as(dof_rows).facts()):
        refuted = lean.establish(oracle.establish(fact))
        assert refuted.status is Status.REFUTED
        assert "Lean confirmed" in refuted.provenance["lean_counterexample"]


def test_the_last_pieces_are_checked_against_independent_source_order(lean):
    from dataclasses import replace
    from functools import partial

    from loopty.verify.obligations import Stated, last_write_obligation
    from test_dataflow import kernels
    from test_last_postconditions import copy_to_even_cells, parity, repeated_instances

    for k in (kernels.twice, parity, repeated_instances, copy_to_even_cells):
        for f in k.facts():
            if f.kind in ("last-writer", "postcondition"):
                proved = lean.establish(f)
                assert proved.status is Status.PROVED, (k, proved.provenance)

    k = kernels.twice
    (last,) = (f for f in k.facts() if f.kind == "last-writer")
    from loopty.verify.dataflow import _final_pieces

    first = k.term.stmts[0]
    wrong = _final_pieces(k.term, first, first.domain)
    wrong_term = replace(last.term, lean=Stated(partial(
        last_write_obligation, k.term, k.term.stmts, wrong
    )))
    planted = lean.establish(replace(last, term=wrong_term))
    assert planted.status is not Status.PROVED

    # Keep the final statement but supply a different cell's instance or
    # omit all odd cells. Validity and coverage are separate obligations.
    writer = k.term.stmts[1]
    (correct,) = _final_pieces(k.term, writer, writer.domain)
    wrong_coordinate = replace(correct, instance=(correct.cell[0] + 1,))
    from lanky.terms import Comparison

    only_even = replace(correct, guard=Comparison(correct.cell[0] % 2, "==", 0))
    for candidate in (wrong_coordinate, only_even):
        question = replace(last.term, lean=Stated(partial(
            last_write_obligation, k.term, k.term.stmts, (candidate,)
        )))
        assert lean.establish(replace(last, term=question)).status is not Status.PROVED


def test_lean_confirms_a_layouts_refutation_at_isls_cell(lean: Any) -> None:
    # The DOFArray in C order inside the element, and a layout that folds two
    # cells onto one address: isl refutes each with a point, and Lean proves
    # the claim false there.
    from loopty import IslOracle, layout

    layouts = load(EXAMPLES / "storage_layouts.py")
    (wrong,) = layouts.dof_array.same_as("N3,N2,N1,N0").facts()
    # the element innermost makes ne a stride: a layout at every size, which
    # isl refutes at ne = 2, and Lean there
    (inside,) = layouts.dof_array.same_as("N0,N1,N2,N3").facts()

    def folded(i: Fin[4]) -> Fin[2]:  # noqa: F821
        return i // 2

    def wide(a: Fin[4], b: Fin[5]) -> Fin[16]:  # noqa: F821
        return 4 * a + b

    def even(i: Fin[n]) -> Fin[2 * n]:  # noqa: F821
        return 2 * i

    _bounds, injective, _onto = layout(folded).facts()
    outside, _, _ = layout(wide).facts()
    _, _, missing = layout(even).facts()
    for fact in (wrong, inside, injective, outside, missing):
        refuted = IslOracle().establish(fact)
        assert refuted.status is Status.REFUTED, fact.statement
        said = lean.establish(refuted).provenance.get("lean_counterexample", "")
        assert said.startswith("Lean confirmed the counterexample"), said


@kernel
def source_entries(x: Arr[Fin[n], Real], f: Arr[Fin[n], Real]):  # noqa: F821
    for i in x.dom:
        f[i] = x[i] * 2.0


@kernel
def sum_positive_entries(f: Arr[Fin[n], Real], result: Arr[Fin[1], Real]):  # noqa: F821
    result[0] = reduce_sum(f[j] for j in f.dom if j >= 1)


@kernel
def sum_from_workspace(x, result):
    f = Arr.zeros_like(x)
    source_entries(x, f)
    sum_positive_entries(f, result)


def test_lean_confirms_carried_read_and_sum_refusals_at_their_missing_coordinates(lean):
    from test_scatter import twice_and_added_back

    with pytest.raises(IllegalCast) as moved:
        Schedule(twice_and_added_back, sizes={"n": 8}).substitute(
            twice_and_added_back.f
        )
    with pytest.raises(IllegalCast) as overwritten:
        Schedule(sum_from_workspace, sizes={"n": 4}).contract(
            sum_from_workspace.f, lambda i: i % 1
        )
    carried = moved.value.fact.term.lean_obligation().counterexample
    assert carried.part.startswith("carried_")
    assert carried.point["i_p"] == moved.value.witness[0][1]["i_0"] > 0
    read = overwritten.value.fact.term.lean_obligation().counterexample
    assert read.part == "read_0"
    assert read.point["j_s"] == overwritten.value.witness[1][1]["i"] >= 1
    for fact in (moved.value.fact, overwritten.value.fact):
        result = lean.establish(fact)
        assert result.provenance["lean_counterexample"].startswith("Lean confirmed")


def test_lean_does_the_arithmetic_of_two_layouts_at_a_number(lean: Any) -> None:
    # #275: grudge's DOFArray at N = 3 and #418's dim_tags, each address as
    # written, 3 ^ 3 * e and 3 * 3 * 3 * e, where both used to read 27 * e
    from loopty import IslOracle

    layouts = load(EXAMPLES / "storage_layouts.py")
    (same,) = layouts.as_dim_tags.facts()
    proved = lean.establish(IslOracle().establish(same))
    assert proved.status is Status.PROVED, proved.provenance
    source = proved.provenance["lean_source"]
    assert (
        ": (3 : Int) ^ 3 * e + a + 3 * b + (3 : Int) ^ 2 * c = "
        "((3 * 3) * 3) * e + a + 3 * b + (3 * 3) * c :="
    ) in source


def test_lean_proves_the_device_launches_of_the_demos(lean: Any) -> None:
    # every cast that puts a loop on a hardware axis: S1's three launches of
    # each operator, sumpy's tile in S2, Kulkarni's split in S3, and the
    # advection right-hand side's launches of every split
    unproved = []
    for label, schedule in _device_launches():
        for fact in schedule.facts():
            if fact.kind not in ("bijective", "monotone"):
                continue
            result = lean.establish(fact)
            if result.status is not Status.PROVED:
                unproved.append((label, fact.statement, result.provenance))
    assert not unproved


def test_lean_fails_where_a_dependence_joins_two_work_items(lean: Any) -> None:
    # jacobi with i on g.0 reads at t + 1 what the next group wrote at t: isl
    # refuses it. Stated as if isl had found it legal, Lean proves the order
    # of every class and fails on the work items of exactly the two that join
    # two of them, u[t, i - 1] and u[t, i + 1] read after the write; the
    # classes of a write after those reads are empty.
    from dataclasses import replace

    from lanky.ledger import Fact

    jacobi = stencil().jacobi
    with pytest.raises(IllegalCast) as refused:
        Schedule(jacobi, sizes={"nt": 8, "nx": 8}).tag(jacobi.i, "g.0")
    counterexample = refused.value.fact.term.lean_obligation().counterexample
    assert counterexample.part == "dependence_1_work_item"
    assert "on work items 0 and 1 of g.0" in counterexample.text
    actual = lean.establish(refused.value.fact)
    assert actual.status is Status.REFUTED
    assert actual.provenance["lean_counterexample"].startswith("Lean confirmed")
    planted = replace(refused.value.fact.term, refuted=False, refusal=None)
    parts = planted.lean_obligation().parts
    result = lean.establish(
        Fact(
            id="planted",
            kind="monotone",
            statement="i on g.0, taken to be legal",
            term=_Planted(parts),
            status=Status.DECIDED,
            decided_by="isl",
            where="stencil.py:1",
            owner="jacobi",
        )
    )
    failed = [r["name"] for r in result.provenance["lean_parts"] if not r["proved"]]
    assert failed == ["dependence_1_work_item", "dependence_2_work_item"]


@kernel
def copies_on_two_loops(
    x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]  # noqa: F821
):
    for i in y.dom:
        y[i] = x[i]
    for k in z.dom:
        z[k] = y[k]


@kernel
def copies_a_local_sum(
    x: Arr[Fin[8], Real], y: Arr[Fin[1], Real], z: Arr[Fin[8], Real]
):
    y[0] = reduce_sum(x[j] for j in x.dom)
    for i in z.dom:
        z[i] = y[0]


def test_lean_checks_the_body_index_and_writer_of_the_realized_local_sum(lean):
    from loopty import IllegalCast, Schedule
    from test_work_items import (
        read_local_result_at_zero,
        running_sums,
        sum_the_previous_row,
        total_into_its_own_array,
    )

    for src in (read_local_result_at_zero, sum_the_previous_row):
        s = Schedule(src, target="opencl")
        tags = (
            {src.j: "l.0", src.i: "l.0"}
            if src is read_local_result_at_zero else {src.k: "l.0"}
        )
        scheduled = s.tag(tags)
        (fact,) = [f for f in scheduled.facts() if f.kind == "monotone"]
        assert lean.establish(fact).status is Status.PROVED
    for src in (total_into_its_own_array, running_sums):
        sizes = {"nt": 4} if src is running_sums else {}
        s = Schedule(src, target="opencl", sizes=sizes)
        with pytest.raises(IllegalCast) as caught:
            s.tag(src.k, "l.0")
        fact = caught.value.fact
        ob = fact.term.lean_obligation()
        assert ob.counterexample.point["k_read"] == 7
        assert set(fact.term.refusal.items) == {0, 7}
        answer = lean.establish(fact).provenance["lean_counterexample"]
        assert "Lean confirmed" in answer


@pytest.mark.parametrize("first", [0, 1])
def test_lean_checks_the_two_origins_of_a_rewritten_ragged_schedule(lean, first):
    from lanky.obligations import Counterexample

    from test_work_items import mapped_fiber_sums

    moved, tags = mapped_fiber_sums(first)
    if first == 0:
        tagged = moved.tag(tags)
        assert lean.establish(tagged.facts()[-1]).status is Status.PROVED
    else:
        if "tables" not in Counterexample.__dataclass_fields__:
            pytest.skip("this lanky does not accept array-valued counterexamples")
        with pytest.raises(IllegalCast) as refused:
            moved.tag(tags)
        fact = refused.value.fact
        counter = fact.term.lean_obligation().counterexample
        row = counter.point
        assert counter.tables["cnt"][(row["r_b"],)] > row["j_b"]
        assert f"on work items {row['i_a'] - 1} and {row['r_b']} of g.0" in counter.text
        assert lean.establish(fact).provenance["lean_refuted_by"] == "decide"


def test_crossing_supplies_the_actual_hidden_starts_and_sum_result(lean, monkeypatch):
    from loopty import schedule as scheduling
    from test_work_items import total_into_its_own_array

    with monkeypatch.context() as patch:
        patch.setattr(scheduling, "_grid_base", lambda kernel, loop: None)
        src = copies_on_two_loops
        with pytest.raises(IllegalCast) as unknown:
            Schedule(src, sizes={"n": 8}).tag({src.i: "g.0", src.k: "g.0"})
    src = copies_a_local_sum
    with pytest.raises(IllegalCast) as summed:
        Schedule(src).tag({src.j: "l.0", src.i: "l.0"})
    src = total_into_its_own_array
    with pytest.raises(IllegalCast) as within:
        Schedule(src).tag(src.k, "l.0")
    for refusal, names in (
        (unknown.value, {"start_i", "start_k"}),
        (summed.value, {"result_l_0"}),
        (within.value, set()),
    ):
        fact = refusal.fact
        counterexample = fact.term.lean_obligation().counterexample
        assert counterexample is not None
        assert names <= set(counterexample.point)
        for name in names:
            assert counterexample.point[name] == fact.term.refusal.hidden[name]
        # Only the public size hint belongs in the user-facing source witness.
        assert not (names & set(refusal.witness[2]))
        result = lean.establish(fact)
        assert result.provenance["lean_counterexample"].startswith("Lean confirmed")


@kernel
def doubled(x: Arr[Fin[n], Real], w: Arr[Fin[n], Real]):  # noqa: F821
    """``w`` twice ``x``, which a substitution computes where it is read."""
    for i in w.dom:
        w[i] = 2 * x[i]


@kernel
def scaled_in_place(
    w: Arr[Fin[n], Real],  # noqa: F821
    c: Arr[Fin[m], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
):
    """``x[i]`` from a sum that reads ``w[i]``, which is ``2 x[i]`` substituted."""
    for i in x.dom:
        x[i] = reduce_sum(w[i] * c[j] for j in c.dom)


@kernel
def doubled_then_scaled(x, c):
    w = Arr.zeros_like(x)
    doubled(x, w)
    scaled_in_place(w, c, x)


def test_a_substituted_sum_reading_its_own_write_is_caught_apart(lean: Any) -> None:
    # Codex: after substitute('w') the sum of scaled_in_place reads x[i], which
    # its own instruction writes, and the Lean parts did not see the read the
    # substitution moved there. With the sum on l.0 it reads on every work
    # item and the write is on one: isl refuses. Stated as if isl had found
    # it legal, Lean fails on exactly that pair.
    from dataclasses import replace

    from lanky.ledger import Fact

    substituted = Schedule(doubled_then_scaled, sizes={"n": 8, "m": 4}).substitute(
        doubled_then_scaled.w
    )
    with pytest.raises(IllegalCast) as refused:
        substituted.tag(doubled_then_scaled.scaled_in_place.j, "l.0")
    planted = replace(refused.value.fact.term, refuted=False, refusal=None)
    parts = planted.lean_obligation().parts
    scaled = named(doubled_then_scaled.term, "scaled_in_place.S0")
    assert parts[-1].label == (
        f"the sum of {scaled} reads x[i], which its instruction writes, on "
        "another work item of l.0"
    )
    result = lean.establish(
        Fact(
            id="planted-within",
            kind="monotone",
            statement="the sum on l.0, taken to be legal",
            term=_Planted(parts),
            status=Status.DECIDED,
            decided_by="isl",
            where="test_lean_checks.py:1",
            owner="doubled_then_scaled",
        )
    )
    failed = [r["name"] for r in result.provenance["lean_parts"] if not r["proved"]]
    assert failed == ["within_0"]


class _Planted:
    """A fact's term with the statement it had and the counterexample taken away."""

    def __init__(self, parts: Any) -> None:
        self.parts = parts

    def lean_obligation(self) -> Any:
        from lanky.obligations import Obligation

        return Obligation(parts=self.parts, decider="isl")


def test_lean_fails_on_exactly_the_class_isl_refuses(lean: Any) -> None:
    """A planted wrong verdict: every refused cast stated as if isl had found it legal.

    Lean proves every dependence class but the ones isl's verdict breaks,
    and fails on the class isl's pair belongs to: a fake "legal" is caught,
    and caught where it is wrong.
    """
    from dataclasses import replace

    for label, exc in _refused_casts():
        stated = exc.fact.term.lean_obligation()
        planted = replace(exc.fact, term=_Planted(stated.parts), status=Status.DECIDED)
        result = lean.establish(planted)
        assert result.status is Status.DECIDED, label
        failed = [r["name"] for r in result.provenance["lean_parts"] if not r["proved"]]
        assert stated.counterexample.part in failed, (label, failed)


VARIANT = """
from __future__ import annotations

from lanky.prelude import Real
from loopty import Arr, Fin, kernel


@kernel
def variant(u: Arr[Fin[nt], Fin[nx], Real]):
    steps = u.dom
    for t in steps:
        row = u.dom[t]
        for i in row:
            if {guard}:
                u[{write}] = (u[{first}] + u[{second}]) / 2
"""

#: The stencil with its subscripts and guard perturbed: (guard, write, reads).
VARIANTS = {
    "jacobi": (
        "(t + 1 < steps.size) & (i > 0) & (i + 1 < row.size)",
        "t + 1, i", "t, i - 1", "t, i + 1",
    ),
    "wider": (
        "(t + 1 < steps.size) & (i > 0) & (i + 2 < row.size)",
        "t + 1, i", "t, i - 1", "t, i + 2",
    ),
    "in_place": ("(i > 0) & (i + 1 < row.size)", "t, i", "t, i - 1", "t, i + 1"),
    "same_level": (
        "(t + 1 < steps.size) & (i > 0) & (i + 1 < row.size)",
        "t + 1, i", "t + 1, i - 1", "t, i + 1",
    ),
    "two_levels": (
        "(t + 2 < steps.size) & (i > 0) & (i + 1 < row.size)",
        "t + 2, i", "t, i - 1", "t + 1, i + 1",
    ),
    "repeated": ("t + 1 < steps.size", "t + 1, i", "t, i", "t, i"),
}

#: The right half a time step later: a reversal at the seam for the stencil.
PIECEWISE_SHIFTED = (
    "{ [t, i] -> [a, b] : a = t and b = i and i < 4; "
    "[t, i] -> [a, b] : a = t + 1 and b = i and i >= 4 }"
)

#: The right half moved a hundred places on: the order kept, in two pieces.
PIECEWISE_SPREAD = (
    "{ [t, i] -> [a, b] : a = t and b = i and i < 4; "
    "[t, i] -> [a, b] : a = t and b = i + 100 and i >= 4 }"
)

def _diamond_tile(wave: Any) -> Any:
    """The diamond of ``wavefront_acoustic.py`` tiled, by the loops its map names."""
    diamond = wave.diamond_schedule()
    return diamond.tile(diamond.loops.a, diamond.loops.b, 4, 4)


#: Schedules, legal for some variants and refused for others.
SCHEDULES = {
    "tile": lambda s: s.tile(scope(s).t, scope(s).i, 4, 4),
    "skew_tile": lambda s: (
        s.skew(scope(s).i, by=scope(s).t).tile(scope(s).t, scope(s).i, 4, 4)
    ),
    "interchange": lambda s: s.interchange(scope(s).i, scope(s).t),
    "split": lambda s: s.split(scope(s).t, 2),
    "reverse_i": lambda s: s.affine("{ [t, i] -> [t2, i2] : t2 = t and i2 = -i }"),
    "reverse_t": lambda s: s.affine("{ [t, i] -> [t2, i2] : t2 = -t and i2 = i }"),
    "wavefront": lambda s: s.affine("{ [t, i] -> [a, b] : a = 2 t + i and b = t }"),
    # piecewise maps, every piece of which Lean has to see (Codex)
    "piecewise": lambda s: s.affine(PIECEWISE_SHIFTED),
    "piecewise_legal": lambda s: s.affine(PIECEWISE_SPREAD),
}


def test_lean_fails_on_exactly_the_classes_isl_finds_reversed(
    lean: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutations of subscripts, guards and schedules, class by class, both ways.

    For each variant and schedule, the last step's legality is stated for
    Lean as if isl had found it legal, and the classes Lean does not prove
    are exactly those isl finds the order reverses: none for a legal cast.
    A class isl finds reversed that Lean proves would be an unsound printer;
    one isl finds kept that Lean does not prove, an incomplete one.
    """
    from dataclasses import replace

    from loopty.schedule import Schedule as Scheduled
    from loopty.verify import oracle as isl_oracle
    from loopty.verify.obligations import _classes, cast_obligation

    reversed_by_isl: dict[str, list] = {}
    first_violation = Scheduled._first_violation

    def recording(self: Any, schedule: Any, deps: Any = None) -> Any:
        reversed_by_isl["deps"] = [
            dep
            for dep in (self._deps if deps is None else deps)
            if not isl_oracle.is_monotone(schedule, dep.relation).ok
        ]
        return first_violation(self, schedule, deps)

    monkeypatch.setattr(Scheduled, "_first_violation", recording)
    kinds = {
        "raw": ("write", "read"),
        "war": ("read", "write"),
        "waw": ("write", "write"),
    }

    def classes_of(origin: Any, dep: Any) -> set[str]:
        from lanky.terms import structurally_equal

        return {
            f"dependence_{n}"
            for n, (a, b, first, second) in enumerate(_classes(origin))
            if (a.id, b.id) == (dep.source, dep.sink)
            and (first[0], second[0]) == kinds[dep.kind]
            and first[1] == dep.array
            and structurally_equal(tuple(first[2]), tuple(dep.source_indices))
            and structurally_equal(tuple(second[2]), tuple(dep.sink_indices))
        }

    outcomes = {"legal": 0, "refused": 0}
    for name, (guard, write, first, second) in VARIANTS.items():
        path = tmp_path / f"variant_{name}.py"
        path.write_text(
            VARIANT.format(guard=guard, write=write, first=first, second=second)
        )
        module = load(path)
        for label, build in SCHEDULES.items():
            reversed_by_isl.clear()
            start = Schedule(module.variant, target="c", sizes={"nt": 12, "nx": 12})
            try:
                fact = [f for f in build(start).facts() if f.kind == "monotone"][-1]
                wanted: set[str] = set()
                outcomes["legal"] += 1
            except IllegalCast as refused:
                fact = refused.fact
                if fact.kind != "monotone":
                    continue
                origin = fact.term.schedule
                wanted = set().union(
                    *(classes_of(origin, dep) for dep in reversed_by_isl["deps"])
                )
                outcomes["refused"] += 1
            stated = cast_obligation(replace(fact.term, refusal=None, refuted=False))
            assert not stated.declined, (name, label, stated.declined)
            planted = replace(fact, term=_Planted(stated.parts), status=Status.DECIDED)
            result = lean.establish(planted)
            failed = {
                record["name"]
                for record in result.provenance["lean_parts"]
                if not record["proved"]
            }
            assert failed == wanted, (name, label, sorted(failed), sorted(wanted))
    assert outcomes["legal"] >= 10 and outcomes["refused"] >= 10, outcomes


def test_scoped_affine_coordinates_are_independently_proved(lean: Any) -> None:
    from test_affine_handles import copy_twice

    k = copy_twice
    coordinates = {k.loops.block: k.i // 4, k.loops.lane: k.i % 4}
    first, second = k.y.writes
    divided = Schedule(k).affine({first: coordinates, second: coordinates})
    shifted = Schedule(k).affine({k.loops.j: k.a0 + k.i})
    for schedule in (divided, shifted):
        for fact in schedule.facts():
            assert lean.establish(fact).status is Status.PROVED, fact.statement


def test_source_order_diamond_tile_equations_are_independently_proved(lean):
    from test_work_items import example

    tiled = example("wavefront_acoustic").source_order_diamond_schedule(7, 16, 4)
    for fact in tiled.facts():
        assert lean.establish(fact).status is Status.PROVED, fact.statement


def test_a_piecewise_map_is_proved_piece_by_piece(lean: Any) -> None:
    # Every piece of the map is in the statement, and isl's functional form
    # of it, in two pieces, is the witness that the step is total.
    schedule = Schedule(stencil().jacobi, target="c", sizes={"nt": 8, "nx": 8})
    bijective, monotone = [
        f for f in schedule.affine(PIECEWISE_SPREAD).facts()
        if f.kind in ("bijective", "monotone")
    ][-2:]
    total = bijective.term.lean_obligation().parts[0]
    assert len(total.hints.witness) == 2
    for fact in (bijective, monotone):
        assert lean.establish(fact).status is Status.PROVED, fact.statement


MUTANT = """
from __future__ import annotations

from lanky.prelude import Real
from loopty import Arr, Fin, kernel


@kernel
def mutant(u: Arr[Fin[nt], Fin[nx], Real]):
    steps = u.dom
    for t in steps:
        row = u.dom[t]
        for i in row:
            {body}
"""


@pytest.mark.parametrize(
    "body",
    [
        # the stencil as written: every access in bounds
        "if (t + 1 < steps.size) & (i > 0) & (i + 1 < row.size):\n"
        "                u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2",
        # its guard dropped: u[t + 1, i] and u[t, i - 1] leave the array
        "u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2",
        # one subscript moved a cell further than the guard allows
        "if (t + 1 < steps.size) & (i > 0) & (i + 1 < row.size):\n"
        "                u[t + 1, i] = (u[t, i - 1] + u[t, i + 2]) / 2",
    ],
    ids=["as written", "guard dropped", "subscript moved"],
)
def test_lean_refuses_a_perturbed_subscript_exactly_where_isl_does(
    lean: Any, body: str, tmp_path: Path
) -> None:
    """Mutations of the stencil's subscripts: isl's verdict and Lean's agree on each.

    An access isl decides in bounds Lean proves; one isl refutes Lean
    cannot prove, stated as if isl had decided it, and Lean proves it false
    at isl's counterexample.
    """
    from dataclasses import replace

    path = tmp_path / "mutant.py"
    path.write_text(MUTANT.format(body=body))
    module = load(path)
    for fact in module.mutant.facts():
        if fact.kind != "in-bounds":
            continue
        verdict = decide(fact.term)
        stated = fact.term.lean_obligation()
        if verdict.ok:
            assert lean.establish(fact).status is Status.PROVED, fact.statement
            continue
        planted = replace(fact, term=_Planted(stated.parts))
        assert lean.establish(planted).status is Status.ASSUMED, fact.statement
        refuted = lean.establish(fact.with_status(Status.REFUTED, "isl"))
        said = refuted.provenance["lean_counterexample"]
        confirmed = said.startswith("Lean confirmed the counterexample")
        assert confirmed, (fact.statement, said)


def test_isls_split_closes_what_omega_cannot(lean: Any) -> None:
    """The fallback of every part loopty states: asked once omega has failed."""
    from lanky.obligations import Obligation

    from loopty.verify.obligations import _obligation

    (part,) = _obligation(
        [lanky_obligations.Part("pugh", "Pugh's example", _pugh())]
    ).parts
    assert part.fallback is not None

    class Stated:
        def lean_obligation(self) -> Any:
            return Obligation(parts=(part,), decider="isl")

    from lanky.ledger import Fact

    handed = Fact(id="pugh", kind="in-bounds", statement="", term=Stated())
    fact = lean.establish(handed)
    assert fact.status is Status.PROVED
    assert fact.provenance["lean_parts"][0]["how"] == "omega, with a case split"


def _lean_value(name: str, kind: str, scalars: dict, tables: dict) -> str:
    """A binder's value as Lean source: a number, or an array as a finite table."""
    if kind == "Int":
        value = scalars[name]
        return str(value) if value >= 0 else f"({value})"
    table = tables.get(name, {})
    rank = kind.count("→")
    params = " ".join(f"x{k}" for k in range(rank))
    out = "0"
    for at, value in table.items():
        test = " ∧ ".join(
            f"x{k} = {v}" if v >= 0 else f"x{k} = ({v})" for k, v in enumerate(at)
        )
        shown = str(value) if value >= 0 else f"({value})"
        out = f"if {test} then {shown} else {out}"
    return f"(fun {params} => {out} : {kind})"


#: Theorems of the non-vacuity test sent to Lean in one command. One command
#: per file was 541 theorems and 1.26 MB for attention.py: 450 s, past the
#: command's timeout, and 3 GB more in the REPL, which keeps every command.
VACUITY_CHUNK = 40


def _core_sessions(lean: Any) -> tuple[list[Any], list[Any]]:
    """Core Lean sessions for integer statements, and those of them this test opened.

    The statements of integer arithmetic need no Mathlib, and a Mathlib REPL
    maps six GB of library files to elaborate them. As many sessions as the
    oracle checks parts with (``LANKY_LEAN_JOBS``, up to four).
    """
    from lanky.oracles.lean import LeanSession

    text = os.environ.get("LANKY_LEAN_JOBS", "")
    jobs = min(4, os.cpu_count() or 1)
    if text.isdigit() and int(text) > 0:
        jobs = int(text)
    opened = []
    first = lean.session
    if first.mathlib is not None:
        first = LeanSession(lean.session.timeout)
        opened.append(first)
        if not first.start():
            _without_lean(f"no core Lean session could be started: {first.error}")
    sessions = [first]
    while len(sessions) < jobs:
        twin = first.twin()
        sessions.append(twin)
        opened.append(twin)
    return sessions, opened


def _unproved(session: Any, chunk: list[tuple[str, str]]) -> list[tuple]:
    """The theorems of ``chunk`` Lean does not prove, with why; one command first."""
    closed, _detail = session.run("\n".join(source for _, source in chunk))
    if closed:
        return []
    failed = []
    for label, source in chunk:
        closed, detail = session.run(source)
        if not closed:
            failed.append((label, source, detail))
    return failed


def test_every_hypothesis_set_isl_can_sample_is_not_vacuous_in_lean(lean: Any) -> None:
    """Non-vacuity: at isl's sample, Lean proves every hypothesis of each part.

    A printer bug that empties a domain makes its theorem hold vacuously.
    For every part of every fact and cast of the examples and the test
    kernels whose hypotheses isl finds a point of, Lean proves ``∃
    variables, hypotheses`` there by ``decide``, an array given as the table
    of the values isl sampled: the hypotheses as Lean reads them hold
    somewhere. The parts that read arrays (a ragged row's length, a flat
    layout's offsets) are among them.

    The statements of integer arithmetic go to core Lean sessions, in
    commands of :data:`VACUITY_CHUNK` theorems, several at once, and a
    command Lean does not close is asked again a theorem at a time, to name
    the one that fails. A part about reals goes to the oracle's own session, and
    is left out where Mathlib is not there: core Lean has no real numbers.
    """
    from concurrent.futures import ThreadPoolExecutor

    from lanky.obligations import part_statement

    checked = 0
    arrays = 0
    integer: list[tuple[str, str]] = []
    reals: list[tuple[str, str]] = []
    for path in [*sorted(EXAMPLES.glob("*.py")), *sorted(KERNELS.glob("*.py"))]:
        for fact in _isl_facts(path):
            obligation = fact.term.lean_obligation()
            for part in obligation.parts:
                found = sample_tables(part)
                if found is None:
                    continue
                scalars, tables = found
                statement = part_statement(part, f"nonvacuous_{checked}")
                if not statement.binders:
                    # a part with no variable, a step that moves nothing
                    continue
                kinds = dict(statement.binders)
                hypotheses = " ∧ ".join(f"({text})" for _, text in statement.hypotheses)
                binders = " ".join(
                    f"({name} : {kind})" for name, kind in statement.binders
                )
                values = ", ".join(
                    _lean_value(variable, kinds[name], scalars, tables)
                    for (name, _), variable in zip(
                        statement.binders, statement.variables, strict=True
                    )
                )
                source = (
                    "set_option synthInstance.maxSize 4096 in\n"
                    f"theorem Lanky.nonvacuous_{checked} : ∃ {binders}, "
                    f"{hypotheses or 'True'} := ⟨{values}, by decide⟩\n"
                )
                label = f"{path.name}: {fact.statement}: {part.name}"
                about_reals = bool(getattr(part, "mathlib", False))
                if about_reals and not os.environ.get("LANKY_LEAN_MATHLIB"):
                    continue
                (reals if about_reals else integer).append((label, source))
                checked += 1
                arrays += bool(tables)
    assert checked > 300 and arrays > 20, (checked, arrays)
    failed = []
    for start in range(0, len(reals), VACUITY_CHUNK):
        failed += _unproved(lean.session, reals[start : start + VACUITY_CHUNK])
    sessions, opened = _core_sessions(lean)
    chunks = [
        integer[start : start + VACUITY_CHUNK]
        for start in range(0, len(integer), VACUITY_CHUNK)
    ]
    free: queue.Queue[Any] = queue.Queue()
    for session in sessions:
        free.put(session)

    def check(chunk: list[tuple[str, str]]) -> list[tuple]:
        session = free.get()
        try:
            return _unproved(session, chunk)
        finally:
            free.put(session)

    try:
        with ThreadPoolExecutor(max_workers=len(sessions)) as pool:
            for found in pool.map(check, chunks):
                failed += found
    finally:
        for session in opened:
            session.close()
    assert not failed, failed[:3]


def test_the_printed_predicates_hold_where_isl_says_in_lean(lean: Any) -> None:
    """The differential, through the printer: Lean's ``decide`` against isl at points.

    The stencil's domain, printed by lanky as the theorem prints it, is
    decided by Lean at a handful of points, in and out of the set, and
    agrees with isl's membership at each.
    """
    from lanky.lean import print_lean

    (stmt,) = stencil().jacobi.term.stmts
    described = description_of(stmt.domain)
    for t, i in ((0, 1), (0, 0), (2, 3), (3, 1), (-1, 1), (1, 4)):
        coords = [t, i]
        predicate = described.predicate(coords)
        sizes = {"nt": 4, "nx": 5}
        from loopty.ir.description import substitute

        closed = substitute(predicate, sizes)
        expected = _member(stmt.domain, {"t": t, "i": i}, sizes)
        prop = print_lean(closed)
        claim = prop if expected else f"¬({prop})"
        ok, detail = lean.session.run(f"example : {claim} := by decide\n")
        assert ok, (t, i, prop, detail)


# }}}


def test_lean_checks_symbolic_rows_owned_by_work_items(lean):
    from test_window import private_symbolic_row

    k, windowed = private_symbolic_row()
    no_clobber = next(f for f in windowed.facts() if f.kind == "no-clobber")
    assert lean.establish(no_clobber).status is Status.PROVED
    tagged = windowed.tag(k.along_r.e, "g.0")
    for fact in tagged.facts()[-2:]:
        checked = lean.establish(fact)
        assert checked.status is Status.PROVED, (fact.statement, checked.provenance)
    with pytest.raises(IllegalCast) as caught:
        windowed.tag(k.along_r.b, "g.0")
    assert lean.establish(caught.value.fact).status is Status.REFUTED



def test_private_window_slot_classes_only_require_order_when_owners_overlap():
    windows = load(KERNELS / "windows.py")
    device = windows.one_triangle.retarget("opencl").tag(
        windows.triangles.triangle.i, "g.0"
    )
    fact = [f for f in device.facts() if f.kind == "monotone"][-1]
    obligation = fact.term.lean_obligation()
    assert not obligation.declined
    names = [part.name for part in obligation.parts]
    assert any(name.startswith("window_") for name in names)
    assert not any(name.startswith("window_") and name.endswith("work_item")
                   for name in names)
    # RAW producer/read equality is still required, unlike slot conflicts.
    assert any(name.startswith("dependence_") and name.endswith("work_item")
               for name in names)


@pytest.mark.parametrize("example", [False, True], ids=["triangle", "l2p"])
def test_lean_proves_the_private_triangle_device_cast(lean: Any, example: bool):
    if example:
        device = load(EXAMPLES / "l2p.py").on_a_device("opencl")
    else:
        windows = load(KERNELS / "windows.py")
        device = windows.one_triangle.retarget("opencl").tag(
            windows.triangles.triangle.i, "g.0"
        )
    fact = [f for f in device.facts() if f.kind == "monotone"][-1]
    result = lean.establish(fact)
    assert result.status is Status.PROVED, result.provenance



def test_selected_source_versions_and_physical_overwrite_are_checked_in_lean(lean):
    from test_window_versions import intermediate_versions, repeated

    schedule = intermediate_versions()
    facts = [f for f in schedule.facts() if f.kind in ("definedness", "no-clobber")]
    assert {f.kind for f in facts} == {"definedness", "no-clobber"}
    for fact in facts:
        result = lean.establish(fact)
        assert result.status is Status.PROVED, result.provenance
    with pytest.raises(IllegalCast) as caught:
        Schedule(repeated, sizes={"n": 5}).contract(repeated.f, lambda k: 0)
    result = lean.establish(caught.value.fact)
    assert result.provenance["lean_counterexample"].startswith("Lean confirmed")


def test_lean_checks_initialized_update_alignment_and_selected_value_lifetimes(lean):
    from test_window import added
    from test_window_versions import initialized

    schedule = initialized()
    facts = [f for f in schedule.facts() if f.kind in {
        "bijective", "monotone", "definedness", "no-clobber",
    }]
    assert {f.kind for f in facts} >= {"definedness", "no-clobber", "monotone"}
    for fact in facts:
        result = lean.establish(fact)
        assert result.status is Status.PROVED, result.provenance
    fused = Schedule(added, sizes={"n": 7}).fuse(
        added.added_flux.j, added.divergence.i, shift=1,
    )
    with pytest.raises(IllegalCast) as caught:
        fused.contract(added.f, lambda j: j % 2, registers=False)
    refused = lean.establish(caught.value.fact)
    assert refused.provenance["lean_counterexample"].startswith("Lean confirmed")


def test_streamed_attention_domains_keep_descriptions_for_lean():
    """Streamed attention schedules keep Descriptions for Lean (#830)."""
    from lanky.obligations import obligation_of

    facts = _isl_facts(EXAMPLES / "attention.py")
    attention = sys.modules["lean_checks_examples_attention"]
    for sched in (attention.streamed, attention.two_slots):
        for stmt in sched.term.stmts:
            assert description_of(stmt.domain) is not None, (
                f"statement {stmt.id} in {sched.term.name} lost its Description"
            )

    declined = []
    for fact in facts:
        if CITED_NOT_CHECKED in fact.statement:
            continue
        ob = obligation_of(fact.term)
        if ob is None or ob.declined or not ob.parts:
            declined.append((fact.statement, getattr(ob, "declined", None)))
    assert not declined, f"unexpectedly declined attention.py facts: {declined[:5]}"
