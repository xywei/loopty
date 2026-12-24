"""Certificates: what a schedule claims for all sizes, and what Lean refuses.

Each test of a refusal takes a certificate Lean accepts and changes it after isl is
done, so nothing but Lean is left to notice.
"""

from __future__ import annotations

import dataclasses
import importlib
import itertools
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from kernels import certificates, dataflow
from kernels import lean_programs as kernels
from loopty import Schedule
from loopty.schedule import certificate as cert
from loopty.schedule.certificate import Certificate, certify, check, written
from loopty.schedule.rewrites import evidence_of
from loopty.verify.random_kernels.families import FITS, family_of, kernel_of
from loopty.verify.random_kernels.kernels import load, parts
from soundness import transforms
from soundness.check import names

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def lean() -> None:
    if shutil.which("lean") and not os.environ.get("LANKY_LEAN_DISABLE"):
        return
    if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
        pytest.fail("LANKY_LEAN_TEST_REQUIRED is set, but there is no Lean")
    pytest.skip("no Lean")


def of(schedule: Schedule) -> Certificate:
    """The certificate of a schedule's loops, which isl has to find."""
    term, record, parallel = cert._loops_moved(schedule)
    return written(
        schedule.term, term, record, parallel=parallel, unchanged=True,
        assumptions=schedule._assumptions,
    )


def tiled(k: Any = kernels.triangle) -> Certificate:
    return of(Schedule(k).split(k.loops.i, 4))


def shown(certificate: Certificate) -> list[str]:
    return [line.strip() for line in str(certificate).splitlines()[1:]]


# {{{ the certificate


def test_a_certificate_has_the_maps_and_the_reasons() -> None:
    found = tiled()
    assert shown(found) == [
        "S0 at i = 4*i_outer + i_inner, j = j",
        "S1 at i = 4*i_outer + i_inner, j_0 = j_0",
        "row: S0, then S0: kept by i_outer, i_inner",
        "row: S0, then S1: kept by i_outer, i_inner, their place in the text",
        "row: S1, then S0: kept by i_outer, i_inner",
        "b: S1, then S1: never the same cell",
    ]
    (image,), _ = found.images
    # i_outer = i // 4 and i_inner = i % 4, whatever the size
    assert image.loops[0] == "(.div (.var 1) 4)"
    assert image.site == 0 and len(image.loops) == 3


def test_the_sizes_are_natural_numbers_and_what_was_assumed() -> None:
    k = kernels.triangle
    schedule = Schedule(k).assume(k.sizes.n >= 4).split(k.loops.i, 4)
    assert tiled().given == "(.le (.const 0) (.var 0))"
    assert of(schedule).given == (
        "(.and (.le (.const 0) (.var 0)) (.le (.const 4) (.var 0)))"
    )


def _value(node: Any, env: list[int]) -> Any:
    """An integer or a condition of an exported program, at ``env``."""
    kind, *rest = node
    if kind == "var":
        return env[rest[0]]
    if kind == "const":
        return rest[0]
    first, second = (x if isinstance(x, int) else _value(x, env) for x in rest)
    return {
        "add": lambda: first + second, "mul": lambda: first * second,
        "div": lambda: first // second, "mod": lambda: first % second,
        "min": lambda: min(first, second), "max": lambda: max(first, second),
        "le": lambda: first <= second, "eq": lambda: first == second,
        "and": lambda: first and second, "or": lambda: first or second,
    }[kind]()


def _written_by(certificate: Certificate, sizes: list[int]) -> list[tuple[int, ...]]:
    """The old loops of each instance the target runs, in its order."""
    (site,) = cert._sites(certificate.target)
    ran = []
    for loops in itertools.product(range(max(sizes)), repeat=site.depth):
        env = [*sizes, *loops]
        if all(_value(cond, env) for cond in site.conds):
            at = [_value(step, env) for _, step in site.time]
            ran.append((at, tuple(_value(x, env) for x in site.point)))
    return [point for _, point in sorted(ran)]


def test_the_target_runs_in_the_order_of_the_schedule() -> None:
    """What is trusted, at one size: the tiled loops are the ones written out."""
    m, p, n = 3, 5, 2
    loops = certificates.matmul.loops
    found = of(Schedule(certificates.matmul).tile(loops.i, loops.k, 2, 3))
    assert found.source.sizes == ("m", "n", "p")
    assert _written_by(found, [m, n, p]) == [
        (i, k, j)
        for i_outer in range(0, m, 2)
        for k_outer in range(0, p, 3)
        for i in range(i_outer, min(i_outer + 2, m))
        for k in range(k_outer, min(k_outer + 3, p))
        for j in range(n)
    ]


def test_the_source_is_the_program_the_exporter_writes() -> None:
    from loopty.ir.lean_program import export

    found = tiled()
    assert found.source == export(kernels.triangle.term)
    assert found.target.statements == found.source.statements
    assert found.target.scratch == found.source.scratch


# }}}


# {{{ what is certified


CERTIFIED = {
    "split": lambda: Schedule(kernels.matvec).split(kernels.matvec.loops.i, 8),
    "split, a scratch row": lambda: Schedule(kernels.triangle).split(
        kernels.triangle.loops.i, 4
    ),
    "tile": lambda: Schedule(certificates.matmul).tile(
        certificates.matmul.loops.i, certificates.matmul.loops.k, 8, 4
    ),
    "a tile of a split loop": lambda: _split().tile(
        kernels.matvec.loops.i.outer, kernels.matvec.loops.i.inner, 8, 4
    ),
    "a tile of a loop split twice": lambda: dataflow.split_twice.tile(
        dataflow.scan.loops.r.outer.outer, dataflow.scan.loops.r.outer.inner, 8, 4
    ),
    "interchange": lambda: Schedule(certificates.matmul).interchange(
        *(getattr(certificates.matmul.loops, name) for name in "jki")
    ),
    "skew": lambda: Schedule(kernels.waves).skew(
        kernels.waves.loops.i, by=kernels.waves.loops.s
    ),
    "skew and tile": lambda: _skewed().tile(
        kernels.waves.loops.s, kernels.waves.loops.i, 4, 8
    ),
    "affine, with parallel waves": lambda: Schedule(kernels.waves).affine(
        "{ [s,i] -> [w,r] : w = i + 2 * s and r = s }"
    ).tag(kernels.waves.loops.r, "threads"),
    "diamonds": lambda: Schedule(kernels.waves).tile_image(
        {
            kernels.waves.loops.p: kernels.waves.loops.s + kernels.waves.loops.i,
            kernels.waves.loops.q: kernels.waves.loops.s - kernels.waves.loops.i,
        },
        {kernels.waves.loops.p: 4, kernels.waves.loops.q: 3},
        within=(kernels.waves.loops.s, kernels.waves.loops.i),
    ),
    "a parallel loop": lambda: Schedule(kernels.matvec).tag(
        kernels.matvec.loops.i, "threads"
    ),
    "a parallel loop in lanes": lambda: Schedule(certificates.matmul).simd(
        certificates.matmul.loops.j
    ),
    "unroll": lambda: Schedule(certificates.matmul).unroll(
        certificates.matmul.loops.j, 4
    ),
    "a zero that no read sees": lambda: Schedule(certificates.stages),
    "a scratch cell filled again in every iteration": lambda: Schedule(
        certificates.refilled
    ).split(certificates.refilled.loops.j, 4),
    "fuse": lambda: _fused(),
    "fuse one step behind, and split": lambda: _behind().split(
        certificates.staggered.twice.i, 8
    ),
}


def _fused() -> Schedule:
    k = certificates.stages
    return Schedule(k).fuse(k.twice.i, k.more.i)


def _behind() -> Schedule:
    k = certificates.staggered
    return Schedule(k).fuse(k.twice.i, k.neighbours.i, shift=1)


def _expanded(k: Any = kernels.matvec) -> Schedule:
    return Schedule(k).expand_reduction(k.loops.j)


def _regrouped() -> Schedule:
    j = kernels.matvec.loops.j
    return _expanded().split(j, 4).interchange(j.inner, j.outer)


def expansion(k: Any = kernels.matvec) -> Certificate:
    """The certificate of a sum written out."""
    new = _expanded(k).term
    evidence = evidence_of(new)
    return written(evidence.source, new, evidence.record)


def _split() -> Schedule:
    return Schedule(kernels.matvec).split(kernels.matvec.loops.i, 4)


def _skewed() -> Schedule:
    loops = kernels.waves.loops
    return Schedule(kernels.waves).skew(loops.i, by=loops.s)


@pytest.mark.lean
@pytest.mark.parametrize("name", CERTIFIED)
def test_lean_certifies_for_all_sizes(name: str, lean: None) -> None:
    result = CERTIFIED[name]().certify()
    assert result.certified, str(result)
    (step,) = result.steps
    assert step.seconds > 0
    assert not step.exact
    if "parallel" in name:
        assert "(.loop true" in step.certificate.target.code


@pytest.mark.lean
def test_a_sum_added_up_where_it_is_stored(lean: None) -> None:
    """Without a value there before nothing is regrouped, with one the sum is."""
    result = _expanded().certify()
    assert result.certified, str(result)
    assert not result.steps[-1].exact
    assert "the old sum in y was added up in the type of y" in str(result)
    result = _expanded(certificates.residual).certify()
    assert result.certified, str(result)
    assert result.steps[-1].exact == ("r",)
    assert "certified in exact arithmetic, since the sum in r is" in str(result)


@pytest.mark.lean
def test_a_sum_in_another_order_is_exact_arithmetic(lean: None) -> None:
    result = _regrouped().certify()
    assert result.certified, str(result)
    expanded, moved = result.steps
    assert not expanded.exact and moved.exact == ("y",)
    text = moved.certificate.lean()
    assert "(allowed : certificate.Allows I)" in text


@pytest.mark.lean
@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("advection", "reference_velocity"),
        ("advection", "normal_velocity"),
        ("advection", "lift"),
        ("loopty.stdlib.ml", "linear"),
        ("loopty.stdlib.ml", "layernorm"),
        ("loopty.stdlib.ml", "gelu"),
    ],
)
def test_lean_certifies_library_kernels(
    module: str, name: str, lean: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(EXAMPLES))
    k = getattr(importlib.import_module(module), name)
    schedule = Schedule(k)
    loops = [schedule._handle_of(iname) for iname in schedule.order[:2]]
    for made in (schedule.tile(*loops, 8, 4), schedule.interchange(*loops[::-1])):
        result = made.certify()
        assert result.certified, str(result)


# }}}


# {{{ what Lean refuses


def refused(certificate: Certificate, reason: str) -> None:
    verdict = check(certificate)
    assert verdict.verdict == "refused", str(verdict)
    assert reason in verdict.reason, verdict.reason


def changed(certificate: Certificate, field: str, k: int, value: Any) -> Certificate:
    """The certificate with entry ``k`` of ``field`` replaced, or left out."""
    entries = list(getattr(certificate, field))
    entries[k : k + 1] = [] if value is None else [value]
    return dataclasses.replace(certificate, **{field: tuple(entries)})


def exchanged(code: str) -> str:
    """The program with the two parts of its first sequence the other way round."""
    start = at = code.index("(.seq\n") + len("(.seq\n")
    ends = []
    depth = 0
    while len(ends) < 2:
        depth += {"(": 1, ")": -1}.get(code[at], 0)
        at += 1
        if code[at - 1] == ")" and not depth:
            ends.append(at)
    first, second = code[start : ends[0]], code[ends[0] : ends[1]]
    return f"{code[:start]}{second.lstrip()}\n{first}{code[ends[1]:]}"


@pytest.mark.lean
def test_lean_refuses_a_changed_map(lean: None) -> None:
    found = tiled()
    place = found.places[0]
    wrong = dataclasses.replace(
        place, loops=(f"(.add {place.loops[0]} (.const 1))", *place.loops[1:])
    )
    refused(changed(found, "places", 0, wrong), "the old instance of new statement 0")
    (image,), others = found.images
    outer, inner, j = image.loops
    wrong = dataclasses.replace(image, loops=(inner, outer, j))
    refused(
        dataclasses.replace(found, images=((wrong,), others)),
        "every instance runs of old statement 0",
    )


@pytest.mark.lean
def test_lean_refuses_a_swapped_pair(lean: None) -> None:
    """The reasons of a store and a read, exchanged, and the two statements."""
    found = tiled()
    k = next(
        k for k, r in enumerate(found.reasons)
        if (r.first, r.second, r.array) == (0, 1, "row")
    )
    reason = found.reasons[k]
    swapped = dataclasses.replace(reason, first=1, second=0)
    refused(
        changed(found, "reasons", k, swapped), "the order at row of new statements 0 1"
    )
    # The same two statements the other way round in each iteration.
    target = dataclasses.replace(found.target, code=exchanged(found.target.code))
    refused(dataclasses.replace(found, target=target), "new statement 0")


@pytest.mark.lean
def test_lean_refuses_a_missing_piece(lean: None) -> None:
    found = tiled()
    refused(
        dataclasses.replace(found, images=((), found.images[1])),
        "every instance runs of old statement 0",
    )
    refused(changed(found, "places", 1, None), "there is no origin for new statement 1")
    k = next(k for k, r in enumerate(found.reasons) if r.levels)
    refused(changed(found, "reasons", k, None), "the order at row")
    # A target that stops one iteration early.
    code = found.target.code.replace(
        "(.loop false (.const 0)", "(.loop false (.const 1)", 1
    )
    assert code != found.target.code
    target = dataclasses.replace(found.target, code=code)
    refused(dataclasses.replace(found, target=target), "every instance runs")


@pytest.mark.lean
def test_lean_refuses_a_loop_that_may_not_be_parallel(lean: None) -> None:
    found = tiled()
    code = found.target.code.replace("(.loop false", "(.loop true", 1)
    target = dataclasses.replace(found.target, code=code)
    refused(dataclasses.replace(found, target=target), "the order at row")


@pytest.mark.lean
def test_lean_refuses_a_zero_that_is_read(lean: None) -> None:
    """Of a zero left out, every read of the array has to name a later store."""
    found = of(_fused())
    assert found.fills == ("y",) and len(found.gone) == 1
    (seen,) = found.seen
    unseen = "every value of y is stored before it is read"
    refused(dataclasses.replace(found, seen=()), unseen)
    (image,) = seen.images
    ahead = dataclasses.replace(image, loops=(f"(.add {image.loops[0]} (.const 1))",))
    wrong = dataclasses.replace(seen, images=(ahead,))
    refused(dataclasses.replace(found, seen=(wrong,)), unseen)
    refused(dataclasses.replace(found, fills=()), "stores in an array that is kept")
    # A value of the iteration before: the zero stored since then is lost.
    k = certificates.refilled
    found = of(Schedule(k).split(k.loops.j, 4))
    seen = found.seen[0]
    (image,) = seen.images
    (row,) = image.loops
    stale = (
        dataclasses.replace(image, when=f"(.le {row} (.const 0))"),
        dataclasses.replace(
            image,
            when=f"(.le (.const 1) {row})",
            loops=(f"(.add {row} (.const (-1)))",),
        ),
    )
    refused(
        changed(found, "seen", 0, dataclasses.replace(seen, images=stale)),
        "total is stored again between",
    )


@pytest.mark.lean
def test_lean_refuses_loops_fused_too_early(lean: None) -> None:
    """The second statement reads a cell ahead, and no longer runs a step behind."""
    found = of(_behind())
    place = found.places[1]
    refused(
        changed(found, "places", 1, dataclasses.replace(place, loops=("(.var 1)",))),
        "new statement 1",
    )


@pytest.mark.lean
def test_lean_refuses_a_sum_put_elsewhere(lean: None) -> None:
    found = expansion()
    (move,) = found.moves
    refused(dataclasses.replace(found, moves=()), "new statement")
    refused(
        dataclasses.replace(found, moves=(dataclasses.replace(move, array="x"),)),
        "a sum cannot be added up where it is stored",
    )
    # What was in the cell is added first now, which regroups the sum.
    found = expansion(certificates.residual)
    (move,) = found.moves
    assert move.exact
    refused(
        dataclasses.replace(found, moves=(dataclasses.replace(move, exact=False),)),
        "a sum cannot be added up where it is stored",
    )


@pytest.mark.lean
def test_lean_refuses_a_regrouped_sum_that_is_not_named(lean: None) -> None:
    found = of(_regrouped())
    assert found.sums == ("y",)
    refused(dataclasses.replace(found, sums=()), "the order at y")
    # Any order is not at the same time.
    code = found.target.code.replace("(.loop false", "(.loop true")
    target = dataclasses.replace(found.target, code=code)
    refused(dataclasses.replace(found, target=target), "one after the other")


@pytest.mark.lean
def test_lean_refuses_a_proof_that_rests_on_an_axiom(
    lean: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = tiled().lean()
    monkeypatch.setattr(
        Certificate, "lean", lambda self: text.replace("  certify\n", "  sorry\n")
    )
    refused(tiled(), "the proof rests on more than Lean")


# }}}


# {{{ what no rule covers


def test_a_step_without_a_rule_is_not_certified_by_name() -> None:
    k = certificates.stages
    result = _fused().contract(k.y).certify()
    assert not result.certified
    loops, step = result.steps  # the steps on loops have a verdict of their own
    assert loops.verdict in ("certified", "not checked")
    assert "contract" not in loops.step
    assert (step.verdict, step.reason) == (
        "not certified",
        "no rule covers contract: it puts values in other cells",
    )
    assert "contract" in step.step and step.certificate is None
    k = kernels.matvec
    split = Schedule(k).split(k.loops.j, 4).certify().steps[-1]
    assert (split.verdict, split.reason) == (
        "not certified", "it changes the loop of a sum"
    )


def test_a_term_added_as_zero_is_not_certified() -> None:
    step = _expanded(certificates.off_diagonal).certify().steps[-1]
    assert (step.verdict, step.reason) == (
        "not certified", "a term that the sum in y skips is added as zero"
    )


def test_another_precision_is_not_certified() -> None:
    """Its kernel has no record of the one it was made from."""
    k = certificates.matmul
    made = Schedule(k).split(k.loops.i, 4).precision("fp32", strict=False)
    first = made.certify().steps[0]
    assert (first.step, first.verdict) == ("precision", "not certified")


def test_a_kernel_that_reads_its_subscripts_is_not_certified() -> None:
    k = kernels.gather
    (step,) = Schedule(k).split(k.loops.i, 4).certify().steps
    assert step.verdict == "not certified"
    assert "depends on data, ix[i]" in step.reason


def test_a_derived_kernel_is_not_certified() -> None:
    from loopty import fuse_kernels

    both = fuse_kernels(certificates.twice, certificates.more, buffer="y").kernel
    assert evidence_of(both.term).record is None
    step = certify(Schedule(both)).steps[0]
    assert step.verdict == "not certified"
    assert "it makes another kernel" in step.reason


def test_without_lean_nothing_is_certified(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    k = kernels.triangle
    result = Schedule(k).split(k.loops.i, 4).certify()
    assert not result.certified
    assert result.steps[0].verdict == "not checked"
    assert result.steps[0].certificate is not None


# }}}


# {{{ the table of transforms


def test_the_table_has_every_transform_once() -> None:
    """``docs/lean-meaning.md`` says of each what the code here does with it."""
    builds = {"compile", "compile_c", "compiled", "launch", "part", "storage"}
    reads = {k for k, why in transforms.NOT_TRIED.items() if why == transforms._READS}
    methods = set(transforms.public_methods()) - builds - reads
    lists = [set(cert.RULES), set(cert.SHORTHAND), set(cert.NO_RULE)]
    assert set().union(*lists) == methods
    assert sum(map(len, lists)) == len(methods)
    for name, steps in cert.SHORTHAND.items():
        assert set(steps) <= set(cert.RULES), name

    page = Path(__file__).resolve().parent.parent / "docs" / "lean-meaning.md"
    rows = re.findall(
        r"^\| `(\w+)` \| (certified|tested only|not covered) \| (.+) \|$",
        page.read_text(encoding="utf-8"), re.MULTILINE,
    )
    assert [name for name, _, _ in rows] == sorted(methods)
    for name, status, why in rows:
        if name in cert.NO_RULE:
            untried = transforms.NOT_TRIED.get(name) == transforms._CUDA
            assert status == ("not covered" if untried else "tested only"), name
            assert why.startswith(cert.NO_RULE[name]), name
        else:
            assert status == "certified", name


#: These give no schedule to certify, or the schedule of another kernel.
_OTHERS = {"fast_path", "specialize", "specialize_when", "tile_waterfall"}


@pytest.mark.parametrize(
    "method", sorted(set(cert.NO_RULE) & set(transforms.STEPS) - _OTHERS)
)
def test_a_step_without_a_rule_never_leaves_a_certificate(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the generated kernels: one verdict at least says that no rule covers it."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    tried = 0
    for seed in range(200):
        if method not in FITS.get(family_of(seed), (method,)):
            continue
        source = kernel_of(seed)
        steps = transforms.steps_for(method, parts(source), random.Random(seed), "c")
        for step in steps[:3]:
            try:
                k = load(source)
                schedule = Schedule(k)
                made = eval(step, names(schedule, k, None))  # noqa: S307 - our text
            except Exception:  # noqa: BLE001, S112 - loopty does not take it
                continue
            verdicts = [each.verdict for each in made.certify().steps]
            assert "not certified" in verdicts, f"{step} of\n{source}"
            tried += 1
        if tried >= 3:
            return
    assert tried, "no generated kernel takes the step"


# }}}
