"""All-size L2 transform certificates, tamper refusals, and coverage matrix (#752).

Tests Lean-proved all-size certification for:
- storage contraction (``Schedule.contract``, scalar and modulo windows, and
  ``Schedule.fuse_stages``);
- storage renaming / privatization (``Schedule.rename`` both ``along=...`` and
  split write groups);
- kernel batching (``Schedule.batch`` with symbolic and literal batch sizes,
  trailing and leading layouts);
- atomic sum updates (``Schedule.atomic`` with parallel reduction loops,
  reporting exact arithmetic and L5 rounding bounds);
- core library kernels (``tile``, ``interchange``, ``fuse``,
  ``expand_reduction``).

Every tamper test mutates a Lean-accepted certificate *after* ISL has finished
so that Lean alone must detect and refuse the tampered map, clobbered cell,
swapped pair, or missing piece.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kernels import certificates
from kernels import lean_programs as kernels
from loopty import Arr, Fin, Schedule, kernel
from loopty.schedule import certificate as cert
from loopty.schedule.certificate import check
from loopty.schedule.rewrites import evidence_of
from loopty.schedule.transform_certs import (
    BatchCertificate,
    RemapCertificate,
    written_batch,
    written_contract,
    written_rename,
)
from loopty.stdlib import ml
from soundness import transforms

F = np.float64


@pytest.fixture(scope="module")
def lean() -> None:
    if shutil.which("lean") and not os.environ.get("LANKY_LEAN_DISABLE"):
        return
    if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
        pytest.fail("LANKY_LEAN_TEST_REQUIRED is set, but there is no Lean")
    pytest.skip("no Lean")


def _refused(certificate: Any, expected: str = "") -> None:
    verdict = check(certificate)
    assert verdict.verdict == "refused", str(verdict)
    if expected:
        assert expected in verdict.reason, verdict.reason


# {{{ helper kernels


@kernel
def _reused_scratch(
    x: Arr[Fin[n], F], u: Arr[Fin[n], F], v: Arr[Fin[n], F]  # noqa: F821
):
    t = Arr.zeros_like(x)
    for i in x.dom:
        t[i] = 2.0 * x[i]
    for i in u.dom:
        u[i] = t[i] + 1.0
    for i in x.dom:
        t[i] = 3.0 * x[i]
    for i in v.dom:
        v[i] = t[i] + 2.0


# }}}


# {{{ 1. All-size Lean certification of contract, rename, batch, atomic


@pytest.mark.lean
def test_lean_certifies_contract_scalar_and_modulo(lean: None) -> None:
    # Scalar contraction: y[i] -> y[0] after fuse.
    k = certificates.stages
    sched = Schedule(k).fuse(k.twice.i, k.more.i).contract(k.y)
    result = sched.certify()
    assert result.certified, str(result)
    assert len(result.steps) == 2
    assert isinstance(result.steps[1].certificate, RemapCertificate)
    assert not result.steps[1].exact

    # Modulo sliding-window contraction: y[i] -> y[i % 2] after shifted fuse.
    ks = certificates.staggered
    sched_mod = Schedule(ks).fuse(ks.twice.i, ks.neighbours.i, shift=1).contract(ks.y)
    result_mod = sched_mod.certify()
    assert result_mod.certified, str(result_mod)
    assert len(result_mod.steps) == 2
    assert isinstance(result_mod.steps[1].certificate, RemapCertificate)

    # fuse_stages shorthand (sequential) certifies end-to-end.
    sched_fs = Schedule(k).fuse_stages(
        (k.twice.i, k.more.i), shared=(k.y,), group_axis=None
    )
    result_fs = sched_fs.certify()
    assert result_fs.certified, str(result_fs)


@pytest.mark.lean
def test_lean_certifies_rename_privatize_and_split(lean: None) -> None:
    # Mode 1: scratch privatization along outer loop, enabling parallel(i)!
    kt = kernels.triangle
    sched_priv = (
        Schedule(kt).rename(kt.row, along=kt.loops.i).parallel(kt.loops.i)
    )
    result_priv = sched_priv.certify()
    assert result_priv.certified, str(result_priv)
    assert len(result_priv.steps) == 2
    assert isinstance(result_priv.steps[0].certificate, RemapCertificate)
    assert not result_priv.steps[0].exact

    # Mode 2: splitting disjoint write groups of reused scratch array.
    sched_split = Schedule(_reused_scratch).rename(_reused_scratch.t)
    result_split = sched_split.certify()
    assert result_split.certified, str(result_split)
    assert len(result_split.steps) == 1
    assert isinstance(result_split.steps[0].certificate, RemapCertificate)


@pytest.mark.lean
def test_lean_certifies_batch_symbolic_and_literal(lean: None) -> None:
    km = kernels.matvec

    # Symbolic batch size B, trailing layout (with unexpanded reduce_sum).
    sched_sym = Schedule(km).batch("b", "B")
    res_sym = sched_sym.certify()
    assert res_sym.certified, str(res_sym)
    assert len(res_sym.steps) == 1
    assert isinstance(res_sym.steps[0].certificate, BatchCertificate)
    assert not res_sym.steps[0].exact

    # Literal batch size 4, leading layout.
    sched_lit = Schedule(km).batch("b", 4, layout="leading")
    res_lit = sched_lit.certify()
    assert res_lit.certified, str(res_lit)
    assert isinstance(res_lit.steps[0].certificate, BatchCertificate)

    # Batch on a real library kernel chained with parallel on the batch axis.
    sched_lib = Schedule(ml.linear).batch("batch_idx", "B")
    b_loop = sched_lib._handle_of("batch_idx")
    res_lib = sched_lib.parallel(b_loop).certify()
    assert res_lib.certified, str(res_lib)
    assert len(res_lib.steps) == 2


@pytest.mark.lean
def test_lean_certifies_atomic_in_exact_arithmetic(lean: None) -> None:
    km = kernels.matvec
    sched = (
        Schedule(km)
        .expand_reduction(km.loops.j)
        .atomic(km.y)
        .parallel(km.loops.j)
    )
    result = sched.certify()
    assert result.certified, str(result)
    assert len(result.steps) == 2
    assert result.steps[1].exact == ("y",)
    assert "exact arithmetic" in str(result)
    assert "atomic" in str(result.steps[1].certificate)


@pytest.mark.lean
def test_lean_certifies_core_transforms_on_library_kernels(lean: None) -> None:
    # tile + interchange on ml.linear
    lin = Schedule(ml.linear)
    loops = [lin._handle_of(n) for n in lin.order[:2]]
    assert lin.tile(*loops, 8, 4).certify().certified
    assert lin.interchange(*loops[::-1]).certify().certified

    # expand_reduction + split + interchange on matvec (regroups sum -> exact)
    km = kernels.matvec
    j = km.loops.j
    exp = (
        Schedule(km)
        .expand_reduction(j)
        .split(j, 4)
        .interchange(j.inner, j.outer)
        .certify()
    )
    assert exp.certified, str(exp)
    assert any(v.exact == ("y",) for v in exp.steps)

    # fuse on staged kernel
    k = certificates.stages
    assert Schedule(k).fuse(k.twice.i, k.more.i).certify().certified


# }}}


# {{{ 2. Planted tamper / refutation tests (Lean alone must refuse every one)


@pytest.mark.lean
def test_lean_refuses_tampered_contract_clobber(lean: None) -> None:
    """Replacing modulo window `i % 2` with scalar `0` clobbers `y[i - 1]`."""
    ks = certificates.staggered
    sched = Schedule(ks).fuse(ks.twice.i, ks.neighbours.i, shift=1).contract(ks.y)
    term_seq, record_seq, _ = cert._loops_moved(sched)
    base_cert = cert.written(
        sched._term, term_seq, record_seq, parallel=frozenset(), unchanged=True
    )
    good = written_contract(
        base_cert.target, sched._windows, sched._term, "contract(staggered.y)"
    )
    assert check(good).certified

    # Tamper 1: shrink window i % 2 -> 0 in target code (clobbers live neighbor!).
    bad_code = good.target.code.replace("(.mod (.var 1) 2)", "(.const 0)")
    bad_code = bad_code.replace("(.mod (.add (.var 1) (.const (-1))) 2)", "(.const 0)")
    assert bad_code != good.target.code
    bad_target = dataclasses.replace(good.target, code=bad_code)
    _refused(dataclasses.replace(good, target=bad_target), "clobbered")

    # Tamper 2: drop a read witness (missing piece).
    _refused(dataclasses.replace(good, reads=()), "has a matching source")


@pytest.mark.lean
def test_lean_refuses_tampered_rename(lean: None) -> None:
    kt = kernels.triangle
    sched = Schedule(kt).rename(kt.row, along=kt.loops.i)
    ev = evidence_of(sched._term)
    assert ev is not None and ev.source is not None and ev.record is not None
    good = written_rename(ev.source, sched._term, ev.record)
    assert check(good).certified

    # Tamper 1: missing piece — drop read witness.
    _refused(dataclasses.replace(good, reads=()), "has a matching source")

    # Tamper 2: changed map — shift witness loop index by +1.
    r0 = good.reads[0]
    im0 = r0.images[0]
    shifted = dataclasses.replace(
        im0, loops=(f"(.add {im0.loops[0]} (.const 1))", *im0.loops[1:])
    )
    bad_read = dataclasses.replace(r0, images=(shifted, *r0.images[1:]))
    _refused(
        dataclasses.replace(good, reads=(bad_read, *good.reads[1:])),
        "has a matching source",
    )

    # Tamper 3: mark renamed array not in scratch when target writes it.
    _refused(
        dataclasses.replace(good, scratch=()),
        "non-scratch array",
    )


@pytest.mark.lean
def test_lean_refuses_tampered_batch(lean: None) -> None:
    km = kernels.matvec
    sched = Schedule(km).batch("b", "B")
    ev = evidence_of(sched._term)
    assert ev is not None and ev.source is not None and ev.record is not None
    good = written_batch(ev.source, sched._term, ev.record)
    assert check(good).certified

    # Tamper 1: changed iteration/lane map (shift lane expression by +1).
    o0 = good.origins[0]
    bad_origin = dataclasses.replace(o0, lane=f"(.add {o0.lane} (.const 1))")
    _refused(
        dataclasses.replace(good, origins=(bad_origin, *good.origins[1:])),
        "the old instance and lane",
    )

    # Tamper 2: missing piece (drop images of old statement 0).
    _refused(
        dataclasses.replace(good, images=((), *good.images[1:])),
        "every batched instance runs",
    )

    # Tamper 3: remove loop-carried in-lane order reason for a conflicting pair.
    k_reason = next(
        k for k, r in enumerate(good.reasons) if r.first == r.second and r.levels
    )
    reasons_missing = good.reasons[:k_reason] + good.reasons[k_reason + 1 :]
    _refused(
        dataclasses.replace(good, reasons=reasons_missing),
        "the in-lane order",
    )

    # Tamper 4: drop a written array from `widened` (writing a shared array!).
    bad_widened = tuple((a, t) for a, t in good.widened if a != "y")
    _refused(
        dataclasses.replace(good, widened=bad_widened),
        "shared (unwidened) array",
    )


@pytest.mark.lean
def test_lean_refuses_tampered_atomic(lean: None) -> None:
    """Dropping `y` from `certificate.atomic` on a parallel reduction is refused."""
    km = kernels.matvec
    sched = (
        Schedule(km)
        .expand_reduction(km.loops.j)
        .atomic(km.y)
        .parallel(km.loops.j)
    )
    term_moved, record, parallel = cert._loops_moved(sched)
    good = cert.written(
        sched._term,
        term_moved,
        record,
        parallel=parallel,
        unchanged=True,
        assumptions=sched._assumptions,
        atomic=tuple(sorted(sched._atomic)),
    )
    assert good.atomic == ("y",)
    assert check(good).certified

    # Without atomic permission, parallel updates to y[i] conflict!
    _refused(dataclasses.replace(good, atomic=()), "the order at y")


# }}}


# {{{ 3. Transform coverage matrix (programmatic + docs/lean-meaning.md)


def test_transform_coverage_matrix_and_unruled_reporting() -> None:
    """Every public Schedule transform matches docs/lean-meaning.md."""
    builds = {"compile", "compile_c", "compiled", "launch", "part", "storage"}
    reads = {k for k, why in transforms.NOT_TRIED.items() if why == transforms._READS}
    methods = set(transforms.public_methods()) - builds - reads

    certified_set = set(cert.RULES) | set(cert.SHORTHAND)
    unruled_set = set(cert.NO_RULE)
    assert certified_set | unruled_set == methods
    assert not (certified_set & unruled_set)

    # All core L2 rules required by #752 are certified.
    for required in (
        "split",
        "tile",
        "interchange",
        "fuse",
        "expand_reduction",
        "contract",
        "rename",
        "batch",
        "atomic",
        "fuse_stages",
    ):
        assert required in certified_set, required

    # docs/lean-meaning.md agrees entry for entry.
    page = Path(__file__).resolve().parent.parent / "docs" / "lean-meaning.md"
    rows = dict(
        re.findall(
            r"^\| `(\w+)` \| (certified|tested only|not covered) \| .+? \|$",
            page.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    )
    assert set(rows) == methods
    for name in certified_set:
        assert rows[name] == "certified", name
    for name in unruled_set:
        expected = (
            "not covered"
            if transforms.NOT_TRIED.get(name) == transforms._CUDA
            else "tested only"
        )
        assert rows[name] == expected, name

    # An unruled transform explicitly reports `not certified` by name.
    k = certificates.stages
    res = Schedule(k).fuse(k.twice.i, k.more.i).substitute(k.y).certify()
    assert not res.certified
    assert res.steps[-1].verdict == "not certified"
    assert "substitute" in res.steps[-1].reason
