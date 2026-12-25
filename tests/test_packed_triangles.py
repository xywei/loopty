"""Packed storage at a formula: triangles, by either row, and domains like them."""

from __future__ import annotations

import itertools
import re
import shutil
from importlib import import_module

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real
from lanky.terms import Var

from loopty import Arr, Fin, IslOracle, Schedule, Sigma, Where, emit_code, kernel
from loopty.backends.executor import LoopyExecutor
from loopty.ir import packing
from loopty.ir.packing import packed_place

a, b, c, i, j, k, m, n = (Var(name) for name in "abcijkmn")
size, boxes = Var("size"), Var("boxes")

BY_M = Where[b : Fin[boxes], m : Fin[size], n : Fin[size], m <= n]
BY_N = Where[b : Fin[boxes], n : Fin[size], m : Fin[size], m <= n]
BLOCKS = Where[i : Fin[n], j : Fin[n], a : Fin[k], c : Fin[k], j <= i]

FORMULAS = {
    "lower": (Where[i : Fin[n], j : Fin[n], j <= i], "i*(i + 1) // 2 + j"),
    "strict": (Where[i : Fin[n], j : Fin[n], j < i], "i*(i - 1) // 2 + j"),
    "upper": (Where[i : Fin[n], j : Fin[n], i <= j], "i*(2*n + 1 - i) // 2 + j - i"),
    "strict upper": (Where[i : Fin[n], j : Fin[n], i < j], None),
    "sigma": (Sigma[i : Fin[n], Fin[i + 1]], None),
    "by m": (BY_M, None),
    "by n": (BY_N, "b*(size*(size + 1) // 2) + n*(n + 1) // 2 + m"),
    "boxes inside": (Where[i : Fin[n], b : Fin[k], j : Fin[n], i <= j], None),
    "blocks": (BLOCKS, None),
    "blocks of four": (
        Where[i : Fin[n], j : Fin[n], k : Fin[4], j <= i], "i*(2*i + 2) + j*4 + k",
    ),
    "taylor": (Where[i : Fin[n + 1], j : Fin[n + 1], i + j <= n], None),
    "pyramid": (Where[i : Fin[n], j : Fin[n], k : Fin[n], (j <= i) & (k <= j)], None),
    "harmonics": (Where[n : Fin[size], m : Fin[2 * size], m <= 2 * n], "n*n + m"),
    "trapezoid": (Where[i : Fin[n], j : Fin[m], i <= j], None),
    "from the third row": (Where[i : Fin[n], j : Fin[n], (i >= 2) & (j <= i)], None),
    "box": (Where[i : Fin[n], j : Fin[m]], "i*m + j"),
}

TABLES = {
    "band": Where[i : Fin[n], j : Fin[n], (i - j <= 1) & (j - i <= 1)],
    "a row left out": Where[i : Fin[n], j : Fin[n], (i % 2 == 0) & (j <= i)],
}


@pytest.mark.parametrize("name", FORMULAS)
def test_the_formula_counts_the_cells_before(name):
    """At every size up to 5, the place of a cell is its rank in the enumeration."""
    domain, text = FORMULAS[name]
    place = packed_place(domain)
    assert place is not None
    if text is not None:
        assert str(place) == text
    names = sorted(domain.size_names())
    seen = 0
    for values in itertools.product(range(6), repeat=len(names)):
        fixed = domain.fixed(dict(zip(names, values, strict=True)))
        table = fixed.table()
        for rank, point in enumerate(fixed.points()):
            assert place.at(point, fixed.sizes) == rank
            assert fixed.address(point, "packed") == rank
            # and it is what the table of row starts said
            assert table[fixed.table_index(0, point[:-1])] + point[-1] == rank
            seen += 1
    assert seen


@pytest.mark.parametrize("name", TABLES)
def test_a_domain_without_one_formula_keeps_its_table(name):
    domain = TABLES[name]
    assert packed_place(domain) is None

    @kernel
    def fill(out: Arr[domain, Real]):
        for i, j in out.dom:
            out[i, j] = 10.0 * i + j

    schedule = Schedule(fill, target="c").pack(fill.out)
    assert schedule.lowering.tables == {"out": "off_out"}
    assert not [f for f in schedule.facts() if f.kind == "packed-rows"]
    out = Arr.zeros(domain, n=4, storage="packed")
    LoopyExecutor().run(schedule, out=out)
    assert out.numpy().tolist() == [10.0 * i + j for i, j in out.domain.points()]


def test_a_union_of_pieces_keeps_its_table():
    from pathlib import Path

    from lanky.check import import_path

    kernels = import_path(str(Path(__file__).parent / "kernels" / "domains.py"))
    found = [
        Schedule(value).pack(getattr(value, name)).lowering.tables
        for value in vars(kernels).values() if hasattr(value, "arg_types")
        for name, typ in value.arg_types.items()
        if hasattr(getattr(typ, "domain", None), "pieces")
    ]
    assert found and all(found)


def test_a_wrong_running_sum_is_refused(monkeypatch):
    """The polynomial that sums the rows is checked, whoever computed it."""
    right = packing._running
    domain = Where[i : Fin[n], j : Fin[n], j <= i]

    def off_by_a_row(found, name):
        return packing._plus(right(found, name), {((name, 1),): packing.Fraction(1)})

    packed_place.cache_clear()
    monkeypatch.setattr(packing, "_running", off_by_a_row)
    try:
        assert packed_place(domain) is None
    finally:
        packed_place.cache_clear()
    monkeypatch.undo()
    assert packed_place(domain) is not None


@kernel
def by_m(out: Arr[BY_M, Real], x: Arr[Fin[boxes], Real], w: Arr[Fin[size], Real]):
    for b in x.dom:
        for m in w.dom:
            for n in w.dom:
                if m <= n:
                    out[b, m, n] = x[b] * w[m] + 10.0 * w[n]


@kernel
def by_n(out: Arr[BY_N, Real], x: Arr[Fin[boxes], Real], w: Arr[Fin[size], Real]):
    for b in x.dom:
        for m in w.dom:
            for n in w.dom:
                if m <= n:
                    out[b, n, m] = x[b] * w[m] + 10.0 * w[n]


def inputs(count):
    return {"x": np.arange(3.0) + 1, "w": np.arange(float(count)) + 1}


def expected(kern, count):
    data = inputs(count)
    domain = kern.arg_types["out"].domain.fixed({"boxes": 3, "size": count})
    values = []
    for box, row, column in domain.points():
        m, n = sorted((row, column))
        values.append(data["x"][box] * data["w"][m] + 10.0 * data["w"][n])
    return values


@pytest.mark.parametrize("target", ["c", "opencl"])
@pytest.mark.parametrize("kern", [by_m, by_n], ids=["by m", "by n"])
def test_both_row_orders_run_as_the_cells_say(kern, target):
    if target == "opencl":
        cl = pytest.importorskip("pyopencl")
        try:
            if not any(p.get_devices() for p in cl.get_platforms()):
                pytest.skip("no OpenCL device")
        except cl.Error:
            pytest.skip("no OpenCL device")
    for count in (1, 2, 5):
        sizes = {"boxes": 3, "size": count}
        native = Arr.zeros(kern.arg_types["out"].domain, storage="packed", **sizes)
        kern(native, **inputs(count))
        out = Arr.zeros(kern.arg_types["out"].domain, storage="packed", **sizes)
        schedule = Schedule(kern, target=target).pack(kern.out)
        LoopyExecutor(target).run(schedule, out=out, **inputs(count))
        assert out.numpy().tolist() == expected(kern, count)
        assert native.numpy().tolist() == expected(kern, count)


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
def test_the_shared_library_takes_the_packed_array_alone():
    schedule = Schedule(by_m, target="c").pack(by_m.out).parallel(by_m.out.b)
    out = Arr.zeros(BY_M, boxes=3, size=5, storage="packed")
    schedule.compile_c()(out=out, **inputs(5))
    assert out.numpy().tolist() == expected(by_m, 5)


@pytest.mark.parametrize("target", ["c", "opencl", "cuda"])
@pytest.mark.parametrize("kern", [by_m, by_n], ids=["by m", "by n"])
def test_the_generated_code_reads_no_index_array(kern, target):
    schedule = Schedule(kern, target=target).pack(kern.out)
    text = emit_code(schedule)
    assert not schedule.lowering.tables
    assert "off_out" not in text
    (address,) = re.findall(r"out\[(.*?)\] = ", text)
    assert "[" not in address
    if target != "opencl":
        assert address == {
            by_m: "b * ((size * (size + 1)) / 2) + (m * (2 * size + 1 + -1 * m)) / 2"
            " + n + -1 * m",
            by_n: "b * ((size * (size + 1)) / 2) + (n * (n + 1)) / 2 + m",
        }[kern]


@pytest.mark.parametrize("target", ["c", "opencl", "cuda"])
def test_the_formula_is_computed_in_64_bits(target):
    """``m*(2*size + 1 - m)`` is twice the place, and passes 2**31 before it does."""
    from loopty.verify.address_reader import read_addresses

    schedule = Schedule(by_n, target=target).pack(by_n.out)
    assert not list(read_addresses(schedule))


def test_the_schedule_says_what_was_decided():
    schedule = Schedule(by_n, target="c").pack(by_n.out)
    (fact,) = [f for f in schedule.facts() if f.kind == "packed-rows"]
    assert fact.status is Status.DECIDED
    assert fact.statement == (
        "out is stored row after row: out[b, n, m] is at "
        "b*(size*(size + 1) // 2) + n*(n + 1) // 2 + m, and each row starts where the "
        "one before it ends"
    )
    module, _, name = fact.provenance["each place is used once"].rpartition(".")
    assert name in import_module(module).__all__
    assert not [f for f in Schedule(by_n).facts() if f.kind == "packed-rows"]


def test_a_write_below_the_diagonal_is_still_refuted():
    @kernel
    def everywhere(out: Arr[BY_M, Real], x: Arr[Fin[boxes], Real]):
        for b in x.dom:
            for m in Fin[size]:
                for n in Fin[size]:
                    out[b, m, n] = x[b]

    facts = [f for f in everywhere.facts() if f.kind == "in-bounds"]
    found = [IslOracle().establish(f) for f in facts if f.statement.startswith("out[")]
    assert found and all(f.status is Status.REFUTED for f in found)
