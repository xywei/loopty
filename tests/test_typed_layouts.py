"""A domain array names the layout that actually stores its arguments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from lanky.check import import_path
from lanky.ledger import Status
from lanky.prelude import Real
from lanky.terms import Var

from loopty import Arr, Fin, IslOracle, Schedule, Where, kernel, layout
from loopty.backends.executor import LoopyExecutor
from loopty.ir.layout import LayoutError
from test_layout_buffers import carried, dof_rows

storage_index = import_path(
    str(Path(__file__).resolve().parents[1] / "examples" / "storage_layouts.py")
).storage_index
a, b, c, e, ne = (Var(n) for n in ("a", "b", "c", "e", "ne"))
STORED = Where[a : Fin[2], b : Fin[5], a + b < 5]
DOFS = Where[e : Fin[ne], a : Fin[3], b : Fin[3], c : Fin[3]]


@kernel
def add_coefficients(
    src: Arr[STORED, Real, storage_index], dst: Arr[STORED, Real, storage_index]
):
    for a, b in dst.dom:
        dst[a, b] = src[a, b] + 10.0 * a + b


@kernel
def shift_dofs(src: Arr[DOFS, Real, dof_rows], dst: Arr[DOFS, Real, dof_rows]):
    for e, a, b, c in dst.dom:
        dst[e, a, b, c] = src[e, a, b, c] + 10.0 * e + a


def test_sumpy_source_cells_own_the_physical_layout_and_its_facts():
    src_type = add_coefficients.arg_types["src"]
    assert src_type.layout is storage_index
    assert add_coefficients.term.array_types["dst"].layout is storage_index
    source = np.arange(9, dtype=float)
    declared = Arr.from_cells(STORED, source, storage=storage_index)
    np.testing.assert_array_equal(declared.numpy(), [0, 1, 5, 2, 6, 3, 7, 4, 8])
    np.testing.assert_array_equal(declared.cells(), source)
    # Native writes back through the caller's own storage.
    plain = Arr.zeros(STORED, storage="packed")
    add_coefficients(declared, plain)
    expected = [v + 10 * a + b for v, (a, b) in zip(source, plain.domain.points())]
    np.testing.assert_array_equal(plain.cells(), expected)
    schedule = Schedule(add_coefficients)
    assert schedule.lowering.storage == {"src": storage_index, "dst": storage_index}
    assert schedule.kernel.default_entrypoint.arg_dict["src"].shape == (9,)
    assert not schedule.lowering.tables
    facts = add_coefficients.facts()
    required = {f.id for f in storage_index.facts() if f.kind != "layout-onto"}
    assert len(required) == 2
    assert all(sum(f.id == dep for f in facts) == 1 for dep in required)
    uses = [f for f in facts if f.kind in ("in-bounds", "disjoint-writes")]
    assert len(uses) == 3
    bounds, disjoint, _ = storage_index.facts()
    for fact in uses:
        dep = bounds if fact.kind == "in-bounds" else disjoint
        assert set(fact.rests_on) == {dep.id}
    assert all(IslOracle().establish(f).status is Status.DECIDED for f in uses)


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_sumpy_and_grudge_execute_through_the_declared_physical_buffers(target):
    if target == "opencl":
        cl = pytest.importorskip("pyopencl")
        try:
            devices = [
                device for host in cl.get_platforms() for device in host.get_devices()
            ]
        except cl.Error:
            pytest.skip("no OpenCL device")
        if not devices:
            pytest.skip("no OpenCL device")

    source = np.arange(9, dtype=float)
    x = Arr.from_cells(STORED, source, storage="box")
    y = Arr.zeros(STORED, storage=storage_index)
    LoopyExecutor(target).run(add_coefficients, x, y)
    expected = [v + 10 * a + b for v, (a, b) in zip(source, x.domain.points())]
    np.testing.assert_array_equal(y.cells(), expected)
    np.testing.assert_array_equal(
        y.numpy(), np.array(expected)[[0, 1, 5, 2, 6, 3, 7, 4, 8]]
    )

    for count in (0, 1, 3):
        values = np.arange(count * 27, dtype=float)
        x = Arr.from_cells(DOFS, values, storage=dof_rows, ne=count)
        y = Arr.zeros(DOFS, storage=dof_rows, ne=count)
        assert x.numpy().shape == (count, 27)
        LoopyExecutor(target).run(shift_dofs, x, y)
        expected = np.zeros((count, 27))
        for logical, (e, a, b, c) in enumerate(x.domain.points()):
            expected[e, a + 3 * b + 9 * c] = logical + 10 * e + a
        np.testing.assert_array_equal(y.numpy(), expected)


def test_typed_layout_rejects_a_different_domain_collisions_and_coordinate_overruns():
    @layout
    def collision(cell: STORED) -> Fin[9]:
        return 0

    for mapping, domain, error in (
        (collision, STORED, "one address"),
        (carried, DOFS, "outside"),
        (dof_rows, STORED, "different logical cells|sizes of the buffer"),
    ):
        with pytest.raises(LayoutError, match=error):
            Arr.zeros(domain, storage=mapping, **({"ne": 2} if domain is DOFS else {}))


def test_equal_logical_points_can_move_in_a_size_dependent_physical_buffer():
    # Both specializations have cells 0 and 1. The layout still moves them
    # when its size parameter changes, even though the logical box is fixed.
    domain = Where[a : Fin[2], a < Var("padding")]

    @layout
    def shifted(cell: Where[a : Fin[2], a < padding]) -> Fin[padding + 2]:  # noqa: F821
        (i,) = cell
        return padding + i  # noqa: F821

    values = Arr.from_cells(domain, [7.0, 8.0], storage=shifted, padding=2)
    larger = domain.fixed({"padding": 3})
    dest = values.stored(shifted, larger)
    np.testing.assert_array_equal(dest, [0, 0, 0, 7, 8])
    assert not np.shares_memory(dest, values.numpy())


def test_borrowed_physical_buffers_keep_axis_order_and_padding():
    @layout
    def padded(cell: STORED) -> (Fin[5], Fin[3]):
        a, b = cell
        return b, a

    buffer = np.full((5, 3), -1.0)
    cells = Arr.from_buffer(STORED, buffer, storage=padded)
    cells[1, 2] = 13.0
    assert np.shares_memory(buffer, cells.numpy())
    assert buffer[2, 1] == 13.0
    add_coefficients(Arr.from_cells(STORED, np.arange(9.0)), cells)
    np.testing.assert_array_equal(buffer[:, 2], -1)
    assert buffer[4, 1] == -1
    np.testing.assert_array_equal(cells.cells(), [0, 2, 4, 6, 8, 15, 17, 19, 21])
    with pytest.raises(ValueError, match="shape"):
        Arr.from_buffer(STORED, buffer.reshape(-1), storage=padded)


def test_native_and_compiled_argument_conversions_accept_read_only_inputs():
    source = np.arange(9, dtype=float)
    packed = Arr.from_cells(STORED, source, storage="packed")
    packed.numpy().flags.writeable = False
    for run in (
        add_coefficients,
        lambda x, y: LoopyExecutor().run(add_coefficients, x, y),
    ):
        out = Arr.zeros(STORED)
        run(packed, out)
        np.testing.assert_array_equal(out.cells(), [0, 2, 4, 6, 8, 15, 17, 19, 21])


@kernel
def bad_coordinates(x: Arr[DOFS, Real, carried]):
    for e, a, b, c in x.dom:
        x[e, a, b, c] = 1.0


def test_bad_typed_coordinates_and_explicit_schedule_overrides_fail_before_writes():
    from loopty.backends.lower import LoweringError

    with pytest.raises(LayoutError, match="outside"):
        _ = bad_coordinates.arg_types
    src = Arr.from_cells(DOFS, np.arange(27.0), ne=1)
    with pytest.raises(LayoutError, match="outside"):
        bad_coordinates(src)
    np.testing.assert_array_equal(src.cells(), np.arange(27.0))
    with pytest.raises(LoweringError, match="declares storage"):
        _ = Schedule(add_coefficients).pack(add_coefficients.src).lowering


def test_program_calls_preserve_the_layout_of_the_logical_argument():
    from loopty import program

    @program
    def twice(x, middle, y):
        add_coefficients(x, middle)
        add_coefficients(middle, y)

    source = Arr.from_cells(STORED, np.arange(9.0), storage=storage_index)
    middle = Arr.zeros(STORED)
    dest = Arr.zeros(STORED)
    @program
    def through_temporary(x, y):
        middle = Arr.zeros_like(x)
        add_coefficients(x, middle)
        add_coefficients(middle, y)

    assert twice.term.array_types["middle"].layout is storage_index
    LoopyExecutor().run(twice, source, middle, dest)
    expected = [0, 3, 6, 9, 12, 25, 28, 31, 34]
    np.testing.assert_array_equal(dest.cells(), expected)
    dest = Arr.zeros(STORED, storage=storage_index)
    sched = Schedule(through_temporary)
    assert sched.kernel.default_entrypoint.temporary_variables["middle"].shape == (9,)
    LoopyExecutor().run(sched, source, dest)
    np.testing.assert_array_equal(dest.cells(), expected)
