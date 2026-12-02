"""Reads of a repeatedly assigned temporary select their last original value."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from lanky.ledger import Ledger, Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, program
from loopty.executor import LoopyExecutor
from loopty.schedule import IllegalCast


@kernel
def first(u: Arr[Fin[n], Real], f: Arr[Fin[n], Real]):  # noqa: F821
    for j in f.dom:
        f[j] = 3.0 * u[j]


@kernel
def second(u: Arr[Fin[n], Real], f: Arr[Fin[n], Real]):  # noqa: F821
    for k in f.dom:
        f[k] = u[k] + 7.0


@kernel
def consume(f: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = f[i]


@program
def repeated(u, y):
    f = Arr.zeros_like(u)
    first(u, f)
    second(u, f)
    consume(f, y)


@program
def between(u, y, z):
    f = Arr.zeros_like(u)
    first(u, f)
    consume(f, y)
    second(u, f)
    consume(f, z)


def compact(target="c"):
    return Schedule(repeated, target=target).fuse(repeated.second.k, repeated.consume.i)


def test_latest_source_value_lives_in_one_slot():
    whole = compact()
    schedule = whole.contract(repeated.f, registers=False)
    assert schedule.windows["f"].versioned
    assert schedule.windows["f"].extents == (1,)
    rewrite, source_input, caller = schedule.storage_facts(include_inputs=True)
    assert rewrite.status is source_input.status is Status.DECIDED
    ledger = Ledger([*schedule.facts(), rewrite, source_input, caller])
    support = ledger.support(rewrite)
    assert support.effective is Status.ASSUMED and caller.id in support.under
    changed = schedule.split(repeated.second.k, 2)
    assert changed.storage_facts()[0].provenance["stale"]
    with pytest.raises(IllegalCast) as caught:
        Schedule(repeated, sizes={"n": 5}).contract(repeated.f, lambda k: 0)
    (reader, _), (selected, at), (overwriter, other), _ = caught.value.witness
    assert (reader, selected, overwriter) == ("consume.S0", "second.S0", "second.S0")
    assert at != other


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_repeated_store_executes_the_selected_value(target):
    if target == "opencl":
        pytest.importorskip("pyopencl")
    schedule = compact(target).contract(repeated.f, registers=False)
    for n in (1, 2, 7, 16):
        u = np.linspace(-9, 9, n)
        inputs = {"u": Arr.from_numpy(u), "y": Arr.zeros(n)}
        result = LoopyExecutor(target=target).run(schedule, **inputs)
        np.testing.assert_array_equal(result["y"], u + 7)


def intermediate_versions(target="c"):
    schedule = Schedule(between, target=target)
    one = schedule.fuse(between.first.j, between.consume[0].i)
    two = one.fuse(between.second.k, between.consume[1].i)
    return two.contract(between.f, registers=False)


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_reader_before_a_later_write_sees_the_earlier_version(target):
    if target == "opencl":
        pytest.importorskip("pyopencl")
    schedule = intermediate_versions(target)
    assert "f.zeros" in schedule._gone
    assert schedule._unseen["f"].status is Status.DECIDED
    assert schedule.windows["f"].extents == (1,)
    u = np.array([2.0, 0.0, -3.0, 1.0, 8.0])
    result = LoopyExecutor(target=target).run(
        schedule, Arr.from_numpy(u), Arr.zeros(5), Arr.zeros(5)
    )
    np.testing.assert_array_equal(result["y"], 3 * u)
    np.testing.assert_array_equal(result["z"], u + 7)


def test_an_actual_selected_writer_of_the_wrong_value_fails_the_input_chain():
    from loopty.backend import lower_window

    schedule = compact().contract(repeated.f, registers=False)
    (checkpoint,) = schedule._storage_checkpoints
    unit = checkpoint.request.kernel
    entry = unit.default_entrypoint
    iid = schedule.lowering.insn_ids["second.S0"]
    damaged = unit.with_kernel(
        entry.copy(
            instructions=[
                insn.copy(expression=insn.expression + 1) if insn.id == iid else insn
                for insn in entry.instructions
            ]
        )
    )
    request = replace(checkpoint.request, kernel=damaged)
    record = checkpoint.input_record
    schedule._storage_checkpoints = (
        replace(
            checkpoint,
            request=request,
            result=lower_window(request),
            input_record=replace(
                record, key=record.identity(checkpoint.source, request)
            ),
        ),
    )
    output, source_input, caller = schedule.storage_facts(include_inputs=True)
    assert output.status is Status.DECIDED and source_input.status is Status.REFUTED
    support = Ledger([*schedule.facts(), output, source_input, caller]).support(output)
    assert support.effective is Status.REFUTED


def test_last_writer_selection_is_per_reduction_cell_and_uses_source_time():
    import islpy as isl

    from loopty import window

    reader = isl.Map("{[2,0] -> [c] : 0 <= c < 3}")
    writers = isl.Map("{[0,i] -> [i] : 0 <= i < 3; [1,1] -> [1]}")
    source = isl.Map("{[s,i] -> [s,i] : 0 <= s <= 2 and 0 <= i < 3}")
    selected = window.last_writers(reader, writers, source)
    assert selected.is_equal(
        isl.Map("{[2,0] -> [0,0]; [2,0] -> [1,1]; [2,0] -> [0,2]}")
    )
    # Flip two source stores to the same logical cell in the candidate order.
    # All three cells have distinct slots. The middle read now sees an old version.
    changed = isl.Map("{[0,i] -> [1,i]; [1,i] -> [0,i]; [2,i] -> [2,i]}")
    order = window.earlier(changed, source.domain())
    wrong = window.clobbers(
        reader,
        writers,
        isl.Map("{[i] -> [i]}"),
        order,
        selected=selected,
    )
    assert wrong.is_equal(isl.Map("{[2,0] -> [[1,1] -> [0,1]]}"))
