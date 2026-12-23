"""Reads of a repeatedly assigned temporary select their last original value."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from lanky.ledger import Ledger, Status
from lanky.prelude import Int, Real

from loopty import Arr, Fin, Schedule, kernel, program
from loopty.backends.executor import LoopyExecutor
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
    from loopty.backends.backend import lower_window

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

    from loopty.verify import window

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


@kernel
def add_value(u: Arr[Fin[n], Real], f: Arr[Fin[n], Real]):  # noqa: F821
    for j in u.dom:
        f[j] += u[j]


@program
def initialize_and_add(u, y):
    f = Arr.zeros_like(u)
    add_value(u, f)
    consume(f, y)


def initialized(target="c"):
    p = initialize_and_add
    return (
        Schedule(p, target=target)
        .fuse(p.add_value.j, p.consume.i)
        .contract(
            p.f,
            registers=False,
        )
    )


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_initialized_add_observes_positive_zero_and_reuses_one_slot(target):
    if target == "opencl":
        pytest.importorskip("pyopencl")
    schedule = initialized().retarget(target)
    assert schedule.windows["f"].extents == (1,)
    window, inputs, caller = schedule.storage_facts(include_inputs=True)
    assert window.status is inputs.status is Status.DECIDED
    assert caller.status is Status.ASSUMED and inputs.id in window.rests_on
    # A second visit to the slot must see +0.0 again, even after a negative
    # or very large value. Assignment of just the operand would leave -0.0.
    u = np.array([9.0, -0.0, 1e240, -1e240, -0.0, 17.0, 0.0])
    for n in (1, 2, len(u)):
        result = LoopyExecutor(target=target).run(
            schedule,
            Arr.from_numpy(u[:n].copy()),
            Arr.zeros(n),
        )
        np.testing.assert_array_equal(
            result["y"].view(np.uint64),
            (np.zeros(n) + u[:n]).view(np.uint64),
        )


@pytest.mark.parametrize("damage", ["zero", "update", "remove"])
def test_a_changed_zero_or_add_cannot_keep_the_source_witness(damage):
    from loopty.backends.backend import lower_window

    schedule = initialized()
    (cp,) = schedule._storage_checkpoints
    original = cp.request
    unit = original.kernel
    entry = unit.default_entrypoint
    zero_id = schedule.lowering.insn_ids["f.zeros"]
    add_id = schedule.lowering.insn_ids["add_value.S0"]
    if damage == "remove":
        request = replace(original, removed=(zero_id,))
    else:
        target = zero_id if damage == "zero" else add_id
        insn = entry.id_to_insn[target]
        changed = 1 if damage == "zero" else insn.expression.children[1]
        actual = entry.copy(
            instructions=[
                i.copy(expression=changed) if i.id == target else i
                for i in entry.instructions
            ]
        )
        request = replace(original, kernel=unit.with_kernel(actual))
    record = cp.input_record
    schedule._storage_checkpoints = (
        replace(
            cp,
            request=request,
            result=lower_window(request),
            input_record=replace(record, key=record.identity(cp.source, request)),
        ),
    )
    rewrite, source_input, caller = schedule.storage_facts(include_inputs=True)
    assert source_input.status is Status.REFUTED, source_input.provenance
    ledger = Ledger([*schedule.facts(), rewrite, source_input, caller])
    assert ledger.support(rewrite).effective is Status.REFUTED


@kernel
def add_int(u: Arr[Fin[n], Int], f: Arr[Fin[n], Int]):  # noqa: F821
    for j in u.dom:
        f[j] += u[j]


@kernel
def read_int(f: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):  # noqa: F821
    for i in y.dom:
        y[i] = f[i]


@program
def integer_updates(u, y):
    f = Arr.zeros_like(u)
    add_int(u, f)
    read_int(f, y)


def test_atomic_and_other_numeric_updates_need_the_full_array():
    p = initialize_and_add
    whole = Schedule(p).fuse(p.add_value.j, p.consume.i)
    with pytest.raises(ValueError, match="atomic updates require a full array"):
        whole.atomic(p.f).contract(p.f)
    with pytest.raises(ValueError, match="atomic updates require a full array"):
        initialized().atomic(p.f)
    with pytest.raises(ValueError, match="dense pointwise FP64 addition"):
        Schedule(integer_updates).contract(integer_updates.f)


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_streaming_update_preserves_the_original_addition_and_neighbors(target):
    from test_window import added, burgers_inputs

    if target == "opencl":
        pytest.importorskip("pyopencl")
    fused = Schedule(added, target=target).fuse(
        added.added_flux.j,
        added.divergence.i,
        shift=1,
    )
    for registers in (False, None):
        result = fused.contract(added.f, registers=registers)
        for n in (1, 2, 5, 11):
            expected = LoopyExecutor(target=target).run(fused, **burgers_inputs(n))
            computed = LoopyExecutor(target=target).run(result, **burgers_inputs(n))
            np.testing.assert_array_equal(computed["rhs"], expected["rhs"])
    with pytest.raises(IllegalCast) as error:
        fused.contract(added.f, lambda j: j % 2, registers=False)
    (reader, _), (selected, _), (overwrote, _), _ = error.value.witness
    assert (reader, selected) == ("divergence.S0", "added_flux.S0")
    assert overwrote in {"f.zeros", "added_flux.S0"}
    with pytest.raises(IllegalCast):
        result.tag(added.added_flux.j, "g.0")
