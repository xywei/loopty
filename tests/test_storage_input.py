"""Check the real Burgers input, including adversarially rebound records."""

from dataclasses import replace

import islpy as isl
import numpy as np
import pymbolic.primitives as p
import pytest
from lanky.ledger import Ledger, Status

from loopty.backends.backend import lower_window
from test_window import ROOT, WINDOWS, load


def windowed(origin=None):
    origin = WINDOWS.fused if origin is None else origin
    return origin.contract(WINDOWS.burgers.f, lambda j: j % 3, registers=False)


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_burgers_source_through_modulo_uses_real_phase_and_contract_facts(target):
    schedule = windowed(WINDOWS.fused.retarget(target))
    rewrite, source_input, caller = schedule.storage_facts(include_inputs=True)
    assert source_input.status is rewrite.status is Status.DECIDED
    assert source_input.provenance["trust_class"] == "decision-procedure"
    assert source_input.id in rewrite.rests_on
    assert caller.id in source_input.rests_on and caller.status is Status.ASSUMED
    assert source_input.provenance["target"] == target
    origin = source_input.term.checkpoint.input_schedule
    assert {fact.id for fact in origin.facts()} <= set(source_input.rests_on)
    assert any(key.startswith("trace-faithful:") for key in source_input.rests_on)
    ledger = Ledger(
        [*WINDOWS.burgers.facts(), *schedule.facts(), rewrite, source_input, caller]
    )
    assert ledger.support(rewrite).effective is Status.ASSUMED
    assert caller.id in ledger.support(rewrite).under
    assert source_input.id not in ledger.support(rewrite).under
    assert "object at 0x" not in ledger.to_json()


def test_opencl_input_can_be_checked_without_the_python_device_bindings(monkeypatch):
    from loopty.backends import lower

    monkeypatch.setattr(lower, "pyopencl_installed", lambda: False)
    schedule = windowed(WINDOWS.fused.retarget("opencl"))
    assert isinstance(schedule.kernel.target, lower.CheckedOpenCLTarget)
    assert schedule.storage_facts(include_inputs=True)[1].status is Status.DECIDED


def _insn(entry, name, **changes):
    return entry.copy(
        instructions=[
            insn.copy(**changes) if insn.id == name else insn
            for insn in entry.instructions
        ]
    )


def _mutate(entry, change):
    from loopty.verify.named import NAMEDISL, to_named_set, with_domains

    producer, reader = entry.instructions
    if change == "omitted-read":
        return _insn(
            entry, reader.id, expression=p.Subscript(p.Variable("f"), p.Variable("j"))
        )
    if change == "arithmetic":
        return _insn(entry, producer.id, expression=producer.expression * 2)
    if change == "float-rounding":
        literal, load = producer.expression.children[0].children
        rounded = p.Product((p.Product((np.float32(literal), load)), load))
        return _insn(entry, producer.id, expression=rounded)
    if change == "regroup":
        literal, load = producer.expression.children[0].children
        return _insn(
            entry, producer.id, expression=p.Product((literal, p.Product((load, load))))
        )
    if change == "producer-omitted":
        return entry.copy(instructions=[reader.copy(depends_on=frozenset())])
    if change == "guard":
        return _insn(entry, reader.id, predicates=frozenset())
    if change == "index":
        return _insn(
            entry, reader.id, assignee=p.Subscript(p.Variable("rhs"), p.Variable("j"))
        )
    if change == "axis":
        return _insn(entry, reader.id, within_inames=frozenset())
    if change == "loop":
        return with_domains(
            entry, [entry.domains[0], isl.BasicSet("[n] -> { [j] : 0 <= j <= n }")]
        )
    if change == "orphan":
        # A scalar domain no instruction uses: in place of the first domain
        # on loopy 2025.2, in front of every domain on loopy main.
        kept = list(entry.domains) if NAMEDISL else [entry.domains[1]]
        return with_domains(entry, [isl.BasicSet("[n] -> { [] : n >= 7 }"), *kept])
    if change == "assumption":
        return entry.copy(
            assumptions=to_named_set(isl.BasicSet("[n] -> { : n >= 4 }"))
        )
    if change == "float-width":
        return entry.copy(
            temporary_variables={
                "f": entry.temporary_variables["f"].copy(dtype=np.float32)
            }
        )
    if change == "stride":
        size, u, rhs = entry.args
        return entry.copy(args=[size, u.copy(dim_tags="stride:2"), rhs])
    if change == "shape":
        size, u, rhs = entry.args
        return entry.copy(args=[size, u, rhs.copy(shape=(p.Variable("n") + 1,))])
    if change == "target-options":
        return entry.copy(options=entry.options.copy(build_options=["-ffast-math"]))
    if change == "index-overflow":
        wide = p.Sum((p.Sum((p.Variable("j"), 2**31 - 1)), -(2**31 - 1)))
        return _insn(entry, producer.id, assignee=p.Subscript(p.Variable("f"), wide))
    raise AssertionError(change)


@pytest.mark.parametrize(
    "change",
    [
        "omitted-read",
        "arithmetic",
        "float-rounding",
        "regroup",
        "producer-omitted",
        "guard",
        "index",
        "axis",
        "loop",
        "orphan",
        "assumption",
        "float-width",
        "stride",
        "shape",
        "target-options",
        "index-overflow",
    ],
)
def test_changed_actual_input_with_rebound_identity_fails_correspondence(change):
    schedule = windowed()
    (checkpoint,) = schedule._storage_checkpoints
    kernel = checkpoint.request.kernel
    bad = kernel.with_kernel(_mutate(kernel.default_entrypoint, change))
    request = replace(checkpoint.request, kernel=bad)
    record = checkpoint.input_record
    record = replace(record, key=record.identity(checkpoint.source, request))
    schedule._storage_checkpoints = (
        replace(checkpoint, request=request, input_record=record),
    )
    _, source_input, _ = schedule.storage_facts(include_inputs=True)
    assert source_input.status is Status.REFUTED, source_input.provenance
    assert "belongs to a different" not in source_input.provenance["reason"]


@pytest.mark.parametrize("damage", ["displacement", "value", "guard"])
def test_composed_storage_checks_the_actual_substitution_rule_and_consumer(damage):
    from loopty.verify.backend_evidence import InvalidStorageEvidence
    from test_window import fused_through_g, through_g

    logical = fused_through_g().substitute(through_g.g)
    kernel = logical._kernel
    entry = kernel.default_entrypoint
    if damage == "guard":
        # Remove both pieces that guard k - 3 in the actual instruction.
        entry = _insn(entry, "lagged_S0", predicates=frozenset())
    else:
        rule, = entry.substitutions.values()
        (arg,) = rule.arguments
        displacement = int(damage == "displacement")
        load = p.Subscript(p.Variable("f"), p.Variable(arg) + displacement)
        value = p.Sum((load, np.float64(2.0 if damage == "value" else 1.0)))
        entry = entry.copy(substitutions={rule.name: rule.copy(expression=value)})
    logical._kernel = kernel.with_kernel(entry)
    with pytest.raises(InvalidStorageEvidence, match="access|guard|value"):
        logical.contract(through_g.f)



def test_locally_matching_corrupted_input_and_output_refute_the_full_chain():
    schedule = windowed()
    (checkpoint,) = schedule._storage_checkpoints
    kernel = checkpoint.request.kernel
    bad = kernel.with_kernel(_mutate(kernel.default_entrypoint, "omitted-read"))
    request = replace(checkpoint.request, kernel=bad)
    record = checkpoint.input_record
    record = replace(record, key=record.identity(checkpoint.source, request))
    # Re-apply the modulo rewrite to the bad input. Every input/output subscript
    # now agrees locally; only independent comparison to the source detects it.
    schedule._storage_checkpoints = (
        replace(
            checkpoint,
            request=request,
            input_record=record,
            result=lower_window(request),
        ),
    )
    rewrite, source_input, caller = schedule.storage_facts(include_inputs=True)
    assert rewrite.status is Status.DECIDED
    assert source_input.status is Status.REFUTED
    assert (
        Ledger([*schedule.facts(), rewrite, source_input, caller])
        .support(rewrite)
        .effective
        is Status.REFUTED
    )


def test_rebound_selected_producer_and_source_window_are_checked():
    schedule = windowed()
    (checkpoint,) = schedule._storage_checkpoints
    request = replace(checkpoint.request, producers=("divergence_S0",))
    record = checkpoint.input_record
    record = replace(record, key=record.identity(checkpoint.source, request))
    schedule._storage_checkpoints = (
        replace(checkpoint, request=request, input_record=record),
    )
    _, bad, _ = schedule.storage_facts(include_inputs=True)
    assert bad.status is Status.REFUTED
    assert "selected producer" in bad.provenance["reason"]
    # The original no-clobber fact is about the requested three-slot placement.
    other = replace(checkpoint.request, extents=(2,))
    schedule._storage_checkpoints = (replace(checkpoint, request=other),)
    assert schedule.storage_facts()[0].status is Status.REFUTED


def test_real_assumption_changes_the_bound_input_and_stays_a_prerequisite():
    plain = windowed().storage_facts(include_inputs=True)[1]
    schedule = windowed(WINDOWS.fused.assume(WINDOWS.burgers.n >= 8))
    rewrite, source_input, caller = schedule.storage_facts(include_inputs=True)
    (assumption,) = (fact for fact in schedule.facts() if fact.kind == "assumption")
    assert source_input.status is Status.DECIDED
    assert source_input.id != plain.id and assumption.id in source_input.rests_on
    assert (
        assumption.id
        in Ledger([*schedule.facts(), rewrite, source_input, caller])
        .support(rewrite)
        .under
    )
    (checkpoint,) = schedule._storage_checkpoints
    record = replace(checkpoint.input_record, assumptions=(), prerequisites=())
    record = replace(record, key=record.identity(checkpoint.source, checkpoint.request))
    schedule._storage_checkpoints = (replace(checkpoint, input_record=record),)
    assert schedule.storage_facts(include_inputs=True)[1].status is Status.REFUTED


def test_unknown_version_unsupported_source_and_subsequent_cast_are_visible():
    schedule = windowed()
    changed = schedule.split(WINDOWS.burgers.flux.j, 4)
    assert changed.storage_facts(include_inputs=True)[1].provenance["stale"]
    (checkpoint,) = schedule._storage_checkpoints
    for record in (
        replace(checkpoint.input_record, schema=9),
        replace(checkpoint.input_record, versions=("old",)),
    ):
        schedule._storage_checkpoints = (replace(checkpoint, input_record=record),)
        fact = schedule.storage_facts(include_inputs=True)[1]
        assert (
            fact.status is Status.ASSUMED
            and "schema or tool versions" in fact.provenance["declined"]
        )
    stages = load(ROOT / "examples" / "l2p.py").contracted.storage_facts(
        include_inputs=True
    )
    current = [fact for fact in stages if fact.kind == "storage-input"][-1]
    assert current.status is Status.ASSUMED and current.provenance["declined"]


@pytest.mark.parametrize("supported", [False, True])
def test_changed_traced_arithmetic_is_read_from_the_source(supported):
    schedule = windowed()
    (checkpoint,) = schedule._storage_checkpoints
    source = checkpoint.source
    zeros, producer, reader = source.stmts
    # Change the actual traced source and rebind both originating and resulting
    # schedules. Fingerprints alone cannot tell which operand was computed.
    expr = producer.expr + 1 if supported else p.Power(producer.expr, 2)
    changed = replace(source, stmts=(zeros, replace(producer, expr=expr), reader))
    origin = checkpoint.input_schedule._clone()
    origin._term = changed
    schedule._term = changed
    record = checkpoint.input_record
    record = replace(record, key=record.identity(changed, checkpoint.request))
    schedule._storage_checkpoints = (
        replace(
            checkpoint,
            source=changed,
            input_schedule=origin,
            input_record=record,
        ),
    )
    fact = schedule.storage_facts(include_inputs=True)[1]
    assert fact.status is (Status.REFUTED if supported else Status.ASSUMED)
    diagnostic = "reason" if supported else "declined"
    assert "value" in fact.provenance[diagnostic]


def test_input_checker_error_is_visible(monkeypatch):
    from loopty.verify.storage_input import InputEvidence

    schedule = windowed()

    def fail(*args):
        raise TimeoutError("test checker budget")

    monkeypatch.setattr(InputEvidence, "verify", fail)
    fact = schedule.storage_facts(include_inputs=True)[1]
    assert fact.status is Status.ASSUMED and "TimeoutError" in str(
        fact.provenance["raised"]
    )
