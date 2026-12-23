"""Change executable Loopy objects and rebind their digests before rechecking."""

from dataclasses import replace

import islpy as isl
import loopy as lp
import pytest
from lanky.ledger import Ledger, Status
from loopy.kernel.instruction import HappensAfter
from loopy.schedule import CallKernel, EnterLoop, RunInstruction

from loopty.verify.execution_evidence import SequentialScheduleCheck
from loopty.verify.storage_evidence import StorageOracle
from test_window import WINDOWS


@pytest.fixture(scope="module")
def c_check():
    windowed = WINDOWS.fused.contract(WINDOWS.burgers.f, registers=False)
    return SequentialScheduleCheck.capture(windowed)


def check_candidate(check, unit, reason):
    changed = replace(check, linearized=unit)
    result = StorageOracle().establish(changed.fact())
    assert result.status is Status.REFUTED, result.provenance
    assert reason in result.provenance["reason"]


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_schedule_reads_the_bound_actual_program_and_keeps_prerequisites(target):
    fused = WINDOWS.fused.retarget(target)
    windowed = fused.contract(WINDOWS.burgers.f, registers=False)
    (result,) = windowed.scheduled_facts()
    assert result.status is Status.DECIDED, result.provenance
    p = result.provenance
    assert (p["target"], p["iname"], p["endpoints"]) == (
        target,
        "j",
        ["flux_S0", "divergence_S0"],
    )
    assert p["trust_class"] == "decision-procedure"
    assert p["schedule_key"] and p["input_key"] and p["versions"]
    phase, source, caller = windowed.storage_facts(include_inputs=True)
    assert result.rests_on == (phase.id,)
    assert source.id in phase.rests_on and caller.id in source.rests_on
    ledger = Ledger(
        [*WINDOWS.burgers.facts(), *windowed.facts(), phase, source, caller, result]
    )
    assert ledger.support(result).effective is Status.ASSUMED
    assert caller.id in ledger.support(result).under
    assert result.id == windowed.example().scheduled_facts()[0].id


@pytest.mark.parametrize(
    "mutation",
    ["reversed", "missing", "extra", "wrong-id", "wrong-loop", "wrong-launch"],
)
def test_complete_actual_linearization(c_check, mutation):
    unit = c_check.linearized
    entry = unit.default_entrypoint
    items = list(entry.linearization)
    if mutation == "reversed":
        items[2], items[3] = items[3], items[2]
    elif mutation == "missing":
        items.pop(3)
    elif mutation == "extra":
        items.insert(2, items[2])
    elif mutation == "wrong-id":
        items[3] = RunInstruction("other_reader")
    elif mutation == "wrong-loop":
        items[1] = EnterLoop("other_loop")
    else:
        items[0] = CallKernel("other_launch")
    check_candidate(
        c_check,
        unit.with_kernel(entry.copy(linearization=items)),
        "actual launch, loop nest or instruction sequence",
    )


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("missing", "omits the required source endpoint"),
        ("reversed", "omits the required source endpoint"),
        ("extra", "unexpected or reversed backend endpoint"),
        ("wrong-variable", "unverified backend instance or variable binding"),
        ("instance-relation", "unverified backend instance or variable binding"),
    ],
)
def test_actual_source_endpoint_is_required_in_addition_to_the_order(
    c_check, mutation, reason
):
    unit = c_check.linearized
    entry = unit.default_entrypoint
    producer, reader = entry.instructions
    edge = reader.happens_after[producer.id]
    if mutation in {"missing", "reversed"}:
        reader = reader.copy(happens_after={})
    if mutation in {"reversed", "extra"}:
        producer = producer.copy(happens_after={reader.id: edge})
    if mutation == "wrong-variable":
        reader = reader.copy(happens_after={producer.id: HappensAfter("rhs", None)})
    if mutation == "instance-relation":
        rel = isl.Map("{ [j] -> [k] : k = j + 1 }")
        reader = reader.copy(happens_after={producer.id: HappensAfter(None, rel)})
    check_candidate(
        c_check, unit.with_kernel(entry.copy(instructions=[producer, reader])), reason
    )


@pytest.mark.parametrize(
    "mutation", ["wrong-guard", "wrong-value", "wrong-owner", "wrong-tag", "wrong-abi"]
)
def test_real_guards_values_storage_ownership_and_abi_are_bound(c_check, mutation):
    unit = c_check.linearized
    entry = unit.default_entrypoint
    producer, reader = entry.instructions
    reason = "scheduled instructions, domains, guards, ownership, tags or ABI"
    if mutation == "wrong-guard":
        assert reader.predicates
        entry = entry.copy(instructions=[producer, reader.copy(predicates=frozenset())])
    elif mutation == "wrong-value":
        entry = entry.copy(
            instructions=[producer, reader.copy(expression=reader.expression + 1)]
        )
    elif mutation == "wrong-owner":
        temps = dict(entry.temporary_variables)
        temps["f_window"] = temps["f_window"].copy(address_space=lp.AddressSpace.LOCAL)
        entry = entry.copy(temporary_variables=temps)
    elif mutation == "wrong-tag":
        unit = lp.tag_inames(unit, {"j": "l.0"})
        entry = unit.default_entrypoint
    else:
        fn = unit.callables_table[entry.name]
        changed = fn.copy(
            arg_id_to_dtype=fn.arg_id_to_dtype.set(0, fn.arg_id_to_dtype[1])
        )
        unit = unit.copy(callables_table=unit.callables_table.set(entry.name, changed))
        reason = "scheduled callable argument dtypes or descriptors differ"
    check_candidate(c_check, unit.with_kernel(entry), reason)


def test_unsupported_kernels_and_register_storage_keep_the_boundary_visible():
    (bare,) = WINDOWS.fused.scheduled_facts()
    assert bare.status is Status.ASSUMED
    assert "retained source-to-storage checkpoint" in bare.provenance["declined"]
    register_window = WINDOWS.fused.contract(WINDOWS.burgers.f, registers=True)
    (fact,) = register_window.scheduled_facts()
    assert fact.status is Status.ASSUMED
    assert "register-shift" in fact.provenance["declined"]


def test_changed_schedule_and_unrecognized_storage_versions_decline(
    monkeypatch, c_check
):
    changed = c_check.schedule.split(WINDOWS.burgers.flux.j, 4)
    assert changed.scheduled_facts()[0].status is Status.ASSUMED
    checkpoint = c_check.checkpoint
    evidence = replace(checkpoint.result.evidence, versions=("unknown",))
    replaced = replace(checkpoint, result=replace(checkpoint.result, evidence=evidence))
    monkeypatch.setattr(c_check.schedule, "_storage_checkpoints", (replaced,))
    check = replace(c_check, checkpoint=replaced)
    result = StorageOracle().establish(check.fact())
    assert result.status is Status.ASSUMED
    assert "different tool versions" in result.provenance["declined"]


def test_executable_code_cannot_change_after_capture(monkeypatch, c_check):
    unit = c_check.schedule._code
    entry = unit.default_entrypoint
    producer, reader = entry.instructions
    changed = entry.copy(
        instructions=[producer, reader.copy(expression=reader.expression + 1)]
    )
    monkeypatch.setattr(c_check.schedule, "_code", unit.with_kernel(changed))
    result = StorageOracle().establish(c_check.fact())
    assert result.status is Status.ASSUMED
    assert result.provenance["stale"]


def test_backend_verification_error_reaches_the_ledger(monkeypatch, c_check):
    def raises(unit):
        raise RuntimeError("planted scheduling failure")

    monkeypatch.setattr("loopty.verify.execution_evidence._linearized", raises)
    (result,) = c_check.schedule.scheduled_facts()
    assert result.status is Status.ASSUMED
    assert "planted scheduling failure" in str(result.provenance["raised"])


def test_omitted_ledger_requirement_and_misbound_checkpoint_refute(c_check):
    oracle = StorageOracle()
    fact = c_check.fact()
    changed = replace(fact, rests_on=())
    assert "claim or inputs differ" in oracle.establish(changed).provenance["reason"]
    changed = replace(
        c_check, checkpoint=replace(c_check.checkpoint, identifier="other")
    )
    result = oracle.establish(changed.fact())
    assert result.status is Status.REFUTED
    assert "differs from the retained phase" in result.provenance["reason"]


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_precise_window_edges_join_actual_guarded_logical_accesses(target):
    window = WINDOWS.fused.retarget(target).contract(WINDOWS.burgers.f, registers=False)
    check = SequentialScheduleCheck.capture(window, precise=True)
    unit = check.linearized
    producer, reader = unit.default_entrypoint.instructions
    edge = reader.happens_after[producer.id]
    assert edge.variable_name == "f_window"
    expected = isl.Map("[n] -> { [j] -> [t] : 2 <= t < n and (j=t or j=t-2) }")
    assert edge.instances_rel.is_equal(expected)
    result = StorageOracle().establish(check.fact())
    assert result.status is Status.DECIDED
    for relation in [
        edge.instances_rel.subtract(isl.Map("{ [j] -> [t] : j=t }")),
        edge.instances_rel.reverse()
        .set_dim_name(isl.dim_type.in_, 0, "j")
        .set_dim_name(isl.dim_type.out, 0, "j'"),
        edge.instances_rel.set_dim_name(isl.dim_type.in_, 0, "other"),
    ]:
        wrong = reader.copy(
            happens_after={producer.id: HappensAfter(edge.variable_name, relation)}
        )
        check_candidate(
            check,
            unit.with_kernel(
                unit.default_entrypoint.copy(instructions=[producer, wrong])
            ),
            "differs from the guarded source pairs",
        )
