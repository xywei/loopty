from dataclasses import replace

import islpy as isl
import pytest

from loopty.verify.backend_evidence import InvalidStorageEvidence
from loopty.verify.materialization import (
    Residence,
    check_residence,
    compare_sequential_window,
)
from test_window import WINDOWS


def test_actual_window_layouts_keep_the_same_logical_reads():
    fused = WINDOWS.fused
    first = fused.contract(WINDOWS.burgers.f, lambda j: j % 3, registers=False)
    other = fused.contract(WINDOWS.burgers.f, lambda j: (j + 1) % 3, registers=False)
    (expected,) = first._storage_checkpoints
    for result in (first, other):
        (candidate,) = result._storage_checkpoints
        compare_sequential_window(
            expected, candidate.result.kernel, candidate.result.evidence.storage_name
        )


def test_selected_residences_check_actual_slots_and_producer_versions():
    def mapping(text):
        return isl.Map("[n] -> { " + text + " }")

    def slot(offset, width):
        return mapping(f"[j] -> [s] : 2<=j<n and s=(j+{offset}) mod {width}")

    writes = mapping("[j] -> [s] : 0<=j<n and s=j mod 3")
    cells = mapping("[j] -> [x=j] : 0<=j<n")
    expected = tuple(mapping(f"[j] -> [x=j-{k}] : 2<=j<n") for k in (0, 2))
    good = Residence(
        cells,
        writes,
        mapping("[j] -> [j,0] : 0<=j<n"),
        mapping("[j] -> [j,1] : 2<=j<n"),
        (slot(0, 3), slot(-2, 3)),
        3,
    )
    check_residence(expected, good)
    for changed in (
        replace(good, capacity=2),
        replace(good, logical_write=mapping("[j] -> [j+1] : 0<=j<n")),
        replace(good, read_slots=(slot(0, 3),)),
        replace(good, read_slots=(slot(0, 3), slot(-1, 3))),
        replace(
            good,
            stored_slot=mapping("[j] -> [s] : 0<=j<n and s=j mod 2"),
            read_slots=(slot(0, 2), slot(-2, 2)),
            capacity=2,
        ),
        replace(good, read_time=mapping("[j] -> [j,-1] : 2<=j<n")),
    ):
        with pytest.raises(InvalidStorageEvidence):
            check_residence(expected, changed)


def test_last_write_for_a_producer_with_an_extra_modular_axis():
    def relation(text):
        return isl.Map("[n] -> { " + text + " }")

    domain = "0 <= cell < n and 0 <= lane < 3 and lane <= cell and (lane-cell) mod 3=0"
    write = "[cell,lane] -> "
    read = "[cell] -> "
    observation = Residence(
        relation(write + "[cell] : " + domain),
        relation(write + "[lane] : " + domain),
        relation(write + "[cell,0] : " + domain),
        relation(read + "[cell,1] : 2 <= cell < n"),
        (
            relation(
                read
                + "[lane] : 2 <= cell < n and 0 <= lane < 3 and (lane-cell-1) mod 3=0"
            ),
        ),
        3,
    )
    check_residence((relation(read + "[cell-2] : 2 <= cell < n"),), observation)


def test_observed_arithmetic_and_storage_types_are_bound_to_the_source():
    import loopy as lp
    import numpy as np

    checked = WINDOWS.fused.contract(
        WINDOWS.burgers.f, lambda j: j % 3, registers=False
    )
    (cp,) = checked._storage_checkpoints
    unit = cp.result.kernel
    entry = unit.default_entrypoint
    storage = cp.result.evidence.storage_name
    for index in (0, 1):
        instructions = list(entry.instructions)
        insn = instructions[index]
        instructions[index] = insn.copy(expression=insn.expression * 2)
        changed = unit.with_kernel(entry.copy(instructions=instructions))
        with pytest.raises(InvalidStorageEvidence, match="scalar operations"):
            compare_sequential_window(cp, changed, storage)
    temporary = entry.temporary_variables[storage]
    changed = unit.with_kernel(
        entry.copy(
            temporary_variables={
                storage: temporary.copy(dtype=lp.to_loopy_type(np.float32))
            }
        )
    )
    with pytest.raises(InvalidStorageEvidence, match="stored value type"):
        compare_sequential_window(cp, changed, storage)
