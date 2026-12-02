from dataclasses import replace

import islpy as isl
import pytest

from loopty.backend_evidence import InvalidStorageEvidence
from loopty.materialization import Residence, check_residence, compare_sequential_window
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
