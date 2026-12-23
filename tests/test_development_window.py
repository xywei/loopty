"""The optional adapter uses actual scheduled units and keeps source obligations."""

from copy import deepcopy

import pytest
from benchmarks.development_window import (
    UnsupportedWindow,
    compare_backend_window,
    describe_window,
)
from loopy.schedule import EnterLoop, LeaveLoop, RunInstruction

from loopty.verify.backend_evidence import InvalidStorageEvidence
from loopty.verify.execution_evidence import _linearized
from test_window import WINDOWS


@pytest.fixture(scope="module")
def window():
    return WINDOWS.fused.retarget("opencl").contract(
        WINDOWS.burgers.f, lambda j: j % 3, registers=False
    )


def observe(schedule):
    checkpoint = schedule._storage_checkpoints[-1]
    return describe_window(
        _linearized(schedule.kernel), checkpoint.result.evidence.storage_name
    )


def test_fresh_lowering_preserves_caller_obligations_and_accepts_rotated_layout(window):
    calls = []
    rotated = WINDOWS.fused.retarget("opencl").contract(
        WINDOWS.burgers.f, lambda j: (j + 1) % 3, registers=False
    )

    def lower(request):
        calls.append(request)
        return observe(rotated)

    receipt = compare_backend_window(window, lower)
    second = compare_backend_window(window, lower)
    cp = window._storage_checkpoints[-1]
    assert calls == [cp.request, cp.request]
    assert receipt == second
    assert receipt["prerequisites"] == cp.prerequisites
    assert receipt["source"] != receipt["candidate"]
    assert receipt["schedule"] == cp.snapshot_key


@pytest.mark.parametrize(
    "change, expected",
    [
        ("capacity", "allocation"),
        ("producer", "logical value"),
        ("missing", "count"),
        ("output", "output address"),
        ("arithmetic", "arithmetic"),
        ("dtype", "stored dtype"),
        ("arguments", "argument interface"),
        ("target", "target"),
        ("assumptions", "assumptions"),
    ],
)
def test_contradictory_observations_fail(window, change, expected):
    current = deepcopy(observe(window))
    if change == "capacity":
        current["capacity"] = "2"
    elif change == "producer":
        for read in current["producer"]["reads"]:
            read[1] = "[n] -> { [j] -> [j+1] : 0 <= j < n }"
    elif change == "missing":
        current["consumer"]["reads"].pop()
    elif change == "output":
        current["consumer"]["write"] = "[n] -> { [j] -> [j] : 2<=j<n }"
    elif change == "arithmetic":
        current["producer"]["arithmetic"][0] = "Sum"
    elif change == "dtype":
        current["stored_dtype"] = "<f4"
    elif change == "arguments":
        current["arguments"][-1][-1] = False
    elif change == "target":
        current["target"] = "c"
    elif change == "assumptions":
        current["assumptions"] = "[n]->{ : n<=12 }"
    with pytest.raises(InvalidStorageEvidence, match=expected):
        compare_backend_window(window, lambda request: current)


def test_observer_reads_final_order_and_snapshot(window):
    cp = window._storage_checkpoints[-1]
    unit = _linearized(window.kernel)
    entry = unit.default_entrypoint
    stream = list(entry.linearization)
    p, q = (i for i, v in enumerate(stream) if isinstance(v, RunInstruction))
    stream[p], stream[q] = stream[q], stream[p]
    with pytest.raises(UnsupportedWindow, match="producer before"):
        describe_window(
            unit.with_kernel(entry.copy(linearization=tuple(stream))),
            cp.result.evidence.storage_name,
        )
    stream = list(entry.linearization)
    stream[p + 1 : p + 1] = [LeaveLoop("j"), EnterLoop("j")]
    with pytest.raises(UnsupportedWindow, match="one outer loop"):
        describe_window(
            unit.with_kernel(entry.copy(linearization=tuple(stream))),
            cp.result.evidence.storage_name,
        )
    old = observe(window)
    with pytest.raises(UnsupportedWindow, match="OpenCL target"):
        compare_backend_window(window.retarget("c"), lambda request: old)
