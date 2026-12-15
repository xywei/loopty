import numpy as np
import pytest
from benchmarks.fixtures.sparse_scan import (
    COUNT,
    SIGNAL,
    SOURCE,
    WEIGHT,
    blocked,
    evidence,
    run,
    scan,
)

from loopty import Rows, Schedule
from loopty.schedule import IllegalCast


def test_graph_evidence_and_recurrence():
    np.testing.assert_array_equal(run(compiled=True), [10, 2, 0, 10])
    access, update = evidence()
    assert access.decided_by == "type" and "x[source" in access.statement
    assert update.decided_by == "isl"
    with pytest.raises(IllegalCast, match="offsets"):
        Schedule(scan).simd(scan.i)


def test_bad_edge_fails_at_boundary():
    starts = np.array([0, 1, 3, 3, 4], dtype=np.int32)
    bad = SOURCE.copy()
    bad[0] = len(SIGNAL)
    out = np.full_like(SIGNAL, np.nan)
    with pytest.raises(ValueError, match=r"source\[0, 0\].*Fin"):
        blocked().compiled()(
            count=COUNT,
            source=Rows(bad, offsets=starts),
            weight=Rows(WEIGHT, offsets=starts),
            x=SIGNAL,
            y=out,
        )
    assert np.isnan(out).all()
