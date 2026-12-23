"""Check sensor calibration with a target operation and optional array tracing."""

import numpy as np
import pytest
from benchmarks.fixtures.sensor_calibration import (
    calibrate,
    check,
    fused,
    readings,
    schedule,
    trace,
)
from lanky.ledger import Status

from loopty import Schedule
from loopty.backends.executor import emit_code


def test_sensor_calibration_including_short_final_group():
    data = readings()
    data["raw"] = np.arange(15.0).reshape(5, 3)
    out = check(data)
    np.testing.assert_array_equal(out[:, 1], (data["raw"][:, 1] * 2 - 8) / 1024)
    plan = schedule()
    match, contract = plan.facts()[:2]
    assert match.status is Status.DECIDED
    assert contract.status is Status.ASSUMED
    assert "fma(" in emit_code(plan)


def test_wrong_sensor_operands():
    k = calibrate
    with pytest.raises(ValueError, match="does not match"):
        Schedule(k).implement(k.result, using=fused, inputs=(k.raw, k.bias, k.gain))


def test_sensor_trace():
    pytest.importorskip("pytato.transform.lower_to_index_lambda")
    data = readings()
    np.testing.assert_array_equal(trace(data), check(data))
