"""Typed subprocess calls, borrowed inputs and managed intermediate lifetimes."""

import io

import numpy as np
import pytest
from benchmarks.fixtures import color_planes, resident_steps

from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.workers import (
    Worker,
    _array,
    _descriptor,
    _layouts,
    _unpack,
    resident,
    ssh,
)


@pytest.mark.parametrize("dtype", [">i4", "<u8", ">f4", ">c16", "?", ">f2"])
def test_dense_wire_for_strided_inputs(dtype):
    x = np.arange(12).reshape(3, 4).astype(dtype)[::-1, ::2]
    got = _unpack(io.BytesIO(_array(x)), _descriptor(x))
    assert got.flags.c_contiguous and got.flags.writeable and got.dtype.isnative
    np.testing.assert_array_equal(got, x)


def test_refuse_bad_shapes_before_reading_payloads():
    for desc in [
        ["f8", [-1]],
        ["f8", [1] * 9],
        ["i2", [0]],
        ["u8", [False]],
        ["f8", [1001, 1000]],
        ["O", [1]],
        ["<f8", [1]],
        [[], [2]],
        ["u4"],
    ]:
        with pytest.raises(ConnectionError, match="descriptor"):
            _layouts([desc])
    with pytest.raises(ConnectionError, match="capacity"):
        _layouts([["c16", [500001]], ["f8", [500000]]])
    with pytest.raises(ConnectionError, match="count"):
        _layouts([["f4", [1]]] * 17)
    with pytest.raises(ConnectionError, match="truncated"):
        _unpack(io.BytesIO(b"short"), ["c16", [1]])
    for x in [np.empty(1, object), np.empty(1, [("x", float)]), np.empty((3, 0))]:
        with pytest.raises(ValueError):
            _descriptor(x)
    assert ssh("lab")[-1] == "lab"


@pytest.fixture
def program(tmp_path):
    script = tmp_path / "fixture.py"
    script.write_text(
        """from loopty.stdlib.workers import serve
import numpy as np

def change(a, b):
    a[...] = 7
    return a, b

serve(__file__, {
    "change": change,
    "plus": lambda a: a + 1,
    "swap": lambda a, b: (b, a),
    "single": lambda a: (a,),
    "bad": lambda a: (a, np.empty(1, object)),
})
"""
    )
    return Worker(script)


def test_typed_transport_and_independence(program):
    x = np.arange(12).reshape(3, 4).astype(">i2")[:, ::-1]
    y = np.array(3 + 4j, dtype=">c16")
    with program.connect() as w:
        a = w.put(x)
        assert a.count == 12 and a.dtype == np.int16 and a.shape == (3, 4)
        b, c = w.invoke("change", a, a, keep=True)
        d, e = w.invoke("swap", b, y, keep=True)
        assert w.sent_bytes == x.nbytes + y.nbytes and w.received_bytes == 0
        for ref, want in [(a, x), (b, x * 0 + 7), (c, x), (d, y), (e, x * 0 + 7)]:
            np.testing.assert_array_equal(w.get(ref), want)
        assert d.shape == () and d.dtype == np.complex128
        with pytest.raises(ValueError, match="FP64"):
            w.apply("plus", a)
        (only,) = w.invoke("single", a)
        np.testing.assert_array_equal(only, x)
        w.release(b)
        with pytest.raises(ValueError, match="released"):
            w.invoke("plus", b)
        np.testing.assert_array_equal(w.get(e), 7)
        with pytest.raises(ValueError, match="inputs"):
            w.invoke("plus")
        with pytest.raises(ValueError, match="capacity"):
            w.invoke("swap", np.zeros(500001), np.zeros(500000))
        w.ping()
        with pytest.raises(RuntimeError, match="operation failed"):
            w.invoke("bad", a, keep=True)
        with pytest.raises(ConnectionError):
            w.get(a)


def test_mixed_inputs_and_multiple_results():
    x = np.arange(2 * 3 * 5 * 3, dtype=np.uint8).reshape(2, 3, 5, 3)
    weights = np.array([0.25, 0.5, 0.25])
    with Worker(color_planes.__file__).connect() as w:
        ref = w.put(weights)
        brightness, balance = w.invoke("process", x, ref)
        np.testing.assert_array_equal(brightness, x @ weights)
        np.testing.assert_array_equal(balance, -2)


def test_reclaim_temporary_values_and_borrow_input(program):
    graph = ExecutionPlan(
        (
            Event("first", "worker", reads=("x",), writes=("tmp",)),
            Event("second", "worker", reads=("tmp",), writes=("x",)),
            Event("third", "worker", reads=("x",), writes=("x",)),
        )
    )
    names = dict.fromkeys(("first", "second", "third"), "plus")
    with program.connect() as w:
        # Three arrays fit. Retaining all four would exceed the slot budget.
        x = np.arange(300_000, dtype=np.int32)
        a = w.put(x)
        execute = graph.lower(resident(w, names, outputs=("x",)))
        b = execute(x=a)["x"]
        assert w.sent_bytes == x.nbytes and w.received_bytes == 0
        np.testing.assert_array_equal(w.get(a), x)
        np.testing.assert_array_equal(w.get(b), x + 3)
        w.release(b)
        with pytest.raises(ValueError, match="released"):
            execute(x=b)
        with pytest.raises(ValueError, match="inputs"):
            execute(y=a)
        with pytest.raises(ValueError, match="writer"):
            graph.lower(resident(w, names, outputs=("other",)))
        with pytest.raises(ValueError, match="operation"):
            graph.lower(resident(w, {}, outputs=("x",)))
        with pytest.raises(ValueError, match="one worker"):
            graph.then(ExecutionPlan((Event("x", "other"),))).lower(
                resident(w, dict(names, x="plus"), outputs=("x",))
            )


def test_bad_wiring_releases_temporaries(program):
    graph = ExecutionPlan((Event("first", "a", reads=("x",), writes=("y", "z")),))
    with program.connect() as w:
        a = w.put(np.ones(400000))
        execute = graph.lower(resident(w, {"first": "plus"}, outputs=("y",)))
        with pytest.raises(ValueError, match="result count"):
            execute(x=a)
        w.put(np.zeros(600000))
        np.testing.assert_array_equal(w.get(a), 1)


def test_heat_sequence():
    source = np.zeros((7, 9))
    source[3, 4] = 1
    with Worker(resident_steps.__file__).connect() as w:
        plate = resident_steps.evolve(w, np.zeros_like(source), source, 5)
        assert plate[3, 4] == 1.32763671875
        assert (w.sent_bytes, w.received_bytes) == (1008, 504)
