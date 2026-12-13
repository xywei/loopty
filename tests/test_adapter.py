"""The external adapter has both protocol checks and instruction-level checks."""

from dataclasses import replace

import numpy as np
import pytest
from examples.accelerator import adapter

from loopty import Arr, IllegalCast


@pytest.mark.parametrize("size", [0, 1, 7, 8, 9, 19, 42])
def test_reference_and_double_buffering(size):
    x = np.linspace(-2.5, 1.25, size)
    y = Arr.zeros(x.shape)
    adapter.square(Arr.from_numpy(x), y)
    program = adapter.lower(size)
    assert program.report.ok and program.report.exact
    if size > adapter.LANES:
        assert [op.opcode for op in program.code[:3]] == ["dma", "dma", "wait"]
    np.testing.assert_array_equal(adapter.execute(program, x), np.asarray(y))


def test_layout_is_separate_from_logic_and_slot_ownership():
    x = np.arange(23.0)
    a = adapter.lower(len(x))
    b = adapter.lower(len(x), layout=lambda i: i)
    assert a.code[0].writes != b.code[0].writes
    np.testing.assert_array_equal(adapter.execute(a, x), adapter.execute(b, x))
    with pytest.raises(ValueError, match="crosses"):
        adapter.lower(8, layout=lambda i: i + 8)
    with pytest.raises(ValueError, match="overlaps"):
        adapter.lower(8, layout=lambda i: i % 4)


def test_wrong_phase_fails_before_any_tiles_are_emitted(monkeypatch):
    monkeypatch.setattr(adapter, "full", lambda t: (t // 2 + 1) % 2)
    with pytest.raises(IllegalCast, match="phase"):
        adapter.lower(8)


def test_simulator_rejects_corrupted_instructions():
    p = adapter.lower(19)
    x = np.arange(19.0)
    dma, next_dma, wait, load, store, reuse, *_ = p.code

    def check(reason, *ops):
        with pytest.raises(ValueError, match=reason):
            adapter.execute(replace(p, code=ops), x)

    check("before release", dma, next_dma, reuse)
    check("completed wait", dma, load)
    check("pending copy", wait)
    check("only a tile", dma, replace(wait, reads=(0,)))
    check("integer element", replace(dma, reads=(False, *dma.reads[1:])))
    check("aligned burst", replace(dma, reads=dma.reads[::-1]))
    check("preserve", dma, wait, replace(load, reads=load.reads[::-1]))
    check("lane order", dma, wait, load, replace(store, reads=store.reads[::-1]))
    check("incomplete", *p.code[:-1])
    with pytest.raises(ValueError, match="FP64"):
        adapter.execute(p, x.astype(np.float32))
