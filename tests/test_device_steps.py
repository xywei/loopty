"""Target components and their composition in Steps 19, 20 and 21."""

from concurrent.futures import Future

import numpy as np
import pytest
from benchmarks.fixtures import detector_tile, image_stream, warp_match

from loopty.stdlib.fragments import fragment
from loopty.stdlib.physical import Banks, PitchedRows
from loopty.stdlib.staging import Rotation


def test_scratch_layout_and_bank_mapping():
    layout = PitchedRows(4, 1)
    assert [layout.flat(i) for i in range(8)] == [0, 1, 2, 3, 5, 6, 7, 8]
    assert layout(1, 2) == layout.flat(6)
    banks = Banks(4, 4)
    # Same-word reads broadcast. A three-byte value can straddle words.
    assert banks.reads([0, 1, 1, 8], element_bytes=2) == (2, 0, 0, 0)
    assert banks.reads([1], element_bytes=3) == (1, 1, 0, 0)
    assert banks.reads([1, 3], element_bytes=8) == (0, 0, 2, 2)
    swizzled = Banks(4, 4, bank_of=lambda w: (w ^ (w >> 2)) % 4)
    assert swizzled.reads([0, 4, 8, 12], element_bytes=4) == (1, 1, 1, 1)
    assert detector_tile.peak(PitchedRows(32, 2)) == 2


def test_malformed_hardware_descriptions():
    with pytest.raises(ValueError, match="bank"):
        Banks(True, 4)
    with pytest.raises(ValueError, match="width"):
        PitchedRows(0)
    with pytest.raises(ValueError, match="padding"):
        PitchedRows(4, -1)
    with pytest.raises(ValueError, match="invalid bank"):
        Banks(4, 4, bank_of=lambda w: 4).reads([2], element_bytes=4)
    with pytest.raises(ValueError, match="offset"):
        Banks(32, 4).reads([-1], element_bytes=4)


@pytest.mark.parametrize("stages,slots", [(1, 1), (2, 2), (3, 5)])
@pytest.mark.parametrize("panels", [0, 1, 11])
def test_rotation_matches_checked_order(stages, slots, panels):
    ring = Rotation(stages, slots)
    actions = []
    active = {}

    def issue(panel, slot):
        assert slot not in active
        active[slot] = panel
        actions.append(f"ring/copy/{panel}")
        future = Future()
        future.set_result(None)
        return future

    def consume(panel, slot):
        actions.extend([f"ring/wait/{panel}", f"ring/read/{panel}"])
        assert active.pop(slot) == panel

    ring.run(panels, issue=issue, consume=consume)
    plan = ring.plan(panels)
    plan.check().require()
    assert actions == [e.name for e in plan.events]
    assert not active


@pytest.mark.parametrize("fail", ["issue", "copy", "consume"])
def test_drain_after_failure_preserves_first_error(fail):
    drained = []

    class Request(Future):
        def exception(self):
            drained.append(self.panel)
            return super().exception()

    def issue(panel, slot):
        if fail == "issue" and panel == 2:
            raise RuntimeError(fail)
        f = Request()
        f.panel = panel
        if panel == 1:
            f.cancel()
        elif fail == "copy" or panel == 2:
            f.set_exception(RuntimeError(fail if not panel else "secondary"))
        else:
            f.set_result(None)
        return f

    def consume(panel, slot):
        raise RuntimeError("consume")

    with pytest.raises(RuntimeError, match=fail):
        Rotation(3, 3).run(9, issue=issue, consume=consume)
    assert drained == {"issue": [0, 1], "copy": [0, 1, 2], "consume": [1, 2]}[fail]


def test_stream_one_short_panel():
    raw = np.arange(3.0).reshape(1, 3)
    bias = np.ones(3)
    np.testing.assert_array_equal(image_stream.stream(raw, bias, stages=3), raw - bias)


def test_register_codegen_respects_ownership_and_chunk_count():
    one = warp_match.source(8, 1)
    two = warp_match.source(8, 2)
    assert "#define ROUNDS 2" in one and "__syncthreads" not in one
    assert "#define ROUNDS 1" in two and "__syncthreads" in two
    assert "mma.sync.aligned.m8n8k4" in two
    assert "src0[0]" in two and "src1[0]" in two
    with pytest.raises(ValueError, match="complete chunks"):
        warp_match.source(8, 4)
    with pytest.raises(ValueError, match="multiple of 8"):
        warp_match.source(10)


@pytest.mark.parametrize("lanes,grid", [(16, (1, 1)), (32, (1, 2))])
def test_instruction_grid_must_match(lanes, grid):
    warp, _, _ = warp_match.layout()
    operand = fragment(
        (lanes, 1), lanes=lanes, slots=1, at=lambda lane, slot: (lane, slot)
    ).repeat(grid, axes=(0, 1))
    with pytest.raises(ValueError, match="lanes and grid"):
        warp.emit_registers((operand, lambda i, j: "0."), update=warp_match.mma)
