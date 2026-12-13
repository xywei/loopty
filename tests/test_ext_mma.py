"""The one-warp PTX boundary can be inspected without a GPU or CUDA toolkit."""

import loopy as lp
import pymbolic as p
import pytest
from benchmarks.kernels.mma import source, tile


@pytest.mark.parametrize("sm", [75, 8.0, True, "80"])
def test_architecture(sm):
    with pytest.raises(ValueError, match="SM 80"):
        source(sm)


def test_one_full_warp():
    text = source()
    assert "__CUDA_ARCH__ < 800" in text
    assert "__launch_bounds__(32)" in text
    assert text.count("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64") == 1
    # A conditional branch around the collective could leave inactive lanes.
    assert "if (" not in text and "return;" not in text


def test_fragment_coordinates_and_dependencies():
    entry = lp.preprocess_kernel(tile()).default_entrypoint
    assert [arg.name for arg in entry.args] == list("ABCD")
    mma = entry.id_to_insn["mma"]
    assert isinstance(mma, lp.CInstruction)
    assert not mma.predicates
    loads = {str(i.assignee): i for i in entry.instructions if i.id in mma.depends_on}
    assert set(loads) == {"a", "b", "c0", "c1"}
    stores = {str(i.expression): i for i in entry.instructions if "mma" in i.depends_on}
    assert set(stores) == {"d0", "d1"}
    written = set()
    for lane in range(32):
        row, k = divmod(lane, 4)

        def coordinate(subscript, lane=lane):
            return subscript.aggregate.name, tuple(
                p.evaluate(index, {"lane": lane}) for index in subscript.index_tuple
            )

        assert coordinate(loads["a"].expression) == ("A", (row, k))
        assert coordinate(loads["b"].expression) == ("B", (k, row))
        for reg in (0, 1):
            cell = (row, 2 * k + reg)
            assert coordinate(loads[f"c{reg}"].expression) == ("C", cell)
            assert coordinate(stores[f"d{reg}"].assignee) == ("D", cell)
            written.add(cell)
    assert len(written) == 64
