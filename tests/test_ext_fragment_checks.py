"""Independent IR mutations for multi-fragment warp products."""

import loopy as lp
import pymbolic.primitives as p
import pytest

from loopty.loopy_ext.fragment_checks import check_fragments
from loopty.loopy_ext.fragments import gemm

_SHAPE = (32, 96, 12)
_TILE = dict(warps=2, tiles_m=2, tiles_n=2)


def _replace(unit, name, **changes):
    entry = unit.default_entrypoint
    insns = [i.copy(**changes) if i.id == name else i for i in entry.instructions]
    return unit.with_kernel(entry.copy(instructions=insns))


@pytest.mark.parametrize(
    "tiles_m, tiles_n, ta, tb",
    [
        (1, 1, False, False),
        (1, 4, True, False),
        (4, 1, False, True),
        (2, 2, True, True),
    ],
)
def test_fragment_grid(tiles_m, tiles_n, ta, tb):
    facts = check_fragments(
        64,
        192,
        20,
        warps=3,
        tiles_m=tiles_m,
        tiles_n=tiles_n,
        transpose_a=ta,
        transpose_b=tb,
    )
    assert "warp stores cover each C cell once" in facts


@pytest.fixture
def unit():
    return gemm(*_SHAPE, **_TILE)


def test_second_fragment_reloads_first(unit):
    load = unit.default_entrypoint.id_to_insn["load_a_0"]
    bad = _replace(unit, "load_a_1", expression=load.expression)
    with pytest.raises(ValueError, match="a_1 fragment"):
        check_fragments(*_SHAPE, **_TILE, unit=bad)


def test_mma_uses_wrong_column(unit):
    mma = unit.default_entrypoint.id_to_insn["mma_1_1"]
    reads = (mma.read_variables - {"b_1"}) | {"b_0"}
    bad = _replace(unit, mma.id, read_variables=reads)
    with pytest.raises(ValueError, match="incorrect fragment"):
        check_fragments(*_SHAPE, **_TILE, unit=bad)


def test_reset_each_step(unit):
    bad = _replace(
        unit, "zero_0_1_1", within_inames=frozenset(["block", "tid", "step"])
    )
    with pytest.raises(ValueError, match="initialization"):
        check_fragments(*_SHAPE, **_TILE, unit=bad)


def test_store_another_register(unit):
    bad = _replace(unit, "store_1_0_0", expression=p.Variable("c_1_1_0"))
    with pytest.raises(ValueError, match="incorrect store"):
        check_fragments(*_SHAPE, **_TILE, unit=bad)


def test_clobber_adjacent_fragment(unit):
    neighbor = unit.default_entrypoint.id_to_insn["store_1_0_0"]
    bad = _replace(unit, "store_1_1_0", assignee=neighbor.assignee)
    with pytest.raises(ValueError, match="C register"):
        check_fragments(*_SHAPE, **_TILE, unit=bad)


def test_accumulator_shared_between_lanes(unit):
    entry = unit.default_entrypoint
    temps = dict(entry.temporary_variables)
    temps["c_0_0_1"] = temps["c_0_0_1"].copy(address_space=lp.AddressSpace.LOCAL)
    bad = unit.with_kernel(entry.copy(temporary_variables=temps))
    with pytest.raises(ValueError, match="private scalar"):
        check_fragments(*_SHAPE, **_TILE, unit=bad)
