"""Independent IR mutations for multi-fragment warp products."""

import loopy as lp
import pymbolic.primitives as p
import pytest
from benchmarks.kernels.fragment_checks import check_fragments
from benchmarks.kernels.fragments import gemm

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


_GRID = dict(warps=6, warp_rows=2, tiles_m=2, tiles_n=2)
_SHARED = dict(**_GRID, stage_a=True, stage_b=True)


@pytest.mark.parametrize(
    "a,b", [(False, False), (True, False), (False, True), (True, True)]
)
def test_rectangular_warp_layout(a, b):
    facts = check_fragments(
        64, 96, 20, **_GRID, stage_a=a, stage_b=b, transpose_a=b, transpose_b=a
    )
    assert any("shared panels" in fact for fact in facts) == (a or b)


@pytest.fixture
def staged():
    return gemm(*_SHAPE, **_SHARED)


@pytest.mark.parametrize("panel", ["a_0", "b_1"])
def test_competing_panel_writers(staged, panel):
    bad = _replace(staged, f"fill_{panel}", predicates=frozenset())
    with pytest.raises(ValueError, match=f"panel_{panel} source"):
        check_fragments(*_SHAPE, **_SHARED, unit=bad)


def test_all_rows_read_first_panel(staged):
    slot = p.Variable("tid") % 32
    bad = _replace(staged, "load_a_1", expression=p.Variable("panel_a_1")[slot])
    with pytest.raises(ValueError, match="panel_a_1 read"):
        check_fragments(*_SHAPE, **_SHARED, unit=bad)


def test_all_columns_fill_first_panel(staged):
    slot = p.Variable("tid") % 32
    bad = _replace(staged, "fill_b_0", assignee=p.Variable("panel_b_0")[slot])
    with pytest.raises(ValueError, match="panel_b_0 fill"):
        check_fragments(*_SHAPE, **_SHARED, unit=bad)


@pytest.mark.parametrize(
    "name,missing",
    [
        ("ready", "fill_b_1"),
        ("load_a_0", "ready"),
        ("release", "mma_1_0"),
    ],
)
def test_missing_barrier_edge(staged, name, missing):
    deps = dict(staged.default_entrypoint.id_to_insn[name].happens_after)
    del deps[missing]
    bad = _replace(staged, name, happens_after=deps)
    with pytest.raises(ValueError, match="ready barrier|release must"):
        check_fragments(*_SHAPE, **_SHARED, unit=bad)


_WIDE = dict(instruction="m16n8k8", warps=4, warp_rows=2, tiles_m=2, tiles_n=1)
_WIDE_SHAPE = 64, 32, 16


@pytest.mark.parametrize("staged", [False, True])
def test_wide_instruction(staged):
    facts = check_fragments(
        *_WIDE_SHAPE,
        **_WIDE,
        transpose_a=staged,
        transpose_b=not staged,
        stage_a=staged,
        stage_b=staged,
    )
    assert "warp stores cover each C cell once" in facts


@pytest.fixture(scope="module")
def wide():
    return gemm(*_WIDE_SHAPE, **_WIDE)


@pytest.mark.parametrize("name,index", [("a_1", 1), ("a_1", 2), ("b_0", 1)])
def test_wrong_wide_subfragment(wide, name, index):
    first = wide.default_entrypoint.id_to_insn[f"load_{name}_0"]
    bad = _replace(wide, f"load_{name}_{index}", expression=first.expression)
    with pytest.raises(ValueError, match=f"{name}_{index} fragment"):
        check_fragments(*_WIDE_SHAPE, **_WIDE, unit=bad)


def test_clobber_low_half_of_wide_output(wide):
    low = wide.default_entrypoint.id_to_insn["store_1_0_0"]
    bad = _replace(wide, "store_1_0_2", assignee=low.assignee)
    with pytest.raises(ValueError, match="C register c_1_0_2"):
        check_fragments(*_WIDE_SHAPE, **_WIDE, unit=bad)


def test_missing_last_input_dependency(wide):
    mma = wide.default_entrypoint.id_to_insn["mma_0_0"]
    deps = dict(mma.happens_after)
    del deps["load_a_0_3"]
    bad = _replace(wide, mma.id, happens_after=deps)
    with pytest.raises(ValueError, match="every fragment load"):
        check_fragments(*_WIDE_SHAPE, **_WIDE, unit=bad)
