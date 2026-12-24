"""A ``Const[int]`` that sizes an array, and arrays that are not of the stated size."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated

import numpy as np
import pytest
from lanky.ledger import Status

from data.compile_time_size import tiled_kernel, wide_kernel
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Real,
    Schedule,
    Where,
    decided_facts,
    dims,
    kernel,
    reduce_sum,
)

n, a, b, tile_b = dims("n a b tile_b")

#: Each way to run a kernel, from the kernel to something to call.
RUNS = {
    "native": lambda knl: knl,
    "c": lambda knl: Schedule(knl).compile_c(),
    "loopy": lambda knl: Schedule(knl).compiled(),
}
every_run = pytest.mark.parametrize("run", RUNS.values(), ids=RUNS)


def arguments(count, tile):
    rng = np.random.default_rng(count + tile)
    return {
        "x": rng.random((count, tile)),
        "w": rng.random(2 * tile),
        "pick": rng.permutation(2 * tile)[:tile],
        "y": np.full(count, np.nan),
    }


def test_the_typed_file_silences_no_checker():
    text = (Path(__file__).parent / "data/compile_time_size.py").read_text()
    assert not re.search(r"noqa|type:\s*ignore|pyright:|mypy:", text)


@every_run
@pytest.mark.parametrize("tile", [1, 3, 8, 16])
def test_the_constant_is_the_size(run, tile):
    call = run(tiled_kernel.specialize(tile_b=tile))
    for count in (0, 1, 7):
        given = arguments(count, tile)
        call(**given)
        expected = given["x"] @ given["w"][given["pick"]]
        np.testing.assert_allclose(given["y"], expected, rtol=1e-13)


def test_the_default_and_the_specialized_kernel_have_numbers_for_axes():
    for knl, tile in ((tiled_kernel, 8), (wide_kernel, 16)):
        assert knl.arg_types["x"].axes[1] == tile
        assert knl.arg_types["w"].axes == (2 * tile,)
        assert knl.arg_types["pick"].dtype == Fin[2 * tile]
        assert knl.term.sizes == ("n",)
        assert all(f.status is not Status.REFUTED for f in decided_facts(knl.term))


@every_run
def test_an_array_of_another_size_is_refused(run):
    call = run(wide_kernel)
    with pytest.raises(ValueError, match=r"x has extent 8 on its axis 1.*states 16"):
        call(**arguments(5, 8))


def test_another_value_at_the_call_is_refused():
    given = arguments(5, 8)
    with pytest.raises(TypeError, match="already specialized to 16, got 8"):
        wide_kernel(**given, tile_b=8)
    call = Schedule(tiled_kernel).compile_c()
    call(**given, tile_b=8)
    with pytest.raises(TypeError, match=r"with tile_b=8.*specialize\(tile_b=16"):
        call(**given, tile_b=16)


def test_a_native_call_may_choose_the_value():
    given = arguments(5, 3)
    tiled_kernel(**given, tile_b=3)
    np.testing.assert_allclose(given["y"], given["x"] @ given["w"][given["pick"]])


@every_run
def test_an_index_outside_of_a_constant_range_is_refused(run):
    given = arguments(5, 8)
    given["pick"][2] = 16
    with pytest.raises(ValueError, match=r"pick\[2\] is 16"):
        run(tiled_kernel)(**given)


@kernel
def lower_row_sums(
    x: Annotated[Arr, Where[a : Fin[tile_b], b : Fin[tile_b], b <= a], Real],
    to: Annotated[Arr, Fin[tile_b], Distinct[Fin[tile_b + 1]]],
    y: Annotated[Arr, Fin[tile_b + 1], Real],
    *,
    tile_b: Const[int] = 4,
) -> None:
    for i in to.dom:
        y[to[i]] = reduce_sum(x[i, j] for j in x.dom[i])


@every_run
def test_a_domain_and_a_distinct_range_are_of_the_constant_size(run):
    knl = lower_row_sums.specialize(tile_b=5)
    domain = knl.arg_types["x"].domain
    assert domain.size_names() == frozenset()
    call = run(knl)
    y = np.zeros(6)
    call(x=Arr.from_cells(domain, np.ones(15)), to=np.arange(5) + 1, y=y)
    np.testing.assert_array_equal(y, [0, 1, 2, 3, 4, 5])
    smaller = lower_row_sums.arg_types["x"].domain
    with pytest.raises(ValueError, match="domain"):
        call(x=Arr.from_cells(smaller, np.ones(10)), to=np.arange(5), y=y)


def test_a_dimension_is_not_the_value_of_a_constant():
    @kernel
    def zeros(x: Annotated[Arr, Fin[tile_b], Real], *, tile_b: Const[int] = tile_b):
        for i in x.dom:
            x[i] = 0.0

    with pytest.raises(TypeError, match=r"Write its value there, as in tile_b: Const"):
        zeros.arg_types


# {{{ compile_c read past the end of an array whose length the type states


@kernel
def row_sums(x: Annotated[Arr, Fin[n], Fin[8], Real], y: Annotated[Arr, Fin[n], Real]):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])


@every_run
@pytest.mark.parametrize("shape", [(4, 3), (4, 16), (4, 8, 2)])
def test_a_shape_other_than_the_stated_one_is_refused(run, shape):
    with pytest.raises(ValueError, match="shape mismatch: x has"):
        run(row_sums)(x=np.ones(shape), y=np.zeros(4))


def test_a_name_the_kernel_has_not_is_refused():
    call = Schedule(row_sums).compile_c()
    with pytest.raises(TypeError, match="has no parameter z; its parameters are x, y"):
        call(x=np.ones((4, 8)), y=np.zeros(4), z=3)


def test_a_kept_kernel_refuses_what_the_first_one_did(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path))
    tiled_kernel.compile_c()
    kept = tiled_kernel.kept_c()
    assert kept is not None and kept.startup.startswith("loaded")
    with pytest.raises(TypeError, match="compiled with tile_b=8"):
        kept(**arguments(5, 8), tile_b=16)
    with pytest.raises(ValueError, match="shape mismatch"):
        kept(**arguments(5, 16))


# }}}
