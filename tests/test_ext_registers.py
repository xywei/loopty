"""Register tiling uses Loopy's private ILP accumulators and guarded tails."""

import loopy as lp
import numpy as np
import pytest
from benchmarks.kernels.registers import register_tile

_BOX = "{[row,col,t]:0<=row<m and 0<=col<n and 0<=t<p}"
_PRODUCT = "out[row,col] = sum(t, x[row,t]*y[t,col])"


def _unit(statement=_PRODUCT, domain=_BOX, **kwargs):
    return lp.make_kernel(
        domain,
        statement,
        lang_version=(2018, 2),
        target=lp.ExecutableCTarget(),
        silenced_warnings=["v1_scheduler_fallback"],
        **kwargs,
    )


def test_private_accumulators_and_unsplit_sum():
    unit = lp.add_dtypes(_unit(), {"x": np.float64, "y": np.float64})
    tiled = register_tile(unit, 2, 3)
    assert unit.default_entrypoint.all_inames() == {"row", "col", "t"}
    (assignment,) = tiled.default_entrypoint.instructions
    assert assignment.expression.inames == ("t",)
    assert not tiled.default_entrypoint.inames["t"].tags
    realized = lp.preprocess_kernel(tiled).default_entrypoint
    (acc,) = realized.temporary_variables.values()
    assert acc.address_space == lp.AddressSpace.PRIVATE
    assert sorted(acc.shape) == [2, 3]


@pytest.mark.parametrize("transpose", [False, True])
def test_symbolic_non_square_output_with_two_tails(transpose):
    statement = "out[row,col] = sum(t, y[col,t]*x[t,row])" if transpose else _PRODUCT
    call = register_tile(_unit(statement), 2, 3).executor()
    x = np.arange(20, dtype=np.float64).reshape(5, 4)
    y = np.arange(28, dtype=np.float64).reshape(4, 7)
    args = (x.T.copy(), y.T.copy()) if transpose else (x, y)
    _, (out,) = call(x=args[0], y=args[1])
    np.testing.assert_array_equal(out, x @ y)


def test_fixed_output_smaller_than_one_tile():
    unit = _unit(domain="{[row,col,t]:0<=row<2 and 0<=col<3 and 0<=t<5}")
    x = np.arange(10, dtype=np.float64).reshape(2, 5)
    y = np.arange(15, dtype=np.float64).reshape(5, 3)
    _, (out,) = register_tile(unit).executor()(x=x, y=y)
    np.testing.assert_array_equal(out, x @ y)


@pytest.mark.parametrize("bad", [0, -1, 1.25, True])
def test_invalid_sizes(bad):
    with pytest.raises(ValueError, match="positive integers"):
        register_tile(_unit(), bad, 2)
    with pytest.raises(ValueError, match="positive integers"):
        register_tile(_unit(), 2, bad)


@pytest.mark.parametrize(
    "statement,reason",
    [
        ("out[row,col] = sum(t, x[row,t]+y[t,col])", "sum of two-factor"),
        ("out[row,col] = sum(t, out[row,t]*y[t,col])", "read its output"),
        ("out[row,col] = sum(t, x[row,col]*y[t,col])", "different output axis"),
        ("out[row,col] = sum(t, x[row,t]*y[t,col+1])", "indexed by loop axes"),
        ("out[row,col] = max(t, x[row,t]*y[t,col])", "sum of two-factor"),
        (_PRODUCT + " {if=row>0}", "unconditional"),
        (_PRODUCT + "\nother[row,col] = out[row,col]", "one assignment"),
    ],
)
def test_refuse_other_computations(statement, reason):
    with pytest.raises(ValueError, match=reason):
        register_tile(_unit(statement, domain=_BOX.replace("t<p", "t<n")))


def test_refuse_coupled_bounds_or_tagged_loops():
    triangle = _unit(domain="{[row,col,t]:0<=row<m and 0<=col<=row and 0<=t<p}")
    with pytest.raises(ValueError, match="rectangular"):
        register_tile(triangle)
    with pytest.raises(ValueError, match="untagged"):
        register_tile(lp.tag_inames(_unit(), {"t": "unr"}))


def test_refuse_overlapping_output_strides():
    output = lp.GlobalArg("out", np.float64, shape=("m", "n"), strides=(1, 1))
    unit = _unit(kernel_data=[output, ...])
    with pytest.raises(ValueError, match="dense"):
        register_tile(unit)
