"""Compare the generated program to eager array evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import Arr, Schedule
from loopty.executor import LoopyExecutor
from loopty.xp import program_source

pytest.importorskip("pytato.transform.lower_to_index_lambda")


def heat(xp, u):
    return u[1:-1] + 0.1 * (u[2:] - 2 * u[1:-1] + u[:-2])


def weak_grad_axis(xp, u, derivative):
    return xp.einsum("ij,ejk->eik", derivative, u)


def transformed(xp, u, bias):
    shifted = xp.transpose(xp.reshape(u, (2, 3))) + bias
    return xp.where(xp.greater(shifted, 0), xp.sin(shifted), -shifted)


def total(xp, u):
    return xp.sum(u)


@pytest.mark.parametrize(
    ("function", "inputs"),
    [
        (heat, {"u": np.arange(6.0) ** 2}),
        (
            weak_grad_axis,
            {
                "u": np.arange(12.0).reshape(2, 3, 2),
                "derivative": np.array([[-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]]),
            },
        ),
        (transformed, {"u": np.arange(-3.0, 3.0), "bias": np.array([-0.25, 0.5])}),
        (total, {"u": np.arange(5.0)}),
    ],
)
def test_array_expression_runs_natively_and_compiled(tmp_path, function, inputs):
    from lanky.check import import_path

    path = tmp_path / f"{function.__name__}_generated.py"
    path.write_text(program_source(function, **inputs))
    program = getattr(import_path(str(path)), function.__name__)
    expected = np.asarray(function(np, **inputs))
    for compiled in (False, True):
        output = Arr.zeros(expected.shape or (1,), dtype=expected.dtype)
        args = {name: Arr.from_numpy(value.copy()) for name, value in inputs.items()}
        if compiled:
            LoopyExecutor().run(Schedule(program, target="c"), **args, result=output)
        else:
            program(**args, result=output)
        np.testing.assert_allclose(np.asarray(output).reshape(expected.shape), expected)


def test_maximum_keeps_nans_and_the_sign_of_equal_zero(tmp_path):
    from lanky.check import import_path

    def row_max(xp, u):
        return xp.max(u, axis=1)

    data = np.array([[2.0, np.nan, 1.0], [0.0, -0.0, -0.0], [-1.0, -2.0, -3.0]])
    path = tmp_path / "maximum_rows.py"
    path.write_text(program_source(row_max, u=data))
    program = import_path(str(path)).row_max
    for compiled in (False, True):
        result = Arr.zeros(3)
        args = dict(u=Arr.from_numpy(data), result=result)
        if compiled:
            LoopyExecutor().run(Schedule(program, target="c"), **args)
        else:
            program(**args)
        np.testing.assert_equal(np.asarray(result), np.max(data, axis=1))
        assert np.signbit(np.asarray(result)[1])


def test_shared_symbolic_extent_can_change_between_invocations(tmp_path):
    import pytato as pt
    from lanky.check import import_path

    def blend(xp, u, weights):
        return (u + weights) * u

    n = pt.make_size_param("n")
    u = pt.make_placeholder("u", (n, 2), np.float64)
    weights = np.array([1.0, -2.0])
    path = tmp_path / "symbolic_blend.py"
    path.write_text(program_source(blend, u=u, weights=weights))
    program = import_path(str(path)).blend
    for length in (1, 4):
        data = np.arange(2 * length, dtype=float).reshape(length, 2)
        result = Arr.zeros((length, 2))
        LoopyExecutor().run(
            Schedule(program, target="c"),
            u=Arr.from_numpy(data),
            weights=Arr.from_numpy(weights),
            result=result,
        )
        np.testing.assert_equal(np.asarray(result), blend(np, data, weights))


def test_materialized_source_variable_has_a_scoped_name_and_location():
    import inspect

    code = program_source(transformed, u=np.arange(6.0), bias=np.arange(2.0))
    line = inspect.getsourcelines(transformed)[1] + 1
    assert f"# transformed.shifted at 'test_xp.py' line {line}" in code
    assert "shifted = Arr.zeros(" in code
    assert "def shifted_kernel(" in code
