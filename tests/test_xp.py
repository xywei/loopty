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
