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


def runner(body, target):
    if target == "native":
        return body
    if target == "opencl":
        cl = pytest.importorskip("pyopencl")
        try:
            cl.create_some_context(interactive=False)
        except cl.Error:
            pytest.skip("no OpenCL device")
    schedule = Schedule(body, target=target)
    return lambda **arguments: LoopyExecutor().run(schedule, **arguments)


def shifted_unsigned(xp, u):
    return (u - 2) + (-u)


def mixed_width(xp, a, b):
    doubled = a + a
    return (doubled + b) * np.float32(0.5)


def sum_values(xp, u):
    return xp.sum(u, axis=1)


def strong_double(xp, u):
    return (u + np.float64(0.1)) - u


def sum_int16(xp, u):
    return xp.sum(u, axis=1, dtype=np.int16)


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
@pytest.mark.parametrize(
    ("function", "inputs"),
    [
        (strong_double, {"u": np.array([2**24, 1], np.float32)}),
        (sum_int16, {"u": np.array([[127, 127], [-128, -128]], np.int8)}),
        (shifted_unsigned, {"u": np.array([0, 1, 127, 255], np.uint8)}),
        (
            mixed_width,
            {
                "a": np.array([64, -128, 1], np.int8),
                "b": np.array([300, 125, 5], np.int16),
            },
        ),
        (sum_values, {"u": np.array([[127, 127, 127], [-128, -128, -128]], np.int8)}),
        (sum_values, {"u": np.array([[128, 255], [0, 1]], np.uint8)}),
        (sum_values, {"u": np.array([[True, True], [False, True]], np.bool_)}),
    ],
)
def test_numeric_array_dtype_matches_numpy(tmp_path, function, inputs, target):
    from lanky.check import import_path

    path = tmp_path / f"{function.__name__}_numeric.py"
    path.write_text(program_source(function, **inputs))
    body = getattr(import_path(str(path)), function.__name__)
    with np.errstate(over="ignore"):
        expected = np.asarray(function(np, **inputs))
        assert body.term.array_types["result"].dtype is expected.dtype.type
        output = Arr.zeros(expected.shape or (1,), dtype=expected.dtype)
        args = {key: Arr.from_numpy(value.copy()) for key, value in inputs.items()}
        runner(body, target)(**args, result=output)
        np.testing.assert_equal(output.numpy(), expected)


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
@pytest.mark.parametrize(
    "dtype, bad",
    [
        (np.int8, [-5, 4]),
        (np.uint64, [4, 2**64 - 5]),
    ],
)
def test_integer_gathers_wrap_negative_values_once_and_refuse_outside(
    tmp_path, dtype, bad, target
):
    from lanky.check import import_path

    def gather(xp, u, indices):
        return u[indices]

    u = np.array([11, 22, 33, 44], dtype=np.int32)
    valid = np.array(
        [-4, -1, 2] if dtype is np.int8 else [2**64 - 1, 0, 2], dtype=dtype
    )
    path = tmp_path / "gather.py"
    path.write_text(program_source(gather, u=u, indices=valid))
    body = import_path(str(path)).gather
    execute = runner(body, target)
    for invalid in [None, *bad]:
        indices = valid.copy()
        if invalid is not None:
            indices[-1] = invalid
        result = Arr.zeros(3, dtype=np.int32)
        args = dict(u=Arr.from_numpy(u), indices=Arr.from_numpy(indices), result=result)
        if invalid is None:
            execute(**args)
            np.testing.assert_equal(result.numpy(), u[indices])
        else:
            with pytest.raises(IndexError):
                _ = u[indices]
            with pytest.raises(IndexError):
                execute(**args)


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
def test_weak_gradient_einsums_match_the_hexahedron_reference(tmp_path, target):
    from pathlib import Path

    from lanky.check import import_path

    examples = Path(__file__).resolve().parents[1] / "examples"
    hexahedra = import_path(str(examples / "hexahedra.py"))
    source = import_path(str(examples / "array_weak_gradient.py")).weak_gradient
    data = hexahedra.inputs(elements=1)
    expected, _div = hexahedra.dense(data)
    arrays = {
        name: data["weak_grad"][name].numpy() for name in ("G", "u", "Fr", "Fs", "Ft")
    }
    np.testing.assert_allclose(source(np, **arrays), expected, rtol=1e-13, atol=1e-13)
    path = tmp_path / "weak_gradient.py"
    path.write_text(program_source(source, **arrays))
    generated = import_path(str(path)).weak_gradient
    assert {"weighted", "r_pass", "s_pass"} <= set(dict(generated.term.temporaries))
    assert len(generated.term.scopes) == 4
    result = Arr.zeros(expected.shape)
    runner(generated, target)(
        **{name: Arr.from_numpy(value) for name, value in arrays.items()}, result=result
    )
    np.testing.assert_allclose(result.numpy(), expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
@pytest.mark.parametrize("kind", ["sum", "einsum", "max"])
def test_runtime_reduction_extents_and_empty_axes(tmp_path, target, kind):
    import pytato as pt
    from lanky.check import import_path

    def contraction(xp, u):
        scaled = -u
        if kind == "einsum":
            return xp.einsum("ij->i", scaled)
        if kind == "max":
            return xp.max(scaled, axis=-1)
        return xp.sum(scaled, axis=-1)

    rows = pt.make_size_param("rows")
    cols = pt.make_size_param("cols")
    arg = pt.make_placeholder("u", (rows, cols), np.float64)
    path = tmp_path / f"runtime_{kind}.py"
    path.write_text(program_source(contraction, u=arg))
    body = import_path(str(path)).contraction
    execute = runner(body, target)
    for shape in [(2, 3), (3, 2), (0, 3), (2, 0), (0, 0)]:
        data = np.arange(np.prod(shape), dtype=float).reshape(shape)
        result = Arr.zeros(shape[0])
        if kind == "max" and not shape[1]:
            with pytest.raises(ValueError):
                contraction(np, data)
            with pytest.raises(ValueError, match="never negative"):
                execute(u=Arr.from_numpy(data), result=result)
        else:
            execute(u=Arr.from_numpy(data), result=result)
            np.testing.assert_equal(result.numpy(), contraction(np, data))


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
def test_symbolic_contraction_rejects_a_mismatched_shared_extent(tmp_path, target):
    import pytato as pt
    from lanky.check import import_path

    def matvec(xp, matrix, vector):
        return xp.einsum("ij,j->i", matrix, vector)

    rows = pt.make_size_param("rows")
    cols = pt.make_size_param("cols")
    path = tmp_path / "dynamic_matvec.py"
    path.write_text(
        program_source(
            matvec,
            matrix=pt.make_placeholder("matrix", (rows, cols), np.float64),
            vector=pt.make_placeholder("vector", (cols,), np.float64),
        )
    )
    execute = runner(import_path(str(path)).matvec, target)
    matrix = np.arange(6.0).reshape(2, 3)
    vector = np.arange(3.0)
    result = Arr.zeros(2)
    execute(matrix=Arr.from_numpy(matrix), vector=Arr.from_numpy(vector), result=result)
    np.testing.assert_equal(result.numpy(), matvec(np, matrix, vector))
    result.numpy().fill(-5)
    for length in (2, 4):
        with pytest.raises(ValueError, match="shape mismatch"):
            execute(
                matrix=Arr.from_numpy(matrix),
                vector=Arr.from_numpy(np.arange(length, dtype=float)),
                result=result,
            )
        np.testing.assert_equal(result.numpy(), [-5, -5])


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
def test_two_symbolic_sum_binders_keep_the_numpy_accumulator(tmp_path, target):
    import pytato as pt
    from lanky.check import import_path

    def plane_sum(xp, u):
        return xp.sum(u, axis=(-2, -1))

    rows = pt.make_size_param("rows")
    cols = pt.make_size_param("cols")
    path = tmp_path / "plane_sum.py"
    path.write_text(
        program_source(plane_sum, u=pt.make_placeholder("u", (2, rows, cols), np.int8))
    )
    execute = runner(import_path(str(path)).plane_sum, target)
    for shape in [(2, 2, 3), (2, 0, 3), (2, 3, 0)]:
        data = np.full(shape, 100, dtype=np.int8)
        result = Arr.zeros(2, dtype=np.int64)
        execute(u=Arr.from_numpy(data), result=result)
        np.testing.assert_equal(result.numpy(), plane_sum(np, data))
