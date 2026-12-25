"""Compare the generated program to eager array evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import Arr, Schedule
from loopty.backends.executor import LoopyExecutor
from loopty.ir.xp import program_source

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


def test_elementary_calls_match_numpy_at_broadcasted_indices(tmp_path):
    from lanky.check import import_path

    def elementary(xp, u, v):
        a = xp.arctan2(u, v) + xp.arcsin(u) - xp.arccos(u)
        b = xp.sinh(u) + xp.cosh(u) - xp.tanh(u) + xp.tan(u)
        c = xp.log2(v) - xp.log10(v) + xp.floor(v) + xp.ceil(u)
        return xp.fmin(a, b) + xp.fmax(b, c) + xp.power(u, 2.0)

    u = np.array([[-0.7], [0.4]])
    v = np.array([0.25, 1.5, 3.0])
    path = tmp_path / "elementary_calls.py"
    path.write_text(program_source(elementary, u=u, v=v))
    program = import_path(path).elementary
    ref = elementary(np, u, v)
    for compiled in (False, True):
        result = Arr.zeros(ref.shape)
        args = dict(u=Arr.from_numpy(u), v=Arr.from_numpy(v), result=result)
        if compiled:
            LoopyExecutor().run(Schedule(program, target="c"), **args)
        else:
            program(**args)
        np.testing.assert_allclose(np.asarray(result), ref, rtol=1e-14, atol=1e-14)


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


@pytest.mark.parametrize("name", ["fmin", "fmax"])
def test_math_extrema_preserve_nan_and_zero_selection(tmp_path, name):
    from lanky.check import import_path

    def extreme(xp, x, y):
        return getattr(xp, name)(x, y)

    x = np.array([-0.0, 0.0, np.nan, 1.0])
    y = np.array([0.0, -0.0, 2.0, np.nan])
    path = tmp_path / "extreme.py"
    path.write_text(program_source(extreme, x=x, y=y))
    expected = extreme(np, x, y)
    for target in ("native", "c"):
        output = Arr.zeros(expected.shape)
        runner(import_path(path).extreme, target)(
            x=Arr.from_numpy(x),
            y=Arr.from_numpy(y),
            result=output,
        )
        np.testing.assert_equal(output.numpy(), expected)
        np.testing.assert_equal(np.signbit(output.numpy()), np.signbit(expected))


# {{{ sums and maxima over axes whose length is a name


def generated(tmp_path, function, target="native", **inputs):
    """The program of ``function``, imported from its generated file."""
    from lanky.check import import_path

    path = tmp_path / f"{function.__name__}_named.py"
    path.write_text(program_source(function, **inputs))
    return runner(getattr(import_path(str(path)), function.__name__), target)


def grid(*extents, dtype=np.float64):
    """A placeholder ``u``, with a named size for each string of ``extents``."""
    import pytato as pt

    shape = tuple(pt.make_size_param(n) if isinstance(n, str) else n for n in extents)
    return pt.make_placeholder("u", shape, dtype)


def summed_rows(xp, u):
    return xp.sum(-u, axis=-1)


def contracted_rows(xp, u):
    return xp.einsum("ij->i", -u)


def summed_columns(xp, u):
    return xp.sum(u, axis=0)


def largest_in_rows(xp, u):
    return xp.max(-u, axis=-1)


def largest(xp, u):
    return xp.max(u)


SHAPES = [(2, 3), (3, 2), (1, 1), (0, 3), (2, 0), (0, 0)]


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
@pytest.mark.parametrize("function", [summed_rows, contracted_rows, summed_columns])
def test_a_sum_over_a_named_axis_matches_numpy_also_when_empty(
    tmp_path, function, target
):
    execute = generated(tmp_path, function, target, u=grid("rows", "cols"))
    for shape in SHAPES:
        data = np.arange(np.prod(shape), dtype=float).reshape(shape) + 0.5
        expected = function(np, data)
        result = Arr.from_numpy(np.full(expected.shape, np.nan))
        execute(u=Arr.from_numpy(data), result=result)
        np.testing.assert_equal(result.numpy(), expected)


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
@pytest.mark.parametrize("function", [largest_in_rows, largest])
def test_a_maximum_over_a_named_axis_refuses_an_empty_one(tmp_path, function, target):
    execute = generated(tmp_path, function, target, u=grid("rows", "cols"))
    for shape in SHAPES:
        data = np.arange(np.prod(shape), dtype=float).reshape(shape) - 2.5
        reduced = shape if function is largest else shape[1:]
        if 0 in reduced:
            result = Arr.from_numpy(np.full(shape[0] if reduced != shape else 1, 7.0))
            with pytest.raises(ValueError, match="too short for its type"):
                execute(u=Arr.from_numpy(data), result=result)
            np.testing.assert_equal(result.numpy(), 7.0)
            continue
        expected = np.asarray(function(np, data))
        result = Arr.zeros(expected.shape or (1,))
        execute(u=Arr.from_numpy(data), result=result)
        np.testing.assert_equal(result.numpy().reshape(expected.shape), expected)


def test_numpy_refuses_the_empty_maximum_too():
    with pytest.raises(ValueError, match="zero-size array"):
        largest_in_rows(np, np.zeros((2, 0)))


def test_a_sum_over_no_cells_is_zero_and_a_maximum_is_refused_when_made(tmp_path):
    data = np.zeros((2, 0))
    result = Arr.from_numpy(np.full(2, np.nan))
    generated(tmp_path, summed_rows, u=data)(u=Arr.from_numpy(data), result=result)
    np.testing.assert_equal(result.numpy(), 0.0)
    with pytest.raises(ValueError, match="nonempty axis"):
        program_source(largest_in_rows, u=data)
    with pytest.raises(ValueError, match="nonempty axis"):
        program_source(largest, u=grid("rows", 0))


def matvec(xp, matrix, vector):
    return xp.einsum("ij,j->i", matrix, vector)


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
def test_two_arrays_that_share_a_named_axis_have_to_agree(tmp_path, target):
    import pytato as pt

    rows, cols = pt.make_size_param("rows"), pt.make_size_param("cols")
    execute = generated(
        tmp_path, matvec, target,
        matrix=pt.make_placeholder("matrix", (rows, cols), np.float64),
        vector=pt.make_placeholder("vector", (cols,), np.float64),
    )
    matrix, vector = np.arange(6.0).reshape(2, 3), np.arange(3.0)
    result = Arr.zeros(2)
    execute(matrix=Arr.from_numpy(matrix), vector=Arr.from_numpy(vector), result=result)
    np.testing.assert_equal(result.numpy(), matrix @ vector)
    result.numpy().fill(-5)
    for length in (2, 4):
        with pytest.raises(ValueError, match="shape mismatch"):
            execute(
                matrix=Arr.from_numpy(matrix),
                vector=Arr.from_numpy(np.arange(float(length))),
                result=result,
            )
        np.testing.assert_equal(result.numpy(), [-5, -5])


def summed_planes(xp, u):
    return xp.sum(u, axis=(-2, -1))


@pytest.mark.parametrize("target", ["native", "c", "opencl"])
def test_a_sum_over_two_named_axes_keeps_the_numpy_accumulator(tmp_path, target):
    u = grid(2, "rows", "cols", dtype=np.int8)
    execute = generated(tmp_path, summed_planes, target, u=u)
    for shape in [(2, 2, 3), (2, 0, 3), (2, 3, 0)]:
        data = np.full(shape, 100, dtype=np.int8)
        result = Arr.zeros(2, dtype=np.int64)
        execute(u=Arr.from_numpy(data), result=result)
        np.testing.assert_equal(result.numpy(), summed_planes(np, data))


def test_a_named_maximum_keeps_nans_and_the_sign_of_equal_zero(tmp_path):
    data = np.array([[2.0, np.nan, 1.0], [-0.0, 0.0, 0.0], [-1.0, -2.0, -3.0]])
    for target in ("native", "c"):
        result = Arr.zeros(3)
        execute = generated(tmp_path, largest_in_rows, target, u=grid("rows", "cols"))
        execute(u=Arr.from_numpy(data), result=result)
        np.testing.assert_equal(result.numpy(), np.max(-data, axis=1))
        assert np.signbit(result.numpy()[1])


def test_a_mean_reads_the_named_length_or_says_that_it_cannot(tmp_path):
    def scaled(xp, u):
        return u / u.shape[1]

    def mean(xp, u):
        return xp.sum(u, axis=1) / u.shape[1]

    data = np.arange(6.0).reshape(2, 3)
    for target in ("native", "c"):
        result = Arr.zeros((2, 3))
        execute = generated(tmp_path, scaled, target, u=grid("rows", "cols"))
        execute(u=Arr.from_numpy(data), result=result)
        np.testing.assert_equal(result.numpy(), data / 3)
    with pytest.raises(TypeError, match="uses the size cols, and none of the arrays"):
        program_source(mean, u=grid("rows", "cols"))


# }}}
