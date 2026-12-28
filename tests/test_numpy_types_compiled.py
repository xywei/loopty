"""A compiled kernel computes each operation in the type numpy computes it in.

The kernels here mix 32-bit data with loop counters (#909), choose between values of
two types (#848), add such values up (#916), or divide an integer by a float32. Each
result is stored in a float64 or an int64 array, where a wrong type shows.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from loopty import Schedule
from loopty.backends.executor import emit_code
from loopty.backends.lower import LoweringError
from loopty.ir.promotion import MAX_CHOICES

N = 4099
RNG = np.random.default_rng(909)
DATA = {
    "z": np.where(np.arange(N) % 3, 2**20 + 3, -(2**20) - 3).astype(np.int32),
    "big": RNG.integers(-(2**31) + 5, 2**31 - 5, N).astype(np.int32),
    "u": np.full(N, 2**20 + 3, np.uint32),
    "h": np.full(N, 1001, np.int16),
    "w": RNG.integers(-(2**40), 2**40, N),
    "x": RNG.normal(size=N).astype(np.float32),
    "r": np.linspace(1.0, 2.0, N),
}


def stores(expression: str, dtype: str = "float64"):
    """A kernel that stores ``expression`` in ``out``, and the arrays it reads."""
    names = [name for name in DATA if f"{name}[" in expression]
    size = "m" if "reduce_sum" in expression else "n"
    parameters = "".join(
        f"{name}: Arr[Fin[{size}], np.{DATA[name].dtype}], " for name in names
    )
    made: dict = {}
    exec(
        "from __future__ import annotations\n"
        "import numpy as np\n"
        "from loopty import Arr, Fin, kernel, reduce_sum\n"
        "from loopty.math import *\n"
        "@kernel\n"
        f"def stored({parameters}out: Arr[Fin[n], np.{dtype}]):\n"
        "    for i in out.dom:\n"
        f"        out[i] = {expression}\n",
        made,
    )
    return made["stored"], {name: DATA[name] for name in names}


def stores_batch(expressions: list[str], dtype: str = "float64"):
    """One kernel storing each expression into ``out_0``, ``out_1``, ... in one loop."""
    names = [name for name in DATA if any(f"{name}[" in expr for expr in expressions)]
    in_params = "".join(
        f"{name}: Arr[Fin[n], np.{DATA[name].dtype}], " for name in names
    )
    out_params = ", ".join(
        f"out_{k}: Arr[Fin[n], np.{dtype}]" for k in range(len(expressions))
    )
    body = "\n".join(
        f"        out_{k}[i] = {expr}" for k, expr in enumerate(expressions)
    )
    made: dict = {}
    exec(
        "from __future__ import annotations\n"
        "import numpy as np\n"
        "from loopty import Arr, Fin, kernel, reduce_sum\n"
        "from loopty.math import *\n"
        "@kernel\n"
        f"def stored_batch({in_params}{out_params}):\n"
        "    for i in out_0.dom:\n"
        f"{body}\n",
        made,
    )
    return made["stored_batch"], {name: DATA[name] for name in names}


def agree_batch(expressions: list[str], dtype: str = "float64") -> None:
    kernel, arrays = stores_batch(expressions, dtype)
    native = {f"out_{k}": np.zeros(N, dtype) for k in range(len(expressions))}
    compiled = {f"out_{k}": np.zeros(N, dtype) for k in range(len(expressions))}
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        kernel(**arrays, **native)
        Schedule(kernel, target="c").compiled()(**arrays, **compiled)
    for k, expr in enumerate(expressions):
        np.testing.assert_array_equal(
            compiled[f"out_{k}"],
            native[f"out_{k}"],
            f"{expr}\n{emit_code(Schedule(kernel))}",
        )


def agree(expression: str, dtype: str = "float64") -> None:
    kernel, arrays = stores(expression, dtype)
    native, compiled = np.zeros(N, dtype), np.zeros(N, dtype)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        kernel(**arrays, out=native)
        Schedule(kernel, target="c").compiled()(**arrays, out=compiled)
    np.testing.assert_array_equal(compiled, native, emit_code(Schedule(kernel)))


#: numpy takes each in the 32 bits of its data and wraps.
WITH_A_COUNTER = [
    "z[i] * i",
    "i * z[i]",
    "z[i] * (i + 1)",
    "i * i * z[i]",
    "(z[i] + i) * z[i]",
    "z[i] - z[i] * i",
    "z[i] * i * w[i]",
    "z[i] + w[i] * i + z[i] * i",
    "abs(z[i] * i) * i",
    "(z[i] * i) ** 2",
    "z[i] * i // 3",
    "min(z[i], i) * z[i]",
    "where(z[i] > 0, z[i], i) * i",
    "where(z[i] > 0, i, 3) * z[i]",
    "bit_xor(i, z[i]) * z[i]",
    "bit_and(z[i], i) * z[i] * i",
    "lshift(z[i], i % 8) * i",
    "u[i] * i",
    "i - u[i]",
    "h[i] * i",
]


def test_data_times_a_counter_wraps_as_numpy_wraps_it() -> None:
    agree_batch(WITH_A_COUNTER, "int64")


def test_data_times_a_counter_beside_a_float() -> None:
    agree_batch(
        ["z[i] * i * r[i]", "z[i] * i + 0.5", "z[i] * i / 3", "i * i * r[i]"]
    )


def test_a_condition_on_data_times_a_counter() -> None:
    agree("1.0 if z[i] * i < 7 else 2.0")


@pytest.mark.parametrize("target", ["c", "cuda:sm_80"])
def test_the_counter_is_converted_and_not_the_product(target) -> None:
    kernel, _arrays = stores("where(z[i] > 0, z[i], i) * z[i]", "int64")
    (line,) = [
        line for line in emit_code(Schedule(kernel, target=target)).splitlines()
        if "out[i] =" in line
    ]
    assert "int" in line.split("=")[1].split("?")[0], line
    kernel, _arrays = stores("z[i] * i", "int64")
    int32 = "int32_t" if target == "c" else "int"
    assert f"z[i] * ({int32}) (i)" in emit_code(Schedule(kernel, target=target))


#: Two values a choice is between, and what is done with the one chosen.
CHOSEN = ["big[i]", "w[i]", "x[i]", "r[i]", "i", "3", "0.1"]
DONE = ["{}", "{} * x[i]", "{} * big[i]", "{} * 0.3", "{} * i", "x[i] - {}"]


@pytest.mark.parametrize("done", DONE)
def test_a_chosen_value_is_computed_with_in_its_own_type(done) -> None:
    """``x * where(c, a, 3)`` is a float64 for an int32 ``a`` and a float32 for 3."""
    exprs = [
        done.format(f"where(i % 2 == 0, {then}, {other})")
        for then in CHOSEN
        for other in CHOSEN
        if other != then
    ]
    for start in range(0, len(exprs), 21):
        agree_batch(exprs[start : start + 21])


def test_a_choice_inside_a_longer_formula() -> None:
    agree_batch(
        [
            "x[i] * where(i % 2 == 0, big[i], 3) * r[i]",
            "sqrt(abs(where(i % 2 == 0, x[i], 0.1)))",
            "-where(i % 2 == 0, x[i], 0.1) * 0.7",
            "fmax(where(i % 2 == 0, x[i], 0.1), 0.3) * 0.7",
            "where(where(i % 2 == 0, x[i], 0.1) < 0.1, 1.0, 2.0)",
            "where(i % 2 == 0, x[i], 0.1) * where(i % 3 == 0, x[i], 0.3) + r[i]",
            "where(i % 2 == 0, x[i], 0.1) / 7 + 0.3",
            " + ".join(f"where(x[i] > {k}, x[i] * {k}, 0.1)" for k in range(12)),
        ]
    )


def test_a_sum_of_too_many_choices_is_refused() -> None:
    """Six int16/int choices before a float32/float choice exceed MAX_CHOICES."""
    prefix = " + ".join(f"where(i > {k}, h[i], 1)" for k in range(6))
    total = f"{prefix} + where(x[i] > 0, x[i], 0.1)"
    kernel, _arrays = stores(total)
    with pytest.raises(LoweringError, match=f"more than {MAX_CHOICES} ways; give both"):
        emit_code(Schedule(kernel))


#: Sums of a float32 array or a plain zero, which numpy adds up in float32.
SUMS_IN_FLOAT32 = [
    "where(x[j] > 0, x[j], 0.0)",
    "where(x[j] > 0, 0, x[j])",
    "where(x[j] > 0, x[j] * x[j], 0.0) * 0.3",
    "-where(x[j] > 0, x[j], 0.0)",
    "abs(where(x[j] > 0, x[j], 0.0))",
    "where(x[j] > 0, where(x[j] < 1, x[j], 0), np.float32(0.1))",
    "where(x[j] > 0, x[j], np.float32(0.1))",
]


@pytest.mark.parametrize("target", ["c", "opencl"])
@pytest.mark.parametrize("terms", SUMS_IN_FLOAT32)
def test_a_sum_of_chosen_values_is_added_up_in_float32(terms, target) -> None:
    """A plain number does not widen a float32, so numpy's total is one (#916)."""
    kernel, arrays = stores(f"reduce_sum({terms} for j in x.dom)")
    native, compiled = np.zeros(1), np.zeros(1)
    kernel(**arrays, out=native)
    if target == "c":
        Schedule(kernel, target=target).compiled()(**arrays, out=compiled)
    else:
        cl = pytest.importorskip("pyopencl")
        arrays_of = pytest.importorskip("pyopencl.array")
        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
        out = arrays_of.to_device(queue, compiled)
        there = {name: arrays_of.to_device(queue, a) for name, a in arrays.items()}
        Schedule(kernel, target=target).compiled(queue=queue)(**there, out=out)
        compiled = out.get()
    np.testing.assert_array_equal(native, compiled)


@pytest.mark.parametrize(
    "terms",
    [
        "where(x[j] > 0, x[j], 0.1)",
        "where(x[j] > 0, x[j], 1)",
        "where(x[j] > 0, x[j], r[j])",
        "where(x[j] > 0, x[j], 0.0) + where(x[j] > 1, x[j], 0.1)",
    ],
)
def test_a_sum_whose_type_depends_on_its_terms_is_refused(terms) -> None:
    """The total is a float64 up to the first float32 term, and a float32 after it."""
    kernel, _arrays = stores(f"reduce_sum({terms} for j in x.dom)")
    with pytest.raises(LoweringError, match=r"such as where\(c, x\[i\], np.float32"):
        emit_code(Schedule(kernel))


def test_a_sum_of_chosen_float64_values_stays_as_it_is() -> None:
    kernel, _arrays = stores("reduce_sum(where(r[j] > 1.5, r[j], 1) for j in r.dom)")
    assert "float)" not in emit_code(Schedule(kernel))


def test_an_integer_over_a_float32_divides_in_float32() -> None:
    agree_batch(["1 / x[i]", "x[i] / 3", "-1 / x[i]", "1 / x[i] / 3"])
