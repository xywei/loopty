"""A compiled kernel computes each operation in the type numpy computes it in.

The kernels here mix 32-bit data with loop counters (#909), choose between values of
two types (#848), or divide an integer by a float32. Each result is stored in a
float64 or an int64 array, where a wrong type shows.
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
    parameters = "".join(
        f"{name}: Arr[Fin[n], np.{DATA[name].dtype}], " for name in names
    )
    made: dict = {}
    exec(
        "from __future__ import annotations\n"
        "import numpy as np\n"
        "from loopty import Arr, Fin, kernel\n"
        "from loopty.math import *\n"
        "@kernel\n"
        f"def stored({parameters}out: Arr[Fin[n], np.{dtype}]):\n"
        "    for i in out.dom:\n"
        f"        out[i] = {expression}\n",
        made,
    )
    return made["stored"], {name: DATA[name] for name in names}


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


@pytest.mark.parametrize("expression", WITH_A_COUNTER)
def test_data_times_a_counter_wraps_as_numpy_wraps_it(expression) -> None:
    agree(expression, "int64")


@pytest.mark.parametrize(
    "expression", ["z[i] * i * r[i]", "z[i] * i + 0.5", "z[i] * i / 3", "i * i * r[i]"]
)
def test_data_times_a_counter_beside_a_float(expression) -> None:
    agree(expression)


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
@pytest.mark.parametrize("then", CHOSEN)
def test_a_chosen_value_is_computed_with_in_its_own_type(then, done) -> None:
    """``x * where(c, a, 3)`` is a float64 for an int32 ``a`` and a float32 for 3."""
    for other in CHOSEN:
        if other != then:
            agree(done.format(f"where(i % 2 == 0, {then}, {other})"))


@pytest.mark.parametrize(
    "expression",
    [
        "x[i] * where(i % 2 == 0, big[i], 3) * r[i]",
        "sqrt(abs(where(i % 2 == 0, x[i], 0.1)))",
        "-where(i % 2 == 0, x[i], 0.1) * 0.7",
        "fmax(where(i % 2 == 0, x[i], 0.1), 0.3) * 0.7",
        "where(where(i % 2 == 0, x[i], 0.1) < 0.1, 1.0, 2.0)",
        "where(i % 2 == 0, x[i], 0.1) * where(i % 3 == 0, x[i], 0.3) + r[i]",
        "where(i % 2 == 0, x[i], 0.1) / 7 + 0.3",
        " + ".join(f"where(x[i] > {k}, x[i] * {k}, 0.1)" for k in range(12)),
    ],
)
def test_a_choice_inside_a_longer_formula(expression) -> None:
    agree(expression)


def test_a_sum_of_too_many_choices_is_refused() -> None:
    """numpy's type changes with the first of 70 choices that takes a float32."""
    total = " + ".join(f"where(x[i] > {k}, x[i], 0.1)" for k in range(70))
    kernel, _arrays = stores(total)
    with pytest.raises(LoweringError, match=f"more than {MAX_CHOICES} ways; give both"):
        emit_code(Schedule(kernel))


@pytest.mark.parametrize(
    "expression", ["1 / x[i]", "x[i] / 3", "-1 / x[i]", "1 / x[i] / 3"]
)
def test_an_integer_over_a_float32_divides_in_float32(expression) -> None:
    agree(expression)
