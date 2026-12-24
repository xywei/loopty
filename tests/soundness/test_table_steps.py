"""Steps that rewrite a constant table: ``equilibrate`` and ``sparsify``.

Each kernel here reads a table ``W`` in some way, inside other arithmetic. A step
refuses it, or gives a kernel with the same bits in every array. The entries are
small multiples of powers of two far apart, so every product and sum is exact and
a wrong scale or a lost entry shows.
"""

from __future__ import annotations

import collections
import random

import numpy as np
import pytest

from soundness.check import is_refusal

pytest.importorskip("loopy")

#: How many kernels are written, and how many each step must accept.
KERNELS, ACCEPTED = 24, 5

N, M = 3, 4


def text(rng: random.Random) -> str:
    """A kernel with one or two sums over ``W``, mostly of the usual form."""
    pick = rng.choice

    def total(row: str) -> str:
        read = f"W[{pick((row, row, row, f'{N - 1} - {row}'))}, j]"
        entry = pick(("x[j]", "x[j]", f"x[{M - 1} - j]", "x[0]", "x[j] * z[j]"))
        term = pick(
            (f"{read} * {entry}",) * 4
            + (f"2 * ({read} * {entry})", f"{entry} * ({read} / 4)")
            + (f"({read} + {read}) * {entry}", f"{read} + {entry}", f"{read} * {read}")
        )
        extent = pick((M, M, M, M, M - 1))
        reduce = pick(("reduce_sum",) * 7 + ("reduce_max",))
        return f"{reduce}({term} for j in Fin.loop({extent}))"

    value = pick(
        ("{0}", "5 + 2 * {0}", "y[i] - {0}", "{0} + {1}", "{0} * x[i]", "{0} + W[i, 1]")
    ).format(total("i"), total("i"))
    lines = [f"for i in Fin.loop({N}):"]
    lines.append(pick(("    y[i] = ", "    y[i] += ")) + value)
    lines += [f"for i in Fin.loop({M}):", "    z[i] = x[i] + z[i]"]
    body = "".join(f"    {line}\n" for line in lines)
    real = f"Arr[Fin[{M}], Real]"
    return f"@kernel\ndef f(x: {real}, z: {real}, y: Arr[Fin[{N}], Real]):\n{body}"


def matrix(rng: random.Random) -> np.ndarray:
    values = [rng.choice((0, 0, 1, -3, 5)) for _ in range(N * M)]
    far = [2.0 ** rng.choice((0, 0, -20, 9)) for _ in range(M)]
    return np.array(values, dtype=float).reshape(N, M) * far


STEPS = {
    "equilibrate": lambda d, rng: d.stabilize(
        "W", method="equilibrate", axis=rng.choice(("col", "row", "both"))
    ),
    "structural": lambda d, rng: d.approximate(
        "W", method="sparsify", mode="structural"
    ),
    "relative": lambda d, rng: d.approximate("W", 2.0**-40, method="sparsify"),
}


@pytest.mark.filterwarnings("ignore:Schedule.f_sparse")
@pytest.mark.parametrize("step", STEPS)
def test_a_step_on_a_table_changes_no_bit(step) -> None:
    import loopty

    counts: collections.Counter = collections.Counter()
    for seed in range(KERNELS):
        rng = random.Random(seed)
        source, values = text(rng), matrix(rng)
        scope = {name: getattr(loopty, name) for name in (
            "Arr", "Fin", "Real", "kernel", "reduce_sum", "reduce_max")}
        scope |= {"W": loopty.table(values), "__name__": "soundness_tables"}
        exec(source, scope)  # noqa: S102 - our own text
        try:
            derived = STEPS[step](loopty.derive(scope["f"]), rng).kernel
        except Exception as error:  # noqa: BLE001 - a refusal, or a crash
            assert is_refusal(error), f"{source}\n{error!r}"
            counts["refused"] += 1
            continue
        given = {
            "x": np.array([1.0, -2, 3, 5]), "z": np.array([2.0, 1, -1, 4]),
            "y": np.array([7.0, 0, -1]),
        }
        wanted = {name: value.copy() for name, value in given.items()}
        scope["f"](**wanted)
        derived(**given)
        for name, value in wanted.items():
            assert np.array_equal(value, given[name]), f"{step} of\n{source}{values}"
        counts["agrees"] += 1
    assert counts["agrees"] >= ACCEPTED, counts
    assert step == "equilibrate" or counts["refused"], counts
