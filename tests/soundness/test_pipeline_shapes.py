"""Two stages that declare one buffer apart from each other, compared for all sizes.

A pipeline is taken only where both shapes are equal for every size. What isl says is
compared here with all small sizes, tried one by one.
"""

from __future__ import annotations

import itertools
import random
import re

import numpy as np
import pytest

from loopty.pipeline import lengths
from loopty.pipeline.arena import Pipeline, Stage, compile_pipeline
from loopty.verify.random_kernels.kernels import load

SEEDS = range(60)
#: Every expression below repeats its remainders well before this size.
TRIED = range(26)


def length(rng: random.Random, names: str, *, least: bool = False) -> str:
    """A length such as ``(2*n + 3) // 4 + 1``."""
    text = " + ".join(
        f"{rng.randint(1, 2)}*{name}" for name in rng.sample(names, rng.randint(1, 2))
    )
    if rng.random() < 0.5:
        text = f"({text} + {rng.randint(0, 3)}) // {rng.choice((1, 2, 4))}"
    if rng.random() < 0.3:
        text = f"{text} + {rng.randint(0, 1)}"
    return f"min({text}, 7)" if least and rng.random() < 0.15 else text


def smallest_difference(one: str, other: str) -> dict[str, int] | None:
    at = sorted(itertools.product(TRIED, repeat=2), key=lambda at: (sum(at), at))
    for m, n in at:
        sizes = {"m": m, "n": n}
        if eval(one, sizes) != eval(other, sizes):  # noqa: S307 - our own text
            return {"m": m, "n": n}
    return None


def check(seed: int) -> bool:
    """Whether isl finds two lengths equal, compared with every small size."""
    rng = random.Random(seed)
    one = length(rng, "nm", least=True)
    other = one if rng.random() < 0.2 else length(rng, "nm", least=True)
    if rng.random() < 0.3:  # the same length, written in another way
        other = f"(2*({one}) + 1) // 2"
    want, found = smallest_difference(one, other), lengths.compare(one, other)
    assert (found is None) == (want is None), f"{one} and {other}: {found}, {want}"
    if found is not None:
        assert want == {"m": 0, "n": 0, **found.sizes}, f"{one} and {other}"
    return found is None


def test_isl_and_every_small_size_agree() -> None:
    equal = [check(seed) for seed in SEEDS]
    assert min(equal.count(True), equal.count(False)) >= 15


def test_a_comparison_that_accepts_everything_is_noticed(monkeypatch) -> None:
    monkeypatch.setattr(lengths, "compare", lambda one, other: None)
    with pytest.raises(AssertionError):
        for seed in SEEDS:
            check(seed)


@pytest.mark.parametrize("seed", range(12))
def test_a_pipeline_that_is_taken_computes_what_python_does(seed: int) -> None:
    """``x -> t -> y``. The second stage has its own name for the length of ``t``."""
    rng = random.Random(seed)
    written, read = length(rng, "nn"), rng.choice(("n", "k", "k", "2*n"))
    made = rng.choice((read, f"{read} + 1"))
    first = load(
        f"@kernel\ndef down(x: Arr[Fin[n], Real], t: Arr[Fin[{written}], Real]):\n"
        "    for i in t.dom:\n        t[i] = 3\n"
        "        if i < x.dom.size:\n            t[i] = x[i]\n"
    )
    second = load(
        f"@kernel\ndef up(t: Arr[Fin[{read}], Real], y: Arr[Fin[{made}], Real]):\n"
        "    for i in y.dom:\n        y[i] = 5\n"
        "        if i < t.dom.size:\n            y[i] = 2 * t[i]\n"
    )
    stages = [Stage(first), Stage(second)]
    differ = None if read == "k" else smallest_difference(written, read)
    if differ is not None:
        with pytest.raises(ValueError, match=re.escape(f"at n = {differ['n']}.")):
            Pipeline("chain", stages, inputs=["x"], outputs=["y"])
        return
    pipe = Pipeline("chain", stages, inputs=["x"], outputs=["y"])
    run = compile_pipeline(pipe)
    for n in (0, 1, 7, 10):
        size = eval(written, {"n": n})  # noqa: S307
        x, t = np.arange(1.0, n + 1), np.zeros(size)
        want = np.zeros(eval(made, {"k": size, "n": n}))  # noqa: S307
        first(x, t)
        second(t, want)
        y = np.full(want.shape, -1.0)
        run(x=x, y=y)
        np.testing.assert_array_equal(y, want, err_msg=f"{written}, {read}: {n}")
