"""Steps whose result is approximate: ``quantize``, ``tabulate`` and ``offset``.

The random kernels compare exactly, which these steps cannot pass, so each has
its own small generator here and a tolerance. The arguments are chosen so that
the step's own error is far below the difference a wrong program makes: a
weight of -1, 0 or 1 survives quantization unchanged.
"""

from __future__ import annotations

import collections
import random
from collections.abc import Callable

import numpy as np
import pytest

from loopty.verify.random_kernels.kernels import load, parts, plain
from soundness.check import _failed
from soundness.known import expected_failures, known

pytest.importorskip("loopy")

#: How many kernels are written for each step, and how many must be accepted.
KERNELS, ACCEPTED = 20, 2


def _text(arrays: dict[str, str], *body: str) -> str:
    """A kernel over those of ``arrays`` that its body names."""
    text = "".join(f"    {line}\n" for line in body)
    head = ", ".join(
        f"{name}: Arr[{typ}]" for name, typ in arrays.items() if f"{name}[" in text
    )
    return f"@kernel\ndef f({head}):\n{text}"


def _signs(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.integers(-1, 2, shape).astype(np.float32)


# {{{ quantize


def linear(rng: random.Random) -> str:
    """A matrix-vector product and its near relations."""
    flipped = rng.random() < 0.2
    row = rng.choice(("r", "r", "r", "n - 1 - r"))
    column = rng.choice(("j", "j", "j", "m - 1 - j"))
    weight = f"W[{column}, {row}]" if flipped else f"W[{row}, {column}]"
    entry = rng.choice(("x[j]", "x[j]", "x[j]", "x[m - 1 - j]", "x[0]"))
    extent = rng.choice(("m", "m", "m", "r + 1"))
    out = rng.choice(("y[r]", "y[r]", "y[r]", "y[n - 1 - r]"))
    store = rng.choice(("=", "=", "=", "+="))
    bias = rng.choice(("", "", " + b[r]", " + b[n - 1 - r]", " + b[0]"))
    value = f"{out} {store} reduce_sum({weight} * {entry} for j in Fin[{extent}]){bias}"
    guard = rng.choice(("", "", "", "if r > 0:"))
    shape = "Fin[m], Fin[n]" if flipped else "Fin[n], Fin[m]"
    return _text(
        {"W": f"{shape}, np.float32", "x": "Fin[m], np.float32",
         "b": "Fin[n], np.float32", "y": "Fin[n], np.float32"},
        "for r in Fin[n]:", *((f"    {guard}", f"        {value}") if guard
                              else (f"    {value}",)),
    )


def quantized(source: str, step: str) -> str:
    """How the quantized kernel differs from the plain one, or nothing."""
    from loopty import Schedule

    result = eval(step, {"s": Schedule(load(source), target="c")})  # noqa: S307
    rng = np.random.default_rng(0)
    for n, m in ((4, 32), (8, 64)):
        shape = (m, n) if "W: Arr[Fin[m]" in source else (n, m)
        given = {"W": _signs(rng, *shape), "x": _signs(rng, m),
                 "b": _signs(rng, n), "y": np.full(n, 3, np.float32)}
        given = {name: given[name] for name in parts(source).names}
        want = plain(source, given, {"n": n, "m": m})["y"]
        bias = given.get("b") if result.has_bias else None
        got = result.run(
            result.pack_weights(given["W"]), given["x"], bias=bias, executor="c"
        )
        if not np.allclose(want, got, atol=1e-3 * m):
            return f"n={n}, m={m}: y is {got.tolist()} and should be {want.tolist()}"
    return ""


# }}}


# {{{ tabulate


def pointwise(rng: random.Random) -> str:
    """``exp`` of a local or an input, with statements that change either."""
    point = rng.choice(("a[i]", "a[i]", "t[0]"))
    value = rng.choice(("exp({})", "exp({}) * c[j]", "c[j] - exp({})")).format(point)
    guard = rng.choice(("", "", "if j < i:"))
    body = ["for i in Fin[n]:"]
    if point == "t[0]" or rng.random() < 0.3:
        body.append("    t[0] = " + rng.choice(("a[i]", "0.5 * a[i]", "-0.5")))
    body.append("    for j in Fin[m]:")
    if guard:
        body += [f"        {guard}", f"            y[i, j] = {value}"]
    else:
        body.append(f"        y[i, j] = {value}")
    if rng.random() < 0.4:
        body.append("    " + rng.choice(("a[i] = -1.0", "t[0] = -2.0", "b[i] = 1.0")))
    own = ["t: Arr[Fin[1], Real]"] if any("t[0]" in line for line in body) else []
    return _text(
        {"a": "Fin[n], Real", "b": "Fin[n], Real", "c": "Fin[m], Real",
         "y": "Fin[n], Fin[m], Real"}, *own, *body,
    )


def _compared(
    source: str, step: str, names: dict, make: Callable, within: float
) -> str:
    from loopty import Schedule

    knl = load(source)
    scope = {"s": Schedule(knl, target="c"), "k": knl, **names}
    run = eval(step, scope).compiled()  # noqa: S307 - our own text
    rng = np.random.default_rng(0)
    for n, m in ((1, 1), (2, 3), (5, 8), (3, 17)):
        given = make(rng, n, m)
        given = {name: given[name] for name in parts(source).names}
        want = plain(source, given, {"n": n, "m": m}, exact=False)
        run(**given)
        for name, value in want.items():
            if not np.allclose(value, given[name], rtol=within, atol=within):
                return f"n={n}, m={m}: {name} is {given[name].tolist()} and " \
                    f"should be {value.tolist()}"
    return ""


def tabulated(source: str, step: str) -> str:
    from loopty.math import exp

    return _compared(source, step, {"exp": exp}, lambda rng, n, m: {
        "a": rng.uniform(-3.9, -0.1, n), "b": np.zeros(n), "c": rng.uniform(-1, 1, m),
        "y": np.ones((n, m)),
    }, 1e-6)


# }}}


# {{{ offset


def softmax(rng: random.Random) -> str:
    """A weighted mean by ``exp`` of stored scores, one row after another."""
    score = rng.choice(("a[i, j]", "0.5 * a[i, j]", "a[i, j] + c[j]"))
    keys = "j in Fin[m]" + rng.choice(("", "", " if j <= i"))
    top = f"reduce_sum(exp(s[i, j]) * v[j] for {keys})"
    bottom = f"reduce_sum(exp(s[i, j]) for {keys})"
    own = " + 1.0" if rng.random() < 0.3 else ""
    body = ["for i in Fin[n]:", "    for j in Fin[m]:", f"        s[i, j] = {score}"]
    if rng.random() < 0.3:
        body.append("        if j == 0:\n                s[i, j] = -1.0")
    apart = rng.random() < 0.5
    if apart:
        body.append("for i in Fin[n]:")
    body.append(f"    y[i] = {top} / ({bottom}{own})")
    if rng.random() < 0.3:
        changed = rng.choice(("v[0] = 2.0", "a[i, 0] = 0.0"))
        body.append(f"    if m > 0:\n            {changed}")
    return _text(
        {"a": "Fin[n], Fin[m], Real", "c": "Fin[m], Real", "v": "Fin[m], Real",
         "y": "Fin[n], Real"}, "s: Arr[Fin[n], Fin[m], Real]", *body,
    )


def shifted(source: str, step: str) -> str:
    from loopty import running_max

    return _compared(source, step, {"running_max": running_max}, lambda rng, n, m: {
        "a": rng.uniform(-3, 3, (n, m)), "c": rng.uniform(-1, 1, m),
        "v": rng.uniform(1, 2, m), "y": np.ones(n),
    }, 1e-9)


# }}}


CASES: dict[str, tuple[Callable, tuple[str, ...], Callable]] = {
    "quantize": (linear, (
        "s.quantize('W', 'Q8_0')", "s.quantize('W', 'W7A8')", "s.quantize('W', 'Q4_0')",
    ), quantized),
    "tabulate": (pointwise, (
        "s.tabulate(k.y, exp, domain=(-4.0, 0.0), degree=10, panels=16)",
    ), tabulated),
    "offset": (softmax, tuple(
        f"s.split(k.y.j, {width}).running(k.y.j.outer, keep=('O', 'l'))"
        ".offset(k.s, by=running_max, keep='top')" for width in (2, 3, 4)
    ), shifted),
}


@pytest.mark.parametrize("method", sorted(CASES))
def test_an_approximate_step_stays_within_its_bound(method) -> None:
    if method == "tabulate":
        pytest.importorskip("mpmath")
    make, steps, differs = CASES[method]
    counts: collections.Counter = collections.Counter()
    wrong = []
    for seed in range(KERNELS):
        rng = random.Random(seed)
        source, step = make(rng), rng.choice(steps)
        try:
            different = differs(source, step)
        except Exception as error:  # noqa: BLE001 - a refusal, or a crash
            counts[_failed("step", error).kind] += 1
            continue
        if not different:
            counts["agrees"] += 1
        elif known(step, source) is not None:
            counts["known"] += 1
        else:
            counts["wrong"] += 1
            wrong.append(f"{source}step: {step}\n{different}\n")
    print(f"{method}: {dict(counts)}")
    assert not wrong, f"{len(wrong)} wrong, the shortest:\n" + min(wrong, key=len)
    assert counts["agrees"] >= ACCEPTED, dict(counts)


@pytest.mark.parametrize("bug", expected_failures("approximate"))
def test_a_known_wrong_result(bug) -> None:
    assert not quantized(bug.source, bug.step)
