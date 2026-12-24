"""Random kernels of a chosen form, for the steps a free form seldom fits.

A transform of a matrix-vector product, a recurrence or a program of calls
refuses nearly every kernel that is written at random. Each family here writes
the form such a transform takes, and around it, at random, what a transform
must notice: a local overwritten in every row, an input the kernel changes, a
second reader. :func:`kernel_of` gives the kernel of a seed; the seeds go round
the families.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from loopty.verify.random_kernels.kernels import (
    AWKWARD,
    Invalid,
    meaningful,
    parts,
    tidy,
    write,
)

__all__ = ["FAMILIES", "FITS", "family_of", "kernel_of"]


def _maybe(rng: random.Random, chance: float, *lines: str) -> list[str]:
    return [rng.choice(lines)] if rng.random() < chance else []


def _text(head: str, own: list[str], body: list[str]) -> str:
    lines = [f"    {line}" for line in (*own, *body)]
    return "\n".join(("@kernel", f"def f({head}):", *lines, ""))


def _general(rng: random.Random) -> str:
    return write(rng, rng.choice(("Real", "np.float64", "np.int64")))


def _calm(rng: random.Random) -> str:
    """Each array is stored by one statement and no input is written."""
    return write(rng, rng.choice(("Real", "Real", "np.int64")), calm=True)


def _complex(rng: random.Random) -> str:
    """Any complex kernel, or one with products of a cell stored into itself.

    Some factors are real or imaginary, and some stores ask for the sign of a part.
    """
    if rng.random() < 0.4:
        return write(rng, "np.complex128", calm=rng.random() < 0.3)
    body = ["for i in Fin[n]:"]
    for _ in range(rng.choice((1, 1, 2))):
        into, other = rng.choice(("xa", "ax", "xb", "yx"))
        terms = [f"{into}[i]", f"{other}[i]"]
        rng.shuffle(terms)
        store = rng.choice(("=", "=", "+="))
        factor = rng.choice(("", "", "1j * ", "b[i].real * ", "2.0 * "))
        more = rng.choice(("", "", " - b[i]", f" + 0.5 * {into}[i]"))
        store = f"{into}[i] {store} {factor}{' * '.join(terms)}{more}"
        if rng.random() < 0.3:
            body.append(f"    if b[i].{rng.choice(('real', 'imag'))} > 0:")
            store = f"    {store}"
        body.append(f"    {store}")
    line = "Arr[Fin[n], np.complex128]"
    return _text(", ".join(f"{name}: {line}" for name in "abxy"), [], body)


def _matrix(rng: random.Random) -> str:
    """``y = W @ x``, with a value of each row's own and a second product."""
    own, body = [], ["for i in Fin[n]:"]
    factors = ["W[i, j]", "x[j]"]
    if rng.random() < 0.5:
        extent = rng.choice(("1", "1", "n"))
        cell = "t[0]" if extent == "1" else "t[i]"
        own.append(f"t: Arr[Fin[{extent}], Real]")
        body.append(f"    {cell} = " + rng.choice(("1.0 * i + 1.0", "b[i] * 2.0")))
        factors.insert(rng.randrange(3), cell)
    elif rng.random() < 0.3:
        factors.insert(rng.randrange(3), rng.choice(("b[i]", "0.5")))
    if rng.random() < 0.25:
        own.append("u: Arr[Fin[n], Fin[n], Real]")
        body += ["    for r in Fin[n]:", "        u[i, r] = 2.0 * W[i, r]"]
        factors[factors.index("W[i, j]")] = "u[i, j]"
    store = rng.choice(("y[i] =", "y[i] =", "y[i] +="))
    body.append(f"    {store} reduce_sum({' * '.join(factors)} for j in Fin[n])")
    body += _maybe(rng, 0.35, "    x[i] = 0.5 * y[i]", "    y[i] += b[i]",
                   "    b[i] = y[i]", "    if i > 0:\n            y[i] += 1.0")
    if rng.random() < 0.35:
        body += ["for k in Fin[n]:", "    x[k] = y[k]"]
        body += ["for p in Fin[n]:",
                 "    y[p] = reduce_sum(W[p, q] * x[q] for q in Fin[n])"]
    return _text(
        "W: Arr[Fin[n], Fin[n], Real], x: Arr[Fin[n], Real], b: Arr[Fin[n], Real], "
        "y: Arr[Fin[n], Real]", own, body,
    )


def _history(rng: random.Random) -> str:
    """A recurrence that keeps every step in a local, and reads the last."""
    by_row = rng.random() < 0.5
    at = (lambda step: f"u[i, {step}]") if by_row else (lambda step: f"u[{step}]")
    second = rng.random() < 0.5
    first = rng.choice(("1.0", "x[i]", "c[0]"))
    body = ["for i in Fin[n]:", "    for j in Fin[m]:",
            "        if j == 0:", f"            {at('j')} = {first}"]
    if second:
        body += ["        elif j == 1:", f"            {at('j')} = x[i]"]
    step = rng.choice(("0.5 * ", "", "-1.0 * ")) + at("j - 1")
    if second:
        step += " - " + at("j - 2")
    step += rng.choice(("", " + c[j]", " + x[i]"))
    body += ["        else:", f"            {at('j')} = {step}"]
    body += _maybe(rng, 0.4, f"        y[i] += {at('j')}", f"        z[j] = {at('j')}",
                   f"        y[i] = {at('j')} * c[j]")
    last = rng.choice((at("m - 1"), at("m - 1"), at("0")))
    body += _maybe(rng, 0.8, f"    if m > 0:\n            y[i] = {last}")
    shape = "Fin[n], Fin[m]" if by_row else "Fin[m]"
    return _text(
        "x: Arr[Fin[n], Real], c: Arr[Fin[m], Real], y: Arr[Fin[n], Real], "
        "z: Arr[Fin[m], Real]", [f"u: Arr[{shape}, Real]"], body,
    )


def _tensor(rng: random.Random) -> str:
    """Two matrices applied to a third, ``A @ U @ B.T``, with neighbours."""
    body = ["for i in Fin[n]:", *_maybe(rng, 0.2, "    A[i, 0] = 1.0"),
            "    for j in Fin[n]:"]
    body += ["        Y[i, j] = reduce_sum(A[i, r] * B[j, s] * U[r, s] "
             "for r in Fin[n] for s in Fin[n])"]
    body += _maybe(rng, 0.2, "        U[0, j] = Y[i, j]", "        Z[i, j] = Y[i, j]")
    body += _maybe(rng, 0.5, "    U[0, i] = 0.5 * Y[i, 0]", "    B[i, 0] = 1.0",
                   "    Z[i, i] = Y[i, 0]")
    square = "Arr[Fin[n], Fin[n], Real]"
    return _text(", ".join(f"{name}: {square}" for name in "ABUYZ"), [], body)


def _walk(rng: random.Random) -> str:
    """A sum along a row for each cell of another axis."""
    term = rng.choice(("a[i, j]", "a[i, j] * x[j]", "x[j]"))
    body = ["for i in Fin[n]:", *_maybe(rng, 0.2, "    x[0] = 1.0 * i"),
            f"    y[i] = reduce_sum({term} for j in Fin[m])"]
    body += _maybe(rng, 0.3, "    x[0] = y[i]", "    y[i] += 1.0", "    a[i, 0] = y[i]")
    body += _maybe(rng, 0.3, "for k in Fin[n]:\n        z[k] = 2.0 * y[k]")
    return _text(
        "a: Arr[Fin[n], Fin[m], Real], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real], "
        "z: Arr[Fin[n], Real]", [], body,
    )


_PRODUCERS = ("2.0 * u[i]", "u[i] * u[i]", "u[i] - 1.0", "u[n - 1 - i]")
_CONSUMERS = (
    "v[j] = f[j]", "v[j] = f[j] + f[j]", "v[j] += f[j]", "v[j] = f[n - 1 - j]",
    "if j > 0:\n            v[j] = f[j] - f[j - 1]",
    "if (j > 0) & (j + 1 < n):\n            v[j] = f[j + 1] - f[j - 1]",
    "if j > 1:\n            v[j] = f[j - 2] + 0.5 * f[j]",
    "v[j] = reduce_sum(f[q] for q in Fin[j + 1])",
)


def _calls(rng: random.Random) -> str:
    """A program: one kernel fills an array of the program's, another reads it."""
    line = "Arr[Fin[n], Real]"
    text = [
        "@kernel", f"def make(u: {line}, f: {line}):", "    for i in Fin[n]:",
        f"        f[i] = {rng.choice(_PRODUCERS)}", "",
        "@kernel", f"def use(f: {line}, v: {line}):", "    for j in Fin[n]:",
        f"        {rng.choice(_CONSUMERS)}", "",
        "@kernel", f"def change(w: {line}):", "    for k in Fin[n]:",
        "        w[k] = w[k] + 1.0", "",
        "@program", f"def both(x: {line}, y: {line}, z: {line}):",
        "    t = Arr.zeros_like(x)",
    ]
    if rng.random() < 0.25:  # two calls that share nothing
        return "\n".join([*text[:-1], "    make(x, y)", "    change(z)", ""])
    calls = ["make(x, t)", "use(t, y)"]
    if rng.random() < 0.5:
        calls.insert(rng.choice((1, 2)), rng.choice(("change(x)", "change(t)")))
    if rng.random() < 0.4:
        calls.append(
            rng.choice(("use(t, z)", "make(y, t)\n    use(t, z)", "use(y, z)"))
        )
    return "\n".join([*text, *(f"    {call}" for call in calls), ""])


def _product(rng: random.Random) -> str:
    """A matrix product, stored or added, with a row's own neighbours."""
    store = rng.choice(("C[i, j] =", "C[i, j] +="))
    second = rng.choice(("B[k, j]", "B[k, j]", "B[j, k]"))
    extra = rng.choice(("", "", " + b[j]"))
    body = ["for i in Fin[n]:", *_maybe(rng, 0.2, "    A[i, 0] = 2.0"),
            "    for j in Fin[m]:",
            f"        {store} reduce_sum(A[i, k] * {second} for k in Fin[n]){extra}"]
    body += _maybe(rng, 0.2, "        A[i, 0] = C[i, j]", "        B[0, 0] = C[i, j]")
    shape = "Fin[n], Fin[m]" if second == "B[k, j]" else "Fin[m], Fin[n]"
    return _text(
        f"A: Arr[Fin[n], Fin[n], Real], B: Arr[{shape}, Real], b: Arr[Fin[m], Real], "
        "C: Arr[Fin[n], Fin[m], Real]", [], body,
    )


def _typed(rng: random.Random) -> str:
    """A kernel over an element type the schedule or the call fixes."""
    return write(rng, "T", calm=rng.random() < 0.5)


def _scoped(rng: random.Random) -> str:
    """A kernel whose locals each iteration of a loop has its own copy of."""
    store = rng.choice(
        ("w[0] = a[i, j]", "w[0] += a[i, j]", "w[0] = 0.5 * w[0] + b[j]")
    )
    body = ["for i in Fin[n]:", "    w = scratch((1,), dtype=np.float64)",
            f"    w[0] = {rng.choice(('0.0', 'y[i]', 'a[i, 0]', '1.0 * i'))}",
            "    for j in Fin[m]:", f"        {store}"]
    body += _maybe(rng, 0.6, "        z[i, j] = w[0]", "        z[i, j] += 2.0 * w[0]",
                   "        b[j] = w[0]")
    body += _maybe(rng, 0.7, "    y[i] = w[0]", "    y[i] += w[0]")
    return _text(
        "a: Arr[Fin[n], Fin[m], Real], b: Arr[Fin[m], Real], y: Arr[Fin[n], Real], "
        "z: Arr[Fin[n], Fin[m], Real]", [], body,
    )


def _pointwise(rng: random.Random) -> str:
    """``a * b + c`` at each point, between statements that may change them."""
    names = rng.sample("abc", 3)
    body = ["for i in Fin[n]:", *_maybe(rng, 0.3, "    c[i] = 2.0 * a[i]"),
            "    y[i] = {}[i] * {}[i] + {}[i]".format(*names)]
    body += _maybe(rng, 0.4, "    a[i] = y[i]", "    z[i] = y[i] * y[i]")
    line = "Arr[Fin[n], Real]"
    return _text(", ".join(f"{name}: {line}" for name in "abcyz"), [], body)


def _names(rng: random.Random) -> str:
    """Arrays with names a backend uses itself, read forwards and backwards."""
    first, second, out = rng.sample(AWKWARD, 3)
    row = rng.choice(("", "i, "))
    ahead = rng.choice(("m - 1 - j", "m - 1 - j", "j"))
    loops = ["for i in Fin[n]:", "    for j in Fin[m]:"]
    store = rng.choice(("=", "+=")) if row else "+="
    body = [*loops, f"        {out}[{row}j] {store} "
            f"0.5 * {first}[{row}{ahead}] + {second}[i]"]
    body += _maybe(rng, 0.3, f"        {second}[i] = {out}[{row}j]")
    wide = "Arr[Fin[n], Fin[m], Real]" if row else "Arr[Fin[m], Real]"
    return _text(
        f"{first}: {wide}, {second}: Arr[Fin[n], Real], {out}: {wide}", [], body,
    )


def _windows(rng: random.Random) -> str:
    """Two locals of each row, one after the other or alive together."""
    extent = rng.choice(("1", "m"))
    cell = "t[i, 0]" if extent == "1" else "t[i, j]"
    first = f"s[i, 0] = {rng.choice(('a[i]', '2.0 * a[i]', 'y[i]'))}"
    inside = rng.random() < 0.5
    body = ["for i in Fin[n]:", *([] if inside else [f"    {first}"]),
            "    for j in Fin[m]:", *([f"        {first}"] if inside else []),
            f"        y[i] {rng.choice(('+=', '='))} s[i, 0] * b[j]",
            f"        {cell} = {rng.choice(('y[i] + 1.0', 'b[j]'))}",
            f"        y[i] = {rng.choice(('', 'y[i] + '))}{cell}"]
    body += _maybe(rng, 0.3, "    y[i] += s[i, 0]" if not inside else "    y[i] += 1.0")
    return _text(
        "a: Arr[Fin[n], Real], b: Arr[Fin[m], Real], y: Arr[Fin[n], Real]",
        ["s: Arr[Fin[n], Fin[1], Real]", f"t: Arr[Fin[n], Fin[{extent}], Real]"], body,
    )


def _between(rng: random.Random) -> str:
    """A local filled in one nest and read in another, with a store between them.

    The store changes what the local was computed from, or an array nobody reads.
    """
    rows = rng.random() < 0.8
    short = rng.choice(("m", "2", "2", "3"))
    extents = ("n", short) if rows else ("n",)

    def nest(names: str, line: str, after: str = "") -> list[str]:
        """Lines around ``line``, where ``@`` is this nest's own cell."""
        body, pad = [], ""
        axes = ("", f"[{names[0]}]")[: len(extents)]
        for name, row in zip(names, axes, strict=False):
            body.append(f"{pad}for {name} in z.dom{row}:")
            pad += "    "
        if after:
            body.append(f"{pad}if {names[0]} > 0:")
            pad += "    "
        body.append(pad + line.replace("@", ", ".join(names[: len(extents)])))
        return body

    made = rng.choice(("2.0 * y[@]", "y[@]", "y[@] * x[@]", "2.0 * x[@]"))
    into = rng.choice(("y", "y", "y", "w"))
    value = rng.choice(("3.0 * x[@]", "x[@] - 1.0", "3.0"))
    if rows:
        read = rng.choice(("f[@]", "f[@]", "f[n - 1 - r, s]", f"f[r, {short} - 1 - s]"))
    else:
        read = rng.choice(("f[@]", "f[@]", "f[n - 1 - r]"))
    more = rng.choice(("", " + y[@]", " + x[@] * y[@]"))
    body = nest("ij", f"f[@] = {made}")
    if rng.random() < 0.25 and rows:  # a recurrence, so that a window can hold it
        body = ["for i in z.dom:", "    for j in z.dom[i]:", "        if j == 0:",
                f"            f[i, j] = {made.replace('@', 'i, j')}", "        else:",
                f"            f[i, j] = f[i, j - 1] + {made.replace('@', 'i, j')}"]
    body += nest("kq", f"{into}[@] = {value}", rng.choice(("", "first", "first")))
    body += nest("rs", f"z[@] = {read}{more}")
    kind = ", ".join(f"Fin[{extent}]" for extent in extents)
    head = ", ".join(f"{name}: Arr[{kind}, Real]" for name in "wxyz")
    return _text(head, [f"f: Arr[{kind}, Real]"], body)


FAMILIES: dict[str, Callable[[random.Random], str]] = {
    "general": _general, "calm": _calm, "names": _names,
    "matrix": _matrix, "history": _history, "calls": _calls, "between": _between,
    "complex": _complex, "tensor": _tensor, "walk": _walk, "product": _product,
    "typed": _typed, "scoped": _scoped, "pointwise": _pointwise,
    "windows": _windows,
}

#: The methods a family is made for; without a line, every method is tried.
FITS: dict[str, tuple[str, ...]] = {
    "complex": ("split_complex", "batch", "split", "interchange", "fuse", "vectorize"),
    "between": (
        "compiled", "contract", "fuse", "interchange", "skew", "split", "substitute",
        "contract after loops", "ring_buffer before loops", "substitute after loops",
    ),
    "calls": (
        "batch", "beside", "cache_private", "contract", "fuse", "fuse_stages",
        "materialize", "on_groups", "on_items", "parallel", "precompute",
        "split", "storage", "substitute", "vectorize",
    ),
}


def family_of(seed: int) -> str:
    return list(FAMILIES)[seed % len(FAMILIES)]


def kernel_of(seed: int) -> str:
    """The first kernel ``seed`` gives that has a meaning at every size."""
    rng = random.Random(seed)
    make = FAMILIES[family_of(seed)]
    while True:
        try:
            source = make(rng)
            if not parts(source).written or not meaningful(source):
                continue
            source = tidy(source)
            if meaningful(source):  # an array less is other numbers in the rest
                return source
        except Invalid:
            continue
