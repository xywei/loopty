"""Small kernels, a judge for what a search made of them, and two bad proposers.

Search code is not trusted: it may propose anything. So the judge knows two good
ends only, a kernel that gives what the plain Python reference gives, and a
refusal. :func:`judge` raises :class:`WrongKernel` for anything else.

:func:`random_moves` proposes Schedule calls with no thought for what is legal.
Each :class:`Case` also has a ``liar``: another kernel with the same arguments,
which a hostile proposer hands back as if it were the one it was given.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from loopty import Arr, Dim, Fin, Nat, Real, kernel, reduce_sum
from loopty.backends.compiled import Rows
from loopty.perf.evolve.moves import LegalMove, _active_loop_handles
from loopty.schedule.guards import Divisible, RangeBound

from .check import MARGIN, _built, _Outside, _padded, is_refusal

n, m, p = Dim("n"), Dim("m"), Dim("p")


#: Crashes that are neither a kernel nor a refusal, by issue. They give no number.
KNOWN_CRASHES = {
    1109: ("NameError", "nl_cnt_r"),
    1110: ("NonUniqueTagError", "InameImplementationTag"),
    1111: ("TypeError", "not 'Rows'"),
    1115: ("UnknownVariableError", "_inner"),
}


def stopped(error: BaseException) -> bool:
    """Whether loopty refused, or fell over in a way that has an issue."""
    return is_refusal(error) or any(
        type(error).__name__ == name and text in str(error)
        for name, text in KNOWN_CRASHES.values()
    )


class WrongKernel(AssertionError):
    """A search returned a kernel that computes something else."""


# {{{ the kernels, and for each a liar


@kernel
def smooth(u: Arr[Fin[n], Fin[m], Real]):
    """Each row from the one before it: most reorderings are illegal."""
    for t in u.dom:
        for i in u.dom[t]:
            if (t + 1 < u.dom.size) & (i > 0) & (i + 1 < u.dom[t].size):
                u[t + 1, i] = u[t, i - 1] + 2.0 * u[t, i + 1]


@kernel
def smooth_liar(u: Arr[Fin[n], Fin[m], Real]):
    for t in u.dom:
        for i in u.dom[t]:
            if (t + 1 < u.dom.size) & (i > 0) & (i + 1 < u.dom[t].size):
                u[t + 1, i] = u[t, i - 1] + 3.0 * u[t, i + 1]


@kernel
def product(
    a: Arr[Fin[n], Fin[p], Real],
    b: Arr[Fin[p], Fin[m], Real],
    c: Arr[Fin[n], Fin[m], Real],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, k] * b[k, j] for k in b.dom)


@kernel
def product_liar(
    a: Arr[Fin[n], Fin[p], Real],
    b: Arr[Fin[p], Fin[m], Real],
    c: Arr[Fin[n], Fin[m], Real],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, k] + b[k, j] for k in b.dom)


@kernel
def total(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    for o in y.dom:
        y[o] = reduce_sum(x[i] * x[i] for i in x.dom)


@kernel
def total_liar(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    for o in y.dom:
        y[o] = reduce_sum(x[i] for i in x.dom)


@kernel
def rows(
    cnt: Arr[Fin[n], Nat],
    col: Arr[Fin[n], Fin[cnt], Fin[m]],
    val: Arr[Fin[n], Fin[cnt], Real],
    x: Arr[Fin[m], Real],
    y: Arr[Fin[n], Real],
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def rows_liar(
    cnt: Arr[Fin[n], Nat],
    col: Arr[Fin[n], Fin[cnt], Fin[m]],
    val: Arr[Fin[n], Fin[cnt], Real],
    x: Arr[Fin[m], Real],
    y: Arr[Fin[n], Real],
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] + x[col[r, j]] for j in val.dom[r])


@kernel
def guarded(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """The cells the guard leaves out keep what the caller had in them."""
    for i in y.dom:
        if (i > 0) & (i + 1 < y.dom.size):
            y[i] = x[i - 1] * x[i] + x[i + 1]


@kernel
def guarded_liar(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if i + 1 < y.dom.size:
            y[i] = x[i] * x[i] + x[i + 1]


# }}}

# {{{ what each is meant to give, in plain Python


def _smooth(u: np.ndarray) -> None:
    for t in range(len(u) - 1):
        for i in range(1, u.shape[1] - 1):
            u[t + 1, i] = u[t, i - 1] + 2.0 * u[t, i + 1]


def _product(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            c[i, j] = sum(a[i, k] * b[k, j] for k in range(len(b)))


def _total(x: np.ndarray, y: np.ndarray) -> None:
    y[0] = sum(v * v for v in x)


def _rows(cnt: Any, col: Rows, val: Rows, x: np.ndarray, y: np.ndarray) -> None:
    for r in range(len(y)):
        cells = range(val.offsets[r], val.offsets[r + 1])
        y[r] = sum(val.values[at] * x[col.values[at]] for at in cells)


def _guarded(x: np.ndarray, y: np.ndarray) -> None:
    for i in range(1, len(y) - 1):
        y[i] = x[i - 1] * x[i] + x[i + 1]


# }}}

# {{{ arguments: small whole numbers, so that every order of a sum is exact


def _whole(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.integers(-3, 4, shape).astype(np.float64)


def _csr(rng: np.random.Generator, count: int, width: int) -> dict[str, Any]:
    cnt = rng.integers(0, 4, count) if width else np.zeros(count, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    size = int(offsets[-1])
    col = rng.integers(0, max(width, 1), size)
    return {
        "cnt": cnt.astype(np.int64),
        "col": Rows(col, offsets=offsets),
        "val": Rows(_whole(rng, size), offsets=offsets.copy()),
        "x": _whole(rng, width),
        "y": _whole(rng, count),
    }


#: No cell, one, two, an odd number, and more than one full tile.
LENGTHS = (0, 1, 2, 3, 8, 13, 16)
PAIRS = ((0, 3), (3, 0), (1, 1), (2, 3), (3, 5), (4, 8), (9, 13))


@dataclass(frozen=True)
class Case:
    """One kernel, its liar, its reference and its arguments."""

    name: str
    kernel: Any
    liar: Any
    reference: Callable[..., None]
    #: The arguments of each size, edge cases first.
    sizes: tuple[dict[str, int], ...]
    arguments: Callable[[np.random.Generator, dict[str, int]], dict[str, Any]]


_BOTH = tuple({"n": a, "m": b} for a, b in PAIRS)
_ONE = tuple({"n": a} for a in LENGTHS)

CASES = (
    Case(
        "stencil", smooth, smooth_liar, _smooth, _BOTH,
        lambda rng, s: {"u": _whole(rng, s["n"], s["m"])},
    ),
    Case(
        "matrix product", product, product_liar, _product,
        tuple(s | {"p": k} for s, k in zip(_BOTH, (2, 2, 0, 1, 5, 4, 9), strict=True)),
        lambda rng, s: {
            "a": _whole(rng, s["n"], s["p"]),
            "b": _whole(rng, s["p"], s["m"]),
            "c": _whole(rng, s["n"], s["m"]),
        },
    ),
    Case(
        "reduction", total, total_liar, _total, _ONE,
        lambda rng, s: {"x": _whole(rng, s["n"]), "y": _whole(rng, 1)},
    ),
    Case(
        "ragged", rows, rows_liar, _rows, _BOTH,
        lambda rng, s: _csr(rng, s["n"], s["m"]),
    ),
    Case(
        "guarded", guarded, guarded_liar, _guarded, _ONE,
        lambda rng, s: {"x": _whole(rng, s["n"]), "y": _whole(rng, s["n"])},
    ),
)

# }}}

# {{{ the judge


def _copied(given: dict[str, Any]) -> dict[str, Any]:
    return {
        name: Rows(value.values.copy(), offsets=value.offsets.copy())
        if isinstance(value, Rows) else value.copy()
        for name, value in given.items()
    }


def _flat(given: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        name: value.values if isinstance(value, Rows) else value
        for name, value in given.items()
    }


def _run(call: Callable, given: dict[str, Any]) -> dict[str, np.ndarray]:
    """The arrays after the call, which may write no cell around any of them."""
    handed, rooms = {}, {}
    for name, value in given.items():
        rooms[name], inside = _padded(_flat({name: value})[name])
        handed[name] = (
            Rows(inside, offsets=value.offsets) if isinstance(value, Rows) else inside
        )
    call(**handed)
    for name, room in rooms.items():
        if (room[:MARGIN] != -7777).any() or (room[-MARGIN:] != -7777).any():
            raise _Outside(f"wrote outside {name}")
    return _flat(handed)


def compare(
    case: Case, call: Callable, seed: int = 0, *, within: float = 0.0
) -> int:
    """Run ``call`` at each size; how many it ran, the others being refused.

    Exact unless ``within`` allows that much of the largest value.
    """
    ran = 0
    for size in case.sizes:
        given = case.arguments(np.random.default_rng(seed), size)
        want = _copied(given)
        case.reference(**want)
        try:
            got = _run(call, given)
        except _Outside as error:
            raise WrongKernel(f"{case.name} at {size}: {error}") from None
        except Exception as error:
            if not stopped(error):
                raise
            continue
        ran += 1
        for name, value in _flat(want).items():
            slack = within * np.abs(value).max(initial=0.0)
            if not (np.abs(value - got[name]) <= slack).all():
                raise WrongKernel(
                    f"{case.name} at {size}: {name} is\n{got[name]}\n"
                    f"and should be\n{value}"
                )
    return ran


def judge(case: Case, propose: Callable[[], Any], within: float = 0.0) -> str:
    """``agrees`` or ``refused`` for what ``propose`` returns, or an error.

    An error that is no refusal of loopty's is raised, unless it is a known one: a
    search that falls over is a fault too.
    """
    try:
        made = propose()
        if made is None:
            return "refused"
        call = _built(made, None)
    except Exception as error:
        if not stopped(error):
            raise
        return "refused"
    return "agrees" if compare(case, call, within=within) else "refused"


# }}}

# {{{ the random proposer

#: Some are no size a loop can be split by, and one is larger than any loop here.
FACTORS = (-3, 0, 1, 2, 3, 4, 7, 8, 32)
TAGS = ("for", "omp", "simd", "unr", "ilp", "g.0", "l.0", "nonsense")

Move = Callable[[Any], Any]


def random_move(rng: random.Random) -> tuple[str, Move]:
    """One Schedule call on loops picked blindly when it is applied."""
    kind = rng.choice((
        "split", "split", "interchange", "parallel", "simd", "tag", "fuse",
        "skew", "unroll", "tile", "assume",
    ))
    width, other = rng.choice(FACTORS), rng.choice(FACTORS)
    tag, pick = rng.choice(TAGS), rng.randrange(1 << 30)

    def apply(s: Any) -> Any:
        here = random.Random(pick)
        loops = [loop for loop, _names in _active_loop_handles(s)]
        if not loops:
            return s
        a, b = here.choice(loops), here.choice(loops)
        if kind == "split":
            return s.split(a, width)
        if kind == "interchange":
            return s.interchange(a, b, accumulate=here.random() < 0.5)
        if kind == "parallel":
            return s.parallel(a)
        if kind == "simd":
            return s.simd(a)
        if kind == "tag":
            return s.tag({a: tag})
        if kind == "fuse":
            return s.fuse(a, b)
        if kind == "skew":
            return s.skew(a, by=b, factor=width)
        if kind == "unroll":
            return s.unroll(a)
        if kind == "tile":
            return s.tile((a, b), (width, other))
        # a promise about the sizes that nobody made
        size = here.choice(list(s.term.sizes))
        return s.assume(getattr(s._first_source.sizes, size) % 4 == 0)

    return f"{kind}({width}, {other}, {tag!r}, seed {pick})", apply


def random_moves(seed: int, count: int) -> Iterator[tuple[str, Move]]:
    """``count`` proposals, the same for the same seed."""
    rng = random.Random(seed)
    for _ in range(count):
        yield random_move(rng)


def as_legal(moves: Iterator[tuple[str, Move]] | list, seed: int = 0) -> list:
    """The moves as the list a search draws from, each said to be legal."""
    rng = random.Random(seed)
    out = []
    for name, move in moves:
        guard = rng.choice((None, Divisible("n", 2), RangeBound("n", lo=1, hi=9)))
        if guard is None:
            out.append(LegalMove(name, name, move, "tile"))
        else:
            out.append(LegalMove(
                name, name,
                lambda s, move=move, guard=guard: s.specialize_when(guard, move),
                "guarded_specialization", guard,
            ))
    return out


# }}}
