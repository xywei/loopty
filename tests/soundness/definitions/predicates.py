"""Signs in fractions, polynomials by their coefficients, integrals by mpmath."""

from __future__ import annotations

import bisect
import itertools
from fractions import Fraction

import mpmath
import numpy as np

from loopty.derive import predicates as lib
from soundness.library import close, defines, run, sizes


def _derived(made, **given) -> dict:
    """A run with the tables the derivation goes with, and its second stage."""
    given = {**made.bound_args, **given}
    after = run(made.kernel, **given)
    if made.post_hook is not None:
        made.post_hook({**given, **after})
    return after


# {{{ signs


def _det(rows) -> Fraction:
    """The determinant, by its first row."""
    if not rows:
        return Fraction(1)
    return sum(
        (-1) ** k * x * _det([[*row[:k], *row[k + 1:]] for row in rows[1:]])
        for k, x in enumerate(rows[0])
    )


def _near(rng, n: int, dim: int, points: int) -> np.ndarray:
    """Points on a coarse grid, some moved by a few units in the last place."""
    x = rng.integers(-3, 4, (n, points, dim)).astype(float) + 7.0
    nudge = rng.integers(-2, 3, x.shape) * (rng.random(x.shape) < 0.3)
    return x + nudge * np.spacing(x)


def _signs(name: str, dim: int, lifted: bool, n: int, seed: int) -> None:
    points = dim + 1 + lifted
    x = _near(np.random.default_rng(seed), n, dim, points)
    given = {
        f"{'abcde'[p]}{'xyz'[d]}": x[:, p, d]
        for p in range(points) for d in range(dim)
    }
    got = _derived(lib.shewchuk_predicate(name), **given, out=np.full(n, 9.0))["out"]
    for row, value in zip(x, got, strict=True):
        exact = [[Fraction(v) for v in point] for point in row]
        last = exact[-1]
        rows = [[a - b for a, b in zip(p, last, strict=True)] for p in exact[:-1]]
        if lifted:
            rows = [[*r, sum(v * v for v in r)] for r in rows]
        want = _det(rows)
        assert np.sign(value) == (want > 0) - (want < 0), f"{row}: {value}, {want}"


@defines("predicates.shewchuk_orient2d_kernel", "predicates.shewchuk_orient3d_kernel",
         "predicates.shewchuk_incircle_kernel", "predicates.shewchuk_insphere_kernel")
def sides() -> None:
    for n in (0, 1, 2, 200):
        _signs("orient2d", 2, False, n, 1)
        _signs("orient3d", 3, False, n, 2)
        _signs("incircle", 2, True, n, 3)
        _signs("insphere", 3, True, n, 4)


@defines("predicates.shewchuk_det2_kernel", "predicates.shewchuk_det3_kernel")
def determinants() -> None:
    for dim in (2, 3):
        for n, rng in sizes(200):
            m = _near(rng, n, dim, dim) - 7.0
            m += rng.integers(-1, 2, m.shape) * 1e-16
            got = _derived(lib.shewchuk_predicate("det", dim=dim), m=m,
                           out=np.full(n, 9.0))["out"]
            for rows, value in zip(m, got, strict=True):
                want = _det([[Fraction(v) for v in row] for row in rows])
                assert np.sign(value) == (want > 0) - (want < 0), f"{rows}: {value}"


# }}}


# {{{ orthogonal polynomials


def _legendre(k: int) -> np.polynomial.Polynomial:
    """Rodrigues' formula."""
    base = np.polynomial.Polynomial([-1.0, 0.0, 1.0]) ** k
    for j in range(1, k + 1):
        base = base.deriv() / (2 * j)
    return base


@defines("predicates.cd_closed_form_kernel", "predicates.cd_self_contained_kernel")
def christoffel_darboux() -> None:
    for degree in (0, 1, 2, 7):
        here, following = _legendre(degree), _legendre(degree + 1)
        for m, rng in sizes(12):
            x, y = rng.uniform(-1, 1, (2, m))
            y[::3] = x[::3]
            want = [
                sum((2 * k + 1) / 2 * _legendre(k)(a) * _legendre(k)(b)
                    for k in range(degree + 1))
                for a, b in zip(x, y, strict=True)
            ]
            values = {
                f"{name}_{at}": poly(point)
                for at, point in (("x", x), ("y", y))
                for name, poly in (("pn", here), ("pn1", following),
                                   ("dpn", here.deriv()), ("dpn1", following.deriv()))
            }
            made = lib.christoffel_darboux("legendre", degree=degree)
            close(_derived(made, x=x, y=y, out=np.zeros(m), **values)["out"],
                  np.array(want), 1e-8)
            made = lib.christoffel_darboux(
                "legendre", degree=degree, mode="self_contained")
            close(_derived(made, x=x, y=y, out=np.zeros(m))["out"], np.array(want),
                  1e-8)


@defines("predicates.golub_welsch_quad_kernel")
def gauss() -> None:
    for n in (1, 2, 9):
        made = lib.golub_welsch("legendre", n=n)
        nodes = made.aux["nodes"]
        for b in (0, 1, 2, 2 * n):
            powers = np.array([nodes**k for k in range(b)]).reshape(b, n)
            got = _derived(made, fvals=powers, out=np.zeros(b))["out"]
            close(got, np.array([2 / (k + 1) * (k % 2 == 0) for k in range(b)]), 1e-13)


@defines("predicates.barycentric_eval_kernel")
def interpolation() -> None:
    made = lib.barycentric_interp()
    for n, rng in sizes(8):
        nodes = np.sort(rng.uniform(-1, 1, n)) + np.arange(n)
        weights = np.array([
            1 / np.prod([t - s for s in nodes if s != t]) for t in nodes])
        values = rng.uniform(-1, 1, n)
        for m in (0, 1, 2, 15):
            xq = rng.uniform(0, max(n - 1, 1), m)
            xq[:n] = nodes[:m]
            # Lagrange's form
            want = [
                sum(v * np.prod([(x - s) / (t - s) for s in nodes if s != t])
                    for t, v in zip(nodes, values, strict=True)) for x in xq
            ]
            got = run(made.kernel, nodes=nodes, weights=weights, values=values, xq=xq,
                      out=np.zeros(m))["out"]
            close(got, np.array(want, float), 1e-9)


# }}}


@defines("predicates.hmm_forward_prob_kernel")
def paths() -> None:
    # the sum over every path of states
    for s in (0, 1, 2, 3):
        for t, rng in sizes(5):
            pi, trans = rng.random(s), rng.random((s, s))
            emit = rng.random((t, s))
            got = run(lib._hmm_forward_prob_kernel, pi=pi, trans=trans, emit=emit,
                      alpha=np.zeros((t, s)))["alpha"]
            want = np.zeros((t, s))
            for step in range(t):
                for path in itertools.product(range(s), repeat=step + 1):
                    chance = pi[path[0]] * emit[0, path[0]]
                    for k in range(step):
                        chance *= trans[path[k], path[k + 1]] * emit[k + 1, path[k + 1]]
                    want[step, path[-1]] += chance
            close(got, want)


@defines("predicates.householder_qr_lsq_kernel", "predicates.tikhonov_qr_lsq_kernel")
def least_squares() -> None:
    # at the minimum the residual is orthogonal to every column
    for n, rng in sizes(4):
        for m in (n, n + 1, n + 9):
            a, b = rng.uniform(-1, 1, (m, n)), rng.uniform(-1, 1, m)
            x = run(lib._householder_qr_lsq_kernel, a=a, b=b, x=np.zeros(n))["x"]
            close(a.T @ (a @ x - b), np.zeros(n))
            for p in (0, 1, n):
                left = rng.uniform(-1, 1, (p, n))
                x = run(lib._tikhonov_qr_lsq_kernel, a=a, reg_l=left, b=b,
                        sqrt_lam=0.7, x=np.zeros(n))["x"]
                close(a.T @ (a @ x - b) + 0.49 * left.T @ (left @ x), np.zeros(n))


@defines("predicates.singular_sub_log_kernel",
         "predicates.singular_sub_inv_sqrt_kernel",
         "predicates.singular_sub_power_kernel", "predicates.singular_sub_custom_kernel")
def singular_integrals() -> None:
    kinds = {"log": mpmath.log, "inv_sqrt": lambda r: 1 / mpmath.sqrt(r),
             "power": lambda r: r ** mpmath.mpf(-0.3)}
    low, high = -0.5, 1.5
    for kind, function in kinds.items():
        made = lib.singularity_subtract(
            kernel_kind=kind, interval=(low, high), power_alpha=0.3)
        for n, _rng in sizes(5):
            nodes, weights = np.polynomial.legendre.leggauss(n) if n else np.zeros((2, 0))
            x, w = 0.5 + nodes, weights
            # with u constant only the integral of the singular function is left
            whole = [
                float(mpmath.quad(lambda t: function(t), [0, at - low])  # noqa: B023
                      + mpmath.quad(lambda t: function(t), [0, high - at]))  # noqa: B023
                for at in map(mpmath.mpf, x)
            ]
            got = _derived(made, x=x, w=w, u=np.full(n, 2.0), out=np.zeros(n))["out"]
            close(got, 2 * np.array(whole), 1e-6)
            # and in general the rule for the difference is added
            u = np.cos(x)
            sums = [
                sum(float(function(abs(mpmath.mpf(x[i]) - x[j]))) * (u[j] - u[i]) * w[j]
                    for j in range(n) if j != i) for i in range(n)
            ]
            got = _derived(made, x=x, w=w, u=u, out=np.zeros(n))["out"]
            close(got, np.array(sums) + u * np.array(whole), 1e-6)
            matrix = np.array([
                [float(function(abs(a - b))) if a != b else 1e30 for b in x] for a in x
            ]).reshape(n, n)
            got = run(lib._singular_sub_custom_kernel, k_mat=matrix, w=w, u=u,
                      moment=np.array(whole), out=np.zeros(n))["out"]
            close(got, np.array(sums) + u * np.array(whole), 1e-6)


@defines("predicates.branchless_bsearch_le_kernel",
         "predicates.branchless_bsearch_lt_kernel")
def search() -> None:
    for side, find in (("right", bisect.bisect_right), ("left", bisect.bisect_left)):
        for n in (1, 2, 3, 7, 8, 12):
            made = lib.branchless_bsearch(size=n, side=side)
            for m, rng in sizes(40):
                table = np.sort(rng.integers(0, 9, n)).astype(float)
                queries = rng.integers(-2, 22, m) / 2
                got = _derived(made, table=table, queries=queries,
                               out=np.zeros(m, np.int64))["out"]
                # the last entry not above the query, or the first of all
                want = [max(find(list(table), q) - 1, 0) for q in queries]
                close(got, np.array(want, np.int64))
