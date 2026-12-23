"""Special functions by mpmath, and accelerators on what they sum exactly."""

from __future__ import annotations

import math
from fractions import Fraction

import mpmath
import numpy as np

from loopty.derive import series as lib
from loopty.math import exp, log, pow, sqrt
from soundness.library import close, defines, run, sizes

mpmath.mp.dps = 40


def _at(kernel, reference, xs, within=1e-12, name="x") -> None:
    """The kernel of ``name`` against ``reference`` at 0, 1, 2 and all points."""
    for count in (0, 1, 2, len(xs)):
        x = np.array(xs[:count], float)
        got = run(kernel, **{name: x}, out=np.zeros(count))["out"]
        want = np.array([float(reference(mpmath.mpf(v))) for v in x])
        close(got / np.where(want == 0, 1, want), np.where(want == 0, 0, 1), within)


@defines("series.cf_kernel", "series.cf_kernel#2", "series.cf_kernel#3")
def continued_fractions() -> None:
    far = [2.0, 60.0, 3.5, 10.0]
    # the partial numerators 1/(x+1), 1/(x+1), ... of a fraction that has no name
    plain = lib.CFRecipe(
        name="plain", b0_fn=lambda x: x, a_fn=lambda j, x: 1.0, b_fn=lambda j, x: x,
    )
    _at(lib.continued_fraction(plain, steps=60).kernel,
        lambda x: (x + mpmath.sqrt(x * x + 4)) / 2, [1.5, 0.5, 9.0])
    _at(lib.continued_fraction(lib.exp1_cf(), steps=90).kernel, mpmath.e1, far)
    _at(lib.continued_fraction(lib.erfc_cf(), steps=80).kernel, mpmath.erfc, far[::2])
    _at(lib.continued_fraction(lib.incomplete_gamma_cf(3.5), steps=60).kernel,
        lambda x: mpmath.gammainc(3.5, x, regularized=True), [5.0, 30.0, 8.0])
    _at(lib.continued_fraction(lib.incomplete_beta_cf(2.5, 4.0), steps=60).kernel,
        lambda x: mpmath.betainc(2.5, 4, 0, x, regularized=True), [0.05, 0.4, 0.2])
    _at(lib.continued_fraction(lib.bessel_ratio_cf(5.0), steps=50).kernel,
        lambda x: mpmath.besselj(5, x) / mpmath.besselj(4, x), [0.5, 8.0, 1.5])
    for contraction in ("even", "odd"):
        _at(lib.continued_fraction(lib.exp1_cf(), steps=50, contraction=contraction)
            .kernel, mpmath.e1, far)
    # two terms at once, and nothing after them
    _at(lib.continued_fraction(lib.exp1_cf(), steps=1, contraction="even").kernel,
        lambda x: mpmath.exp(-x) / (x + 1 - 1 / (x + 3 - 4 / (x + 5))),
        [2.0, 7.0, 0.5])
    # one step only: E1(x) = exp(-x) / (x + 1 - 1 / (x + 3 - ...))
    _at(lib.continued_fraction(lib.exp1_cf(), steps=1).kernel,
        lambda x: mpmath.exp(-x) / (x + 1 - 1 / (x + 3)), [2.0, 7.0, 0.5])


def _values(coefficients, x, derivative: int = 0) -> Fraction:
    """A derivative of a polynomial, term by term."""
    return sum((
        Fraction(c) * math.perm(k, derivative) * Fraction(x) ** (k - derivative)
        for k, c in enumerate(coefficients) if k >= derivative
    ), Fraction(0))


@defines("series.econ_kernel")
def economized() -> None:
    coefficients = [1.0 / math.factorial(k) for k in range(19)]
    for low, high in ((-1.0, 1.0), (0.0, 2.0)):
        for mode in ("clenshaw", "horner"):
            made = lib.economize(coefficients, domain=(low, high), tol=1e-7,
                                 eval_mode=mode)
            assert made.metadata["degree_after"] < 14
            for n in (0, 1, 2, 60):
                x = np.linspace(low, high, n)
                got = run(made.kernel, x=x, out=np.zeros(n))["out"]
                close(got, [float(_values(coefficients, v)) for v in x], 1e-7)


@defines("series.horner_derivs_kernel")
def derivatives() -> None:
    for coefficients in ([2.5], [3.0, -2.0], [3.0, -2.0, 5.0, -0.5, 4.0, -1.0, 0.25]):
        for order in (0, 1, min(4, len(coefficients) - 1)):
            if order >= len(coefficients):
                continue
            knl = lib.horner_with_derivs(coefficients, order=order).kernel
            for n, rng in sizes(5):
                x = rng.integers(-12, 13, n) / 4
                got = run(knl, x=x, out=np.zeros((n, order + 1)))["out"]
                want = [[float(_values(coefficients, v, k)) for k in range(order + 1)]
                        for v in x]
                close(got, np.reshape(want, (n, order + 1)), 1e-13)


@defines("series.accel_kernel", "series.accel_kernel#2")
def accelerated() -> None:
    def limit(method, sequence, want, within, **given) -> None:
        made = lib.accelerate(method, n_terms=len(sequence), **given).kernel
        for n in (0, 1, 2, 4):
            rows = np.array([[(row + 1) * v for v in sequence] for row in range(n)])
            got = run(made, seq=rows.reshape(n, len(sequence)), out=np.zeros(n))["out"]
            close(got, [(row + 1) * want for row in range(n)], within)

    def steps(*geometric):
        count = 2 * len(geometric) + 1
        return [3.0 + sum(c * r**k for c, r in geometric) for k in range(count)]

    # both are exact on a limit and as many geometric tails as they take off
    limit("aitken", steps((1.5, 0.5)), 3.0, 1e-12, input_kind="partial_sums")
    limit("wynn", steps((1.5, 0.5)), 3.0, 1e-12, input_kind="partial_sums")
    limit("wynn", steps((1.5, 0.5), (2.0, -0.25)), 3.0, 1e-10,
          input_kind="partial_sums")
    # and this one on powers of the step
    halves = [3 + 2 * 0.25**k - 5 * 0.25 ** (2 * k) for k in range(3)]
    limit("richardson", halves, 3.0, 1e-12, input_kind="partial_sums", ratio=2.0,
          power=2)
    alternating = [(-1) ** k / (k + 1) for k in range(24)]
    limit("euler", alternating, math.log(2), 1e-10, input_kind="terms")
    limit("levin_u", [1 / (k + 1) ** 2 for k in range(12)], math.pi**2 / 6, 1e-9,
          input_kind="terms")
    made = lib.accelerate(
        "euler", n_terms=24,
        term_fn=lambda k, x: (-1.0) ** int(k) * x ** (int(k) + 1) / (k + 1.0),
    )
    _at(made.kernel, mpmath.log1p, [0.2, 1.0, 0.5], 1e-10)


@defines("series.stitched_kernel", "series.reg_k")
def stitched() -> None:
    points = [1.0, 1e-5, 0.999999, 1.000001, 5.0, 37.999, 38.0, 39.0, 90.0]
    made = lib.derive_exp1_stitched(domain=(1e-6, 100.0), tol=1e-13, mode="fast_path")
    _at(made.kernel, mpmath.e1, points)
    pieces = made.metadata["regime_kernels"].values()
    for (low, high, _name), piece in zip(made.metadata["regimes"], pieces, strict=True):
        _at(piece, mpmath.e1, [low, (low + high) / 2, high, (low * high) ** 0.5])
    made = lib.derive_erfc_stitched(domain=(0.0, 20.0), tol=1e-13)
    _at(made.kernel, mpmath.erfc, [0.0, 1.5, 0.3, 1.6, 6.5, 7.0, 20.0])


@defines("series.olver_kernel", "series.olver_kernel#2")
def minimal_solutions() -> None:
    points = [2.404825557695773, 0.5, 1.0, 4.0]
    for top in (1, 2, 20):  # an order of 0 is refused
        for made, reference in (
            (lib.bessel_j_olver(max_order=top, domain=(0.5, 5.0)), mpmath.besselj),
            (lib.spherical_bessel_i_olver(max_order=top, domain=(0.5, 5.0)),
             lambda k, x: mpmath.sqrt(mpmath.pi / x / 2) * mpmath.besseli(k + 0.5, x)),
        ):
            for n in (0, 1, 2, 4):
                x = np.array(points[:n])
                got = run(made.kernel, x=x, out=np.zeros((n, top + 1)))["out"]
                want = [[float(reference(k, v)) for k in range(top + 1)] for v in x]
                close(got, np.reshape(want, (n, top + 1)), 1e-12)


@defines("series.agm_kernel", "series.agm_kernel#2")
def means() -> None:
    _at(lib.agm_reduce(steps=6, ellipk=True, max_ratio=1e3).kernel, mpmath.ellipk,
        [0.0, 0.99, 0.5, 0.01, 0.9999], name="m")
    knl = lib.agm_reduce(steps=6, ellipk=False).kernel
    a, b = np.array([1.0, 2.0, 5.0, 3.0]), np.array([2**0.5, 1.0, 0.5, 3.0])
    for n in (0, 1, 2, 4):
        got = run(knl, a0=a[:n], b0=b[:n], out=np.zeros(n))["out"]
        close(got, [float(mpmath.agm(x, y)) for x, y in zip(a[:n], b[:n], strict=True)],
              1e-14)


@defines("series.rf_kernel")
def carlson() -> None:
    knl = lib.carlson_rf(steps=6, max_ratio=1e4).kernel
    corners = np.array([[4.0, 4, 4], [1, 2, 0], [0, 1, 2], [0.5, 1, 7], [0, 1e-3, 1]])
    for n in (0, 1, 2, 5):
        x, y, z = (np.ascontiguousarray(corners[:n, d]) for d in range(3))
        got = run(knl, x=x, y=y, z=z, out=np.zeros(n))["out"]
        close(got, [float(mpmath.elliprf(*row)) for row in corners[:n]], 1e-13)


def fourier(x) -> np.ndarray:
    """The transform by its sum."""
    n = len(x)
    at = np.outer(np.arange(n), np.arange(n)) % max(n, 1)
    return np.exp(-2j * np.pi * at / max(n, 1)) @ np.asarray(x, complex)


@defines("series.pack_kernel", "series.unpack_kernel", "series.pack_kernel#2",
         "series.unpack_kernel#2")
def real_transforms() -> None:
    half, both = lib.real_fft_pack().metadata, lib.two_real_fft().metadata
    for m, rng in sizes(5, 16):
        f, g = rng.uniform(-1, 1, 2 * m), rng.uniform(-1, 1, 2 * m)
        if m:
            packed = run(half["pack_kernel"], f=f, h_re=np.zeros(m), h_im=np.zeros(m))
            H = fourier(packed["h_re"] + 1j * packed["h_im"])
            got = run(half["unpack_kernel"], H_re=H.real.copy(), H_im=H.imag.copy(),
                      F_re=np.zeros(m + 1), F_im=np.zeros(m + 1))
            close(got["F_re"] + 1j * got["F_im"], fourier(f)[: m + 1], 1e-13)
        f, g = f[:m], g[:m]
        packed = run(both["pack_kernel"], f=f, g=g, h_re=np.zeros(m), h_im=np.zeros(m))
        H = fourier(packed["h_re"] + 1j * packed["h_im"])
        out = {name: np.zeros(m) for name in ("F_re", "F_im", "G_re", "G_im")}
        got = run(both["unpack_kernel"], H_re=H.real.copy(), H_im=H.imag.copy(), **out)
        close(got["F_re"] + 1j * got["F_im"], fourier(f), 1e-13)
        close(got["G_re"] + 1j * got["G_im"], fourier(g), 1e-13)


@defines("series.de_kernel", "series.de_kernel#2", "series.de_kernel#3",
         "series.de_kernel#4")
def double_exponential() -> None:
    def tables(made, *names):
        return {f"{name[0] if name in 'xw' else name}_nodes": made.metadata[key]
                for name, key in names}

    ends = (("w", "weights"), ("dl", "d_lo"), ("dh", "d_hi"))
    inner = (("x", "nodes"), ("w", "weights"))
    p = np.array([0.5, 1.0, 0.75, 3.5])

    # 1 / sqrt(1 - x**2) over (-1, 1), and log(x) / sqrt(x) over (0, 1)
    made = lib.de_quadrature(lambda x, low, high: 1.0 / sqrt(low * high),
                             pass_distances=True)
    close(run(made.kernel, **tables(made, *ends), out=np.zeros(1))["out"], [math.pi],
          1e-12)
    made = lib.de_quadrature(lambda x: log(x) / sqrt(x), domain=(0.0, 1.0))
    close(run(made.kernel, **tables(made, *inner), out=np.zeros(1))["out"], [-4.0],
          1e-12)
    made = lib.de_quadrature(lambda x, p: pow(x, p - 1.0), domain=(0.0, 1.0),
                             batched=True)
    for n in (0, 1, 2, 4):
        got = run(made.kernel, params=p[:n], **tables(made, *inner), out=np.zeros(n))
        close(got["out"], 1 / p[:n], 1e-12)
    # the beta function of (p, 1/2), singular at both ends
    made = lib.de_quadrature(
        lambda x, low, high, p: pow(low, p - 1.0) / sqrt(high) * exp(0.0 * x),
        domain=(0.0, 1.0), batched=True, pass_distances=True)
    for n in (0, 1, 2, 4):
        got = run(made.kernel, params=p[:n], **tables(made, *ends), out=np.zeros(n))
        close(got["out"], [float(mpmath.beta(v, 0.5)) for v in p[:n]], 1e-11)

