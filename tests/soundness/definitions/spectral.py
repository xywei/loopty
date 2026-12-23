"""Transforms by their sums, special functions and lattice sums by mpmath."""

from __future__ import annotations

import math

import mpmath
import numpy as np
from numpy.polynomial import chebyshev

from loopty.derive import spectral as lib
from soundness.definitions.series import fourier
from soundness.library import close, defines, run, sizes


def _pointwise(kernel, reference, within=1e-12, **given) -> None:
    """Lists of arguments, and scalars and tables the reference does not see."""
    arrays = {
        name: np.array(v, float) for name, v in given.items() if isinstance(v, list)
    }
    rest = {name: v for name, v in given.items() if name not in arrays}
    whole = len(next(iter(arrays.values())))
    for count in (0, 1, 2, whole):
        some = {name: value[:count] for name, value in arrays.items()}
        got = run(kernel, **some, **rest, out=np.zeros(count))["out"]
        want = np.array([
            float(reference(*map(mpmath.mpf, row)))
            for row in zip(*some.values(), strict=True)
        ])
        scale = np.maximum(np.abs(want), 1e-300)
        close(got / scale, want / scale, within)


# {{{ lattice sums


@defines("spectral.jacobi_theta3_modular_kernel")
def theta() -> None:
    _pointwise(
        lib._jacobi_theta3_modular_kernel,
        lambda z, t: mpmath.jtheta(3, mpmath.pi * z, mpmath.exp(-mpmath.pi * t)),
        z=[0.25, 0.0, 0.37, -0.15, 0.5, 1.7], t=[0.05, 0.02, 0.5, 1.0, 3.0, 0.99],
        num_terms=5,
    )


@defines("spectral.ewald_1d_gaussian_kernel")
def periodic_gaussian() -> None:
    _pointwise(
        lib._ewald_1d_gaussian_kernel,
        lambda r, s: mpmath.fsum(
            mpmath.exp(-s * (r + 2 * n) ** 2) for n in range(-40, 41)),
        r=[0.3, 0.0, -0.7, 1.2, 5.0], sigma=[0.05, 0.5, 2.0, 8.0, 0.785],
        box_length=2.0, num_terms=5,
    )


@defines("spectral.ewald_3d_coulomb_kernel")
def madelung() -> None:
    def potential(places, charges, side, alpha=2.2, n_cut=2, k_cut=6):
        n = len(places)
        return run(
            lib._ewald_3d_coulomb_kernel, interpreted=False,
            pos=np.reshape(places, (n, 3)).astype(float), q=np.array(charges, float),
            box_length=side, alpha=alpha / side * 2, n_cut=n_cut, k_cut=k_cut,
            phi=np.zeros(n))["phi"]

    close(potential([], [], 2.0), np.zeros(0))
    close(potential([(0, 0, 0)], [0.0], 2.0), [0.0])
    # the constants of caesium chloride and of rock salt, for the nearest distance
    salt = [(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1),
            (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
    signs = np.array([1] * 4 + [-1] * 4)
    for side in (2.0, 3.0):
        got = potential([(0, 0, 0), (side / 2,) * 3], [1, -1], side)
        close(got, np.array([-1, 1]) * 1.76267477307099 / (side * 3**0.5 / 2), 1e-9)
        got = potential(np.array(salt) * side / 2, signs, side)
        close(got, -signs * 1.74756459463318 / (side / 2), 1e-9)


# }}}


# {{{ special functions


@defines("spectral.kummer_first_kernel")
def confluent() -> None:
    _pointwise(lib._kummer_first_kernel, lambda z: mpmath.hyp1f1(1.5, 4, z),
               z=[-30.0, 0.5, 0.0, -1.0, 5.0], a=1.5, b=4.0, max_terms=120)


@defines("spectral.hypergeom_pfaff_kernel", "spectral.hypergeom_euler_kernel",
         "spectral.hypergeom_mobius_kernel")
def hypergeometric() -> None:
    a, b, c = 0.4, 0.7, 1.8
    for kernel, z in (
        (lib._hypergeom_pfaff_kernel, [-0.8, 0.2, 0.0, 0.45]),
        (lib._hypergeom_euler_kernel, [-0.4, 0.25, 0.0, 0.45]),
        (lib._hypergeom_mobius_kernel, [-3.0, 0.92, 0.0, -0.8, 0.25, 0.75]),
    ):
        _pointwise(kernel, lambda z: mpmath.hyp2f1(a, b, c, z),
                   z=z, a=a, b=b, c=c, max_terms=120)


@defines("spectral.gamma_reflection_kernel", "spectral.gamma_duplication_kernel")
def gamma() -> None:
    _pointwise(lib._gamma_reflection_kernel, mpmath.gamma,
               z=[-2.3, 1.0, 0.25, 1.5, 4.2, 20.0])
    _pointwise(lib._gamma_duplication_kernel, lambda z: mpmath.gamma(2 * z),
               z=[0.3, 2.6, 0.7, 1.4])


@defines("spectral.erfcx_scaled_kernel", "spectral.bessel_i0e_scaled_kernel")
def scaled() -> None:
    x = [0.5, 1000.0, 3.0, 10.0, 0.0, 4.0, 4.001, 15.0, 15.001]
    _pointwise(lib._erfcx_scaled_kernel,
               lambda x: mpmath.exp(x * x) * mpmath.erfc(x), x=x)
    # just above 15 its asymptotic series ends at a term of 4e-12
    _pointwise(lib._bessel_i0e_scaled_kernel,
               lambda x: mpmath.exp(-abs(x)) * mpmath.besseli(0, x),
               x=[*x, -3.0], series_terms=40, within=1e-11)


@defines("spectral.euler_maclaurin_zeta_kernel", "spectral.boole_alternating_kernel",
         "spectral.euler_maclaurin_harmonic_kernel")
def sums() -> None:
    s, a = [2.0, 3.5, 4.0, 2.5], [1.0, 0.5, 2.0, 7.0]
    _pointwise(lib._euler_maclaurin_zeta_kernel, mpmath.zeta, s=s, a=a, cutoff=16,
               coeffs=lib.euler_maclaurin(mode="zeta", order=6).auxiliary["coeffs"])
    _pointwise(
        lib._boole_alternating_kernel,
        lambda s, a: (mpmath.zeta(s, a / 2) - mpmath.zeta(s, (a + 1) / 2)) / 2**s,
        s=s, a=a, even_cutoff=16,
        coeffs=lib.euler_maclaurin(mode="boole_alternating", order=6)
        .auxiliary["coeffs"])
    _pointwise(lib._euler_maclaurin_harmonic_kernel, mpmath.harmonic,
               n_vals=[20.0, 1000.0, 50.0],
               coeffs=lib.euler_maclaurin(mode="harmonic", order=6)
               .auxiliary["coeffs"])


# }}}


# {{{ transforms


@defines("spectral.makhoul_dct2_kernel", "spectral.makhoul_dst2_kernel")
def cosines_and_sines() -> None:
    for bits in (0, 1, 2, 5):
        n = 2**bits
        x = np.random.default_rng(n).uniform(-1, 1, n)
        row, col = np.arange(n)[:, None], 2 * np.arange(n) + 1
        for kernel, table in (
            (lib._makhoul_dct2_kernel, np.cos(np.pi * row * col / (2 * n))),
            (lib._makhoul_dst2_kernel, np.sin(np.pi * (row + 1) * col / (2 * n))),
        ):
            got = run(kernel, x=x, log2_n=bits, out=np.zeros(n))["out"]
            close(got, 2 * table @ x, 1e-13)


def _complex(kernel, x, **given) -> np.ndarray:
    got = run(kernel, x_re=x.real.copy(), x_im=x.imag.copy(), **given,
              out_re=np.zeros(len(x)), out_im=np.zeros(len(x)))
    return got["out_re"] + 1j * got["out_im"]


def _numbers(n: int) -> np.ndarray:
    rng = np.random.default_rng(n)
    return rng.uniform(-1, 1, n) + 1j * rng.uniform(-1, 1, n)


@defines("spectral.radix2_fft_kernel", "spectral.bitrev_load_complex_kernel",
         "spectral.radix2_stage_kernel")
def powers_of_two() -> None:
    for bits in (0, 1, 2, 5):
        n = 2**bits
        x = _numbers(n)
        close(_complex(lib._radix2_fft_kernel, x, log2_n=bits, inverse=0), fourier(x),
              1e-13)
        close(_complex(lib._radix2_fft_kernel, fourier(x), log2_n=bits, inverse=1), x,
              1e-13)
        order = [int(format(i, f"0{bits}b")[::-1], 2) if bits else 0 for i in range(n)]
        close(_complex(lib._bitrev_load_complex_kernel, x, log2_n=bits), x[order], 0)
    # a stage joins the transforms of the even and of the odd ones, group by group
    for half, groups in ((1, 0), (1, 1), (1, 2), (4, 3)):
        parts = [_numbers(2 * half) * (g + 1) for g in range(groups)]
        joined = [np.concatenate([fourier(y[0::2]), fourier(y[1::2])]) for y in parts]
        x = np.concatenate([*joined, np.zeros(0)])
        got = run(lib._radix2_stage_kernel, re_in=x.real.copy(), im_in=x.imag.copy(),
                  half_span=half, num_groups=groups, sgn=-1.0,
                  re_out=np.zeros(len(x)), im_out=np.zeros(len(x)))
        want = np.concatenate([*map(fourier, parts), np.zeros(0)])
        close(got["re_out"] + 1j * got["im_out"], want, 1e-13)


@defines("spectral.bluestein_chirp_prep_kernel",
         "spectral.bluestein_chirp_finish_kernel",
         "spectral.complex_pointwise_mul_kernel")
def any_length() -> None:
    for n in (0, 1, 2, 7):
        m, x = max(2 * n - 1, 1) + 2, _numbers(n)
        ready = run(lib._bluestein_chirp_prep_kernel, x_re=x.real.copy(),
                    x_im=x.imag.copy(),
                    **{name: np.zeros(m) for name in ("a_re", "a_im", "b_re", "b_im")})
        a, b = (fourier(ready[f"{p}_re"] + 1j * ready[f"{p}_im"]) for p in "ab")
        got = run(lib._complex_pointwise_mul_kernel, a_re=a.real.copy(),
                  a_im=a.imag.copy(), b_re=b.real.copy(), b_im=b.imag.copy(),
                  c_re=np.zeros(m), c_im=np.zeros(m))
        c = got["c_re"] + 1j * got["c_im"]
        close(c, a * b, 1e-14)
        c = np.conj(fourier(np.conj(c))) / m
        got = run(lib._bluestein_chirp_finish_kernel, c_re=c.real.copy(),
                  c_im=c.imag.copy(), out_re=np.zeros(n), out_im=np.zeros(n))
        close(got["out_re"] + 1j * got["out_im"], fourier(x), 1e-12)


# }}}


# {{{ wavelets

_R2, _R3 = math.sqrt(2), math.sqrt(3)
#: For each family the two filters with the place of their first entry: ``s[i]`` is
#: the sum of ``low[k] * x[2 * i + first + k]``, on a circle.
_FILTERS = {
    "haar": ((0, [1 / _R2, 1 / _R2]), (0, [-1 / _R2, 1 / _R2])),
    "cdf53": ((-2, [-1 / 8, 1 / 4, 3 / 4, 1 / 4, -1 / 8]), (0, [-1 / 2, 1, -1 / 2])),
    "db2": (
        (0, [(1 + _R3) / 4 / _R2, (3 + _R3) / 4 / _R2, (3 - _R3) / 4 / _R2,
             (1 - _R3) / 4 / _R2]),
        (-2, [(_R3 - 1) / 4 / _R2, (3 - _R3) / 4 / _R2, -(3 + _R3) / 4 / _R2,
              (1 + _R3) / 4 / _R2]),
    ),
    "cdf97": (
        (-4, [_R2 * v for v in (
            0.026748757410810, -0.016864118442875, -0.078223266528988,
            0.266864118442872, 0.602949018236358, 0.266864118442872,
            -0.078223266528988, -0.016864118442875, 0.026748757410810)]),
        (-2, [v / _R2 for v in (
            0.091271763114250, -0.057543526228500, -0.591271763114247,
            1.115087052456994, -0.591271763114247, -0.057543526228500,
            0.091271763114250)]),
    ),
}


@defines("spectral.haar_lift_fwd", "spectral.haar_lift_inv",
         "spectral.cdf53_real_lift_fwd", "spectral.cdf53_real_lift_inv",
         "spectral.db2_lift_fwd", "spectral.db2_lift_inv",
         "spectral.cdf97_lift_fwd", "spectral.cdf97_lift_inv")
def filters() -> None:
    for family, filters in _FILTERS.items():
        made = lib.wavelet_lifting(family=family)
        for half, rng in sizes(8):
            x = rng.uniform(-1, 1, 2 * half)
            got = run(made.kernel, x=x, s=np.zeros(half), d=np.zeros(half))
            for name, (first, taps) in zip("sd", filters, strict=True):
                want = [sum(tap * x[(2 * i + first + k) % (2 * half)]
                            for k, tap in enumerate(taps)) for i in range(half)]
                close(got[name], want, 1e-12)
            back = run(made.auxiliary["inverse_kernel"], s=got["s"], d=got["d"],
                       x=np.zeros(2 * half))["x"]
            close(back, x, 1e-13)


@defines("spectral.cdf53_int_lift_fwd", "spectral.cdf53_int_lift_inv")
def whole_numbers() -> None:
    """Nothing is lost, and the numbers are those of the filters but for rounding."""
    made = lib.wavelet_lifting(family="cdf53", integer=True)
    for half, rng in sizes(8):
        x = rng.integers(-1000, 1000, 2 * half)
        none = np.zeros(half, np.int64)
        got = run(made.kernel, x=x, s=none, d=none)
        back = run(made.auxiliary["inverse_kernel"], s=got["s"], d=got["d"],
                   x=np.zeros(2 * half, np.int64))["x"]
        close(back, x)
        for name, (first, taps) in zip("sd", _FILTERS["cdf53"], strict=True):
            for i in range(half):
                exact = sum(tap * int(x[(2 * i + first + k) % (2 * half)])
                            for k, tap in enumerate(taps))
                assert abs(got[name][i] - exact) <= 1


# }}}


# {{{ quadrature


@defines("spectral.filon_clenshaw_curtis_kernel")
def filon() -> None:
    """Exact for a polynomial the nodes determine, at any frequency."""
    for m in (4, 5, 16):
        nodes = lib.oscillatory_quadrature(
            method="filon_cc", num_nodes=m).auxiliary["nodes_ref"]
        low, high = 0.5, 2.0
        x = (low + high) / 2 + (high - low) / 2 * nodes
        for omega in (0.0, 0.3, 7.0, 1000.0):
            got = run(lib._filon_clenshaw_curtis_kernel, f_re=x**3 - x, f_im=2 - x**2,
                      a=low, b=high, omega=omega, out_re=np.zeros(1),
                      out_im=np.zeros(1))
            want = mpmath.quad(
                lambda t, w=omega: (t**3 - t + 2j - 1j * t * t) * mpmath.expj(w * t),
                mpmath.linspace(low, high, 2 + int(omega)))
            close(got["out_re"][0] + 1j * got["out_im"][0], complex(want), 1e-11)


@defines("spectral.levin_collocation_kernel")
def levin() -> None:
    """The integral of ``(p exp(i w g))'`` is the difference at the ends."""
    for m in (4, 9, 16):
        made = lib.oscillatory_quadrature(method="levin", num_nodes=m).auxiliary
        x = 0.5 + 0.5 * made["nodes_ref"]
        for omega in (10.0, 100.0, 3000.0):
            # p = x**2 - 1/2 and g = x + 0.3 x**2
            slope = 1 + 0.6 * x
            got = run(
                lib._levin_collocation_kernel, D_ref=made["diff_matrix"], f_re=2 * x,
                f_im=omega * slope * (x * x - 0.5), g_vals=x + 0.3 * x * x,
                gp_vals=slope, a=0.0, b=1.0, omega=omega, out_re=np.zeros(1),
                out_im=np.zeros(1), interpreted=False)
            want = 0.5 * np.exp(1.3j * omega) + 0.5
            close(got["out_re"][0] + 1j * got["out_im"][0], want, 1e-10)
    # the rule's own nodes and matrix: x**3 has the derivative 3 x**2
    nodes = made["nodes_ref"]
    close(made["diff_matrix"] @ nodes**3, 3 * nodes**2, 1e-11)
    assert abs(chebyshev.chebval(nodes[1], [0] * (m - 1) + [1])) > 1 - 1e-12


# }}}


# {{{ addition theorems and symbols


@defines("spectral.legendre_3d_multipole_kernel", "spectral.graf_2d_multipole_kernel")
def separated() -> None:
    far = lib.addition_theorem_factor(theorem="legendre_3d", order=16,
                                      separation_ratio=0.4)
    flat = lib.addition_theorem_factor(theorem="graf_2d", order=14, max_kr=3.0)
    for sources, targets in ((0, 2), (1, 0), (1, 1), (2, 1), (12, 7)):
        rng = np.random.default_rng(sources + 100 * targets)
        q = rng.uniform(-1, 1, sources)
        src = rng.uniform(-0.3, 0.3, (sources, 3))
        tgt = rng.uniform(1.5, 2.5, (targets, 3))
        tgt *= rng.choice([-1.0, 1.0], tgt.shape)
        got = run(far.kernel, src=src, q=q, tgt=tgt, phi=np.zeros(targets),
                  norm_table=far.auxiliary["norm_table"])["phi"]
        close(got, (1 / np.linalg.norm(tgt[:, None] - src[None], axis=2)) @ q, 1e-10)
        src = rng.uniform(-0.5, 0.5, (sources, 2))
        tgt = rng.uniform(-0.8, 0.8, (targets, 2))
        got = run(flat.kernel, src=src, q=q, tgt=tgt, wavenumber=2.0,
                  p_dim=flat.auxiliary["p_dim"], m_start=flat.auxiliary["m_start"],
                  phi=np.zeros(targets), interpreted=False)["phi"]
        want = [sum(w * float(mpmath.besselj(0, 2 * np.linalg.norm(t - s)))
                    for s, w in zip(src, q, strict=True)) for t in tgt]
        close(got, want, 1e-11)


@defines("spectral.schulten_gordon_wigner3j_kernel")
def couplings() -> None:
    from sympy.physics.wigner import wigner_3j

    for j2, j3, m2, m3 in (
        (0, 0, 0, 0), (1, 0, 1, 0), (1, 1, 0, 0), (1, 1, 1, -1), (2, 1, -1, 0),
        (3, 2, 0, 0), (4, 4, 3, -4), (5, 3, -2, 3),
    ):
        first = max(abs(j2 - j3), abs(m2 + m3))
        top = range(first, j2 + j3 + 1)
        got = run(lib._schulten_gordon_wigner3j_kernel, j2=j2, j3=j3, m2=m2, m3=m3,
                  j_min=first, out=np.zeros(len(top)))["out"]
        want = [float(wigner_3j(j1, j2, j3, -(m2 + m3), m2, m3)) for j1 in top]
        close(got, want, 1e-13)


# }}}
