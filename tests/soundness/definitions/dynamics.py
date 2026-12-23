"""Steppers by their matrices, and integer kernels in Python's own integers."""

from __future__ import annotations

import math

import numpy as np

from loopty.derive import dynamics as lib
from soundness.library import close, defines, run, sizes, wrong


def _verlet(q, p, force, dt):
    p = p + dt / 2 * force(q)
    q = q + dt * p
    return q, p + dt / 2 * force(q)


def _yoshida(q, p, force, dt):
    """Three Verlet steps of lengths that cancel the third order."""
    outer = 1 / (2 - 2 ** (1 / 3))
    for part in (outer, 1 - 2 * outer, outer):
        q, p = _verlet(q, p, force, part * dt)
    return q, p


def _reference(q, p, force, time):
    """Verlet with steps so small, extrapolated, that its own error is gone."""
    rows = []
    for level in range(9):
        steps = 8 * 2**level
        here = (q, p)
        for _ in range(steps):
            here = _verlet(*here, force, time / steps)
        rows.append(np.array(here))
    for order in range(1, len(rows)):
        rows = [
            b + (b - a) / (4**order - 1) for a, b in zip(rows, rows[1:], strict=False)
        ]
    return rows[-1]


def _order(kernel, order: int, force, **given) -> None:
    """The error of the whole interval falls as ``dt**order``."""
    for n, rng in sizes(4):
        shape = (n, 2) if "mu" in given else (n,)
        q = rng.uniform(1, 1.5, shape)
        p = rng.uniform(-0.3, 0.3, shape)
        want = _reference(q, p, force, 0.8)
        errors = []
        for steps in (1, 16, 32):
            out = run(kernel, q0=q, p0=p, dt=0.8 / steps, n_steps=steps,
                      q_out=np.zeros(shape), p_out=np.zeros(shape), **given)
            got = np.array([out["q_out"], out["p_out"]])
            errors.append(float(np.max(np.abs(got - want), initial=0.0)))
        if n:
            assert order - 0.3 < math.log2(errors[1] / errors[2]) < order + 0.7


def _kepler(q):
    return -1.3 * q / np.sum(q * q, axis=-1, keepdims=True) ** 1.5


def _spring(q):
    return -2.5 * q


@defines("dynamics.verlet_kepler_fsal_kernel", "dynamics.verlet_harmonic_fsal_kernel")
def second_order() -> None:
    _order(lib._verlet_kepler_fsal_kernel, 2, _kepler, mu=1.3)
    _order(lib._verlet_harmonic_fsal_kernel, 2, _spring, omega2=2.5)


@defines("dynamics.yoshida4_kepler_kernel", "dynamics.yoshida4_harmonic_kernel")
def fourth_order() -> None:
    _order(lib._yoshida4_kepler_kernel, 4, _kepler, mu=1.3)
    _order(lib._yoshida4_harmonic_kernel, 4, _spring, omega2=2.5)


@wrong(791)
def no_step_changes_nothing() -> None:
    for kernel in (lib._verlet_harmonic_fsal_kernel, lib._yoshida4_harmonic_kernel):
        out = run(kernel, q0=np.ones(1), p0=np.ones(1), dt=0.8, n_steps=0, omega2=2.5,
                  q_out=np.zeros(1), p_out=np.zeros(1))
        close([out["q_out"][0], out["p_out"][0]], [1.0, 1.0])


@defines("dynamics.adi_peaceman_rachford_2d_kernel")
def alternating_directions() -> None:
    def second(n: int) -> np.ndarray:
        full = np.zeros((n, n))
        for i in range(1, n - 1):
            full[i, i - 1:i + 2] = 1, -2, 1
        return full

    for nx, ny in ((0, 0), (1, 1), (2, 2), (3, 3), (3, 6), (8, 5)):
        u = np.random.default_rng(nx).uniform(-1, 1, (nx, ny))
        for steps in (0, 1, 3):
            got = run(lib._adi_peaceman_rachford_2d_kernel, u_in=u, rx=0.7, ry=1.9,
                      n_steps=steps, u_out=np.zeros((nx, ny)))["u_out"]
            want = u.copy()
            Dx, Dy = 0.35 * second(nx), 0.95 * second(ny)
            inside = np.zeros((nx, ny))
            inside[1:-1, 1:-1] = 1
            for _ in range(steps):
                # the values on the boundary stay
                half = np.linalg.solve(np.eye(nx) - Dx, want + inside * (want @ Dy.T))
                half = np.where(inside, half, want)
                new = np.linalg.solve(
                    np.eye(ny) - Dy, (half + inside * (Dx @ half)).T).T
                want = np.where(inside, new, want)
            close(got, want)


@defines("dynamics.phase_amplitude_ode_kernel")
def phase_and_amplitude() -> None:
    import mpmath

    def out(**given):
        ends = {name: np.zeros(1) for name in
                ("M_out", "theta_out", "y_cos_out", "y_sin_out")}
        got = run(lib._phase_amplitude_ode_kernel, **given, **ends)
        return [float(got[name][0]) for name in ends]

    amplitude, phase, cosine, sine = out(a=0.5, b=2.0, omega=7.0, is_airy=0, n_steps=3)
    close([amplitude, phase], [7.0**-0.5, 10.5])
    close([cosine, sine], [amplitude * math.cos(phase), amplitude * math.sin(phase)])
    # y'' + w**2 x y = 0: Airy functions of -w**(2/3) x, with Wronskian 1 / pi
    omega = 200.0
    amplitude, phase, cosine, sine = out(a=1.0, b=2.0, omega=omega, is_airy=1,
                                         n_steps=64)
    scale = mpmath.mpf(omega) ** (mpmath.mpf(2) / 3)

    def squared(x):
        return mpmath.pi / scale * (
            mpmath.airyai(-scale * x) ** 2 + mpmath.airybi(-scale * x) ** 2)

    close(amplitude, float(mpmath.sqrt(squared(2))), 1e-12)
    exact = mpmath.atan2(mpmath.airybi(-scale * 2), mpmath.airyai(-scale * 2)) \
        - mpmath.atan2(mpmath.airybi(-scale), mpmath.airyai(-scale))
    turns = (phase - abs(float(exact))) / math.pi
    other = (phase + abs(float(exact))) / math.pi
    assert min(abs(turns - round(turns)), abs(other - round(other))) < 1e-7
    close([cosine, sine], [amplitude * math.cos(phase), amplitude * math.sin(phase)])


# {{{ integers


@defines("dynamics.splitmix64_counter_kernel")
def splitmix() -> None:
    def mixed(z: int) -> int:
        for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
            z = (z ^ (z >> shift)) * factor % 2**64
        return z ^ (z >> 31)

    # the first output of the published generator started at 0
    assert mixed(0x9E3779B97F4A7C15) == 0xE220A8397B1DCDAF
    for n, _rng in sizes(33):
        for seed, base in ((0, 1), (42, 0), (2**64 - 3, 2**63)):
            got = run(lib._splitmix64_counter_kernel, seed=np.uint64(seed),
                      counter_base=np.uint64(base), raw_out=np.zeros(n, np.uint64),
                      uniform_out=np.zeros(n))
            want = [mixed((seed + (base + i) * 0x9E3779B97F4A7C15) % 2**64)
                    for i in range(n)]
            close(got["raw_out"], np.array(want, np.uint64))
            close(got["uniform_out"], [(z >> 11) / 2**53 for z in want], 0)


@defines("dynamics.philox2x32_counter_kernel")
def philox() -> None:
    def rounds(low: int, high: int, key: int, count: int) -> tuple[int, int]:
        for _ in range(count):
            product = low * 0xD256D193
            low, high = (product >> 32) ^ key ^ high, product % 2**32
            key = (key + 0x9E3779B9) % 2**32
        return low, high

    # the published test vectors of philox2x32-10
    assert rounds(0, 0, 0, 10) == (0xFF1DAE59, 0x6CD10DF2)
    assert rounds(2**32 - 1, 2**32 - 1, 2**32 - 1, 10) == (0x2C3F628B, 0xAB4FD7AD)
    for n, _rng in sizes(17):
        for low, high, key, count in (
            (0, 0, 0, 10), (2**32 - 2, 5, 7, 10), (3, 1, 9, 0)
        ):
            got = run(lib._philox2x32_counter_kernel, key_in=np.uint32(key),
                      counter_hi=np.uint32(high), counter_base=np.uint32(low),
                      out0=np.zeros(n, np.uint32), out1=np.zeros(n, np.uint32),
                      uniform_out=np.zeros(n), n_rounds=count)
            want = [rounds((low + i) % 2**32, high, key, count) for i in range(n)]
            first, second = np.array(want, np.uint32).reshape(n, 2).T
            close(got["out0"], first)
            close(got["out1"], second)
            close(got["uniform_out"], first / 2**32, 0)


@defines("dynamics.sobol_gray_recurrence_kernel")
def sobol() -> None:
    table = lib.sobol_direction_numbers(4)
    for n, _rng in sizes(16, 64):
        got = run(lib._sobol_gray_recurrence_kernel, dir_nums=table,
                  raw_out=np.zeros((n, 4), np.uint32), points_out=np.zeros((n, 4)))
        want = np.zeros((n, 4), np.uint32)
        for row in range(n):
            gray = (row + 1) ^ ((row + 1) >> 1)
            for d in range(4):
                for bit in range(32):
                    want[row, d] ^= table[d, bit] * np.uint32(gray >> bit & 1)
        close(got["raw_out"], want)
        close(got["points_out"], want / 2**32, 0)


@wrong(792)
def sobol_directions_are_the_published_ones() -> None:
    """The first numbers of dimensions 2 to 5 in Joe and Kuo's table."""
    published = ((1,), (1, 3), (1, 3, 1), (1, 1, 1))
    table = lib.sobol_direction_numbers(5)
    for row, numbers in zip(table[1:], published, strict=True):
        close(row[: len(numbers)],
              np.array([m << 31 - k for k, m in enumerate(numbers)], np.uint32))


@defines("dynamics.sorting_network_kernel")
def sorting() -> None:
    for width in lib.SORTING_NETWORKS:
        network = lib.sorting_network_branchless(n=width).auxiliary
        for rows, rng in sizes(20):
            x = rng.integers(-5, 5, (rows, width)).astype(float)
            got = run(lib._sorting_network_kernel, x=x, pair_a=network["pair_a"],
                      pair_b=network["pair_b"], y=np.zeros((rows, width)))["y"]
            close(got, np.array([sorted(row) for row in x]).reshape(rows, width), 0)


@defines("dynamics.montgomery_mul_kernel", "dynamics.montgomery_to_domain_kernel",
         "dynamics.montgomery_from_domain_kernel")
def montgomery() -> None:
    for prime in (998244353, 1000000007, 3):
        parts = lib.montgomery_mul(modulus=prime).auxiliary
        given = {"modulus": parts["modulus"], "m_prime": parts["m_prime"]}
        for n, rng in sizes(9):
            a, b = (np.append(rng.integers(0, prime, max(n - 1, 0)),
                              [prime - 1] * (n > 0)).astype(np.uint32) for _ in "ab")
            into = [run(lib._montgomery_to_domain_kernel, x=x, x_mont=np.zeros_like(x),
                        r2_mod_m=parts["r2_mod_m"], **given)["x_mont"] for x in (a, b)]
            for x, scaled in zip((a, b), into, strict=True):
                close(scaled, np.array([int(v) * 2**32 % prime for v in x], np.uint32))
            product = run(lib._montgomery_mul_kernel, a_mont=into[0], b_mont=into[1],
                          out_mont=np.zeros_like(a), **given)["out_mont"]
            back = run(lib._montgomery_from_domain_kernel, x_mont=product,
                       x_out=np.zeros_like(a), **given)["x_out"]
            want = [int(x) * int(y) % prime for x, y in zip(a, b, strict=True)]
            close(back, np.array(want, np.uint32))


@defines("dynamics.bit_reversal_indices_kernel", "dynamics.bit_reversal_permute_kernel")
def reversal() -> None:
    for bits in (0, 1, 2, 3, 6):
        n = 2**bits
        want = [int(format(i, f"0{bits}b")[::-1], 2) if bits else 0 for i in range(n)]
        got = run(lib._bit_reversal_indices_kernel, log2_n=bits,
                  rev_out=np.zeros(n, np.uint32))["rev_out"]
        close(got, np.array(want, np.uint32))
        x = np.arange(n) + 0.5
        close(run(lib._bit_reversal_permute_kernel, x=x, log2_n=bits,
                  y=np.zeros(n))["y"], x[want], 0)


# }}}
