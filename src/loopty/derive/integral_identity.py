"""Integral-identity derivation step via Euler's theorem & divergence theorem (#721).

Derives exact volume-to-boundary integral recurrences for homogeneous kernels
``K(x - y)`` of degree ``h`` (such as ``r^p`` and its derivatives
``d^beta r^p``) over boxes/polytopes using Euler's homogeneous function theorem
and the divergence theorem:

.. math::

    (d + h + |\\alpha|) \\int_\\Omega (x - y)^\\alpha K(x - y)\\,dx
    = \\int_{\\partial\\Omega} ((x - y) \\cdot \\hat{n})
      (x - y)^\\alpha K(x - y)\\,dS

along with the derivative integration-by-parts recurrence:

.. math::

    \\int_\\Omega (x - y)^\\alpha (\\partial_j K)(x - y)\\,dx
    = \\int_{\\partial\\Omega} n_j (x - y)^\\alpha K(x - y)\\,dS
      - \\alpha_j \\int_\\Omega (x - y)^{\\alpha - e_j} K(x - y)\\,dx

Uses exact :class:`fractions.Fraction` arithmetic for symbolic terms
``c * (x - y)^beta * r^p``, their partial derivatives, face/line rewritings,
and Euler homogeneity verification.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from loopty.derive._core import DerivationRefusal

__all__ = [
    "DerivativeRecurrence",
    "FaceContribution",
    "HomogeneousExpr",
    "HomogeneousTerm",
    "VolumeIntegralIdentity",
    "derive_derivative_integral_recurrence",
    "derive_homogeneous_integral_recurrence",
]


def _as_fraction(val: int | float | Fraction) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int) and not isinstance(val, bool):
        return Fraction(val)
    if isinstance(val, float) and math.isfinite(val):
        return Fraction(val).limit_denominator(10**9)
    raise TypeError(f"expected finite rational number, got {val!r}")


@dataclass(frozen=True)
class HomogeneousTerm:
    """One symbolic term ``coeff * x^beta * r^power`` in ``d = len(beta)`` dims."""

    coeff: Fraction
    beta: tuple[int, ...]
    power: Fraction

    def __post_init__(self) -> None:
        if not self.beta:
            raise ValueError("beta must have at least 1 dimension")
        if any(b < 0 for b in self.beta):
            raise ValueError(f"monomial exponents must be >= 0, got {self.beta}")

    @property
    def dim(self) -> int:
        return len(self.beta)

    @property
    def degree(self) -> Fraction:
        """Exact homogeneity degree ``|beta| + power``."""
        return Fraction(sum(self.beta)) + self.power

    def diff(self, axis: int) -> tuple[HomogeneousTerm, ...]:
        """Exact partial derivative ``d/dx_axis (coeff * x^beta * r^power)``."""
        if not (0 <= axis < self.dim):
            raise ValueError(f"axis {axis} out of range for dim={self.dim}")
        if self.coeff == 0:
            return ()
        out: list[HomogeneousTerm] = []
        b_ax = self.beta[axis]
        if b_ax > 0:
            b_dec = list(self.beta)
            b_dec[axis] = b_ax - 1
            out.append(HomogeneousTerm(self.coeff * b_ax, tuple(b_dec), self.power))
        if self.power != 0:
            b_inc = list(self.beta)
            b_inc[axis] = b_ax + 1
            out.append(
                HomogeneousTerm(self.coeff * self.power, tuple(b_inc), self.power - 2)
            )
        return tuple(out)

    def evaluate(self, point: Sequence[float]) -> float:
        """Evaluate ``coeff * x^beta * |x|^power`` at ``point``."""
        if len(point) != self.dim:
            raise ValueError(f"expected {self.dim}-D point, got {len(point)}-D")
        r2 = sum(float(v) * float(v) for v in point)
        val = float(self.coeff)
        for coord, exp in zip(point, self.beta, strict=True):
            if exp:
                val *= float(coord) ** exp
        if self.power != 0:
            val *= r2 ** (float(self.power) * 0.5)
        return val


class HomogeneousExpr:
    """Exact linear combination of :class:`HomogeneousTerm` objects."""

    def __init__(
        self, terms: Sequence[HomogeneousTerm], *, dim: int | None = None
    ) -> None:
        if not terms:
            if dim is None or dim < 1:
                raise ValueError("empty HomogeneousExpr requires dim >= 1")
            self._dim = dim
            self.terms: tuple[HomogeneousTerm, ...] = ()
            return
        d = terms[0].dim
        if any(t.dim != d for t in terms):
            raise ValueError(
                "all terms in HomogeneousExpr must share the same dimension"
            )
        self._dim = d
        combined: dict[tuple[tuple[int, ...], Fraction], Fraction] = {}
        for t in terms:
            if t.coeff == 0:
                continue
            key = (t.beta, t.power)
            combined[key] = combined.get(key, Fraction(0)) + t.coeff
        self.terms = tuple(
            HomogeneousTerm(c, beta, power)
            for (beta, power), c in sorted(combined.items())
            if c != 0
        )

    @classmethod
    def r_power(
        cls,
        dim: int,
        power: int | float | Fraction,
        coeff: int | float | Fraction = 1,
    ) -> HomogeneousExpr:
        """Construct ``coeff * r^power`` in ``dim`` dimensions."""
        term = HomogeneousTerm(_as_fraction(coeff), (0,) * dim, _as_fraction(power))
        return cls([term], dim=dim)

    @property
    def dim(self) -> int:
        return self._dim

    def __add__(self, other: HomogeneousExpr) -> HomogeneousExpr:
        if other.dim != self.dim:
            raise ValueError(f"dimension mismatch: {self.dim} vs {other.dim}")
        return HomogeneousExpr((*self.terms, *other.terms), dim=self.dim)

    def __sub__(self, other: HomogeneousExpr) -> HomogeneousExpr:
        return self + other.scale(-1)

    def scale(self, factor: int | float | Fraction) -> HomogeneousExpr:
        f = _as_fraction(factor)
        return HomogeneousExpr(
            [HomogeneousTerm(t.coeff * f, t.beta, t.power) for t in self.terms],
            dim=self.dim,
        )

    def mul_monomial(self, alpha: Sequence[int]) -> HomogeneousExpr:
        if len(alpha) != self.dim:
            raise ValueError(f"expected {self.dim}-D monomial, got {len(alpha)}-D")
        return HomogeneousExpr(
            [
                HomogeneousTerm(
                    t.coeff,
                    tuple(b + int(a) for b, a in zip(t.beta, alpha, strict=True)),
                    t.power,
                )
                for t in self.terms
            ],
            dim=self.dim,
        )

    def diff(self, axis: int, order: int = 1) -> HomogeneousExpr:
        """Apply ``(d/dx_axis)^order`` symbolically."""
        cur = self
        for _ in range(order):
            next_terms: list[HomogeneousTerm] = []
            for t in cur.terms:
                next_terms.extend(t.diff(axis))
            cur = HomogeneousExpr(next_terms, dim=self.dim)
        return cur

    def multi_diff(self, multi_index: Sequence[int]) -> HomogeneousExpr:
        """Apply ``d^multi_index`` across all coordinate axes."""
        if len(multi_index) != self.dim:
            raise ValueError(
                f"expected {self.dim}-D multi-index, got {len(multi_index)}-D"
            )
        cur = self
        for ax, ord_k in enumerate(multi_index):
            if ord_k < 0:
                raise ValueError(f"derivative order must be >= 0, got {ord_k}")
            if ord_k > 0:
                cur = cur.diff(ax, ord_k)
        return cur

    def homogeneity_degree(self) -> Fraction:
        """Return exact homogeneity degree ``h``, refusing mixed-degree exprs."""
        if not self.terms:
            raise DerivationRefusal("zero expression has no unique homogeneity degree")
        degrees = {t.degree for t in self.terms}
        if len(degrees) != 1:
            raise DerivationRefusal(
                f"expression is not homogeneous: mixed degrees {sorted(degrees)}"
            )
        return next(iter(degrees))

    def euler_check(self) -> bool:
        """Symbolically verify Euler's identity ``sum_j x_j d_j E == h * E``."""
        h = self.homogeneity_degree()
        lhs = HomogeneousExpr([], dim=self.dim)
        for ax in range(self.dim):
            e_ax = tuple(1 if j == ax else 0 for j in range(self.dim))
            lhs = lhs + self.diff(ax).mul_monomial(e_ax)
        rhs = self.scale(h)
        diff_expr = lhs - rhs
        if not diff_expr.terms:
            return True
        # Reduce using r^2 = sum_j x_j^2 onto the lowest power of r present.
        min_power = min(t.power for t in diff_expr.terms)
        reduced_terms: list[HomogeneousTerm] = []
        for t in diff_expr.terms:
            gap = t.power - min_power
            if gap.denominator != 1 or gap.numerator % 2 != 0:
                return False
            steps = int(gap) // 2
            cur = [t]
            for _ in range(steps):
                nxt: list[HomogeneousTerm] = []
                for item in cur:
                    for ax in range(self.dim):
                        b_inc = list(item.beta)
                        b_inc[ax] += 2
                        nxt.append(
                            HomogeneousTerm(item.coeff, tuple(b_inc), item.power - 2)
                        )
                cur = nxt
            reduced_terms.extend(cur)
        return HomogeneousExpr(reduced_terms, dim=self.dim).terms == ()

    def rewrite_on_plane(
        self, axis: int, coord: int | float | Fraction
    ) -> HomogeneousExpr:
        """Substitute ``x_axis = coord`` into monomial factors."""
        if not (0 <= axis < self.dim):
            raise ValueError(f"axis {axis} out of range for dim={self.dim}")
        c_val = _as_fraction(coord)
        out: list[HomogeneousTerm] = []
        for t in self.terms:
            exp = t.beta[axis]
            new_coeff = t.coeff * (c_val ** exp) if exp else t.coeff
            if new_coeff == 0:
                continue
            new_beta = list(t.beta)
            new_beta[axis] = 0
            out.append(HomogeneousTerm(new_coeff, tuple(new_beta), t.power))
        return HomogeneousExpr(out, dim=self.dim)

    def evaluate(self, point: Sequence[float]) -> float:
        return sum(t.evaluate(point) for t in self.terms)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, HomogeneousExpr)
            and self.dim == other.dim
            and self.terms == other.terms
        )

    def __repr__(self) -> str:
        if not self.terms:
            return "0"
        parts = [f"({t.coeff})*x^{t.beta}*r^{t.power}" for t in self.terms]
        return " + ".join(parts)


@dataclass(frozen=True)
class FaceContribution:
    """One signed boundary face term in a volume-to-boundary recurrence."""

    axis: int
    side: int  # +1 for upper face (x_axis = hi), -1 for lower face (x_axis = lo)
    weight_formula: str
    alpha: tuple[int, ...]


@dataclass(frozen=True)
class VolumeIntegralIdentity:
    """Derived divergence-theorem volume-to-boundary integral identity."""

    dim: int
    degree: Fraction
    alpha: tuple[int, ...]
    denominator: Fraction
    faces: tuple[FaceContribution, ...]
    euler_verified: bool
    formula: str
    expr: HomogeneousExpr | None = None

    def eval_volume(
        self,
        face_integrals: Mapping[tuple[int, int], float],
        box: Sequence[tuple[float, float]],
        target: Sequence[float] | None = None,
    ) -> float:
        """Evaluate the volume integral from its ``2 * dim`` boundary face integrals."""
        if len(box) != self.dim:
            raise ValueError(f"expected {self.dim}-D box, got {len(box)}-D")
        y = (
            tuple(0.0 for _ in range(self.dim))
            if target is None
            else tuple(float(v) for v in target)
        )
        if len(y) != self.dim:
            raise ValueError(f"expected {self.dim}-D target, got {len(y)}-D")
        total = 0.0
        for fc in self.faces:
            lo, hi = box[fc.axis]
            coord = hi if fc.side > 0 else lo
            signed_dist = float(fc.side) * (coord - y[fc.axis])
            total += signed_dist * float(face_integrals[(fc.axis, fc.side)])
        return total / float(self.denominator)

    def verify_numerically(
        self,
        box: Sequence[tuple[float, float]],
        target: Sequence[float],
        *,
        kernel_fn: Callable[[Sequence[float]], float] | None = None,
        quad_order: int = 12,
        rtol: float = 1e-10,
        atol: float = 1e-12,
    ) -> tuple[float, float, float]:
        """Verify volume == boundary formula via Gauss-Legendre quadrature.

        Returns ``(vol_quad, vol_from_faces, abs_error)``.
        """
        if kernel_fn is None:
            if self.expr is None:
                raise ValueError("pass kernel_fn or derive from a HomogeneousExpr")
            kernel_fn = self.expr.evaluate
        y = tuple(float(v) for v in target)
        nodes, weights = np.polynomial.legendre.leggauss(quad_order)

        def integrand(x: Sequence[float]) -> float:
            diff = [float(xi) - yi for xi, yi in zip(x, y, strict=True)]
            mono = 1.0
            for d_i, a_i in zip(diff, self.alpha, strict=True):
                if a_i:
                    mono *= d_i ** a_i
            return mono * float(kernel_fn(diff))

        def _integrate_nd(
            fixed: dict[int, float],
        ) -> float:
            free_axes = [ax for ax in range(self.dim) if ax not in fixed]
            if not free_axes:
                pt = [fixed[ax] for ax in range(self.dim)]
                return integrand(pt)
            grids_x = []
            grids_w = []
            for ax in free_axes:
                lo, hi = box[ax]
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo)
                grids_x.append(mid + half * nodes)
                grids_w.append(half * weights)
            total = 0.0
            for multi_idx in np.ndindex(*(quad_order,) * len(free_axes)):
                pt = [0.0] * self.dim
                for ax, val in fixed.items():
                    pt[ax] = val
                w_prod = 1.0
                for pos, ax in enumerate(free_axes):
                    k = multi_idx[pos]
                    pt[ax] = float(grids_x[pos][k])
                    w_prod *= float(grids_w[pos][k])
                total += w_prod * integrand(pt)
            return total

        vol_quad = _integrate_nd({})
        face_vals: dict[tuple[int, int], float] = {}
        for ax in range(self.dim):
            lo, hi = box[ax]
            face_vals[(ax, -1)] = _integrate_nd({ax: lo})
            face_vals[(ax, +1)] = _integrate_nd({ax: hi})
        vol_faces = self.eval_volume(face_vals, box, target=y)
        err = abs(vol_quad - vol_faces)
        if err > atol + rtol * max(abs(vol_quad), abs(vol_faces)):
            raise AssertionError(
                f"divergence-theorem identity mismatch: volume={vol_quad:.12e}, "
                f"boundary={vol_faces:.12e}, err={err:.3e}"
            )
        return vol_quad, vol_faces, err


@dataclass(frozen=True)
class DerivativeRecurrence:
    """Integration-by-parts recurrence for ``int (x-y)^alpha d_j K dx``."""

    dim: int
    axis: int
    alpha: tuple[int, ...]
    lower_coeff: int
    lower_alpha: tuple[int, ...] | None
    formula: str


def derive_homogeneous_integral_recurrence(
    dim: int,
    degree: int | float | Fraction | HomogeneousExpr,
    *,
    alpha: Sequence[int] | None = None,
) -> VolumeIntegralIdentity:
    """Derive the divergence-theorem volume recurrence for a degree-``h`` kernel.

    Parameters
    ----------
    dim:
        Spatial dimension ``d >= 1``.
    degree:
        Homogeneity degree ``h`` (so ``K(t * r) = t^h * K(r)``), or a
        :class:`HomogeneousExpr` whose homogeneity degree is verified
        symbolically via Euler's theorem.
    alpha:
        Optional monomial multi-index ``(a_0, ..., a_{d-1})`` for the moment
        ``int_Omega (x - y)^alpha K(x - y) dx``. Defaults to ``(0, ..., 0)``.
    """
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"dim must be an integer >= 1, got {dim!r}")

    expr: HomogeneousExpr | None = None
    euler_verified = False
    if isinstance(degree, HomogeneousExpr):
        if degree.dim != dim:
            raise ValueError(f"expr has dim={degree.dim}, expected dim={dim}")
        expr = degree
        h = expr.homogeneity_degree()
        euler_verified = expr.euler_check()
        if not euler_verified:  # pragma: no cover - guaranteed for homogeneous terms
            raise DerivationRefusal("Euler homogeneity check failed for expression")
    else:
        h = _as_fraction(degree)

    if alpha is None:
        norm_alpha = (0,) * dim
    else:
        if len(alpha) != dim or any(
            isinstance(a, bool) or not isinstance(a, int) or a < 0 for a in alpha
        ):
            raise ValueError(
                f"alpha must be {dim} non-negative integers, got {alpha!r}"
            )
        norm_alpha = tuple(int(a) for a in alpha)

    denom = Fraction(dim) + h + Fraction(sum(norm_alpha))
    if denom == 0:
        raise DerivationRefusal(
            f"divergence-theorem denominator d + h + |alpha| = {dim} + ({h}) + "
            f"{sum(norm_alpha)} = 0 (logarithmic scaling resonance); pure boundary "
            "recurrence does not apply without a logarithmic correction term"
        )

    faces: list[FaceContribution] = []
    terms_s: list[str] = []
    for ax in range(dim):
        faces.append(
            FaceContribution(
                axis=ax,
                side=+1,
                weight_formula=f"(hi_{ax} - y_{ax})",
                alpha=norm_alpha,
            )
        )
        faces.append(
            FaceContribution(
                axis=ax,
                side=-1,
                weight_formula=f"-(lo_{ax} - y_{ax})",
                alpha=norm_alpha,
            )
        )
        terms_s.append(
            f"(hi_{ax} - y_{ax}) * F[{ax},+]{list(norm_alpha)} "
            f"- (lo_{ax} - y_{ax}) * F[{ax},-]{list(norm_alpha)}"
        )

    formula = f"I{list(norm_alpha)} = (1 / ({denom})) * (" + " + ".join(terms_s) + ")"
    return VolumeIntegralIdentity(
        dim=dim,
        degree=h,
        alpha=norm_alpha,
        denominator=denom,
        faces=tuple(faces),
        euler_verified=euler_verified,
        formula=formula,
        expr=expr,
    )


def derive_derivative_integral_recurrence(
    dim: int,
    axis: int,
    alpha: Sequence[int],
) -> DerivativeRecurrence:
    """Derive the integration-by-parts identity for ``int (x-y)^alpha d_axis K dx``."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"dim must be an integer >= 1, got {dim!r}")
    if not (0 <= axis < dim):
        raise ValueError(f"axis {axis} out of range for dim={dim}")
    if len(alpha) != dim or any(a < 0 for a in alpha):
        raise ValueError(f"alpha must be {dim} non-negative integers, got {alpha!r}")
    norm_alpha = tuple(int(a) for a in alpha)
    a_j = norm_alpha[axis]
    if a_j > 0:
        lower = list(norm_alpha)
        lower[axis] = a_j - 1
        lower_alpha: tuple[int, ...] | None = tuple(lower)
        tail = f" - {a_j} * I_K{lower}"
    else:
        lower_alpha = None
        tail = ""
    formula = (
        f"I_{{d_{axis} K}}{list(norm_alpha)} = "
        f"F_K[{axis},+]{list(norm_alpha)} - F_K[{axis},-]{list(norm_alpha)}{tail}"
    )
    return DerivativeRecurrence(
        dim=dim,
        axis=axis,
        alpha=norm_alpha,
        lower_coeff=-a_j,
        lower_alpha=lower_alpha,
        formula=formula,
    )
