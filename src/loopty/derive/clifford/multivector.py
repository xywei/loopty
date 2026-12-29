"""Sparse compile-time-pruned Multivector, reflections, and rotors."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .scalars import (
    _is_exact_neg_one,
    _is_exact_one,
    _is_exact_zero,
    _is_numeric,
    _scalar_add,
    _scalar_cos,
    _scalar_div,
    _scalar_mul,
    _scalar_neg,
    _scalar_scale,
    _scalar_sin,
    _scalar_sqrt,
    _scalar_sub,
)
from .simplify import _simplify_expr

if TYPE_CHECKING:
    from .algebra import CliffordAlgebra

# ---------------------------------------------------------------------------
# 2. Sparse Multivector (compile-time blade pruning)
# ---------------------------------------------------------------------------


def _reverse_sign(grade: int) -> int:
    """``(-1)**(k * (k - 1) // 2)``."""
    return -1 if ((grade * (grade - 1)) // 2) & 1 else 1


def _involute_sign(grade: int) -> int:
    """``(-1)**k``."""
    return -1 if (grade & 1) else 1


def _conjugate_sign(grade: int) -> int:
    """``(-1)**(k * (k + 1) // 2)``."""
    return -1 if ((grade * (grade + 1)) // 2) & 1 else 1


class Multivector:
    """Immutable sparse multivector ``dict[int, expr]`` in ``Cl(p, q, r)``.

    Only non-zero blades are stored; structurally zero blades are pruned at
    every operation. Works transparently on Python floats/ints, NumPy real
    scalars, and Loopty tracing expressions (``lanky.terms`` / ``pymbolic``).
    """

    __slots__ = ("_algebra", "_blades")

    def __init__(
        self,
        algebra: CliffordAlgebra,
        blades: Mapping[int, Any] | None = None,
    ) -> None:
        self._algebra = algebra
        pruned: dict[int, Any] = {}
        if blades:
            for mask in sorted(blades):
                val = blades[mask]
                if not _is_exact_zero(val):
                    pruned[mask] = val
        self._blades: Mapping[int, Any] = MappingProxyType(pruned)

    @property
    def algebra(self) -> CliffordAlgebra:
        return self._algebra

    @property
    def blades(self) -> Mapping[int, Any]:
        """Read-only sparse mapping ``{blade_mask: coeff}``."""
        return self._blades

    @property
    def nnz(self) -> int:
        """Number of active (unpruned) blades."""
        return len(self._blades)

    @property
    def max_blades(self) -> int:
        """Total blade capacity ``2**dim`` of the ambient algebra."""
        return self._algebra.num_blades

    @property
    def pruned_count(self) -> int:
        """Number of structurally zero blades pruned."""
        return self._algebra.num_blades - len(self._blades)

    @property
    def grades(self) -> frozenset[int]:
        """Set of grades present in this multivector."""
        return frozenset(m.bit_count() for m in self._blades)

    @property
    def is_zero(self) -> bool:
        return len(self._blades) == 0

    @property
    def scalar_part(self) -> Any:
        return self._blades.get(0, 0)

    def __getitem__(self, key: int | str) -> Any:
        mask = self._algebra.mask_for(key)
        return self._blades.get(mask, 0)

    def to_dict(self) -> dict[int, Any]:
        return dict(self._blades)

    def to_vector(self) -> tuple[Any, ...]:
        """Extract the ``dim`` grade-1 vector components ``(e_1, ..., e_d)``."""
        return tuple(
            self._blades.get(1 << i, 0) for i in range(self._algebra.dim)
        )

    def to_dense(self) -> tuple[Any, ...]:
        """Expand to all ``2**dim`` blade coefficients in mask order."""
        return tuple(
            self._blades.get(m, 0) for m in range(self._algebra.num_blades)
        )

    def _check_compat(self, other: Multivector) -> None:
        if self._algebra != other._algebra:
            raise ValueError(
                f"incompatible algebras: {self._algebra} vs {other._algebra}"
            )

    def _coerce(self, other: Any) -> Multivector:
        if isinstance(other, Multivector):
            self._check_compat(other)
            return other
        return self._algebra.scalar(other)

    # -- Addition / subtraction / scaling ----------------------------------

    def __pos__(self) -> Multivector:
        return self

    def __neg__(self) -> Multivector:
        return Multivector(
            self._algebra,
            {m: _scalar_neg(v) for m, v in self._blades.items()},
        )

    def __add__(self, other: Any) -> Multivector:
        rhs = self._coerce(other)
        out = dict(self._blades)
        for m, v in rhs._blades.items():
            if m in out:
                s = _scalar_add(out[m], v)
                if _is_exact_zero(s):
                    del out[m]
                else:
                    out[m] = s
            else:
                out[m] = v
        return Multivector(self._algebra, out)

    def __radd__(self, other: Any) -> Multivector:
        return self.__add__(other)

    def __sub__(self, other: Any) -> Multivector:
        rhs = self._coerce(other)
        out = dict(self._blades)
        for m, v in rhs._blades.items():
            if m in out:
                s = _scalar_sub(out[m], v)
                if _is_exact_zero(s):
                    del out[m]
                else:
                    out[m] = s
            else:
                out[m] = _scalar_neg(v)
        return Multivector(self._algebra, out)

    def __rsub__(self, other: Any) -> Multivector:
        return self._coerce(other).__sub__(self)

    def _scale(self, factor: Any) -> Multivector:
        if _is_exact_zero(factor):
            return self._algebra.zero()
        if _is_exact_one(factor):
            return self
        if _is_exact_neg_one(factor):
            return -self
        return Multivector(
            self._algebra,
            {m: _scalar_mul(factor, v) for m, v in self._blades.items()},
        )

    def __truediv__(self, other: Any) -> Multivector:
        if isinstance(other, Multivector):
            return self.gp(other.inv())
        if _is_exact_zero(other):
            raise ZeroDivisionError("division by zero in Multivector")
        if _is_exact_one(other):
            return self
        return Multivector(
            self._algebra,
            {m: _scalar_div(v, other) for m, v in self._blades.items()},
        )

    # -- Core bilinear products (sparse & pruned) ---------------------------

    def _bilinear(
        self,
        other: Multivector,
        predicate: Callable[[int, int], bool] | None = None,
    ) -> Multivector:
        self._check_compat(other)
        alg = self._algebra
        out: dict[int, Any] = {}
        for ma, ca in self._blades.items():
            for mb, cb in other._blades.items():
                if predicate is not None and not predicate(ma, mb):
                    continue
                sign = alg.cayley_sign(ma, mb)
                if sign == 0:
                    continue
                prod = _scalar_scale(sign, _scalar_mul(ca, cb))
                if _is_exact_zero(prod):
                    continue
                mc = ma ^ mb
                if mc in out:
                    s = _scalar_add(out[mc], prod)
                    if _is_exact_zero(s):
                        del out[mc]
                    else:
                        out[mc] = s
                else:
                    out[mc] = prod
        return Multivector(alg, out)

    def gp(self, other: Any) -> Multivector:
        """Geometric product ``self * other``."""
        if not isinstance(other, Multivector):
            return self._scale(other)
        return self._bilinear(other, None)

    def __mul__(self, other: Any) -> Multivector:
        return self.gp(other)

    def __rmul__(self, other: Any) -> Multivector:
        if isinstance(other, Multivector):
            return other.gp(self)
        return self._scale(other)

    def wedge(self, other: Any) -> Multivector:
        """Outer (exterior / wedge) product ``self ^ other``."""
        rhs = self._coerce(other)
        return self._bilinear(rhs, lambda ma, mb: (ma & mb) == 0)

    def __xor__(self, other: Any) -> Multivector:
        return self.wedge(other)

    def left_contract(self, other: Any) -> Multivector:
        """Left contraction ``self ⌋ other`` (grade ``k - j``, ``ma ⊆ mb``)."""
        rhs = self._coerce(other)
        return self._bilinear(rhs, lambda ma, mb: (ma & mb) == ma)

    def right_contract(self, other: Any) -> Multivector:
        """Right contraction ``self ⌊ other`` (grade ``j - k``, ``mb ⊆ ma``)."""
        rhs = self._coerce(other)
        return self._bilinear(rhs, lambda ma, mb: (ma & mb) == mb)

    def dot(self, other: Any) -> Multivector:
        """Symmetric inner (fat-dot) product keeping grade ``|grade(a) - grade(b)|``."""
        rhs = self._coerce(other)
        return self._bilinear(
            rhs, lambda ma, mb: (ma & mb) == ma or (ma & mb) == mb
        )

    def __or__(self, other: Any) -> Multivector:
        return self.dot(other)

    def scalar_product(self, other: Any) -> Any:
        """Scalar part ``<self * other>_0``."""
        rhs = self._coerce(other)
        return self._bilinear(rhs, lambda ma, mb: ma == mb).scalar_part

    # -- Grade projections & unary involutions ------------------------------

    def grade(self, k: int) -> Multivector:
        """Project onto homogeneous grade ``k``."""
        return Multivector(
            self._algebra,
            {m: v for m, v in self._blades.items() if m.bit_count() == k},
        )

    def grades_project(self, grades: Sequence[int] | frozenset[int]) -> Multivector:
        """Project onto the union of specified grades."""
        allowed = frozenset(grades)
        return Multivector(
            self._algebra,
            {m: v for m, v in self._blades.items() if m.bit_count() in allowed},
        )

    def even(self) -> Multivector:
        """Project onto even grades ``0, 2, 4, ...``."""
        return Multivector(
            self._algebra,
            {m: v for m, v in self._blades.items() if (m.bit_count() & 1) == 0},
        )

    def odd(self) -> Multivector:
        """Project onto odd grades ``1, 3, 5, ...``."""
        return Multivector(
            self._algebra,
            {m: v for m, v in self._blades.items() if (m.bit_count() & 1) == 1},
        )

    def reverse(self) -> Multivector:
        """Reversion ``~A`` (sign ``(-1)**(k*(k-1)/2)`` per grade ``k``)."""
        return Multivector(
            self._algebra,
            {
                m: _scalar_scale(_reverse_sign(m.bit_count()), v)
                for m, v in self._blades.items()
            },
        )

    def __invert__(self) -> Multivector:
        return self.reverse()

    def involute(self) -> Multivector:
        """Main grade involution ``A^`` (sign ``(-1)**k`` per grade ``k``)."""
        return Multivector(
            self._algebra,
            {
                m: _scalar_scale(_involute_sign(m.bit_count()), v)
                for m, v in self._blades.items()
            },
        )

    def conjugate(self) -> Multivector:
        """Clifford conjugate ``A_bar = (~A)^`` (sign ``(-1)**(k*(k+1)/2)``)."""
        return Multivector(
            self._algebra,
            {
                m: _scalar_scale(_conjugate_sign(m.bit_count()), v)
                for m, v in self._blades.items()
            },
        )

    # -- Norm, inverse, dual, simplify -------------------------------------

    def norm_sq(self) -> Any:
        """Reverse norm squared ``<A * ~A>_0``."""
        return self.scalar_product(self.reverse())

    def norm(self) -> Any:
        """Euclidean / reverse norm ``sqrt(norm_sq())``."""
        return _scalar_sqrt(self.norm_sq())

    def normalized(self) -> Multivector:
        """Normalize by ``norm()``."""
        return self / self.norm()

    def inv(self) -> Multivector:
        """Inverse for non-null versors, blades, rotors, and PGA motors."""
        if self.is_zero:
            raise ZeroDivisionError("cannot invert zero Multivector")
        rev = self.reverse()
        s0 = self.scalar_product(rev)
        if _is_exact_zero(s0):
            raise ZeroDivisionError(
                "cannot invert null/degenerate Multivector (norm_sq == 0)"
            )
        # Single blade or homogeneous grade-1 vector: A * ~A is strictly scalar.
        if len(self._blades) == 1 or self.grades == frozenset({1}):
            return rev / s0
        prod = self * rev
        if len(prod._blades) == 1 and 0 in prod._blades:
            return rev / prod.scalar_part
        # Simplify `prod` first so symbolic rotors / versors cancel to scalar.
        simp_prod = prod.simplify()
        simp_s0 = simp_prod.scalar_part
        if _is_exact_zero(simp_s0):
            raise ZeroDivisionError(
                "cannot invert null/degenerate Multivector (norm_sq == 0)"
            )
        if len(simp_prod._blades) == 1 and 0 in simp_prod._blades:
            return rev / simp_s0
        # Handle PGA Study numbers S = s0 + N where N^2 == 0:
        # S^{-1} = (s0 - N) / s0^2.
        nilp = Multivector(
            self._algebra,
            {m: v for m, v in simp_prod._blades.items() if m != 0},
        )
        nilp_sq = (nilp * nilp).simplify()
        if nilp_sq.is_zero:
            s0_sq = _scalar_mul(simp_s0, simp_s0)
            prod_inv = (self._algebra.scalar(simp_s0) - nilp) / s0_sq
            return (rev * prod_inv).simplify()
        raise ValueError(
            "Multivector.inv() requires a versor, blade, or Study-invertible motor "
            f"(got non-scalar A * ~A with grades {sorted(simp_prod.grades)})"
        )

    def dual(self) -> Multivector:
        """Right dual ``A * I^{-1}`` (matches 3D cross product on ``a ^ b``)."""
        if self._algebra.signature.is_degenerate:
            raise ValueError(
                f"algebra {self._algebra} is degenerate (pseudoscalar I^2 == 0); "
                "right metric dual I^{-1} does not exist"
            )
        return self * self._algebra.pseudoscalar().inv()

    def simplify(self) -> Multivector:
        """Algebraically simplify all blade coefficients and prune zero blades."""
        if not self._blades:
            return self
        if all(_is_numeric(v) for v in self._blades.values()):
            return Multivector(
                self._algebra,
                {m: v for m, v in self._blades.items() if abs(float(v)) > 0.0},
            )
        simplified = {
            m: _simplify_expr(v) for m, v in self._blades.items()
        }
        return Multivector(
            self._algebra,
            {m: v for m, v in simplified.items() if not _is_exact_zero(v)},
        )

    def __repr__(self) -> str:
        if not self._blades:
            return f"Multivector({self._algebra}, 0)"
        parts = [
            f"{v}*{self._algebra.blade_name(m)}"
            if m != 0
            else f"{v}"
            for m, v in self._blades.items()
        ]
        return f"Multivector({self._algebra}, {' + '.join(parts)})"


# ---------------------------------------------------------------------------
# 3. Dimension-independent reflections & rotors
# ---------------------------------------------------------------------------


def reflect(v: Multivector, normal: Multivector) -> Multivector:
    """Dimension-independent Householder reflection ``-n * v * n.inv()``.

    Works identically in 1D, 2D, 3D, 4D, ..., ``d``D for both numeric and
    symbolic multivectors.
    """
    v._check_compat(normal)
    res = (-normal) * v * normal.inv()
    # For grade-1 vector reflected across a grade-1 normal, higher odd grades
    # (e.g. grade 3 in 3D+) vanish identically by n ^ v ^ n == 0.
    if normal.grades == frozenset({1}) and v.grades:
        res = res.grades_project(v.grades)
    return res


def rotor_from_plane(bivector: Multivector, angle: Any) -> Multivector:
    """Dimension-independent simple rotor ``cos(angle/2) - sin(angle/2) * B_hat``.

    Unifies 2D complex rotation (``B = e_12``), 3D quaternion / Rodrigues
    rotation (``B = k_x e_23 - k_y e_13 + k_z e_12``), and ``d``D planar
    rotations.
    """
    if bivector.is_zero:
        raise ValueError("bivector plane must be non-zero")
    if bivector.grades != frozenset({2}):
        raise ValueError(
            f"rotor_from_plane requires a pure grade-2 bivector, "
            f"got grades {sorted(bivector.grades)}"
        )
    half = _scalar_mul(0.5, angle)
    unit_b = bivector / _scalar_sqrt(bivector.norm_sq())
    c = _scalar_cos(half)
    s = _scalar_sin(half)
    return bivector.algebra.scalar(c) - unit_b * s


def rotor_between(u: Multivector, v: Multivector) -> Multivector:
    """Unit rotor ``R`` satisfying ``R * u_hat * ~R == v_hat`` in any dimension."""
    u._check_compat(v)
    alg = u.algebra
    u_hat = u.normalized()
    v_hat = v.normalized()
    raw = alg.one() + v_hat * u_hat
    nsq = raw.norm_sq()
    # Antiparallel numeric guard (v_hat == -u_hat): pick any orthogonal basis
    # vector to define a valid 180-degree rotation plane.
    if _is_numeric(nsq) and float(nsq) < 1e-24:
        if alg.dim < 2:
            raise ValueError("cannot construct 180-degree rotor in 1D")
        u_vec = u_hat.to_vector()
        # Pick basis axis with smallest |u_i| for numerical stability.
        min_axis = min(range(alg.dim), key=lambda i: abs(float(u_vec[i])))
        plane = u_hat.wedge(alg.basis(min_axis))
        return plane.normalized()
    return raw / _scalar_sqrt(nsq)


def rotate(v: Multivector, rotor: Multivector) -> Multivector:
    """Sandwich product ``R * v * ~R`` (grade-preserving for even rotors)."""
    v._check_compat(rotor)
    res = rotor * v * rotor.reverse()
    # Any even versor/rotor preserves every grade of `v`.
    if rotor.grades and all((g & 1) == 0 for g in rotor.grades) and v.grades:
        res = res.grades_project(v.grades)
    return res

