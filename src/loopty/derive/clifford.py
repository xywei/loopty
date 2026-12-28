"""Compile-time-pruned Geometric / Clifford Algebra ``Cl(p, q, r)`` for Loopty.

Write dimension-independent geometric algebra expressions once (reflections,
rotors, wedge/inner products, duals, rigid PGA motors, Minkowski boosts) and
compile them down to minimal, ``Real``-polymorphic scalar FMAs in Loopty
``@kernel``s with zero multivector array bloat:

- :class:`Signature`, :class:`CliffordAlgebra`: exact bitmask blade
  representation ``0 .. 2**(p + q + r) - 1`` with precomputed Cayley
  sign/metric table covering Euclidean ``Cl(d, 0)``, Projective Geometric
  Algebra ``Cl(3, 0, 1)``, and Minkowski ``Cl(1, 3)`` / ``Cl(3, 1)``.
- :class:`Multivector`: immutable sparse blade dictionary ``{mask: expr}``
  that works transparently on BOTH Python floats/ints AND Loopty kernel
  tracing expressions (``lanky.terms`` / ``pymbolic``), pruning all
  structurally zero blades at compile time.
- :func:`reflect`, :func:`rotor_from_plane`, :func:`rotor_between`,
  :func:`rotate`: dimension-independent Householder reflections and simple
  rotors unifying 2D complex rotation, 3D quaternions, and ``d``D rotations.
- :func:`lower_clifford_expr`, :func:`derive_clifford_kernel`: algebraic
  simplification, monomial cancellation, CSE ``let(...)`` hoisting, and
  verified Loopty ``@kernel`` synthesis with exact :class:`BladePruningStats`.

Heavy dependencies (``numpy``, ``loopy``, ``islpy``, ``lanky``, ``pymbolic``)
are imported lazily inside functions so importing this module preserves
Loopty's zero-heavy-import startup boundary.
"""

from __future__ import annotations

import linecache
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = [
    "BladePruningStats",
    "CliffordAlgebra",
    "DERIVE_METHODS",
    "LoweredCliffordExpr",
    "Multivector",
    "Signature",
    "derive_clifford_kernel",
    "lower_clifford_expr",
    "reflect",
    "rotate",
    "rotor_between",
    "rotor_from_plane",
    "verify_clifford_identities",
]


# ---------------------------------------------------------------------------
# Numeric vs symbolic scalar arithmetic (safe for Loopty tracing & floats)
# ---------------------------------------------------------------------------


def _is_numeric(x: Any) -> bool:
    """True for Python int/float or NumPy real scalars (never symbolic nodes)."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int | float):
        return True
    # Detect NumPy scalar without eagerly importing numpy.
    cls = type(x)
    if cls.__module__ == "numpy" and hasattr(x, "dtype") and not hasattr(
        x, "__len__"
    ):
        kind = getattr(x.dtype, "kind", "")
        return kind in ("i", "u", "f")
    return False


def _is_exact_zero(x: Any) -> bool:
    """Return True iff ``x`` is an exact numeric zero (never invokes symbolic bool)."""
    if _is_numeric(x):
        return float(x) == 0.0
    return False


def _is_exact_one(x: Any) -> bool:
    if _is_numeric(x):
        return float(x) == 1.0
    return False


def _is_exact_neg_one(x: Any) -> bool:
    if _is_numeric(x):
        return float(x) == -1.0
    return False


def _is_symbolic(x: Any) -> bool:
    return not _is_numeric(x)


def _scalar_neg(x: Any) -> Any:
    if _is_numeric(x):
        return -x
    # Avoid double-negation Product((-1, y)) bloat on pymbolic/lanky nodes.
    children = getattr(x, "children", None)
    if (
        children is not None
        and type(x).__name__ == "Product"
        and len(children) == 2
        and _is_exact_neg_one(children[0])
    ):
        return children[1]
    return -x


def _scalar_scale(sign: int, x: Any) -> Any:
    if sign == 0 or _is_exact_zero(x):
        return 0
    if sign == 1:
        return x
    if sign == -1:
        return _scalar_neg(x)
    if _is_numeric(x):
        return sign * x
    return sign * x


def _scalar_add(a: Any, b: Any) -> Any:
    if _is_exact_zero(a):
        return b
    if _is_exact_zero(b):
        return a
    if _is_numeric(a) and _is_numeric(b):
        res = a + b
        return 0 if float(res) == 0.0 else res
    return a + b


def _scalar_sub(a: Any, b: Any) -> Any:
    if _is_exact_zero(b):
        return a
    if _is_exact_zero(a):
        return _scalar_neg(b)
    if _is_numeric(a) and _is_numeric(b):
        res = a - b
        return 0 if float(res) == 0.0 else res
    return a - b


def _scalar_mul(a: Any, b: Any) -> Any:
    if _is_exact_zero(a) or _is_exact_zero(b):
        return 0
    if _is_exact_one(a):
        return b
    if _is_exact_one(b):
        return a
    if _is_exact_neg_one(a):
        return _scalar_neg(b)
    if _is_exact_neg_one(b):
        return _scalar_neg(a)
    if _is_numeric(a) and _is_numeric(b):
        return a * b
    return a * b


def _scalar_div(a: Any, b: Any) -> Any:
    if _is_exact_zero(a):
        return 0
    if _is_exact_zero(b):
        raise ZeroDivisionError("division by zero in Clifford algebra")
    if _is_exact_one(b):
        return a
    if _is_exact_neg_one(b):
        return _scalar_neg(a)
    if _is_numeric(a) and _is_numeric(b):
        return a / b
    return a / b


def _scalar_sqrt(x: Any) -> Any:
    if _is_numeric(x):
        return math.sqrt(float(x))
    import loopty.math as lm

    return lm.sqrt(x)


def _scalar_cos(x: Any) -> Any:
    if _is_numeric(x):
        return math.cos(float(x))
    import loopty.math as lm

    return lm.cos(x)


def _scalar_sin(x: Any) -> Any:
    if _is_numeric(x):
        return math.sin(float(x))
    import loopty.math as lm

    return lm.sin(x)


# ---------------------------------------------------------------------------
# 1. Signature & CliffordAlgebra Cl(p, q, r)
# ---------------------------------------------------------------------------


def _compute_cayley_sign(a: int, b: int, metric: tuple[int, ...]) -> int:
    """Exact sign/metric coefficient in ``{-1, 0, +1}`` for ``e_a * e_b``."""
    # Count anticommutation swaps: each bit i in `a` passes every bit j < i in `b`.
    swaps = 0
    tmp = a >> 1
    while tmp:
        swaps += (tmp & b).bit_count()
        tmp >>= 1
    sign = -1 if (swaps & 1) else 1

    # Apply metric for common basis vectors.
    common = a & b
    while common:
        lsb = common & -common
        idx = lsb.bit_length() - 1
        m = metric[idx]
        if m == 0:
            return 0
        if m < 0:
            sign = -sign
        common ^= lsb
    return sign


@dataclass(frozen=True)
class Signature:
    """Metric signature ``(p, q, r)`` for Clifford algebra ``Cl(p, q, r)``.

    - ``p`` basis vectors with ``e_i^2 = +1``
    - ``q`` basis vectors with ``e_i^2 = -1``
    - ``r`` basis vectors with ``e_i^2 = 0`` (degenerate / projective)
    """

    p: int
    q: int = 0
    r: int = 0

    def __post_init__(self) -> None:
        for name, val in (("p", self.p), ("q", self.q), ("r", self.r)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(
                    f"Signature.{name} must be an integer >= 0, got {val!r}"
                )
        if self.p + self.q + self.r < 1:
            raise ValueError("Signature requires p + q + r >= 1")

    @property
    def dim(self) -> int:
        return self.p + self.q + self.r

    @property
    def num_blades(self) -> int:
        return 1 << self.dim

    @property
    def metric(self) -> tuple[int, ...]:
        return (1,) * self.p + (-1,) * self.q + (0,) * self.r

    @property
    def is_euclidean(self) -> bool:
        return self.q == 0 and self.r == 0

    @property
    def is_degenerate(self) -> bool:
        return self.r > 0

    def blade_name(self, mask: int) -> str:
        """Human-readable blade name (``'1'``, ``'e1'``, ``'e12'``, ...)."""
        if mask < 0 or mask >= self.num_blades:
            raise ValueError(f"blade mask {mask} out of range for {self}")
        if mask == 0:
            return "1"
        axes = [str(i + 1) for i in range(self.dim) if (mask >> i) & 1]
        sep = "_" if self.dim >= 10 else ""
        return "e" + sep.join(axes)


class CliffordAlgebra:
    """Clifford / Geometric Algebra ``Cl(p, q, r)`` with bitmask blades.

    Immutable after construction so instances can be captured safely inside
    Loopty ``@kernel`` bodies during symbolic tracing without triggering
    outside-state mutation checks.
    """

    __slots__ = (
        "_signature",
        "_dim",
        "_num_blades",
        "_metric",
        "_cayley_table",
        "_name_to_mask",
    )

    def __init__(self, p: int | Signature, q: int = 0, r: int = 0) -> None:
        sig = p if isinstance(p, Signature) else Signature(p, q, r)
        self._signature = sig
        self._dim = sig.dim
        self._num_blades = sig.num_blades
        self._metric = sig.metric
        # Precompute full flat Cayley sign/metric table once for dim <= 6
        # (<= 4096 ints); larger dims fall back to O(dim) bitmask compute.
        if self._dim <= 6:
            n = self._num_blades
            self._cayley_table: tuple[int, ...] | None = tuple(
                _compute_cayley_sign(a, b, self._metric)
                for a in range(n)
                for b in range(n)
            )
            self._name_to_mask: Mapping[str, int] = MappingProxyType(
                {sig.blade_name(m): m for m in range(n)}
            )
        else:
            self._cayley_table = None
            self._name_to_mask = MappingProxyType({})

    @property
    def signature(self) -> Signature:
        return self._signature

    @property
    def p(self) -> int:
        return self._signature.p

    @property
    def q(self) -> int:
        return self._signature.q

    @property
    def r(self) -> int:
        return self._signature.r

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def num_blades(self) -> int:
        return self._num_blades

    @property
    def metric(self) -> tuple[int, ...]:
        return self._metric

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CliffordAlgebra):
            return NotImplemented
        return self._signature == other._signature

    def __hash__(self) -> int:
        return hash(self._signature)

    def __repr__(self) -> str:
        s = self._signature
        if s.r:
            return f"CliffordAlgebra({s.p}, {s.q}, {s.r})"
        return f"CliffordAlgebra({s.p}, {s.q})"

    def cayley_sign(self, a: int, b: int) -> int:
        """Exact sign/metric factor in ``{-1, 0, +1}`` for ``e_a * e_b``."""
        if self._cayley_table is not None:
            return self._cayley_table[a * self._num_blades + b]
        return _compute_cayley_sign(a, b, self._metric)

    def blade_product(self, a: int, b: int) -> tuple[int, int]:
        """Return ``(result_mask, sign)`` for basis product ``e_a * e_b``."""
        sign = self.cayley_sign(a, b)
        return (0, 0) if sign == 0 else (a ^ b, sign)

    def blade_name(self, mask: int) -> str:
        return self._signature.blade_name(mask)

    def mask_for(self, key: int | str) -> int:
        """Resolve a blade bitmask or blade name (e.g. ``'e12'``) to a mask."""
        if isinstance(key, int) and not isinstance(key, bool):
            if 0 <= key < self._num_blades:
                return key
            raise ValueError(
                f"blade mask {key} out of range [0, {self._num_blades})"
            )
        if isinstance(key, str):
            if key in self._name_to_mask:
                return self._name_to_mask[key]
            if key == "1":
                return 0
            if key.startswith("e") and len(key) > 1:
                body = key[1:]
                parts = body.split("_") if "_" in body else list(body)
                mask = 0
                for tok in parts:
                    idx = int(tok) - 1
                    if not (0 <= idx < self._dim):
                        raise ValueError(f"invalid blade name {key!r} for {self}")
                    mask |= 1 << idx
                return mask
        raise ValueError(f"invalid blade key {key!r} for {self}")

    def grade_masks(self, grade: int) -> tuple[int, ...]:
        """All blade bitmasks of exact ``grade`` in ascending mask order."""
        if grade < 0 or grade > self._dim:
            return ()
        return tuple(
            m for m in range(self._num_blades) if m.bit_count() == grade
        )

    def even_masks(self) -> tuple[int, ...]:
        """All even-grade blade bitmasks (the rotor / Spin subalgebra)."""
        return tuple(
            m for m in range(self._num_blades) if (m.bit_count() & 1) == 0
        )

    # -- Constructors -------------------------------------------------------

    def zero(self) -> Multivector:
        return Multivector(self, {})

    def one(self) -> Multivector:
        return Multivector(self, {0: 1})

    def scalar(self, value: Any) -> Multivector:
        return Multivector(self, {} if _is_exact_zero(value) else {0: value})

    def basis(self, axis: int) -> Multivector:
        """0-based basis vector ``e_{axis + 1}``."""
        if not (0 <= axis < self._dim):
            raise IndexError(f"basis axis {axis} out of range for {self}")
        return Multivector(self, {1 << axis: 1})

    def e(self, index_1based: int) -> Multivector:
        """1-based basis vector ``e_1 .. e_n``."""
        return self.basis(index_1based - 1)

    def blade(self, *axes_0based: int) -> Multivector:
        """Wedge of 0-based basis vectors (returns signed basis blade)."""
        acc = self.one()
        for axis in axes_0based:
            acc = acc.wedge(self.basis(axis))
        return acc

    def pseudoscalar(self) -> Multivector:
        """Unit pseudoscalar ``I = e_1 e_2 ... e_n``."""
        return Multivector(self, {(1 << self._dim) - 1: 1})

    def vector(self, components: Sequence[Any]) -> Multivector:
        """Construct a grade-1 vector from ``dim`` scalar/symbolic components."""
        comps = tuple(components)
        if len(comps) != self._dim:
            raise ValueError(
                f"{self}.vector expects {self._dim} components, got {len(comps)}"
            )
        return Multivector(
            self,
            {
                1 << i: c
                for i, c in enumerate(comps)
                if not _is_exact_zero(c)
            },
        )

    def bivector(
        self, components: Sequence[Any] | Mapping[int | str, Any]
    ) -> Multivector:
        """Construct a grade-2 bivector from ordered masks or a mapping."""
        masks = self.grade_masks(2)
        if isinstance(components, Mapping):
            blades: dict[int, Any] = {}
            for k, v in components.items():
                m = self.mask_for(k)
                if m.bit_count() != 2:
                    raise ValueError(
                        f"blade {self.blade_name(m)} is not grade 2"
                    )
                if not _is_exact_zero(v):
                    blades[m] = v
            return Multivector(self, blades)
        comps = tuple(components)
        if len(comps) != len(masks):
            raise ValueError(
                f"{self}.bivector expects {len(masks)} components, "
                f"got {len(comps)}"
            )
        return Multivector(
            self,
            {m: c for m, c in zip(masks, comps, strict=True) if not _is_exact_zero(c)},
        )

    def multivector(self, blades: Mapping[int | str, Any]) -> Multivector:
        """Construct a sparse :class:`Multivector` from ``{mask_or_name: val}``."""
        parsed: dict[int, Any] = {}
        for k, v in blades.items():
            if _is_exact_zero(v):
                continue
            m = self.mask_for(k)
            parsed[m] = _scalar_add(parsed[m], v) if m in parsed else v
        return Multivector(self, parsed)

    # -- Geometric operations (bound convenience methods) -------------------

    def reflect(self, v: Multivector, normal: Multivector) -> Multivector:
        """Dimension-independent Householder reflection ``-n * v * n.inv()``."""
        return reflect(v, normal)

    def rotor_from_plane(
        self, bivector: Multivector, angle: Any
    ) -> Multivector:
        """Simple rotor ``cos(angle/2) - sin(angle/2) * unit_bivector``."""
        return rotor_from_plane(bivector, angle)

    def rotor_between(self, u: Multivector, v: Multivector) -> Multivector:
        """Unit rotor rotating vector ``u`` onto the direction of ``v``."""
        return rotor_between(u, v)

    def rotate(self, v: Multivector, rotor: Multivector) -> Multivector:
        """Sandwich application ``R * v * R.reverse()``."""
        return rotate(v, rotor)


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


# ---------------------------------------------------------------------------
# 4. Symbolic polynomial simplification, cancellation, and CSE
# ---------------------------------------------------------------------------


def _expr_key(expr: Any) -> str:
    """Canonical structural key for sorting commutative product factors."""
    return repr(expr)


def _float_or_int(val: float) -> int | float:
    if val == 0.0:
        return 0
    if val.is_integer() and abs(val) < 1e15:
        return int(val)
    return val


def _as_poly(
    expr: Any,
    atoms: dict[str, Any],
) -> dict[tuple[str, ...], float] | None:
    """Convert a polynomial subexpression to ``{sorted_atom_keys: coeff}``.

    Keys are canonical strings (stored alongside ``atoms[key] = node``) so
    polynomial normalization never calls ``hash()`` or ``==`` on ``lanky.terms``
    nodes (avoiding both ``SymbolicBoolError`` and ``pymbolic`` deprecations).
    Non-polynomial nodes (``Quotient``, ``Call``, etc.) are treated as atomic
    leaves, while ``Quotient(num, den)`` with a polynomial numerator distributes
    ``1 / den`` so common denominators combine cleanly.
    """
    import pymbolic.primitives as p

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        VAR_TYPES,
    )

    max_terms = 512

    if _is_numeric(expr):
        v = float(expr)
        return {} if v == 0.0 else {(): v}

    if isinstance(expr, ADD_TYPES):
        acc: dict[tuple[str, ...], float] = {}
        for child in expr.children:
            sub = _as_poly(child, atoms)
            if sub is None:
                return None
            for mon, coeff in sub.items():
                nv = acc.get(mon, 0.0) + coeff
                if nv == 0.0:
                    acc.pop(mon, None)
                else:
                    acc[mon] = nv
            if len(acc) > max_terms:
                return None
        return acc

    if isinstance(expr, PRODUCT_TYPES):
        acc = {(): 1.0}
        for child in expr.children:
            sub = _as_poly(child, atoms)
            if sub is None:
                return None
            if not sub:
                return {}
            nxt: dict[tuple[str, ...], float] = {}
            for m1, c1 in acc.items():
                for m2, c2 in sub.items():
                    merged = tuple(sorted(m1 + m2))
                    nv = nxt.get(merged, 0.0) + c1 * c2
                    if nv == 0.0:
                        nxt.pop(merged, None)
                    else:
                        nxt[merged] = nv
                if len(nxt) > max_terms:
                    return None
            acc = nxt
        return acc

    if isinstance(expr, QUOTIENT_TYPES):
        num = _simplify_expr(expr.numerator)
        den = _simplify_expr(expr.denominator)
        if _is_exact_zero(num):
            return {}
        if _is_numeric(den):
            inv_d = 1.0 / float(den)
            sub = _as_poly(num, atoms)
            if sub is not None:
                return {m: c * inv_d for m, c in sub.items()}
        # Factor out common denominator `1 / den` as an atomic leaf when
        # numerator is polynomial so `a/d + b/d` combines!
        inv_leaf = p.Quotient(1.0, den)
        inv_key = _expr_key(inv_leaf)
        atoms[inv_key] = inv_leaf
        sub_num = _as_poly(num, atoms)
        if sub_num is not None:
            out: dict[tuple[str, ...], float] = {}
            for m, c in sub_num.items():
                merged = tuple(sorted((*m, inv_key)))
                nv = out.get(merged, 0.0) + c
                if nv == 0.0:
                    out.pop(merged, None)
                else:
                    out[merged] = nv
            return out
        q_node = p.Quotient(num, den)
        q_key = _expr_key(q_node)
        atoms[q_key] = q_node
        return {(q_key,): 1.0}

    if isinstance(expr, CALL_TYPES):
        new_params = tuple(_simplify_expr(arg) for arg in expr.parameters)
        fn = (
            p.Variable(expr.function.name)
            if isinstance(expr.function, VAR_TYPES)
            else expr.function
        )
        rebuilt = p.Call(fn, new_params)
        key = _expr_key(rebuilt)
        atoms[key] = rebuilt
        return {(key,): 1.0}

    if isinstance(expr, VAR_TYPES):
        node = p.Variable(expr.name)
        key = _expr_key(node)
        atoms[key] = node
        return {(key,): 1.0}

    key = _expr_key(expr)
    atoms[key] = expr
    return {(key,): 1.0}


def _poly_to_expr(
    poly: dict[tuple[str, ...], float],
    atoms: Mapping[str, Any],
) -> Any:
    """Rebuild a minimal pymbolic expression from canonical monomial map."""
    import pymbolic.primitives as p

    if not poly:
        return 0

    terms: list[Any] = []
    for mon in sorted(poly, key=lambda m: (len(m), m)):
        coeff = _float_or_int(poly[mon])
        if coeff == 0:
            continue
        if not mon:
            terms.append(coeff)
            continue
        factors: list[Any] = []
        if coeff != 1:
            factors.append(coeff)
        factors.extend(atoms[k] for k in mon)
        if len(factors) == 1:
            terms.append(factors[0])
        else:
            terms.append(p.Product(tuple(factors)))

    if not terms:
        return 0
    if len(terms) == 1:
        return terms[0]
    return p.Sum(tuple(terms))


def _simplify_expr(expr: Any) -> Any:
    """Simplify a scalar expression via polynomial normalization & cancellation."""
    if _is_numeric(expr):
        return _float_or_int(float(expr))
    atoms: dict[str, Any] = {}
    poly = _as_poly(expr, atoms)
    if poly is None:
        return expr
    return _poly_to_expr(poly, atoms)


def _count_ops(expr: Any) -> tuple[int, int]:
    """Return ``(scalar_muls, scalar_adds)`` in an expression tree."""
    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    if _is_numeric(expr) or isinstance(expr, VAR_TYPES | SUBSCRIPT_TYPES):
        return (0, 0)
    if isinstance(expr, ADD_TYPES):
        muls = 0
        adds = max(0, len(expr.children) - 1)
        for ch in expr.children:
            cm, ca = _count_ops(ch)
            muls += cm
            adds += ca
        return (muls, adds)
    if isinstance(expr, PRODUCT_TYPES):
        # Don't count unary negation `(-1) * x` as a multiply.
        non_neg_one = [ch for ch in expr.children if not _is_exact_neg_one(ch)]
        muls = max(0, len(non_neg_one) - 1)
        adds = 0
        for ch in expr.children:
            cm, ca = _count_ops(ch)
            muls += cm
            adds += ca
        return (muls, adds)
    if isinstance(expr, QUOTIENT_TYPES):
        m1, a1 = _count_ops(expr.numerator)
        m2, a2 = _count_ops(expr.denominator)
        return (m1 + m2 + 1, a1 + a2)
    if isinstance(expr, CALL_TYPES):
        muls, adds = 0, 0
        for arg in expr.parameters:
            cm, ca = _count_ops(arg)
            muls += cm
            adds += ca
        return (muls, adds)
    return (0, 0)


def _extract_cse(
    exprs: Mapping[int, Any],
) -> tuple[tuple[tuple[str, Any], ...], dict[int, Any]]:
    """Hoist repeated non-trivial subexpressions (``Call``, ``Quotient``,
    multi-term ``Sum`` / ``Product``) into ordered ``let`` bindings.
    """
    import pymbolic.primitives as p

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    counts: dict[str, int] = {}
    nodes_by_key: dict[str, Any] = {}
    order: list[str] = []

    def _is_hoistable(node: Any) -> bool:
        if isinstance(node, CALL_TYPES | QUOTIENT_TYPES):
            return True
        if isinstance(node, ADD_TYPES) and len(node.children) >= 2:
            return True
        if isinstance(node, PRODUCT_TYPES):
            real_factors = [c for c in node.children if not _is_exact_neg_one(c)]
            return len(real_factors) >= 2
        return False

    def _visit(node: Any) -> None:
        if _is_numeric(node) or isinstance(node, VAR_TYPES | SUBSCRIPT_TYPES):
            return
        if isinstance(node, ADD_TYPES | PRODUCT_TYPES):
            for ch in node.children:
                _visit(ch)
        elif isinstance(node, QUOTIENT_TYPES):
            _visit(node.numerator)
            _visit(node.denominator)
        elif isinstance(node, CALL_TYPES):
            for arg in node.parameters:
                _visit(arg)
        if _is_hoistable(node):
            key = repr(node)
            if key not in counts:
                counts[key] = 1
                nodes_by_key[key] = node
                order.append(key)
            else:
                counts[key] += 1

    for expr in exprs.values():
        _visit(expr)

    # Hoist subexpressions used >= 2 times (and expensive Call/Quotient >= 2).
    hoist_keys = [k for k in order if counts[k] >= 2]
    if not hoist_keys:
        return (), dict(exprs)

    key_to_var: dict[str, Any] = {}
    bindings: list[tuple[str, Any]] = []

    def _subst(node: Any, *, skip_key: str | None = None) -> Any:
        key = repr(node)
        if key != skip_key and key in key_to_var:
            return key_to_var[key]
        if isinstance(node, ADD_TYPES):
            return p.Sum(tuple(_subst(ch) for ch in node.children))
        if isinstance(node, PRODUCT_TYPES):
            return p.Product(tuple(_subst(ch) for ch in node.children))
        if isinstance(node, QUOTIENT_TYPES):
            return p.Quotient(_subst(node.numerator), _subst(node.denominator))
        if isinstance(node, CALL_TYPES):
            return p.Call(
                node.function, tuple(_subst(arg) for arg in node.parameters)
            )
        return node

    for idx, key in enumerate(hoist_keys):
        tname = f"_cse_{idx}"
        rhs = _subst(nodes_by_key[key], skip_key=key)
        bindings.append((tname, rhs))
        key_to_var[key] = p.Variable(tname)

    rewritten = {m: _subst(e) for m, e in exprs.items()}
    return tuple(bindings), rewritten


def _render_python_expr(
    expr: Any,
    var_map: Mapping[str, str],
) -> tuple[str, set[str]]:
    """Render a pymbolic/lanky expression into Python source for ``@kernel``.

    Returns ``(code_str, math_fns_used)``.
    """
    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        VAR_TYPES,
    )

    used_math: set[str] = set()

    def _rec(node: Any) -> str:
        if _is_numeric(node):
            val = float(node)
            if val == 0.0:
                return "0.0"
            return repr(val)
        if isinstance(node, VAR_TYPES):
            return var_map.get(node.name, node.name)
        if isinstance(node, ADD_TYPES):
            parts = [_rec(ch) for ch in node.children]
            return "(" + " + ".join(parts) + ")"
        if isinstance(node, PRODUCT_TYPES):
            ch = node.children
            if len(ch) == 2 and _is_exact_neg_one(ch[0]):
                return f"(-{_rec(ch[1])})"
            parts = [_rec(c) for c in ch]
            return "(" + " * ".join(parts) + ")"
        if isinstance(node, QUOTIENT_TYPES):
            return f"({_rec(node.numerator)} / {_rec(node.denominator)})"
        if isinstance(node, CALL_TYPES):
            fn_name = (
                node.function.name
                if isinstance(node.function, VAR_TYPES)
                else str(node.function)
            )
            used_math.add(fn_name)
            args = ", ".join(_rec(a) for a in node.parameters)
            return f"{fn_name}({args})"
        raise TypeError(f"unsupported expression node in Clifford lowering: {node!r}")

    return _rec(expr), used_math


# ---------------------------------------------------------------------------
# 5. BladePruningStats, lower_clifford_expr, derive_clifford_kernel
# ---------------------------------------------------------------------------


def _resolve_input_masks(
    algebra: CliffordAlgebra,
    spec: str | int | Sequence[int],
) -> tuple[int, ...]:
    """Resolve an input blade specification to an ordered tuple of masks."""
    if isinstance(spec, str):
        kind = spec.lower()
        if kind == "scalar":
            return (0,)
        if kind == "vector":
            return algebra.grade_masks(1)
        if kind == "bivector":
            return algebra.grade_masks(2)
        if kind == "trivector":
            return algebra.grade_masks(3)
        if kind == "pseudoscalar":
            return ((1 << algebra.dim) - 1,)
        if kind in ("rotor", "even", "motor"):
            return algebra.even_masks()
        if kind == "odd":
            return tuple(
                m for m in range(algebra.num_blades) if (m.bit_count() & 1) == 1
            )
        if kind in ("full", "multivector"):
            return tuple(range(algebra.num_blades))
        raise ValueError(
            f"unknown Clifford input spec {spec!r}; expected one of "
            "'scalar', 'vector', 'bivector', 'trivector', 'pseudoscalar', "
            "'rotor', 'even', 'odd', 'full', a grade int, or blade masks"
        )
    if isinstance(spec, int) and not isinstance(spec, bool):
        masks = algebra.grade_masks(spec)
        if not masks:
            raise ValueError(f"no blades of grade {spec} in {algebra}")
        return masks
    masks = tuple(algebra.mask_for(m) for m in spec)
    if not masks:
        raise ValueError("input blade mask sequence must be nonempty")
    return masks


@dataclass(frozen=True)
class BladePruningStats:
    """Compile-time blade-pruning and scalar FMA statistics."""

    algebra_dim: int
    total_blades: int
    active_output_blades: int
    pruned_output_blades: int
    input_blade_counts: Mapping[str, int]
    cse_bindings: int
    scalar_muls: int
    scalar_adds: int

    @property
    def pruned_fraction(self) -> float:
        return self.pruned_output_blades / self.total_blades


@dataclass(frozen=True)
class LoweredCliffordExpr:
    """Result of symbolically lowering a Clifford algebra expression."""

    algebra: CliffordAlgebra
    input_masks: Mapping[str, tuple[int, ...]]
    output_masks: tuple[int, ...]
    cse_bindings: tuple[tuple[str, Any], ...]
    output_exprs: Mapping[int, Any]
    stats: BladePruningStats


def lower_clifford_expr(
    algebra: CliffordAlgebra,
    inputs: Mapping[str, str | int | Sequence[int]],
    expr_fn: Callable[..., Multivector | Any],
    *,
    cse: bool = True,
) -> LoweredCliffordExpr:
    """Symbolically evaluate and prune a Clifford expression to minimal scalars.

    Parameters
    ----------
    algebra:
        Target :class:`CliffordAlgebra`.
    inputs:
        Mapping ``{arg_name: spec}`` where ``spec`` is ``'scalar'``,
        ``'vector'``, ``'bivector'``, ``'rotor'``, ``'full'``, an integer
        grade, or an explicit sequence of blade masks. Note: ``'scalar'``
        inputs are passed to ``expr_fn`` as plain symbolic scalars if
        ``expr_fn`` uses them as angles/weights, OR as a scalar
        :class:`Multivector` — wait: to make both seamless, inputs with spec
        ``'scalar'`` are passed as plain symbolic scalars, while all multivector
        specs (``'vector'``, ``'bivector'``, ``'rotor'``, ``'full'``, grade
        int, or mask tuple) are passed as :class:`Multivector`!
    expr_fn:
        Callable accepting ``**sym_inputs`` and returning a
        :class:`Multivector` (or scalar expression).
    cse:
        Whether to hoist repeated subexpressions into ``let`` bindings.
    """
    import pymbolic.primitives as p

    if not inputs:
        raise ValueError("inputs must be a nonempty mapping")

    input_masks: dict[str, tuple[int, ...]] = {}
    sym_args: dict[str, Any] = {}
    for arg_name, spec in inputs.items():
        if not arg_name.isidentifier():
            raise ValueError(f"invalid input name {arg_name!r}")
        masks = _resolve_input_masks(algebra, spec)
        input_masks[arg_name] = masks
        if isinstance(spec, str) and spec.lower() == "scalar":
            sym_args[arg_name] = p.Variable(f"{arg_name}__s")
        else:
            sym_args[arg_name] = Multivector(
                algebra,
                {m: p.Variable(f"{arg_name}__b{idx}") for idx, m in enumerate(masks)},
            )

    result = expr_fn(**sym_args)
    if not isinstance(result, Multivector):
        result = algebra.scalar(result)
    elif result.algebra != algebra:
        raise ValueError(
            f"expr_fn returned Multivector in {result.algebra}, expected {algebra}"
        )

    # Simplify every output blade and prune exact cancellations to zero.
    simplified: dict[int, Any] = {}
    for m, expr in result.blades.items():
        s_expr = _simplify_expr(expr)
        if not _is_exact_zero(s_expr):
            simplified[m] = s_expr

    if cse and simplified:
        cse_bindings, final_exprs = _extract_cse(simplified)
    else:
        cse_bindings = ()
        final_exprs = simplified

    output_masks = tuple(sorted(final_exprs))
    total_muls = 0
    total_adds = 0
    for _, rhs in cse_bindings:
        cm, ca = _count_ops(rhs)
        total_muls += cm
        total_adds += ca
    for m in output_masks:
        cm, ca = _count_ops(final_exprs[m])
        total_muls += cm
        total_adds += ca

    stats = BladePruningStats(
        algebra_dim=algebra.dim,
        total_blades=algebra.num_blades,
        active_output_blades=len(output_masks),
        pruned_output_blades=algebra.num_blades - len(output_masks),
        input_blade_counts=MappingProxyType(
            {k: len(v) for k, v in input_masks.items()}
        ),
        cse_bindings=len(cse_bindings),
        scalar_muls=total_muls,
        scalar_adds=total_adds,
    )
    return LoweredCliffordExpr(
        algebra=algebra,
        input_masks=MappingProxyType(input_masks),
        output_masks=output_masks,
        cse_bindings=cse_bindings,
        output_exprs=MappingProxyType(final_exprs),
        stats=stats,
    )


def derive_clifford_kernel(
    algebra: CliffordAlgebra,
    inputs: Mapping[str, str | int | Sequence[int]],
    expr_fn: Callable[..., Multivector | Any],
    *,
    name: str = "clifford_kernel",
    batched: bool = True,
    uniform_inputs: Sequence[str] = (),
    dtype: Any = None,
    cse: bool = True,
    output_name: str = "out",
) -> Any:
    """Derive a verified, ``Real``-polymorphic Loopty ``@kernel`` from a
    dimension-independent Clifford algebra expression.

    Compiles straight to minimal scalar FMAs over ONLY the active input and
    output blades (zero ``2**d`` multivector array bloat), with ``0 REFUTED``
    under ``IslOracle()``.

    The returned :class:`~loopty.Kernel` carries ``.clifford_meta``
    (:class:`LoweredCliffordExpr`) and ``.pruning_stats``
    (:class:`BladePruningStats`).
    """
    import loopty.math as lm
    from loopty import Arr, Fin, Real, kernel, let

    if not name.isidentifier():
        raise ValueError(f"kernel name must be a valid identifier, got {name!r}")
    if not output_name.isidentifier() or output_name in inputs:
        raise ValueError(f"invalid output_name {output_name!r}")

    uniform_set = frozenset(uniform_inputs)
    unknown_uniform = uniform_set - set(inputs)
    if unknown_uniform:
        raise ValueError(
            f"uniform_inputs references unknown inputs: {sorted(unknown_uniform)}"
        )

    lowered = lower_clifford_expr(algebra, inputs, expr_fn, cse=cse)
    if not lowered.output_masks:
        raise ValueError(
            "Clifford expression simplified identically to 0 (no active output blades)"
        )

    dtype_expr = "Real" if dtype is None else "_T"
    scalar_inputs = {
        k
        for k, spec in inputs.items()
        if isinstance(spec, str) and spec.lower() == "scalar"
    }

    # Build kernel signature and symbolic-var -> Python-access map.
    params: list[str] = []
    var_map: dict[str, str] = {}
    for arg_name, masks in lowered.input_masks.items():
        is_uniform = (not batched) or (arg_name in uniform_set)
        if arg_name in scalar_inputs:
            if is_uniform:
                params.append(f"    {arg_name}: {dtype_expr},")
                var_map[f"{arg_name}__s"] = arg_name
            else:
                params.append(f"    {arg_name}: Arr[Fin[N], {dtype_expr}],")
                var_map[f"{arg_name}__s"] = f"{arg_name}[idx]"
        else:
            k = len(masks)
            if is_uniform:
                params.append(f"    {arg_name}: Arr[Fin[{k}], {dtype_expr}],")
                for idx in range(k):
                    var_map[f"{arg_name}__b{idx}"] = f"{arg_name}[{idx}]"
            else:
                params.append(
                    f"    {arg_name}: Arr[Fin[N], Fin[{k}], {dtype_expr}],"
                )
                for idx in range(k):
                    var_map[f"{arg_name}__b{idx}"] = f"{arg_name}[idx, {idx}]"

    out_k = len(lowered.output_masks)
    scalar_output = lowered.output_masks == (0,)
    if batched:
        if scalar_output:
            params.append(f"    {output_name}: Arr[Fin[N], {dtype_expr}],")
        else:
            params.append(
                f"    {output_name}: Arr[Fin[N], Fin[{out_k}], {dtype_expr}],"
            )
    else:
        params.append(f"    {output_name}: Arr[Fin[{out_k}], {dtype_expr}],")

    # Render body statements.
    body_lines: list[str] = []
    used_math: set[str] = set()
    indent = "        " if batched else "    "

    for tname, rhs in lowered.cse_bindings:
        rhs_code, m_used = _render_python_expr(rhs, var_map)
        used_math |= m_used
        body_lines.append(f"{indent}{tname} = let({rhs_code})")

    for out_idx, mask in enumerate(lowered.output_masks):
        rhs_code, m_used = _render_python_expr(lowered.output_exprs[mask], var_map)
        used_math |= m_used
        if batched:
            lhs = (
                f"{output_name}[idx]"
                if scalar_output
                else f"{output_name}[idx, {out_idx}]"
            )
        else:
            lhs = f"{output_name}[{out_idx}]"
        body_lines.append(f"{indent}{lhs} = {rhs_code}")

    lines = [
        "from __future__ import annotations",
        "",
        "@kernel",
        f"def {name}(",
        *params,
        "):",
    ]
    if batched:
        lines.append(f"    for idx in {output_name}.dom:")
    lines.extend(body_lines)
    source = "\n".join(lines) + "\n"

    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "Real": Real,
        "kernel": kernel,
        "let": let,
    }
    if dtype is not None:
        ns["_T"] = dtype
    for fn_name in sorted(used_math):
        if hasattr(lm, fn_name):
            ns[fn_name] = getattr(lm, fn_name)
        else:
            raise ValueError(
                f"unsupported math function {fn_name!r} in Clifford kernel"
            )

    filename = f"<loopty.derive.clifford:{name}>"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    exec(compile(source, filename, "exec"), ns)  # noqa: S102
    knl = ns[name]
    knl.clifford_meta = lowered
    knl.pruning_stats = lowered.stats
    return knl


# ---------------------------------------------------------------------------
# 6. Algebraic identity verification suite
# ---------------------------------------------------------------------------


def verify_clifford_identities(
    algebra: CliffordAlgebra,
    *,
    rng_seed: int = 0,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Verify fundamental Clifford identities numerically on ``algebra``.

    Checks (as applicable to ``algebra``):
    - reflection involution ``reflect(reflect(v, n), n) == v``
    - reflection norm preservation ``|reflect(v, n)|^2 == |v|^2``
    - rotor unitarity ``R * ~R == 1`` (for ``dim >= 2`` Euclidean)
    - rotor norm preservation ``|R v ~R|^2 == |v|^2``
    - ``rotor_between(u, v)`` aligns ``u_hat`` to ``v_hat``
    - 2D rotor matches ``[[cos, -sin], [sin, cos]]``
    - 3D wedge dual matches ``np.cross`` and 3D rotor matches Rodrigues formula
    """
    import numpy as np

    rng = np.random.default_rng(rng_seed)
    d = algebra.dim
    errors: dict[str, float] = {}

    if algebra.signature.is_euclidean:
        v_arr = rng.standard_normal(d)
        n_arr = rng.standard_normal(d)
        if np.linalg.norm(n_arr) < 1e-6:
            n_arr[0] = 1.0
        v = algebra.vector(v_arr)
        n = algebra.vector(n_arr)

        # Reflection involution & norm preservation.
        r1 = reflect(v, n)
        r2 = reflect(r1, n)
        errors["reflect_involution"] = float(
            np.max(np.abs(np.array(r2.to_vector()) - v_arr))
        )
        errors["reflect_norm_preserve"] = abs(
            float(r1.norm_sq()) - float(v.norm_sq())
        )

        if d >= 2:
            # Rotor from simple plane bivector.
            plane = algebra.basis(0).wedge(algebra.basis(1))
            angle = float(rng.uniform(-math.pi, math.pi))
            R = rotor_from_plane(plane, angle)
            rr = R * R.reverse()
            errors["rotor_unitarity"] = max(
                abs(float(rr.scalar_part) - 1.0),
                max(
                    (abs(float(c)) for m, c in rr.blades.items() if m != 0),
                    default=0.0,
                ),
            )
            vr = rotate(v, R)
            errors["rotor_norm_preserve"] = abs(
                float(vr.norm_sq()) - float(v.norm_sq())
            )

            # rotor_between
            u_arr = rng.standard_normal(d)
            w_arr = rng.standard_normal(d)
            u_mv = algebra.vector(u_arr)
            w_mv = algebra.vector(w_arr)
            R_uw = rotor_between(u_mv, w_mv)
            mapped = rotate(u_mv.normalized(), R_uw)
            errors["rotor_between"] = float(
                np.max(
                    np.abs(
                        np.array(mapped.to_vector())
                        - w_arr / np.linalg.norm(w_arr)
                    )
                )
            )

        if d == 2:
            theta = 0.73
            R2 = rotor_from_plane(algebra.blade(0, 1), theta)
            c, s = math.cos(theta), math.sin(theta)
            rot_mat = np.array([[c, -s], [s, c]])
            got = np.array(rotate(v, R2).to_vector())
            errors["rotor_2d_matrix"] = float(np.max(np.abs(got - rot_mat @ v_arr)))

        if d == 3:
            a_arr = rng.standard_normal(3)
            b_arr = rng.standard_normal(3)
            cross_mv = algebra.vector(a_arr).wedge(algebra.vector(b_arr)).dual()
            errors["wedge_3d_dual_cross"] = float(
                np.max(np.abs(np.array(cross_mv.to_vector()) - np.cross(a_arr, b_arr)))
            )
            axis = rng.standard_normal(3)
            axis /= np.linalg.norm(axis)
            theta = 1.17
            # Bivector dual to axis k: B = k * I_3 = k_x e23 - k_y e13 + k_z e12
            B = algebra.vector(axis) * algebra.pseudoscalar()
            R3 = rotor_from_plane(B, theta)
            got3 = np.array(rotate(v, R3).to_vector())
            # Rodrigues formula
            c, s = math.cos(theta), math.sin(theta)
            rodrigues = (
                v_arr * c
                + np.cross(axis, v_arr) * s
                + axis * float(np.dot(axis, v_arr)) * (1.0 - c)
            )
            errors["rotor_3d_rodrigues"] = float(
                np.max(np.abs(got3 - rodrigues))
            )

    for name, err in errors.items():
        if err > tol:
            raise AssertionError(
                f"Clifford identity {name!r} failed on {algebra}: err={err} > tol={tol}"
            )
    return errors


DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "clifford_algebra": CliffordAlgebra,
    "clifford_reflect": reflect,
    "clifford_rotor": rotor_from_plane,
    "clifford_rotor_between": rotor_between,
    "clifford_rotate": rotate,
    "lower_clifford_expr": lower_clifford_expr,
    "derive_clifford_kernel": derive_clifford_kernel,
    "verify_clifford_identities": verify_clifford_identities,
}
