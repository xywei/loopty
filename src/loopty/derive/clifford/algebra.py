"""Signature and CliffordAlgebra Cl(p, q, r) with precomputed Cayley tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .multivector import (
    Multivector,
    reflect,
    rotate,
    rotor_between,
    rotor_from_plane,
)
from .scalars import _is_exact_zero, _scalar_add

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

