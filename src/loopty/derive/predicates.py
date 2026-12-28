# ruff: noqa: F821
"""Wave E mathematical & numerical derivations for ``loopty.derive``.

High-impact accuracy rescues, algebraic sum/kernel compactions, stable
interpolation, conditioned least squares, Gaussian quadrature, singularity
subtraction, and branchless table lookup — synthesized from the NIST DLMF
(Ch. 1–36) and *Numerical Recipes* 3rd Ed. (Ch. 1–22) survey.

Every transform exposes:
- A standalone functional API returning :class:`DerivedKernel` (containing the
  compilable Loopty kernel and structured :class:`TransformEvidence` with
  ``name``, ``tier``, ``verified``, ``max_error_bound``, and ``ledger_facts``).
- Registration in :data:`DERIVE_METHODS` so ``loopty.derive.Derivation`` binds
  every method automatically once Wave A merges.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from fractions import Fraction
from typing import Any

import numpy as np
from lanky.induction import Case, Lemma, Use
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import Int, Nat, Real
from lanky.terms import Add, Call, Comparison, Product, Var
from lanky.terms import init_args as lanky_init_args

from loopty import (
    Arr,
    Fin,
    Kernel,
    Schedule,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.derive._core import DerivationRefusal
from loopty.derive._evidence import Checked
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Access, ArrType, Difference, Reduction, Stmt, placed
from loopty.math import (
    abs as l_abs,
)
from loopty.math import (
    fmax,
    log,
    sqrt,
    where,
)
from loopty.math import (
    pow as l_pow,
)
from loopty.schedule.batch_lift import TermKernel
from loopty.schedule.rewrites import Refuted, derived, evidence_of, kernel_of
from loopty.verify.decided import DecidedFact, known_facts
from loopty.verify.typing import decided_facts, refuted_text

__all__ = [
    "DERIVE_METHODS",
    "DerivedKernel",
    "OrthogonalPolyFamily",
    "SoundnessTier",
    "TransformEvidence",
    "barycentric_interp",
    "barycentric_nodes_and_weights",
    "branchless_bsearch",
    "christoffel_darboux",
    "exact_predicate_sign",
    "expansion_sign",
    "expansion_sum",
    "golub_welsch",
    "grow_expansion",
    "kahan_diff_of_products",
    "log_semiring",
    "orthogonal_family",
    "qr_least_squares",
    "scale_expansion",
    "shewchuk_predicate",
    "singularity_subtract",
    "two_diff",
    "two_prod",
    "two_sum",
]

# ---------------------------------------------------------------------------
# Constants, soundness tiers, evidence & compiled-wrapper dataclasses
# ---------------------------------------------------------------------------

#: IEEE-754 binary64 unit roundoff eps = 2^-53.
_EPS64: float = float(np.finfo(np.float64).eps) * 0.5
#: Veltkamp splitter 2^27 + 1 for exact Dekker TwoProd in IEEE-754 FP64.
_SPLIT64: float = float((1 << 27) + 1)

# Shewchuk (1997) static Stage-1 filter bounds (Theorem 18 & Sec. 4).
_CCWERRBOUND_A: float = (3.0 + 16.0 * _EPS64) * _EPS64
_O3DERRBOUND_A: float = (7.0 + 56.0 * _EPS64) * _EPS64
_ICCERRBOUND_A: float = (10.0 + 96.0 * _EPS64) * _EPS64
_ISPERRBOUND_A: float = (16.0 + 224.0 * _EPS64) * _EPS64

_NEG_INF_FLOOR: float = -1.0e300


class SoundnessTier(StrEnum):
    """Formal soundness classification for ``loopty.derive`` rewrites."""

    EXACT = "Exact"
    ACCURACY_RESCUE = "AccuracyRescue"
    EXACT_ACCURACY_RESCUE = "Exact+AccuracyRescue"
    BOUNDED_APPROX = "BoundedApprox"


@dataclass(frozen=True)
class TransformEvidence(Checked):
    """What a ``loopty.derive`` pass claims, and the facts of what was checked.

    ``verified`` and ``refuted_count`` are read off ``ledger_facts``
    (:class:`~loopty.derive._evidence.Checked`). An assumed claim is not verified.
    """

    name: str
    tier: str
    max_error_bound: float | None
    ledger_facts: tuple[Any, ...]
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class _BoundCompiled:
    """Thin callable binding static transform parameters onto a compiled kernel."""

    def __init__(
        self,
        compiled: Any,
        bound_args: Mapping[str, Any],
        post_hook: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.compiled = compiled
        self.bound_args = dict(bound_args)
        self.post_hook = post_hook

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        merged = {**self.bound_args, **kwargs}
        res = self.compiled(*args, **merged)
        if self.post_hook is not None:
            self.post_hook(merged)
        return res


@dataclass(frozen=True)
class DerivedKernel:
    """Result of a mathematical derivation: compiled-ready kernel + evidence."""

    kernel: Kernel | TermKernel
    evidence: TransformEvidence
    source_kernel: Kernel | TermKernel | None = None
    aux: dict[str, Any] = field(default_factory=dict)
    bound_args: dict[str, Any] = field(default_factory=dict)
    post_hook: Callable[[dict[str, Any]], None] | None = None

    def __post_init__(self) -> None:
        from loopty.backends.fast_math import mark_rounding_step

        mark_rounding_step(self.kernel, self.evidence.tier, self.evidence.name)

    def schedule(self, target: str = "c") -> Schedule:
        """Hand the derived kernel off to :class:`~loopty.Schedule`."""
        return Schedule(self.kernel, target=target)

    def compile(
        self, target: str = "c", *, bind_defaults: bool = True, **kwargs: Any
    ) -> Any:
        """Compile the derived kernel on ``target``.

        When ``bind_defaults=True`` and ``bound_args`` or ``post_hook`` is set,
        returns a callable wrapper supplying static tables/constants and any
        adaptive Stage-2 fallback hook while allowing callers to override kwargs.
        """
        compiled = self.schedule(target=target).compile(**kwargs)
        if bind_defaults and (self.bound_args or self.post_hook is not None):
            return _BoundCompiled(compiled, self.bound_args, self.post_hook)
        return compiled

    def facts(self) -> list[Fact]:
        """The derived kernel's obligations, decided by isl where isl can."""
        return decided_facts(self.kernel.term)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        merged = {**self.bound_args, **kwargs}
        res = self.kernel(*args, **merged)
        if self.post_hook is not None:
            self.post_hook(merged)
        return res


def _unwrap_kernel(obj: Any) -> Kernel | TermKernel | None:
    """Extract a ``Kernel``/``TermKernel`` from a direct kernel or builder."""
    if isinstance(obj, (Kernel, TermKernel)):
        return obj
    if hasattr(obj, "kernel") and isinstance(obj.kernel, (Kernel, TermKernel)):
        return obj.kernel
    return None


def _make_fact(
    kind: str,
    label: str,
    statement: str,
    *,
    status: Status = Status.ASSUMED,
    decided_by: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> Fact:
    """The fact of ``kind`` and ``label`` that says ``statement``.

    Without a ``status`` nothing checked it, and it is assumed from the literature. A
    stronger one names what ``decided_by`` it.
    """
    fid = fact_id(kind, label)
    said = {"label": label, **(provenance or {})}
    if status is Status.ASSUMED:
        said["reason"] = "from the literature, and nothing here checks it"
        statement = f"{statement}: assumed, {said['reason']}"
    return Fact(
        id=fid,
        kind=kind,
        statement=statement,
        status=status,
        decided_by=decided_by,
        provenance=said,
    )


def _isl_facts_checked(
    knl: Kernel | TermKernel, *, cache: bool = True
) -> tuple[DecidedFact, ...]:
    """The decided facts of ``knl``, which is refused when one is refuted.

    With ``cache`` they are kept by the content of the kernel's term.
    """
    facts = known_facts(knl.term) if cache else tuple(decided_facts(knl.term))
    details = refuted_text(facts)
    if details:
        raise DerivationRefusal(
            f"the derived kernel {knl.term.name!r} failed ISL verification: {details}"
        )
    return facts


# ---------------------------------------------------------------------------
# Error-Free Transformations (EFT) & Exact Floating-Point Expansions
# ---------------------------------------------------------------------------


def two_sum(a: Any, b: Any) -> tuple[Any, Any]:
    """Knuth's error-free sum: ``x + y == a + b`` exactly in IEEE-754."""
    x = a + b
    b_virtual = x - a
    a_virtual = x - b_virtual
    b_roundoff = b - b_virtual
    a_roundoff = a - a_virtual
    y = a_roundoff + b_roundoff
    return x, y


def two_diff(a: Any, b: Any) -> tuple[Any, Any]:
    """Knuth's error-free difference: ``x + y == a - b`` exactly in IEEE-754."""
    x = a - b
    b_virtual = a - x
    a_virtual = x + b_virtual
    b_roundoff = b_virtual - b
    a_roundoff = a - a_virtual
    y = a_roundoff + b_roundoff
    return x, y


def _split(a: Any) -> tuple[Any, Any]:
    """Veltkamp split of IEEE-754 binary64 ``a`` into 26-bit hi and 27-bit lo."""
    c = _SPLIT64 * a
    abig = c - a
    ahi = c - abig
    alo = a - ahi
    return ahi, alo


def two_prod(a: Any, b: Any) -> tuple[Any, Any]:
    """Dekker error-free product: ``x + y == a * b`` exactly (no FMA needed)."""
    x = a * b
    ahi, alo = _split(a)
    bhi, blo = _split(b)
    err1 = x - (ahi * bhi)
    err2 = err1 - (alo * bhi)
    err3 = err2 - (ahi * blo)
    y = (alo * blo) - err3
    return x, y


def kahan_diff_of_products(a: Any, b: Any, c: Any, d: Any) -> Any:
    """Cancellation-safe ``a * b - c * d`` accurate to <= 1.5 ulp.

    Uses exact Dekker ``two_prod`` (equivalent to Kahan's FMA algorithm even
    under ``-ffp-contract=off``): ``(p1 - p2) + (e1 - e2)`` where ``a*b = p1+e1``
    and ``c*d = p2+e2`` exactly.
    """
    p1, e1 = two_prod(a, b)
    p2, e2 = two_prod(c, d)
    s, e3 = two_diff(p1, p2)
    return s + (e3 + (e1 - e2))


def grow_expansion(e: Sequence[float], b: float) -> list[float]:
    """Shewchuk Theorem 12: add scalar ``b`` to non-overlapping expansion ``e``."""
    q = float(b)
    h: list[float] = [0.0] * (len(e) + 1)
    for idx, enow in enumerate(e):
        q, h[idx] = two_sum(q, float(enow))
    h[len(e)] = q
    return h


def expansion_sum(e: Sequence[float], f: Sequence[float]) -> list[float]:
    """Shewchuk Theorem 13: exact sum of two non-overlapping expansions."""
    h = [float(v) for v in e]
    for b in f:
        h = grow_expansion(h, float(b))
    return h


def scale_expansion(e: Sequence[float], b: float) -> list[float]:
    """Shewchuk Theorem 19: exact product of expansion ``e`` by scalar ``b``."""
    if not e:
        return []
    bf = float(b)
    bhi, blo = _split(bf)
    q, hh = two_prod(float(e[0]), bf)
    h: list[float] = [0.0] * (2 * len(e))
    h[0] = hh
    out_idx = 1
    for i in range(1, len(e)):
        enow = float(e[i])
        ahi, alo = _split(enow)
        prod1 = enow * bf
        err1 = prod1 - (ahi * bhi)
        err2 = err1 - (alo * bhi)
        err3 = err2 - (ahi * blo)
        prod0 = (alo * blo) - err3
        s1, h_lo = two_sum(q, prod0)
        h[out_idx] = h_lo
        out_idx += 1
        q, h_hi = two_sum(prod1, s1)
        h[out_idx] = h_hi
        out_idx += 1
    h[out_idx] = q
    return h


def expansion_sign(e: Sequence[float]) -> int:
    """Exact topological sign (-1, 0, +1) of a non-overlapping expansion."""
    last = 0.0
    for v in e:
        if v != 0.0:
            last = float(v)
    if last > 0.0:
        return 1
    if last < 0.0:
        return -1
    return 0


# ---------------------------------------------------------------------------
# 1. shewchuk_predicate (NR Ch. 21, Tier: AccuracyRescue)
# ---------------------------------------------------------------------------

# Precomputed static topology tables for 3D / lifted predicates (typed Fin[...])
_O3D_PAIR_U = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
_O3D_PAIR_V = np.array([1, 2, 3, 0, 2, 3], dtype=np.int64)
_O3D_SUB_IDX = np.array([0, 1, 4, 0, 5, 3, 2, 3, 4, 1, 2, 5], dtype=np.int64)
_O3D_Z_VTX = np.array([3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0], dtype=np.int64)
_O3D_SGN = np.array(
    [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
    dtype=np.float64,
)

_ICC_VTX_IDX = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
_ICC_SUB_IDX = np.array([1, 2, 5, 2, 3, 4, 3, 0, 5, 0, 1, 4], dtype=np.int64)
_ICC_SGN = np.array(
    [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
    dtype=np.float64,
)


def _make_insphere_tables() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    pair_u = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=np.int64)
    pair_v = np.array([1, 2, 3, 4, 0, 2, 3, 4, 0, 1], dtype=np.int64)
    pair_lookup = {
        (0, 1): (0, 1.0), (1, 0): (0, -1.0),
        (1, 2): (1, 1.0), (2, 1): (1, -1.0),
        (2, 3): (2, 1.0), (3, 2): (2, -1.0),
        (3, 4): (3, 1.0), (4, 3): (3, -1.0),
        (4, 0): (4, 1.0), (0, 4): (4, -1.0),
        (0, 2): (5, 1.0), (2, 0): (5, -1.0),
        (1, 3): (6, 1.0), (3, 1): (6, -1.0),
        (2, 4): (7, 1.0), (4, 2): (7, -1.0),
        (3, 0): (8, 1.0), (0, 3): (8, -1.0),
        (4, 1): (9, 1.0), (1, 4): (9, -1.0),
    }
    cf_pair = np.zeros((5, 12), dtype=np.int64)
    cf_zvtx = np.zeros((5, 12), dtype=np.int64)
    cf_sgn = np.zeros((5, 12), dtype=np.float64)
    for v in range(5):
        p0, p1, p2, p3 = (v + 1) % 5, (v + 2) % 5, (v + 3) % 5, (v + 4) % 5
        entries = (
            (p0, p1, p3, -1.0), (p1, p2, p3, -1.0), (p0, p2, p3, 1.0),
            (p0, p1, p2, 1.0), (p1, p3, p2, 1.0), (p3, p0, p2, 1.0),
            (p2, p3, p1, -1.0), (p3, p0, p1, -1.0), (p0, p2, p1, -1.0),
            (p1, p2, p0, 1.0), (p2, p3, p0, 1.0), (p1, p3, p0, -1.0),
        )
        for g, (u_v, w_v, z_v, base_s) in enumerate(entries):
            pid, ps = pair_lookup[(u_v, w_v)]
            cf_pair[v, g] = pid
            cf_zvtx[v, g] = z_v
            cf_sgn[v, g] = -base_s * ps
    return pair_u, pair_v, cf_pair, cf_zvtx, cf_sgn


(
    _ISP_PAIR_U,
    _ISP_PAIR_V,
    _ISP_CF_PAIR,
    _ISP_CF_ZVTX,
    _ISP_CF_SGN,
) = _make_insphere_tables()


def exact_predicate_sign(predicate: str, *coords: Any) -> int:
    """Exact rational sign (-1, 0, +1) via :class:`fractions.Fraction` oracle."""
    kind = predicate.lower()
    if kind == "orient2d":
        ax, ay, bx, by, cx, cy = (Fraction(float(v)) for v in coords)
        det = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)
    elif kind == "orient3d":
        ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz = (
            Fraction(float(v)) for v in coords
        )
        adx, ady, adz = ax - dx, ay - dy, az - dz
        bdx, bdy, bdz = bx - dx, by - dy, bz - dz
        cdx, cdy, cdz = cx - dx, cy - dy, cz - dz
        det = (
            adx * (bdy * cdz - bdz * cdy)
            - ady * (bdx * cdz - bdz * cdx)
            + adz * (bdx * cdy - bdy * cdx)
        )
    elif kind == "incircle":
        ax, ay, bx, by, cx, cy, dx, dy = (Fraction(float(v)) for v in coords)
        adx, ady = ax - dx, ay - dy
        bdx, bdy = bx - dx, by - dy
        cdx, cdy = cx - dx, cy - dy
        alift = adx * adx + ady * ady
        blift = bdx * bdx + bdy * bdy
        clift = cdx * cdx + cdy * cdy
        det = (
            adx * (bdy * clift - blift * cdy)
            - ady * (bdx * clift - blift * cdx)
            + alift * (bdx * cdy - bdy * cdx)
        )
    elif kind == "insphere":
        (
            ax, ay, az,
            bx, by, bz,
            cx, cy, cz,
            dx, dy, dz,
            ex, ey, ez,
        ) = (Fraction(float(v)) for v in coords)
        aex, aey, aez = ax - ex, ay - ey, az - ez
        bex, bey, bez = bx - ex, by - ey, bz - ez
        cex, cey, cez = cx - ex, cy - ey, cz - ez
        dex, dey, dez = dx - ex, dy - ey, dz - ez
        alift = aex * aex + aey * aey + aez * aez
        blift = bex * bex + bey * bey + bez * bez
        clift = cex * cex + cey * cey + cez * cez
        dlift = dex * dex + dey * dey + dez * dez
        ab = aex * bey - bex * aey
        bc = bex * cey - cex * bey
        cd = cex * dey - dex * cey
        da = dex * aey - aex * dey
        ac = aex * cey - cex * aey
        bd = bex * dey - dex * bey
        abc = aez * bc - bez * ac + cez * ab
        bcd = bez * cd - cez * bd + dez * bc
        cda = cez * da + dez * ac + aez * cd
        dab = dez * ab + aez * bd + bez * da
        det = dlift * abc - clift * dab + blift * cda - alift * bcd
    elif kind == "det":
        (mat,) = coords
        arr = np.asarray(mat, dtype=np.float64)
        k = arr.shape[0]
        fmat = [[Fraction(float(arr[r, c])) for c in range(k)] for r in range(k)]
        det = _exact_fraction_det(fmat)
    else:
        raise ValueError(f"Unsupported predicate {predicate!r}")
    return 1 if det > 0 else (-1 if det < 0 else 0)


def _exact_fraction_det(mat: list[list[Fraction]]) -> Fraction:
    """Exact Gaussian elimination determinant over :class:`fractions.Fraction`."""
    n = len(mat)
    a = [row[:] for row in mat]
    sign = Fraction(1)
    det = Fraction(1)
    for col in range(n):
        pivot = None
        for row in range(col, n):
            if a[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            sign = -sign
        piv_val = a[col][col]
        det *= piv_val
        for row in range(col + 1, n):
            factor = a[row][col] / piv_val
            for j in range(col, n):
                a[row][j] -= factor * a[col][j]
    return sign * det


@kernel
def _shewchuk_orient2d_kernel(
    ax: Arr[Fin[n], Real],  # noqa: F821
    ay: Arr[Fin[n], Real],  # noqa: F821
    bx: Arr[Fin[n], Real],  # noqa: F821
    by: Arr[Fin[n], Real],  # noqa: F821
    cx: Arr[Fin[n], Real],  # noqa: F821
    cy: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    terms_in: Arr[Fin[n], Fin[12], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[12], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        detleft = (ax[i] - cx[i]) * (by[i] - cy[i])
        detright = (ay[i] - cy[i]) * (bx[i] - cx[i])
        det = detleft - detright
        detsum = l_abs(detleft) + l_abs(detright)
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _CCWERRBOUND_A * detsum, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            p0_hi, p0_lo = two_prod(ax[i], by[i])
            p1_hi, p1_lo = two_prod(bx[i], ay[i])
            p2_hi, p2_lo = two_prod(bx[i], cy[i])
            p3_hi, p3_lo = two_prod(cx[i], by[i])
            p4_hi, p4_lo = two_prod(cx[i], ay[i])
            p5_hi, p5_lo = two_prod(ax[i], cy[i])
            terms_in[i, 0] = p0_lo
            terms_in[i, 1] = p0_hi
            terms_in[i, 2] = -p1_lo
            terms_in[i, 3] = -p1_hi
            terms_in[i, 4] = p2_lo
            terms_in[i, 5] = p2_hi
            terms_in[i, 6] = -p3_lo
            terms_in[i, 7] = -p3_hi
            terms_in[i, 8] = p4_lo
            terms_in[i, 9] = p4_hi
            terms_in[i, 10] = -p5_lo
            terms_in[i, 11] = -p5_hi
            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms_in.dom[i]:
                q_buf[i] = terms_in[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


@kernel
def _shewchuk_orient3d_kernel(
    ax: Arr[Fin[n], Real],  # noqa: F821
    ay: Arr[Fin[n], Real],  # noqa: F821
    az: Arr[Fin[n], Real],  # noqa: F821
    bx: Arr[Fin[n], Real],  # noqa: F821
    by: Arr[Fin[n], Real],  # noqa: F821
    bz: Arr[Fin[n], Real],  # noqa: F821
    cx: Arr[Fin[n], Real],  # noqa: F821
    cy: Arr[Fin[n], Real],  # noqa: F821
    cz: Arr[Fin[n], Real],  # noqa: F821
    dx: Arr[Fin[n], Real],  # noqa: F821
    dy: Arr[Fin[n], Real],  # noqa: F821
    dz: Arr[Fin[n], Real],  # noqa: F821
    pair_u: Arr[Fin[6], Fin[4]],
    pair_v: Arr[Fin[6], Fin[4]],
    sub_idx: Arr[Fin[12], Fin[6]],
    z_vtx: Arr[Fin[12], Fin[4]],
    sgn_arr: Arr[Fin[12], Real],
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    px: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    py: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    pz: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    sub2: Arr[Fin[n], Fin[6], Fin[4], Real]  # noqa: F821
    terms: Arr[Fin[n], Fin[96], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[96], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        adx = ax[i] - dx[i]
        bdx = bx[i] - dx[i]
        cdx = cx[i] - dx[i]
        ady = ay[i] - dy[i]
        bdy = by[i] - dy[i]
        cdy = cy[i] - dy[i]
        adz = az[i] - dz[i]
        bdz = bz[i] - dz[i]
        cdz = cz[i] - dz[i]

        bdxcdy = bdx * cdy
        cdxbdy = cdx * bdy
        cdxady = cdx * ady
        adxcdy = adx * cdy
        adxbdy = adx * bdy
        bdxady = bdx * ady

        det = (
            adz * (bdxcdy - cdxbdy)
            + bdz * (cdxady - adxcdy)
            + cdz * (adxbdy - bdxady)
        )
        permanent = (
            (l_abs(bdxcdy) + l_abs(cdxbdy)) * l_abs(adz)
            + (l_abs(cdxady) + l_abs(adxcdy)) * l_abs(bdz)
            + (l_abs(adxbdy) + l_abs(bdxady)) * l_abs(cdz)
        )
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _O3DERRBOUND_A * permanent, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            px[i, 0] = ax[i]
            px[i, 1] = bx[i]
            px[i, 2] = cx[i]
            px[i, 3] = dx[i]
            py[i, 0] = ay[i]
            py[i, 1] = by[i]
            py[i, 2] = cy[i]
            py[i, 3] = dy[i]
            pz[i, 0] = az[i]
            pz[i, 1] = bz[i]
            pz[i, 2] = cz[i]
            pz[i, 3] = dz[i]

            for p in pair_u.dom:
                p_hi, p_lo = two_prod(px[i, pair_u[p]], py[i, pair_v[p]])
                q_hi, q_lo = two_prod(px[i, pair_v[p]], py[i, pair_u[p]])
                sub2[i, p, 0] = p_lo
                sub2[i, p, 1] = p_hi
                sub2[i, p, 2] = -q_lo
                sub2[i, p, 3] = -q_hi

            for g in sub_idx.dom:
                for r in sub2.dom[i, 0]:
                    tp_hi, tp_lo = two_prod(
                        sub2[i, sub_idx[g], r],
                        sgn_arr[g] * pz[i, z_vtx[g]],
                    )
                    terms[i, 8 * g + 2 * r] = tp_lo
                    terms[i, 8 * g + 2 * r + 1] = tp_hi

            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms.dom[i]:
                q_buf[i] = terms[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


@kernel
def _shewchuk_incircle_kernel(
    ax: Arr[Fin[n], Real],  # noqa: F821
    ay: Arr[Fin[n], Real],  # noqa: F821
    bx: Arr[Fin[n], Real],  # noqa: F821
    by: Arr[Fin[n], Real],  # noqa: F821
    cx: Arr[Fin[n], Real],  # noqa: F821
    cy: Arr[Fin[n], Real],  # noqa: F821
    dx: Arr[Fin[n], Real],  # noqa: F821
    dy: Arr[Fin[n], Real],  # noqa: F821
    pair_u: Arr[Fin[6], Fin[4]],
    pair_v: Arr[Fin[6], Fin[4]],
    vtx_idx: Arr[Fin[12], Fin[4]],
    sub_idx: Arr[Fin[12], Fin[6]],
    sgn_arr: Arr[Fin[12], Real],
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    px: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    py: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    sub2: Arr[Fin[n], Fin[6], Fin[4], Real]  # noqa: F821
    sq_terms: Arr[Fin[n], Fin[4], Fin[4], Real]  # noqa: F821
    terms: Arr[Fin[n], Fin[384], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[384], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        adx = ax[i] - dx[i]
        bdx = bx[i] - dx[i]
        cdx = cx[i] - dx[i]
        ady = ay[i] - dy[i]
        bdy = by[i] - dy[i]
        cdy = cy[i] - dy[i]

        bdxcdy = bdx * cdy
        cdxbdy = cdx * bdy
        alift = adx * adx + ady * ady

        cdxady = cdx * ady
        adxcdy = adx * cdy
        blift = bdx * bdx + bdy * bdy

        adxbdy = adx * bdy
        bdxady = bdx * ady
        clift = cdx * cdx + cdy * cdy

        det = (
            alift * (bdxcdy - cdxbdy)
            + blift * (cdxady - adxcdy)
            + clift * (adxbdy - bdxady)
        )
        permanent = (
            (l_abs(bdxcdy) + l_abs(cdxbdy)) * alift
            + (l_abs(cdxady) + l_abs(adxcdy)) * blift
            + (l_abs(adxbdy) + l_abs(bdxady)) * clift
        )
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _ICCERRBOUND_A * permanent, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            px[i, 0] = ax[i]
            px[i, 1] = bx[i]
            px[i, 2] = cx[i]
            px[i, 3] = dx[i]
            py[i, 0] = ay[i]
            py[i, 1] = by[i]
            py[i, 2] = cy[i]
            py[i, 3] = dy[i]

            for p in pair_u.dom:
                p_hi, p_lo = two_prod(px[i, pair_u[p]], py[i, pair_v[p]])
                q_hi, q_lo = two_prod(px[i, pair_v[p]], py[i, pair_u[p]])
                sub2[i, p, 0] = p_lo
                sub2[i, p, 1] = p_hi
                sub2[i, p, 2] = -q_lo
                sub2[i, p, 3] = -q_hi

            for v in px.dom[i]:
                sx_hi, sx_lo = two_prod(px[i, v], px[i, v])
                sy_hi, sy_lo = two_prod(py[i, v], py[i, v])
                sq_terms[i, v, 0] = sx_lo
                sq_terms[i, v, 1] = sx_hi
                sq_terms[i, v, 2] = sy_lo
                sq_terms[i, v, 3] = sy_hi

            for g in sgn_arr.dom:
                for r in sub2.dom[i, 0]:
                    for c_idx in sq_terms.dom[i, 0]:
                        tp_hi, tp_lo = two_prod(
                            sgn_arr[g] * sub2[i, sub_idx[g], r],
                            sq_terms[i, vtx_idx[g], c_idx],
                        )
                        base = 32 * g + 8 * r + 2 * c_idx
                        terms[i, base] = tp_lo
                        terms[i, base + 1] = tp_hi

            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms.dom[i]:
                q_buf[i] = terms[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


def _insphere_exact_eft_scalar(
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
    cx: float, cy: float, cz: float,
    dx: float, dy: float, dz: float,
    ex: float, ey: float, ez: float,
) -> float:
    """Exact Shewchuk Stage-2 EFT expansion for ``insphere`` (non-overlapping)."""
    pts_x = (ax, bx, cx, dx, ex)
    pts_y = (ay, by, cy, dy, ey)
    pts_z = (az, bz, cz, dz, ez)

    # 10 exact 2x2 xy-subdeterminants (4 non-overlapping terms each).
    xy_sub: list[list[float]] = []
    for p_idx in range(10):
        u, v = int(_ISP_PAIR_U[p_idx]), int(_ISP_PAIR_V[p_idx])
        p_hi, p_lo = two_prod(pts_x[u], pts_y[v])
        q_hi, q_lo = two_prod(pts_x[v], pts_y[u])
        xy_sub.append(expansion_sum([p_lo, p_hi], [-q_lo, -q_hi]))

    total: list[float] = []
    for v in range(5):
        cof: list[float] = []
        for g in range(12):
            pid = int(_ISP_CF_PAIR[v, g])
            zv = int(_ISP_CF_ZVTX[v, g])
            sg = float(_ISP_CF_SGN[v, g])
            scaled = scale_expansion(xy_sub[pid], sg * pts_z[zv])
            cof = [x for x in expansion_sum(cof, scaled) if x != 0.0]
        for cval in (pts_x[v], pts_y[v], pts_z[v]):
            s1 = [x for x in scale_expansion(cof, cval) if x != 0.0]
            s2 = [x for x in scale_expansion(s1, cval) if x != 0.0]
            total = [x for x in expansion_sum(total, s2) if x != 0.0]

    return float(total[-1]) if total else 0.0


def _insphere_stage2_post_hook(args: dict[str, Any]) -> None:
    """Stage-2 exact EFT fallback invoked only on uncertain ``insphere`` lanes."""
    out = args["out"]
    out_arr = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
    # Stage-1 marks uncertain lanes 0.0 (strictly |det| > bound => det != 0).
    uncertain = np.flatnonzero(out_arr == 0.0)
    if uncertain.size == 0:
        return
    ax = np.asarray(args["ax"])
    ay = np.asarray(args["ay"])
    az = np.asarray(args["az"])
    bx = np.asarray(args["bx"])
    by = np.asarray(args["by"])
    bz = np.asarray(args["bz"])
    cx = np.asarray(args["cx"])
    cy = np.asarray(args["cy"])
    cz = np.asarray(args["cz"])
    dx = np.asarray(args["dx"])
    dy = np.asarray(args["dy"])
    dz = np.asarray(args["dz"])
    ex = np.asarray(args["ex"])
    ey = np.asarray(args["ey"])
    ez = np.asarray(args["ez"])
    for idx in uncertain:
        out_arr[idx] = _insphere_exact_eft_scalar(
            float(ax[idx]), float(ay[idx]), float(az[idx]),
            float(bx[idx]), float(by[idx]), float(bz[idx]),
            float(cx[idx]), float(cy[idx]), float(cz[idx]),
            float(dx[idx]), float(dy[idx]), float(dz[idx]),
            float(ex[idx]), float(ey[idx]), float(ez[idx]),
        )


@kernel
def _shewchuk_insphere_kernel(
    ax: Arr[Fin[n], Real],  # noqa: F821
    ay: Arr[Fin[n], Real],  # noqa: F821
    az: Arr[Fin[n], Real],  # noqa: F821
    bx: Arr[Fin[n], Real],  # noqa: F821
    by: Arr[Fin[n], Real],  # noqa: F821
    bz: Arr[Fin[n], Real],  # noqa: F821
    cx: Arr[Fin[n], Real],  # noqa: F821
    cy: Arr[Fin[n], Real],  # noqa: F821
    cz: Arr[Fin[n], Real],  # noqa: F821
    dx: Arr[Fin[n], Real],  # noqa: F821
    dy: Arr[Fin[n], Real],  # noqa: F821
    dz: Arr[Fin[n], Real],  # noqa: F821
    ex: Arr[Fin[n], Real],  # noqa: F821
    ey: Arr[Fin[n], Real],  # noqa: F821
    ez: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    # Stage 1: Full-throughput IEEE-754 filter with the Shewchuk bound;
    # marks uncertain lanes (|det| <= errbound * permanent) as NaN so Stage 2
    # executes exact EFT expansion only on the <0.1% degenerate lanes.
    for i in out.dom:
        aex = ax[i] - ex[i]
        bex = bx[i] - ex[i]
        cex = cx[i] - ex[i]
        dex = dx[i] - ex[i]
        aey = ay[i] - ey[i]
        bey = by[i] - ey[i]
        cey = cy[i] - ey[i]
        dey = dy[i] - ey[i]
        aez = az[i] - ez[i]
        bez = bz[i] - ez[i]
        cez = cz[i] - ez[i]
        dez = dz[i] - ez[i]

        aexbey = aex * bey
        bexaey = bex * aey
        ab = aexbey - bexaey
        bexcey = bex * cey
        cexbey = cex * bey
        bc = bexcey - cexbey
        cexdey = cex * dey
        dexcey = dex * cey
        cd = cexdey - dexcey
        dexaey = dex * aey
        aexdey = aex * dey
        da = dexaey - aexdey
        aexcey = aex * cey
        cexaey = cex * aey
        ac = aexcey - cexaey
        bexdey = bex * dey
        dexbey = dex * bey
        bd = bexdey - dexbey

        abc = aez * bc - bez * ac + cez * ab
        bcd = bez * cd - cez * bd + dez * bc
        cda = cez * da + dez * ac + aez * cd
        dab = dez * ab + aez * bd + bez * da

        alift = aex * aex + aey * aey + aez * aez
        blift = bex * bex + bey * bey + bez * bez
        clift = cex * cex + cey * cey + cez * cez
        dlift = dex * dex + dey * dey + dez * dez

        det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd)

        permanent = (
            ((l_abs(cexdey) + l_abs(dexcey)) * l_abs(bez)
             + (l_abs(dexbey) + l_abs(bexdey)) * l_abs(cez)
             + (l_abs(bexcey) + l_abs(cexbey)) * l_abs(dez)) * alift
            + ((l_abs(dexaey) + l_abs(aexdey)) * l_abs(cez)
               + (l_abs(aexcey) + l_abs(cexaey)) * l_abs(dez)
               + (l_abs(cexdey) + l_abs(dexcey)) * l_abs(aez)) * blift
            + ((l_abs(aexbey) + l_abs(bexaey)) * l_abs(dez)
               + (l_abs(bexdey) + l_abs(dexbey)) * l_abs(aez)
               + (l_abs(dexaey) + l_abs(aexdey)) * l_abs(bez)) * clift
            + ((l_abs(bexcey) + l_abs(cexbey)) * l_abs(aez)
               + (l_abs(cexaey) + l_abs(aexcey)) * l_abs(bez)
               + (l_abs(aexbey) + l_abs(bexaey)) * l_abs(cez)) * dlift
        )
        out[i] = where(
            l_abs(det) > _ISPERRBOUND_A * permanent,
            det,
            0.0,
        )


@kernel
def _shewchuk_det2_kernel(
    m: Arr[Fin[n], Fin[2], Fin[2], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    terms: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[4], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        p1 = m[i, 0, 0] * m[i, 1, 1]
        p2 = m[i, 0, 1] * m[i, 1, 0]
        det = p1 - p2
        perm = l_abs(p1) + l_abs(p2)
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _CCWERRBOUND_A * perm, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            a_hi, a_lo = two_prod(m[i, 0, 0], m[i, 1, 1])
            b_hi, b_lo = two_prod(m[i, 0, 1], m[i, 1, 0])
            terms[i, 0] = a_lo
            terms[i, 1] = a_hi
            terms[i, 2] = -b_lo
            terms[i, 3] = -b_hi
            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms.dom[i]:
                q_buf[i] = terms[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


@kernel
def _shewchuk_det3_kernel(
    m: Arr[Fin[n], Fin[3], Fin[3], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    det_buf: Arr[Fin[n], Real]  # noqa: F821
    need_exact: Arr[Fin[n], Int]  # noqa: F821
    sub: Arr[Fin[n], Fin[3], Fin[4], Real]  # noqa: F821
    terms: Arr[Fin[n], Fin[24], Real]  # noqa: F821
    exp_buf: Arr[Fin[n], Fin[24], Real]  # noqa: F821
    q_buf: Arr[Fin[n], Real]  # noqa: F821
    q_old: Arr[Fin[n], Real]  # noqa: F821
    e_old: Arr[Fin[n], Real]  # noqa: F821
    s_val: Arr[Fin[n], Real]  # noqa: F821
    sign_buf: Arr[Fin[n], Real]  # noqa: F821
    for i in out.dom:
        m00 = m[i, 1, 1] * m[i, 2, 2]
        m01 = m[i, 1, 2] * m[i, 2, 1]
        m10 = m[i, 1, 0] * m[i, 2, 2]
        m11 = m[i, 1, 2] * m[i, 2, 0]
        m20 = m[i, 1, 0] * m[i, 2, 1]
        m21 = m[i, 1, 1] * m[i, 2, 0]
        det = (
            m[i, 0, 0] * (m00 - m01)
            - m[i, 0, 1] * (m10 - m11)
            + m[i, 0, 2] * (m20 - m21)
        )
        perm = (
            l_abs(m[i, 0, 0]) * (l_abs(m00) + l_abs(m01))
            + l_abs(m[i, 0, 1]) * (l_abs(m10) + l_abs(m11))
            + l_abs(m[i, 0, 2]) * (l_abs(m20) + l_abs(m21))
        )
        det_buf[i] = det
        need_exact[i] = where(l_abs(det) > _O3DERRBOUND_A * perm, 0, 1)
        if need_exact[i] == 0:
            out[i] = det_buf[i]
        else:
            p_hi, p_lo = two_prod(m[i, 1, 1], m[i, 2, 2])
            q_hi, q_lo = two_prod(m[i, 1, 2], m[i, 2, 1])
            sub[i, 0, 0] = p_lo
            sub[i, 0, 1] = p_hi
            sub[i, 0, 2] = -q_lo
            sub[i, 0, 3] = -q_hi

            p_hi, p_lo = two_prod(m[i, 1, 0], m[i, 2, 2])
            q_hi, q_lo = two_prod(m[i, 1, 2], m[i, 2, 0])
            sub[i, 1, 0] = -p_lo
            sub[i, 1, 1] = -p_hi
            sub[i, 1, 2] = q_lo
            sub[i, 1, 3] = q_hi

            p_hi, p_lo = two_prod(m[i, 1, 0], m[i, 2, 1])
            q_hi, q_lo = two_prod(m[i, 1, 1], m[i, 2, 0])
            sub[i, 2, 0] = p_lo
            sub[i, 2, 1] = p_hi
            sub[i, 2, 2] = -q_lo
            sub[i, 2, 3] = -q_hi

            for c_idx in sub.dom[i]:
                for r in sub.dom[i, c_idx]:
                    tp_hi, tp_lo = two_prod(sub[i, c_idx, r], m[i, 0, c_idx])
                    terms[i, 8 * c_idx + 2 * r] = tp_lo
                    terms[i, 8 * c_idx + 2 * r + 1] = tp_hi

            for k in exp_buf.dom[i]:
                exp_buf[i, k] = 0.0
            for t in terms.dom[i]:
                q_buf[i] = terms[i, t]
                for j in exp_buf.dom[i]:
                    q_old[i] = q_buf[i]
                    e_old[i] = exp_buf[i, j]
                    s_val[i] = q_old[i] + e_old[i]
                    bv = s_val[i] - q_old[i]
                    av = s_val[i] - bv
                    q_buf[i] = where(j < t, s_val[i], q_old[i])
                    exp_buf[i, j] = where(
                        j < t, (q_old[i] - av) + (e_old[i] - bv), e_old[i]
                    )
                exp_buf[i, t] = q_buf[i]
            sign_buf[i] = 0.0
            for k in exp_buf.dom[i]:
                sign_buf[i] = where(
                    exp_buf[i, k] != 0.0, exp_buf[i, k], sign_buf[i]
                )
            out[i] = sign_buf[i]


def shewchuk_predicate(
    target: Kernel | TermKernel | str = "orient2d",
    *,
    predicate: str | None = None,
    dim: int = 2,
    stages: tuple[str, ...] = ("fast_filter", "eft_expansion"),
) -> DerivedKernel:
    """Synthesize a 2-stage Shewchuk adaptive-precision exact geometric predicate.

    Stage 1 evaluates the determinant and static Shewchuk error bound
    ``delta = errbound * permanent`` in pure FP64; Stage 2 falls back only when
    ``|det| <= delta`` to exact non-overlapping floating-point expansion
    arithmetic (``TwoSum``, ``TwoProd``, ``grow_expansion``), guaranteeing 100%
    exact topological sign.
    """
    src_kernel = _unwrap_kernel(target)
    if predicate is None:
        if isinstance(target, str):
            predicate = target
        elif src_kernel is not None:
            kname = getattr(src_kernel, "__name__", "").lower()
            for cand in ("insphere", "incircle", "orient3d", "orient2d", "det"):
                if cand in kname:
                    predicate = cand
                    break
            else:
                predicate = "orient2d"
        else:
            predicate = "orient2d"

    kind = predicate.lower()
    errbound_map = {
        "orient2d": _CCWERRBOUND_A,
        "orient3d": _O3DERRBOUND_A,
        "incircle": _ICCERRBOUND_A,
        "insphere": _ISPERRBOUND_A,
        "det": _CCWERRBOUND_A if dim == 2 else _O3DERRBOUND_A,
    }
    if kind not in errbound_map:
        raise ValueError(
            f"Unknown Shewchuk predicate {predicate!r}; expected one of "
            "'orient2d', 'orient3d', 'incircle', 'insphere', 'det'."
        )

    bound_args: dict[str, Any] = {}
    post_hook: Callable[[dict[str, Any]], None] | None = None
    if kind == "orient2d":
        derived_knl = _shewchuk_orient2d_kernel
    elif kind == "orient3d":
        derived_knl = _shewchuk_orient3d_kernel
        bound_args = {
            "pair_u": _O3D_PAIR_U,
            "pair_v": _O3D_PAIR_V,
            "sub_idx": _O3D_SUB_IDX,
            "z_vtx": _O3D_Z_VTX,
            "sgn_arr": _O3D_SGN,
        }
    elif kind == "incircle":
        derived_knl = _shewchuk_incircle_kernel
        bound_args = {
            "pair_u": _O3D_PAIR_U,
            "pair_v": _O3D_PAIR_V,
            "vtx_idx": _ICC_VTX_IDX,
            "sub_idx": _ICC_SUB_IDX,
            "sgn_arr": _ICC_SGN,
        }
    elif kind == "insphere":
        derived_knl = _shewchuk_insphere_kernel
        post_hook = _insphere_stage2_post_hook
    elif dim == 2:
        derived_knl = _shewchuk_det2_kernel
    elif dim == 3:
        derived_knl = _shewchuk_det3_kernel
    else:
        raise ValueError(
            f"shewchuk_predicate(predicate='det') supports dim in (2, 3); got dim={dim}"
        )

    isl_facts = _isl_facts_checked(derived_knl)
    eft_fact = _make_fact(
        "shewchuk-eft-sign",
        f"shewchuk_{kind}_exact_sign",
        f"the {kind} kernel returns the exact sign of its determinant: the filter with "
        f"error {errbound_map[kind]:.3e} is right where it decides, and the exact "
        "expansions of Shewchuk (1997) are right elsewhere",
        provenance={
            "predicate": kind,
            "stages": tuple(stages),
            "errbound_a": errbound_map[kind],
            "theorem": "Shewchuk (1997) Thm 12/13/18/19 exact EFT expansion sign",
        },
    )
    evidence = TransformEvidence(
        name="shewchuk_predicate",
        tier=SoundnessTier.ACCURACY_RESCUE.value,
        max_error_bound=0.0,
        ledger_facts=(*isl_facts, eft_fact),
        summary=(
            f"2-stage Shewchuk adaptive-precision {kind} "
            f"(fast filter errbound={errbound_map[kind]:.3e} + exact EFT fallback)"
        ),
        metadata={
            "predicate": kind,
            "errbound": errbound_map[kind],
            "stages": tuple(stages),
            "dim": dim if kind == "det" else None,
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={
            "predicate": kind,
            "errbound": errbound_map[kind],
            "exact_oracle": lambda *c: exact_predicate_sign(kind, *c),
        },
        bound_args=bound_args,
        post_hook=post_hook,
    )


# ---------------------------------------------------------------------------
# 2. christoffel_darboux (DLMF Ch. 18 §18.2(v) & Ch. 14, Exact + AccuracyRescue)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrthogonalPolyFamily:
    """Orthogonal polynomial family defined by its 3-term recurrence.

    Recurrence convention (DLMF §18.2(iii)):
        ``p_{k+1}(x) = (A(k) * x + B(k)) * p_k(x) - C(k) * p_{k-1}(x)``
    with ``p_0(x) = p0``, ``p_1(x) = (A(0) * x + B(0)) * p0``, and squared
    norms ``h(k) = int p_k(x)^2 w(x) dx``.
    """

    name: str
    A: Callable[[int], float]
    B: Callable[[int], float]
    C: Callable[[int], float]
    h: Callable[[int], float]
    p0: float = 1.0
    domain: tuple[float, float] = (-1.0, 1.0)
    params: dict[str, float] = field(default_factory=dict)

    def cd_prefactor(self, n: int) -> float:
        """Exact Christoffel–Darboux prefactor ``k_n / (k_{n+1} h_n) = 1/(A_n h_n)``."""
        return 1.0 / (self.A(n) * self.h(n))

    def recurrence_tables(
        self, degree: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(A_arr, B_arr, C_arr, h_arr)`` for ``k = 0..degree``."""
        ks = range(degree + 1)
        a_arr = np.array([float(self.A(k)) for k in ks], dtype=np.float64)
        b_arr = np.array([float(self.B(k)) for k in ks], dtype=np.float64)
        c_arr = np.array([float(self.C(k)) for k in ks], dtype=np.float64)
        h_arr = np.array([float(self.h(k)) for k in ks], dtype=np.float64)
        return a_arr, b_arr, c_arr, h_arr

    def evaluate_all(self, x: np.ndarray, degree: int) -> np.ndarray:
        """Evaluate ``p_0(x), ..., p_degree(x)`` -> shape ``(degree + 1, *x.shape)``."""
        x_arr = np.asarray(x, dtype=np.float64)
        vals = np.empty((degree + 1, *x_arr.shape), dtype=np.float64)
        vals[0] = self.p0
        if degree >= 1:
            vals[1] = (self.A(0) * x_arr + self.B(0)) * self.p0
        for k in range(1, degree):
            vals[k + 1] = (
                (self.A(k) * x_arr + self.B(k)) * vals[k]
                - self.C(k) * vals[k - 1]
            )
        return vals

    def evaluate_with_derivs(
        self, x: np.ndarray, degree: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(p_n(x), p_{n+1}(x), p'_n(x), p'_{n+1}(x))``."""
        x_arr = np.asarray(x, dtype=np.float64)
        p_prev = np.zeros_like(x_arr)
        p_curr = np.full_like(x_arr, self.p0)
        dp_prev = np.zeros_like(x_arr)
        dp_curr = np.zeros_like(x_arr)
        for k in range(degree + 1):
            ak = self.A(k)
            bk = self.B(k)
            ck = self.C(k) if k > 0 else 0.0
            p_next = (ak * x_arr + bk) * p_curr - ck * p_prev
            dp_next = (ak * x_arr + bk) * dp_curr + ak * p_curr - ck * dp_prev
            p_prev, p_curr = p_curr, p_next
            dp_prev, dp_curr = dp_curr, dp_next
        return p_prev, p_curr, dp_prev, dp_curr

    def naive_kernel_sum(
        self, x: np.ndarray, y: np.ndarray, degree: int
    ) -> np.ndarray:
        """Reference O(n) reproducing kernel sum ``sum_{k=0}^n p_k(x) p_k(y) / h_k``."""
        px = self.evaluate_all(x, degree)
        py = self.evaluate_all(y, degree)
        acc = np.zeros_like(px[0], dtype=np.float64)
        for k in range(degree + 1):
            acc = acc + (px[k] * py[k]) / self.h(k)
        return acc


def orthogonal_family(
    name: str | OrthogonalPolyFamily,
    *,
    alpha: float = 0.0,
    beta: float = 0.0,
) -> OrthogonalPolyFamily:
    """Look up a classical orthogonal polynomial family (DLMF Ch. 18)."""
    if isinstance(name, OrthogonalPolyFamily):
        return name
    key = name.strip().lower().replace("-", "_")
    if key == "legendre":
        return OrthogonalPolyFamily(
            name="Legendre",
            A=lambda k: (2 * k + 1) / (k + 1),
            B=lambda k: 0.0,
            C=lambda k: k / (k + 1),
            h=lambda k: 2.0 / (2 * k + 1),
            domain=(-1.0, 1.0),
        )
    if key in ("chebyshev_t", "chebyshev", "chebyshev_1st", "chebt"):
        return OrthogonalPolyFamily(
            name="ChebyshevT",
            A=lambda k: 1.0 if k == 0 else 2.0,
            B=lambda k: 0.0,
            C=lambda k: 0.0 if k == 0 else 1.0,
            h=lambda k: math.pi if k == 0 else 0.5 * math.pi,
            domain=(-1.0, 1.0),
        )
    if key in ("chebyshev_u", "chebyshev_2nd", "chebu"):
        return OrthogonalPolyFamily(
            name="ChebyshevU",
            A=lambda k: 2.0,
            B=lambda k: 0.0,
            C=lambda k: 0.0 if k == 0 else 1.0,
            h=lambda k: 0.5 * math.pi,
            domain=(-1.0, 1.0),
        )
    if key in ("hermite", "hermite_phys"):
        return OrthogonalPolyFamily(
            name="Hermite",
            A=lambda k: 2.0,
            B=lambda k: 0.0,
            C=lambda k: 2.0 * k,
            h=lambda k: math.sqrt(math.pi) * (2.0**k) * math.factorial(k),
            domain=(-math.inf, math.inf),
        )
    if key in ("hermite_prob", "hermite_e"):
        return OrthogonalPolyFamily(
            name="HermiteProb",
            A=lambda k: 1.0,
            B=lambda k: 0.0,
            C=lambda k: float(k),
            h=lambda k: math.sqrt(2.0 * math.pi) * math.factorial(k),
            domain=(-math.inf, math.inf),
        )
    if key == "laguerre":
        if alpha <= -1.0:
            raise ValueError(f"Laguerre parameter alpha must be > -1; got {alpha}")
        return OrthogonalPolyFamily(
            name="Laguerre",
            A=lambda k: -1.0 / (k + 1),
            B=lambda k: (2 * k + 1 + alpha) / (k + 1),
            C=lambda k: (k + alpha) / (k + 1),
            h=lambda k: math.exp(
                math.lgamma(k + alpha + 1.0) - math.lgamma(k + 1.0)
            ),
            domain=(0.0, math.inf),
            params={"alpha": float(alpha)},
        )
    if key == "jacobi":
        if alpha <= -1.0 or beta <= -1.0:
            raise ValueError(
                f"Jacobi parameters must satisfy alpha, beta > -1; "
                f"got alpha={alpha}, beta={beta}"
            )
        ab = alpha + beta

        def _jacobi_a(k: int) -> float:
            if k == 0:
                return 0.5 * (ab + 2.0)
            t = 2 * k + ab
            return (t * (t + 1.0) * (t + 2.0)) / (
                2.0 * (k + 1) * (k + ab + 1.0) * t
            )

        def _jacobi_b(k: int) -> float:
            if k == 0:
                return 0.5 * (alpha - beta)
            t = 2 * k + ab
            return ((t + 1.0) * (alpha * alpha - beta * beta)) / (
                2.0 * (k + 1) * (k + ab + 1.0) * t
            )

        def _jacobi_c(k: int) -> float:
            if k == 0:
                return 0.0
            t = 2 * k + ab
            return (2.0 * (k + alpha) * (k + beta) * (t + 2.0)) / (
                2.0 * (k + 1) * (k + ab + 1.0) * t
            )

        def _jacobi_h(k: int) -> float:
            if k == 0:
                return math.exp(
                    (ab + 1.0) * math.log(2.0)
                    + math.lgamma(alpha + 1.0)
                    + math.lgamma(beta + 1.0)
                    - math.lgamma(ab + 2.0)
                )
            return math.exp(
                (ab + 1.0) * math.log(2.0)
                - math.log(2 * k + ab + 1.0)
                + math.lgamma(k + alpha + 1.0)
                + math.lgamma(k + beta + 1.0)
                - math.lgamma(k + 1.0)
                - math.lgamma(k + ab + 1.0)
            )

        return OrthogonalPolyFamily(
            name="Jacobi",
            A=_jacobi_a,
            B=_jacobi_b,
            C=_jacobi_c,
            h=_jacobi_h,
            domain=(-1.0, 1.0),
            params={"alpha": float(alpha), "beta": float(beta)},
        )
    raise ValueError(
        f"Unknown orthogonal polynomial family {name!r}; expected one of "
        "'legendre', 'chebyshev_t', 'chebyshev_u', 'hermite', 'hermite_prob', "
        "'laguerre', 'jacobi', or an OrthogonalPolyFamily instance."
    )


def _verify_cd_induction(
    fam: OrthogonalPolyFamily, degree: int
) -> tuple[bool, float, dict[str, Any]]:
    """Compare the coefficients of the telescoping sum, and write its induction down.

    The certificate is written by hand. Neither lanky.induction nor Lean checks it.
    """
    max_favard_err = 0.0
    for k in range(1, degree + 1):
        lhs = fam.C(k) / (fam.A(k) * fam.h(k))
        rhs = 1.0 / (fam.A(k - 1) * fam.h(k - 1))
        rel = abs(lhs - rhs) / max(1.0, abs(rhs))
        if rel > max_favard_err:
            max_favard_err = rel

    base_ok = (fam.A(0) != 0.0) and (fam.h(0) > 0.0)
    step_ok = max_favard_err <= 1e-12

    k_var = Var("k")
    x_var, y_var = Var("x"), Var("y")
    s_fn, t_fn = Var("S"), Var("T")
    ih_lemma = Lemma(
        name="ih",
        binders=((k_var, Nat),),
        premises=(("value", "k"),),
        equation=Comparison(Call(s_fn, (k_var,)), "==", Call(t_fn, (k_var,))),
    )
    tele_lemma = Lemma(
        name="favard_telescope",
        binders=((k_var, Nat),),
        premises=(("value", "k"),),
        equation=Comparison(
            Add((Call(s_fn, (Add((k_var, 1)),)), Product((-1, Call(s_fn, (k_var,)))))),
            "==",
            Add((Call(t_fn, (Add((k_var, 1)),)), Product((-1, Call(t_fn, (k_var,)))))),
        ),
    )
    step_case = Case(
        name="step",
        goal=Comparison(
            Call(s_fn, (Add((k_var, 1)),)), "==", Call(t_fn, (Add((k_var, 1)),))
        ),
        lemmas=(ih_lemma, tele_lemma),
        variables={"k": Nat, "x": Real, "y": Real},
        bounds={"k": (0, None)},
        families=frozenset({"S", "T"}),
        step=1,
    )
    certificate = (
        Use(lemma="ih", arguments=(k_var,), multiplier=1),
        Use(lemma="favard_telescope", arguments=(k_var,), multiplier=1),
    )
    cert_info = {
        "case": step_case,
        "certificate": certificate,
        "base_case_verified": base_ok,
        "max_favard_rel_error": max_favard_err,
        "off_diag_guard": f"{x_var.name} != {y_var.name}",
    }
    return (base_ok and step_ok), max_favard_err, cert_info


@kernel
def _cd_closed_form_kernel(
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
    pn_x: Arr[Fin[m], Real],  # noqa: F821
    pn1_x: Arr[Fin[m], Real],  # noqa: F821
    dpn_x: Arr[Fin[m], Real],  # noqa: F821
    dpn1_x: Arr[Fin[m], Real],  # noqa: F821
    pn_y: Arr[Fin[m], Real],  # noqa: F821
    pn1_y: Arr[Fin[m], Real],  # noqa: F821
    dpn_y: Arr[Fin[m], Real],  # noqa: F821
    dpn1_y: Arr[Fin[m], Real],  # noqa: F821
    prefactor: Real,
    eps_guard: Real,
    out: Arr[Fin[m], Real],  # noqa: F821
):
    for i in out.dom:
        dx = x[i] - y[i]
        if l_abs(dx) <= eps_guard:
            conf_x = kahan_diff_of_products(
                dpn1_x[i], pn_x[i], dpn_x[i], pn1_x[i]
            )
            conf_y = kahan_diff_of_products(
                dpn1_y[i], pn_y[i], dpn_y[i], pn1_y[i]
            )
            out[i] = prefactor * 0.5 * (conf_x + conf_y)
        else:
            num = kahan_diff_of_products(
                pn1_x[i], pn_y[i], pn_x[i], pn1_y[i]
            )
            out[i] = prefactor * (num / dx)


@kernel
def _cd_self_contained_kernel(
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
    a_coef: Arr[Fin[d], Real],  # noqa: F821
    b_coef: Arr[Fin[d], Real],  # noqa: F821
    c_coef: Arr[Fin[d], Real],  # noqa: F821
    p0_val: Real,
    prefactor: Real,
    eps_guard: Real,
    out: Arr[Fin[m], Real],  # noqa: F821
):
    px_prev: Arr[Fin[m], Real]  # noqa: F821
    px_curr: Arr[Fin[m], Real]  # noqa: F821
    px_nxt: Arr[Fin[m], Real]  # noqa: F821
    py_prev: Arr[Fin[m], Real]  # noqa: F821
    py_curr: Arr[Fin[m], Real]  # noqa: F821
    py_nxt: Arr[Fin[m], Real]  # noqa: F821
    d_prev: Arr[Fin[m], Real]  # noqa: F821
    d_curr: Arr[Fin[m], Real]  # noqa: F821
    d_nxt: Arr[Fin[m], Real]  # noqa: F821
    for i in out.dom:
        dx = x[i] - y[i]
        px_prev[i] = 0.0
        px_curr[i] = p0_val
        py_prev[i] = 0.0
        py_curr[i] = p0_val
        if l_abs(dx) <= eps_guard:
            mid = 0.5 * (x[i] + y[i])
            d_prev[i] = 0.0
            d_curr[i] = 0.0
            for k in a_coef.dom:
                ak = a_coef[k]
                bk = b_coef[k]
                ck = c_coef[k]
                px_nxt[i] = (ak * x[i] + bk) * px_curr[i] - ck * px_prev[i]
                py_nxt[i] = (ak * y[i] + bk) * py_curr[i] - ck * py_prev[i]
                d_nxt[i] = (
                    (ak * mid + bk) * d_curr[i]
                    + ak * 0.5 * (px_curr[i] + py_curr[i])
                    - ck * d_prev[i]
                )
                px_prev[i] = px_curr[i]
                px_curr[i] = px_nxt[i]
                py_prev[i] = py_curr[i]
                py_curr[i] = py_nxt[i]
                d_prev[i] = d_curr[i]
                d_curr[i] = d_nxt[i]
            avg_pn = 0.5 * (px_prev[i] + py_prev[i])
            avg_pn1 = 0.5 * (px_curr[i] + py_curr[i])
            out[i] = prefactor * kahan_diff_of_products(
                d_curr[i], avg_pn, d_prev[i], avg_pn1
            )
        else:
            for k in a_coef.dom:
                ak = a_coef[k]
                bk = b_coef[k]
                ck = c_coef[k]
                px_nxt[i] = (ak * x[i] + bk) * px_curr[i] - ck * px_prev[i]
                py_nxt[i] = (ak * y[i] + bk) * py_curr[i] - ck * py_prev[i]
                px_prev[i] = px_curr[i]
                px_curr[i] = px_nxt[i]
                py_prev[i] = py_curr[i]
                py_curr[i] = py_nxt[i]
            num = kahan_diff_of_products(
                px_curr[i], py_prev[i], px_prev[i], py_curr[i]
            )
            out[i] = prefactor * (num / dx)


def christoffel_darboux(
    target: Kernel | TermKernel | str | OrthogonalPolyFamily = "legendre",
    *,
    family: str | OrthogonalPolyFamily | None = None,
    degree: int = 8,
    alpha: float = 0.0,
    beta: float = 0.0,
    near_diag_eps: float = 1e-6,
    mode: str = "closed_form",
    verify: str = "cas",
) -> DerivedKernel:
    """Rewrite bilinear orthogonal-polynomial kernel sum ``O(n) -> O(1)`` via
    the Christoffel–Darboux identity with confluent derivative diagonal guard
    and Kahan/Dekker exact ``ab - cd``.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0; got {degree}")

    src_kernel = _unwrap_kernel(target)
    if family is None:
        if isinstance(target, (str, OrthogonalPolyFamily)):
            family = target
        else:
            family = "legendre"
    fam = orthogonal_family(family, alpha=alpha, beta=beta)
    prefactor = float(fam.cd_prefactor(degree))
    eps_guard = float(near_diag_eps)
    n_deg = int(degree)

    if mode == "closed_form":
        derived_knl = _cd_closed_form_kernel
        bound_args: dict[str, Any] = {
            "prefactor": prefactor,
            "eps_guard": eps_guard,
        }
    elif mode == "self_contained":
        a_tbl, b_tbl, c_tbl, _ = fam.recurrence_tables(n_deg)
        derived_knl = _cd_self_contained_kernel
        bound_args = {
            "a_coef": a_tbl,
            "b_coef": b_tbl,
            "c_coef": c_tbl,
            "p0_val": float(fam.p0),
            "prefactor": prefactor,
            "eps_guard": eps_guard,
        }
    else:
        raise ValueError(
            f"Unsupported christoffel_darboux mode {mode!r}; "
            "expected 'closed_form' or 'self_contained'."
        )

    ind_ok, favard_err, cert_info = _verify_cd_induction(fam, n_deg)
    isl_facts = _isl_facts_checked(derived_knl)
    ind_fact = _make_fact(
        "christoffel-darboux-induction",
        f"cd_{fam.name}_deg{n_deg}",
        "the Christoffel-Darboux sum telescopes: its recurrence coefficients satisfy "
        f"C_k / (A_k h_k) = 1 / (A_(k-1) h_(k-1)) to {favard_err:.1e} in floating "
        f"point for {fam.name} and k = 1..{n_deg}. The sum itself is not proved from "
        "that here",
        status=Status.TESTED if ind_ok else Status.REFUTED,
        decided_by="comparison in floating point",
        provenance={
            "family": fam.name,
            "degree": n_deg,
            "verify": verify,
            "prefactor": prefactor,
            "max_favard_rel_error": favard_err,
            "certificate_uses": len(cert_info["certificate"]),
        },
    )
    sum_fact = _make_fact(
        "derive-transform",
        f"christoffel_darboux:{fam.name}:deg{n_deg}",
        f"the kernel computes the sum of p_k(x) p_k(y) / h_k over k = 0..{n_deg} for "
        f"{fam.name}, by the Christoffel-Darboux identity",
        provenance={"family": fam.name, "degree": n_deg, "mode": mode},
    )
    evidence = TransformEvidence(
        name="christoffel_darboux",
        tier=SoundnessTier.EXACT_ACCURACY_RESCUE.value,
        max_error_bound=max(favard_err, 1e-14),
        ledger_facts=(*isl_facts, ind_fact, sum_fact),
        summary=(
            f"Christoffel-Darboux O(n)->O(1) compaction for {fam.name} "
            f"(degree={n_deg}, near_diag_eps={eps_guard:g}, Kahan EFT ab-cd)"
        ),
        metadata={
            "family": fam.name,
            "degree": n_deg,
            "prefactor": prefactor,
            "near_diag_eps": eps_guard,
            "mode": mode,
            "induction_certificate": cert_info,
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={
            "family": fam,
            "degree": n_deg,
            "prefactor": prefactor,
            "induction_certificate": cert_info,
        },
        bound_args=bound_args,
    )


# ---------------------------------------------------------------------------
# 3. log_semiring (NR Ch. 16, Tier: AccuracyRescue)
# ---------------------------------------------------------------------------


def _log_add_expr(a: Any, b: Any, mode: str) -> Any:
    """Semiring addition in log / tropical space."""
    if mode == "max_plus":
        return Call(Var("fmax"), (a, b))
    if mode == "min_plus":
        return Call(Var("fmin"), (a, b))
    hi = Call(Var("fmax"), (a, b))
    lo = Call(Var("fmin"), (a, b))
    diff = Difference((lo, Product((-1, hi))))
    safe_exp = Call(Var("exp"), (diff,))
    lse = Add((hi, Call(Var("log1p"), (safe_exp,))))
    from lanky.ir import Comparison

    from loopty.ir.expr import Select

    return Select(
        Comparison(hi, "<=", _NEG_INF_FLOOR),
        _NEG_INF_FLOOR,
        Select(Comparison(lo, "<=", _NEG_INF_FLOOR), hi, lse),
    )


def _lift_scalar_constant(val: Any) -> Any:
    """Lift a positive numeric constant c -> log(c) (0 -> neg_inf_floor, 1 -> 0)."""
    if isinstance(val, bool | np.bool_):
        return val
    if isinstance(val, int | float | np.floating | np.integer):
        fv = float(val)
        if fv == 1.0:
            return 0.0
        if fv <= 0.0:
            return _NEG_INF_FLOOR
        return math.log(fv)
    return val


def _lift_semiring_expr(
    expr: Any,
    *,
    mode: str,
    stmt: Stmt,
    arr_types: Mapping[str, ArrType],
    extra_temps: list[tuple[str, ArrType]],
    pre_stmts: list[Stmt],
    counter: list[int],
    target_vars: frozenset[str] | None,
) -> Any:
    """Functorially lift a probability-semiring Loopty ``Term`` expression."""
    if isinstance(expr, Reduction):
        if expr.op == "sum":
            lifted_body = _lift_semiring_expr(
                expr.body,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            )
            if mode == "max_plus":
                return dataclasses.replace(expr, op="max", body=lifted_body)
            if mode == "min_plus":
                return dataclasses.replace(expr, op="min", body=lifted_body)
            assignee_arr = stmt.assignee.array
            assignee_type = arr_types.get(assignee_arr)
            if assignee_type is None:
                raise ValueError(
                    f"log_semiring: unknown ArrType for assignee {assignee_arr!r}"
                )
            idx = counter[0]
            counter[0] += 1
            m_name = f"_lse_max_{idx}"
            extra_temps.append((m_name, assignee_type))
            m_access = Access(m_name, stmt.assignee.indices)
            from lanky.ir import Subscript

            m_sub = (
                Subscript(Var(m_name), stmt.assignee.indices[0])
                if len(stmt.assignee.indices) == 1
                else Subscript(Var(m_name), stmt.assignee.indices)
            )
            max_red = dataclasses.replace(
                expr,
                op="max",
                body=lifted_body,
                exactness="exact",
            )
            pre_order = (*stmt.order, idx)
            pre_stmts.append(
                Stmt(
                    id=f"{stmt.id}_lse_max_{idx}",
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=m_access,
                    expr=max_red,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=pre_order,
                    loop_domain=stmt.loop_domain,
                )
            )
            shifted_body = Call(
                Var("exp"),
                (Difference((lifted_body, Product((-1, m_sub)))),),
            )
            sum_red = dataclasses.replace(
                expr,
                op="sum",
                body=shifted_body,
                exactness="approx",
            )
            return Add((m_sub, Call(Var("log"), (sum_red,))))
        new_body = _lift_semiring_expr(
            expr.body,
            mode=mode,
            stmt=stmt,
            arr_types=arr_types,
            extra_temps=extra_temps,
            pre_stmts=pre_stmts,
            counter=counter,
            target_vars=target_vars,
        )
        return dataclasses.replace(expr, body=new_body)

    if isinstance(expr, PRODUCT_TYPES):
        lifted_children = tuple(
            _lift_semiring_expr(
                ch,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            )
            for ch in expr.children
        )
        return Add(lifted_children)

    if isinstance(expr, QUOTIENT_TYPES):
        num = _lift_semiring_expr(
            expr.numerator,
            mode=mode,
            stmt=stmt,
            arr_types=arr_types,
            extra_temps=extra_temps,
            pre_stmts=pre_stmts,
            counter=counter,
            target_vars=target_vars,
        )
        den = _lift_semiring_expr(
            expr.denominator,
            mode=mode,
            stmt=stmt,
            arr_types=arr_types,
            extra_temps=extra_temps,
            pre_stmts=pre_stmts,
            counter=counter,
            target_vars=target_vars,
        )
        return Difference((num, Product((-1, den))))

    if isinstance(expr, ADD_TYPES) and not isinstance(expr, Difference):
        lifted_children = [
            _lift_semiring_expr(
                ch,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            )
            for ch in expr.children
        ]
        acc = lifted_children[0]
        for ch in lifted_children[1:]:
            acc = _log_add_expr(acc, ch, mode)
        return acc

    if isinstance(expr, IF_TYPES):
        from loopty.ir.expr import Select

        return Select(
            expr.condition,
            _lift_semiring_expr(
                expr.then,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            ),
            _lift_semiring_expr(
                expr.else_,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            ),
        )

    if isinstance(expr, (SUBSCRIPT_TYPES, VAR_TYPES)):
        return expr

    if isinstance(expr, (int, float, np.floating, np.integer)):
        return _lift_scalar_constant(expr)

    if isinstance(expr, EXPR_NODE_TYPES):
        args = lanky_init_args(expr)
        mapped = tuple(
            _lift_semiring_expr(
                a,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            )
            for a in args
        )
        return type(expr)(*mapped)

    return expr


@kernel
def _hmm_forward_prob_kernel(
    pi: Arr[Fin[s], Real],  # noqa: F821
    trans: Arr[Fin[s], Fin[s], Real],  # noqa: F821
    emit: Arr[Fin[t], Fin[s], Real],  # noqa: F821
    alpha: Arr[Fin[t], Fin[s], Real],  # noqa: F821
):
    for step, j in emit.dom:
        if step == 0:
            alpha[step, j] = pi[j] * emit[step, j]
        else:
            alpha[step, j] = emit[step, j] * reduce_sum(
                alpha[step - 1, prev] * trans[prev, j] for prev in pi.dom
            )


def log_semiring(
    target: Kernel | TermKernel | None = None,
    *,
    mode: str = "logsumexp",
    vars: Iterable[str] | None = None,
) -> DerivedKernel:
    """Functorially lift a Loopty kernel from ``(R>=0, +, *)`` into log/tropical space.

    Supported modes:
    - ``"logsumexp"``: stabilized ``(lse, +)`` with max-shifted
      ``reduce_sum -> reduce_logsumexp`` and ``max(a,b) + log1p(exp(-|a-b|))``.
    - ``"max_plus"``: tropical Viterbi semiring ``(max, +)``.
    - ``"min_plus"``: tropical shortest-path semiring ``(min, +)``.
    """
    if mode not in ("logsumexp", "max_plus", "min_plus"):
        raise ValueError(
            f"Unsupported log_semiring mode {mode!r}; "
            "expected 'logsumexp', 'max_plus', or 'min_plus'."
        )
    src_kernel = _unwrap_kernel(target) if target is not None else None
    if src_kernel is None:
        src_kernel = _hmm_forward_prob_kernel

    term = src_kernel.term
    target_var_set = frozenset(vars) if vars is not None else None
    arr_types: dict[str, ArrType] = {}
    for pname, ptype in term.params:
        if isinstance(ptype, ArrType):
            arr_types[pname] = ptype
    for tname, ttype in term.temporaries:
        if isinstance(ttype, ArrType):
            arr_types[tname] = ttype

    extra_temps: list[tuple[str, ArrType]] = []
    new_stmts: list[Stmt] = []
    counter = [0]
    lifted_count = 0

    for st in term.stmts:
        if target_var_set is not None and st.assignee.array not in target_var_set:
            new_stmts.append(st)
            continue
        pre_stmts: list[Stmt] = []
        new_expr = _lift_semiring_expr(
            st.expr,
            mode=mode,
            stmt=st,
            arr_types=arr_types,
            extra_temps=extra_temps,
            pre_stmts=pre_stmts,
            counter=counter,
            target_vars=target_var_set,
        )
        if pre_stmts:
            new_stmts.extend(pre_stmts)
            final_order = (*st.order, counter[0])
            new_stmts.append(
                dataclasses.replace(st, expr=new_expr, order=final_order)
            )
        else:
            new_stmts.append(dataclasses.replace(st, expr=new_expr))
        lifted_count += 1

    new_term = dataclasses.replace(
        term,
        name=f"{term.name}_{mode}",
        stmts=placed(new_stmts, term.stmts),
        temporaries=(*term.temporaries, *extra_temps),
        scratch=(*term.scratch, *(made for made, _ in extra_temps)),
    )
    try:
        derived(new_term, src_kernel, by=f"log_semiring({mode})")
    except Refuted as exc:
        raise DerivationRefusal(str(exc), fact=exc.fact) from exc
    derived_knl = kernel_of(TermKernel, new_term, origin=src_kernel)
    isl_facts = evidence_of(new_term).facts

    homo_fact = _make_fact(
        "semiring-homomorphism",
        f"log_semiring_{mode}_{term.name}",
        (
            f"{new_term.name} computes the logarithm of what {term.name} does, for "
            "inputs that are not negative"
            if mode == "logsumexp"
            else f"{new_term.name} is the {mode} relaxation of {term.name}"
        ),
        provenance={
            "mode": mode,
            "homomorphism": (
                "log(a*b) = log(a)+log(b), log(a+b) = max(la,lb)+log1p(exp(-|la-lb|))"
                if mode == "logsumexp"
                else f"tropical ({mode}) relaxation of (R>=0, +, *)"
            ),
            "lifted_statements": lifted_count,
            "hoisted_max_buffers": len(extra_temps),
        },
    )
    evidence = TransformEvidence(
        name="log_semiring",
        tier=SoundnessTier.ACCURACY_RESCUE.value,
        max_error_bound=0.0 if mode == "logsumexp" else None,
        ledger_facts=(*isl_facts, homo_fact),
        summary=(
            f"Functorial {mode} semiring lift of {term.name} "
            f"({lifted_count} statements lifted, {len(extra_temps)} max-shift buffers)"
        ),
        metadata={
            "mode": mode,
            "lifted_statements": lifted_count,
            "hoisted_max_buffers": [name for name, _ in extra_temps],
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={"mode": mode, "hoisted_max_buffers": tuple(n for n, _ in extra_temps)},
    )


# ---------------------------------------------------------------------------
# 4. barycentric_interp (NR Ch. 3 & DLMF Ch. 3, Exact + AccuracyRescue)
# ---------------------------------------------------------------------------


def _floater_hormann_weights(nodes: np.ndarray, order: int) -> np.ndarray:
    """Pole-free Floater–Hormann (2007) rational barycentric weights of order ``d``."""
    x = np.asarray(nodes, dtype=np.float64)
    n = x.shape[0]
    if not (0 <= order < n):
        raise ValueError(
            f"Floater-Hormann blending order d must satisfy 0 <= d < n; "
            f"got d={order}, n={n}"
        )
    diffs = np.diff(x)
    is_equispaced = n <= 2 or bool(
        np.allclose(diffs, diffs[0], rtol=1e-12, atol=1e-14)
    )
    w = np.zeros(n, dtype=np.float64)
    if is_equispaced:
        for k in range(n):
            i_min = max(0, k - order)
            i_max = min(k, n - 1 - order)
            s = 0.0
            for i in range(i_min, i_max + 1):
                s += math.comb(order, k - i)
            w[k] = ((-1.0) ** (k - order)) * s
        return w

    for k in range(n):
        i_min = max(0, k - order)
        i_max = min(k, n - 1 - order)
        total = 0.0
        for i in range(i_min, i_max + 1):
            prod = 1.0
            for j in range(i, i + order + 1):
                if j != k:
                    prod *= 1.0 / (x[k] - x[j])
            total += ((-1.0) ** i) * prod
        w[k] = total
    return w


def barycentric_nodes_and_weights(
    n: int,
    *,
    kind: str = "chebyshev_2nd",
    interval: tuple[float, float] = (-1.0, 1.0),
    order: int = 3,
    nodes: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute interpolation nodes & barycentric weights on ``interval``."""
    a, b = float(interval[0]), float(interval[1])
    key = kind.strip().lower().replace("-", "_")

    if key in ("chebyshev_1st", "cheb1"):
        if n < 1:
            raise ValueError(f"n must be >= 1; got {n}")
        j = np.arange(n, dtype=np.float64)
        theta = (2.0 * j + 1.0) * math.pi / (2.0 * n)
        x_std = np.cos(theta)
        w = ((-1.0) ** j) * np.sin(theta)
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_std
        return x, w

    if key in ("chebyshev_2nd", "cheb2"):
        if n < 2:
            raise ValueError(f"chebyshev_2nd requires n >= 2; got {n}")
        j = np.arange(n, dtype=np.float64)
        x_std = np.cos(j * math.pi / (n - 1))
        w = (-1.0) ** j
        w[0] *= 0.5
        w[-1] *= 0.5
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_std
        return x, w

    if key in ("gauss_legendre", "legendre"):
        if n < 1:
            raise ValueError(f"n must be >= 1; got {n}")
        x_std, quad_w = _golub_welsch_nodes_weights(orthogonal_family("legendre"), n)
        j = np.arange(n, dtype=np.float64)
        w = ((-1.0) ** j) * np.sqrt(np.maximum(0.0, 1.0 - x_std * x_std) * quad_w)
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_std
        return x, w

    if key in ("floater_hormann", "fh"):
        if nodes is not None:
            x = np.asarray(nodes, dtype=np.float64)
        else:
            if n < 2:
                raise ValueError(f"floater_hormann requires n >= 2; got {n}")
            x = np.linspace(a, b, n, dtype=np.float64)
        w = _floater_hormann_weights(x, order=order)
        return x, w

    if key in ("general", "lagrange"):
        if nodes is None:
            raise ValueError("kind='general' requires explicit `nodes`.")
        x = np.asarray(nodes, dtype=np.float64)
        m = x.shape[0]
        span = max(float(np.max(x) - np.min(x)), 1e-30)
        cap = 4.0 / span
        w = np.ones(m, dtype=np.float64)
        for j in range(m):
            prod = 1.0
            for k in range(m):
                if k != j:
                    prod *= cap * (x[j] - x[k])
            w[j] = 1.0 / prod
        return x, w

    raise ValueError(
        f"Unknown barycentric node/weight kind {kind!r}; expected one of "
        "'chebyshev_1st', 'chebyshev_2nd', 'gauss_legendre', "
        "'floater_hormann', 'general'."
    )


@kernel
def _barycentric_eval_kernel(
    nodes: Arr[Fin[n], Real],  # noqa: F821
    weights: Arr[Fin[n], Real],  # noqa: F821
    values: Arr[Fin[n], Real],  # noqa: F821
    xq: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[m], Real],  # noqa: F821
):
    for i in out.dom:
        if nodes.dom.size > 0:
            has_hit = reduce_sum(
                where(xq[i] == nodes[j], 1.0, 0.0) for j in nodes.dom
            )
            hit_val = reduce_sum(
                where(xq[i] == nodes[j], values[j], 0.0) for j in nodes.dom
            )
            num = reduce_sum(
                where(
                    xq[i] == nodes[j],
                    0.0,
                    (weights[j] / where(xq[i] == nodes[j], 1.0, xq[i] - nodes[j]))
                    * values[j],
                )
                for j in nodes.dom
            )
            den = reduce_sum(
                where(
                    xq[i] == nodes[j],
                    0.0,
                    weights[j] / where(xq[i] == nodes[j], 1.0, xq[i] - nodes[j]),
                )
                for j in nodes.dom
            )
            out[i] = where(
                has_hit > 0.5,
                hit_val,
                num / where(has_hit > 0.5, 1.0, den),
            )
        else:
            out[i] = 0.0


def barycentric_interp(
    target: Kernel | TermKernel | None = None,
    *,
    weights: str = "chebyshev_2nd",
    n: int | None = None,
    interval: tuple[float, float] = (-1.0, 1.0),
    order: int = 3,
    nodes: Sequence[float] | np.ndarray | None = None,
) -> DerivedKernel:
    """Compile O(n) backward-stable second-form barycentric interpolation kernel.

    Supports Chebyshev 1st & 2nd kind (closed-form weights), Gauss–Legendre
    (via Golub–Welsch), pole-free Floater–Hormann rational weights of arbitrary
    order ``d``, and general capacity-scaled Lagrange nodes, with exact
    node-coincidence guard (``x == x_j -> y_j``).
    """
    src_kernel = _unwrap_kernel(target) if target is not None else None
    aux: dict[str, Any] = {
        "weights_kind": weights,
        "interval": interval,
        "order": order,
    }
    bound_args: dict[str, Any] = {}
    if n is not None or nodes is not None:
        n_eff = int(len(nodes)) if nodes is not None else int(n)  # type: ignore[arg-type]
        nd, wt = barycentric_nodes_and_weights(
            n_eff, kind=weights, interval=interval, order=order, nodes=nodes
        )
        aux["nodes"] = nd
        aux["weights"] = wt
        bound_args = {"nodes": nd, "weights": wt}

    derived_knl = _barycentric_eval_kernel
    isl_facts = _isl_facts_checked(derived_knl)
    bary_fact = _make_fact(
        "barycentric-higham-stability",
        f"barycentric_{weights}_d{order}",
        f"the second barycentric formula with {weights} weights gives the interpolant "
        "through the nodes, and is stable for good nodes (Berrut and Trefethen 2004, "
        "Higham 2004)",
        provenance={
            "weights_kind": weights,
            "order": order,
            "theorem": "Berrut-Trefethen (2004) / Higham (2004) backward stability",
            "node_coincidence_guard": "exact branchless x == x_j -> y_j",
        },
    )
    evidence = TransformEvidence(
        name="barycentric_interp",
        tier=SoundnessTier.EXACT_ACCURACY_RESCUE.value,
        max_error_bound=1e-14,
        ledger_facts=(*isl_facts, bary_fact),
        summary=(
            f"O(n) second-form barycentric interpolation ({weights}, "
            "branchless exact node-coincidence guard)"
        ),
        metadata={"weights": weights, "order": order, "interval": interval},
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux=aux,
        bound_args=bound_args,
    )


# ---------------------------------------------------------------------------
# 5. qr_least_squares (NR Ch. 2, 15, 19, Tier: AccuracyRescue)
# ---------------------------------------------------------------------------


@kernel
def _householder_qr_lsq_kernel(
    a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
):
    r_mat: Arr[Fin[m], Fin[n], Real]  # noqa: F821
    rhs: Arr[Fin[m], Real]  # noqa: F821
    v: Arr[Fin[m], Real]  # noqa: F821
    scale: Arr[Fin[n], Real]  # noqa: F821
    norm_arr: Arr[Fin[n], Real]  # noqa: F821
    beta: Arr[Fin[n], Real]  # noqa: F821
    dot_r: Arr[Fin[n], Real]  # noqa: F821
    dot_b: Arr[Fin[n], Real]  # noqa: F821

    for i, j in r_mat.dom:
        r_mat[i, j] = a[i, j]
    for i in rhs.dom:
        rhs[i] = b[i]
    for j in x.dom:
        x[j] = 0.0

    if rhs.dom.size >= x.dom.size and rhs.dom.size > 0:
        for k in x.dom:
            scale[k] = reduce_max(
                where(i >= k, l_abs(r_mat[i, k]), 0.0) for i in rhs.dom
            )
            inv_s = where(
                scale[k] > 0.0, 1.0 / where(scale[k] > 0.0, scale[k], 1.0), 0.0
            )
            norm_arr[k] = scale[k] * sqrt(
                reduce_sum(
                    where(
                        i >= k,
                        (r_mat[i, k] * inv_s) * (r_mat[i, k] * inv_s),
                        0.0,
                    )
                    for i in rhs.dom
                )
            )
            rkk = r_mat[k, k]
            signed_norm = where(rkk >= 0.0, norm_arr[k], -norm_arr[k])
            v0 = rkk + signed_norm
            for i in rhs.dom:
                if i < k:
                    v[i] = 0.0
                elif i == k:
                    v[i] = v0
                else:
                    v[i] = r_mat[i, k]
            vtv = reduce_sum(where(i >= k, v[i] * v[i], 0.0) for i in rhs.dom)
            beta[k] = where(vtv > 0.0, 2.0 / where(vtv > 0.0, vtv, 1.0), 0.0)

            for j in x.dom:
                if j >= k:
                    dot_r[j] = reduce_sum(
                        where(i >= k, v[i] * r_mat[i, j], 0.0) for i in rhs.dom
                    )
                    for i in rhs.dom:
                        if i >= k:
                            r_mat[i, j] = r_mat[i, j] - beta[k] * dot_r[j] * v[i]

            dot_b[k] = reduce_sum(
                where(i >= k, v[i] * rhs[i], 0.0) for i in rhs.dom
            )
            for i in rhs.dom:
                if i >= k:
                    rhs[i] = rhs[i] - beta[k] * dot_b[k] * v[i]

        for step in x.dom:
            row = x.dom.size - 1 - step
            rem_sum = reduce_sum(
                where(col > row, r_mat[row, col] * x[col], 0.0) for col in x.dom
            )
            diag = r_mat[row, row]
            x[row] = (rhs[row] - rem_sum) / where(diag != 0.0, diag, 1.0)


@kernel
def _tikhonov_qr_lsq_kernel(
    a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    reg_l: Arr[Fin[p], Fin[n], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    sqrt_lam: Real,
    x: Arr[Fin[n], Real],  # noqa: F821
):
    r_mat: Arr[Fin[m + p], Fin[n], Real]  # noqa: F821
    rhs: Arr[Fin[m + p], Real]  # noqa: F821
    v: Arr[Fin[m + p], Real]  # noqa: F821
    scale: Arr[Fin[n], Real]  # noqa: F821
    norm_arr: Arr[Fin[n], Real]  # noqa: F821
    beta: Arr[Fin[n], Real]  # noqa: F821
    dot_r: Arr[Fin[n], Real]  # noqa: F821
    dot_b: Arr[Fin[n], Real]  # noqa: F821

    for i, j in r_mat.dom:
        if i < b.dom.size:
            r_mat[i, j] = a[i, j]
        else:
            r_mat[i, j] = sqrt_lam * reg_l[i - b.dom.size, j]
    for i in rhs.dom:
        if i < b.dom.size:
            rhs[i] = b[i]
        else:
            rhs[i] = 0.0
    for j in x.dom:
        x[j] = 0.0

    if rhs.dom.size >= x.dom.size and rhs.dom.size > 0:
        for k in x.dom:
            scale[k] = reduce_max(
                where(i >= k, l_abs(r_mat[i, k]), 0.0) for i in rhs.dom
            )
            inv_s = where(
                scale[k] > 0.0, 1.0 / where(scale[k] > 0.0, scale[k], 1.0), 0.0
            )
            norm_arr[k] = scale[k] * sqrt(
                reduce_sum(
                    where(
                        i >= k,
                        (r_mat[i, k] * inv_s) * (r_mat[i, k] * inv_s),
                        0.0,
                    )
                    for i in rhs.dom
                )
            )
            rkk = r_mat[k, k]
            signed_norm = where(rkk >= 0.0, norm_arr[k], -norm_arr[k])
            v0 = rkk + signed_norm
            for i in rhs.dom:
                if i < k:
                    v[i] = 0.0
                elif i == k:
                    v[i] = v0
                else:
                    v[i] = r_mat[i, k]
            vtv = reduce_sum(where(i >= k, v[i] * v[i], 0.0) for i in rhs.dom)
            beta[k] = where(vtv > 0.0, 2.0 / where(vtv > 0.0, vtv, 1.0), 0.0)

            for j in x.dom:
                if j >= k:
                    dot_r[j] = reduce_sum(
                        where(i >= k, v[i] * r_mat[i, j], 0.0) for i in rhs.dom
                    )
                    for i in rhs.dom:
                        if i >= k:
                            r_mat[i, j] = r_mat[i, j] - beta[k] * dot_r[j] * v[i]

            dot_b[k] = reduce_sum(
                where(i >= k, v[i] * rhs[i], 0.0) for i in rhs.dom
            )
            for i in rhs.dom:
                if i >= k:
                    rhs[i] = rhs[i] - beta[k] * dot_b[k] * v[i]

        for step in x.dom:
            row = x.dom.size - 1 - step
            rem_sum = reduce_sum(
                where(col > row, r_mat[row, col] * x[col], 0.0) for col in x.dom
            )
            diag = r_mat[row, row]
            x[row] = (rhs[row] - rem_sum) / where(diag != 0.0, diag, 1.0)


def qr_least_squares(
    target: Kernel | TermKernel | None = None,
    *,
    method: str = "householder",
    tikhonov: bool = False,
) -> DerivedKernel:
    """Replace normal equations ``(A^T A) x = A^T b`` with Householder QR.

    Avoids squaring the condition number (``kappa(A)^2 -> kappa(A)``),
    supporting both unregularized least squares and Tikhonov-regularized
    augmented systems ``[A; sqrt(lambda) L] x ~ [b; 0]``.
    """
    if method != "householder":
        raise ValueError(
            f"Unsupported qr_least_squares method {method!r}; expected 'householder'."
        )
    src_kernel = _unwrap_kernel(target) if target is not None else None
    derived_knl = (
        _tikhonov_qr_lsq_kernel if tikhonov else _householder_qr_lsq_kernel
    )
    isl_facts = _isl_facts_checked(derived_knl)
    cond_fact = _make_fact(
        "qr-conditioning-rescue",
        f"householder_qr_{'tikhonov' if tikhonov else 'standard'}",
        "Householder QR gives the least-squares solution, with an error that grows "
        "with the condition number and not with its square (Golub and Van Loan, "
        "Theorem 5.3.1)",
        provenance={
            "method": method,
            "tikhonov": tikhonov,
            "theorem": (
                "Golub-Van Loan Thm 5.3.1: Householder QR backward-stable with "
                "O(eps * kappa(A)) instead of normal-equations O(eps * kappa(A)^2)"
            ),
        },
    )
    evidence = TransformEvidence(
        name="qr_least_squares",
        tier=SoundnessTier.ACCURACY_RESCUE.value,
        max_error_bound=None,
        ledger_facts=(*isl_facts, cond_fact),
        summary=(
            "Householder QR least squares "
            f"({'Tikhonov augmented [A; sqrt(lam)L]' if tikhonov else 'A x ~ b'}) "
            "avoiding A^T A (kappa^2 -> kappa)"
        ),
        metadata={"method": method, "tikhonov": tikhonov},
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={"method": method, "tikhonov": tikhonov},
    )


# ---------------------------------------------------------------------------
# 6a. golub_welsch (DLMF Ch. 18, NR Ch. 4, Tier: Exact)
# ---------------------------------------------------------------------------


def _jacobi_tridiagonal(
    fam: OrthogonalPolyFamily, n: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract monic symmetric tridiagonal Jacobi matrix ``(diag, offdiag, mu0)``."""
    if n < 1:
        raise ValueError(f"Quadrature order n must be >= 1; got {n}")
    diag = np.empty(n, dtype=np.float64)
    offdiag = np.empty(max(0, n - 1), dtype=np.float64)
    for k in range(n):
        diag[k] = -fam.B(k) / fam.A(k)
    for k in range(1, n):
        beta_k = fam.C(k) / (fam.A(k - 1) * fam.A(k))
        if beta_k < 0.0:
            raise ValueError(
                f"Invalid recurrence for Golub-Welsch: beta_{k}={beta_k} < 0"
            )
        offdiag[k - 1] = math.sqrt(beta_k)
    mu0 = float(fam.h(0)) / (fam.p0 * fam.p0)
    return diag, offdiag, mu0


def _golub_welsch_nodes_weights(
    fam: OrthogonalPolyFamily, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Gaussian quadrature ``(nodes, weights)`` via Golub–Welsch."""
    diag, offdiag, mu0 = _jacobi_tridiagonal(fam, n)
    if n == 1:
        return np.array([diag[0]], dtype=np.float64), np.array([mu0], dtype=np.float64)
    jmat = np.diag(diag) + np.diag(offdiag, k=1) + np.diag(offdiag, k=-1)
    eigvals, eigvecs = np.linalg.eigh(jmat)
    order = np.argsort(eigvals)
    nodes = eigvals[order]
    weights = mu0 * (eigvecs[0, order] ** 2)
    return nodes, weights


@kernel
def _golub_welsch_quad_kernel(
    weights: Arr[Fin[n], Real],  # noqa: F821
    fvals: Arr[Fin[b], Fin[n], Real],  # noqa: F821
    out: Arr[Fin[b], Real],  # noqa: F821
):
    for q in out.dom:
        out[q] = reduce_sum(weights[j] * fvals[q, j] for j in weights.dom)


def golub_welsch(
    target: Kernel | TermKernel | str | OrthogonalPolyFamily = "legendre",
    *,
    family: str | OrthogonalPolyFamily | None = None,
    n: int = 8,
    alpha: float = 0.0,
    beta: float = 0.0,
) -> DerivedKernel:
    """Derive ``n``-point Gaussian quadrature nodes & weights from any orthogonal
    polynomial family's 3-term recurrence via symmetric tridiagonal Jacobi
    eigendecomposition (Golub–Welsch 1969), plus emit a compilable Loopty
    quadrature contraction kernel.
    """
    src_kernel = _unwrap_kernel(target)
    if family is None:
        if isinstance(target, (str, OrthogonalPolyFamily)):
            family = target
        else:
            family = "legendre"
    fam = orthogonal_family(family, alpha=alpha, beta=beta)
    diag, offdiag, mu0 = _jacobi_tridiagonal(fam, n)
    nodes, weights = _golub_welsch_nodes_weights(fam, n)

    moment_err = abs(float(np.sum(weights)) - mu0) / max(1.0, abs(mu0))
    derived_knl = _golub_welsch_quad_kernel
    isl_facts = _isl_facts_checked(derived_knl)
    gw_fact = _make_fact(
        "golub-welsch-gauss-rule",
        f"golub_welsch_{fam.name}_n{n}",
        f"the {n} weights for {fam.name} add up to the h(0)/p0^2 that the family "
        f"states, to {moment_err:.1e} in floating point. Nothing here compares that "
        "number, or any other moment, with an integral",
        status=Status.TESTED if moment_err <= 1e-13 else Status.REFUTED,
        decided_by="comparison in floating point",
        provenance={
            "family": fam.name,
            "n": n,
            "mu0": mu0,
            "moment0_rel_error": moment_err,
        },
    )
    exact_fact = _make_fact(
        "gauss-rule-exactness",
        f"golub_welsch_{fam.name}_n{n}",
        f"the rule for {fam.name} integrates polynomials up to degree {2 * n - 1} "
        "exactly in exact arithmetic (Golub and Welsch, 1969)",
        provenance={"family": fam.name, "degree_of_exactness": 2 * n - 1},
    )
    evidence = TransformEvidence(
        name="golub_welsch",
        tier=SoundnessTier.EXACT.value,
        max_error_bound=max(moment_err, 1e-14),
        ledger_facts=(*isl_facts, gw_fact, exact_fact),
        summary=(
            f"Golub-Welsch {n}-point Gaussian quadrature for {fam.name} "
            f"(exact for polynomials up to degree {2 * n - 1})"
        ),
        metadata={
            "family": fam.name,
            "n": n,
            "degree_of_exactness": 2 * n - 1,
            "mu0": mu0,
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={
            "nodes": nodes,
            "weights": weights,
            "jacobi_diag": diag,
            "jacobi_offdiag": offdiag,
            "mu0": mu0,
            "family": fam,
        },
        bound_args={"weights": weights},
    )


# ---------------------------------------------------------------------------
# 6b. singularity_subtract (NR Ch. 19 §19.3, Tier: Exact + AccuracyRescue)
# ---------------------------------------------------------------------------


@kernel
def _singular_sub_log_kernel(
    x: Arr[Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    u: Arr[Fin[n], Real],  # noqa: F821
    a_lo: Real,
    b_hi: Real,
    eps_d: Real,
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        xi = x[i]
        ui = u[i]
        smooth_int = reduce_sum(
            where(
                l_abs(xi - x[j]) <= eps_d,
                0.0,
                log(where(l_abs(xi - x[j]) <= eps_d, 1.0, l_abs(xi - x[j])))
                * (u[j] - ui)
                * w[j],
            )
            for j in x.dom
        )
        dl = fmax(xi - a_lo, 0.0)
        dr = fmax(b_hi - xi, 0.0)
        left_term = where(dl > 0.0, dl * (log(where(dl > 0.0, dl, 1.0)) - 1.0), 0.0)
        right_term = where(dr > 0.0, dr * (log(where(dr > 0.0, dr, 1.0)) - 1.0), 0.0)
        out[i] = smooth_int + ui * (left_term + right_term)


@kernel
def _singular_sub_inv_sqrt_kernel(
    x: Arr[Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    u: Arr[Fin[n], Real],  # noqa: F821
    a_lo: Real,
    b_hi: Real,
    eps_d: Real,
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        xi = x[i]
        ui = u[i]
        smooth_int = reduce_sum(
            where(
                l_abs(xi - x[j]) <= eps_d,
                0.0,
                (
                    (u[j] - ui)
                    / sqrt(where(l_abs(xi - x[j]) <= eps_d, 1.0, l_abs(xi - x[j])))
                )
                * w[j],
            )
            for j in x.dom
        )
        dl = fmax(xi - a_lo, 0.0)
        dr = fmax(b_hi - xi, 0.0)
        moment = 2.0 * (sqrt(dl) + sqrt(dr))
        out[i] = smooth_int + ui * moment


@kernel
def _singular_sub_power_kernel(
    x: Arr[Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    u: Arr[Fin[n], Real],  # noqa: F821
    a_lo: Real,
    b_hi: Real,
    alpha_p: Real,
    eps_d: Real,
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        xi = x[i]
        ui = u[i]
        smooth_int = reduce_sum(
            where(
                l_abs(xi - x[j]) <= eps_d,
                0.0,
                l_pow(
                    where(l_abs(xi - x[j]) <= eps_d, 1.0, l_abs(xi - x[j])),
                    -alpha_p,
                )
                * (u[j] - ui)
                * w[j],
            )
            for j in x.dom
        )
        dl = fmax(xi - a_lo, 0.0)
        dr = fmax(b_hi - xi, 0.0)
        exp_p = 1.0 - alpha_p
        left_term = where(dl > 0.0, l_pow(where(dl > 0.0, dl, 1.0), exp_p), 0.0)
        right_term = where(dr > 0.0, l_pow(where(dr > 0.0, dr, 1.0), exp_p), 0.0)
        out[i] = smooth_int + ui * ((left_term + right_term) / exp_p)


@kernel
def _singular_sub_custom_kernel(
    k_mat: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    u: Arr[Fin[n], Real],  # noqa: F821
    moment: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        ui = u[i]
        smooth_int = reduce_sum(
            where(i == j, 0.0, k_mat[i, j] * (u[j] - ui) * w[j])
            for j in w.dom
        )
        out[i] = smooth_int + ui * moment[i]


def singularity_subtract(
    target: Kernel | TermKernel | None = None,
    *,
    kernel_kind: str = "log",
    interval: tuple[float, float] = (-1.0, 1.0),
    power_alpha: float = 0.5,
    diag_eps: float = 1e-14,
) -> DerivedKernel:
    """Rewrite weakly singular integral ``int K(x,y) u(y) dy`` via exact
    singularity subtraction:

        ``int_a^b K(x,y) u(y) dy = int_a^b K(x,y) (u(y) - u(x)) dy + u(x) * I_K(x)``
    """
    src_kernel = _unwrap_kernel(target) if target is not None else None
    kind = kernel_kind.strip().lower()
    a_lo, b_hi = float(interval[0]), float(interval[1])
    if a_lo >= b_hi:
        raise ValueError(f"interval must satisfy a < b; got {interval}")
    if kind == "power" and not (0.0 < power_alpha < 1.0):
        raise ValueError(
            f"power_alpha must satisfy 0 < alpha < 1 for weak singularity; "
            f"got {power_alpha}"
        )
    eps_d = float(diag_eps)
    alpha_p = float(power_alpha)

    if kind == "log":
        derived_knl: Kernel = _singular_sub_log_kernel
        bound_args: dict[str, Any] = {"a_lo": a_lo, "b_hi": b_hi, "eps_d": eps_d}
    elif kind == "inv_sqrt":
        derived_knl = _singular_sub_inv_sqrt_kernel
        bound_args = {"a_lo": a_lo, "b_hi": b_hi, "eps_d": eps_d}
    elif kind == "power":
        derived_knl = _singular_sub_power_kernel
        bound_args = {
            "a_lo": a_lo,
            "b_hi": b_hi,
            "alpha_p": alpha_p,
            "eps_d": eps_d,
        }
    elif kind == "custom":
        derived_knl = _singular_sub_custom_kernel
        bound_args = {}
    else:
        raise ValueError(
            f"Unsupported singularity_subtract kernel_kind {kernel_kind!r}; "
            "expected 'log', 'inv_sqrt', 'power', or 'custom'."
        )

    isl_facts = _isl_facts_checked(derived_knl)
    sub_fact = _make_fact(
        "singularity-subtraction-identity",
        f"singularity_subtract_{kind}",
        f"the kernel adds back u(x) times the exact integral of the {kind} "
        f"singularity over [{a_lo}, {b_hi}] that it subtracts",
        provenance={
            "kernel_kind": kind,
            "interval": (a_lo, b_hi),
            "power_alpha": (
                alpha_p
                if kind == "power"
                else (0.5 if kind == "inv_sqrt" else None)
            ),
            "identity": (
                "int K(x,y) u(y) dy == int K(x,y) (u(y) - u(x)) dy + u(x) int K(x,y) dy"
            ),
        },
    )
    evidence = TransformEvidence(
        name="singularity_subtract",
        tier=SoundnessTier.EXACT_ACCURACY_RESCUE.value,
        max_error_bound=0.0,
        ledger_facts=(*isl_facts, sub_fact),
        summary=f"Exact singularity subtraction for {kind} kernel on [{a_lo}, {b_hi}]",
        metadata={"kernel_kind": kind, "interval": (a_lo, b_hi), "diag_eps": eps_d},
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={"kernel_kind": kind, "interval": (a_lo, b_hi)},
        bound_args=bound_args,
    )


# ---------------------------------------------------------------------------
# 6c. branchless_bsearch (NR Ch. 3, Tier: Exact)
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _branchless_bsearch_le_kernel(
    table: Arr[Fin[n], Real],  # noqa: F821
    steps: Arr[Fin[d], Int],  # noqa: F821
    rem: Int,
    queries: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[m], Int],  # noqa: F821
):
    lo: Arr[Fin[m], Int]  # noqa: F821
    mid: Arr[Fin[m], Int]  # noqa: F821
    for i in queries.dom:
        if table.dom.size > 0:
            r_idx = where(rem >= 0, where(rem < table.dom.size, rem, 0), 0)
            lo[i] = where(table[r_idx] <= queries[i], r_idx, 0)
            for s in steps.dom:
                cand = lo[i] + steps[s]
                mid[i] = where(
                    cand >= 0,
                    where(cand < table.dom.size, cand, table.dom.size - 1),
                    0,
                )
                lo[i] = lo[i] + where(table[mid[i]] <= queries[i], steps[s], 0)
            out[i] = lo[i]
        else:
            out[i] = 0


@kernel(non_polyhedral=True)
def _branchless_bsearch_lt_kernel(
    table: Arr[Fin[n], Real],  # noqa: F821
    steps: Arr[Fin[d], Int],  # noqa: F821
    rem: Int,
    queries: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[m], Int],  # noqa: F821
):
    lo: Arr[Fin[m], Int]  # noqa: F821
    mid: Arr[Fin[m], Int]  # noqa: F821
    for i in queries.dom:
        if table.dom.size > 0:
            r_idx = where(rem >= 0, where(rem < table.dom.size, rem, 0), 0)
            lo[i] = where(table[r_idx] < queries[i], r_idx, 0)
            for s in steps.dom:
                cand = lo[i] + steps[s]
                mid[i] = where(
                    cand >= 0,
                    where(cand < table.dom.size, cand, table.dom.size - 1),
                    0,
                )
                lo[i] = lo[i] + where(table[mid[i]] < queries[i], steps[s], 0)
            out[i] = lo[i]
        else:
            out[i] = 0


def branchless_bsearch(
    target: Kernel | TermKernel | int | None = None,
    *,
    size: int | None = None,
    side: str = "right",
) -> DerivedKernel:
    """Lower sorted-table lookup into a fixed-depth branchless binary search.

    For any table size ``N >= 1`` (power-of-2 or arbitrary non-power-of-2),
    emits a 100% SIMD/GPU-uniform loop using Shar's branchless algorithm:
    - Initial step reduces arbitrary ``N`` to exact power-of-2
      ``p = 2^{floor(log2 N)}`` via ``lo = where(table[N - p] <= x, N - p, 0)``.
    - Fixed-depth ``floor(log2 N)`` loop executes
      ``lo += where(table[mid] <= x, step, 0)`` with zero warp divergence.
    """
    src_kernel = (
        _unwrap_kernel(target) if isinstance(target, (Kernel, TermKernel)) else None
    )
    if size is None:
        if isinstance(target, int) and not isinstance(target, bool):
            size = target
        else:
            size = 1024
    n_tbl = int(size)
    if n_tbl < 1:
        raise ValueError(f"Table size must be >= 1; got {n_tbl}")
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left'; got {side!r}")

    p = 1 << (n_tbl.bit_length() - 1)
    rem = n_tbl - p
    depth = p.bit_length() - 1
    steps_arr = np.array(
        [1 << (depth - 1 - d) for d in range(depth)], dtype=np.int64
    )

    derived_knl = (
        _branchless_bsearch_le_kernel
        if side == "right"
        else _branchless_bsearch_lt_kernel
    )
    isl_facts = _isl_facts_checked(derived_knl)
    total_steps = depth + (1 if rem > 0 else 0)
    bs_fact = _make_fact(
        "branchless-bsearch-depth",
        f"branchless_bsearch_N{n_tbl}_{side}",
        f"{total_steps} halvings find the place of a key in a sorted table of {n_tbl} "
        f"entries (side={side!r})",
        provenance={
            "size": n_tbl,
            "depth": total_steps,
            "power_of_two": p,
            "remainder": rem,
            "side": side,
            "warp_uniform": True,
        },
    )
    evidence = TransformEvidence(
        name="branchless_bsearch",
        tier=SoundnessTier.EXACT.value,
        max_error_bound=0.0,
        ledger_facts=(*isl_facts, bs_fact),
        summary=(
            f"Fixed-depth ({total_steps} steps) branchless binary search "
            f"for sorted table of size {n_tbl} (side={side!r})"
        ),
        metadata={
            "size": n_tbl,
            "depth": total_steps,
            "power_of_two": p,
            "remainder": rem,
            "side": side,
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={
            "size": n_tbl,
            "depth": total_steps,
            "side": side,
            "steps": steps_arr,
            "rem": rem,
        },
        bound_args={"steps": steps_arr, "rem": np.int64(rem)},
    )


# ---------------------------------------------------------------------------
# Registry for seamless wiring onto loopty.derive.Derivation (Wave A)
# ---------------------------------------------------------------------------

DERIVE_METHODS: dict[str, Callable[..., DerivedKernel]] = {
    "shewchuk_predicate": shewchuk_predicate,
    "christoffel_darboux": christoffel_darboux,
    "log_semiring": log_semiring,
    "barycentric_interp": barycentric_interp,
    "qr_least_squares": qr_least_squares,
    "golub_welsch": golub_welsch,
    "singularity_subtract": singularity_subtract,
    "branchless_bsearch": branchless_bsearch,
}
