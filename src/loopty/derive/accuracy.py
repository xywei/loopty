"""Tier 2 floating-point accuracy rescues and Error-Free Transformations.

Provides composable Error-Free Transformations (EFTs) and kernel
derivation passes that rescue catastrophic cancellation, accumulation drift,
range-reduction error, and mixed-precision emulation:

- EFT primitives: :func:`two_sum`, :func:`fast_two_sum`, :func:`two_prod`,
  plus double-double building blocks :func:`dd_add`, :func:`dd_mul`.
- Compensated reductions: :func:`compensated_sum` (Kahan, Neumaier, Klein),
  :func:`compensated_dot` (Ogita-Rump-Oishi ``Dot2``).
- Cancellation rescues: :func:`kahan_diff_of_products`,
  :func:`cancellation_rescue` (``expm1``, ``log1p``, ``hypot``, ``half_angle``,
  ``rationalize``, ``log_add_exp``, ``softplus``, ``citardauq``).
- Range reduction & emulated extended precision: :func:`cody_waite`,
  :func:`double_double`, :func:`ozaki_slice`.

Every transform returns a :class:`DerivedResult` (unpackable as
``(derived_kernel, evidence)``), runs full ISL verification (``0 REFUTED``),
and attaches structured Higham error-bound metadata in
:class:`TransformEvidence`.
"""

from __future__ import annotations

import dataclasses
import decimal
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal, NamedTuple

import numpy as np

from loopty.derive._evidence import Checked
from loopty.ir.library import library
from loopty.schedule.batch_lift import TermKernel

__all__ = [
    "DERIVE_METHODS",
    "DerivationError",
    "DerivedKernel",
    "DerivedResult",
    "EquilibratedOperator",
    "EquilibratedOperatorPair",
    "TransformEvidence",
    "cancellation_rescue",
    "cody_waite",
    "compensated_dot",
    "compensated_sum",
    "copysign",
    "dd_add",
    "dd_mul",
    "double_double",
    "equilibrate",
    "equilibrate_operator",
    "equilibrate_operator_pair",
    "fast_two_sum",
    "fma",
    "kahan_diff_of_products",
    "ozaki_slice",
    "two_prod",
    "two_sum",
]


# ---------------------------------------------------------------------------
# Registered C99 / OpenCL library primitives (fma, copysign)
# ---------------------------------------------------------------------------


def _exact_fma_scalar(a: float, b: float, c: float) -> float:
    """IEEE-754 exact fused multiply-add in Python (3.13 math.fma or Fraction)."""
    if hasattr(math, "fma"):
        return math.fma(float(a), float(b), float(c))
    fa, fb, fc = float(a), float(b), float(c)
    if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fc)):
        return fa * fb + fc
    return float(Fraction(fa) * Fraction(fb) + Fraction(fc))


@library(
    c="fma",
    c_float32="fmaf",
    opencl="fma",
    opencl_float32="fma",
    within=1e-15,
)
def fma(a: float, b: float, c: float) -> float:
    """Exact fused multiply-add ``a * b + c`` with a single rounding."""
    single = (
        isinstance(a, np.float32)
        and isinstance(b, np.float32)
        and isinstance(c, np.float32)
    )
    res = _exact_fma_scalar(float(a), float(b), float(c))
    return np.float32(res) if single else res


@library(
    c="copysign",
    c_float32="copysignf",
    opencl="copysign",
    opencl_float32="copysign",
    within=1e-15,
)
def copysign(x: float, y: float) -> float:
    """Magnitude of ``x`` with the sign of ``y``."""
    single = isinstance(x, np.float32) and isinstance(y, np.float32)
    res = math.copysign(float(x), float(y))
    return np.float32(res) if single else res


# ---------------------------------------------------------------------------
# Shared evidence, result, and derived kernel types
# ---------------------------------------------------------------------------


class DerivationError(ValueError):
    """Raised when a derivation transform cannot match or fails a check."""


def _resolve_lanky_known_refs(
    *names: str,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Resolve ``lanky.known`` theorem names into canonical refs and live ``fact_id``s.

    Works across both ``lanky>=0.12.1`` (where Horner/Estrin rounding, downward
    recurrence, orthogonal conditioning, and radix-2 similarity bounds are
    registered claims) and older ``lanky`` releases (falling back cleanly
    without raising ``AttributeError``).
    """
    canonical: list[str] = []
    short_names: list[str] = []
    seen: set[str] = set()
    for raw in names:
        short = raw.removeprefix("lanky.known.")
        full = f"lanky.known.{short}"
        if full not in seen:
            seen.add(full)
            canonical.append(full)
            short_names.append(short)
    if not canonical:
        return (), {}

    fact_ids: dict[str, str] = {}
    try:
        import lanky.known as lanky_known
    except Exception:
        lanky_known = None

    if lanky_known is not None:
        for full, short in zip(canonical, short_names, strict=True):
            claim = getattr(lanky_known, short, None)
            fid = getattr(claim, "fact_id", None) if claim is not None else None
            if isinstance(fid, str) and fid:
                fact_ids[full] = fid
    return tuple(canonical), fact_ids


@dataclass(frozen=True)
class TransformEvidence(Checked):
    """What a transform claims, and the ledger facts of what was checked.

    ``max_error_bound`` is the error the transform claims, or None where it claims none,
    and ``ledger_facts`` say what is known of it and of the numbers. ``verified`` is
    read off those facts (:class:`~loopty.derive._evidence.Checked`): it is true only if
    a check that ran covers the claim.
    """

    name: str
    tier: Literal["exact", "accuracy_rescue", "bounded_approx"]
    max_error_bound: float | None = None
    higham_report: Mapping[str, Any] = field(default_factory=dict)
    ledger_facts: tuple[Any, ...] = ()
    domain: tuple[float, float] | None = None
    notes: str = ""
    lanky_known_refs: tuple[str, ...] = ()


class DerivedKernel(TermKernel):
    """Derived :class:`~loopty.ir.term.Term`-backed kernel from ``loopty.derive``."""

    def __init__(
        self,
        term: Any,
        *,
        origin: Any = None,
        evidence: TransformEvidence,
    ) -> None:
        origin_qual = (
            getattr(origin, "qualname", getattr(origin, "__name__", term.name))
            if origin is not None
            else term.name
        )
        super().__init__(
            term,
            origin=origin,
            qualname=f"{origin_qual}.{evidence.name}",
            where=getattr(origin, "where", term.where or "<derive>:1"),
            module=getattr(origin, "module", ""),
        )
        self.evidence: TransformEvidence = evidence

    @property
    def lanky_known_refs(self) -> tuple[str, ...]:
        """Canonical ``lanky.known`` theorem references backing this derivation."""
        return self.evidence.lanky_known_refs

    def facts(self) -> tuple[Any, ...]:
        """Return ISL verification facts plus the derivation ledger facts."""
        from loopty.verify.typing import decided_facts

        return (*decided_facts(self._term), *self.evidence.ledger_facts)

    def compile_c(
        self,
        *,
        vnni: bool = True,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> Any:
        """Compile this derived kernel directly to Native C.

        For dense 2D or 3D-batched FP64 GEMM kernels derived via
        ``ozaki_slice(..., slice_dtype="int8")``, ``Schedule(self,
        target="c").compile_c()`` automatically lowers through the verified
        AVX-512 VNNI / AVX2 / ARM64 SDOT Ozaki FP64 GEMM backend when
        ``vnni=True`` (pass ``vnni=False`` to compile the explicit Loopy IR).
        """
        from loopty.schedule import Schedule

        sched = Schedule(self, target="c")
        if not vnni:
            sched._disable_ozaki_vnni = True
            return sched.compiled()
        if sched._resolve_c_ozaki_lowering() is not None:
            return sched.compile_c(
                native=native, openmp=openmp, extra_flags=extra_flags
            )
        return sched.compiled()


class DerivedResult(NamedTuple):
    """Return value of standalone ``loopty.derive`` transforms.

    Supports both tuple unpacking ``dk, ev = transform(knl, ...)`` and
    attribute access ``res.kernel`` / ``res.evidence``.
    """

    kernel: DerivedKernel
    evidence: TransformEvidence


# ---------------------------------------------------------------------------
# Shared Term / Expression utilities (reused by approx.py and tricks.py)
# ---------------------------------------------------------------------------


def _is_symbolic(val: Any) -> bool:
    """Return True if ``val`` is a Loopty/pymbolic/lanky symbolic node."""
    import pymbolic.primitives as prim

    return isinstance(val, prim.ExpressionNode)


def _resolve_term(kernel_or_term: Any) -> tuple[Any, Any]:
    """Extract ``(Term, origin)`` from a Kernel, TermKernel, DerivedResult, or Term."""
    from loopty.ir.term import Term

    if isinstance(kernel_or_term, DerivedResult):
        kernel_or_term = kernel_or_term.kernel
    if isinstance(kernel_or_term, Term):
        return kernel_or_term, None
    if hasattr(kernel_or_term, "term"):
        return kernel_or_term.term, kernel_or_term
    raise DerivationError(
        f"expected a Loopty Kernel, TermKernel, or Term; "
        f"got {type(kernel_or_term).__name__}"
    )


def _dtype_info(dtype: Any) -> tuple[float, str, Any]:
    """Return ``(unit_roundoff, label, zero_literal)`` for an element dtype/sort."""
    from loopty.ir.contract import native_storage

    storage = native_storage(dtype)
    if storage == np.float32:
        return 2.0**-24, "fp32", np.float32(0.0)
    if storage == np.float16:
        return 2.0**-11, "fp16", np.float16(0.0)
    return 2.0**-53, "fp64", 0.0


def _typed_const(val: float, dtype: Any) -> Any:
    """Build a numeric literal matching ``dtype`` (float32 if single, else float)."""
    from loopty.ir.contract import native_storage

    storage = native_storage(dtype)
    if storage == np.float32:
        return np.float32(val)
    return float(val)


def _fresh_name(existing: Iterable[str], stem: str) -> str:
    """Return a name starting with ``stem`` not present in ``existing``."""
    used = set(existing)
    if stem not in used:
        return stem
    idx = 0
    while f"{stem}_{idx}" in used:
        idx += 1
    return f"{stem}_{idx}"


def _all_term_names(term: Any) -> set[str]:
    """Collect every array, parameter, size, statement, and binder name in ``term``."""
    names: set[str] = set(term.sizes)
    names.update(name for name, _ in term.params)
    names.update(name for name, _ in term.temporaries)
    names.update(name for name, _ in term.tables)
    names.update(stmt.id for stmt in term.stmts)
    for stmt in term.stmts:
        names.update(stmt.inames)
    return names


def _resolve_target_name(target: Any) -> str | None:
    """Normalize a ``target`` handle / string / None into a target name or None."""
    if target is None:
        return None
    if isinstance(target, str):
        return target
    if hasattr(target, "name") and isinstance(target.name, str):
        return target.name
    if hasattr(target, "id") and isinstance(target.id, str):
        return target.id
    raise DerivationError(f"unsupported target specifier: {target!r}")


def _matches_target(stmt: Any, target_name: str | None) -> bool:
    """Whether ``stmt`` matches ``target_name`` (or any statement if ``None``)."""
    if target_name is None:
        return True
    return stmt.id == target_name or stmt.assignee.array == target_name


def _domain_iname_extent(dom: Any, iname: str) -> Any:
    """Return the exact symbolic extent ``max(iname) + 1`` for ``iname`` in ``dom``."""
    import islpy as isl
    import pymbolic.primitives as prim

    from loopty.verify.isl_bridge import find_dim_by_name, pw_aff_to_expr

    pos = find_dim_by_name(dom, isl.dim_type.set, iname)
    if pos < 0:
        raise DerivationError(f"iname {iname!r} not found in domain {dom}")
    pw_max = dom.dim_max(pos)
    one = isl.PwAff.from_aff(
        isl.Aff.val_on_domain(
            pw_max.get_domain_space(),
            isl.Val.int_from_si(dom.get_ctx(), 1),
        )
    )
    extent = pw_aff_to_expr(pw_max.add(one))
    # Collapse trivial (-1 + n) + 1 if ISL returned a Sum
    if isinstance(extent, prim.Sum) and len(extent.children) == 2:
        c0, c1 = extent.children
        if c0 == 0:
            return c1
        if c1 == 0:
            return c0
    return extent


def _outer_temp_spec(
    term: Any,
    stmt: Any,
    dtype: Any,
) -> tuple[Any, tuple[Any, ...], Any]:
    """Compute ``(ArrType, indices_tuple, subscript_index)`` scoped to ``stmt``."""
    from lanky.terms import Var

    from loopty.ir.term import ArrType

    if not stmt.inames:
        arr_type = ArrType(axes=(1,), dtype=dtype, ragged=(False,))
        return arr_type, (0,), 0

    arr_types = term.array_types
    axes: list[Any] = []
    indices: list[Any] = []
    iname_extents: dict[str, Any] = {}
    assignee_typ = arr_types.get(stmt.assignee.array)
    if assignee_typ is not None and not any(assignee_typ.ragged):
        for idx_expr, axis in zip(
            stmt.assignee.indices, assignee_typ.axes, strict=False
        ):
            if hasattr(idx_expr, "name") and idx_expr.name in stmt.inames:
                iname_extents.setdefault(idx_expr.name, axis)

    for iname in stmt.inames:
        if iname not in iname_extents:
            iname_extents[iname] = _domain_iname_extent(stmt.domain, iname)
        axes.append(iname_extents[iname])
        indices.append(Var(iname))

    arr_type = ArrType(
        axes=tuple(axes),
        dtype=dtype,
        ragged=tuple(False for _ in axes),
    )
    sub_idx: Any = indices[0] if len(indices) == 1 else tuple(indices)
    return arr_type, tuple(indices), sub_idx


def _make_sub(name: str, sub_idx: Any) -> Any:
    """Create ``Subscript(Var(name), sub_idx)``."""
    import pymbolic.primitives as prim
    from lanky.terms import Var

    return prim.Subscript(Var(name), sub_idx)


def _make_add(a: Any, b: Any) -> Any:
    from lanky.terms import Add

    return Add((a, b))


def _make_sub_expr(a: Any, b: Any) -> Any:
    from lanky.terms import Product

    from loopty.ir.term import Difference

    if isinstance(b, int | float | np.integer | np.floating):
        return Difference((a, -b))
    return Difference((a, Product((-1, b))))


def _make_mul(a: Any, b: Any) -> Any:
    from lanky.terms import Product

    return Product((a, b))


def _make_neg(a: Any) -> Any:
    from lanky.terms import Product

    if isinstance(a, int | float | np.integer | np.floating):
        return -a
    return Product((-1, a))


def _make_call(fn_name: str, *args: Any) -> Any:
    from lanky.terms import Call, Var

    return Call(Var(fn_name), tuple(args))


def _make_abs(x: Any) -> Any:
    from lanky.terms import Abs

    return Abs(x)


def _make_where(cond: Any, then_expr: Any, else_expr: Any) -> Any:
    from loopty.math import where

    return where(cond, then_expr, else_expr)


def _rebuild_children(node: Any, map_fn: Callable[[Any], Any]) -> Any:
    """Recursively rebuild a Loopty/pymbolic/lanky expression node."""
    import pymbolic.primitives as prim
    from lanky.terms import Abs, Add, Call, Comparison, Product, Quotient

    from loopty.ir.term import Difference, ExplicitProduct, FiberSelector, Reduction

    if node is None or isinstance(
        node, bool | int | float | complex | str | np.generic
    ):
        return node
    if isinstance(node, tuple):
        return tuple(map_fn(x) for x in node)
    if isinstance(node, prim.Variable):
        return node
    if isinstance(node, prim.Subscript):
        return prim.Subscript(map_fn(node.aggregate), map_fn(node.index))
    if isinstance(node, Difference):
        return Difference(tuple(map_fn(c) for c in node.children))
    if isinstance(node, ExplicitProduct):
        return ExplicitProduct(tuple(map_fn(c) for c in node.children))
    if isinstance(node, Add):
        return Add(tuple(map_fn(c) for c in node.children))
    if isinstance(node, Product):
        return Product(tuple(map_fn(c) for c in node.children))
    if isinstance(
        node,
        prim.Sum
        | prim.Product
        | prim.LogicalAnd
        | prim.LogicalOr
        | prim.BitwiseAnd
        | prim.BitwiseOr
        | prim.BitwiseXor,
    ):
        return type(node)(tuple(map_fn(c) for c in node.children))
    if isinstance(node, Quotient):
        return Quotient(map_fn(node.numerator), map_fn(node.denominator))
    if isinstance(node, prim.Quotient | prim.FloorDiv | prim.Remainder):
        return type(node)(map_fn(node.numerator), map_fn(node.denominator))
    if isinstance(node, prim.Power):
        return prim.Power(map_fn(node.base), map_fn(node.exponent))
    if isinstance(node, prim.LeftShift | prim.RightShift):
        return type(node)(map_fn(node.shiftee), map_fn(node.shift))
    if isinstance(node, Comparison):
        return Comparison(map_fn(node.left), node.operator, map_fn(node.right))
    if isinstance(node, prim.Comparison):
        return prim.Comparison(map_fn(node.left), node.operator, map_fn(node.right))
    if isinstance(node, FiberSelector):
        return FiberSelector(
            map_fn(node.condition), map_fn(node.then), map_fn(node.else_)
        )
    if isinstance(node, prim.If):
        return type(node)(map_fn(node.condition), map_fn(node.then), map_fn(node.else_))
    if isinstance(node, Abs):
        return Abs(map_fn(node.operand))
    if isinstance(node, Call):
        return Call(node.function, tuple(map_fn(p) for p in node.parameters))
    if isinstance(node, prim.Call):
        return prim.Call(node.function, tuple(map_fn(p) for p in node.parameters))
    if isinstance(node, prim.LogicalNot | prim.BitwiseNot):
        return type(node)(map_fn(node.child))
    if isinstance(node, Reduction):
        return dataclasses.replace(node, body=map_fn(node.body))
    if hasattr(node, "operand"):
        return type(node)(map_fn(node.operand))
    if hasattr(node, "child"):
        return type(node)(map_fn(node.child))
    return node


def _walk_bottom_up(expr: Any, transform: Callable[[Any], Any]) -> Any:
    """Apply ``transform`` bottom-up to every sub-expression of ``expr``."""

    def _visit(node: Any) -> Any:
        rebuilt = _rebuild_children(node, _visit)
        return transform(rebuilt)

    return _visit(expr)


def _is_call(node: Any, *names: str) -> bool:
    import pymbolic.primitives as prim

    if not isinstance(node, prim.Call):
        return False
    fn_name = getattr(node.function, "name", None)
    return fn_name in names


def _is_const_number(node: Any, value: float, *, tol: float = 0.0) -> bool:
    if isinstance(node, bool):
        return False
    if isinstance(node, int | float | np.integer | np.floating):
        return abs(float(node) - value) <= tol
    return False


def _extract_negated(node: Any) -> Any | None:
    """If ``node`` represents ``-u`` (``-1 * u`` or negative const), return ``u``."""
    import pymbolic.primitives as prim

    if isinstance(node, int | float | np.integer | np.floating) and not isinstance(
        node, bool
    ):
        if float(node) < 0:
            return -node
        return None
    if isinstance(node, prim.Product) and node.children:
        first = node.children[0]
        if _is_const_number(first, -1.0):
            rest = node.children[1:]
            if len(rest) == 1:
                return rest[0]
            return type(node)(rest)
        if (
            isinstance(first, int | float | np.integer | np.floating)
            and not isinstance(first, bool)
            and float(first) < 0
        ):
            return type(node)((-first, *node.children[1:]))
    return None


def _split_signed_sum_terms(node: Any) -> list[tuple[int, Any]]:
    """Split an ``Add``/``Sum``/``Difference`` into ``[(+1|-1, term), ...]``."""
    import pymbolic.primitives as prim

    from loopty.ir.term import subtracted

    if not isinstance(node, prim.Sum):
        return [(1, node)]
    terms: list[tuple[int, Any]] = []
    for pos, child in enumerate(node.children):
        neg = _extract_negated(child)
        if subtracted(node, pos):
            if neg is not None:
                terms.append((-1, neg))
            else:
                terms.append((-1, child))
        elif neg is not None:
            terms.append((-1, neg))
        else:
            terms.append((1, child))
    return terms


def _struct_eq(a: Any, b: Any) -> bool:
    from lanky.terms import structurally_equal

    try:
        return bool(structurally_equal(a, b))
    except Exception:  # noqa: BLE001
        return a == b


def _split_product_factors(node: Any) -> list[Any]:
    """Flatten a product node into its multiplicative factors."""
    import pymbolic.primitives as prim

    if isinstance(node, prim.Product):
        out: list[Any] = []
        for child in node.children:
            out.extend(_split_product_factors(child))
        return out
    return [node]


def _is_square_of(node: Any) -> Any | None:
    """Return ``u`` if ``node`` is ``u * u`` or ``u ** 2``."""
    import pymbolic.primitives as prim

    if isinstance(node, prim.Power) and _is_const_number(node.exponent, 2.0):
        return node.base
    if _is_call(node, "pow", "ipow") and len(node.parameters) == 2:
        if _is_const_number(node.parameters[1], 2.0):
            return node.parameters[0]
    if isinstance(node, prim.Product) and len(node.children) == 2:
        a, b = node.children
        if _struct_eq(a, b):
            return a
    return None


def _cells_fact(name: str, old: Any, new: Any, said: Mapping[str, Any]) -> Any:
    """What isl decided of a derived term: where it reads and stores, and when."""
    from lanky.ledger import Fact, Status

    from loopty.schedule.rewrites import evidence_of

    evidence = evidence_of(new)
    # what the kernel requires of its sizes: each call checks it before it runs
    sizes = [
        str(fact.provenance["condition"])
        for fact in evidence.facts
        if fact.kind == "assumption" and "condition" in fact.provenance
    ]
    left = len(evidence.facts) - evidence.proved - len(sizes)
    where = f" where {' and '.join(sizes)}, which each call checks" if sizes else ""
    return Fact(
        id=f"derive-cells:{name}:{new.name}",
        kind="derive-cells",
        statement=(
            f"{new.name} reads and stores inside its arrays"
            if old is None
            else f"{new.name} stores into the cells {old.name} stores into, and each "
            "read sees the store it saw before"
        )
        + where,
        status=Status.ASSUMED if left else Status.DECIDED,
        decided_by=None if left else "isl",
        provenance={
            "oracle": "isl",
            **({"reason": f"isl left {left} of the checks undecided"} if left else {}),
            "verified_obligations": evidence.proved,
        },
        **said,
    )


#: Why the numbers of a kernel over a changed matrix are assumed.
_ENTRIES_ONLY = "the entries were compared, and the kernel itself was not run"


def _values_fact(
    name: str,
    old: Any,
    new: Any,
    statement: str,
    prov: Mapping[str, Any],
    said: Mapping[str, Any],
    *,
    adjust: Callable[[dict[str, Any]], None] | None = None,
    slack: float = 0.0,
    not_compared: str = "",
) -> Any:
    """What is known of the numbers a derived term computes: a comparison, or less."""
    from lanky.ledger import Fact, Status

    from loopty.verify.same_values import Comparison, compare

    seen = Comparison(reason=not_compared or "there is no kernel to compare with")
    if old is not None and not not_compared:
        seen = compare(old, new, adjust=adjust, slack=slack)
    by = "random numbers"
    if seen.agree:
        words = (
            f"compared with {old.name} on {seen.runs} drawn inputs, largest "
            f"difference {seen.worst:.1e}, and not proved"
        )
    elif seen.runs:
        words = (
            f"{old.name} gives other numbers on drawn inputs, by up to "
            f"{seen.worst:.1e}; that {name} is what is wanted here is assumed"
        )
    else:
        words = f"assumed, and not compared: {seen.reason}"
    return Fact(
        id=f"derive:{name}:{new.name}",
        kind="derive-transform",
        statement=f"{statement}: {words}",
        status=Status.TESTED if seen.agree else Status.ASSUMED,
        decided_by=by if seen.agree else None,
        provenance={
            **prov,
            "oracle": by,
            ("detail" if seen.agree else "reason"): words,
            "compared_inputs": seen.runs,
            "max_difference": seen.worst,
        },
        **said,
    )


#: What every bound here asks of the build. An exact output is compiled so.
_AS_WRITTEN = (
    "the compiler keeps each operation as written (a Real output allows it to fuse a "
    "product and a sum)"
)


def _rounding_bound(
    name: str, new: Any, bound: str, source: str, asks: Sequence[str]
) -> Any:
    """The rounding bound of a step, which is assumed, with the conditions it asks.

    ``asks`` are the conditions that depend on the numbers or on the build. A condition
    on the kernel itself that does not hold is no condition: the step has no bound then.
    """
    from lanky.ledger import Fact, Status

    return Fact(
        id=f"rounding-bound:{name}:{new.name}",
        kind="rounding-bound",
        statement=f"{bound}, if {'; '.join(asks)}: assumed, {source}",
        term=None,
        status=Status.ASSUMED,
        provenance={
            "bound": bound,
            "source": source,
            "asks": list(asks),
            "reason": "nothing here checks what the bound asks",
        },
        where=new.where or "<derive>",
        owner=new.name,
    )


def _terms_of(red: Any, n_est: int) -> tuple[int, tuple[str, ...]]:
    """How many terms a bound of the sum ``red`` counts, and what that asks.

    A sum of a fixed length says it itself. ``n_est`` stands for the others.
    """
    extents = [_domain_iname_extent(red.domain, iname) for iname in red.inames]
    if all(isinstance(ext, int | np.integer) for ext in extents):
        return max(1, math.prod(int(ext) for ext in extents)), ()
    if n_est < 1:
        raise DerivationError(f"n_est must be at least 1, got {n_est}")
    return n_est, (f"the sum has at most n_est = {n_est} terms",)


def _verify_and_wrap(
    new_term: Any,
    origin: Any,
    *,
    name: str,
    tier: Literal["exact", "accuracy_rescue", "bounded_approx"],
    max_error_bound: float | None,
    higham_report: Mapping[str, Any],
    statement: str,
    claims: Sequence[Any] = (),
    adjust: Callable[[dict[str, Any]], None] | None = None,
    slack: float = 0.0,
    not_compared: str = "",
    reference: Any = None,
    provenance: Mapping[str, Any] | None = None,
    domain: tuple[float, float] | None = None,
    notes: str = "",
    same_loops: bool = True,
    formula: str = "",
    lanky_known_refs: Sequence[str] = (),
) -> DerivedResult:
    """Verify ``new_term`` with ``IslOracle`` (0 REFUTED) and wrap result.

    With ``same_loops`` each statement stores what one of ``origin`` stored, at
    the same loops, and is checked against it. Another algorithm for the result,
    with loops of its own, is only checked itself.

    Nothing here decides ``statement``, an identity or an error bound that loopty
    writes down: ``new_term`` is compared with ``origin`` on drawn inputs, and the fact
    is tested, or assumed where they differ or there is no ``origin``. ``adjust`` and
    ``slack`` go to :func:`~loopty.verify.same_values.compare`, and ``not_compared``
    says why the two kernels are not to be compared. ``reference`` is a term to compare
    with in place of ``origin``'s, one that says where the step holds: where it gives
    NaN nothing is compared. What isl decided is a fact of its own, and says nothing of
    the numbers.
    ``claims`` are facts of their own, such as an error bound.

    A step that puts its algorithm in the place of a body it does not read gives the
    ``formula`` the body has to compute. It is refused where the numbers differ.
    """
    from loopty.schedule.helpers import IllegalCast
    from loopty.schedule.rewrites import (
        derived,
        evidence_of,
        kernel_of,
        replaced,
        rewritten,
    )

    try:
        if same_loops:
            old = origin.term
            law = f"the algebra of {name}"
            rewritten(old, new_term, replaced(old, new_term, name, law))
        else:
            derived(new_term, statement if origin is None else origin, by=name)
    except IllegalCast as exc:
        raise DerivationError(str(exc)) from exc

    known_refs, known_fact_ids = (
        _resolve_lanky_known_refs(*lanky_known_refs)
        if lanky_known_refs
        else ((), {})
    )
    prov = {
        "transform": name,
        "tier": tier,
        "verified_isl_obligations": evidence_of(new_term).proved,
        **(dict(provenance) if provenance else {}),
    }
    if known_refs:
        prov.setdefault("lanky_known_refs", known_refs)
        if known_fact_ids:
            prov.setdefault("lanky_known_fact_ids", known_fact_ids)
    report_dict = dict(higham_report)
    if known_refs:
        report_dict.setdefault("lanky_known_refs", known_refs)
        if known_fact_ids:
            report_dict.setdefault("lanky_known_fact_ids", known_fact_ids)
    said = {
        "term": None,
        "where": new_term.where or "<derive>",
        "owner": new_term.name,
    }
    old = getattr(origin, "term", None)
    numbers = _values_fact(
        name,
        old if reference is None else reference,
        new_term,
        statement,
        prov,
        said,
        adjust=adjust,
        slack=slack,
        not_compared=not_compared,
    )
    if formula and numbers.provenance["compared_inputs"] and not numbers.decided_by:
        raise DerivationError(
            f"{name} would change what {old.name} computes: on drawn inputs the "
            f"numbers differ by up to {numbers.provenance['max_difference']:.1e}. The "
            f"body has to compute {formula}"
        )
    facts = (
        *claims,
        _cells_fact(name, old if same_loops else None, new_term, said),
        numbers,
    )
    evidence = TransformEvidence(
        name=name,
        tier=tier,
        max_error_bound=max_error_bound,
        higham_report=report_dict,
        ledger_facts=facts,
        domain=domain,
        notes=notes,
        lanky_known_refs=known_refs,
    )
    dk = kernel_of(DerivedKernel, new_term, origin=origin, evidence=evidence)
    return DerivedResult(dk, evidence)


def _rebuild_term(
    term: Any,
    *,
    name: str,
    stmts: Sequence[Any],
    extra_temporaries: Sequence[tuple[str, Any]] = (),
    extra_binders: Sequence[Any] = (),
    extra_sizes: Sequence[str] = (),
    params: Sequence[tuple[str, Any]] | None = None,
    tables: Sequence[tuple[str, Any]] | None = None,
) -> Any:
    """Construct a clean derived :class:`~loopty.ir.term.Term` preserving metadata."""
    from loopty.ir.term import Term, placed

    all_sizes = tuple(dict.fromkeys((*term.sizes, *extra_sizes)))
    all_temps = (*term.temporaries, *extra_temporaries)
    all_binders = (*term.binders, *extra_binders)
    return Term(
        name=name,
        params=tuple(params) if params is not None else term.params,
        sizes=all_sizes,
        stmts=placed(stmts, term.stmts),
        post=None,
        reflected=term.reflected,
        temporaries=all_temps,
        # the new ones are the kernel's own arrays, as those of its body are
        scratch=(*term.scratch, *(made for made, _ in extra_temporaries)),
        scoped_temporaries=term.scoped_temporaries,
        offsets=term.offsets,
        where=term.where,
        temporaries_like=term.temporaries_like,
        tables=tuple(tables) if tables is not None else term.tables,
        binders=all_binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )


def _find_reduction_in_expr(expr: Any, op: str = "sum") -> Any | None:
    """Return the first ``Reduction(op=op)`` node inside ``expr``, or ``None``."""
    from loopty.ir.term import Reduction

    if isinstance(expr, Reduction) and expr.op == op:
        return expr
    return None


def _replace_term_reduction(
    term: Any,
    stmt_idx: int,
    new_stmts_for_stmt: Sequence[Any],
) -> list[Any]:
    """Replace ``term.stmts[stmt_idx]`` with ``new_stmts_for_stmt``."""
    result: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == stmt_idx:
            result.extend(new_stmts_for_stmt)
        else:
            result.append(st)
    # Assign monotonic top-level order prefixes preserving relative order
    renumbered: list[Any] = []
    for pos, st in enumerate(result):
        renumbered.append(dataclasses.replace(st, order=(pos,)))
    return renumbered


def _higham_gamma(n: int, u: float) -> float:
    nu = n * u
    return math.inf if nu >= 1.0 else nu / (1.0 - nu)


# ---------------------------------------------------------------------------
# 1. Error-Free Transformation (EFT) Building Blocks
# ---------------------------------------------------------------------------


def two_sum(a: Any, b: Any) -> tuple[Any, Any]:
    """Knuth's 6-flop Error-Free Transformation ``a + b = s + e`` (unconditional).

    Works both natively on Python/NumPy floating-point values and symbolically
    inside ``@kernel`` bodies or Loopty Term IR expressions.
    """
    if _is_symbolic(a) or _is_symbolic(b):
        s = _make_add(a, b)
        v = _make_sub_expr(s, a)
        e = _make_add(_make_sub_expr(a, _make_sub_expr(s, v)), _make_sub_expr(b, v))
        return s, e
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def fast_two_sum(
    a: Any,
    b: Any,
    *,
    check_precondition: bool = True,
) -> tuple[Any, Any]:
    """Dekker's 3-flop Error-Free Transformation ``a + b = s + e`` for ``|a| >= |b|``.

    When called on concrete scalars with ``check_precondition=True``, verifies
    the precondition ``|a| >= |b|`` (raising :class:`DerivationError` if
    violated). When called symbolically, emits the exact 3-flop expression pair.
    """
    if _is_symbolic(a) or _is_symbolic(b):
        s = _make_add(a, b)
        e = _make_sub_expr(b, _make_sub_expr(s, a))
        return s, e
    if check_precondition and abs(float(a)) < abs(float(b)):
        raise DerivationError(
            f"fast_two_sum precondition |a| >= |b| violated: |{a}| < |{b}|; "
            "sort operands or use two_sum(a, b)"
        )
    s = a + b
    e = b - (s - a)
    return s, e


def two_prod(a: Any, b: Any) -> tuple[Any, Any]:
    """FMA-based 2-flop Error-Free Transformation ``a * b = p + e``.

    Uses hardware IEEE-754 ``fma(a, b, -p)`` so ``p + e == a * b`` identically
    over the reals (in the absence of overflow/underflow).
    """
    if _is_symbolic(a) or _is_symbolic(b):
        p = _make_mul(a, b)
        e = _make_call("fma", a, b, _make_neg(p))
        return p, e
    p = a * b
    e = fma(a, b, -p)
    return p, e


def dd_add(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    """Double-double addition ``(a_hi, a_lo) + (b_hi, b_lo) -> (hi, lo)``."""
    a_hi, a_lo = a
    b_hi, b_lo = b
    s_hi, s_lo = two_sum(a_hi, b_hi)
    t_hi, t_lo = two_sum(a_lo, b_lo)
    c = (
        _make_add(s_lo, t_hi)
        if (_is_symbolic(s_lo) or _is_symbolic(t_hi))
        else s_lo + t_hi
    )
    v_hi, v_lo = fast_two_sum(s_hi, c, check_precondition=False)
    w = (
        _make_add(t_lo, v_lo)
        if (_is_symbolic(t_lo) or _is_symbolic(v_lo))
        else t_lo + v_lo
    )
    return fast_two_sum(v_hi, w, check_precondition=False)


def dd_mul(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    """Double-double multiplication ``(a_hi, a_lo) * (b_hi, b_lo) -> (hi, lo)``."""
    a_hi, a_lo = a
    b_hi, b_lo = b
    p_hi, p_lo = two_prod(a_hi, b_hi)
    if _is_symbolic(a_hi) or _is_symbolic(b_hi):
        cross = _make_add(_make_mul(a_hi, b_lo), _make_mul(a_lo, b_hi))
        return fast_two_sum(p_hi, _make_add(p_lo, cross), check_precondition=False)
    cross = a_hi * b_lo + a_lo * b_hi
    return fast_two_sum(p_hi, p_lo + cross, check_precondition=False)


# ---------------------------------------------------------------------------
# 2. Compensated Reductions: compensated_sum & compensated_dot
# ---------------------------------------------------------------------------


def compensated_sum(
    kernel: Any,
    target: Any = None,
    *,
    method: Literal["kahan", "neumaier", "klein"] = "neumaier",
    n_est: int = 1024,
) -> DerivedResult:
    """Transform ``reduce_sum`` into Kahan, Neumaier, or Klein compensated summation.

    The result is the same over the reals. With ``u`` the unit roundoff, ``n`` terms,
    ``g = (n-1)*u / (1 - (n-1)*u)`` and ``S = sum(|x|)``, the error is at most

    - ``u * |sum(x)| + g**2 * S`` for ``neumaier`` (Ogita, Rump and Oishi 2005,
      proposition 4.5),
    - about ``2*u * |sum(x)| + g**3 * S`` for ``klein``, worked out by hand,
    - ``(2*u + O(n * u**2)) * S`` for ``kahan`` (Higham 1993, equation 3.11). The source
      gives no constant for the second term, so ``max_error_bound`` is None.

    ``max_error_bound`` is relative to ``S``, and not to the result. It counts the terms
    of a sum of a fixed length, and ``n_est`` terms of another. The bounds ask that the
    compiler keeps each operation as written, and nothing checks that.
    """
    if method not in ("kahan", "neumaier", "klein"):
        raise DerivationError(
            f"method must be 'kahan', 'neumaier', or 'klein'; got {method!r}"
        )

    from lanky.terms import Comparison

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        if _find_reduction_in_expr(stmt.expr, op="sum") is not None:
            match_idx = idx
            break

    if match_idx is None:
        raise DerivationError(
            f"compensated_sum({method!r}): no reduce_sum statement matched "
            f"target={target!r}"
        )

    stmt = term.stmts[match_idx]
    red = stmt.expr
    out_typ = term.array_types[stmt.assignee.array]
    dtype = red.dtype if red.dtype is not None else out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)
    n_terms, asks = _terms_of(red, n_est)
    g = _higham_gamma(n_terms - 1, u)
    derived_bound: float | None

    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    loop_inames = (*stmt.inames, *red.inames)
    loop_dom = red.domain
    base_ord = stmt.order or (match_idx,)

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    extra_temps: list[tuple[str, Any]] = []
    new_stmts: list[Stmt] = []

    s_name, s_ref, s_acc = _alloc(f"_{method}_s")
    extra_temps.append((s_name, temp_arr_type))
    new_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_{method}_init_s"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=s_acc,
            expr=zero,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 0),
        )
    )

    if method == "kahan":
        c_name, c_ref, c_acc = _alloc("_kahan_c")
        y_name, y_ref, y_acc = _alloc("_kahan_y")
        t_name, t_ref, t_acc = _alloc("_kahan_t")
        extra_temps.extend(
            [(c_name, temp_arr_type), (y_name, temp_arr_type), (t_name, temp_arr_type)]
        )
        new_stmts.extend(
            [
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_init_c"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=c_acc,
                    expr=zero,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_y"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=y_acc,
                    expr=_make_sub_expr(red.body, c_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 0),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_t"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=t_acc,
                    expr=_make_add(s_ref, y_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_c"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=c_acc,
                    expr=_make_sub_expr(_make_sub_expr(t_ref, s_ref), y_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_s"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=s_acc,
                    expr=t_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 3),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_kahan_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=s_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3),
                ),
            ]
        )
        derived_bound = None
        bound = "the error is at most (2*u + O(n * u**2)) * sum(|x|)"
        source = "from Higham (1993), The accuracy of floating point summation, (3.11)"
        asks = (*asks, "n * u is at most 1")
    elif method == "neumaier":
        c_name, c_ref, c_acc = _alloc("_neumaier_c")
        t_name, t_ref, t_acc = _alloc("_neumaier_t")
        x_name, x_ref, x_acc = _alloc("_neumaier_x")
        extra_temps.extend(
            [(c_name, temp_arr_type), (t_name, temp_arr_type), (x_name, temp_arr_type)]
        )
        cond = Comparison(_make_abs(s_ref), ">=", _make_abs(x_ref))
        comp_term = _make_where(
            cond,
            _make_add(_make_sub_expr(s_ref, t_ref), x_ref),
            _make_add(_make_sub_expr(x_ref, t_ref), s_ref),
        )
        new_stmts.extend(
            [
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_init_c"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=c_acc,
                    expr=zero,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_x"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=x_acc,
                    expr=red.body,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 0),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_t"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=t_acc,
                    expr=_make_add(s_ref, x_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_c"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=c_acc,
                    expr=_make_add(c_ref, comp_term),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_s"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=s_acc,
                    expr=t_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, 3),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_neumaier_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=_make_add(s_ref, c_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3),
                ),
            ]
        )
        # Neumaier's step has the error of TwoSum, by a comparison and FastTwoSum
        derived_bound = u + g * g
        bound = (
            f"the error is at most u * |sum(x)| + g**2 * sum(|x|), which is within "
            f"{derived_bound:.2e} * sum(|x|)"
        )
        source = (
            "from Ogita, Rump and Oishi (2005), Accurate sum and dot product, "
            "proposition 4.5"
        )
    else:  # klein (2nd-order Kahan-Babuska-Klein)
        cs_name, cs_ref, cs_acc = _alloc("_klein_cs")
        ccs_name, ccs_ref, ccs_acc = _alloc("_klein_ccs")
        x_name, x_ref, x_acc = _alloc("_klein_x")
        t_name, t_ref, t_acc = _alloc("_klein_t")
        c_name, c_ref, c_acc = _alloc("_klein_c")
        t2_name, t2_ref, t2_acc = _alloc("_klein_t2")
        cc_name, cc_ref, cc_acc = _alloc("_klein_cc")
        extra_temps.extend(
            [
                (cs_name, temp_arr_type),
                (ccs_name, temp_arr_type),
                (x_name, temp_arr_type),
                (t_name, temp_arr_type),
                (c_name, temp_arr_type),
                (t2_name, temp_arr_type),
                (cc_name, temp_arr_type),
            ]
        )
        cond1 = Comparison(_make_abs(s_ref), ">=", _make_abs(x_ref))
        c_expr = _make_where(
            cond1,
            _make_add(_make_sub_expr(s_ref, t_ref), x_ref),
            _make_add(_make_sub_expr(x_ref, t_ref), s_ref),
        )
        cond2 = Comparison(_make_abs(cs_ref), ">=", _make_abs(c_ref))
        cc_expr = _make_where(
            cond2,
            _make_add(_make_sub_expr(cs_ref, t2_ref), c_ref),
            _make_add(_make_sub_expr(c_ref, t2_ref), cs_ref),
        )
        new_stmts.extend(
            [
                Stmt(
                    id=_sid(f"{stmt.id}_klein_init_cs"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=cs_acc,
                    expr=zero,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_init_ccs"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=ccs_acc,
                    expr=zero,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_x"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=x_acc,
                    expr=red.body,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 0),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_t"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=t_acc,
                    expr=_make_add(s_ref, x_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_c"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=c_acc,
                    expr=c_expr,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_s"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=s_acc,
                    expr=t_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 3),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_t2"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=t2_acc,
                    expr=_make_add(cs_ref, c_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 4),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_cc"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=cc_acc,
                    expr=cc_expr,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 5),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_cs"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=cs_acc,
                    expr=t2_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 6),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_ccs"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=ccs_acc,
                    expr=_make_add(ccs_ref, cc_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3, 7),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_klein_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=_make_add(_make_add(s_ref, cs_ref), ccs_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 4),
                ),
            ]
        )
        # Two exact passes leave s + cs + (the errors of the second pass), and those
        # add up to at most g**2 * S. Their plain sum is off by g**3 * S, and the two
        # additions of the output by (2u + u**2) |s + cs| and u g**2 S.
        derived_bound = (
            2.0 * u + u * u + g * g * (3.0 * u + u * u) + (1.0 + u) * g**3
        )
        bound = f"the error is at most {derived_bound:.2e} * sum(|x|)"
        source = "worked out by hand, and not the bound of Klein (2006)"

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(new_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_{method}_sum",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    naive_bound = _higham_gamma(n_terms, u)
    higham = {
        "method": method,
        "dtype": dtype_label,
        "unit_roundoff": u,
        "n_est": n_terms,
        "bound_per": "sum(|x|)",
        "naive_error_bound": naive_bound,
        "derived_error_bound": derived_bound,
        "improvement_factor": naive_bound / derived_bound if derived_bound else None,
        "exact_over_reals": True,
        "target_stmt": stmt.id,
        "target_array": stmt.assignee.array,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"compensated_sum({method})",
        tier="accuracy_rescue",
        max_error_bound=derived_bound,
        higham_report=higham,
        statement=(
            f"compensated_sum({method}) replaces reduce_sum in {stmt.id} "
            f"({stmt.assignee.array}) with {method} compensation, the same sum over R"
        ),
        claims=(
            _rounding_bound(
                f"compensated_sum({method})",
                new_term,
                bound,
                source,
                (*asks, "nothing overflows", _AS_WRITTEN),
            ),
        ),
        provenance={"method": method, "target_stmt": stmt.id},
    )


def _split_dot_factors(expr: Any) -> tuple[Any, Any] | None:
    """Split a product expression ``a * b`` into two factors ``(a, b)``."""
    import pymbolic.primitives as prim
    from lanky.terms import Product

    if isinstance(expr, prim.Product) and len(expr.children) >= 2:
        if len(expr.children) == 2:
            return expr.children[0], expr.children[1]
        return expr.children[0], Product(expr.children[1:])
    return None


def compensated_dot(
    kernel: Any,
    target: Any = None,
    *,
    n_est: int = 1024,
) -> DerivedResult:
    """Ogita-Rump-Oishi ``Dot2`` compensated dot product using ``TwoProd`` + ``TwoSum``.

    The error is at most ``u |x^T y| + gamma_n^2 (|x|^T |y|)`` for ``n`` terms (Ogita,
    Rump and Oishi 2005, proposition 5.5), as if the sum ran in twice the precision and
    was rounded once. The bound asks that nothing over- or underflows and that the
    compiler keeps each operation as written, and nothing checks that.
    ``max_error_bound`` is relative to ``|x|^T |y|``. It counts the terms of a sum of a
    fixed length, and ``n_est`` terms of another.
    """
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    factors: tuple[Any, Any] | None = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        red = _find_reduction_in_expr(stmt.expr, op="sum")
        if red is not None:
            pair = _split_dot_factors(red.body)
            if pair is not None:
                match_idx = idx
                factors = pair
                break

    if match_idx is None or factors is None:
        raise DerivationError(
            f"compensated_dot: no dot-product reduce_sum(a * b) matched "
            f"target={target!r}"
        )

    stmt = term.stmts[match_idx]
    red = stmt.expr
    a_expr, b_expr = factors
    out_typ = term.array_types[stmt.assignee.array]
    dtype = red.dtype if red.dtype is not None else out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)
    n_terms, asks = _terms_of(red, n_est)

    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    loop_inames = (*stmt.inames, *red.inames)
    loop_dom = red.domain
    base_ord = stmt.order or (match_idx,)

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    # State: p (running sum), s (running error compensation)
    # Loop temps: a, b, h, r (TwoProd), pnew, v, q (TwoSum)
    p_nm, p_ref, p_acc = _alloc("_dot2_p")
    s_nm, s_ref, s_acc = _alloc("_dot2_s")
    a_nm, a_ref, a_acc = _alloc("_dot2_a")
    b_nm, b_ref, b_acc = _alloc("_dot2_b")
    h_nm, h_ref, h_acc = _alloc("_dot2_h")
    r_nm, r_ref, r_acc = _alloc("_dot2_r")
    pn_nm, pn_ref, pn_acc = _alloc("_dot2_pnew")
    v_nm, v_ref, v_acc = _alloc("_dot2_v")
    q_nm, q_ref, q_acc = _alloc("_dot2_q")

    extra_temps = [
        (nm, temp_arr_type)
        for nm in (p_nm, s_nm, a_nm, b_nm, h_nm, r_nm, pn_nm, v_nm, q_nm)
    ]
    new_stmts = [
        Stmt(
            id=_sid(f"{stmt.id}_dot2_init_p"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=p_acc,
            expr=zero,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_init_s"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=s_acc,
            expr=zero,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 1),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_a"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=a_acc,
            expr=a_expr,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 0),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_b"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=b_acc,
            expr=b_expr,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 1),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_h"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=h_acc,
            expr=_make_mul(a_ref, b_ref),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 2),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_r"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=r_acc,
            expr=_make_call("fma", a_ref, b_ref, _make_neg(h_ref)),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 3),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_pnew"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=pn_acc,
            expr=_make_add(p_ref, h_ref),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 4),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_v"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=v_acc,
            expr=_make_sub_expr(pn_ref, p_ref),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 5),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_q"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=q_acc,
            expr=_make_add(
                _make_sub_expr(p_ref, _make_sub_expr(pn_ref, v_ref)),
                _make_sub_expr(h_ref, v_ref),
            ),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 6),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_s"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=s_acc,
            expr=_make_add(s_ref, _make_add(q_ref, r_ref)),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 7),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_p"),
            inames=loop_inames,
            domain=loop_dom,
            assignee=p_acc,
            expr=pn_ref,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 2, 8),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_dot2_out"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=stmt.assignee,
            expr=_make_add(p_ref, s_ref),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 3),
        ),
    ]

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(new_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_dot2",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    gamma_n = _higham_gamma(n_terms, u)
    dot2_cond_coeff = gamma_n * gamma_n
    derived_bound = u + dot2_cond_coeff
    higham = {
        "algorithm": "Ogita-Rump-Oishi Dot2",
        "dtype": dtype_label,
        "unit_roundoff": u,
        "n_est": n_terms,
        "bound_per": "sum(|x * y|)",
        "naive_error_bound": gamma_n,
        "derived_error_bound": derived_bound,
        "condition_number_coeff_naive": gamma_n,
        "condition_number_coeff_dot2": dot2_cond_coeff,
        "effective_precision_bits": 106 if dtype_label == "fp64" else 48,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="compensated_dot",
        tier="accuracy_rescue",
        max_error_bound=derived_bound,
        higham_report=higham,
        statement=(
            f"compensated_dot applies Ogita-Rump-Oishi Dot2 to {stmt.id} "
            f"({stmt.assignee.array}), the same sum over R"
        ),
        claims=(
            _rounding_bound(
                "compensated_dot",
                new_term,
                f"the error is at most u * |sum(x*y)| + {dot2_cond_coeff:.2e} * "
                "sum(|x*y|)",
                "from Ogita, Rump and Oishi (2005), Accurate sum and dot product, "
                "proposition 5.5",
                (*asks, "nothing over- or underflows", _AS_WRITTEN),
            ),
        ),
        provenance={"algorithm": "Dot2", "target_stmt": stmt.id},
    )


# ---------------------------------------------------------------------------
# 3. Catastrophic Cancellation Rescues
# ---------------------------------------------------------------------------


def _match_diff_of_products(node: Any) -> tuple[Any, Any, Any, Any] | None:
    """Match ``a * b - c * d`` and return ``(a, b, c, d)``, or ``None``."""
    import pymbolic.primitives as prim

    if not isinstance(node, prim.Sum):
        return None
    signed = _split_signed_sum_terms(node)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 == 1 and s1 == -1:
        pos_term, neg_term = t0, t1
    elif s0 == -1 and s1 == 1:
        pos_term, neg_term = t1, t0
    else:
        return None
    ab = _split_dot_factors(pos_term)
    cd = _split_dot_factors(neg_term)
    if ab is None or cd is None:
        return None
    return ab[0], ab[1], cd[0], cd[1]


def kahan_diff_of_products(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite ``a * b - c * d`` into Kahan's FMA algorithm.

    Materializes ``cd = c * d`` into a temporary so the exact same rounded
    product feeds both FMA instructions:
    ``fma(a, b, -cd) + fma(-c, d, cd)``.

    The error is at most 1.5 ulp and at most ``2*u`` of the exact value (Jeannerod,
    Louvet and Muller 2013), where nothing over- or underflows. That holds for each
    ``a * b - c * d`` with the numbers that go into it, and not for what stands around.
    """
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    extra_temps: list[tuple[str, Any]] = []
    new_stmts: list[Stmt] = []
    rewrites = 0

    for stmt in term.stmts:
        if not _matches_target(stmt, target_name):
            new_stmts.append(stmt)
            continue

        out_typ = term.array_types[stmt.assignee.array]
        dtype = out_typ.dtype
        pre_stmts: list[Stmt] = []
        base_ord = stmt.order or (len(new_stmts),)

        def _rewrite(node: Any) -> Any:
            nonlocal rewrites
            matched = _match_diff_of_products(node)
            if matched is None:
                return node
            a, b, c, d = matched
            rewrites += 1
            temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
            cd_name = _fresh_name(used, "_kahan_cd")
            used.add(cd_name)
            extra_temps.append((cd_name, temp_arr_type))
            cd_ref = _make_sub(cd_name, temp_sub)
            sid = _fresh_name(used, f"{stmt.id}_kahan_cd")
            used.add(sid)
            pre_stmts.append(
                Stmt(
                    id=sid,
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=Access(cd_name, temp_indices),
                    expr=_make_mul(c, d),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 0, len(pre_stmts)),
                )
            )
            return _make_add(
                _make_call("fma", a, b, _make_neg(cd_ref)),
                _make_call("fma", _make_neg(c), d, cd_ref),
            )

        new_expr = _walk_bottom_up(stmt.expr, _rewrite)
        if pre_stmts:
            new_stmts.extend(pre_stmts)
            new_stmts.append(
                dataclasses.replace(stmt, expr=new_expr, order=(*base_ord, 1))
            )
        else:
            new_stmts.append(stmt)

    if rewrites == 0:
        raise DerivationError(
            f"kahan_diff_of_products: no `a * b - c * d` pattern matched "
            f"target={target!r}"
        )

    first_out = term.array_types[term.stmts[-1].assignee.array]
    u, dtype_label, _ = _dtype_info(first_out.dtype)
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_kahan_dop",
        stmts=new_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": "Kahan difference of products (Jeannerod-Louvet-Muller 2013)",
        "dtype": dtype_label,
        "unit_roundoff": u,
        "max_ulp_bound": 1.5,
        "derived_error_bound": 2.0 * u,
        "naive_error_bound": "unbounded relative error under catastrophic cancellation",
        "rewrites_applied": rewrites,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="kahan_diff_of_products",
        tier="accuracy_rescue",
        max_error_bound=2.0 * u,
        higham_report=higham,
        statement=(
            f"kahan_diff_of_products rewrote {rewrites} `a*b - c*d` site(s) into "
            "fma(a, b, -cd) + fma(-c, d, cd), the same over R"
        ),
        claims=(
            _rounding_bound(
                "kahan_diff_of_products",
                new_term,
                "the error of each a*b - c*d is at most 1.5 ulp and at most "
                f"{2.0 * u:.2e} of its exact value",
                "from Jeannerod, Louvet and Muller (2013), Further analysis of Kahan's "
                "algorithm for the accurate computation of 2 x 2 determinants, as "
                "quoted in arXiv:2611.30415, (3)",
                (
                    "a, b, c and d are numbers of the type of the result",
                    "nothing over- or underflows",
                    _AS_WRITTEN,
                ),
            ),
        ),
        provenance={"rewrites": rewrites, "max_ulp": 1.5},
    )


_CANCELLATION_RULES = frozenset(
    {
        "expm1",
        "log1p",
        "hypot",
        "half_angle",
        "rationalize",
        "log_add_exp",
        "softplus",
        "citardauq",
    }
)


def _match_expm1(node: Any) -> Any | None:
    """Match ``exp(x) - 1`` -> ``expm1(x)`` or ``1 - exp(x)`` -> ``-expm1(x)``."""
    import pymbolic.primitives as prim

    if not isinstance(node, prim.Sum):
        return None
    signed = _split_signed_sum_terms(node)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 == 1 and _is_call(t0, "exp") and s1 == -1 and _is_const_number(t1, 1.0):
        return _make_call("expm1", t0.parameters[0])
    if s1 == 1 and _is_call(t1, "exp") and s0 == -1 and _is_const_number(t0, 1.0):
        return _make_call("expm1", t1.parameters[0])
    if s0 == 1 and _is_const_number(t0, 1.0) and s1 == -1 and _is_call(t1, "exp"):
        return _make_neg(_make_call("expm1", t1.parameters[0]))
    if s1 == 1 and _is_const_number(t1, 1.0) and s0 == -1 and _is_call(t0, "exp"):
        return _make_neg(_make_call("expm1", t0.parameters[0]))
    return None


def _match_log_add_exp(node: Any) -> Any | None:
    """Match ``log(exp(a) + exp(b))`` -> ``fmax(a, b) + log1p(exp(-abs(a - b)))``."""
    import pymbolic.primitives as prim

    if not _is_call(node, "log") or len(node.parameters) != 1:
        return None
    arg = node.parameters[0]
    if not isinstance(arg, prim.Sum):
        return None
    signed = _split_signed_sum_terms(arg)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 == 1 and s1 == 1 and _is_call(t0, "exp") and _is_call(t1, "exp"):
        a, b = t0.parameters[0], t1.parameters[0]
        return _make_add(
            _make_call("fmax", a, b),
            _make_call(
                "log1p", _make_call("exp", _make_neg(_make_abs(_make_sub_expr(a, b))))
            ),
        )
    return None


def _match_softplus(node: Any) -> Any | None:
    """Match ``log(1 + exp(x))`` -> ``fmax(x, 0.0) + log1p(exp(-abs(x)))``."""
    import pymbolic.primitives as prim

    if not _is_call(node, "log") or len(node.parameters) != 1:
        return None
    arg = node.parameters[0]
    if not isinstance(arg, prim.Sum):
        return None
    signed = _split_signed_sum_terms(arg)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    x_expr: Any | None = None
    if s0 == 1 and _is_const_number(t0, 1.0) and s1 == 1 and _is_call(t1, "exp"):
        x_expr = t1.parameters[0]
    elif s1 == 1 and _is_const_number(t1, 1.0) and s0 == 1 and _is_call(t0, "exp"):
        x_expr = t0.parameters[0]
    if x_expr is None:
        return None
    return _make_add(
        _make_call("fmax", x_expr, 0.0),
        _make_call("log1p", _make_call("exp", _make_neg(_make_abs(x_expr)))),
    )


def _match_log1p(node: Any) -> Any | None:
    """Match ``log(1 + x)`` -> ``log1p(x)`` and ``log(1 - x)`` -> ``log1p(-x)``."""
    import pymbolic.primitives as prim

    if not _is_call(node, "log") or len(node.parameters) != 1:
        return None
    arg = node.parameters[0]
    if not isinstance(arg, prim.Sum):
        return None
    signed = _split_signed_sum_terms(arg)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 == 1 and _is_const_number(t0, 1.0):
        return _make_call("log1p", t1 if s1 == 1 else _make_neg(t1))
    if s1 == 1 and _is_const_number(t1, 1.0):
        return _make_call("log1p", t0 if s0 == 1 else _make_neg(t0))
    return None


def _match_hypot(node: Any) -> Any | None:
    """Match ``sqrt(x*x + y*y)`` -> ``hypot(x, y)``."""
    import pymbolic.primitives as prim

    if not _is_call(node, "sqrt") or len(node.parameters) != 1:
        return None
    arg = node.parameters[0]
    if not isinstance(arg, prim.Sum):
        return None
    signed = _split_signed_sum_terms(arg)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    if s0 != 1 or s1 != 1:
        return None
    x = _is_square_of(t0)
    y = _is_square_of(t1)
    if x is not None and y is not None:
        return _make_call("hypot", x, y)
    return None


def _match_half_angle(node: Any) -> Any | None:
    """Match ``1 - cos(x)`` -> ``2.0 * sin(0.5 * x) * sin(0.5 * x)``."""
    import pymbolic.primitives as prim

    if not isinstance(node, prim.Sum):
        return None
    signed = _split_signed_sum_terms(node)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    x_expr: Any | None = None
    if s0 == 1 and _is_const_number(t0, 1.0) and s1 == -1 and _is_call(t1, "cos"):
        x_expr = t1.parameters[0]
    elif s1 == 1 and _is_const_number(t1, 1.0) and s0 == -1 and _is_call(t0, "cos"):
        x_expr = t0.parameters[0]
    if x_expr is None:
        return None
    s_half = _make_call("sin", _make_mul(0.5, x_expr))
    return _make_mul(2.0, _make_mul(s_half, s_half))


def _match_rationalize(node: Any) -> Any | None:
    """Match ``sqrt(x*x + c) - x`` (c > 0) -> rationalized form for ``x >= 0``."""
    import pymbolic.primitives as prim
    from lanky.terms import Comparison, Quotient

    if not isinstance(node, prim.Sum):
        return None
    signed = _split_signed_sum_terms(node)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    sqrt_term, x_term = (
        (t0, t1)
        if (s0 == 1 and s1 == -1)
        else (t1, t0)
        if (s1 == 1 and s0 == -1)
        else (None, None)
    )
    if sqrt_term is None or not _is_call(sqrt_term, "sqrt"):
        return None
    inner = sqrt_term.parameters[0]
    if not isinstance(inner, prim.Sum):
        return None
    in_terms = _split_signed_sum_terms(inner)
    if len(in_terms) != 2:
        return None
    (a0, e0), (a1, e1) = in_terms
    if a0 != 1 or a1 != 1:
        return None
    sq0, sq1 = _is_square_of(e0), _is_square_of(e1)
    c_val: Any | None = None
    if sq0 is not None and _struct_eq(sq0, x_term):
        c_val = e1
    elif sq1 is not None and _struct_eq(sq1, x_term):
        c_val = e0
    if c_val is None:
        return None
    if (
        isinstance(c_val, int | float | np.integer | np.floating)
        and float(c_val) <= 0.0
    ):
        return None
    rat = Quotient(c_val, _make_add(sqrt_term, x_term))
    return _make_where(Comparison(x_term, ">=", 0.0), rat, node)


def _match_discriminant(expr: Any) -> tuple[Any, Any, Any] | None:
    """Match ``b*b - 4*a*c`` inside ``sqrt(...)`` and return ``(a, b, c)``."""
    import pymbolic.primitives as prim
    from lanky.terms import Product

    if not isinstance(expr, prim.Sum):
        return None
    signed = _split_signed_sum_terms(expr)
    if len(signed) != 2:
        return None
    (s0, t0), (s1, t1) = signed
    pos_t, neg_t = (
        (t0, t1)
        if (s0 == 1 and s1 == -1)
        else (t1, t0)
        if (s1 == 1 and s0 == -1)
        else (None, None)
    )
    if pos_t is None:
        return None
    b = _is_square_of(pos_t)
    if b is None:
        return None
    factors = _split_product_factors(neg_t)
    # Look for a constant factor 4 (or 4.0)
    four_idx = next(
        (i for i, f in enumerate(factors) if _is_const_number(f, 4.0)),
        None,
    )
    if four_idx is None:
        return None
    rest = [f for i, f in enumerate(factors) if i != four_idx]
    if len(rest) < 2:
        return None
    a = rest[0]
    c = rest[1] if len(rest) == 2 else Product(tuple(rest[1:]))
    return a, b, c


def _match_citardauq(node: Any) -> Any | None:
    """Match ``(-b +/- sqrt(b*b - 4*a*c)) / (2*a)`` and rewrite via Citardauq."""
    import pymbolic.primitives as prim
    from lanky.terms import Comparison, Quotient

    if not isinstance(node, prim.Quotient):
        return None
    num, den = node.numerator, node.denominator
    if not isinstance(num, prim.Sum):
        return None
    signed = _split_signed_sum_terms(num)
    if len(signed) != 2:
        return None
    # Find -b term and +/- sqrt(d) term
    sqrt_sign: int | None = None
    sqrt_node: Any = None
    b_term: Any = None
    for sgn, term in signed:
        if _is_call(term, "sqrt"):
            sqrt_sign = sgn
            sqrt_node = term
        elif sgn == -1:
            b_term = term
    if sqrt_node is None or b_term is None or sqrt_sign is None:
        return None
    disc = _match_discriminant(sqrt_node.parameters[0])
    if disc is None:
        return None
    a, b, c = disc
    if not _struct_eq(b, b_term):
        return None
    # Verify denominator is 2 * a (or 2 * c if a/c swapped in product)
    den_factors = _split_product_factors(den)
    two_idx = next(
        (i for i, f in enumerate(den_factors) if _is_const_number(f, 2.0)),
        None,
    )
    if two_idx is None:
        return None
    den_rest = [f for i, f in enumerate(den_factors) if i != two_idx]
    if len(den_rest) != 1:
        return None
    if _struct_eq(den_rest[0], c) and not _struct_eq(den_rest[0], a):
        a, c = c, a
    if not _struct_eq(den_rest[0], a):
        return None

    # Use Kahan/copysign Citardauq:
    # For the '+' root (-b + sqrt(d)) / (2a):
    #   when b >= 0: (-2*c) / (b + sqrt(d))   [avoids -b + sqrt(d) cancellation!]
    #   when b <  0: (-b + sqrt(d)) / (2*a)   [no cancellation: both terms positive!]
    # For the '-' root (-b - sqrt(d)) / (2a):
    #   when b <  0: (2*c) / (-b + sqrt(d))   [avoids -b - sqrt(d) cancellation!]
    #   when b >= 0: (-b - sqrt(d)) / (2*a)   [no cancellation: both terms negative!]
    if sqrt_sign == 1:
        stable_branch = Quotient(_make_mul(-2.0, c), _make_add(b, sqrt_node))
        return _make_where(Comparison(b, ">=", 0.0), stable_branch, node)
    stable_branch = Quotient(_make_mul(2.0, c), _make_add(_make_neg(b), sqrt_node))
    return _make_where(Comparison(b, "<", 0.0), stable_branch, node)


def cancellation_rescue(
    kernel: Any,
    target: Any = None,
    *,
    rules: str | Sequence[str] = "all",
) -> DerivedResult:
    """Apply Herbie-style local cancellation-rescue rewrites.

    Supported rules:
    - ``"expm1"``: ``exp(x) - 1 -> expm1(x)``
    - ``"log1p"``: ``log(1 + x) -> log1p(x)``
    - ``"hypot"``: ``sqrt(x*x + y*y) -> hypot(x, y)``
    - ``"half_angle"``: ``1 - cos(x) -> 2 * sin(0.5*x)**2``
    - ``"rationalize"``: ``sqrt(x^2 + c) - x -> c / (sqrt(x^2 + c) + x)`` (``x >= 0``)
    - ``"log_add_exp"``: ``log(exp(a) + exp(b)) -> max(a, b) + log1p(exp(-|a - b|))``
    - ``"softplus"``: ``log(1 + exp(x)) -> max(x, 0) + log1p(exp(-|x|))``
    - ``"citardauq"``: ``(-b +/- sqrt(b^2 - 4ac)) / (2a)`` -> Citardauq stable root
    """
    if rules == "all":
        active = set(_CANCELLATION_RULES)
    elif isinstance(rules, str):
        if rules not in _CANCELLATION_RULES:
            raise DerivationError(
                f"unknown cancellation_rescue rule {rules!r}; expected one of "
                f"{sorted(_CANCELLATION_RULES)}"
            )
        active = {rules}
    else:
        active = set(rules)
        unknown = active - _CANCELLATION_RULES
        if unknown:
            raise DerivationError(
                f"unknown cancellation_rescue rule(s) {sorted(unknown)}; expected "
                f"subset of {sorted(_CANCELLATION_RULES)}"
            )

    # Order matters: more specific rules (softplus, log_add_exp) before log1p;
    # citardauq before rationalize/hypot.
    ordered_matchers: list[tuple[str, Callable[[Any], Any | None]]] = [
        ("citardauq", _match_citardauq),
        ("softplus", _match_softplus),
        ("log_add_exp", _match_log_add_exp),
        ("expm1", _match_expm1),
        ("log1p", _match_log1p),
        ("hypot", _match_hypot),
        ("half_angle", _match_half_angle),
        ("rationalize", _match_rationalize),
    ]

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    applied_rules: list[str] = []

    def _rewrite_node(node: Any) -> Any:
        for rname, matcher in ordered_matchers:
            if rname not in active:
                continue
            out = matcher(node)
            if out is not None:
                applied_rules.append(rname)
                return out
        return node

    new_stmts = []
    for stmt in term.stmts:
        if _matches_target(stmt, target_name):
            new_expr = _walk_bottom_up(stmt.expr, _rewrite_node)
            new_stmts.append(dataclasses.replace(stmt, expr=new_expr))
        else:
            new_stmts.append(stmt)

    if not applied_rules:
        raise DerivationError(
            f"cancellation_rescue(rules={rules!r}): no cancellation pattern matched "
            f"target={target!r}"
        )

    first_out = term.array_types[term.stmts[-1].assignee.array]
    u, dtype_label, _ = _dtype_info(first_out.dtype)
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_rescued",
        stmts=new_stmts,
    )
    higham = {
        "rules_applied": tuple(applied_rules),
        "rule_counts": {r: applied_rules.count(r) for r in sorted(set(applied_rules))},
        "dtype": dtype_label,
        "unit_roundoff": u,
        "derived_error_bound": 4.0 * u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="cancellation_rescue",
        tier="accuracy_rescue",
        max_error_bound=4.0 * u,
        higham_report=higham,
        statement=(
            f"cancellation_rescue applied {len(applied_rules)} exact-over-R "
            f"rewrite(s): {sorted(set(applied_rules))}"
        ),
        provenance={"rules_applied": applied_rules},
    )


# ---------------------------------------------------------------------------
# 4. Range Reduction & Emulated Extended Precision
# ---------------------------------------------------------------------------


_HIGH_PRECISION_PERIODS: Mapping[str, str] = {
    "pi_over_2": (
        "1.57079632679489661923132169163975144209858469968755"
        "2910487472296153908203143104499314017412671058534"
    ),
    "pi": (
        "3.14159265358979323846264338327950288419716939937510"
        "5820974944592307816406286208998628034825342117068"
    ),
    "two_pi": (
        "6.28318530717958647692528676655900576839433879875021"
        "1641949889184615632812572417997256069650684234136"
    ),
    "ln2": (
        "0.69314718055994530941723212145817656807550013436025"
        "52541206800094933936219696947156058633269964186875"
    ),
}


def _split_period_fma(
    period: str | float, parts: int, dtype: Any = None
) -> tuple[float, tuple[float, ...], float]:
    """Split ``period`` into ``parts`` numbers of ``dtype``, each next to the rest."""
    from loopty.ir.contract import native_storage

    kind = np.dtype(native_storage(dtype) or np.float64)
    nearest = kind.type if kind.kind == "f" else np.float64
    if parts not in (2, 3):
        raise DerivationError(f"cody_waite parts must be 2 or 3, got {parts}")
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        if isinstance(period, str):
            if period not in _HIGH_PRECISION_PERIODS:
                raise DerivationError(
                    f"unknown period {period!r}; expected one of "
                    f"{sorted(_HIGH_PRECISION_PERIODS)} or a positive float"
                )
            p_dec = decimal.Decimal(_HIGH_PRECISION_PERIODS[period])
        else:
            p_f = float(period)
            if not math.isfinite(p_f) or p_f <= 0.0:
                raise DerivationError(f"period must be finite and > 0, got {period!r}")
            p_dec = decimal.Decimal.from_float(p_f)

        chunks: list[float] = []
        rem = p_dec
        for _ in range(parts):
            c_i = float(nearest(float(rem)))
            chunks.append(c_i)
            rem = rem - decimal.Decimal.from_float(c_i)
        tail_err = abs(float(rem))
        inv_p = float(decimal.Decimal(1) / p_dec)
    return inv_p, tuple(chunks), tail_err


def cody_waite(
    kernel: Any,
    target: Any = None,
    *,
    period: str | float = "pi_over_2",
    parts: int = 3,
) -> DerivedResult:
    """FMA-extended Cody-Waite range reduction splitting ``period`` into exact parts.

    Replaces naive ``x - rint(x / P) * P`` (or a direct range-reduction
    assignment ``out[i] = x[i]`` / ``out[i] = x[i] - floor(...) * P``) on
    ``target`` with chained FMA reductions:

    ``k = rint(x * (1/P))``
    ``r1 = fma(-k, C1, x)``
    ``r2 = fma(-k, C2, r1)``
    ``r3 = fma(-k, C3, r2)``  (when ``parts == 3``)

    The parts are numbers of the type of the result, and their sum is off from the
    period by ``constant_truncation_error`` for each ``k``. There is no
    ``max_error_bound``: the theorem for a first step without rounding (Boldo, Daumas
    and Li 2009, theorem 5) asks for a ``C1`` of two bits less than the format, and this
    one has all of them.
    """
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    for idx, stmt in enumerate(term.stmts):
        if _matches_target(stmt, target_name):
            match_idx = idx
            break
    if match_idx is None:
        raise DerivationError(f"cody_waite: no statement matched target={target!r}")

    stmt = term.stmts[match_idx]
    out_typ = term.array_types[stmt.assignee.array]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    inv_p, chunks, tail_err = _split_period_fma(period, parts, dtype)

    # Extract the argument x to reduce:
    # If stmt.expr is `x - rint(x / P) * P` or `x - floor(x / P) * P`, extract x;
    # otherwise reduce stmt.expr directly.
    import pymbolic.primitives as prim

    x_expr = stmt.expr
    if isinstance(stmt.expr, prim.Sum):
        signed = _split_signed_sum_terms(stmt.expr)
        if len(signed) == 2:
            (s0, t0), (s1, t1) = signed
            if (
                s0 == 1
                and s1 == -1
                and any(
                    _is_call(f, "rint", "floor") for f in _split_product_factors(t1)
                )
            ):
                x_expr = t0
            elif (
                s1 == 1
                and s0 == -1
                and any(
                    _is_call(f, "rint", "floor") for f in _split_product_factors(t0)
                )
            ):
                x_expr = t1

    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    base_ord = stmt.order or (match_idx,)

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    extra_temps: list[tuple[str, Any]] = []
    sub_stmts: list[Stmt] = []

    x_nm, x_ref, x_acc = _alloc("_cw_x")
    k_nm, k_ref, k_acc = _alloc("_cw_k")
    extra_temps.extend([(x_nm, temp_arr_type), (k_nm, temp_arr_type)])

    sub_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_cw_x"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=x_acc,
            expr=x_expr,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 0),
        )
    )
    sub_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_cw_k"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=k_acc,
            expr=_make_call("rint", _make_mul(x_ref, _typed_const(inv_p, dtype))),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 1),
        )
    )

    prev_ref = x_ref
    for part_idx, chunk in enumerate(chunks):
        is_last = part_idx == len(chunks) - 1
        expr_part = _make_call(
            "fma", _make_neg(k_ref), _typed_const(chunk, dtype), prev_ref
        )
        if is_last:
            sub_stmts.append(
                Stmt(
                    id=_sid(f"{stmt.id}_cw_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=expr_part,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2 + part_idx),
                )
            )
        else:
            r_nm, r_ref, r_acc = _alloc(f"_cw_r{part_idx + 1}")
            extra_temps.append((r_nm, temp_arr_type))
            sub_stmts.append(
                Stmt(
                    id=_sid(f"{stmt.id}_cw_r{part_idx + 1}"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=r_acc,
                    expr=expr_part,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2 + part_idx),
                )
            )
            prev_ref = r_ref

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_cody_waite",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    effective_bits = round(-math.log2(u)) * parts
    higham = {
        "period": period,
        "parts": parts,
        "chunks": chunks,
        "inv_period": inv_p,
        "constant_truncation_error": tail_err,
        "effective_period_bits": effective_bits,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"cody_waite({period},parts={parts})",
        tier="accuracy_rescue",
        max_error_bound=None,
        higham_report=higham,
        statement=(
            f"cody_waite({period!r}, parts={parts}) splits period into {parts} "
            f"FMA-chained chunks, about {effective_bits} bits of it, and states no "
            "bound of the error"
        ),
        provenance={"period": str(period), "parts": parts, "chunks": list(chunks)},
    )


def double_double(
    kernel: Any,
    accumulators: str | Sequence[str] | None = None,
) -> DerivedResult:
    """Promote chosen scalar/reduction accumulators to ``(hi, lo)`` double-double pairs.

    Uses exact Knuth ``TwoSum`` + FMA ``TwoProd`` + Dekker renormalization, so that a
    sum runs with about 106 bits in FP64 (48 in FP32), and the output is rounded once
    more.

    There is no ``max_error_bound``. One addition of two pairs of the same sign is
    within ``3 * u**2`` (Boldo, Jeannerod, Melquiond and Muller 2023, algorithm 12). Two
    pairs of opposite signs may cancel, and then nothing relative to the result holds.
    """
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    used = _all_term_names(term)

    if accumulators is None:
        selected: set[str] | None = None
    elif isinstance(accumulators, str):
        selected = {accumulators}
    else:
        selected = {_resolve_target_name(a) or str(a) for a in accumulators}

    extra_temps: list[tuple[str, Any]] = []
    all_stmts: list[Stmt] = []
    promoted: list[str] = []
    dtype_label = "fp64"
    u = 2.0**-53

    for idx, stmt in enumerate(term.stmts):
        red = _find_reduction_in_expr(stmt.expr, op="sum")
        if red is None or (
            selected is not None
            and stmt.assignee.array not in selected
            and stmt.id not in selected
        ):
            all_stmts.append(stmt)
            continue

        promoted.append(stmt.assignee.array)
        out_typ = term.array_types[stmt.assignee.array]
        dtype = red.dtype if red.dtype is not None else out_typ.dtype
        u, dtype_label, zero = _dtype_info(dtype)
        temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
        loop_inames = (*stmt.inames, *red.inames)
        loop_dom = red.domain
        base_ord = stmt.order or (idx,)

        def _alloc(stem: str) -> tuple[str, Any, Access]:
            nm = _fresh_name(used, stem)
            used.add(nm)
            return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

        def _sid(stem: str) -> str:
            nm = _fresh_name(used, stem)
            used.add(nm)
            return nm

        hi_nm, hi_ref, hi_acc = _alloc("_dd_hi")
        lo_nm, lo_ref, lo_acc = _alloc("_dd_lo")
        xhi_nm, xhi_ref, xhi_acc = _alloc("_dd_xhi")
        xlo_nm, xlo_ref, xlo_acc = _alloc("_dd_xlo")
        sh_nm, sh_ref, sh_acc = _alloc("_dd_shi")
        v_nm, v_ref, v_acc = _alloc("_dd_v")
        sl_nm, sl_ref, sl_acc = _alloc("_dd_slo")
        nh_nm, nh_ref, nh_acc = _alloc("_dd_nhi")
        local_temps = [hi_nm, lo_nm, xhi_nm, xlo_nm, sh_nm, v_nm, sl_nm, nh_nm]

        pair = _split_dot_factors(red.body)
        step_stmts: list[Stmt] = [
            Stmt(
                id=_sid(f"{stmt.id}_dd_init_hi"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=hi_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=(*base_ord, 0),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_dd_init_lo"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=lo_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=(*base_ord, 1),
            ),
        ]

        sub_ord = 0
        if pair is not None:
            a_expr, b_expr = pair
            a_nm, a_ref, a_acc = _alloc("_dd_a")
            b_nm, b_ref, b_acc = _alloc("_dd_b")
            local_temps.extend([a_nm, b_nm])
            step_stmts.extend(
                [
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_a"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=a_acc,
                        expr=a_expr,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord),
                    ),
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_b"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=b_acc,
                        expr=b_expr,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord + 1),
                    ),
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_xhi"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=xhi_acc,
                        expr=_make_mul(a_ref, b_ref),
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord + 2),
                    ),
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_xlo"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=xlo_acc,
                        expr=_make_call("fma", a_ref, b_ref, _make_neg(xhi_ref)),
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord + 3),
                    ),
                ]
            )
            sub_ord += 4
        else:
            step_stmts.extend(
                [
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_xhi"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=xhi_acc,
                        expr=red.body,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord),
                    ),
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_xlo"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=xlo_acc,
                        expr=zero,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord + 1),
                    ),
                ]
            )
            sub_ord += 2

        # Double-double accumulation: (hi, lo) += (xhi, xlo)
        # 1) TwoSum(hi, xhi) -> (sh, e)
        # 2) sl = (lo + xlo) + e
        # 3) FastTwoSum(sh, sl) -> (hi, lo)
        step_stmts.extend(
            [
                Stmt(
                    id=_sid(f"{stmt.id}_dd_shi"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=sh_acc,
                    expr=_make_add(hi_ref, xhi_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_v"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=v_acc,
                    expr=_make_sub_expr(sh_ref, hi_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_slo"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=sl_acc,
                    expr=_make_add(
                        _make_add(lo_ref, xlo_ref),
                        _make_add(
                            _make_sub_expr(hi_ref, _make_sub_expr(sh_ref, v_ref)),
                            _make_sub_expr(xhi_ref, v_ref),
                        ),
                    ),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_nhi"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=nh_acc,
                    expr=_make_add(sh_ref, sl_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 3),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_lo"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=lo_acc,
                    expr=_make_sub_expr(sl_ref, _make_sub_expr(nh_ref, sh_ref)),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 4),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_hi"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=hi_acc,
                    expr=nh_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 5),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=_make_add(hi_ref, lo_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3),
                ),
            ]
        )
        extra_temps.extend((nm, temp_arr_type) for nm in local_temps)
        all_stmts.extend(step_stmts)

    if not promoted:
        raise DerivationError(
            f"double_double: no reduction accumulator matched "
            f"accumulators={accumulators!r}"
        )

    dd_u = u * u
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_dd",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "promoted_accumulators": tuple(promoted),
        "base_dtype": dtype_label,
        "base_unit_roundoff": u,
        "double_double_unit_roundoff": dd_u,
        "effective_mantissa_bits": 106 if dtype_label == "fp64" else 48,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="double_double",
        tier="accuracy_rescue",
        max_error_bound=None,
        higham_report=higham,
        statement=(
            f"double_double promoted accumulator(s) {promoted} to (hi, lo) "
            "double-double pairs, the same sum over R, and states no bound of the error"
        ),
        provenance={"promoted": promoted, "effective_u": dd_u},
    )


def _at_most(term: Any, extents: Sequence[Any], longest: int, where: str) -> Any:
    """``term`` for sums over ``extents`` of at most ``longest`` terms."""
    from lanky.terms import Comparison

    from loopty.ir.size_conditions import SizeCondition

    fixed = math.prod(ext for ext in extents if isinstance(ext, int))
    free = [ext for ext in extents if not isinstance(ext, int)]
    each = longest // max(fixed, 1)
    if free:
        # a product of two sizes is no condition isl can state
        each = int(each ** (1.0 / len(free)) + 1e-9)
    if each < 1:
        raise DerivationError(
            f"ozaki_slice: the sum has {fixed} terms, and its slices are summed "
            f"exactly up to {longest}"
        )
    fits = tuple(SizeCondition.of(Comparison(ext, "<=", each), where) for ext in free)
    return dataclasses.replace(
        term, size_conditions=(*term.size_conditions, *fits)
    )


def ozaki_slice(
    kernel: Any,
    target: Any = None,
    *,
    slices: int = 4,
    slice_dtype: Literal["int8", "fp16"] = "int8",
    triangular: bool | None = None,
    truncate_triangular: bool = False,
) -> DerivedResult:
    """Ozaki mantissa slicing transform for dot-product / GEMM contractions.

    Splits high-precision operands ``a, b`` into ``slices`` exact non-overlapping
    low-precision slices (7-bit signed ``int8`` accumulated in exact ``int32``
    for VNNI/INT8 Tensor Cores, or 8-bit exact ``fp16``-representable slices
    accumulated in ``fp32``), reconstructing the inner product from smallest
    scale to largest scale.

    The slices of ``a`` count in steps of the largest ``|a|`` of the sum, and those
    of ``b`` in steps of the largest ``|b|``. An entry much smaller than the largest
    one is cut off: with 8 slices, what lies ``2**-56`` below it is lost. So the
    error is bounded by ``max_error_bound`` times the length of the sum times
    ``max|a| * max|b|``, and not by a multiple of the result. The bound holds where
    nothing over- or underflows. A NaN or an infinity in the sum gives a result that
    is not finite.

    The sums of the slices are exact up to 524287 terms for ``int8`` and 1024 for
    ``fp16``. A longer sum is refused at the call.

    Pass ``triangular=True`` (or ``truncate_triangular=True``) to restrict the
    slice contraction to upper-triangular pairs ``p + q < slices``
    (``slices*(slices+1)//2`` exact products instead of ``slices**2``).

    ``slices=8, slice_dtype="int8"`` keeps ``8 * 7 = 56`` bits below the largest
    entry. More slices give a smaller error where large terms cancel.
    """
    if triangular is not None:
        truncate_triangular = bool(triangular)
    if slices < 1 or slices > 12:
        raise DerivationError(f"ozaki_slice requires 1 <= slices <= 12, got {slices}")
    if slice_dtype not in ("int8", "fp16"):
        raise DerivationError(
            f"ozaki_slice slice_dtype must be 'int8' or 'fp16', got {slice_dtype!r}"
        )

    from lanky.terms import Comparison, Quotient, Var

    from loopty.ir.term import Access, ArrType, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    factors: tuple[Any, Any] | None = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        red = _find_reduction_in_expr(stmt.expr, op="sum")
        if red is not None:
            pair = _split_dot_factors(red.body)
            if pair is not None:
                match_idx = idx
                factors = pair
                break

    if match_idx is None or factors is None:
        raise DerivationError(
            f"ozaki_slice: no dot-product reduce_sum(a * b) matched target={target!r}"
        )

    stmt = term.stmts[match_idx]
    red = stmt.expr
    a_expr, b_expr = factors
    out_typ = term.array_types[stmt.assignee.array]
    dtype = red.dtype if red.dtype is not None else out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)

    # Per-slice mantissa bits (exact power-of-two quantization step)
    # int8: beta = 7 -> digits in [-64, 64] strictly inside int8 [-128, 127],
    #       products in [-4096, 4096] -> exact int32 accumulation up to K=524287
    # fp16: beta = 8 -> digits in [-128, 128] exact in fp16 (10-bit mantissa),
    #       products in [-16384, 16384] -> exact fp32 accumulation up to K=1024
    beta = 7 if slice_dtype == "int8" else 8
    scale_step = float(1 << beta)
    inv_step = 1.0 / scale_step

    def _kept_max(top: Any, size: Any) -> Any:
        """The larger of the two, or NaN where one of them is; fmax drops a NaN."""
        return _make_where(
            Comparison(size, ">", top),
            size,
            _make_add(top, _make_sub_expr(size, size)),
        )

    outer_type, outer_indices, outer_sub = _outer_temp_spec(term, stmt, dtype)
    loop_dom = red.domain

    # Determine inner reduction extents for slice buffers over loop_inames
    import islpy as isl

    from loopty.verify.isl_bridge import find_dim_by_name

    red_axes: list[Any] = [_domain_iname_extent(loop_dom, r) for r in red.inames]

    if stmt.inames:
        vec_axes = (*outer_type.axes, *red_axes)
        vec_indices = (*outer_indices, *(Var(r) for r in red.inames))
    else:
        vec_axes = tuple(red_axes)
        vec_indices = tuple(Var(r) for r in red.inames)
    vec_sub: Any = vec_indices[0] if len(vec_indices) == 1 else vec_indices

    def _vec_arr_type(el_dtype: Any) -> ArrType:
        return ArrType(
            axes=vec_axes,
            dtype=el_dtype,
            ragged=tuple(False for _ in vec_axes),
        )

    def _outer_arr_type(el_dtype: Any) -> ArrType:
        return ArrType(
            axes=outer_type.axes,
            dtype=el_dtype,
            ragged=outer_type.ragged,
        )

    base_ord = stmt.order or (match_idx,)
    extra_temps: list[tuple[str, Any]] = []
    sub_stmts: list[Stmt] = []
    ord_counter = 0

    def _next_ord() -> tuple[int, ...]:
        nonlocal ord_counter
        o = (*base_ord, ord_counter)
        ord_counter += 1
        return o

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    def _alloc_outer(stem: str, el_dtype: Any) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, _outer_arr_type(el_dtype)))
        return nm, _make_sub(nm, outer_sub), Access(nm, outer_indices)

    def _alloc_vec(stem: str, el_dtype: Any) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, _vec_arr_type(el_dtype)))
        return nm, _make_sub(nm, vec_sub), Access(nm, vec_indices)

    # Helper to clone loop_dom with fresh reduction inames for each sequential pass
    # (prevents Loopy loop-nesting CycleError when outer statements sit between passes).
    from loopty.ir.term import Binder

    extra_binders: list[Binder] = []

    def _fresh_loop_pass(
        tag: str,
    ) -> tuple[tuple[str, ...], Any, Any, dict[str, str]]:
        renamed_dom = loop_dom
        rename_map: dict[str, str] = {}
        new_red: list[str] = []
        for r_iname in red.inames:
            fresh = _fresh_name(used, f"{r_iname}_{tag}")
            used.add(fresh)
            pos = find_dim_by_name(renamed_dom, isl.dim_type.set, r_iname)
            renamed_dom = renamed_dom.set_dim_name(isl.dim_type.set, pos, fresh)
            rename_map[r_iname] = fresh
            new_red.append(fresh)
            extra_binders.append(Binder(name=fresh, binder=fresh, where=stmt.where))
        pass_inames = (*stmt.inames, *new_red)
        if stmt.inames:
            pass_vec_indices = (*outer_indices, *(Var(r) for r in new_red))
        else:
            pass_vec_indices = tuple(Var(r) for r in new_red)
        pass_vec_sub: Any = (
            pass_vec_indices[0] if len(pass_vec_indices) == 1 else pass_vec_indices
        )
        return pass_inames, renamed_dom, (pass_vec_indices, pass_vec_sub), rename_map

    def _subst_vars(expr: Any, rename_map: Mapping[str, str]) -> Any:
        import pymbolic.primitives as prim

        def _sub_v(node: Any) -> Any:
            if isinstance(node, prim.Variable) and node.name in rename_map:
                return Var(rename_map[node.name])
            return node

        return _walk_bottom_up(expr, _sub_v)

    # Step 1: Compute power-of-two scaling exponents Ea, Eb = 2^ceil(log2(max|a|))
    _, max_a_ref, max_a_acc = _alloc_outer("_oz_maxa", dtype)
    _, max_b_ref, max_b_acc = _alloc_outer("_oz_maxb", dtype)
    _, ea_ref, ea_acc = _alloc_outer("_oz_ea", dtype)
    _, eb_ref, eb_acc = _alloc_outer("_oz_eb", dtype)
    ra_nm, _, _ = _alloc_vec("_oz_ra", dtype)
    rb_nm, _, _ = _alloc_vec("_oz_rb", dtype)

    scan_inames, scan_dom, (scan_idx, scan_sub), scan_map = _fresh_loop_pass("scan")
    ra_scan_ref, ra_scan_acc = _make_sub(ra_nm, scan_sub), Access(ra_nm, scan_idx)
    rb_scan_ref, rb_scan_acc = _make_sub(rb_nm, scan_sub), Access(rb_nm, scan_idx)

    # Initialize max_a, max_b and residual copies ra, rb
    sub_stmts.extend(
        [
            Stmt(
                id=_sid(f"{stmt.id}_oz_init_maxa"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=max_a_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_init_maxb"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=max_b_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_load_a"),
                inames=scan_inames,
                domain=scan_dom,
                assignee=ra_scan_acc,
                expr=_subst_vars(a_expr, scan_map),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_load_b"),
                inames=scan_inames,
                domain=scan_dom,
                assignee=rb_scan_acc,
                expr=_subst_vars(b_expr, scan_map),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_scan_maxa"),
                inames=scan_inames,
                domain=scan_dom,
                assignee=max_a_acc,
                expr=_kept_max(max_a_ref, _make_abs(ra_scan_ref)),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_scan_maxb"),
                inames=scan_inames,
                domain=scan_dom,
                assignee=max_b_acc,
                expr=_kept_max(max_b_ref, _make_abs(rb_scan_ref)),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            # Ea = 1.0 if max_a == 0 else exp2(ceil(log2(max_a))), NaN where it is NaN
            Stmt(
                id=_sid(f"{stmt.id}_oz_ea"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=ea_acc,
                expr=_make_where(
                    Comparison(max_a_ref, "==", zero),
                    _typed_const(1.0, dtype),
                    _make_call(
                        "exp2",
                        _make_call("ceil", _make_call("log2", max_a_ref)),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_eb"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=eb_acc,
                expr=_make_where(
                    Comparison(max_b_ref, "==", zero),
                    _typed_const(1.0, dtype),
                    _make_call(
                        "exp2",
                        _make_call("ceil", _make_call("log2", max_b_ref)),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
        ]
    )

    # Step 2: Extract S non-overlapping slices in a single (m, k) loop nest!
    # Using indexed slice arrays qa[outer..., m, k], qb[outer..., m, k] keeps IR
    # size O(1) independent of `slices` and maps directly to INT8/FP16 GEMM.
    slice_storage = np.int8 if slice_dtype == "int8" else np.float32
    slice_cast_proto = np.int8(0) if slice_dtype == "int8" else np.float32(0.0)
    acc_dtype = np.int32 if slice_dtype == "int8" else np.float32
    acc_cast_proto = np.int32(0) if slice_dtype == "int8" else np.float32(0.0)
    acc_zero = np.int32(0) if slice_dtype == "int8" else np.float32(0.0)
    out_cast_proto = np.float32(0.0) if dtype_label == "fp32" else np.float64(0.0)

    def _add_dim_to_dom(dom: Any, dim_name: str, bound: int) -> Any:
        pos = dom.dim(isl.dim_type.set)
        d_new = dom.add_dims(isl.dim_type.set, 1)
        d_new = d_new.set_dim_name(isl.dim_type.set, pos, dim_name)
        ls = isl.LocalSpace.from_space(d_new.get_space())
        c_lo = isl.Constraint.ineq_from_names(ls, {dim_name: 1})
        c_hi = isl.Constraint.ineq_from_names(ls, {dim_name: -1, 1: bound - 1})
        return d_new.add_constraint(c_lo).add_constraint(c_hi)

    def _insert_dim_to_dom(
        dom: Any, pos: int, dim_name: str, bound: int
    ) -> Any:
        d_new = dom.insert_dims(isl.dim_type.set, pos, 1)
        d_new = d_new.set_dim_name(isl.dim_type.set, pos, dim_name)
        ls = isl.LocalSpace.from_space(d_new.get_space())
        c_lo = isl.Constraint.ineq_from_names(ls, {dim_name: 1})
        c_hi = isl.Constraint.ineq_from_names(ls, {dim_name: -1, 1: bound - 1})
        return d_new.add_constraint(c_lo).add_constraint(c_hi)

    # Allocate 2D/ND slice arrays qa[outer..., S, red...], qb[outer..., S, red...]
    # and slice-dot accumulator dacc[outer..., S, S].
    if stmt.inames:
        s_vec_axes = (*outer_type.axes, slices, *red_axes)
        s_mat_axes = (*outer_type.axes, slices, slices)
    else:
        s_vec_axes = (slices, *red_axes)
        s_mat_axes = (slices, slices)

    qa_nm = _fresh_name(used, "_oz_qa")
    used.add(qa_nm)
    qb_nm = _fresh_name(used, "_oz_qb")
    used.add(qb_nm)
    dacc_nm = _fresh_name(used, "_oz_dacc")
    used.add(dacc_nm)
    extra_temps.extend(
        [
            (
                qa_nm,
                ArrType(
                    axes=s_vec_axes,
                    dtype=slice_storage,
                    ragged=tuple(False for _ in s_vec_axes),
                ),
            ),
            (
                qb_nm,
                ArrType(
                    axes=s_vec_axes,
                    dtype=slice_storage,
                    ragged=tuple(False for _ in s_vec_axes),
                ),
            ),
            (
                dacc_nm,
                ArrType(
                    axes=s_mat_axes,
                    dtype=acc_dtype,
                    ragged=tuple(False for _ in s_mat_axes),
                ),
            ),
        ]
    )

    m_sl = _fresh_name(used, "m_sl")
    used.add(m_sl)
    extra_binders.append(Binder(name=m_sl, binder=m_sl, where=stmt.where))
    sl_base_inames, sl_base_dom, (sl_idx, sl_sub), _ = _fresh_loop_pass("slice")
    n_outer = len(stmt.inames)
    # Order: (outer..., m_sl, k_slice) so outer loops share a single Loopy domain
    # and slice m=0..S-1 updates residual sequentially inside each outer iteration.
    sl_dom = _insert_dim_to_dom(sl_base_dom, n_outer, m_sl, slices)
    sl_inames = (*stmt.inames, m_sl, *sl_base_inames[n_outer:])

    m_sl_var = Var(m_sl)
    sl_red_vars = tuple(Var(r) for r in sl_base_inames[n_outer:])
    qa_sl_idx = (
        (*outer_indices, m_sl_var, *sl_red_vars)
        if stmt.inames
        else (m_sl_var, *sl_red_vars)
    )
    qa_sl_ref, qa_sl_acc = _make_sub(qa_nm, qa_sl_idx), Access(qa_nm, qa_sl_idx)
    qb_sl_ref, qb_sl_acc = _make_sub(qb_nm, qa_sl_idx), Access(qb_nm, qa_sl_idx)
    ra_sl_ref, ra_sl_acc = _make_sub(ra_nm, sl_sub), Access(ra_nm, sl_idx)
    rb_sl_ref, rb_sl_acc = _make_sub(rb_nm, sl_sub), Access(rb_nm, sl_idx)

    # Power-of-two exact slice scale:
    # factor(m) = exp2(1 - (m + 1) * beta), inv_factor(m) = exp2((m + 1) * beta - 1)
    m_sl_f = _make_call("cast", m_sl_var, out_cast_proto)
    beta_c = _typed_const(float(beta), dtype)
    one_c = _typed_const(1.0, dtype)
    shift_pos = _make_sub_expr(_make_mul(_make_add(m_sl_f, one_c), beta_c), one_c)
    factor_m_expr = _make_call("exp2", _make_neg(shift_pos))
    inv_factor_m_expr = _make_call("exp2", shift_pos)

    qa_f = _make_call("rint", _make_mul(Quotient(ra_sl_ref, ea_ref), inv_factor_m_expr))
    qb_f = _make_call("rint", _make_mul(Quotient(rb_sl_ref, eb_ref), inv_factor_m_expr))
    sub_stmts.extend(
        [
            Stmt(
                id=_sid(f"{stmt.id}_oz_qa"),
                inames=sl_inames,
                domain=sl_dom,
                assignee=qa_sl_acc,
                expr=_make_call("cast", qa_f, slice_cast_proto),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_ra"),
                inames=sl_inames,
                domain=sl_dom,
                assignee=ra_sl_acc,
                expr=_make_sub_expr(
                    ra_sl_ref,
                    _make_mul(
                        _make_call("cast", qa_sl_ref, out_cast_proto),
                        _make_mul(ea_ref, factor_m_expr),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_qb"),
                inames=sl_inames,
                domain=sl_dom,
                assignee=qb_sl_acc,
                expr=_make_call("cast", qb_f, slice_cast_proto),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_rb"),
                inames=sl_inames,
                domain=sl_dom,
                assignee=rb_sl_acc,
                expr=_make_sub_expr(
                    rb_sl_ref,
                    _make_mul(
                        _make_call("cast", qb_sl_ref, out_cast_proto),
                        _make_mul(eb_ref, factor_m_expr),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
        ]
    )

    # Step 3: Exact low-precision slice dot matrix D[m, p] = sum_k qa[m, k] * qb[p, k]
    m_z, p_z = _fresh_name(used, "m_z"), _fresh_name(used, "p_z")
    used.update((m_z, p_z))
    m_d, p_d = _fresh_name(used, "m_d"), _fresh_name(used, "p_d")
    used.update((m_d, p_d))
    m_r, p_r = _fresh_name(used, "m_r"), _fresh_name(used, "p_r")
    used.update((m_r, p_r))
    for bnm in (m_z, p_z, m_d, p_d, m_r, p_r):
        extra_binders.append(Binder(name=bnm, binder=bnm, where=stmt.where))

    zero_dom = _add_dim_to_dom(_add_dim_to_dom(stmt.domain, m_z, slices), p_z, slices)
    zero_inames = (*stmt.inames, m_z, p_z)
    dacc_z_idx = (
        (*outer_indices, Var(m_z), Var(p_z)) if stmt.inames else (Var(m_z), Var(p_z))
    )

    dot_base_inames, dot_base_dom, _, _ = _fresh_loop_pass("dot")
    dot_dom = _insert_dim_to_dom(
        _insert_dim_to_dom(dot_base_dom, n_outer, p_d, slices), n_outer, m_d, slices
    )
    dot_inames = (*stmt.inames, m_d, p_d, *dot_base_inames[n_outer:])
    dot_red_vars = tuple(Var(r) for r in dot_base_inames[len(stmt.inames) :])
    qa_d_idx = (
        (*outer_indices, Var(m_d), *dot_red_vars)
        if stmt.inames
        else (Var(m_d), *dot_red_vars)
    )
    qb_d_idx = (
        (*outer_indices, Var(p_d), *dot_red_vars)
        if stmt.inames
        else (Var(p_d), *dot_red_vars)
    )
    dacc_d_idx = (
        (*outer_indices, Var(m_d), Var(p_d)) if stmt.inames else (Var(m_d), Var(p_d))
    )

    # Step 4: Reconstruct from smallest scale (m=S-1, p=S-1) to largest (0, 0)
    rec_dom = _add_dim_to_dom(_add_dim_to_dom(stmt.domain, m_r, slices), p_r, slices)
    if truncate_triangular:
        ls_z = isl.LocalSpace.from_space(zero_dom.get_space())
        zero_dom = zero_dom.add_constraint(
            isl.Constraint.ineq_from_names(ls_z, {m_z: -1, p_z: -1, 1: slices - 1})
        )
        ls_d = isl.LocalSpace.from_space(dot_dom.get_space())
        dot_dom = dot_dom.add_constraint(
            isl.Constraint.ineq_from_names(ls_d, {m_d: -1, p_d: -1, 1: slices - 1})
        )
        ls_r = isl.LocalSpace.from_space(rec_dom.get_space())
        rec_dom = rec_dom.add_constraint(
            isl.Constraint.ineq_from_names(ls_r, {m_r: 1, p_r: 1, 1: -(slices - 1)})
        )
    rec_inames = (*stmt.inames, m_r, p_r)
    m_rev = _make_sub_expr(slices - 1, Var(m_r))
    p_rev = _make_sub_expr(slices - 1, Var(p_r))
    dacc_r_idx = (*outer_indices, m_rev, p_rev) if stmt.inames else (m_rev, p_rev)

    m_rev_f = _make_call("cast", m_rev, out_cast_proto)
    p_rev_f = _make_call("cast", p_rev, out_cast_proto)
    two_c = _typed_const(2.0, dtype)
    # scale(m, p) = exp2(2 - (m + p + 2) * beta)
    scale_mp_expr = _make_call(
        "exp2",
        _make_sub_expr(
            two_c,
            _make_mul(_make_add(_make_add(m_rev_f, p_rev_f), two_c), beta_c),
        ),
    )

    _, total_ref, total_acc = _alloc_outer("_oz_total", dtype)
    sub_stmts.extend(
        [
            Stmt(
                id=_sid(f"{stmt.id}_oz_zero_dacc"),
                inames=zero_inames,
                domain=zero_dom,
                assignee=Access(dacc_nm, dacc_z_idx),
                expr=acc_zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_dot"),
                inames=dot_inames,
                domain=dot_dom,
                assignee=Access(dacc_nm, dacc_d_idx),
                expr=_make_add(
                    _make_sub(dacc_nm, dacc_d_idx),
                    _make_mul(
                        _make_call("cast", _make_sub(qa_nm, qa_d_idx), acc_cast_proto),
                        _make_call("cast", _make_sub(qb_nm, qb_d_idx), acc_cast_proto),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_init_total"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=total_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_accum"),
                inames=rec_inames,
                domain=rec_dom,
                assignee=total_acc,
                expr=_make_add(
                    total_ref,
                    _make_mul(
                        _make_call(
                            "cast", _make_sub(dacc_nm, dacc_r_idx), out_cast_proto
                        ),
                        _make_mul(_make_mul(ea_ref, eb_ref), scale_mp_expr),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_out"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=stmt.assignee,
                expr=total_ref,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
        ]
    )

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_ozaki_{slice_dtype}_s{slices}",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
        extra_binders=extra_binders,
    )
    longest = 524287 if slice_dtype == "int8" else 1024
    new_term = _at_most(new_term, red_axes, longest, stmt.where)
    n_pairs = (
        slices * (slices + 1) // 2 if truncate_triangular else slices * slices
    )
    covered_bits = slices * beta
    # With E the power of two above the largest entry, E <= 2 max: slice p is at
    # most E * 2**(-beta*p), and what is left after S slices E * 2**(-beta*S).
    # That leaves 2 E_a E_b * 2**(-beta*S) for each term, and the pairs p + q >= S
    # another S - 1 of them. The sum of the pairs, smallest first, rounds by less
    # than 1.25 u for each E_a E_b.
    cut = (slices + 3) if truncate_triangular else 3
    bound = 4.0 * (cut * 2.0 ** (-covered_bits) + 1.25 * u)
    bound_per = "length * max|a| * max|b| of the sum"
    higham = {
        "slices": slices,
        "slice_dtype": slice_dtype,
        "bits_per_slice": beta,
        "bits_below_largest_entry": covered_bits,
        "truncate_triangular": bool(truncate_triangular),
        "slice_products_computed": n_pairs,
        "longest_sum": longest,
        "inv_step": inv_step,
        "dtype": dtype_label,
        "bound_per": bound_per,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"ozaki_slice(slices={slices},{slice_dtype})",
        tier="bounded_approx",
        max_error_bound=bound,
        higham_report=higham,
        statement=(
            f"ozaki_slice split {stmt.id} ({stmt.assignee.array}) into {slices} "
            f"non-overlapping {slice_dtype} slices ({beta} bits/slice = "
            f"{covered_bits} bits, "
            f"{n_pairs} low-precision dot products)"
        ),
        claims=(
            _rounding_bound(
                f"ozaki_slice(slices={slices},{slice_dtype})",
                new_term,
                f"the error is at most {bound:.2e} * {bound_per}",
                "worked out by hand, and not the bound of Ozaki, Ogita, Oishi and Rump "
                "(2012), whose slices are others",
                ("nothing over- or underflows", _AS_WRITTEN),
            ),
        ),
        provenance={
            "slices": slices,
            "slice_dtype": slice_dtype,
            "bits_per_slice": beta,
            "covered_bits": covered_bits,
            "truncate_triangular": bool(truncate_triangular),
            "slice_products_computed": n_pairs,
        },
    )


# ---------------------------------------------------------------------------
# Diagonal Scale Equilibration (EXACT, 0-ULP when radix2=True)
# ---------------------------------------------------------------------------


def _ulp_distance_real(a: np.ndarray, b: np.ndarray) -> int:
    """Maximum integer IEEE-754 ULP distance between two finite real float arrays."""
    a_arr = np.ascontiguousarray(a)
    b_arr = np.ascontiguousarray(b, dtype=a_arr.dtype)
    if a_arr.size == 0:
        return 0
    if a_arr.dtype == np.float64:
        ia = a_arr.view(np.int64)
        ib = b_arr.view(np.int64)
        sign_bit = np.int64(-1 << 63)
        oa = np.where(ia < 0, sign_bit - ia, ia)
        ob = np.where(ib < 0, sign_bit - ib, ib)
        # Signed-zero equivalence: -0.0 and +0.0 are 0 ULP apart.
        diff = np.where((a_arr == 0.0) & (b_arr == 0.0), 0, np.abs(oa - ob))
        return int(np.max(diff))
    if a_arr.dtype == np.float32:
        ia32 = a_arr.view(np.int32).astype(np.int64)
        ib32 = b_arr.view(np.int32).astype(np.int64)
        sign_bit32 = np.int64(0x80000000)
        oa32 = np.where(ia32 < 0, -sign_bit32 - ia32, ia32)
        ob32 = np.where(ib32 < 0, -sign_bit32 - ib32, ib32)
        diff32 = np.where((a_arr == 0.0) & (b_arr == 0.0), 0, np.abs(oa32 - ob32))
        return int(np.max(diff32))
    return 0 if np.array_equal(a_arr, b_arr) else 1


def _max_ulp_distance(a: np.ndarray, b: np.ndarray) -> int:
    """Maximum ULP distance for real or complex floating arrays."""
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        return max(
            _ulp_distance_real(np.real(a), np.real(b)),
            _ulp_distance_real(np.imag(a), np.imag(b)),
        )
    return _ulp_distance_real(a, b)


def _nonzero_dynamic_range(norms: np.ndarray) -> float:
    nz = norms[np.isfinite(norms) & (norms > 0.0)]
    if nz.size <= 1:
        return 1.0
    mn = float(np.min(nz))
    mx = float(np.max(nz))
    return mx / mn if mn > 0.0 else math.inf


def _unwrap_matrix_2d(obj: Any, *, label: str) -> np.ndarray:
    """``obj`` as a finite matrix of floats, with every entry as it was."""
    if hasattr(obj, "values") and isinstance(obj.values, np.ndarray):
        raw = obj.values
    elif hasattr(obj, "numpy") and callable(obj.numpy):
        raw = np.asarray(obj.numpy())
    else:
        raw = np.asarray(obj)
    if raw.ndim != 2:
        raise ValueError(f"{label} must be a 2D array, got shape {raw.shape}")
    if raw.dtype.kind not in "iubfc":
        raise TypeError(f"{label} must have numeric dtype, got {raw.dtype}")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{label} contains non-finite (NaN/Inf) entries")
    double = np.complex128 if raw.dtype.kind == "c" else np.float64
    if raw.dtype.kind in "fc" and raw.dtype.itemsize <= np.dtype(double).itemsize:
        return raw
    with np.errstate(over="ignore", under="ignore"):
        arr = raw.astype(double)
    lost = (
        arr.astype(raw.dtype) != raw
        if raw.dtype.kind in "fc"
        else np.frompyfunc(lambda a, b: int(a) != int(b), 2, 1)(arr, raw).astype(bool)
    )
    if np.any(lost):
        at = np.argwhere(lost)[0].tolist()
        raise ValueError(
            f"{label} has entries that double precision does not hold, the first at "
            f"{at} = {raw[tuple(at)]}; round it yourself, with .astype"
        )
    return arr


def _divided(
    arr: np.ndarray, rows: np.ndarray, cols: np.ndarray, *, label: str
) -> np.ndarray:
    """``arr[i, j] / (rows[i] * cols[j])``, each part within two roundings.

    Mantissas and exponents are kept apart, so that nothing on the way overflows
    or loses digits. A result outside the normal range is refused.
    """
    from loopty.derive._core import DerivationRefusal

    row_m, row_e = np.frexp(rows.astype(np.float64))
    col_m, col_e = np.frexp(cols.astype(np.float64))
    mantissa = row_m[:, None] * col_m[None, :]
    exponent = row_e.astype(np.int64)[:, None] + col_e.astype(np.int64)[None, :]
    info = np.finfo(arr.dtype)
    unscaled = (rows[:, None] == 1) & (cols[None, :] == 1)

    def part(values: np.ndarray) -> np.ndarray:
        value_m, value_e = np.frexp(values.astype(np.float64))
        with np.errstate(over="ignore", under="ignore"):
            out = np.ldexp(value_m / mantissa, value_e - exponent).astype(values.dtype)
        out = np.where(unscaled, values, out)
        size = np.abs(out)
        if np.any((values != 0) & ~unscaled & ~((size >= info.tiny) & (size < np.inf))):
            raise DerivationRefusal(
                f"{label!r} has entries too far apart to be scaled without leaving "
                "the normal range; use radix2=True, which scales as far as it is exact"
            )
        return out

    if arr.dtype.kind != "c":
        return part(arr)
    scaled = np.empty_like(arr)
    scaled.real, scaled.imag = part(arr.real), part(arr.imag)
    return scaled


def _refuse_reads_left(term: Any, table: str, step: str) -> None:
    """Refuse ``term`` where it still reads ``table``, and say in what."""
    import pymbolic.primitives as prim

    from loopty.derive._core import DerivationRefusal
    from loopty.ir.trace import _nodes

    for st in term.stmts:
        for where, parts in (
            ("a condition", (st.guard, *(pair[0] for pair in st.path))),
            ("an index that is written", st.assignee.indices),
            ("a statement", (st.expr, *st.lets)),
        ):
            if any(
                isinstance(node, prim.Variable) and node.name == table
                for part in parts
                if part is not None
                for node in _nodes(part)
            ):
                raise DerivationRefusal(
                    f"{step}({table!r}) refused: {term.name!r} still reads {table!r} "
                    f"in {where}, which the step does not rewrite. Read a second "
                    "table with the same values there"
                )


@dataclass(frozen=True)
class EquilibratedOperator:
    """Diagonal scale equilibration of a single 2D operator ``A``.

    Satisfies the algebraic identity:
    - ``axis='col'``: ``A == scaled @ diag(scale)``, ``scaled == A @ diag(inv_scale)``
    - ``axis='row'``: ``A == diag(scale) @ scaled``, ``scaled == diag(inv_scale) @ A``
    - ``axis='both'``: ``A == diag(row_scale) @ scaled @ diag(col_scale)``

    When ``radix2=True``, every scale factor is a power of two clamped to keep
    every nonzero entry finite and normal, so scaling modifies only the
    IEEE-754 exponent field (**0 ULP** entry error, compared entry by entry).
    Power-of-two scaling does not change rounding in ``fp64`` when nothing
    overflows or underflows; it buys exponent-range safety (e.g. for ``fp32`` /
    ``fp16`` storage) and protection against downstream absolute thresholds.
    """

    scaled: np.ndarray
    scale: np.ndarray
    inv_scale: np.ndarray
    row_scale: np.ndarray | None
    col_scale: np.ndarray | None
    axis: Literal["col", "row", "both"]
    radix2: bool
    norm: Literal["l2", "linf", "l1"]
    original_dynamic_range: float
    equilibrated_dynamic_range: float
    max_reconstruction_rel_err: float
    max_reconstruction_ulp: int
    tier: Any
    certificate: Any
    #: Each entry of ``A`` is the product of its scales and its entry of
    #: ``scaled`` within this relative error, for each real and imaginary part.
    error_bound: float = 0.0

    def reconstruct(self) -> np.ndarray:
        """Reconstruct ``A`` from ``scaled`` and the diagonal scale factor(s)."""
        if self.axis == "col":
            return (self.scaled * self.scale[None, :]).astype(
                self.scaled.dtype, copy=False
            )
        if self.axis == "row":
            return (self.scale[:, None] * self.scaled).astype(
                self.scaled.dtype, copy=False
            )
        assert self.row_scale is not None and self.col_scale is not None
        return (
            (self.row_scale[:, None] * self.scaled) * self.col_scale[None, :]
        ).astype(self.scaled.dtype, copy=False)

    def summary(self) -> str:
        return (
            f"EquilibratedOperator(shape={self.scaled.shape}, axis={self.axis!r}, "
            f"radix2={self.radix2}, tier={self.tier.value}, "
            f"dynamic_range: {self.original_dynamic_range:.3e} -> "
            f"{self.equilibrated_dynamic_range:.3e}, "
            f"max_reconstruction_ulp={self.max_reconstruction_ulp})"
        )


@dataclass(frozen=True)
class EquilibratedOperatorPair:
    """Diagonal scale rebalancing of a composed operator pair ``B @ A``.

    Computes ``B_scaled = B @ diag(scale)`` and ``A_scaled = diag(inv_scale) @ A``
    so that ``B_scaled @ A_scaled == B @ A`` algebraically while minimizing
    ``max(dynamic_range(B_scaled), dynamic_range(A_scaled))`` via
    geometric-mean equilibration ``scale_j = sqrt(||A_{j,:}|| / ||B_{:,j}||)``.
    When ``radix2=True``, exponents are rounded to powers of two and clamped to
    each operand's normal range so entry scaling is **0 ULP**, compared entry by entry.
    """

    B_scaled: np.ndarray
    A_scaled: np.ndarray
    scale: np.ndarray
    inv_scale: np.ndarray
    radix2: bool
    norm: Literal["l2", "linf", "l1"]
    original_B_dynamic_range: float
    original_A_dynamic_range: float
    equilibrated_B_dynamic_range: float
    equilibrated_A_dynamic_range: float
    max_pair_dynamic_range_before: float
    max_pair_dynamic_range_after: float
    max_composition_rel_err: float
    max_scaling_ulp: int
    tier: Any
    certificate: Any
    #: Each term ``B[i, j] * A[j, k]`` is ``B_scaled[i, j] * A_scaled[j, k]`` within
    #: this relative error, for real matrices and for each part of complex ones.
    error_bound: float = 0.0

    def summary(self) -> str:
        return (
            f"EquilibratedOperatorPair(B={self.B_scaled.shape}, "
            f"A={self.A_scaled.shape}, radix2={self.radix2}, "
            f"tier={self.tier.value}, "
            f"B_dyn: {self.original_B_dynamic_range:.3e} -> "
            f"{self.equilibrated_B_dynamic_range:.3e}, "
            f"A_dyn: {self.original_A_dynamic_range:.3e} -> "
            f"{self.equilibrated_A_dynamic_range:.3e}, "
            f"max_scaling_ulp={self.max_scaling_ulp})"
        )


def equilibrate_operator(
    matrix: Any,
    *,
    axis: Literal["col", "row", "both"] = "col",
    radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2",
    max_iters: int = 6,
    name: str = "operator",
) -> EquilibratedOperator:
    """Compute a checked diagonal scale equilibration of a 2D operator ``A``.

    Parameters
    ----------
    matrix:
        2D array-like or :class:`~loopty.ir.table.Table`.
    axis:
        ``"col"`` (default): ``A = A_scaled @ diag(s)``;
        ``"row"``: ``A = diag(s) @ A_scaled``;
        ``"both"``: Ruiz-style ``A = diag(r) @ A_scaled @ diag(c)``.
    radix2:
        If ``True`` (default), round all scale factors to powers of two clamped
        to keep every entry finite and normal, and verify 0-ULP round-trip
        reconstruction (``SoundnessTier.EXACT``). If ``False``, uses continuous
        norm scaling and returns ``SoundnessTier.BOUNDED_APPROX`` with the
        measured round-trip error.
    norm:
        Vector norm used to measure column/row magnitudes (``"l2"``, ``"linf"``,
        or ``"l1"``).
    """
    from lanky.ledger import Fact, Status

    from loopty.derive._core import DerivationRefusal, SoundnessTier
    from loopty.verify.precision import (
        _dtype_normal_exp_bounds,
        _ldexp_any,
        _radix2_ruiz_exponents,
        _safe_axis_norms,
        _safe_l2_norm,
        _slice_safe_shift_bounds,
    )

    if axis not in ("col", "row", "both"):
        raise ValueError(f"unknown axis {axis!r}; expected 'col', 'row', or 'both'")
    arr = _unwrap_matrix_2d(matrix, label=name)
    m, n = int(arr.shape[0]), int(arr.shape[1])
    real_dtype = np.real(arr).dtype if np.iscomplexobj(arr) else arr.dtype
    min_norm_exp, max_norm_exp = _dtype_normal_exp_bounds(arr.dtype)
    scale_cap = min(abs(min_norm_exp) - 2, max_norm_exp - 2, 1000)

    exp_span: int | None = None
    if axis == "col":
        norms = _safe_axis_norms(arr, axis=0, norm=norm)
        orig_dyn = _nonzero_dynamic_range(norms)
        if radix2:
            shift_exp = np.zeros(n, dtype=np.int64)
            for j in range(n):
                cn = float(norms[j])
                if not math.isfinite(cn) or cn <= 0.0:
                    continue
                desired = -int(round(math.log2(cn)))
                k_min, k_max = _slice_safe_shift_bounds(
                    arr[:, j],
                    min_norm_exp=min_norm_exp,
                    max_norm_exp=max_norm_exp,
                )
                lo = max(k_min, -scale_cap)
                hi = min(k_max, scale_cap)
                shift_exp[j] = max(lo, min(hi, desired)) if lo <= hi else 0
            exp_span = int(np.max(shift_exp) - np.min(shift_exp)) if n > 0 else 0
            scaled = _ldexp_any(arr, shift_exp[None, :])
            s_typed = np.ldexp(1.0, -shift_exp).astype(real_dtype)
            inv_s_typed = np.ldexp(1.0, shift_exp).astype(real_dtype)
        else:
            s_arr = np.ones(n, dtype=np.float64)
            inv_arr = np.ones(n, dtype=np.float64)
            scaled = np.array(arr, copy=True)
            for j in range(n):
                cn = float(norms[j])
                if not math.isfinite(cn) or cn <= 0.0:
                    continue
                k_min, k_max = _slice_safe_shift_bounds(
                    arr[:, j],
                    min_norm_exp=min_norm_exp,
                    max_norm_exp=max_norm_exp,
                )
                lo_e = max(k_min, -scale_cap) + 1
                hi_e = min(k_max, scale_cap) - 1
                desired_log2 = -math.log2(cn)
                if lo_e <= hi_e:
                    clamped = max(float(lo_e), min(float(hi_e), desired_log2))
                else:
                    clamped = 0.0
                inv_val = math.pow(2.0, clamped)
                s_val = math.pow(2.0, -clamped)
                s_arr[j] = s_val
                inv_arr[j] = inv_val
                scaled[:, j] = (arr[:, j] * inv_val).astype(arr.dtype, copy=False)
            s_typed = s_arr.astype(real_dtype)
            inv_s_typed = inv_arr.astype(real_dtype)
        eq_dyn = _nonzero_dynamic_range(_safe_axis_norms(scaled, axis=0, norm=norm))
        row_scale: np.ndarray | None = None
        col_scale: np.ndarray | None = s_typed
        scale_out = s_typed
        inv_scale_out = inv_s_typed
    elif axis == "row":
        norms = _safe_axis_norms(arr, axis=1, norm=norm)
        orig_dyn = _nonzero_dynamic_range(norms)
        if radix2:
            shift_exp = np.zeros(m, dtype=np.int64)
            for i in range(m):
                rn = float(norms[i])
                if not math.isfinite(rn) or rn <= 0.0:
                    continue
                desired = -int(round(math.log2(rn)))
                k_min, k_max = _slice_safe_shift_bounds(
                    arr[i, :],
                    min_norm_exp=min_norm_exp,
                    max_norm_exp=max_norm_exp,
                )
                lo = max(k_min, -scale_cap)
                hi = min(k_max, scale_cap)
                shift_exp[i] = max(lo, min(hi, desired)) if lo <= hi else 0
            exp_span = int(np.max(shift_exp) - np.min(shift_exp)) if m > 0 else 0
            scaled = _ldexp_any(arr, shift_exp[:, None])
            s_typed = np.ldexp(1.0, -shift_exp).astype(real_dtype)
            inv_s_typed = np.ldexp(1.0, shift_exp).astype(real_dtype)
        else:
            s_arr = np.ones(m, dtype=np.float64)
            inv_arr = np.ones(m, dtype=np.float64)
            scaled = np.array(arr, copy=True)
            for i in range(m):
                rn = float(norms[i])
                if not math.isfinite(rn) or rn <= 0.0:
                    continue
                k_min, k_max = _slice_safe_shift_bounds(
                    arr[i, :],
                    min_norm_exp=min_norm_exp,
                    max_norm_exp=max_norm_exp,
                )
                lo_e = max(k_min, -scale_cap) + 1
                hi_e = min(k_max, scale_cap) - 1
                desired_log2 = -math.log2(rn)
                if lo_e <= hi_e:
                    clamped = max(float(lo_e), min(float(hi_e), desired_log2))
                else:
                    clamped = 0.0
                inv_val = math.pow(2.0, clamped)
                s_val = math.pow(2.0, -clamped)
                s_arr[i] = s_val
                inv_arr[i] = inv_val
                scaled[i, :] = (arr[i, :] * inv_val).astype(arr.dtype, copy=False)
            s_typed = s_arr.astype(real_dtype)
            inv_s_typed = inv_arr.astype(real_dtype)
        eq_dyn = _nonzero_dynamic_range(_safe_axis_norms(scaled, axis=1, norm=norm))
        row_scale = s_typed
        col_scale = None
        scale_out = s_typed
        inv_scale_out = inv_s_typed
    else:
        orig_dyn = max(
            _nonzero_dynamic_range(_safe_axis_norms(arr, axis=0, norm=norm)),
            _nonzero_dynamic_range(_safe_axis_norms(arr, axis=1, norm=norm)),
        )
        if radix2:
            r_shift, c_shift = _radix2_ruiz_exponents(
                arr, norm=norm, max_iters=max_iters
            )
            r_shift = np.clip(r_shift, -scale_cap, scale_cap)
            c_shift = np.clip(c_shift, -scale_cap, scale_cap)
            both_exps = np.concatenate((r_shift, c_shift))
            exp_span = (
                int(np.max(both_exps) - np.min(both_exps)) if both_exps.size > 0 else 0
            )
            scaled = _ldexp_any(_ldexp_any(arr, r_shift[:, None]), c_shift[None, :])
            r_s = np.ldexp(1.0, -r_shift).astype(real_dtype)
            c_s = np.ldexp(1.0, -c_shift).astype(real_dtype)
            inv_c = np.ldexp(1.0, c_shift).astype(real_dtype)
        else:
            work = np.array(arr, copy=True)
            r_s_f = np.ones(m, dtype=np.float64)
            c_s_f = np.ones(n, dtype=np.float64)
            for _ in range(max_iters):
                col_norms_iter = _safe_axis_norms(work, axis=0, norm=norm)
                for j in range(n):
                    val_c = float(col_norms_iter[j])
                    if not math.isfinite(val_c) or val_c <= 0.0:
                        continue
                    k_min, k_max = _slice_safe_shift_bounds(
                        work[:, j],
                        min_norm_exp=min_norm_exp,
                        max_norm_exp=max_norm_exp,
                    )
                    lo_e, hi_e = k_min + 1, k_max - 1
                    if lo_e <= hi_e:
                        shift = max(float(lo_e), min(float(hi_e), -math.log2(val_c)))
                        fac = math.pow(2.0, shift)
                        cand_c = c_s_f[j] / fac
                        if (
                            math.isfinite(cand_c)
                            and abs(math.log2(cand_c)) <= scale_cap
                        ):
                            work[:, j] = (work[:, j] * fac).astype(
                                arr.dtype, copy=False
                            )
                            c_s_f[j] = cand_c
                row_norms_iter = _safe_axis_norms(work, axis=1, norm=norm)
                for i in range(m):
                    val_r = float(row_norms_iter[i])
                    if not math.isfinite(val_r) or val_r <= 0.0:
                        continue
                    k_min, k_max = _slice_safe_shift_bounds(
                        work[i, :],
                        min_norm_exp=min_norm_exp,
                        max_norm_exp=max_norm_exp,
                    )
                    lo_e, hi_e = k_min + 1, k_max - 1
                    if lo_e <= hi_e:
                        shift = max(float(lo_e), min(float(hi_e), -math.log2(val_r)))
                        fac = math.pow(2.0, shift)
                        cand_r = r_s_f[i] / fac
                        if (
                            math.isfinite(cand_r)
                            and abs(math.log2(cand_r)) <= scale_cap
                        ):
                            work[i, :] = (work[i, :] * fac).astype(
                                arr.dtype, copy=False
                            )
                            r_s_f[i] = cand_r
            scaled = work.astype(arr.dtype, copy=False)
            r_s = r_s_f.astype(real_dtype)
            c_s = c_s_f.astype(real_dtype)
            inv_c = (1.0 / c_s_f).astype(real_dtype)
        eq_dyn = max(
            _nonzero_dynamic_range(_safe_axis_norms(scaled, axis=0, norm=norm)),
            _nonzero_dynamic_range(_safe_axis_norms(scaled, axis=1, norm=norm)),
        )
        row_scale = r_s
        col_scale = c_s
        scale_out = c_s
        inv_scale_out = inv_c

    error_bound = 0.0
    if not radix2:
        # From the scales as they are stored: two roundings, whatever the search did.
        scaled = _divided(
            arr,
            np.ones(m) if row_scale is None else row_scale,
            np.ones(n) if col_scale is None else col_scale,
            label=name,
        )
        error_bound = 2.0 * float(np.finfo(real_dtype).eps)

    if not np.all(np.isfinite(scaled)):
        raise DerivationRefusal(
            f"equilibrate_operator({name!r}) produced non-finite scaled entries"
        )

    if axis == "col":
        recon = (scaled * scale_out[None, :]).astype(arr.dtype, copy=False)
    elif axis == "row":
        recon = (scale_out[:, None] * scaled).astype(arr.dtype, copy=False)
    else:
        assert row_scale is not None and col_scale is not None
        recon = ((row_scale[:, None] * scaled) * col_scale[None, :]).astype(
            arr.dtype, copy=False
        )

    if not np.all(np.isfinite(recon)):
        raise DerivationRefusal(
            f"equilibrate_operator({name!r}) failed finite round-trip reconstruction"
        )

    frob = float(_safe_l2_norm(arr))
    diff_frob = float(_safe_l2_norm(arr - recon))
    rel_err = (
        diff_frob / frob
        if frob > 0.0
        else (0.0 if diff_frob == 0.0 else math.inf)
    )
    max_ulp = _max_ulp_distance(arr, recon)

    if radix2 and (max_ulp != 0 or rel_err != 0.0):
        raise DerivationRefusal(
            f"equilibrate_operator({name!r}, radix2=True) failed exact 0-ULP "
            f"round-trip verification (max_reconstruction_ulp={max_ulp}, "
            f"rel_err={rel_err:.3e})"
        )

    prov_single: dict[str, Any] = {
        "axis": axis,
        "radix2": radix2,
        "norm": norm,
        "original_dynamic_range": orig_dyn,
        "equilibrated_dynamic_range": eq_dyn,
        "max_reconstruction_rel_err": rel_err,
        "max_reconstruction_ulp": max_ulp,
        "error_bound": error_bound,
    }
    if radix2:
        ref_names = [
            "power_of_two_keeps_digits",
            "power_of_two_moves_range",
            "radix2_diagonal_norm_bound",
        ]
        if axis == "both":
            ref_names.append("radix2_similarity_condition_bound")
        known_refs, known_fact_ids = _resolve_lanky_known_refs(*ref_names)
        prov_single["lanky_known_refs"] = known_refs
        if known_fact_ids:
            prov_single["lanky_known_fact_ids"] = known_fact_ids
        if exp_span is not None:
            prov_single["exponent_span"] = exp_span
            prov_single["condition_factor_bound_log2"] = (
                2 * exp_span if axis == "both" else exp_span
            )
        tier = SoundnessTier.EXACT
        cert = Fact(
            id=f"derive:equilibrate_operator:{name}:{axis}",
            kind="derive.exact",
            statement=(
                f"every entry of {name!r} equals the floating-point product of its "
                f"powers of two and its scaled entry (axis={axis!r}, "
                f"dynamic_range {orig_dyn:.3e} -> {eq_dyn:.3e})"
            ),
            status=Status.DECIDED,
            decided_by="comparison of the entries",
            provenance=prov_single,
            owner=name,
        )
    else:
        tier = SoundnessTier.BOUNDED_APPROX
        cert = Fact(
            id=f"derive:equilibrate_operator:{name}:{axis}",
            kind="equilibrate-approx",
            statement=(
                f"the entries of {name!r} and the products of their scales and scaled "
                f"entries differ by a relative {rel_err:.3e} in norm, compared in "
                f"floating point (axis={axis!r}, dynamic_range {orig_dyn:.3e} -> "
                f"{eq_dyn:.3e}). The bound {error_bound:.3e} on each entry counts two "
                "roundings and is not proved here"
            ),
            status=Status.TESTED,
            decided_by="comparison of the entries",
            provenance=prov_single,
            owner=name,
        )
    return EquilibratedOperator(
        scaled=scaled,
        scale=scale_out,
        inv_scale=inv_scale_out,
        row_scale=row_scale,
        col_scale=col_scale,
        axis=axis,
        radix2=radix2,
        norm=norm,
        original_dynamic_range=orig_dyn,
        equilibrated_dynamic_range=eq_dyn,
        max_reconstruction_rel_err=rel_err,
        max_reconstruction_ulp=max_ulp,
        tier=tier,
        certificate=cert,
        error_bound=error_bound,
    )


def equilibrate_operator_pair(
    B: Any,
    A: Any,
    *,
    radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2",
    name: str = "operator_pair",
) -> EquilibratedOperatorPair:
    """Checked diagonal scale equilibration for a composed pair ``B @ A``.

    Computes ``d_j = sqrt(||A_{j,:}|| / ||B_{:,j}||)`` (rounded to nearest power
    of two and clamped to keep every entry of both ``B`` and ``A`` finite and
    normal when ``radix2=True``) and returns ``B_scaled = B @ diag(d)``,
    ``A_scaled = diag(1/d) @ A`` satisfying ``B_scaled @ A_scaled == B @ A``.
    """
    from lanky.ledger import Fact, Status

    from loopty.derive._core import DerivationRefusal, SoundnessTier
    from loopty.verify.precision import (
        _dtype_normal_exp_bounds,
        _ldexp_any,
        _safe_axis_norms,
        _safe_l2_norm,
        _slice_safe_shift_bounds,
    )

    B_arr = _unwrap_matrix_2d(B, label=f"{name}.B")
    A_arr = _unwrap_matrix_2d(A, label=f"{name}.A")
    if B_arr.shape[1] != A_arr.shape[0]:
        raise ValueError(
            f"incompatible shapes for B @ A: B has shape {B_arr.shape} and "
            f"A has shape {A_arr.shape}"
        )
    k = int(B_arr.shape[1])
    b_min_exp, b_max_exp = _dtype_normal_exp_bounds(B_arr.dtype)
    a_min_exp, a_max_exp = _dtype_normal_exp_bounds(A_arr.dtype)
    # Keep scale / inv_scale in float64 unless both inputs are float32 and within range.
    scale_cap = 1000

    b_norms = _safe_axis_norms(B_arr, axis=0, norm=norm)
    a_norms = _safe_axis_norms(A_arr, axis=1, norm=norm)
    orig_b_dyn = _nonzero_dynamic_range(b_norms)
    orig_a_dyn = _nonzero_dynamic_range(a_norms)

    both_nz = (a_norms > 0.0) & (b_norms > 0.0)
    if np.any(both_nz):
        ref_log2 = float(
            np.median(0.5 * (np.log2(a_norms[both_nz]) + np.log2(b_norms[both_nz])))
        )
    else:
        ref_log2 = 0.0

    desired_log2 = np.zeros(k, dtype=np.float64)
    for j in range(k):
        an = float(a_norms[j])
        bn = float(b_norms[j])
        if an > 0.0 and bn > 0.0:
            desired_log2[j] = 0.5 * (math.log2(an) - math.log2(bn))
        elif an > 0.0:
            desired_log2[j] = math.log2(an) - ref_log2
        elif bn > 0.0:
            desired_log2[j] = ref_log2 - math.log2(bn)

    pair_exp_span: int | None = None
    if radix2:
        exp = np.zeros(k, dtype=np.int64)
        for j in range(k):
            kb_min, kb_max = _slice_safe_shift_bounds(
                B_arr[:, j], min_norm_exp=b_min_exp, max_norm_exp=b_max_exp
            )
            ka_min, ka_max = _slice_safe_shift_bounds(
                A_arr[j, :], min_norm_exp=a_min_exp, max_norm_exp=a_max_exp
            )
            # B[:, j] shifts by +e, A[j, :] shifts by -e.
            lo = max(kb_min, -ka_max, -scale_cap)
            hi = min(kb_max, -ka_min, scale_cap)
            des = int(round(float(desired_log2[j])))
            exp[j] = max(lo, min(hi, des)) if lo <= hi else 0
        pair_exp_span = int(np.max(exp) - np.min(exp)) if k > 0 else 0
        d = np.ldexp(1.0, exp)
        inv_d = np.ldexp(1.0, -exp)
        B_scaled = _ldexp_any(B_arr, exp[None, :])
        A_scaled = _ldexp_any(A_arr, -exp[:, None])
        B_rt = _ldexp_any(B_scaled, -exp[None, :])
        A_rt = _ldexp_any(A_scaled, exp[:, None])
    else:
        d = np.ones(k, dtype=np.float64)
        inv_d = np.ones(k, dtype=np.float64)
        for j in range(k):
            kb_min, kb_max = _slice_safe_shift_bounds(
                B_arr[:, j], min_norm_exp=b_min_exp, max_norm_exp=b_max_exp
            )
            ka_min, ka_max = _slice_safe_shift_bounds(
                A_arr[j, :], min_norm_exp=a_min_exp, max_norm_exp=a_max_exp
            )
            lo_e = max(kb_min, -ka_max, -scale_cap) + 1
            hi_e = min(kb_max, -ka_min, scale_cap) - 1
            clamped = (
                max(float(lo_e), min(float(hi_e), float(desired_log2[j])))
                if lo_e <= hi_e
                else 0.0
            )
            d_val = math.pow(2.0, clamped)
            inv_val = math.pow(2.0, -clamped)
            d[j] = d_val
            inv_d[j] = inv_val
        B_scaled = _divided(B_arr, np.ones(B_arr.shape[0]), inv_d, label=f"{name}.B")
        A_scaled = _divided(
            A_arr, d, np.ones(A_arr.shape[1]), label=f"{name}.A"
        )
        B_rt = (B_scaled * inv_d[None, :]).astype(B_arr.dtype, copy=False)
        A_rt = (A_scaled * d[:, None]).astype(A_arr.dtype, copy=False)

    if not (np.all(np.isfinite(B_scaled)) and np.all(np.isfinite(A_scaled))):
        raise DerivationRefusal(
            f"equilibrate_operator_pair({name!r}) produced non-finite scaled entries"
        )
    if not (np.all(np.isfinite(B_rt)) and np.all(np.isfinite(A_rt))):
        raise DerivationRefusal(
            f"equilibrate_operator_pair({name!r}) failed finite round-trip check"
        )

    eq_b_dyn = _nonzero_dynamic_range(_safe_axis_norms(B_scaled, axis=0, norm=norm))
    eq_a_dyn = _nonzero_dynamic_range(_safe_axis_norms(A_scaled, axis=1, norm=norm))

    prod_dt = (
        np.complex128
        if np.iscomplexobj(B_arr) or np.iscomplexobj(A_arr)
        else np.float64
    )
    orig_prod = B_arr.astype(prod_dt) @ A_arr.astype(prod_dt)
    eq_prod = B_scaled.astype(orig_prod.dtype) @ A_scaled.astype(orig_prod.dtype)
    if np.all(np.isfinite(orig_prod)) and np.all(np.isfinite(eq_prod)):
        prod_norm = float(_safe_l2_norm(orig_prod))
        diff_prod = float(_safe_l2_norm(orig_prod - eq_prod))
        comp_rel_err = (
            diff_prod / prod_norm
            if prod_norm > 0.0
            else (0.0 if diff_prod == 0.0 else math.inf)
        )
    else:
        # Original B @ A may overflow intermediate sums while B_scaled @ A_scaled is
        # finite; fall back to entry round-trip error.
        b_frob = float(_safe_l2_norm(B_arr))
        a_frob = float(_safe_l2_norm(A_arr))
        b_err = float(_safe_l2_norm(B_arr - B_rt)) / b_frob if b_frob > 0.0 else 0.0
        a_err = float(_safe_l2_norm(A_arr - A_rt)) / a_frob if a_frob > 0.0 else 0.0
        comp_rel_err = max(b_err, a_err)

    ulp_b = _max_ulp_distance(B_arr, B_rt)
    ulp_a = _max_ulp_distance(A_arr, A_rt)
    max_ulp = max(ulp_b, ulp_a)

    # Two roundings in each matrix, and one in d against 1 / inv_d.
    error_bound = (
        0.0
        if radix2
        else 2.0
        * sum(float(np.finfo(matrix.dtype).eps) for matrix in (B_arr, A_arr))
        + 4.0 * 2.0**-52
    )
    if radix2 and max_ulp != 0:
        raise DerivationRefusal(
            f"equilibrate_operator_pair({name!r}, radix2=True) failed exact 0-ULP "
            f"round-trip verification (max_scaling_ulp={max_ulp})"
        )

    prov_pair: dict[str, Any] = {
        "B_shape": B_arr.shape,
        "A_shape": A_arr.shape,
        "radix2": radix2,
        "norm": norm,
        "original_B_dynamic_range": orig_b_dyn,
        "original_A_dynamic_range": orig_a_dyn,
        "equilibrated_B_dynamic_range": eq_b_dyn,
        "equilibrated_A_dynamic_range": eq_a_dyn,
        "max_composition_rel_err": comp_rel_err,
        "max_scaling_ulp": max_ulp,
        "error_bound": error_bound,
    }
    if radix2:
        known_refs, known_fact_ids = _resolve_lanky_known_refs(
            "radix2_similarity_condition_bound",
            "radix2_diagonal_norm_bound",
            "power_of_two_keeps_digits",
            "power_of_two_moves_range",
        )
        prov_pair["lanky_known_refs"] = known_refs
        if known_fact_ids:
            prov_pair["lanky_known_fact_ids"] = known_fact_ids
        if pair_exp_span is not None:
            prov_pair["exponent_span"] = pair_exp_span
            prov_pair["condition_factor_bound_log2"] = 2 * pair_exp_span
        tier = SoundnessTier.EXACT
        cert = Fact(
            id=f"derive:equilibrate_operator_pair:{name}",
            kind="derive.exact",
            statement=(
                f"every entry of both matrices of {name!r} (B @ A) equals the "
                "floating-point product of its power of two and its scaled entry "
                f"(max_dyn {max(orig_b_dyn, orig_a_dyn):.3e} -> "
                f"{max(eq_b_dyn, eq_a_dyn):.3e})"
            ),
            status=Status.DECIDED,
            decided_by="comparison of the entries",
            provenance=prov_pair,
            owner=name,
        )
    else:
        tier = SoundnessTier.BOUNDED_APPROX
        cert = Fact(
            id=f"derive:equilibrate_operator_pair:{name}",
            kind="equilibrate-approx",
            statement=(
                f"{name!r} (B @ A) and its scaled pair differ by a relative "
                f"{comp_rel_err:.3e}, compared in floating point (max_dyn "
                f"{max(orig_b_dyn, orig_a_dyn):.3e} -> "
                f"{max(eq_b_dyn, eq_a_dyn):.3e}). The bound {error_bound:.3e} on each "
                "term B[i, j] * A[j, k] counts the roundings and is not proved here"
            ),
            status=Status.TESTED,
            decided_by="comparison of the entries",
            provenance=prov_pair,
            owner=name,
        )
    return EquilibratedOperatorPair(
        B_scaled=B_scaled,
        A_scaled=A_scaled,
        scale=d,
        inv_scale=inv_d,
        radix2=radix2,
        norm=norm,
        original_B_dynamic_range=orig_b_dyn,
        original_A_dynamic_range=orig_a_dyn,
        equilibrated_B_dynamic_range=eq_b_dyn,
        equilibrated_A_dynamic_range=eq_a_dyn,
        max_pair_dynamic_range_before=max(orig_b_dyn, orig_a_dyn),
        max_pair_dynamic_range_after=max(eq_b_dyn, eq_a_dyn),
        max_composition_rel_err=comp_rel_err,
        max_scaling_ulp=max_ulp,
        tier=tier,
        certificate=cert,
        error_bound=error_bound,
    )


def _make_equilibrated_pair_kernel(eq: EquilibratedOperatorPair) -> Any:
    """Build an ISL-verified two-stage equilibrated kernel ``B_eq @ (A_eq @ x)``."""
    from loopty import Arr, Complex, Fin, Real, kernel, local, reduce_sum, table

    m, k = eq.B_scaled.shape
    _, n = eq.A_scaled.shape
    is_cpx = np.iscomplexobj(eq.B_scaled) or np.iscomplexobj(eq.A_scaled)
    elem_sort = Complex if is_cpx else Real
    tbl_dtype = np.complex128 if is_cpx else np.float64

    A_EQ = table(np.asarray(eq.A_scaled, dtype=tbl_dtype), dtype=tbl_dtype)
    B_EQ = table(np.asarray(eq.B_scaled, dtype=tbl_dtype), dtype=tbl_dtype)

    def equilibrated_operator_pair(x, y):
        tmp = local(Fin[k], elem_sort)
        for j in Fin.loop(k):
            tmp[j] = reduce_sum(A_EQ[j, c] * x[c] for c in Fin.loop(n))
        for i in Fin.loop(m):
            y[i] = reduce_sum(B_EQ[i, j] * tmp[j] for j in Fin.loop(k))

    equilibrated_operator_pair.__annotations__ = {
        "x": Arr[Fin[n], elem_sort],
        "y": Arr[Fin[m], elem_sort],
    }
    return kernel(equilibrated_operator_pair)


def _make_equilibrated_single_kernel(eq: EquilibratedOperator) -> Any:
    """Build an ISL-verified equilibrated matvec kernel for a single operator ``A``."""
    from loopty import Arr, Complex, Fin, Real, kernel, local, reduce_sum, table

    m, n = eq.scaled.shape
    is_cpx = np.iscomplexobj(eq.scaled)
    elem_sort = Complex if is_cpx else Real
    tbl_dtype = np.complex128 if is_cpx else np.float64

    A_EQ = table(np.asarray(eq.scaled, dtype=tbl_dtype), dtype=tbl_dtype)
    if eq.axis == "col":
        S_COL = table(np.asarray(eq.scale, dtype=np.float64), dtype=np.float64)

        def equilibrated_col_matvec(x, y):
            xs = local(Fin[n], elem_sort)
            for j in Fin.loop(n):
                xs[j] = S_COL[j] * x[j]
            for i in Fin.loop(m):
                y[i] = reduce_sum(A_EQ[i, j] * xs[j] for j in Fin.loop(n))

        equilibrated_col_matvec.__annotations__ = {
            "x": Arr[Fin[n], elem_sort],
            "y": Arr[Fin[m], elem_sort],
        }
        return kernel(equilibrated_col_matvec)

    if eq.axis == "row":
        S_ROW = table(np.asarray(eq.scale, dtype=np.float64), dtype=np.float64)

        def equilibrated_row_matvec(x, y):
            for i in Fin.loop(m):
                y[i] = S_ROW[i] * reduce_sum(A_EQ[i, j] * x[j] for j in Fin.loop(n))

        equilibrated_row_matvec.__annotations__ = {
            "x": Arr[Fin[n], elem_sort],
            "y": Arr[Fin[m], elem_sort],
        }
        return kernel(equilibrated_row_matvec)

    assert eq.row_scale is not None and eq.col_scale is not None
    row_tbl = table(np.asarray(eq.row_scale, dtype=np.float64), dtype=np.float64)
    col_tbl = table(np.asarray(eq.col_scale, dtype=np.float64), dtype=np.float64)

    def equilibrated_both_matvec(x, y):
        xs = local(Fin[n], elem_sort)
        for j in Fin.loop(n):
            xs[j] = col_tbl[j] * x[j]
        for i in Fin.loop(m):
            y[i] = row_tbl[i] * reduce_sum(A_EQ[i, j] * xs[j] for j in Fin.loop(n))

    equilibrated_both_matvec.__annotations__ = {
        "x": Arr[Fin[n], elem_sort],
        "y": Arr[Fin[m], elem_sort],
    }
    return kernel(equilibrated_both_matvec)


def equilibrate(
    kernel_or_term: Any = None,
    *,
    target: Any = None,
    matrix: Any = None,
    pair: tuple[Any, Any] | None = None,
    B: Any = None,
    A: Any = None,
    axis: Literal["col", "row", "both"] = "col",
    radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2",
    name: str | None = None,
) -> DerivedResult:
    """Derive a diagonally equilibrated Loopty kernel.

    Supports three modes:
    1. **In-place table equilibration** (when ``kernel_or_term`` is given):
       rewrites the reads of a 2D floating constant :class:`~loopty.ir.table.Table`
       ``W`` in-place using ``W_eq`` and exact diagonal scale table(s),
       preserving all surrounding expressions and the kernel's exact signature.
    2. **Standalone two-stage operator pair synthesis**
       (``kernel_or_term=None`` with ``pair=(B, A)`` or ``B=..., A=...``):
       equilibrates ``B @ A = (B @ diag(d)) @ (diag(1/d) @ A)`` via
       :func:`equilibrate_operator_pair` and emits a two-stage kernel.
    3. **Standalone single operator synthesis**
       (``kernel_or_term=None`` with ``matrix=A``):
       equilibrates ``A`` via :func:`equilibrate_operator` and emits a
       equilibrated matvec kernel.

    Refuses if both ``kernel_or_term`` and an external ``matrix`` / ``pair``
    are supplied, since replacing an existing kernel with an unrelated matrix
    kernel would silently discard the input kernel's computation.
    """
    from loopty.derive._core import DerivationRefusal, SoundnessTier

    if pair is not None:
        B_mat, A_mat = pair
    elif B is not None and A is not None:
        B_mat, A_mat = B, A
    else:
        B_mat, A_mat = None, None

    if kernel_or_term is not None and (
        matrix is not None or (B_mat is not None and A_mat is not None)
    ):
        raise DerivationRefusal(
            "equilibrate() refuses to replace an existing kernel with an external "
            "`matrix` or `pair` (that would discard the kernel's body). Either "
            "embed the operator as a loopty.table inside the kernel and omit "
            "`matrix`/`pair`, or call standalone equilibrate(matrix=...) / "
            "equilibrate(pair=(B, A)) with kernel_or_term=None."
        )

    if B_mat is not None and A_mat is not None:
        label = name or _resolve_target_name(target) or "operator_pair"
        eq_pair = equilibrate_operator_pair(
            B_mat, A_mat, radix2=radix2, norm=norm, name=label
        )
        knl = _make_equilibrated_pair_kernel(eq_pair)
        is_exact = eq_pair.tier is SoundnessTier.EXACT
        higham = {
            "mode": "pair",
            "radix2": radix2,
            "norm": norm,
            "error_mode": "rel",
            "original_B_dynamic_range": eq_pair.original_B_dynamic_range,
            "original_A_dynamic_range": eq_pair.original_A_dynamic_range,
            "equilibrated_B_dynamic_range": eq_pair.equilibrated_B_dynamic_range,
            "equilibrated_A_dynamic_range": eq_pair.equilibrated_A_dynamic_range,
            "max_pair_dynamic_range_before": eq_pair.max_pair_dynamic_range_before,
            "max_pair_dynamic_range_after": eq_pair.max_pair_dynamic_range_after,
            "max_composition_rel_err": eq_pair.max_composition_rel_err,
            "max_scaling_ulp": eq_pair.max_scaling_ulp,
            "equilibrated": eq_pair,
        }
        return _verify_and_wrap(
            knl.term,
            None,
            name="equilibrate",
            tier="exact" if is_exact else "bounded_approx",
            max_error_bound=eq_pair.error_bound,
            higham_report=higham,
            statement=(
                f"{knl.term.name} multiplies by the scaled entries and their scales"
            ),
            claims=(eq_pair.certificate,),
            not_compared=_ENTRIES_ONLY,
            provenance=dict(eq_pair.certificate.provenance),
            notes=eq_pair.summary(),
            same_loops=False,
            lanky_known_refs=eq_pair.certificate.provenance.get(
                "lanky_known_refs", ()
            ),
        )

    if matrix is not None:
        label = name or _resolve_target_name(target) or "operator"
        eq_single = equilibrate_operator(
            matrix, axis=axis, radix2=radix2, norm=norm, name=label
        )
        knl = _make_equilibrated_single_kernel(eq_single)
        is_exact = eq_single.tier is SoundnessTier.EXACT
        higham = {
            "mode": "single",
            "axis": axis,
            "radix2": radix2,
            "norm": norm,
            "error_mode": "rel",
            "original_dynamic_range": eq_single.original_dynamic_range,
            "equilibrated_dynamic_range": eq_single.equilibrated_dynamic_range,
            "max_reconstruction_rel_err": eq_single.max_reconstruction_rel_err,
            "max_reconstruction_ulp": eq_single.max_reconstruction_ulp,
            "equilibrated": eq_single,
        }
        return _verify_and_wrap(
            knl.term,
            None,
            name="equilibrate",
            tier="exact" if is_exact else "bounded_approx",
            max_error_bound=eq_single.error_bound,
            higham_report=higham,
            statement=(
                f"{knl.term.name} multiplies by the scaled entries and their scales"
            ),
            claims=(eq_single.certificate,),
            not_compared=_ENTRIES_ONLY,
            provenance=dict(eq_single.certificate.provenance),
            notes=eq_single.summary(),
            same_loops=False,
            lanky_known_refs=eq_single.certificate.provenance.get(
                "lanky_known_refs", ()
            ),
        )

    # In-place table equilibration on kernel_or_term
    if kernel_or_term is None:
        raise DerivationError(
            "equilibrate() requires a kernel with a 2D constant Table, "
            "`matrix=A`, or `pair=(B, A)`"
        )
    import pymbolic.primitives as prim

    from loopty.ir.table import Table, table

    term, origin = _resolve_term(kernel_or_term)
    target_name = _resolve_target_name(target)

    candidates: list[tuple[str, Any]] = [
        (tname, tval)
        for tname, tval in term.tables
        if isinstance(tval, Table)
        and tval.ndim == 2
        and tval.dtype.kind in ("f", "c")
    ]
    if target_name is not None:
        matched = [(n_, v_) for n_, v_ in candidates if n_ == target_name]
        if not matched:
            raise DerivationRefusal(
                f"equilibrate() found no 2D floating constant table named "
                f"{target_name!r} in {term.name!r} (available: "
                f"{[n_ for n_, _ in candidates]})"
            )
        tbl_name, tbl_obj = matched[0]
    elif len(candidates) == 1:
        tbl_name, tbl_obj = candidates[0]
    elif len(candidates) == 0:
        raise DerivationRefusal(
            f"equilibrate() found no 2D floating constant table in {term.name!r}; "
            "embed the operator as a loopty.table or call standalone "
            "equilibrate(matrix=...) / equilibrate(pair=(B, A))"
        )
    else:
        raise DerivationRefusal(
            f"equilibrate() found multiple 2D constant tables in {term.name!r}: "
            f"{[n_ for n_, _ in candidates]}; pass `target=<table_name>`"
        )

    eq_tbl = equilibrate_operator(
        tbl_obj.values,
        axis=axis,
        radix2=radix2,
        norm=norm,
        name=name or tbl_name,
    )
    used_names = _all_term_names(term)
    eq_tbl_name = _fresh_name(used_names, f"{tbl_name}_eq")
    used_names.add(eq_tbl_name)

    real_dtype = tbl_obj.dtype.type(0).real.dtype
    extra_tables: list[tuple[str, Table]] = [
        (eq_tbl_name, table(eq_tbl.scaled, dtype=tbl_obj.dtype))
    ]
    row_s_name: str | None = None
    col_s_name: str | None = None
    if eq_tbl.row_scale is not None:
        row_s_name = _fresh_name(used_names, f"{tbl_name}_row_scale")
        used_names.add(row_s_name)
        extra_tables.append(
            (row_s_name, table(eq_tbl.row_scale, dtype=real_dtype))
        )
    if eq_tbl.col_scale is not None:
        col_s_name = _fresh_name(used_names, f"{tbl_name}_col_scale")
        used_names.add(col_s_name)
        extra_tables.append(
            (col_s_name, table(eq_tbl.col_scale, dtype=real_dtype))
        )

    def _is_target_table_read(node: Any) -> bool:
        return (
            isinstance(node, prim.Subscript)
            and isinstance(node.aggregate, prim.Variable)
            and node.aggregate.name == tbl_name
            and isinstance(node.index, tuple)
            and len(node.index) == 2
        )

    rewrote_reads = 0

    def _rewrite_expr(node: Any) -> Any:
        nonlocal rewrote_reads
        if _is_target_table_read(node):
            rewrote_reads += 1
            idx0, idx1 = node.index
            res_expr: Any = _make_sub(eq_tbl_name, (idx0, idx1))
            if col_s_name is not None:
                res_expr = _make_mul(res_expr, _make_sub(col_s_name, idx1))
            if row_s_name is not None:
                res_expr = _make_mul(_make_sub(row_s_name, idx0), res_expr)
            return res_expr
        if isinstance(node, prim.Product):
            tbl_pos = next(
                (i for i, ch in enumerate(node.children) if _is_target_table_read(ch)),
                None,
            )
            if tbl_pos is not None and len(node.children) == 2:
                rewrote_reads += 1
                other = _rewrite_expr(node.children[1 - tbl_pos])
                tbl_child = node.children[tbl_pos]
                assert isinstance(tbl_child, prim.Subscript)
                assert isinstance(tbl_child.index, tuple) and len(tbl_child.index) == 2
                idx0, idx1 = tbl_child.index
                eq_read = _make_sub(eq_tbl_name, (idx0, idx1))
                scaled_other = (
                    _make_mul(_make_sub(col_s_name, idx1), other)
                    if col_s_name is not None
                    else other
                )
                prod = _make_mul(eq_read, scaled_other)
                if row_s_name is not None:
                    prod = _make_mul(_make_sub(row_s_name, idx0), prod)
                return prod
        return _rebuild_children(node, _rewrite_expr)

    new_stmts = [
        dataclasses.replace(
            st,
            expr=_rewrite_expr(st.expr),
            lets=tuple(_rewrite_expr(let) for let in st.lets),
        )
        for st in term.stmts
    ]
    if rewrote_reads == 0:
        raise DerivationRefusal(
            f"equilibrate({tbl_name!r}) found no 2D subscript reads of table "
            f"{tbl_name!r} in {term.name!r}"
        )
    new_tables = [
        *(pair_t for pair_t in term.tables if pair_t[0] != tbl_name),
        *extra_tables,
    ]
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_equilibrated",
        stmts=new_stmts,
        tables=new_tables,
    )
    _refuse_reads_left(new_term, tbl_name, "equilibrate")
    is_exact = eq_tbl.tier is SoundnessTier.EXACT
    higham = {
        "mode": "table_rewrite",
        "table": tbl_name,
        "equilibrated_table": eq_tbl_name,
        "axis": axis,
        "radix2": radix2,
        "norm": norm,
        "error_mode": "rel",
        "original_dynamic_range": eq_tbl.original_dynamic_range,
        "equilibrated_dynamic_range": eq_tbl.equilibrated_dynamic_range,
        "max_reconstruction_rel_err": eq_tbl.max_reconstruction_rel_err,
        "max_reconstruction_ulp": eq_tbl.max_reconstruction_ulp,
        "equilibrated": eq_tbl,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"equilibrate({tbl_name})",
        tier="exact" if is_exact else "bounded_approx",
        max_error_bound=eq_tbl.error_bound,
        higham_report=higham,
        statement=(
            f"{new_term.name} reads the scaled table and its scales, and computes "
            f"what {term.name} does"
        ),
        claims=(eq_tbl.certificate,),
        provenance=dict(eq_tbl.certificate.provenance),
        notes=eq_tbl.summary(),
        same_loops=False,
        lanky_known_refs=eq_tbl.certificate.provenance.get("lanky_known_refs", ()),
    )


# ---------------------------------------------------------------------------
# Registry for zero-conflict Derivation wiring
# ---------------------------------------------------------------------------

DERIVE_METHODS: dict[str, Callable[..., DerivedResult]] = {
    "compensated_sum": compensated_sum,
    "compensated_dot": compensated_dot,
    "kahan_diff_of_products": kahan_diff_of_products,
    "cancellation_rescue": cancellation_rescue,
    "cody_waite": cody_waite,
    "double_double": double_double,
    "equilibrate": equilibrate,
    "ozaki_slice": ozaki_slice,
}
