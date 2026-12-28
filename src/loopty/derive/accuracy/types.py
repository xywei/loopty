"""Shared types, library primitives, and Term IR helpers for accuracy rescues."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal, NamedTuple

import numpy as np

from loopty.derive._evidence import Checked
from loopty.ir.library import library
from loopty.schedule.batch_lift import TermKernel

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
    from loopty.ir.expr import EXPR_NODE_TYPES

    return isinstance(val, EXPR_NODE_TYPES)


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

    from loopty.ir.expr import ADD_TYPES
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
    if isinstance(extent, ADD_TYPES) and len(extent.children) == 2:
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
    from lanky.ir import Subscript, Var

    return Subscript(Var(name), sub_idx)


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
    from lanky.ir import (
        Abs,
        Add,
        Call,
        Comparison,
        Power,
        Product,
        Quotient,
        Subscript,
    )

    from loopty.ir.expr import (
        ADD_TYPES,
        BITWISE_AND_TYPES,
        BITWISE_NOT_TYPES,
        BITWISE_OR_TYPES,
        BITWISE_XOR_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LEFT_SHIFT_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        RIGHT_SHIFT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Difference, ExplicitProduct, FiberSelector, Reduction

    if node is None or isinstance(
        node, bool | int | float | complex | str | np.generic
    ):
        return node
    if isinstance(node, tuple):
        return tuple(map_fn(x) for x in node)
    if isinstance(node, VAR_TYPES):
        return node
    if isinstance(node, SUBSCRIPT_TYPES):
        return Subscript(map_fn(node.aggregate), map_fn(node.index))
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
        ADD_TYPES
        | PRODUCT_TYPES
        | LOGICAL_AND_TYPES
        | LOGICAL_OR_TYPES
        | BITWISE_AND_TYPES
        | BITWISE_OR_TYPES
        | BITWISE_XOR_TYPES,
    ):
        return type(node)(tuple(map_fn(c) for c in node.children))
    if isinstance(node, Quotient):
        return Quotient(map_fn(node.numerator), map_fn(node.denominator))
    if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
        return type(node)(map_fn(node.numerator), map_fn(node.denominator))
    if isinstance(node, POWER_TYPES):
        return Power(map_fn(node.base), map_fn(node.exponent))
    if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        return type(node)(map_fn(node.shiftee), map_fn(node.shift))
    if isinstance(node, Comparison):
        return Comparison(map_fn(node.left), node.operator, map_fn(node.right))
    if isinstance(node, COMPARISON_TYPES):
        return Comparison(map_fn(node.left), node.operator, map_fn(node.right))
    if isinstance(node, FiberSelector):
        return FiberSelector(
            map_fn(node.condition), map_fn(node.then), map_fn(node.else_)
        )
    if isinstance(node, IF_TYPES):
        return type(node)(map_fn(node.condition), map_fn(node.then), map_fn(node.else_))
    if isinstance(node, Abs):
        return Abs(map_fn(node.operand))
    if isinstance(node, Call):
        return Call(node.function, tuple(map_fn(p) for p in node.parameters))
    if isinstance(node, CALL_TYPES):
        return Call(node.function, tuple(map_fn(p) for p in node.parameters))
    if isinstance(node, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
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
    from loopty.ir.expr import CALL_TYPES

    if not isinstance(node, CALL_TYPES):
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
    from loopty.ir.expr import PRODUCT_TYPES

    if isinstance(node, int | float | np.integer | np.floating) and not isinstance(
        node, bool
    ):
        if float(node) < 0:
            return -node
        return None
    if isinstance(node, PRODUCT_TYPES) and node.children:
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
    from loopty.ir.expr import ADD_TYPES
    from loopty.ir.term import subtracted

    if not isinstance(node, ADD_TYPES):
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
    from loopty.ir.expr import PRODUCT_TYPES

    if isinstance(node, PRODUCT_TYPES):
        out: list[Any] = []
        for child in node.children:
            out.extend(_split_product_factors(child))
        return out
    return [node]


def _is_square_of(node: Any) -> Any | None:
    """Return ``u`` if ``node`` is ``u * u`` or ``u ** 2``."""
    from loopty.ir.expr import (
        POWER_TYPES,
        PRODUCT_TYPES,
    )

    if isinstance(node, POWER_TYPES) and _is_const_number(node.exponent, 2.0):
        return node.base
    if _is_call(node, "pow", "ipow") and len(node.parameters) == 2:
        if _is_const_number(node.parameters[1], 2.0):
            return node.parameters[0]
    if isinstance(node, PRODUCT_TYPES) and len(node.children) == 2:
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



def _split_dot_factors(expr: Any) -> tuple[Any, Any] | None:
    """Split a product expression ``a * b`` into two factors ``(a, b)``."""
    from lanky.terms import Product

    from loopty.ir.expr import PRODUCT_TYPES

    if isinstance(expr, PRODUCT_TYPES) and len(expr.children) >= 2:
        if len(expr.children) == 2:
            return expr.children[0], expr.children[1]
        return expr.children[0], Product(expr.children[1:])
    return None
