"""Centralized adapter layer between Loopty's ``islpy`` objects and Loopy's APIs.

Every crossing between Loopty's internal ``islpy`` representation and Loopy's
``loopy.symbolic`` / ``loopy.isl_helpers`` functions goes through this module so
the same code runs transparently on both ``loopy 2025.2`` (``islpy`` domains,
with ``islpy 2025.2.5`` or ``2026.1``) and ``loopy main`` (``namedisl`` domains)
with zero ``DeprecationWarning``s.

Heavy imports (``islpy``, ``loopy``, ``loopty.verify.named``) remain lazy so importing
this module never breaks Loopty's zero-heavy-import startup boundary.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import Any

__all__ = [
    "access_map",
    "aff_from_expr",
    "aff_to_expr",
    "as_isl",
    "as_isl_set",
    "condition_to_set",
    "constraint_to_cond_expr",
    "domains_of",
    "find_dim_by_name",
    "guarded_domain",
    "intersect_params",
    "is_named",
    "pw_aff_to_expr",
    "set_to_cond_expr",
    "static_max_int",
    "static_max_of_pw_aff",
    "static_min_int",
    "static_min_of_pw_aff",
    "to_named",
    "to_named_set",
    "with_domains",
]


def is_named(obj: Any) -> bool:
    """Whether ``obj`` is a ``namedisl`` object."""
    from loopty.verify.named import is_named as _is_named

    return _is_named(obj)


def to_named(obj: Any) -> Any:
    """Convert an ``islpy`` object to what the installed Loopy accepts."""
    from loopty.verify.named import to_named as _to_named

    return _to_named(obj)


def to_named_set(obj: Any) -> Any:
    """Convert an ``islpy`` set or basic set to Loopy's domain set type."""
    from loopty.verify.named import to_named_set as _to_named_set

    return _to_named_set(obj)


def as_isl(obj: Any) -> Any:
    """Unwrap a ``namedisl`` object to ``islpy`` (identity on ``islpy``)."""
    from loopty.verify.named import as_isl as _as_isl

    return _as_isl(obj)


def as_isl_set(obj: Any) -> Any:
    """Unwrap ``obj`` as an ``islpy.Set`` (converting ``BasicSet`` via ``to_set``)."""
    from loopty.verify.named import as_isl_set as _as_isl_set

    return _as_isl_set(obj)


def domains_of(entry: Any) -> list[Any]:
    """Return a Loopy kernel's domains as ``islpy`` objects."""
    from loopty.verify.named import domains_of as _domains_of

    return _domains_of(entry)


def with_domains(entry: Any, new: Iterable[Any], **changes: Any) -> Any:
    """Return ``entry`` with ``new`` domains converted for the installed Loopy."""
    from loopty.verify.named import with_domains as _with_domains

    return _with_domains(entry, new, **changes)


def guarded_domain(
    entry: Any, inames: Iterable[str], predicates: Sequence[Any]
) -> Any:
    """Return the points of ``inames`` satisfying ``predicates`` and assumptions."""
    from loopty.verify.named import guarded_domain as _guarded_domain

    return _guarded_domain(entry, inames, predicates)


def condition_to_set(domain: Any, expr: Any) -> Any:
    """Convert a pymbolic condition ``expr`` to a set over ``domain``."""
    from loopty.verify.named import condition_to_set as _condition_to_set

    return _condition_to_set(domain, expr)


def aff_from_expr(space: Any, expr: Any, *, guarded: bool = False) -> Any:
    """Convert a pymbolic expression to an ``islpy.Aff`` over ``space``."""
    from loopty.backends.lower import _plain
    from loopty.verify.named import aff_from_expr as _aff_from_expr

    return _aff_from_expr(space, _plain(expr), guarded=guarded)


def find_dim_by_name(obj: Any, dim_type: Any, name: str) -> int:
    """Version-safe ``find_dim_by_name`` avoiding ``BasicSet`` deprecations.

    In ``islpy >= 2026.1``, calling ``find_dim_by_name`` directly on a
    ``BasicSet`` emits a ``DeprecationWarning``. Querying the object's
    ``Space`` works identically on ``islpy 2025.2.5``, ``2026.1``, and
    ``namedisl`` objects.
    """
    import islpy as isl

    raw = as_isl(obj)
    space = raw if isinstance(raw, isl.Space) else raw.get_space()
    return int(space.find_dim_by_name(dim_type, name))


def intersect_params(domain: Any, params: Any) -> Any:
    """Intersect ``domain`` with parameter constraints ``params`` as an ``isl.Set``.

    Handles both ``BasicSet``/``Set`` and 0-dim tuple assumptions returned by
    ``namedisl`` by aligning parameter spaces before calling
    ``intersect_params``.
    """
    import islpy as isl

    d_set = as_isl_set(domain)
    p_set = as_isl_set(params).params()
    d_aligned, p_aligned = isl.align_two(d_set, p_set)
    return d_aligned.intersect_params(p_aligned)


def _as_named_pw_aff(pw_aff: Any) -> Any:
    """Normalize an ``Aff`` or ``PwAff`` (``islpy`` or ``namedisl``) for Loopy."""
    import islpy as isl

    raw = as_isl(pw_aff)
    if isinstance(raw, isl.Aff):
        return to_named(isl.PwAff.from_aff(raw))
    if is_named(pw_aff):
        return pw_aff
    return to_named(raw)


def pw_aff_to_expr(pw_aff: Any, *, int_ok: bool = False) -> Any:
    """Convert an ``islpy`` or ``namedisl`` ``PwAff`` (or ``Aff``) to an expr."""
    from loopy.symbolic import pw_aff_to_expr as _pw_aff_to_expr

    named = _as_named_pw_aff(pw_aff)
    if int_ok:
        return _pw_aff_to_expr(named, int_ok=True)
    return _pw_aff_to_expr(named)


def aff_to_expr(aff: Any) -> Any:
    """Convert an ``islpy`` or ``namedisl`` ``Aff`` to a pymbolic expression."""
    from loopy.symbolic import aff_to_expr as _aff_to_expr

    named = aff if is_named(aff) else to_named(aff)
    return _aff_to_expr(named)


def constraint_to_cond_expr(constraint: Any) -> Any:
    """Convert an ``islpy`` or ``namedisl`` ``Constraint`` to a pymbolic condition."""
    from loopy.symbolic import constraint_to_cond_expr as _constraint_to_cond_expr

    named = constraint if is_named(constraint) else to_named(constraint)
    return _constraint_to_cond_expr(named)


def set_to_cond_expr(isl_set: Any) -> Any:
    """Convert an ``islpy``/``namedisl`` ``Set`` or ``BasicSet`` to a condition.

    Explicitly promotes ``isl.BasicSet`` via ``.to_set()`` so ``islpy >= 2026.1``
    never emits an implicit-conversion ``DeprecationWarning``.
    """
    from loopy.symbolic import set_to_cond_expr as _set_to_cond_expr

    normalized = to_named_set(as_isl_set(isl_set))
    return _set_to_cond_expr(normalized)


def access_map(
    domain: Any,
    subscript: tuple[Any, ...],
    *,
    assumptions: Any = None,
    shape: Any = None,
    allowed_constant_names: Collection[str] | None = None,
) -> Any:
    """Build Loopy's access map over ``domain`` and return it as an ``islpy.Map``."""
    from loopy.symbolic import get_access_map as _get_access_map

    named_dom = (
        to_named_set(domain) if is_named(domain) else to_named_set(as_isl_set(domain))
    )
    kwargs: dict[str, Any] = {}
    if assumptions is not None:
        kwargs["assumptions"] = (
            to_named_set(assumptions)
            if is_named(assumptions)
            else to_named_set(as_isl_set(assumptions))
        )
    if shape is not None:
        kwargs["shape"] = shape
    if allowed_constant_names is not None:
        kwargs["allowed_constant_names"] = allowed_constant_names
    return as_isl(_get_access_map(named_dom, subscript, **kwargs))


def static_max_of_pw_aff(
    pw_aff: Any,
    *,
    constants_only: bool = False,
    context: Any = None,
) -> Any:
    """Compute Loopy's static maximum of ``pw_aff``, returning an ``islpy`` object."""
    from loopy.isl_helpers import static_max_of_pw_aff as _static_max_of_pw_aff

    named = _as_named_pw_aff(pw_aff)
    if context is not None:
        named_ctx = (
            to_named_set(context)
            if is_named(context)
            else to_named_set(as_isl_set(context))
        )
        return as_isl(
            _static_max_of_pw_aff(
                named, constants_only=constants_only, context=named_ctx
            )
        )
    return as_isl(_static_max_of_pw_aff(named, constants_only=constants_only))


def static_min_of_pw_aff(
    pw_aff: Any,
    *,
    constants_only: bool = False,
    context: Any = None,
) -> Any:
    """Compute Loopy's static minimum of ``pw_aff``, returning an ``islpy`` object."""
    from loopy.isl_helpers import static_min_of_pw_aff as _static_min_of_pw_aff

    named = _as_named_pw_aff(pw_aff)
    if context is not None:
        named_ctx = (
            to_named_set(context)
            if is_named(context)
            else to_named_set(as_isl_set(context))
        )
        return as_isl(
            _static_min_of_pw_aff(
                named, constants_only=constants_only, context=named_ctx
            )
        )
    return as_isl(_static_min_of_pw_aff(named, constants_only=constants_only))


def _aff_to_const_int(val: Any) -> int | None:
    """Extract a Python ``int`` from a constant ``Aff``/``PwAff``, or ``None``."""
    if isinstance(val, int):
        return val
    raw = as_isl(val)
    if hasattr(raw, "is_cst") and raw.is_cst():
        if hasattr(raw, "get_constant_val"):
            cval = raw.get_constant_val()
            if cval.is_int():
                return int(cval.to_python())
        if hasattr(raw, "as_aff"):
            cval = raw.as_aff().get_constant_val()
            if cval.is_int():
                return int(cval.to_python())
    return None


def static_max_int(pw_aff: Any, *, context: Any = None) -> int | None:
    """Return the constant integer static maximum of ``pw_aff``, or ``None``."""
    try:
        res = static_max_of_pw_aff(pw_aff, constants_only=True, context=context)
    except Exception:  # noqa: BLE001
        return None
    return _aff_to_const_int(res)


def static_min_int(pw_aff: Any, *, context: Any = None) -> int | None:
    """Return the constant integer static minimum of ``pw_aff``, or ``None``."""
    try:
        res = static_min_of_pw_aff(pw_aff, constants_only=True, context=context)
    except Exception:  # noqa: BLE001
        return None
    return _aff_to_const_int(res)
