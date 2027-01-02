"""Error classes, workgroup helpers, source-location, and formatting helpers."""

from __future__ import annotations

import contextvars
import functools
import os
import re
import sys
import sysconfig
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim

from loopty import _lazy_module
from loopty.ir.handles import statement_names
from loopty.ir.source import Named, as_spelled, instances_text
from loopty.verify.isl_quota import QUOTA_FIX_HINT, isl_quota

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.ir.term import Stmt, Term
    from loopty.schedule import Schedule, _Dep
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
from loopty.ir.expr import (
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    LOGICAL_AND_TYPES,
    VAR_TYPES,
)

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")

@dataclass(frozen=True)
class _WorkgroupPlan:
    """Deferred adaptive OpenCL work-group packing plan attached to a Schedule."""

    base: Schedule
    loops: tuple[Any, ...]
    prefer_inner: bool = True
    fallback: str = "shrink"
    device: Any = None
    target_wg: int | None = None


def _resolve_device_object(device: Any) -> Any:
    """Extract an OpenCL device-like object from a Device, Queue, or Context."""
    if device is None or isinstance(device, str):
        return None
    if hasattr(device, "device"):
        return device.device
    if hasattr(device, "devices") and device.devices:
        return device.devices[0]
    return device


def _is_cpu_device(device: Any) -> bool:
    """Whether ``device`` represents an OpenCL CPU device or ``"cpu"``."""
    if device == "cpu":
        return True
    resolved = _resolve_device_object(device)
    if resolved is None:
        return False
    dev_type = getattr(resolved, "type", 0)
    # OpenCL CL_DEVICE_TYPE_CPU == 2, CL_DEVICE_TYPE_GPU == 4
    return isinstance(dev_type, int) and bool(dev_type & 2) and not bool(dev_type & 4)


def _prev_pow2(n: int) -> int:
    """Largest power of two ``<= n`` (at least 1)."""
    if n <= 1:
        return 1
    return 1 << (n.bit_length() - 1)


def _clamp_2d_tile(
    tile: tuple[int, int], device: Any, *, prefer_inner: bool = True
) -> tuple[int, int]:
    """Clamp a concrete ``(in_wg, out_wg)`` tile to ``device`` work-group limits."""
    in_wg, out_wg = max(1, int(tile[0])), max(1, int(tile[1]))
    resolved = _resolve_device_object(device)
    if resolved is None:
        return (in_wg, out_wg)
    max_wg = getattr(resolved, "max_work_group_size", None)
    if not (isinstance(max_wg, int) and max_wg >= 1):
        max_wg = None
    if max_wg is not None and max_wg <= 1:
        return (1, 1)
    max_items = getattr(resolved, "max_work_item_sizes", None)
    max_l0: int | None = None
    max_l1: int | None = None
    if isinstance(max_items, Sequence) and not isinstance(max_items, str | bytes):
        if len(max_items) >= 1 and isinstance(max_items[0], int):
            max_l0 = max(1, int(max_items[0]))
        if len(max_items) >= 2 and isinstance(max_items[1], int):
            max_l1 = max(1, int(max_items[1]))
    if prefer_inner:
        if max_l0 is not None and in_wg > max_l0:
            in_wg = _prev_pow2(max_l0)
        out_lim = max_l0 if in_wg == 1 else max_l1
        if out_lim is not None and out_wg > out_lim:
            out_wg = _prev_pow2(out_lim)
    else:
        if max_l0 is not None and out_wg > max_l0:
            out_wg = _prev_pow2(max_l0)
        in_lim = max_l0 if out_wg == 1 else max_l1
        if in_lim is not None and in_wg > in_lim:
            in_wg = _prev_pow2(in_lim)
    if max_wg is not None and in_wg * out_wg > max_wg:
        if prefer_inner:
            if out_wg > 1:
                budget = max_wg // in_wg
                out_wg = _prev_pow2(budget) if budget >= 2 else 1
            if in_wg * out_wg > max_wg and in_wg > 1:
                budget = max_wg // out_wg
                in_wg = _prev_pow2(budget) if budget >= 2 else 1
        else:
            if in_wg > 1:
                budget = max_wg // out_wg
                in_wg = _prev_pow2(budget) if budget >= 2 else 1
            if in_wg * out_wg > max_wg and out_wg > 1:
                budget = max_wg // in_wg
                out_wg = _prev_pow2(budget) if budget >= 2 else 1
    return (in_wg, out_wg)


def _apply_wg_tile(
    base: Schedule,
    loops: tuple[Any, ...],
    tile: tuple[int, int],
    *,
    prefer_inner: bool = True,
) -> Schedule:
    """Apply concrete ``(in_wg, out_wg)`` work-group packing onto ``base``."""
    in_wg, out_wg = int(tile[0]), int(tile[1])
    if len(loops) == 1:
        (outer,) = loops
        if out_wg <= 1:
            return base.on_groups(outer)
        return (
            base.split(outer, out_wg)
            .on_groups(outer.outer, axis=0)
            .on_items(outer.inner, axis=0)
        )
    outer, inner = loops
    if in_wg <= 1 and out_wg <= 1:
        return base.on_groups(outer)
    if in_wg <= 1 and out_wg > 1:
        return (
            base.split(outer, out_wg)
            .on_groups(outer.outer, axis=0)
            .on_items(outer.inner, axis=0)
        )
    if in_wg > 1 and out_wg <= 1:
        if prefer_inner:
            return (
                base.split(inner, in_wg)
                .on_groups(inner.outer, axis=0)
                .on_groups(outer, axis=1)
                .on_items(inner.inner, axis=0)
            )
        return (
            base.split(inner, in_wg)
            .on_groups(outer, axis=0)
            .on_groups(inner.outer, axis=1)
            .on_items(inner.inner, axis=0)
        )
    if prefer_inner:
        return (
            base.split(outer, out_wg)
            .split(inner, in_wg)
            .on_groups(inner.outer, axis=0)
            .on_groups(outer.outer, axis=1)
            .on_items(inner.inner, axis=0)
            .on_items(outer.inner, axis=1)
        )
    return (
        base.split(outer, out_wg)
        .split(inner, in_wg)
        .on_groups(outer.outer, axis=0)
        .on_groups(inner.outer, axis=1)
        .on_items(outer.inner, axis=0)
        .on_items(inner.inner, axis=1)
    )

#: Iname tags that impose no order: two instances differing only in such an
_C_SIMD_TAGS = {"c_vec", "omp_simd"}

#: The host's own concurrency on the C target, which loopy 2025.2 has no tag
# omp_simd requests the same code generation as simd(), with an additional
# full-width split requirement checked on every subsequent schedule step.
# c_vec lowers to compiler vectorization pragmas (GCC ivdep / Clang vectorize)
# on C with the same full-width split check and unordered-lane semantics.
#: Valid OpenMP runtime scheduling policies on ``Schedule.parallel(...)``.
VALID_OMP_SCHEDULES: frozenset[str] = frozenset({"static", "dynamic", "guided"})


def format_host_threads_tag(
    schedule: str | None = None,
    chunk_size: int | None = None,
) -> str:
    """Validate and encode an OpenMP ``Schedule.parallel(...)`` host tag string."""
    norm_sched: str | None = None
    if schedule is not None:
        if not isinstance(schedule, str):
            raise TypeError(
                f"parallel() schedule must be a string or None, got {schedule!r}"
            )
        norm_sched = schedule.strip().lower()
        if norm_sched not in VALID_OMP_SCHEDULES:
            raise ValueError(
                f"parallel() schedule must be one of {sorted(VALID_OMP_SCHEDULES)}, "
                f"got {schedule!r}"
            )
    if chunk_size is not None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise TypeError(
                f"parallel() chunk_size must be a positive integer or None, "
                f"got {chunk_size!r}"
            )
        if chunk_size < 1:
            raise ValueError(
                f"parallel() chunk_size must be >= 1, got {chunk_size!r}"
            )
    if norm_sched is None and chunk_size is None:
        return "threads"
    eff_sched = "static" if norm_sched is None else norm_sched
    if chunk_size is None:
        return f"threads:{eff_sched}"
    return f"threads:{eff_sched}:{chunk_size}"


def parse_host_threads_tag(tag: Any) -> tuple[str | None, int | None] | None:
    """Parse ``'threads'`` or ``'threads:<policy>[:<chunk>]'``, else ``None``."""
    if not isinstance(tag, str):
        return None
    if tag == "threads":
        return (None, None)
    if not tag.startswith("threads:"):
        return None
    parts = tag.split(":")
    if len(parts) not in (2, 3):
        return None
    policy = parts[1]
    if policy not in VALID_OMP_SCHEDULES:
        return None
    if len(parts) == 2:
        return (policy, None)
    if not parts[2].isdigit():
        return None
    chunk = int(parts[2])
    if chunk < 1:
        return None
    return (policy, chunk)


def is_host_threads_tag(tag: Any) -> bool:
    """Return True if ``tag`` represents a host OpenMP threads tag."""
    return parse_host_threads_tag(tag) is not None


class _LazyHostTags(Mapping[str, Any]):
    """Host tag mapping that loads ``HostThreads``/``HostLanes``/``HostCVec`` lazily."""

    _ATTRS: Mapping[str, str] = {
        "threads": "HostThreads",
        "lanes": "HostLanes",
        "omp_simd": "HostLanes",
        "c_vec": "HostCVec",
    }

    def __getitem__(self, key: str) -> Any:
        if key in self._ATTRS:
            return getattr(_lower, self._ATTRS[key])
        if is_host_threads_tag(key):
            return getattr(_lower, "HostThreads")
        raise KeyError(key)

    def __iter__(self) -> Any:
        return iter(self._ATTRS)

    def __len__(self) -> int:
        return len(self._ATTRS)

    def __contains__(self, key: object) -> bool:
        return key in self._ATTRS or is_host_threads_tag(key)


_HOST_TAGS: Mapping[str, Any] = _LazyHostTags()

#: Host vector-lane tags that cannot host OpenMP atomic updates.
_HOST_SIMD_TAGS = {"lanes", "omp_simd", "c_vec"}

PARALLEL_TAG_PREFIXES = ("g.", "l.", "ilp", "vec")


def parallel_tag(tag: str) -> bool:
    """Does ``tag`` mark an iname as carrying no order?"""
    return (
        tag in _C_SIMD_TAGS
        or tag in _HOST_TAGS
        or any(tag.startswith(prefix) for prefix in PARALLEL_TAG_PREFIXES)
    )


#: The line a step being replayed was first taken at (see :func:`_replaying`):
_REPLAYED_AT: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "loopty_replayed_at", default=None
)


def _author_namespace() -> dict[str, Any] | None:
    """The namespace that constructed this schedule or took its last step."""
    frame = _source_frame()
    return frame.f_globals if frame is not None else None


def _called_at() -> str:
    """``file:line`` of the code that called into loopty, or ``""``."""
    replayed = _REPLAYED_AT.get()
    if replayed is not None:
        return replayed
    frame = _source_frame()
    if frame is None:
        return ""
    return f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}"


def _source_frame() -> Any:
    """The user frame responsible for a step, beyond wrappers and replay code."""
    frame: Any = sys._getframe(1)
    while frame is not None:
        module = str(frame.f_globals.get("__name__", ""))
        if (
            module in (__name__, "loopty.schedule", "loopty.schedule.implementation")
            or module.startswith("loopty.schedule.")
        ):
            # a step taking another through a decorator: on_groups is a tag
            frame = frame.f_back
            continue
        if module.split(".", 1)[0] in ("loopty", "lanky"):
            return None
        filename = frame.f_code.co_filename
        if not _library_file(filename):
            return frame
        frame = frame.f_back
    return None


@functools.lru_cache(maxsize=256)
def _library_file(filename: str) -> bool:
    """Whether ``filename`` is code of no user's: the standard library's, a packag..."""
    if not filename or filename.startswith("<"):
        return True
    return os.path.realpath(filename).startswith(_library_roots())


_LIBRARY_ROOTS: tuple[str, ...] = ()


def _library_roots() -> tuple[str, ...]:
    """The directories the standard library and installed packages are in."""
    global _LIBRARY_ROOTS  # noqa: PLW0603 - computed once, on first use
    if not _LIBRARY_ROOTS:
        paths = sysconfig.get_paths()
        roots = {
            paths[key]
            for key in ("stdlib", "platstdlib", "purelib", "platlib")
            if key in paths
        }
        roots |= {sys.prefix, sys.base_prefix, sys.exec_prefix}
        _LIBRARY_ROOTS = tuple(
            sorted({os.path.join(os.path.realpath(root), "") for root in roots})
        )
    return _LIBRARY_ROOTS


def _replaying(
    schedule: Schedule, steps: Sequence[tuple[str, tuple, dict]], at: Sequence[str]
) -> Schedule:
    """``schedule`` with ``steps`` taken again, each at the line ``at`` gives it."""
    for (method, args, kwargs), line in zip(steps, at, strict=True):
        token = _REPLAYED_AT.set(line)
        try:
            schedule = getattr(schedule, method)(*args, **kwargs)
        finally:
            _REPLAYED_AT.reset(token)
    return schedule


def _illegal_cast_fix_hint(message: str, fact: Any) -> str:
    """Actionable one-line fix suggestion for an :class:`IllegalCast`."""
    kind = getattr(fact, "kind", "") if fact is not None else ""
    if "isl_quota_exceeded" in message:
        return QUOTA_FIX_HINT[0].upper() + QUOTA_FIX_HINT[1:] + "."
    if kind == "exactness" or "reassociates an exact" in message:
        return (
            "Declare the output with Real (which defaults to 'reassoc') or "
            "allow reassociation if floating-point reordering is acceptable."
        )
    if kind == "disjoint-writes" or "same cell" in message or "atomic" in message:
        return (
            "Serialize the conflicting loop, mark the target array with "
            "schedule.atomic(...), or prove distinctness with Distinct[Fin[n]]."
        )
    if kind == "bijective" or "not a bijection" in message:
        return (
            "Supply a one-to-one (bijective) affine map covering every "
            "iteration point of the statement domain."
        )
    if "window" in message or "contract(" in message:
        return (
            "Widen the contracted window (more slots) or apply contract(...) "
            "after the loop transformation."
        )
    if (
        "work item" in message
        or "tag(" in message
        or "on_groups(" in message
        or "on_items(" in message
    ):
        return (
            "Parallelize an independent loop (or skew/synchronize across the "
            "dependence) instead of mapping a loop-carried dependence onto "
            "parallel workers."
        )
    return (
        "Preserve the dependence direction (for example, skew before tiling "
        "or keep the dependent loop sequential)."
    )


def _format_illegal_cast(
    message: str,
    witness: Any,
    fact: Any,
    instances: tuple[str, ...],
    fix: str | None = None,
) -> str:
    """Format an :class:`IllegalCast` with crisp Error / Where / Witness / Fix lines."""
    kind = getattr(fact, "kind", "") if fact is not None else ""
    step = message.split(" illegal:", 1)[0] if " illegal:" in message else ""
    where_parts: list[str] = []
    if step:
        where_parts.append(step)
    fact_where = getattr(fact, "where", "") if fact is not None else ""
    if fact_where:
        where_parts.append(str(fact_where))
    lines = [
        message,
        f"Error: IllegalCast ({kind})" if kind else "Error: IllegalCast",
    ]
    if where_parts:
        lines.append(f"Where: {' at '.join(where_parts)}")
    if instances:
        lines.append(f"Witness: {' -> '.join(instances)}")
    elif witness is not None:
        lines.append(f"Witness: {witness!r}")
    lines.append(f"Fix: {fix or _illegal_cast_fix_hint(message, fact)}")
    return "\n".join(lines)


def _unbuildable_fix_hint(reason: str, target: str, step: str | None) -> str:
    """Actionable one-line fix suggestion for an :class:`UnbuildableSchedule`."""
    low = reason.lower()
    if "ragged fiber" in low or "data-dependent" in low:
        return (
            "Keep the ragged loop sequential or use Schedule.parallel_reduce(...) "
            "on a reduction binder instead of tagging the ragged axis directly."
        )
    if "an atomic update needs" in low:
        return (
            "Leave out atomic(...) for the scratch array, or move the array with "
            "set_memory(..., 'local')."
        )
    if "finite constant bound" in low or "scratch array" in low:
        return (
            "Bound the scratch extent with a Const[...] or finite size, add "
            "schedule.assume(...), or move it to global memory via "
            "set_memory(..., 'global')."
        )
    if "roundings to float16" in low:
        return (
            "Say in the kernel in which type to compute: write np.float32(0) + x[i] "
            "for each float16 element x[i]."
        )
    if "omp_simd" in low or "c_vec" in low:
        return (
            "Split the loop by a constant width >= 2 with full SIMD lanes on "
            "target='c' before tagging 'omp_simd' or 'c_vec'."
        )
    if "not one basic set" in low or "ordered outside" in low:
        return (
            "Keep dependent inner loops inside their parent loop, or adjust "
            "the tiling/order so the domain stays a single basic set."
        )
    if step:
        return f"Inspect schedule.history and adjust or remove step {step}."
    return f"Adjust the schedule steps for the {target} target."


class IllegalCast(TypeError):
    """A transformation that would change the meaning of the program."""

    def __init__(
        self,
        message: str,
        witness: Any = None,
        fact: Any = None,
        instances: Sequence[str] = (),
        fix: str | None = None,
    ) -> None:
        self.summary = message
        self.witness = witness
        self.fact = fact
        self.instances = tuple(instances)
        super().__init__(
            _format_illegal_cast(message, witness, fact, self.instances, fix=fix)
        )


def refuse_unproved(term: Any) -> None:
    """Refuse a term that a search proposed and nothing proved."""
    if unproved := term.__dict__.get("_unproved"):
        message, fix = unproved
        raise IllegalCast(message, fix=fix)


class UnbuildableSchedule(TypeError):
    """A schedule the checker accepts and the backend cannot generate code for."""

    def __init__(
        self,
        message: str,
        reason: str = "",
        fact: Any = None,
        step: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.fact = fact
        self.step = step


def _assumption_text(expr: Any, sizes: set[str], condition: str) -> str:
    """An assumption as isl text, or a ``ValueError`` saying why it cannot be one."""
    from loopty.ir.flow import NonAffine, expr_text

    if isinstance(expr, LOGICAL_AND_TYPES):
        return " and ".join(
            _assumption_text(child, sizes, condition) for child in expr.children
        )
    if not isinstance(expr, COMPARISON_TYPES) or expr.operator == "!=":
        raise ValueError(
            f"assume({condition}): an assumption is a comparison of sizes, "
            "==, <, <=, > or >=, or several joined with &"
        )
    names = {
        node.name for side in (expr.left, expr.right) for node in _variables(side)
    }
    unknown = sorted(names - sizes)
    if unknown:
        raise ValueError(
            f"assume({condition}): {', '.join(unknown)} is not a size of the "
            "kernel, and an assumption is about its sizes"
        )
    try:
        left = expr_text(expr.left, None, None)
        right = expr_text(expr.right, None, None)
    except NonAffine as exc:
        raise ValueError(
            f"assume({condition}): isl states affine expressions of the sizes, "
            "with // and % by a number, and nothing else"
        ) from exc
    operator = "=" if expr.operator == "==" else expr.operator
    return f"{left} {operator} {right}"


_EXISTS_HEADER_RE = re.compile(r"^\s*exists\s+([^:]+?)\s*:\s*(.+)$", re.DOTALL)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def _linear_terms_to_expr(
    const: int,
    param_coeffs: Sequence[tuple[str, int]],
    div_terms: Sequence[tuple[Any, int]] = (),
) -> Any:
    """Build a canonical pymbolic affine expression from integer coefficients."""
    terms: list[Any] = []
    for name, coeff in param_coeffs:
        if coeff == 0:
            continue
        var = prim.Variable(name)
        terms.append(var if coeff == 1 else prim.Product((coeff, var)))
    for div_expr, coeff in div_terms:
        if coeff == 0:
            continue
        terms.append(div_expr if coeff == 1 else prim.Product((coeff, div_expr)))
    if const != 0 or not terms:
        terms.append(const)
    return terms[0] if len(terms) == 1 else prim.Sum(tuple(terms))


def _isl_basic_set_to_expr(bset: Any, param_names: Sequence[str]) -> Any:
    """Convert a 0-dim parameter ``isl.BasicSet`` into a pymbolic expression."""
    n_param = bset.dim(isl.dim_type.param)
    n_div = bset.dim(isl.dim_type.div)
    ls = bset.get_local_space()
    ctx = bset.get_ctx()

    divs: list[tuple[int, tuple[int, ...], tuple[int, ...], int, Any, Any]] = []
    for d in range(n_div):
        aff = ls.get_div(d)
        denom = int(aff.get_denominator_val().to_python())
        scaled = aff.scale_val(isl.Val.int_from_si(ctx, denom))
        c0 = int(scaled.get_constant_val().to_python())
        pcoeffs = tuple(
            int(scaled.get_coefficient_val(isl.dim_type.param, i).to_python())
            for i in range(n_param)
        )
        dcoeffs = tuple(
            int(scaled.get_coefficient_val(isl.dim_type.div, j).to_python())
            for j in range(d)
        )
        num_expr = _linear_terms_to_expr(
            c0,
            tuple(zip(param_names, pcoeffs, strict=True)),
            tuple((divs[j][5], dcoeffs[j]) for j in range(d)),
        )
        floor_expr = prim.FloorDiv(num_expr, denom)
        divs.append((c0, pcoeffs, dcoeffs, denom, num_expr, floor_expr))

    parts: list[Any] = []
    for con in bset.get_constraints():
        c0 = int(con.get_constant_val().to_python())
        pcoeffs = tuple(
            int(con.get_coefficient_val(isl.dim_type.param, i).to_python())
            for i in range(n_param)
        )
        dcoeffs = tuple(
            int(con.get_coefficient_val(isl.dim_type.div, d).to_python())
            for d in range(n_div)
        )
        nonzero_divs = [d for d, k in enumerate(dcoeffs) if k != 0]
        if con.is_equality() and len(nonzero_divs) == 1:
            d = nonzero_divs[0]
            dc0, dpcoeffs, ddcoeffs, denom, _num_expr, _ = divs[d]
            if not any(ddcoeffs) and abs(dcoeffs[d]) == denom:
                if (
                    dcoeffs[d] == denom
                    and c0 == -dc0
                    and all(p == -dp for p, dp in zip(pcoeffs, dpcoeffs, strict=True))
                ) or (
                    dcoeffs[d] == -denom
                    and c0 == dc0
                    and all(p == dp for p, dp in zip(pcoeffs, dpcoeffs, strict=True))
                ):
                    norm_c0, norm_pcoeffs = dc0, dpcoeffs
                    first_nz = next((v for v in norm_pcoeffs if v != 0), 0)
                    if first_nz < 0:
                        norm_c0 = -norm_c0
                        norm_pcoeffs = tuple(-v for v in norm_pcoeffs)
                    clean_num = _linear_terms_to_expr(
                        norm_c0, tuple(zip(param_names, norm_pcoeffs, strict=True))
                    )
                    parts.append(
                        prim.Comparison(prim.Remainder(clean_num, denom), "==", 0)
                    )
                    continue
        if not nonzero_divs:
            lhs_p = [(n, k) for n, k in zip(param_names, pcoeffs, strict=True) if k > 0]
            rhs_p = [
                (n, -k) for n, k in zip(param_names, pcoeffs, strict=True) if k < 0
            ]
            lhs_c = c0 if c0 > 0 else 0
            rhs_c = -c0 if c0 < 0 else 0
            lhs = _linear_terms_to_expr(lhs_c, lhs_p)
            rhs = _linear_terms_to_expr(rhs_c, rhs_p)
            op = "==" if con.is_equality() else ">="
            parts.append(prim.Comparison(lhs, op, rhs))
            continue
        lhs = _linear_terms_to_expr(
            c0,
            tuple(zip(param_names, pcoeffs, strict=True)),
            tuple((divs[d][5], dcoeffs[d]) for d in range(n_div)),
        )
        op = "==" if con.is_equality() else ">="
        parts.append(prim.Comparison(lhs, op, 0))
    if not parts:
        return prim.Comparison(0, "==", 0)
    return parts[0] if len(parts) == 1 else prim.LogicalAnd(tuple(parts))


def _parse_existential_assumption(
    condition: str, sizes: set[str]
) -> tuple[str, list[str], Any, Any]:
    """Parse an existential ISL size assumption (``exists zz: end = 4*zz + start``).

    Returns ``(isl_text, param_names, quantifier_free_expr, isl_set)`` after
    verifying via ISL that the quantifier-free runtime/Lean expression is
    strictly equivalent to the existential set.
    """
    from loopty.ir.flow import _ISL_WORDS, is_isl_keyword

    shown = condition.strip()
    match = _EXISTS_HEADER_RE.match(shown)
    if match is None:
        raise ValueError(
            f"assume({condition!r}): malformed existential assumption; "
            "expected 'exists <var>: <linear constraints>'"
        )
    raw_vars = [v.strip() for v in match.group(1).split(",")]
    if not raw_vars or any(not v for v in raw_vars):
        raise ValueError(
            f"assume({condition!r}): existential quantifier must name at least one "
            "variable before ':'"
        )
    bound_vars: set[str] = set()
    for var_name in raw_vars:
        if not _IDENT_RE.fullmatch(var_name) or is_isl_keyword(var_name):
            raise ValueError(
                f"assume({condition!r}): {var_name!r} is not a valid existential "
                "variable name"
            )
        if var_name in sizes:
            raise ValueError(
                f"assume({condition!r}): existential variable {var_name!r} shadows "
                "a kernel size"
            )
        bound_vars.add(var_name)
    body = match.group(2)
    free_names = set(_IDENT_RE.findall(body)) - _ISL_WORDS - bound_vars
    unknown = sorted(free_names - sizes)
    if unknown:
        raise ValueError(
            f"assume({condition!r}): {', '.join(unknown)} is not a size of the "
            "kernel, and an assumption is about its sizes"
        )
    param_names = sorted(free_names)
    try:
        assumed = isl.Set(
            f"[{', '.join(param_names)}] -> {{ : {shown} }}"
        ).coalesce()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"assume({condition!r}): isl could not parse existential assumption: {exc}"
        ) from exc
    bsets = assumed.get_basic_sets()
    if len(bsets) != 1:
        raise ValueError(
            f"assume({condition!r}): existential assumption must simplify to a "
            f"single convex/divisibility basic set, got {len(bsets)}"
        )
    expr = _isl_basic_set_to_expr(bsets[0], param_names)
    qf_text = _assumption_text(expr, sizes, shown)
    roundtrip = isl.Set(f"[{', '.join(param_names)}] -> {{ : {qf_text} }}")
    if not roundtrip.is_equal(assumed):
        raise ValueError(
            f"assume({condition!r}): could not lower existential assumption to an "
            "equivalent quantifier-free size check"
        )
    return qf_text, param_names, expr, assumed


def _variables(expr: Any) -> list[Any]:
    """Every variable of a pymbolic expression."""
    if isinstance(expr, VAR_TYPES):
        return [expr]
    if isinstance(expr, EXPR_NODE_TYPES):
        from lanky.terms import init_args

        return [found for arg in init_args(expr) for found in _variables(arg)]
    if isinstance(expr, tuple | list):
        return [found for item in expr for found in _variables(item)]
    return []


def _key(name: str, target: str, steps: Sequence[tuple[str, tuple, dict]]) -> str:
    """``spmv[c].split(spmv.j, 2)``: :attr:`Schedule.key`."""
    return name + _steps_text(target, steps)


def _steps_text(target: str | None, steps: Sequence[tuple[str, tuple, dict]]) -> str:
    """``[c].split(spmv.j, 2)``: a key after the name."""
    calls = [_call_text(step) for step in steps]
    if target is None:
        return ".".join(calls)
    return f"[{target}]" + "".join(f".{call}" for call in calls)


def _call_text(step: tuple[str, tuple, dict]) -> str:
    """One recipe as the call it is, every argument written out."""
    method, args, kwargs = step

    def shown(value: Any) -> str:
        if isinstance(value, isl.Map | isl.BasicMap | isl.UnionMap):
            return repr(str(value))
        if type(value) is tuple and value and any(map(_is_theorem, value)):
            items = ", ".join(shown(item) for item in value)
            return f"({items},)" if len(value) == 1 else f"({items})"
        if method == "implement":
            from loopty.ir.library import LibraryFunction

            if isinstance(value, LibraryFunction):
                return value.name
        if _is_theorem(value):
            # a theorem a math step cites, by its name, as the step was written
            return value.__name__
        return repr(value)

    parts = [shown(arg) for arg in args]
    parts += [f"{name}={shown(value)}" for name, value in kwargs.items()]
    return f"{method}({', '.join(parts)})"


def _is_theorem(value: Any) -> bool:
    """Whether ``value`` is a theorem or a kernel a math step names, by its name."""
    name = getattr(value, "__name__", None)
    return isinstance(name, str) and (
        isinstance(getattr(value, "fact_id", None), str)
        or hasattr(value, "goal")
        or type(value).__name__ == "Kernel"
    )


def _sizes_text(
    params: dict[str, int], hint: dict[str, int], hidden: Iterable[str] = ()
) -> str:
    """`` at n=16, nx=16`` (`` hinted``), or nothing when there are no sizes."""
    params = {name: value for name, value in params.items() if name not in hidden}
    if not params:
        return ""
    inner = ", ".join(f"{name}={value}" for name, value in sorted(params.items()))
    honoured = all(hint.get(name, value) == value for name, value in params.items())
    how = "as hinted" if hint and honoured else "isl's choice"
    return f" (at {inner}, {how})"


def _no_update_text(stmt: Stmt, named: Named) -> str:
    """What a statement that writes an array does instead of updating it."""
    from lanky.terms import render

    from loopty.ir.trace import update_operands

    array = stmt.assignee.array
    indices = named.spelled(stmt, *stmt.assignee.indices)
    (value,) = named.spelled(stmt, stmt.expr)
    cell = f"{array}[{', '.join(render(i) for i in indices)}]"
    written = named(stmt.id)
    if not stmt.text or "..." in stmt.text:
        written = f"{written} writes {cell} = {render(value)}"
    if stmt.kind != "accumulate":
        return f"{written}, which replaces the cell's value"
    if update_operands(stmt.expr, stmt.assignee, stmt.guard) is not None:
        return (
            f"{written}, which adds a value that is not an integer to an integer "
            "array: each partial sum is truncated when it is stored, so the "
            "order of the updates changes the result"
        )
    return (
        f"{written}, which is not {cell} plus a value that reads nothing else "
        f"of {array}"
    )


#: How many pairs that touch one cell a refusal asks of one example input
_PAIRS_ASKED = 200


def _at_sizes(relation: isl.Map, sizes: Mapping[str, int]) -> isl.Map:
    """``relation`` with the sizes of one input fixed."""
    ctx = relation.get_ctx()
    with isl_quota(ctx, label="schedule.at_sizes", objects=(relation,)):
        names = relation.get_var_names(isl.dim_type.param)
        for name, value in sizes.items():
            if name in names:
                relation = relation.fix_val(
                    isl.dim_type.param,
                    names.index(name),
                    isl.Val.int_from_si(ctx, int(value)),
                )
        return relation


def _subscript_text(dep: _Dep, term: Term | None = None) -> str:
    """``y[cell[c, j]]``: the cell an end of ``dep`` reads from an array, as written."""
    from lanky.terms import render

    from loopty.schedule import _unread

    sink = _unread(dep.sink_indices) and not _unread(dep.source_indices)
    indices = dep.sink_indices if sink else dep.source_indices
    if term is not None:
        try:
            stmt = term.stmt(dep.sink if sink else dep.source)
        except KeyError:
            stmt = None
        if stmt is not None:
            indices = as_spelled(stmt, *indices, binders=term.binders)
    return f"{dep.array}[{', '.join(render(i) for i in indices)}]"


def _cell_text(
    indices: Sequence[Any], coords: dict[str, int], params: dict[str, int]
) -> str:
    """The array cell an instance touches, evaluated where it can be."""
    from loopty.ir.expr import eval_expr

    context = {**params, **coords}
    out = []
    for index in indices:
        try:
            out.append(str(eval_expr(_lower._plain(index), context)))
        except Exception:
            out.append(str(index))
    return ", ".join(out)


def _set_over(stmt: Stmt) -> isl.Set:
    """A statement's domain with its set dimensions named after its inames."""
    domain = stmt.domain
    for k, iname in enumerate(stmt.inames):
        domain = domain.set_dim_name(isl.dim_type.set, k, iname)
    return domain


def runs_over(
    term: Term, domain: isl.Set, loops: Sequence[str], extents: Mapping[str, Any]
) -> bool:
    """Whether ``domain`` is ``0 <= loop < extents[loop]`` for all of its loops.

    A step that writes its own loops asks this first: a sum over
    ``Fin[n - 1]`` or ``Fin[i]`` reads the same arrays as one over ``Fin[n]``.
    """
    from loopty.ir.flow import NonAffine, expr_text

    try:
        rules = [f"0 <= {loop} < {expr_text(extents[loop])}" for loop in loops]
    except (KeyError, NonAffine):
        return False
    return domain_is(term, domain, loops, rules)


def domain_is(
    term: Term, domain: isl.Set, loops: Sequence[str], rules: Sequence[str]
) -> bool:
    """Whether ``domain`` holds exactly the ``loops`` that obey ``rules``.

    The rules are isl text. Sizes are those the kernel accepts.
    """
    from loopty.verify.window import _aligned

    known = domain.get_var_names(isl.dim_type.param)
    names = dict.fromkeys((*term.sizes, *known))
    prefix = f"[{', '.join(names)}] -> " if names else ""
    wanted = " and ".join(rules) or "true"
    box = isl.Set(f"{prefix}{{ [{', '.join(loops)}] : {wanted} }}")
    required = [f"{size} >= 0" for size in term.sizes] + [
        condition.constraint()
        for condition in term.size_conditions
        if condition.names <= set(names)
    ]
    needed = isl.Set(f"{prefix}{{ : {' and '.join(required) or 'true'} }}")
    box, domain, needed = _aligned(box, domain, needed)
    given = needed.params()
    return bool(box.intersect_params(given).is_equal(domain.intersect_params(given)))


#: Exactness classes, strictest first. ``exact`` is a request for the bits;
_EXACTNESS_ORDER = ("exact", "reassoc", "approx")


def _element_exactness(term: Term, name: str) -> str:
    """The exactness class of an array's element type."""
    for param, typ in (*term.params, *term.temporaries):
        if param != name:
            continue
        dtype = getattr(typ, "dtype", typ)
        try:
            from lanky.prelude import exactness_of

            return exactness_of(dtype)
        except Exception:
            break
    return "approx"


def _slot_pair_text(
    dep: _Dep, witness: tuple, stmts: Mapping[str, Stmt], now: bool = False
) -> str:
    """Two accesses to one slot of a window, in words, ``source`` first."""
    (source_id, source_coords), (sink_id, sink_coords), params = witness
    mine = _cell_text(dep.source_indices, source_coords, params)
    theirs = _cell_text(dep.sink_indices, sink_coords, params)
    source, sink = instances_text(
        stmts, (source_id, source_coords), (sink_id, sink_coords)
    )
    slot = _slot_text(dep, source_coords, params)
    window = f"{slot} of the window {dep.window}"
    if dep.kind == "raw":
        later = (
            f"would now read {dep.array}[{theirs}] first"
            if now
            else f"reads {dep.array}[{theirs}]"
        )
        return (
            f"{source} stores {dep.array}[{mine}] in {window}, from which "
            f"{sink} {later}"
        )
    later = (
        f"would now overwrite with {dep.array}[{theirs}] first"
        if now
        else f"overwrites with {dep.array}[{theirs}]"
    )
    verb, where = ("reads", "from") if dep.kind == "war" else ("stores", "in")
    return (
        f"{source} {verb} {dep.array}[{mine}] {where} {window}, which "
        f"{sink} {later}"
    )


def _slot_text(dep: _Dep, coords: dict[str, int], params: dict[str, int]) -> str:
    """``slot 0``: the slot of the window the source of ``dep`` touches."""
    from loopty.ir.expr import eval_expr

    try:
        values = [
            eval_expr(_lower._plain(index), {**params, **coords})
            for index in dep.source_indices
        ]
        slot = [eval_expr(expr, {}) for expr in dep.window.at(values)]
    except Exception:  # noqa: BLE001 - a binder of a sum, say: no number
        return "a slot"
    return "slot " + _slot_index(slot)


def _slot_index(values: Sequence[Any]) -> str:
    """``0``, or ``(1, 0)``: a slot's indices, as the placement returns them."""
    shown = ", ".join(str(value) for value in values)
    return shown if len(values) == 1 else f"({shown})"


def _cell_names(
    producers: Sequence[Stmt], rank: int, taken: Collection[str] = ()
) -> tuple[str, ...]:
    """Names for the indices of a cell, as a placement names them."""
    producer = producers[0]
    indices = producer.assignee.indices
    names = [
        index.name if isinstance(index, VAR_TYPES) else None for index in indices
    ]
    if None in names or len(set(names)) != len(names) or len(names) != rank:
        return tuple(f"i{k}" for k in range(rank))
    # as the source spells them, j where a program named the loop j_0
    spelled = dict(zip(producer.inames, producer.spelled or producer.inames,
                       strict=False))
    shown = [spelled.get(name, name) for name in names if name is not None]
    if len(set(shown)) == len(shown) and not set(shown) & set(taken):
        return tuple(shown)
    return tuple(name for name in names if name is not None)


def _from_schedule(built: Any, sched: Any) -> Any:
    """``built``, which now knows ``sched``, so that its verdict can be asked for."""
    from loopty.backends.verdict.gather import remember

    return remember(built, sched)


def _joined(names: Iterable[str], word: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c``: names in a sentence."""
    shown = list(names)
    if len(shown) < 2:
        return "".join(shown)
    return f"{', '.join(shown[:-1])} {word} {shown[-1]}"


def _not_pointwise(
    stmt: Stmt, array: str, term: Term, named: Named | None = None
) -> str | None:
    """Why :meth:`Schedule.substitute` cannot compute ``stmt`` where it is read."""
    named = named or statement_names(term)
    said = named(stmt.id)
    indices = stmt.assignee.indices
    names = [
        index.name if isinstance(index, VAR_TYPES) else None for index in indices
    ]
    if stmt.kind != "assign":
        return (
            f"{said} accumulates into {array}, and a substitution computes a "
            "value stored once"
        )
    if None in names or len(set(names)) != len(names) or set(names) != set(stmt.inames):
        shown = ", ".join(str(index) for index in named.spelled(stmt, *indices))
        loops = named.spelled(stmt, *(prim.Variable(name) for name in stmt.inames))
        return (
            f"{said} stores {array}[{shown}], and a substitution computes a "
            "statement that stores one cell per instance, at its own loop "
            f"variables ({', '.join(str(loop) for loop in loops)}), each once"
        )
    from loopty.schedule.records import _reductions_of_expr

    if _reductions_of_expr(stmt.expr):
        return (
            f"{said} stores a sum, which a substitution would compute again "
            "at every read of it; only a pointwise statement is substituted"
        )
    if stmt.unnarrowed:
        conjuncts = ", ".join(conjunct for conjunct, _why in stmt.unnarrowed)
        return (
            f"{said} runs under a guard isl cannot state ({conjuncts}), so "
            "which cells it stores is not known"
        )
    from loopty.schedule import _accesses

    if any(
        kind == "read" and name == array
        for kind, name, _indices, _part in _accesses(stmt, term)
    ):
        return f"{said} reads {array} as well as storing it"
    return None


def _computed_in(term: Term, producer: Stmt) -> Any:
    """The dtype the lowered code computes ``producer``'s value in, or ``None``."""
    from loopty.ir.promotion import Promotion

    _native, computed = Promotion(term).types(producer.expr)
    return computed


def _loopy_dtype(kernel: Any, insn_id: str) -> Any:
    """The dtype loopy reads the value of instruction ``insn_id`` as, or ``None``."""
    from loopy.type_inference import TypeReader

    try:
        typed = lp.infer_unknown_types(kernel, expect_completion=True)
        entry = typed.default_entrypoint
        (found,) = TypeReader(entry, typed.callables_table)(
            entry.id_to_insn[insn_id].expression
        )
        return found.numpy_dtype
    except Exception:  # noqa: BLE001 - any doubt is read as a conversion
        return None


def _widens(value: Any, stored: Any) -> bool:
    """Whether storing an integer of dtype ``value`` as ``stored`` keeps it."""
    import numpy as np

    return (
        value is not None
        and value.kind in "iu"
        and stored.kind in "iu"
        and np.can_cast(value, stored, casting="safe")
    )


def _dim_names(mapping: isl.Map, kind: Any) -> tuple[str, ...]:
    """The names of one tuple of ``mapping``; every dimension has to have one."""
    names = mapping.get_var_names(kind)
    if any(not name for name in names):
        side = "input" if kind == isl.dim_type.in_ else "output"
        raise ValueError(
            f"every {side} dimension of {mapping} has to be named, because the "
            "names are the loops it maps"
        )
    return tuple(names)


_KNOWN_COMPILE_KWARGS: frozenset[str] = frozenset(
    {
        "target",
        "queue",
        "preset",
        "cache",
        "backend",
        "openmp",
        "native",
        "opt_level",
        "extra_flags",
        "explicit_cc",
        "certify",
        "verify_readback",
        "static_inputs",
        "checking_once",
        "auto_check_once",
        "strict_soundness",
        "minimum_proof",
    }
)

_KNOWN_PRESET_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "tile_size",
        "mr",
        "nr",
        "kc",
        "vector_width",
        "chunk_size",
        "parity",
        "fold_axes",
        "matrix",
        "local_size",
        "prefetch_arrays",
        "disjoint_contract",
        "gather_loop",
        "gather_array",
        "ragged_loop",
        "parallel_loop",
        "lib_name",
        "output_dir",
        "arena_bytes",
        "external_modules",
        "openmp",
        "certify",
        "verify_readback",
        "strict_soundness",
        "minimum_proof",
    }
)


def _validate_compile_overrides(
    *,
    preset: Any,
    target: str | None,
    backend: str | None,
    preset_overrides: Mapping[str, Any],
) -> None:
    """Reject unknown or misspelled keyword arguments to ``Schedule.compile()``."""
    if not preset_overrides:
        return
    import difflib

    allow_preset_keys = (
        preset is not None
        or backend == "aot"
        or target in ("aot_native", "aot_wasm")
    )
    allowed = _KNOWN_PRESET_OVERRIDE_KEYS if allow_preset_keys else frozenset()
    unknown = sorted(k for k in preset_overrides if k not in allowed)
    if not unknown:
        return
    candidates = sorted(_KNOWN_COMPILE_KWARGS | allowed)
    hints: list[str] = []
    for key in unknown:
        close = difflib.get_close_matches(key, candidates, n=1, cutoff=0.6)
        if close:
            hints.append(f"{key!r} (did you mean {close[0]!r}?)")
        else:
            hints.append(repr(key))
    raise TypeError(
        f"compile() got unexpected keyword argument(s): {', '.join(hints)}"
    )


def _refuse_compiled_fallback_if_options_dropped(
    sched: Any,
    *,
    fallback_reason: str | None,
    verify_readback: Any,
    eff_readback: Any,
    eff_certify: bool,
    extra_flags: Sequence[str],
    explicit_cc: str | None,
    openmp: bool | None = None,
    native: bool | None = True,
    opt_level: int = 3,
    cache: bool = True,
    minimum_proof: str | None = None,
) -> None:
    """Refuse silent fallback to ``compiled()`` when options would be dropped."""
    dropped: list[str] = []
    if eff_readback == "strict" or verify_readback:
        dropped.append(f"verify_readback={eff_readback!r}")
    if eff_certify:
        dropped.append("certify=True")
    if minimum_proof is not None:
        dropped.append(f"minimum_proof={minimum_proof!r}")
    if openmp is True:
        dropped.append("openmp=True")
    if opt_level != 3:
        dropped.append(f"opt_level={opt_level!r}")
    if extra_flags:
        dropped.append(f"extra_flags={tuple(extra_flags)!r}")
    if explicit_cc is not None:
        dropped.append(f"explicit_cc={explicit_cc!r}")
    if not dropped:
        return

    name = getattr(getattr(sched, "_term", None), "name", None) or getattr(
        getattr(sched, "_source", None), "__name__", "schedule"
    )
    reason = (
        fallback_reason
        or f"target {getattr(sched, '_target', '?')!r} uses Schedule.compiled()"
    )
    hint = ""
    src = getattr(sched, "_source", None)
    if getattr(src, "is_generic", False):
        unbound_types = [
            getattr(dt, "name", str(dt))
            for dt in (getattr(src, "unbound_type_params", ()) or ())
        ]
        unbound_consts = list((getattr(src, "unbound_const_params", None) or {}).keys())
        params = ", ".join((*unbound_types, *unbound_consts)) or "generic parameters"
        hint = (
            f" Specialize generic DType/Const parameter(s) ({params}) first via "
            f"kernel.specialize(...) before calling compile() with verification or "
            f"compiler flags."
        )
    raise ValueError(
        f"Schedule.compile() for {name!r} cannot fall back to Schedule.compiled() "
        f"because doing so would silently drop requested option(s) "
        f"({', '.join(dropped)}): {reason}.{hint}"
    )
