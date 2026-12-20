"""Error classes, workgroup helpers, source-location, and formatting helpers.

Extracted from :mod:`loopty.schedule` for modularity; every symbol remains
re-exported from :mod:`loopty.schedule` for full backward compatibility.
"""

from __future__ import annotations

import contextvars
import functools
import os
import sys
import sysconfig
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import pymbolic.primitives as prim

from loopty._isl_quota import QUOTA_FIX_HINT, isl_quota
from loopty.handles import statement_names
from loopty.lower import HostLanes, HostThreads, _plain, reductions_of
from loopty.source import Named, as_spelled, instances_text
from loopty.term import Stmt, Term

if TYPE_CHECKING:
    from loopty.schedule import Schedule, _Dep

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
#: iname may run in either order, or at the same time. ``ilp`` and ``vec`` are
#: among them although neither is launched in parallel: loopy runs such a loop
#: around each instruction of its body separately (unrolled, or in vectors),
#: so two statements of the loop no longer interleave as the source wrote.
#: ``g.*`` and ``l.*`` are launched in parallel, and the other loops do not
#: order their instances either; :func:`_work_items` is the rest of that.
_C_SIMD_TAGS = {"c_vec", "omp_simd"}

#: The host's own concurrency on the C target, which loopy 2025.2 has no tag
#: for: ``"threads"``, the iterations of a loop on OpenMP threads
#: (:meth:`Schedule.parallel`), and ``"lanes"``, in vector lanes
#: (:meth:`Schedule.simd`). loopy runs the loop in sequence, and loopty's C
#: code puts the pragma before it (:class:`loopty.lower.HostThreads`).
# omp_simd requests the same code generation as simd(), with an additional
# full-width split requirement checked on every subsequent schedule step.
_HOST_TAGS = {"threads": HostThreads, "lanes": HostLanes, "omp_simd": HostLanes}

#: Host vector-lane tags that cannot host OpenMP atomic updates.
_HOST_SIMD_TAGS = {"lanes", "omp_simd"}

PARALLEL_TAG_PREFIXES = ("g.", "l.", "ilp", "vec")


def parallel_tag(tag: str) -> bool:
    """Does ``tag`` mark an iname as carrying no order?"""
    return (
        tag in _C_SIMD_TAGS
        or tag in _HOST_TAGS
        or any(tag.startswith(prefix) for prefix in PARALLEL_TAG_PREFIXES)
    )


# {{{ where a schedule and its steps are written

#: The line a step being replayed was first taken at (see :func:`_replaying`):
#: its facts stay at that line, not at the code that replays it.
_REPLAYED_AT: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "loopty_replayed_at", default=None
)


def _author_namespace() -> dict[str, Any] | None:
    """The namespace that constructed this schedule or took its last step."""
    frame = _source_frame()
    return frame.f_globals if frame is not None else None


def _called_at() -> str:
    """``file:line`` of the code that called into loopty, or ``""``.

    The innermost frame outside this module that is no part of the standard
    library or an installed package: the line of the step,
    ``.split(mass_action.c, 4)``, which in a chain written over several lines
    is a line of its own, or of ``Schedule(...)``. A step being replayed is
    at the line it was first taken at (:func:`_replaying`). ``""`` where
    loopty or lanky made the call, as ``loopty run`` makes a schedule for a
    kernel the file schedules nowhere, or where no code of the user's calls:
    whoever asked places its facts at the kernel then.
    """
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
        if module in (
            __name__,
            "loopty.schedule",
            "loopty._schedule.mma",
            "loopty._schedule.transforms",
            "loopty._schedule.private_axes",
            "loopty.implementation",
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
    """Whether ``filename`` is code of no user's: the standard library's, a package's.

    A body made by ``exec`` (``<string>``) counts as one, since no line of
    a file names it.
    """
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


# }}}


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
    if "finite constant bound" in low or "scratch array" in low:
        return (
            "Bound the scratch extent with a Const[...] or finite size, add "
            "schedule.assume(...), or move it to global memory via "
            "set_memory(..., 'global')."
        )
    if "omp_simd" in low:
        return (
            "Split the loop by a constant width >= 2 with full SIMD lanes on "
            "target='c' before tagging 'omp_simd'."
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
    """A transformation that would change the meaning of the program.

    ``witness`` is a ``(source_instance, sink_instance)`` pair from the isl
    oracle, and ``str()`` renders the explanation: which dependence, which two
    instances, and which way round the new order would run them, followed by
    structured ``Error / Where / Witness / Fix`` lines. ``summary`` holds the
    concise single-line explanation (matching ``fact.provenance['reason']``).
    ``fact`` is the ``REFUTED`` ledger entry, carried on the exception because
    the schedule that would have held it was never built; its ``reason`` is
    this summary, and its ``witness`` this witness when isl gave one. A
    substitution refused on a question isl could not answer carries it
    ``ASSUMED`` instead (see :meth:`Schedule.substitute`).

    The witness names each statement by its id, as a map per statement and a
    fact's provenance do: ``(('S0', {'t': 0, 'i': 8}), ('S0', {'t': 1, 'i':
    7}), {'nt': 16, 'nx': 16})``. ``instances`` names its instances as the
    message does, each statement by its text and line: ``('u[t + 1, i] = ...
    (stencil_skew.py:62) at t=0, i=8', 'the same statement at t=1, i=7')``,
    and is empty where the witness is no such pair.
    """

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


class UnbuildableSchedule(TypeError):
    """A schedule the checker accepts and the backend cannot generate code for.

    This is not an :class:`IllegalCast`: nothing about the meaning of the
    program is wrong, and the cast facts stay ``DECIDED``. What is wrong is the
    combination of the schedule and the target, so the exception carries
    ``reason`` in the words of the limit it hits, ``step`` naming the exact
    schedule step that flipped ``buildable`` to ``False``, and ``fact``, the
    ``REFUTED`` ``buildable`` entry the schedule has been carrying since the
    step that caused it, whose ``reason`` is the same words.
    """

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
    from loopty.flow import NonAffine, expr_text

    if isinstance(expr, prim.LogicalAnd):
        return " and ".join(
            _assumption_text(child, sizes, condition) for child in expr.children
        )
    if not isinstance(expr, prim.Comparison) or expr.operator == "!=":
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


def _variables(expr: Any) -> list[Any]:
    """Every variable of a pymbolic expression."""
    if isinstance(expr, prim.Variable):
        return [expr]
    if isinstance(expr, prim.ExpressionNode):
        from lanky.terms import init_args

        return [found for arg in init_args(expr) for found in _variables(arg)]
    if isinstance(expr, tuple | list):
        return [found for item in expr for found in _variables(item)]
    return []


def _key(name: str, target: str, steps: Sequence[tuple[str, tuple, dict]]) -> str:
    """``spmv[c].split(spmv.j, 2)``: :attr:`Schedule.key`."""
    return name + _steps_text(target, steps)


def _steps_text(target: str | None, steps: Sequence[tuple[str, tuple, dict]]) -> str:
    """``[c].split(spmv.j, 2)``: a key after the name.

    With no target, the steps alone, ``split(spmv.j, 2)``, which is what a
    cast's fact is keyed by. A handle is written as its path.
    """
    calls = [_call_text(step) for step in steps]
    if target is None:
        return ".".join(calls)
    return f"[{target}]" + "".join(f".{call}" for call in calls)


def _call_text(step: tuple[str, tuple, dict]) -> str:
    """One recipe as the call it is, every argument written out.

    An isl map or union map, which is what :meth:`Schedule.affine` records,
    is written as its text, which is what ``affine`` also accepts.
    """
    method, args, kwargs = step

    def shown(value: Any) -> str:
        if isinstance(value, isl.Map | isl.BasicMap | isl.UnionMap):
            return repr(str(value))
        if type(value) is tuple and value and any(map(_is_theorem, value)):
            items = ", ".join(shown(item) for item in value)
            return f"({items},)" if len(value) == 1 else f"({items})"
        if method == "implement":
            from loopty.library import LibraryFunction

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
    """Whether ``value`` is a theorem or a program a math step names, by its name."""
    name = getattr(value, "__name__", None)
    return isinstance(name, str) and (
        isinstance(getattr(value, "fact_id", None), str)
        or hasattr(value, "goal")
        or type(value).__name__ == "Program"
    )


def _sizes_text(
    params: dict[str, int], hint: dict[str, int], hidden: Iterable[str] = ()
) -> str:
    """`` at n=16, nx=16`` (`` hinted``), or nothing when there are no sizes.

    ``hidden`` are parameters that are no size of the user's: those that
    stand for an array's cell, ``nl_cnt_i`` for the row length ``cnt[i]``
    (see :class:`loopty.idx.Reflections`), whose value isl picked for a
    row the pair need not be in.
    """
    params = {name: value for name, value in params.items() if name not in hidden}
    if not params:
        return ""
    inner = ", ".join(f"{name}={value}" for name, value in sorted(params.items()))
    honoured = all(hint.get(name, value) == value for name, value in params.items())
    how = "as hinted" if hint and honoured else "isl's choice"
    return f" (at {inner}, {how})"


def _no_update_text(stmt: Stmt, named: Named) -> str:
    """What a statement that writes an array does instead of updating it.

    ``y[cell[c, k]] = y[cell[c, k]] * yl[c, k] (f.py:12), which is not
    y[cell[c, k]] plus a value that reads nothing else of y``, for
    :meth:`Schedule.atomic`, the statement named as ``named`` names it, with
    what it writes where its text is shortened (``y[cell[c, k]] = ... (f.py:12)
    writes y[cell[c, k]] = ...``) or where it has none; the sum of a value
    that is not an integer into an integer array is named as such (see
    :func:`loopty.trace.update_exactness`).
    """
    from lanky.terms import render

    from loopty.trace import update_operands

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
#: before it tries the next (see :meth:`Schedule._real_pair`).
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
    """``y[cell[c, j]]``: the cell an end of ``dep`` reads from an array, as written.

    The source's, unless only the sink's subscript is one isl cannot read
    (:func:`_widened`): ``y[i]`` written and ``y[p[j]]`` read names the read.
    Its loops as the source spells them, ``i`` where a program named the
    loop ``i_0`` (:attr:`loopty.term.Stmt.spelled`), when ``term`` is given.
    """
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
    from pymbolic import evaluate

    context = {**params, **coords}
    out = []
    for index in indices:
        try:
            out.append(str(evaluate(_plain(index), context)))
        except Exception:
            out.append(str(index))
    return ", ".join(out)


def _set_over(stmt: Stmt) -> isl.Set:
    """A statement's domain with its set dimensions named after its inames."""
    domain = stmt.domain
    for k, iname in enumerate(stmt.inames):
        domain = domain.set_dim_name(isl.dim_type.set, k, iname)
    return domain


#: Exactness classes, strictest first. ``exact`` is a request for the bits;
#: ``approx`` promises only a few digits.
_EXACTNESS_ORDER = ("exact", "reassoc", "approx")


def _element_exactness(term: Term, name: str) -> str:
    """The exactness class of an array's element type.

    A program's temporaries are arrays with element sorts too
    (:attr:`loopty.term.Term.temporaries`), and are asked like parameters.
    """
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
    """Two accesses to one slot of a window, in words, ``source`` first.

    ``div[i] = f[i + 1] - f[i] (fusion.py:40) at i=1 reads f[0] from slot 0
    of the window lambda j: j % 3, which f[j] = ... (fusion.py:31) at j=3
    overwrites with f[3]``, each instance named as :func:`~loopty.source.instances_text`
    names it. With ``now``, the second is what a step would run first:
    ``which ... would now overwrite with f[3] first``.
    """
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
    from pymbolic import evaluate

    try:
        values = [
            evaluate(_plain(index), {**params, **coords})
            for index in dep.source_indices
        ]
        slot = [evaluate(expr, {}) for expr in dep.window.at(values)]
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
    """Names for the indices of a cell, as a placement names them.

    The loop variables the first producer stores at, ``j`` for ``f[j]``, when
    it stores at its loop variables, each once; ``i0``, ``i1``, ...
    otherwise.
    """
    producer = producers[0]
    indices = producer.assignee.indices
    names = [
        index.name if isinstance(index, prim.Variable) else None for index in indices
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


def _joined(names: Iterable[str], word: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c``: names in a sentence."""
    shown = list(names)
    if len(shown) < 2:
        return "".join(shown)
    return f"{', '.join(shown[:-1])} {word} {shown[-1]}"


def _not_pointwise(
    stmt: Stmt, array: str, term: Term, named: Named | None = None
) -> str | None:
    """Why :meth:`Schedule.substitute` cannot compute ``stmt`` where it is read.

    ``None`` when it can: an assignment of one cell per instance, at its own
    loop variables, each once (``f[j]``, or ``f[k, j]`` in loops ``j`` and
    ``k``), of an expression with no sum in it, under no guard isl cannot
    state, and reading nothing of ``array``. Then each read ``f[e]`` is the
    expression with the loop variables replaced by ``e``, which is what
    loopy's ``assignment_to_subst`` writes.
    """
    named = named or statement_names(term)
    said = named(stmt.id)
    indices = stmt.assignee.indices
    names = [
        index.name if isinstance(index, prim.Variable) else None for index in indices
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
    if reductions_of(stmt.expr):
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
    """The dtype the lowered code computes ``producer``'s value in, or ``None``.

    :class:`loopty.promotion.Promotion`'s, the one the lowering plans every
    operation of the value by, or ``None`` where it is not known there;
    :func:`_substituted_kernel` compares it with the dtype the array is
    stored in.
    """
    from loopty.promotion import Promotion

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
    """Whether storing an integer of dtype ``value`` as ``stored`` keeps it.

    A wider integer holds every value of a narrower one, and an unsigned one
    every value of a narrower unsigned one; ``np.can_cast`` with ``"safe"``
    says exactly that, and nothing of a float.
    """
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
