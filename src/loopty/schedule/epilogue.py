"""Composable pointwise pre/post epilogue & prologue fusion on :class:`Schedule`.

Fuses lightweight output scaling, accumulation, dtype casts, and pointwise
epilogue/prologue expressions directly into a scheduled kernel's :class:`Term`
(with full ISL obligation discharge and zero cloned ``@kernel`` bodies or extra
intermediate buffers).
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from lanky.ir import Subscript, Var
from lanky.ledger import Fact, Status

from loopty.ir.arr import ArrSpec
from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.specialize import normalize_dtype
from loopty.ir.term import ArrType, Reduction, Stmt, Term
from loopty.schedule import rewrites
from loopty.schedule.batch_lift import TermKernel, _rebuild_expr_children
from loopty.schedule.helpers import IllegalCast, _called_at, _replaying

if TYPE_CHECKING:
    from loopty.schedule import Schedule

__all__ = [
    "scale_output_schedule",
    "with_epilogue_schedule",
    "with_prologue_schedule",
]


def _resolve_array_name(spec: Any) -> str:
    if isinstance(spec, str):
        return spec
    name = getattr(spec, "name", None)
    if isinstance(name, str):
        return name
    raise TypeError(f"expected an array name or Array handle, got {spec!r}")


def _find_output_array(term: Term, output: Any, caller: str) -> str:
    arr_params = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    written = [
        name
        for name in arr_params
        if any(stmt.assignee.array == name for stmt in term.stmts)
    ]
    if output is not None:
        name = _resolve_array_name(output)
        if name not in arr_params:
            raise ValueError(
                f"{caller}: {name!r} is not an array parameter of {term.name!r}; "
                f"array parameters are {sorted(arr_params)}"
            )
        if name not in written:
            raise IllegalCast(
                f"{caller}: array {name!r} is never written by {term.name!r}"
            )
        return name
    if len(written) == 1:
        return written[0]
    if not written:
        raise IllegalCast(f"{caller}: {term.name!r} writes no output array parameter")
    raise ValueError(
        f"{caller}: {term.name!r} writes multiple arrays {written}; "
        "pass output=... explicitly"
    )


def _normalize_axes(
    axis: Any, ndim: int, caller: str
) -> tuple[int, ...] | None:
    """Return canonical non-negative axis tuple, or ``None`` for a scalar."""
    if axis == "scalar" or axis == ():
        return None
    if axis is None or axis == "all":
        return tuple(range(ndim))
    if isinstance(axis, str) and axis.startswith("axis:"):
        raw_parts = [int(p.strip()) for p in axis[5:].split(",") if p.strip()]
        axis = tuple(raw_parts)
    if isinstance(axis, int) and not isinstance(axis, bool):
        raw: tuple[int, ...] = (axis,)
    elif isinstance(axis, Sequence) and not isinstance(axis, str | bytes):
        raw = tuple(int(a) for a in axis)
    else:
        raise ValueError(
            f"{caller}: axis must be None, 'all', 'scalar', an int, or a sequence "
            f"of ints, got {axis!r}"
        )
    out: list[int] = []
    for ax in raw:
        norm = ax + ndim if ax < 0 else ax
        if norm < 0 or norm >= ndim:
            raise ValueError(
                f"{caller}: axis {ax} is out of bounds for {ndim}D array"
            )
        if norm not in out:
            out.append(norm)
    return tuple(out)


def _arrspec_to_arrtype(spec: ArrSpec, term: Term, caller: str) -> ArrType:
    """Convert an ``Arr[...]`` annotation into a :class:`ArrType`."""
    axes_list: list[Any] = []
    for ax in spec.axes:
        if hasattr(ax, "bound"):
            axes_list.append(ax.bound)
        elif isinstance(ax, int) and not isinstance(ax, bool):
            axes_list.append(int(ax))
        elif isinstance(ax, VAR_TYPES):
            axes_list.append(ax)
        else:
            raise ValueError(f"{caller}: unsupported extra_params axis {ax!r}")
    return ArrType(
        axes=tuple(axes_list),
        dtype=normalize_dtype(spec.dtype),
        ragged=tuple(False for _ in axes_list),
    )


def _is_axis_dtype_pair(spec: Any) -> bool:
    """Return True for ``(axis_spec, dtype)`` pairs, False for 2-axis int tuples."""
    if not (isinstance(spec, tuple) and len(spec) == 2):
        return False
    dt_raw = spec[1]
    return not (isinstance(dt_raw, int) and not isinstance(dt_raw, bool))


def _resolve_extra_param(
    pname: str,
    spec: Any,
    ref_type: ArrType,
    existing_params: Mapping[str, Any],
    term: Term,
    caller: str,
) -> tuple[Any | None, tuple[int, ...] | None]:
    """Return ``(param_type_to_add_or_None, indexed_axes_or_None)``."""
    if not pname.isidentifier():
        raise ValueError(f"{caller}: parameter name {pname!r} must be an identifier")

    if pname in existing_params:
        etyp = existing_params[pname]
        if isinstance(etyp, ArrType):
            if spec is None:
                if etyp.ndim == ref_type.ndim:
                    return None, tuple(range(ref_type.ndim))
                raise ValueError(
                    f"{caller}: existing array {pname!r} has rank {etyp.ndim} != "
                    f"{ref_type.ndim}; pass an explicit axis specification"
                )
            if _is_axis_dtype_pair(spec):
                return None, _normalize_axes(spec[0], ref_type.ndim, caller)
            return None, _normalize_axes(spec, ref_type.ndim, caller)
        return None, None

    default_dt = ref_type.dtype
    if isinstance(spec, ArrType):
        if spec.ndim != ref_type.ndim:
            raise ValueError(
                f"{caller}: extra_params[{pname!r}] rank {spec.ndim} does not match "
                f"target rank {ref_type.ndim}"
            )
        return spec, tuple(range(ref_type.ndim))
    if isinstance(spec, ArrSpec):
        at = _arrspec_to_arrtype(spec, term, caller)
        if at.ndim == ref_type.ndim:
            return at, tuple(range(ref_type.ndim))
        # Match 1D ArrSpec axis to unique matching axis of ref_type when unambiguous.
        matches = [
            i for i, rax in enumerate(ref_type.axes) if str(rax) == str(at.axes[0])
        ]
        if at.ndim == 1 and len(matches) == 1:
            return at, (matches[0],)
        raise ValueError(
            f"{caller}: extra_params[{pname!r}] has shape {at.axes}, which cannot be "
            f"unambiguously matched to {ref_type.axes}; pass (axis, dtype) instead"
        )
    if _is_axis_dtype_pair(spec):
        axis_spec, dt_raw = spec
        dt = normalize_dtype(dt_raw) if dt_raw is not None else default_dt
        axes = _normalize_axes(axis_spec, ref_type.ndim, caller)
        if axes is None:
            return dt, None
        sub_axes = tuple(ref_type.axes[i] for i in axes)
        return ArrType(axes=sub_axes, dtype=dt, ragged=(False,) * len(axes)), axes
    if (
        spec is None
        or (isinstance(spec, int) and not isinstance(spec, bool))
        or (
            isinstance(spec, str)
            and (spec in ("scalar", "all") or spec.startswith("axis:"))
        )
        or (
            isinstance(spec, Sequence)
            and not isinstance(spec, str | bytes)
            and all(isinstance(x, int) and not isinstance(x, bool) for x in spec)
        )
    ):
        axes = _normalize_axes(spec, ref_type.ndim, caller)
        if axes is None:
            return default_dt, None
        sub_axes = tuple(ref_type.axes[i] for i in axes)
        return (
            ArrType(axes=sub_axes, dtype=default_dt, ragged=(False,) * len(axes)),
            axes,
        )
    # Otherwise treat spec as a scalar dtype (e.g., np.float64, float, Real).
    return normalize_dtype(spec), None


def _index_expr(
    pname: str, axes: tuple[int, ...] | None, indices: tuple[Any, ...]
) -> Any:
    if axes is None:
        return Var(pname)
    picked = tuple(indices[a] for a in axes)
    return Subscript(Var(pname), picked if len(picked) > 1 else picked[0])


def _count_var(node: Any, name: str) -> int:
    count = 0

    def _walk(cur: Any) -> Any:
        nonlocal count
        if isinstance(cur, VAR_TYPES) and cur.name == name:
            count += 1
            return cur
        if isinstance(cur, Reduction):
            _walk(cur.body)
            return cur
        return _rebuild_expr_children(cur, _walk)

    _walk(node)
    return count


def _subst_var(node: Any, replacements: Mapping[str, Any]) -> Any:
    def _walk(cur: Any) -> Any:
        if isinstance(cur, VAR_TYPES) and cur.name in replacements:
            return replacements[cur.name]
        if isinstance(cur, Reduction):
            return dataclasses.replace(
                cur,
                body=_walk(cur.body),
                clause=_walk(cur.clause) if cur.clause is not None else None,
            )
        return _rebuild_expr_children(cur, _walk)

    return _walk(node)


def _check_disjoint_writes(term: Term, out_name: str, caller: str) -> None:
    """Refuse epilogue fusion if multiple statements overwrite the same output cell."""
    import islpy as isl

    from loopty.ir.flow import access_relation, assume_sizes

    write_stmts = [s for s in term.stmts if s.assignee.array == out_name]
    if len(write_stmts) <= 1:
        return
    seen: isl.Set | None = None
    for stmt in write_stmts:
        dom = assume_sizes(stmt.domain, term.sizes)
        cells = access_relation(stmt.inames, dom, stmt.assignee.indices).range()
        if seen is not None:
            a, b = isl.align_two(seen, cells)
            if not a.intersect(b).is_empty():
                raise IllegalCast(
                    f"{caller}: {term.name!r} writes {out_name!r} in multiple "
                    "overlapping statements; fuse the epilogue before splitting "
                    "or use a single-assignment kernel"
                )
            seen = a.union(b)
        else:
            seen = cells


def _discharge_and_wrap(
    schedule: Schedule,
    new_term: Term,
    *,
    kind: str,
    step_name: str,
    text: str,
    recipe: tuple[str, tuple[Any, ...], dict[str, Any]],
    statement_text: str,
    provenance: Mapping[str, Any],
) -> Schedule:
    """Verify ISL obligations on ``new_term``, wrap as ``Schedule``, and replay."""
    from loopty.verify.typing import build_facts, decided_facts

    assumed = tuple(getattr(schedule, "_assumptions", ()) or ())
    facts = build_facts(new_term, assumed) if assumed else decided_facts(new_term)
    refuted = [f for f in facts if f.status is Status.REFUTED]
    if refuted:
        details = "; ".join(f"{f.id}: {f.statement}" for f in refuted)
        raise IllegalCast(f"{text} produced refuted ISL obligation(s): {details}")

    rewrites.derived(new_term, schedule._term, text, assumed=assumed)
    origin_qual = getattr(
        schedule._source,
        "qualname",
        getattr(schedule._source, "__name__", schedule._term.name),
    )
    new_kernel = TermKernel(
        new_term,
        origin=schedule._source,
        qualname=f"{origin_qual}.{step_name}",
        where=getattr(schedule._source, "where", new_term.where),
        module=getattr(schedule._source, "module", ""),
    )

    skip = max(
        schedule.__dict__.get("_term_steps", 0),
        schedule.__dict__.get("_source_steps", 0),
    )
    replay_steps = schedule._steps[skip:]
    replay_at = schedule._steps_at[skip:]
    prior_assumes = [
        (st, at)
        for st, at in zip(
            schedule._steps[:skip], schedule._steps_at[:skip], strict=False
        )
        if st[0] == "assume"
    ]

    out = rewrites.scheduled(schedule, new_kernel)
    out._first_source = schedule._first_source
    out._made_at = schedule._made_at
    if prior_assumes:
        out = _replaying(
            out,
            [st for st, _ in prior_assumes],
            [at for _, at in prior_assumes],
        )
    # Preserve loop handles from the source schedule (including batch axes
    # whose original entries may have been split into _Gone before replay).
    for binder in schedule._term.binders:
        if binder.name in out._order:
            out._loops.setdefault((binder, None, ()), (binder.name,))
            if binder.lanes:
                lane_names = tuple(
                    b.name
                    for b in new_term.binders
                    if b.lanes and b.binder == binder.binder
                )
                if lane_names:
                    out._loops.setdefault((None, binder.binder, ()), lane_names)
    for loop_name in out._order:
        out._loops.setdefault((None, loop_name, ()), (loop_name,))
    if getattr(schedule, "_batch_meta", None) is not None:
        out._batch_meta = schedule._batch_meta

    fact = Fact(
        id=f"{kind}:{schedule._term.name}:{new_term.name}",
        kind=kind,
        statement=statement_text,
        term=None,
        status=Status.DECIDED,
        decided_by="isl",
        provenance=dict(provenance),
        where=new_term.where or f"<{step_name}>",
        owner=new_term.name,
    )
    out._first_source = schedule._first_source
    out._made_at = schedule._made_at
    out._history = (*schedule._history[:skip], text)
    out._steps = (*schedule._steps[:skip], recipe)
    out._steps_at = (*schedule._steps_at[:skip], _called_at())
    out._term_steps = out._source_steps = len(out._steps)
    # Exclude facts for steps that will be replayed below so replayed assumes
    # do not duplicate assumption facts on `out._facts`.
    replayed_assumption_ids = (
        set(schedule._assumption_ids[len(prior_assumes) :])
        if any(st[0] == "assume" for st in replay_steps)
        else set()
    )
    kept_facts = tuple(
        f for f in schedule._facts if f.id not in replayed_assumption_ids
    )
    out._facts = (*kept_facts, fact)

    if replay_steps:
        out = _replaying(out, replay_steps, replay_at)
    return out


def _apply_pointwise_epilogue(
    schedule: Schedule,
    *,
    output: Any,
    build_expr: Callable[[Any, tuple[Any, ...], Any], Any],
    added_params: Sequence[tuple[str, Any]],
    cast: Any,
    step_name: str,
    text: str,
    recipe: tuple[str, tuple[Any, ...], dict[str, Any]],
    desc: str,
) -> Schedule:
    term = schedule._term
    out_name = _find_output_array(term, output, step_name)
    _check_disjoint_writes(term, out_name, step_name)

    existing_names = {n for n, _ in term.params}
    new_params: list[tuple[str, Any]] = []
    cast_dt = normalize_dtype(cast) if cast is not None else None
    for pname, ptype in term.params:
        if pname == out_name and cast_dt is not None and isinstance(ptype, ArrType):
            new_params.append((pname, dataclasses.replace(ptype, dtype=cast_dt)))
        else:
            new_params.append((pname, ptype))
    for pname, ptype in added_params:
        if pname not in existing_names:
            new_params.append((pname, ptype))
            existing_names.add(pname)

    new_stmts: list[Stmt] = []
    for stmt in term.stmts:
        if stmt.assignee.array != out_name:
            new_stmts.append(stmt)
            continue
        indices = stmt.assignee.indices
        out_read = Subscript(
            Var(out_name), indices if len(indices) > 1 else indices[0]
        )
        base_expr = out_read + stmt.expr if stmt.kind == "acc" else stmt.expr
        placeholder = Var("__epilogue_val__")
        combined = build_expr(placeholder, indices, out_read)
        uses = _count_var(combined, "__epilogue_val__")
        new_lets = stmt.lets
        if uses > 1 and base_expr not in new_lets:
            new_lets = (*new_lets, base_expr)
        final_expr = _subst_var(combined, {"__epilogue_val__": base_expr})
        new_stmts.append(
            dataclasses.replace(
                stmt,
                expr=final_expr,
                kind="assign",
                lets=new_lets,
            )
        )

    new_term = dataclasses.replace(
        term,
        name=f"{term.name}_{step_name}",
        params=tuple(new_params),
        stmts=tuple(new_stmts),
        post=None,
    )
    return _discharge_and_wrap(
        schedule,
        new_term,
        kind="epilogue-fusion",
        step_name=step_name,
        text=text,
        recipe=recipe,
        statement_text=f"fused {desc} onto output {out_name!r} of {term.name}",
        provenance={
            "output": out_name,
            "added_params": [n for n, _ in added_params],
            "cast": str(cast_dt) if cast_dt is not None else None,
        },
    )


def scale_output_schedule(
    schedule: Schedule,
    scale: Any = None,
    *,
    output: Any = None,
    axis: int | tuple[int, ...] | str | None = None,
    accumulate: bool = False,
    beta: Any = None,
    cast: Any = None,
) -> Schedule:
    """Fuse an output post-scale / accumulate / cast directly into ``schedule``."""
    if scale is None and not accumulate and beta is None and cast is None:
        raise ValueError(
            "scale_output() requires at least one of scale=, accumulate=True, "
            "beta=, or cast="
        )
    term = schedule._term
    out_name = _find_output_array(term, output, "scale_output()")
    existing = dict(term.params)
    out_type = existing[out_name]
    assert isinstance(out_type, ArrType)

    added: list[tuple[str, Any]] = []

    def _prep_factor(
        val: Any, fac_axis: Any, role: str
    ) -> tuple[Callable[[tuple[Any, ...]], Any] | None, Any]:
        if val is None:
            return None, None
        if isinstance(val, int | float | complex | np.generic) and not isinstance(
            val, bool | np.bool_
        ):
            const_v = val.item() if isinstance(val, np.generic) else val
            return (lambda _idx, c=const_v: c), const_v
        if isinstance(val, str):
            ptype, idx_axes = _resolve_extra_param(
                val, fac_axis, out_type, existing, term, f"scale_output({role})"
            )
            if ptype is not None:
                added.append((val, ptype))
            return (lambda idx, nm=val, ax=idx_axes: _index_expr(nm, ax, idx)), val
        if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], str):
            nm, spec = val
            ptype, idx_axes = _resolve_extra_param(
                nm, spec, out_type, existing, term, f"scale_output({role})"
            )
            if ptype is not None:
                added.append((nm, ptype))
            return (lambda idx, n=nm, ax=idx_axes: _index_expr(n, ax, idx)), nm
        raise TypeError(
            f"scale_output(): {role} must be a numeric constant, parameter name, "
            f"or (name, spec) tuple, got {val!r}"
        )

    scale_fn, scale_repr = _prep_factor(scale, axis, "scale")
    beta_fn, beta_repr = _prep_factor(beta, "scalar", "beta")

    def _build(val: Any, indices: tuple[Any, ...], out_read: Any) -> Any:
        res = val if scale_fn is None else scale_fn(indices) * val
        if beta_fn is not None:
            return beta_fn(indices) * out_read + res
        if accumulate:
            return out_read + res
        return res

    kw: dict[str, Any] = {}
    if output is not None:
        kw["output"] = out_name
    if axis is not None:
        kw["axis"] = axis
    if accumulate:
        kw["accumulate"] = True
    if beta is not None:
        kw["beta"] = beta_repr
    if cast is not None:
        kw["cast"] = cast
    text = f"scale_output({scale_repr!r}" + (
        "".join(f", {k}={v!r}" for k, v in kw.items()) + ")"
    )
    recipe = ("scale_output", (scale,), kw)
    return _apply_pointwise_epilogue(
        schedule,
        output=out_name,
        build_expr=_build,
        added_params=added,
        cast=cast,
        step_name="scale_output",
        text=text,
        recipe=recipe,
        desc=f"scale_output({scale_repr!r})",
    )


def with_epilogue_schedule(
    schedule: Schedule,
    epilogue: Any,
    *,
    output: Any = None,
    extra_params: Mapping[str, Any] | None = None,
    accumulate: bool = False,
    cast: Any = None,
) -> Schedule:
    """Fuse a pointwise callable or ``@kernel`` epilogue into ``schedule``."""
    term = schedule._term
    out_name = _find_output_array(term, output, "with_epilogue()")

    # Path 1: another Loopty @kernel / TermKernel -> ISL-verified fuse_kernels.
    if hasattr(epilogue, "term") and hasattr(epilogue, "fn"):
        from loopty.schedule.fusion import fuse_kernels

        res = fuse_kernels(schedule._source, epilogue, buffer=out_name)
        skip = max(
            schedule.__dict__.get("_term_steps", 0),
            schedule.__dict__.get("_source_steps", 0),
        )
        replay_steps = schedule._steps[skip:]
        replay_at = schedule._steps_at[skip:]
        out = type(schedule)(
            res.kernel,
            target=schedule.__dict__.get("_raw_target", schedule._target),
            sizes=dict(schedule._sizes),
            _layouts=dict(schedule._layouts) or None,
        )
        out._facts = (*schedule._facts, *res.obligations, res.fusion_fact)
        if replay_steps:
            out = _replaying(out, replay_steps, replay_at)
        return out

    if not callable(epilogue):
        raise TypeError(
            "with_epilogue() expects a callable expression (e.g. lambda val, ...: ...) "
            f"or a @kernel, got {type(epilogue).__name__}"
        )

    existing = dict(term.params)
    out_type = existing[out_name]
    assert isinstance(out_type, ArrType)

    sig = inspect.signature(epilogue)
    param_names = list(sig.parameters)
    if not param_names:
        raise ValueError(
            "with_epilogue() callable must take at least one argument (output value)"
        )
    extras = dict(extra_params or {})
    added: list[tuple[str, Any]] = []
    extra_axes: dict[str, tuple[int, ...] | None] = {}
    for pname in param_names[1:]:
        spec = extras.get(pname)
        if pname not in existing and pname not in extras:
            raise ValueError(
                f"with_epilogue() callable parameter {pname!r} is not in kernel "
                f"params and not declared in extra_params="
            )
        ptype, idx_axes = _resolve_extra_param(
            pname, spec, out_type, existing, term, "with_epilogue()"
        )
        if ptype is not None:
            added.append((pname, ptype))
        extra_axes[pname] = idx_axes

    def _build(val: Any, indices: tuple[Any, ...], out_read: Any) -> Any:
        args = [val]
        for pname in param_names[1:]:
            args.append(_index_expr(pname, extra_axes[pname], indices))
        res = epilogue(*args)
        if accumulate:
            return out_read + res
        return res

    ep_name = getattr(epilogue, "__name__", "epilogue")
    text = f"with_epilogue({ep_name}, output={out_name!r})"
    recipe = (
        "with_epilogue",
        (epilogue,),
        {
            "output": out_name,
            "extra_params": extra_params,
            "accumulate": accumulate,
            "cast": cast,
        },
    )
    return _apply_pointwise_epilogue(
        schedule,
        output=out_name,
        build_expr=_build,
        added_params=added,
        cast=cast,
        step_name="epilogue",
        text=text,
        recipe=recipe,
        desc=f"epilogue {ep_name}",
    )


def with_prologue_schedule(
    schedule: Schedule,
    input_name: Any,
    prologue: Callable[..., Any] | None = None,
    *,
    extra_params: Mapping[str, Any] | None = None,
    cast: Any = None,
) -> Schedule:
    """Fuse a pointwise pre-scale / transform / storage-dtype view onto an input."""
    if prologue is None and cast is None:
        raise ValueError("with_prologue() requires prologue= and/or cast=")
    term = schedule._term
    in_name = _resolve_array_name(input_name)
    existing = dict(term.params)
    if in_name not in existing or not isinstance(existing[in_name], ArrType):
        arrs = sorted(n for n, t in term.params if isinstance(t, ArrType))
        raise ValueError(
            f"with_prologue(): {in_name!r} is not an array parameter of {term.name!r}; "
            f"array parameters are {arrs}"
        )
    if any(stmt.assignee.array == in_name for stmt in term.stmts):
        raise IllegalCast(
            f"with_prologue(): {in_name!r} is written by {term.name!r}; "
            "use with_epilogue() / scale_output() for outputs"
        )

    in_type = existing[in_name]
    assert isinstance(in_type, ArrType)
    added: list[tuple[str, Any]] = []
    extra_axes: dict[str, tuple[int, ...] | None] = {}
    extra_param_names: list[str] = []

    if prologue is not None:
        if not callable(prologue):
            raise TypeError(
                f"with_prologue() expects a callable, got {type(prologue).__name__}"
            )
        sig = inspect.signature(prologue)
        pnames = list(sig.parameters)
        if not pnames:
            raise ValueError(
                "with_prologue() callable must take at least one argument (input value)"
            )
        extras = dict(extra_params or {})
        extra_param_names = pnames[1:]
        for pname in extra_param_names:
            spec = extras.get(pname)
            if pname not in existing and pname not in extras:
                raise ValueError(
                    f"with_prologue() parameter {pname!r} is not in kernel params "
                    "and not declared in extra_params="
                )
            ptype, idx_axes = _resolve_extra_param(
                pname, spec, in_type, existing, term, "with_prologue()"
            )
            if ptype is not None:
                added.append((pname, ptype))
            extra_axes[pname] = idx_axes

    cast_dt = normalize_dtype(cast) if cast is not None else None
    new_params: list[tuple[str, Any]] = []
    seen_names = {n for n, _ in term.params}
    for pname, ptype in term.params:
        if pname == in_name and cast_dt is not None and isinstance(ptype, ArrType):
            new_params.append((pname, dataclasses.replace(ptype, dtype=cast_dt)))
        else:
            new_params.append((pname, ptype))
    for pname, ptype in added:
        if pname not in seen_names:
            new_params.append((pname, ptype))
            seen_names.add(pname)

    def _rewrite_reads(node: Any) -> Any:
        if prologue is None:
            return node

        def _walk(cur: Any) -> Any:
            if isinstance(cur, Reduction):
                return dataclasses.replace(
                    cur,
                    body=_walk(cur.body),
                    clause=_walk(cur.clause) if cur.clause is not None else None,
                )
            if (
                isinstance(cur, SUBSCRIPT_TYPES)
                and isinstance(cur.aggregate, VAR_TYPES)
                and cur.aggregate.name == in_name
            ):
                new_idx = _walk(cur.index)
                idx_tuple = new_idx if isinstance(new_idx, tuple) else (new_idx,)
                read_expr = Subscript(cur.aggregate, new_idx)
                args = [read_expr]
                for pname in extra_param_names:
                    args.append(_index_expr(pname, extra_axes[pname], idx_tuple))
                return prologue(*args)
            return _rebuild_expr_children(cur, _walk)

        return _walk(node)

    new_stmts = tuple(
        dataclasses.replace(
            stmt,
            expr=_rewrite_reads(stmt.expr),
            guard=_rewrite_reads(stmt.guard) if stmt.guard is not None else None,
            lets=tuple(_rewrite_reads(le) for le in stmt.lets),
        )
        for stmt in term.stmts
    )

    new_term = dataclasses.replace(
        term,
        name=f"{term.name}_prologue_{in_name}",
        params=tuple(new_params),
        stmts=new_stmts,
        post=None,
    )
    text = f"with_prologue({in_name!r})"
    recipe = (
        "with_prologue",
        (in_name, prologue),
        {"extra_params": extra_params, "cast": cast},
    )
    return _discharge_and_wrap(
        schedule,
        new_term,
        kind="prologue-fusion",
        step_name="prologue",
        text=text,
        recipe=recipe,
        statement_text=f"fused prologue view onto input {in_name!r} of {term.name}",
        provenance={
            "input": in_name,
            "added_params": [n for n, _ in added],
            "cast": str(cast_dt) if cast_dt is not None else None,
        },
    )
