"""Dynamic multi-tile waterfall lowering with ISL partition proofs (Pass #3)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from lanky.ir import Subscript as _lanky_Subscript
from lanky.ir import Var as _lanky_Var

__all__ = [
    "WaterfallSchedule",
    "WaterfallStrip",
    "tile_waterfall",
]


@dataclass(frozen=True)
class WaterfallStrip:
    """One greedy strip stage of a dynamic multi-tile waterfall partition."""

    width: int
    start_py: str
    count_py: str
    end_py: str
    isl_set: Any = None


@dataclass(frozen=True)
class WaterfallSchedule:
    """Result of :meth:`Schedule.tile_waterfall` / :func:`tile_waterfall`."""

    kernel: Any
    schedule: Any
    source: str
    orig_kernel: Any
    loop: str
    widths: tuple[int, ...]
    strips: tuple[WaterfallStrip, ...]
    hoisted: tuple[str, ...]
    partition_fact: Any
    disjoint_fact: Any
    obligations: tuple[Any, ...]
    target: str = "c"
    quantized: Any = None

    def facts(self) -> tuple[Any, ...]:
        """All formal facts: ISL partition, disjointness, kernel, and quant facts."""
        extra = self.quantized.facts() if self.quantized is not None else ()
        return (self.partition_fact, self.disjoint_fact, *self.obligations, *extra)

    def emit_code(self, *, simd128: bool = True, relaxed_simd: bool = False) -> str:
        """Emit C99 or freestanding Wasm C99 code for the waterfall schedule."""
        from loopty.backends.protocol import get_target_caps

        if get_target_caps(self.target).is_wasm:
            from loopty.backends.wasm import emit_wasm_c

            return emit_wasm_c(
                self.schedule, simd128=simd128, relaxed_simd=relaxed_simd
            )
        from loopty.backends.executor import emit_code

        return emit_code(self.schedule)

    def compile_wasm(
        self,
        *,
        simd128: bool = True,
        relaxed_simd: bool = False,
        opt_level: int = 3,
        fast_math: bool | None = None,
    ) -> Any:
        """Compile this waterfall schedule into a standalone ``.wasm`` module."""
        from loopty.backends.protocol import get_target_caps
        from loopty.backends.wasm import compile_wasm

        sched = (
            self.schedule
            if get_target_caps(self.schedule.target).is_wasm
            else self.schedule.retarget("wasm")
        )
        return compile_wasm(
            sched,
            simd128=simd128,
            relaxed_simd=relaxed_simd,
            opt_level=opt_level,
            fast_math=fast_math,
        )

    def run(
        self,
        *args: Any,
        executor: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Execute the waterfall kernel natively or via a compiled executor."""
        if self.quantized is not None and (args or "packed" in kwargs):
            packed = args[0] if len(args) >= 1 else kwargs.pop("packed")
            x = args[1] if len(args) >= 2 else kwargs.pop("x")
            bias = args[2] if len(args) >= 3 else kwargs.pop("bias", None)
            call_kwargs, out_shape, nt = self.quantized._build_call_kwargs(
                packed, x, bias=bias
            )
            if self.quantized.is_batched and nt == 0:
                return np.zeros(out_shape, dtype=np.float32)
            if executor is None or executor == "native":
                self.kernel(**call_kwargs)
            elif isinstance(executor, str):
                from loopty.backends.executor import LoopyExecutor

                sched = (
                    self.schedule
                    if self.schedule.target == executor
                    else self.schedule.retarget(executor)
                )
                LoopyExecutor(target=executor).run(sched, **call_kwargs)
            else:
                executor.run(self.schedule, **call_kwargs)
            return np.ascontiguousarray(
                call_kwargs[self.quantized.out_name].reshape(out_shape)
            )

        if executor is None or executor == "native":
            return self.kernel(*args, **kwargs)
        if isinstance(executor, str):
            from loopty.backends.executor import LoopyExecutor

            sched = (
                self.schedule
                if self.schedule.target == executor
                else self.schedule.retarget(executor)
            )
            return LoopyExecutor(target=executor).run(sched, *args, **kwargs)
        return executor.run(self.schedule, *args, **kwargs)


# ---------------------------------------------------------------------------


def _build_strip_expressions(
    extent_py: str,
    extent_isl: str,
    widths: tuple[int, ...],
) -> tuple[list[WaterfallStrip], list[tuple[str, str]]]:
    """Construct exact greedy strip bounds in both Python and ISL syntax."""
    strips: list[WaterfallStrip] = []
    isl_bounds: list[tuple[str, str]] = []

    start_py = "0"
    start_isl = "0"
    for w in widths:
        rem_py = extent_py if start_py == "0" else f"({extent_py} - {start_py})"
        rem_isl = extent_isl if start_isl == "0" else f"({extent_isl} - {start_isl})"
        if w == 1:
            count_py = rem_py
            end_py = extent_py
            end_isl = extent_isl
        else:
            count_py = f"({rem_py} // {w})"
            step_py = f"({w} * {count_py})"
            end_py = step_py if start_py == "0" else f"({start_py} + {step_py})"
            step_isl = f"({w} * floor({rem_isl} / {w}))"
            end_isl = step_isl if start_isl == "0" else f"({start_isl} + {step_isl})"

        strips.append(
            WaterfallStrip(
                width=w,
                start_py=start_py,
                count_py=count_py,
                end_py=end_py,
            )
        )
        isl_bounds.append((start_isl, end_isl))
        start_py = end_py
        start_isl = end_isl

    return strips, isl_bounds


def _prove_waterfall_partition(
    owner: str,
    loop_name: str,
    widths: Sequence[int],
    extent_py: str,
) -> tuple[tuple[WaterfallStrip, ...], Any, Any]:
    """Validate ``widths`` and prove exhaustive, disjoint partition in ISL."""
    import islpy as isl
    from lanky.ledger import Fact, Status, fact_id

    from loopty.schedule import IllegalCast

    w_tuple = tuple(widths)
    if not w_tuple:
        raise IllegalCast("tile_waterfall requires a non-empty sequence of widths")
    for w in w_tuple:
        if not isinstance(w, int) or isinstance(w, bool) or w <= 0:
            raise IllegalCast(
                f"tile_waterfall widths must be positive integers, got {w_tuple!r}"
            )
    for a, b in zip(w_tuple, w_tuple[1:], strict=False):
        if a <= b:
            raise IllegalCast(
                f"tile_waterfall widths must be strictly decreasing, got {w_tuple!r}"
            )

    raw_strips, isl_bounds = _build_strip_expressions(extent_py, "T", w_tuple)

    # Build ISL sets S_j = [T] -> { [t] : T >= 0 and start_j <= t < end_j }
    full_dom = isl.Set("[T] -> { [t] : T >= 0 and 0 <= t < T }")
    strip_sets: list[isl.Set] = []
    final_strips: list[WaterfallStrip] = []
    for strip, (lo_isl, hi_isl) in zip(raw_strips, isl_bounds, strict=True):
        s_set = isl.Set(
            f"[T] -> {{ [t] : T >= 0 and {lo_isl} <= t and t < {hi_isl} }}"
        )
        strip_sets.append(s_set)
        final_strips.append(
            WaterfallStrip(
                width=strip.width,
                start_py=strip.start_py,
                count_py=strip.count_py,
                end_py=strip.end_py,
                isl_set=s_set,
            )
        )

    # 1. Pairwise disjointness: S_a ∩ S_b == ∅ for all a < b
    for i, sa in enumerate(strip_sets):
        for j, sb in enumerate(strip_sets[i + 1 :], start=i + 1):
            overlap = sa.intersect(sb)
            if not overlap.is_empty():
                pt = overlap.lexmin().sample_point()
                raise IllegalCast(
                    f"waterfall strips {i} (w={w_tuple[i]}) and {j} "
                    f"(w={w_tuple[j]}) overlap (ISL witness: {pt})"
                )

    # 2. Exhaustive partition: ⋃ S_j == [0, T) for all T >= 0
    union_s = strip_sets[0]
    for s_set in strip_sets[1:]:
        union_s = union_s.union(s_set)

    uncovered = full_dom.subtract(union_s)
    if not uncovered.is_empty():
        pt = uncovered.lexmin().sample_point()
        raise IllegalCast(
            f"tile_waterfall widths={w_tuple!r} leave uncovered tail points "
            f"(must end with 1; ISL counterexample: {pt})"
        )
    extra = union_s.subtract(full_dom)
    if not extra.is_empty():
        pt = extra.lexmin().sample_point()
        raise IllegalCast(
            f"tile_waterfall widths={w_tuple!r} exceed [0, T) "
            f"(ISL counterexample: {pt})"
        )

    if w_tuple[-1] != 1:
        raise IllegalCast(
            f"tile_waterfall widths must end with 1-wide tail, got {w_tuple!r}"
        )

    w_str = ",".join(str(w) for w in w_tuple)
    partition_fact = Fact(
        id=fact_id("waterfall-partition", owner, detail=f"{loop_name}:{w_str}"),
        kind="waterfall-partition",
        statement=(
            f"greedy waterfall strips {w_tuple} over {loop_name} partition "
            f"[0, T) exhaustively for all T >= 0"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=owner,
        provenance={"loop": loop_name, "widths": w_tuple},
    )
    disjoint_fact = Fact(
        id=fact_id("waterfall-disjoint", owner, detail=f"{loop_name}:{w_str}"),
        kind="waterfall-disjoint",
        statement=(
            f"all {len(w_tuple)} waterfall strips {w_tuple} over {loop_name} "
            f"are pairwise disjoint for all T >= 0"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=owner,
        provenance={"loop": loop_name, "widths": w_tuple},
    )
    return tuple(final_strips), partition_fact, disjoint_fact


# ---------------------------------------------------------------------------


def _resolve_loop_name(loop: Any) -> str:
    if isinstance(loop, str):
        return loop
    for attr in ("iname", "name"):
        val = getattr(loop, attr, None)
        if isinstance(val, str) and val:
            return val
    raise TypeError(f"loop must be a loop name string or handle, got {loop!r}")


def _expr_uses_var(expr: Any, var: str) -> bool:
    """Return True if ``var`` appears free anywhere inside ``expr``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        BITWISE_NOT_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, Reduction

    if isinstance(expr, VAR_TYPES):
        return expr.name == var
    if isinstance(expr, Access):
        return any(_expr_uses_var(i, var) for i in expr.indices)
    if isinstance(expr, SUBSCRIPT_TYPES):
        idx = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return _expr_uses_var(expr.aggregate, var) or any(
            _expr_uses_var(i, var) for i in idx
        )
    if isinstance(expr, Reduction):
        if var in expr.inames:
            return False
        return _expr_uses_var(expr.body, var) or (
            expr.clause is not None and _expr_uses_var(expr.clause, var)
        )
    if isinstance(expr, CALL_TYPES):
        return any(_expr_uses_var(p, var) for p in expr.parameters)
    if isinstance(expr, IF_TYPES):
        return (
            _expr_uses_var(expr.condition, var)
            or _expr_uses_var(expr.then, var)
            or _expr_uses_var(expr.else_, var)
        )
    if isinstance(expr, COMPARISON_TYPES):
        return _expr_uses_var(expr.left, var) or _expr_uses_var(expr.right, var)
    if isinstance(
        expr, ADD_TYPES | PRODUCT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
    ):
        return any(_expr_uses_var(c, var) for c in expr.children)
    if isinstance(expr, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
        return _expr_uses_var(expr.numerator, var) or _expr_uses_var(
            expr.denominator, var
        )
    if isinstance(expr, POWER_TYPES):
        return _expr_uses_var(expr.base, var) or _expr_uses_var(expr.exponent, var)
    if isinstance(expr, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
        return _expr_uses_var(expr.child, var)
    if isinstance(expr, tuple):
        return any(_expr_uses_var(x, var) for x in expr)
    return False


def _collect_hoistable_subscripts(
    expr: Any,
    loop_var: str,
    hoist_filter: set[str] | None,
    written: str,
) -> list[Any]:
    """Find array reads inside ``expr`` that do NOT depend on ``loop_var``.

    A read of ``written``, the array the statement stores, is not one: a lane may
    store the cell that the next one reads.
    """
    from loopty.ir.expr import (
        ADD_TYPES,
        BITWISE_NOT_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    found: list[Any] = []
    seen: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, SUBSCRIPT_TYPES):
            arr_name = (
                node.aggregate.name
                if isinstance(node.aggregate, VAR_TYPES)
                else None
            )
            if (
                arr_name not in (None, written)
                and not _expr_uses_var(node, loop_var)
                and (hoist_filter is None or arr_name in hoist_filter)
            ):
                key = repr(node)
                if key not in seen:
                    seen.add(key)
                    found.append(node)
            return
        if isinstance(node, Reduction):
            # Do not hoist reads that depend on reduction binders outside the reduction
            return
        if isinstance(node, CALL_TYPES):
            for p in node.parameters:
                walk(p)
            return
        if isinstance(node, IF_TYPES):
            walk(node.condition)
            walk(node.then)
            walk(node.else_)
            return
        if isinstance(node, COMPARISON_TYPES):
            walk(node.left)
            walk(node.right)
            return
        if isinstance(
            node, ADD_TYPES | PRODUCT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
        ):
            for c in node.children:
                walk(c)
            return
        if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            walk(node.numerator)
            walk(node.denominator)
            return
        if isinstance(node, POWER_TYPES):
            walk(node.base)
            walk(node.exponent)
            return
        if isinstance(node, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
            walk(node.child)

    walk(expr)
    return found


def _replace_subscripts(expr: Any, replacements: Mapping[str, Any]) -> Any:
    """Replace exact subscript nodes matching ``repr(node)`` in ``replacements``."""
    from loopty.ir.layout import _map_term_expr

    def _on_sub(mapper: Any, node: Any) -> Any:
        key = repr(node)
        if key in replacements:
            return replacements[key]
        return type(node)(mapper.rec(node.aggregate), mapper.rec(node.index))

    return _map_term_expr(expr, _on_sub)


def _zero_literal_for_dtype(dtype: Any) -> str:
    """Return a precision-preserving zero literal for ``dtype``."""
    if dtype is np.float32 or dtype == np.dtype(np.float32):
        return "np.float32(0.0)"
    if dtype is np.int32 or dtype == np.dtype(np.int32):
        return "np.int32(0)"
    if dtype is np.int64 or dtype == np.dtype(np.int64):
        return "np.int64(0)"
    return "0.0"


def _split_top_level_sum_reduction(
    expr: Any,
) -> tuple[Any | None, Any | None]:
    """Detect ``init_expr + Reduction(op='sum')`` or bare ``Reduction(op='sum')``."""
    from loopty.ir.expr import ADD_TYPES
    from loopty.ir.term import Reduction

    if isinstance(expr, Reduction) and expr.op == "sum":
        return expr, None
    if isinstance(expr, ADD_TYPES) and len(expr.children) == 2:
        c0, c1 = expr.children
        if isinstance(c0, Reduction) and c0.op == "sum":
            return c0, c1
        if isinstance(c1, Reduction) and c1.op == "sum":
            return c1, c0
    return None, None


def _lane_index_str(strip: WaterfallStrip, g_var: str, lane: int) -> str:
    """Render the exact index ``start + w * g + lane`` cleanly."""
    if strip.width == 1:
        return g_var if strip.start_py == "0" else f"({strip.start_py} + {g_var})"
    scaled = f"({strip.width} * {g_var})"
    base = scaled if strip.start_py == "0" else f"({strip.start_py} + {scaled})"
    return base if lane == 0 else f"({base} + {lane})"


def _stmt_loop_match(stmt: Any, loop_var: str) -> tuple[int, str] | None:
    """Find ``(dim_pos, actual_iname)`` matching ``loop_var`` by iname or spelling."""
    if loop_var in stmt.inames:
        pos = stmt.inames.index(loop_var)
        return pos, stmt.inames[pos]
    spelled = getattr(stmt, "spelled", ())
    for pos, sp in enumerate(spelled):
        if sp == loop_var and pos < len(stmt.inames):
            return pos, stmt.inames[pos]
    return None


def _points(node: Any) -> Any:
    """What the loops of a statement or a sum run over, its condition left out."""
    return node.domain if node.loop_domain is None else node.loop_domain


def _bounds_follow(points: Any, loop_var: str, first: int) -> bool:
    """Whether a loop from the ``first`` on runs as far as ``loop_var`` says."""
    import islpy as isl

    from loopty.schedule.fusion import _isl_dim_bounds

    names = re.compile(rf"\b{re.escape(loop_var)}\b")
    return any(
        bound is not None and names.search(bound)
        for position in range(first, points.dim(isl.dim_type.set))
        for bound in _isl_dim_bounds(points, position)
    )


def _hoists_reduction(stmt: Any, loop_var: str, hoist_filter: set[str] | None) -> bool:
    """Whether ``stmt`` is a sum its lanes accumulate side by side."""
    red, init_expr = _split_top_level_sum_reduction(stmt.expr)
    inside = stmt.inames.index(loop_var) + 1
    return (
        stmt.kind == "assign"
        and stmt.guard is None
        and red is not None
        and len(red.inames) == 1
        and red.clause is None
        and not _expr_uses_var(init_expr, loop_var)
        and bool(_collect_hoistable_subscripts(
            red.body, loop_var, hoist_filter, stmt.assignee.array
        ))
        # the lanes share the loops inside, which then have to be the same for each
        and not _bounds_follow(_points(stmt), loop_var, inside)
        and not _bounds_follow(_points(red), loop_var, inside)
    )


def _emit_waterfall_body(
    term: Any,
    loop_var: str,
    strips: Sequence[WaterfallStrip],
    dom_lookup: Mapping[str, str],
    size_lookup: Mapping[str, str],
    hoist_filter: set[str] | None,
    step: str,
) -> tuple[list[str], tuple[str, ...], list[_Emitted]]:
    """Synthesize zero-padding waterfall loop body for every statement in ``term``.

    The last value has, for each statement of the body in order, its line, the
    statement of ``term`` it runs, the strip and lane, and which part of it.
    """

    from loopty.ir.expr import (
        ADD_TYPES,
        VAR_TYPES,
    )
    from loopty.schedule import IllegalCast
    from loopty.schedule.fusion import (
        _ExprSubstitutor,
        _isl_dim_bounds,
        _render_expr,
        _resolve_loop_iterable,
    )

    params_map = dict(term.params)
    sc_map = dict(getattr(term, "temporaries", ()))
    all_types = {**params_map, **sc_map}
    body_lines: list[str] = []
    hoisted_arrays: list[str] = []
    emitted: list[_Emitted] = []

    def _note_hoist(arr: str) -> None:
        if arr not in hoisted_arrays:
            hoisted_arrays.append(arr)

    def _bound_iterable(
        node: Any, dim_idx: int, loops: Mapping[str, str] | None = None
    ) -> str:
        low, hi_excl = _isl_dim_bounds(_points(node), dim_idx)
        if hi_excl is None or low != "0":
            raise IllegalCast(
                f"{step} illegal: a loop beside {loop_var!r} runs over "
                f"{_points(node)}, and a strip can only repeat a loop from 0 to one "
                "bound. Split the loop or its statement first"
            )
        return _resolve_loop_iterable(
            hi_excl, dom_lookup, {**size_lookup, **(loops or {})}
        )

    for s_idx, stmt in enumerate(term.stmts):
        match = _stmt_loop_match(stmt, loop_var)
        if match is None:
            # Statement does not iterate over `loop_var`: emit verbatim
            indent = "    "
            for k_i, vname in enumerate(stmt.inames):
                it = _bound_iterable(stmt, k_i)
                body_lines.append(f"{indent}for {vname} in {it}:")
                indent += "    "
            if stmt.guard is not None:
                gs = _render_expr(
                    stmt.guard, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
                body_lines.append(f"{indent}if {gs}:")
                indent += "    "
            lhs_idx = ", ".join(
                _render_expr(i, dom_lookup=dom_lookup, size_lookup=size_lookup)
                for i in stmt.assignee.indices
            )
            rhs_s = _render_expr(
                stmt.expr, dom_lookup=dom_lookup, size_lookup=size_lookup
            )
            body_lines.append(f"{indent}{stmt.assignee.array}[{lhs_idx}] = {rhs_s}")
            emitted.append((len(body_lines), stmt, None, 0, "whole"))
            continue

        loop_pos, stmt_loop_var = match
        outer_inames = stmt.inames[:loop_pos]
        inner_inames = stmt.inames[loop_pos + 1 :]
        red, init_expr = _split_top_level_sum_reduction(stmt.expr)

        # Case A: Reduction with loop_var-invariant operands (e.g. GEMM)
        if _hoists_reduction(stmt, stmt_loop_var, hoist_filter):
            assert red is not None
            red_iname = red.inames[0]
            hoist_subs = _collect_hoistable_subscripts(
                red.body, stmt_loop_var, hoist_filter, stmt.assignee.array
            )
            hoist_repl: dict[str, Any] = {}
            hoist_defs: list[tuple[str, Any]] = []
            for h_i, sub_node in enumerate(hoist_subs):
                hvar = f"_hoist_{s_idx}_{h_i}"
                hoist_repl[repr(sub_node)] = _lanky_Var(hvar)
                hoist_defs.append((hvar, sub_node))
                if isinstance(sub_node.aggregate, VAR_TYPES):
                    _note_hoist(sub_node.aggregate.name)

            red_body_hoisted = _replace_subscripts(red.body, hoist_repl)
            red_n_total = red.domain.dim(
                __import__("islpy").dim_type.set
            )
            red_it = _bound_iterable(red, red_n_total - 1)
            out_arr = stmt.assignee.array
            out_dt = all_types[out_arr].dtype
            init_s = (
                _render_expr(
                    init_expr, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
                if init_expr is not None
                else _zero_literal_for_dtype(out_dt)
            )

            # Emit one zero-padding loop nest per greedy waterfall strip
            for st_i, strip in enumerate(strips):
                indent = "    "
                # Spatial loops outside the strip loop so W stays hot in registers
                for k_i, vname in enumerate(stmt.inames):
                    if k_i == loop_pos:
                        continue
                    it = _bound_iterable(stmt, k_i)
                    body_lines.append(f"{indent}for {vname} in {it}:")
                    indent += "    "

                g_var = f"_g{s_idx}_{st_i}"
                body_lines.append(
                    f"{indent}for {g_var} in Fin.loop({strip.count_py}):"
                )
                indent += "    "

                lane_exprs = [
                    _lane_index_str(strip, g_var, lane)
                    for lane in range(strip.width)
                ]
                # 1. Initialize all `w` lanes
                for l_expr in lane_exprs:
                    l_var = _lanky_Var(l_expr)
                    lhs_idx = ", ".join(
                        _render_expr(
                            _ExprSubstitutor({stmt_loop_var: l_var}).rec(idx_e),
                            dom_lookup=dom_lookup,
                            size_lookup=size_lookup,
                        )
                        for idx_e in stmt.assignee.indices
                    )
                    body_lines.append(f"{indent}{out_arr}[{lhs_idx}] = {init_s}")
                first = len(body_lines) - strip.width + 1
                emitted += [
                    (first + n, stmt, st_i, n, "start") for n in range(strip.width)
                ]

                # 2. Inner reduction loop: load hoisted W[r, k] ONCE for all `w` lanes!
                body_lines.append(f"{indent}for {red_iname} in {red_it}:")
                k_indent = indent + "    "
                for hvar, sub_node in hoist_defs:
                    sub_s = _render_expr(
                        sub_node, dom_lookup=dom_lookup, size_lookup=size_lookup
                    )
                    body_lines.append(f"{k_indent}{hvar} = let({sub_s})")
                for l_expr in lane_exprs:
                    l_var = _lanky_Var(l_expr)
                    lhs_idx = ", ".join(
                        _render_expr(
                            _ExprSubstitutor({stmt_loop_var: l_var}).rec(idx_e),
                            dom_lookup=dom_lookup,
                            size_lookup=size_lookup,
                        )
                        for idx_e in stmt.assignee.indices
                    )
                    inc_expr = _ExprSubstitutor({stmt_loop_var: l_var}).rec(
                        red_body_hoisted
                    )
                    inc_s = _render_expr(
                        inc_expr, dom_lookup=dom_lookup, size_lookup=size_lookup
                    )
                    body_lines.append(f"{k_indent}{out_arr}[{lhs_idx}] += {inc_s}")
                first = len(body_lines) - strip.width + 1
                emitted += [
                    (first + n, stmt, st_i, n, "step") for n in range(strip.width)
                ]
            continue

        # Case B: General statement (elementwise map, init, or quantized GEMM accum)
        # Keep outer loops outside the waterfall strips; unroll `w` lanes inside.
        indent = "    "
        for k_i, vname in enumerate(outer_inames):
            it = _bound_iterable(stmt, k_i)
            body_lines.append(f"{indent}for {vname} in {it}:")
            indent += "    "

        # A loop inside that runs as far as `loop_var` says is another for each lane
        own_loops = _bounds_follow(_points(stmt), stmt_loop_var, loop_pos + 1)

        # Detect loop_var-invariant array reads to hoist once across the `w` lanes
        hoist_subs = [] if own_loops else _collect_hoistable_subscripts(
            stmt.expr, stmt_loop_var, hoist_filter, stmt.assignee.array
        )
        hoist_repl_b: dict[str, Any] = {}
        hoist_defs_b: list[tuple[str, Any]] = []
        for h_i, sub_node in enumerate(hoist_subs):
            hvar = f"_h{s_idx}_{h_i}"
            hoist_repl_b[repr(sub_node)] = _lanky_Var(hvar)
            hoist_defs_b.append((hvar, sub_node))
            if isinstance(sub_node.aggregate, VAR_TYPES):
                _note_hoist(sub_node.aggregate.name)

        expr_for_unroll = (
            _replace_subscripts(stmt.expr, hoist_repl_b)
            if hoist_defs_b
            else stmt.expr
        )
        # If stmt is an accumulate (`out[...] = out[...] + inc`), emit `+=` cleanly
        is_acc = stmt.kind == "accumulate"
        acc_inc_expr: Any = None
        if is_acc and isinstance(stmt.expr, ADD_TYPES) and len(stmt.expr.children) == 2:
            # Strip self-read `out[...]` from `out[...] + inc`
            target_sub = _lanky_Subscript(
                _lanky_Var(stmt.assignee.array),
                stmt.assignee.indices[0]
                if len(stmt.assignee.indices) == 1
                else stmt.assignee.indices,
            )
            c0, c1 = stmt.expr.children
            if repr(c0) == repr(target_sub):
                acc_inc_expr = (
                    _replace_subscripts(c1, hoist_repl_b) if hoist_defs_b else c1
                )
            elif repr(c1) == repr(target_sub):
                acc_inc_expr = (
                    _replace_subscripts(c0, hoist_repl_b) if hoist_defs_b else c0
                )

        for st_i, strip in enumerate(strips):
            g_var = f"_g{s_idx}_{st_i}"
            s_indent = indent
            body_lines.append(
                f"{s_indent}for {g_var} in Fin.loop({strip.count_py}):"
            )
            s_indent += "    "
            for inner_off, vname in enumerate(() if own_loops else inner_inames):
                it = _bound_iterable(stmt, loop_pos + 1 + inner_off)
                body_lines.append(f"{s_indent}for {vname} in {it}:")
                s_indent += "    "

            if strip.width > 1 and hoist_defs_b:
                for hvar, sub_node in hoist_defs_b:
                    sub_s = _render_expr(
                        sub_node, dom_lookup=dom_lookup, size_lookup=size_lookup
                    )
                    body_lines.append(f"{s_indent}{hvar} = let({sub_s})")
                active_expr = (
                    acc_inc_expr if acc_inc_expr is not None else expr_for_unroll
                )
            else:
                active_expr = (
                    acc_inc_expr
                    if (acc_inc_expr is not None and not hoist_defs_b)
                    else stmt.expr
                )
                if strip.width == 1 and acc_inc_expr is not None:
                    # Re-extract un-hoisted increment when width == 1
                    c0, c1 = stmt.expr.children
                    target_sub = _lanky_Subscript(
                        _lanky_Var(stmt.assignee.array),
                        stmt.assignee.indices[0]
                        if len(stmt.assignee.indices) == 1
                        else stmt.assignee.indices,
                    )
                    active_expr = c1 if repr(c0) == repr(target_sub) else c0

            for lane in range(strip.width):
                l_expr = _lane_index_str(strip, g_var, lane)
                l_var = _lanky_Var(l_expr)
                l_sub = _ExprSubstitutor({stmt_loop_var: l_var})
                at_lane = {stmt_loop_var: l_expr}
                cur_indent = s_indent
                for inner_off, vname in enumerate(inner_inames if own_loops else ()):
                    it = _bound_iterable(stmt, loop_pos + 1 + inner_off, at_lane)
                    body_lines.append(f"{cur_indent}for {vname} in {it}:")
                    cur_indent += "    "
                if stmt.guard is not None:
                    gs = _render_expr(
                        l_sub.rec(stmt.guard),
                        dom_lookup=dom_lookup,
                        size_lookup=size_lookup,
                        loops=at_lane,
                    )
                    body_lines.append(f"{cur_indent}if {gs}:")
                    cur_indent += "    "

                lhs_idx = ", ".join(
                    _render_expr(
                        l_sub.rec(i),
                        dom_lookup=dom_lookup,
                        size_lookup=size_lookup,
                    )
                    for i in stmt.assignee.indices
                )
                rhs_s = _render_expr(
                    l_sub.rec(active_expr),
                    dom_lookup=dom_lookup,
                    size_lookup=size_lookup,
                    loops=at_lane,
                )
                op_s = "+=" if acc_inc_expr is not None else "="
                body_lines.append(
                    f"{cur_indent}{stmt.assignee.array}[{lhs_idx}] {op_s} {rhs_s}"
                )
                emitted.append((len(body_lines), stmt, st_i, lane, "whole"))

    return body_lines, tuple(hoisted_arrays), emitted


#: A statement of the body: its line in it, counted from 1, the one it runs, its
#: strip and lane, and the part.
_Emitted = tuple[int, Any, int | None, int, str]


def _strip_record(
    old: Any,
    new: Any,
    emitted: Sequence[_Emitted],
    loop_var: str,
    widths: Sequence[int],
    extent: str,
    step: str,
    above: int,
) -> Any:
    """What each statement of the waterfall kernel runs, for the checks of a step.

    ``above`` is the number of lines before the body. A statement whose condition no
    iteration of its lane meets, as ``i % 2 == 0`` in an odd lane, is not in ``new``.
    """
    from pymbolic import parse
    from pymbolic.primitives import Variable

    from loopty.schedule import IllegalCast, rewrites

    written = {above + line: rest for line, *rest in emitted}
    lines = [int(made.where.rpartition(":")[2]) for made in new.stmts]
    if len(set(lines)) != len(lines) or not set(lines) <= set(written):
        raise IllegalCast(
            f"{step} wrote {len(emitted)} statements, and its kernel has "
            f"{len(new.stmts)}: a statement with a condition has to be split first"
        )
    strips, _isl = _build_strip_expressions(f"({extent})", extent, tuple(widths))
    origins = {}
    for made, line in zip(new.stmts, lines, strict=True):
        stmt, strip, lane, part = written[line]
        loops = [Variable(name) for name in made.inames]
        places = dict(zip(stmt.inames, loops, strict=False))
        over = {}
        if strip is not None:
            pos, name = _stmt_loop_match(stmt, loop_var) or (0, "")
            if part != "whole":  # the strip's loop is inside the others
                others = [other for other in stmt.inames if other != name]
                places = dict(zip(others, loops, strict=False))
                pos = len(others)
            if part == "step":
                red, _init = _split_top_level_sum_reduction(stmt.expr)
                over = {red.inames[0]: loops[-1]}
            at = strips[strip]
            places[name] = (
                parse(at.start_py) + at.width * loops[pos] + lane
            )
        origins[made.id] = rewrites.Origin(
            stmt.id, tuple(places.items()), part=part, over=tuple(over.items())
        )
    return rewrites.kept(old, new, step, origins)


def _compile_waterfall_kernel(
    source: str, fn_name: str, extra_globals: Mapping[str, Any] | None = None
) -> Any:
    """Compile synthesized waterfall ``@kernel`` source with math & bitwise ops."""
    from loopty.math import bit_and, fmax, fmin, rint, rshift
    from loopty.schedule.fusion import _compile_kernel_from_source

    merged: dict[str, Any] = {
        "bit_and": bit_and,
        "rshift": rshift,
        "fmax": fmax,
        "fmin": fmin,
        "rint": rint,
    }
    if extra_globals:
        for k, v in extra_globals.items():
            merged.setdefault(k, v)
    return _compile_kernel_from_source(source, fn_name, merged)


def tile_waterfall(
    kernel_or_sched: Any,
    loop: Any,
    widths: Sequence[int] = (8, 4, 1),
    *,
    hoist: str | Sequence[str] | None = None,
    target: str | None = None,
    name: str | None = None,
) -> WaterfallSchedule:
    """Apply ISL-proved dynamic multi-tile waterfall lowering along ``loop``."""
    from lanky.ledger import Status

    from loopty.schedule import IllegalCast, Schedule
    from loopty.schedule.fusion import (
        SOURCE_STARTS,
        _build_size_to_dom_expr,
        _discharge_obligations,
        _format_local_decls,
        _format_param_sig,
        _isl_dim_bounds,
    )
    from loopty.schedule.quantize import QuantizedSchedule
    from loopty.schedule.rewrites import rewritten

    quantized_src: QuantizedSchedule | None = None
    if isinstance(kernel_or_sched, QuantizedSchedule):
        quantized_src = kernel_or_sched
        orig_kernel = kernel_or_sched.kernel
        term = orig_kernel.term
        resolved_target = target or kernel_or_sched.target
    elif isinstance(kernel_or_sched, Schedule):
        orig_kernel = getattr(kernel_or_sched, "_source", kernel_or_sched)
        term = kernel_or_sched.term
        resolved_target = target or kernel_or_sched.target
    else:
        orig_kernel = kernel_or_sched
        term = orig_kernel.term
        resolved_target = target or "c"

    loop_var = _resolve_loop_name(loop)

    # Match `loop_var` by exact iname or source spelling across all statements
    matched_stmts = [
        (stmt, _stmt_loop_match(stmt, loop_var)) for stmt in term.stmts
    ]
    if not any(m is not None for _, m in matched_stmts):
        all_inames = {iname for s in term.stmts for iname in s.inames}
        raise IllegalCast(
            f"loop {loop_var!r} not found in {term.name!r}; "
            f"available loops: {sorted(all_inames)}"
        )

    # Extract symbolic upper bound expression `T` of `loop_var`
    extent_str: str | None = None
    for stmt, m in matched_stmts:
        if m is None:
            continue
        pos, _actual_iname = m
        lo_s, hi_s = _isl_dim_bounds(_points(stmt), pos)
        if lo_s != "0" or hi_s is None:
            raise IllegalCast(
                f"tile_waterfall requires zero-based affine loop 0 <= {loop_var} < T; "
                f"got bounds ({lo_s}, {hi_s}) in {stmt.id}"
            )
        if extent_str is None:
            extent_str = hi_s
        elif extent_str != hi_s:
            raise IllegalCast(
                f"inconsistent extents for loop {loop_var!r}: "
                f"{extent_str!r} vs {hi_s!r}"
            )
    assert extent_str is not None

    # Build Python expression for the runtime extent `T` (e.g. `Y.dom.size`)
    sc_names = set(getattr(term, "scratch", ()))
    scratch_list = [
        (tname, ttype)
        for tname, ttype in getattr(term, "temporaries", ())
        if tname in sc_names
    ]
    dom_lookup, size_lookup = _build_size_to_dom_expr(term.params, scratch_list)
    extent_py = re.sub(
        r"\b[A-Za-z_]\w*\b",
        lambda m: size_lookup.get(m.group(0), m.group(0)),
        extent_str.strip(),
    )

    wf_name = name or f"{term.name}_waterfall_{loop_var}"

    # 1. Formal ISL partition & pairwise disjointness proof
    strips, partition_fact, disjoint_fact = _prove_waterfall_partition(
        wf_name, loop_var, widths, extent_py
    )

    hoist_filter: set[str] | None
    if hoist is None:
        hoist_filter = None
    elif isinstance(hoist, str):
        hoist_filter = {hoist}
    else:
        hoist_filter = {str(h) for h in hoist}

    step = f"tile_waterfall({loop_var!r}, widths={tuple(widths)!r})"
    scoped = [temp.name for temp in term.scoped_temporaries if temp.scope]
    if scoped:
        raise IllegalCast(
            f"{step} illegal: {scoped[0]} is declared inside a loop, and the strips "
            "of one statement run after all those of another. Declare it before "
            "the loops, with a cell for each iteration"
        )

    # 2. Synthesize waterfall @kernel body
    local_lines = _format_local_decls(scratch_list) if scratch_list else []
    body_lines, hoisted_arrays, emitted = _emit_waterfall_body(
        term, loop_var, strips, dom_lookup, size_lookup, hoist_filter, step
    )
    sig_str = _format_param_sig(term.params)
    head = f"@kernel\ndef {wf_name}(\n{sig_str}\n):\n"
    all_body = [*local_lines, *body_lines]
    source = head + "\n".join(all_body)

    extra_ns: dict[str, Any] = {}
    fn = getattr(orig_kernel, "fn", None)
    if fn is not None and hasattr(fn, "__globals__"):
        for k, v in fn.__globals__.items():
            if not k.startswith("__") and k not in extra_ns:
                extra_ns[k] = v

    wf_kernel = _compile_waterfall_kernel(source, wf_name, extra_ns)

    # 3. Trace & discharge ALL Loopty ISL obligations (must be 0 REFUTED!)
    obligations = _discharge_obligations(wf_kernel.term)
    refuted = [f for f in obligations if f.status == Status.REFUTED]
    if refuted:
        details = "; ".join(f"{f.id}: {f.statement}" for f in refuted)
        raise IllegalCast(
            f"waterfall kernel {wf_name!r} failed ISL obligations: {details}"
        )

    # 4. The strips run what the loop ran, in an order its dependences allow
    made = wf_kernel.term
    above = SOURCE_STARTS + head.count("\n") + len(local_lines)
    record = _strip_record(
        term, made, emitted, loop_var, widths, extent_str, step, above
    )
    rewritten(term, made, record)

    wf_sched = Schedule(wf_kernel, target=resolved_target)
    return WaterfallSchedule(
        kernel=wf_kernel,
        schedule=wf_sched,
        source=source,
        orig_kernel=orig_kernel,
        loop=loop_var,
        widths=tuple(widths),
        strips=strips,
        hoisted=hoisted_arrays,
        partition_fact=partition_fact,
        disjoint_fact=disjoint_fact,
        obligations=obligations,
        target=resolved_target,
        quantized=quantized_src,
    )
