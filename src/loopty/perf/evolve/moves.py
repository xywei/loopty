"""Legally verified schedule move enumeration for evolution search."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from loopty.schedule.guards import All, DispatchSchedule, Divisible, Eq, Guard

from .workloads import WorkloadSuite

# {{{ LegalMove & legal_moves


@dataclass(frozen=True)
class LegalMove:
    """One legality-verified candidate schedule transformation."""

    name: str
    description: str
    apply_fn: Callable[[Any], Any]
    category: str
    guard: Guard | None = None

    def apply(self, sched: Any) -> Any:
        """Apply this move to ``sched``."""
        return self.apply_fn(sched)


def _has_refuted_fact(facts: Iterable[Any]) -> bool:
    for fact in facts:
        status = getattr(fact, "status", None)
        if getattr(status, "value", str(status)) == "refuted":
            return True
    return False


def _schedule_is_legally_valid(result: Any) -> bool:
    if result is None:
        return False
    ok, _reason = getattr(result, "buildable", (True, ""))
    if not ok:
        return False
    facts_fn = getattr(result, "facts", None)
    return not (callable(facts_fn) and _has_refuted_fact(facts_fn()))


def _move_result_is_legally_valid(result: Any, base_sched: Any) -> bool:
    """Fast legality validation for a candidate move produced from ``base_sched``."""
    if result is None:
        return False
    ok, _reason = getattr(result, "buildable", (True, ""))
    if not ok:
        return False
    if isinstance(result, DispatchSchedule):
        return _schedule_is_legally_valid(result)

    res_dict = getattr(result, "__dict__", None)
    base_dict = getattr(base_sched, "__dict__", None)
    if res_dict is not None and base_dict is not None and "_facts" in res_dict:
        lazy_attrs = ("_rewrites", "_precomputes", "_tabulates", "_implementations")
        if all(
            len(res_dict.get(attr, ())) == len(base_dict.get(attr, ()))
            for attr in lazy_attrs
        ):
            return not _has_refuted_fact(res_dict["_facts"])
    return _schedule_is_legally_valid(result)


def _active_loop_handles(sched: Any) -> list[tuple[Any, tuple[str, ...]]]:
    """Return ``[(LoopHandle, iname_tuple), ...]`` for all currently active loops."""
    from loopty.ir.handles import Loop

    loops_map = getattr(sched, "_loops", {})
    handles = getattr(sched, "_handles", None)
    if handles is None or not loops_map:
        return []
    out: list[tuple[Any, tuple[str, ...]]] = []
    seen_inames: set[tuple[str, ...]] = set()
    for (binder, made, part), val in loops_map.items():
        if isinstance(val, tuple) and val and val not in seen_inames:
            seen_inames.add(val)
            out.append((Loop(handles, binder, part, made), val))
    return out


def _is_gpu_hw_tag(tag: Any) -> bool:
    if not tag:
        return False
    t = str(tag).strip().lower()
    return t in ("g", "l") or t.startswith(("g.", "l."))


def _iname_extent_and_params(
    entry: Any,
    iname: str,
    term_sizes: set[str],
) -> tuple[int | None, int | None, set[str]]:
    """Return ``(const_extent, max_extent, bound_size_params)`` for ``iname``.

    Unwraps ``namedisl`` objects via :func:`loopty.verify.named.as_isl` so both
    ``loopy 2025.2`` and ``loopy main`` work without falling back to unbounded.
    """
    try:
        import islpy as isl

        from loopty.verify.named import as_isl, as_isl_set

        size_pw = as_isl(entry.get_iname_bounds(iname).size)
        pieces = size_pw.get_pieces()
        if not pieces:
            return None, None, set()
        const_vals: list[int] = []
        all_const = True
        params: set[str] = set()
        for _dom_set, aff in pieces:
            if aff.is_cst():
                const_vals.append(int(aff.get_constant_val().to_python()))
            else:
                all_const = False
            for p in range(aff.dim(isl.dim_type.param)):
                if aff.involves_dims(isl.dim_type.param, p, 1):
                    pname = aff.get_dim_name(isl.dim_type.param, p)
                    if pname in term_sizes:
                        params.add(pname)
        if all_const and const_vals:
            c_ext = max(const_vals)
            return c_ext, c_ext, params
        # Non-constant piecewise extent (e.g. split inner tile bounded by 16):
        # check whether domain has a static constant upper bound.
        max_ext: int | None = None
        dom = as_isl_set(entry.get_inames_domain(iname))
        names = list(dom.get_var_names(isl.dim_type.set))
        if iname in names:
            d = names.index(iname)
            lo_v, hi_v = dom.dim_min_val(d), dom.dim_max_val(d)
            if lo_v.is_int() and hi_v.is_int():
                lo, hi = int(lo_v.to_python()), int(hi_v.to_python())
                if hi >= lo:
                    max_ext = hi - lo + 1
        return None, max_ext, params
    except Exception:  # noqa: BLE001
        return None, None, set(term_sizes)


def _linear_unit_stride_coeff(
    expr: Any, var_name: str, expr_vars: Callable[[Any], set[str]]
) -> bool:
    """Return True iff ``expr`` is affine in ``var_name`` with unit (+1) stride."""
    cls = type(expr).__name__
    if cls == "Variable":
        return expr.name == var_name
    if cls == "Sum":
        matches = [c for c in expr.children if var_name in expr_vars(c)]
        return len(matches) == 1 and _linear_unit_stride_coeff(
            matches[0], var_name, expr_vars
        )
    if cls == "Product":
        found = False
        for child in expr.children:
            if var_name in expr_vars(child):
                if found or not _linear_unit_stride_coeff(child, var_name, expr_vars):
                    return False
                found = True
            elif not (
                isinstance(child, int) and not isinstance(child, bool) and child == 1
            ):
                return False
        return found
    return False


def _is_unit_stride_gpu_loop(entry: Any, iname: str) -> bool:
    """Structural check: ``iname`` has contiguous unit-stride access on GPU."""
    from loopty.perf.roofline import _expr_vars_generic, _walk_expr

    saw_unit_stride = False
    for insn in getattr(entry, "instructions", ()):
        if iname not in getattr(insn, "within_inames", frozenset()):
            continue
        if iname in insn.reduction_inames():
            return False
        for root in (
            getattr(insn, "assignee", None),
            getattr(insn, "expression", None),
        ):
            for node in _walk_expr(root):
                cls = type(node).__name__
                if cls == "Reduction":
                    if iname in _expr_vars_generic(node.expr):
                        return False
                elif cls == "Subscript":
                    idx = node.index_tuple
                    if idx:
                        if any(iname in _expr_vars_generic(ax) for ax in idx[:-1]):
                            return False
                        if iname in _expr_vars_generic(idx[-1]):
                            if not _linear_unit_stride_coeff(
                                idx[-1], iname, _expr_vars_generic
                            ):
                                return False
                            saw_unit_stride = True
    return saw_unit_stride


def _array_read_reused_at(
    entry: Any, arr_name: str, at_inames: tuple[str, ...]
) -> bool:
    """Return True if ``arr_name`` is read by one insn in ``at_inames`` with reuse."""
    from loopty.perf.roofline import _collect_subscripts_generic, _expr_vars_generic

    at_set = set(at_inames)
    readers = [
        insn
        for insn in getattr(entry, "instructions", ())
        if at_set <= getattr(insn, "within_inames", frozenset())
        and arr_name in insn.read_dependency_names()
    ]
    if len(readers) != 1:
        return False
    insn = readers[0]
    other_loops = (set(insn.within_inames) | set(insn.reduction_inames())) - at_set
    if not other_loops:
        return False
    indexed_vars: set[str] = set()
    for sub_arr, idx_t in _collect_subscripts_generic(
        getattr(insn, "expression", None)
    ):
        if sub_arr == arr_name:
            for ax in idx_t:
                indexed_vars |= _expr_vars_generic(ax)
    return bool(other_loops - indexed_vars)


def legal_moves(
    sched: Any,
    *,
    target: str = "cpu",
    include_guarded: bool = True,
    max_moves: int | None = None,
    suite: WorkloadSuite | None = None,
    device: Any = None,
) -> list[LegalMove]:
    """Enumerate applicable, legality-checked candidate moves on ``sched``.

    Every returned :class:`LegalMove` is certified against Loopty's polyhedral
    cast/legality invariants (zero ``IllegalCast``, buildable, zero ``REFUTED``
    facts) so invoking ``move.apply_fn(sched)`` is guaranteed not to raise.
    """
    from loopty.schedule import IllegalCast, UnbuildableSchedule

    if max_moves is not None:
        if (
            isinstance(max_moves, bool)
            or not isinstance(max_moves, int)
            or max_moves < 0
        ):
            raise ValueError(
                f"max_moves must be a non-negative int or None, got {max_moves!r}"
            )
        if max_moves == 0:
            return []

    base_sched = sched.fallback if isinstance(sched, DispatchSchedule) else sched
    t_norm = str(target).strip().lower()
    is_gpu = t_norm in ("gpu", "opencl", "cuda") or t_norm.startswith(
        ("cuda:", "opencl:")
    )
    active = _active_loop_handles(base_sched)
    if not active:
        return []

    # Precompute structural loop and polyhedral metadata once.
    tags: dict[str, str] = dict(getattr(base_sched, "_tags", {}) or {})
    reductions: dict[str, str] = dict(getattr(base_sched, "_reductions", {}) or {})
    reduction_info: dict[str, tuple[str, str]] = dict(
        getattr(base_sched, "_reduction_info", {}) or {}
    )
    int_accs: frozenset[str] = getattr(
        base_sched.term, "integer_accumulations", frozenset()
    )
    term_sizes: set[str] = set(getattr(base_sched.term, "sizes", ()))
    entry = (
        base_sched._kernel.default_entrypoint
        if getattr(base_sched, "_kernel", None) is not None
        else None
    )
    has_any_local_item_tag = any(
        str(t).strip().lower() == "l" or str(t).strip().lower().startswith("l.")
        for t in tags.values()
    )

    all_insns: set[str] = set()
    g0_insns: set[str] = set()
    l0_insns: set[str] = set()
    iname_insns: dict[str, set[str]] = {}
    if entry is not None:
        for insn in getattr(entry, "instructions", ()):
            iid = insn.id
            all_insns.add(iid)
            for n in getattr(insn, "within_inames", frozenset()):
                iname_insns.setdefault(n, set()).add(iid)
                tl = str(tags.get(n, "")).strip().lower()
                if tl == "g.0":
                    g0_insns.add(iid)
                elif tl == "l.0":
                    l0_insns.add(iid)
            for n in insn.reduction_inames():
                iname_insns.setdefault(n, set()).add(iid)

    # Fast polyhedral legality certification preconditions (single O(1) check
    # replaces ~60 speculative Schedule._commit + _buildable_into builds).
    base_valid = _schedule_is_legally_valid(base_sched)
    sched_target = str(getattr(base_sched, "_target", "") or "").strip().lower()
    target_matches = (not is_gpu and sched_target in ("c", "wasm")) or (
        is_gpu and sched_target not in ("c", "wasm", "")
    )
    has_no_deps = (
        not getattr(base_sched, "_deps", ())
        and not getattr(base_sched, "_updates", ())
        and getattr(base_sched, "_deps_total", None) is None
    )
    has_ragged = any(
        any(getattr(t, "ragged", ())) for _, t in getattr(base_sched.term, "params", ())
    )
    has_device_zeros = bool(
        hasattr(base_sched, "_has_device_zeros") and base_sched._has_device_zeros()
    )
    has_complex_state = bool(
        getattr(base_sched, "_atomic", ())
        or getattr(base_sched, "_windows", {})
        or getattr(base_sched, "_parallel_reduce_temps", ())
        or getattr(base_sched.term, "scoped_temporaries", ())
    )
    single_stmt = len(getattr(base_sched.term, "stmts", ())) == 1
    fast_cert = bool(
        base_valid
        and entry is not None
        and target_matches
        and has_no_deps
        and single_stmt
        and not has_ragged
        and not has_device_zeros
        and not has_complex_state
    )
    order_set: set[str] = set(getattr(base_sched, "_order", ()))
    existing_inames: set[str] = (
        (set(entry.inames) if entry is not None else set())
        | order_set
        | set(reductions)
    )

    n_loops = len(active)
    lh_str = [str(lh) for lh, _ in active]
    loop_const_ext: list[int | None] = [None] * n_loops
    loop_max_ext: list[int | None] = [None] * n_loops
    loop_size_params: list[set[str]] = [set() for _ in range(n_loops)]
    loop_is_tagged = [False] * n_loops
    loop_is_hw_mapped = [False] * n_loops
    loop_is_reduction = [False] * n_loops
    loop_insns: list[set[str]] = [set() for _ in range(n_loops)]
    loop_single_order = [False] * n_loops
    loop_split_fast = [False] * n_loops
    loop_simd_fast = [False] * n_loops
    loop_red_exact = [False] * n_loops

    for idx, (lh, inames) in enumerate(active):
        loop_is_tagged[idx] = any(n in tags for n in inames)
        loop_is_hw_mapped[idx] = any(_is_gpu_hw_tag(tags.get(n)) for n in inames)
        loop_is_reduction[idx] = any(n in reductions for n in inames)
        for n in inames:
            loop_insns[idx].update(iname_insns.get(n, ()))

        if entry is not None:
            c_exts: list[int] = []
            m_exts: list[int] = []
            all_const = True
            all_bounded = True
            params: set[str] = set()
            for n in inames:
                ce, me, p = _iname_extent_and_params(entry, n, term_sizes)
                params.update(p)
                if ce is None:
                    all_const = False
                else:
                    c_exts.append(ce)
                if me is None:
                    all_bounded = False
                else:
                    m_exts.append(me)
            loop_const_ext[idx] = min(c_exts) if (all_const and c_exts) else None
            loop_max_ext[idx] = min(m_exts) if (all_bounded and m_exts) else None
            loop_size_params[idx] = params
        else:
            loop_size_params[idx] = set(term_sizes)

        is_sum_split = bool(getattr(lh, "sums", False) and not getattr(lh, "part", ()))
        if len(inames) == 1 and not is_sum_split:
            nm = inames[0]
            in_ord = nm in order_set
            in_red = nm in reductions
            loop_single_order[idx] = in_ord
            if in_red:
                rkey = reductions[nm]
                exact_red = (
                    rkey not in int_accs
                    and reduction_info.get(rkey, (None, "exact"))[1] == "exact"
                )
                loop_red_exact[idx] = exact_red
            else:
                exact_red = False
            names_free = (
                f"{nm}_outer" not in existing_inames
                and f"{nm}_inner" not in existing_inames
            )
            loop_split_fast[idx] = bool(
                fast_cert
                and not loop_is_tagged[idx]
                and names_free
                and (in_ord or in_red)
            )
            loop_simd_fast[idx] = bool(
                fast_cert
                and not is_gpu
                and not loop_is_tagged[idx]
                and (in_ord or (in_red and not exact_red))
            )

    candidates: list[LegalMove] = []

    def _reached_limit() -> bool:
        return max_moves is not None and len(candidates) >= max_moves

    def _add(
        name: str,
        desc: str,
        fn: Callable[[Any], Any],
        cat: str,
        guard: Guard | None = None,
        *,
        cert: bool = False,
    ) -> bool:
        if _reached_limit():
            return False
        if not cert:
            try:
                res = fn(base_sched)
            except (
                IllegalCast,
                UnbuildableSchedule,
                ValueError,
                TypeError,
                RuntimeError,
            ):
                return False
            if not _move_result_is_legally_valid(res, base_sched):
                return False
        candidates.append(LegalMove(name, desc, fn, cat, guard))
        return True

    # 0. Hardware-guided proposals from CalibratedDevice / HardwareProfile
    hw_split_factors: tuple[int, ...] = ()
    hw_tile_pairs: tuple[tuple[int, int], ...] = ()
    if device is not None and not _reached_limit():
        from loopty.perf.autotile import _infer_primary_dtype, derive_tile_plan

        hw_dtype = _infer_primary_dtype(base_sched)
        hw_target = (
            str(getattr(base_sched, "_target", "") or "").strip().lower()
            or ("opencl" if is_gpu else "c")
        )
        hw_plan = derive_tile_plan(device, dtype=hw_dtype, target=hw_target)

        # 0a. Full hardware-adaptive auto_tile(device) move
        _add(
            f"auto_tile_{hw_plan.mr}x{hw_plan.nr}_kc{hw_plan.kc}",
            f"Hardware-adaptive auto_tile({hw_plan.device_label}: "
            f"MRxNR={hw_plan.mr}x{hw_plan.nr}, MC={hw_plan.mc}, "
            f"KC={hw_plan.kc}, NC={hw_plan.nc})",
            lambda s, dev=device: s.auto_tile(dev),
            "autotile",
        )

        # 0b. Hardware-derived 2D micro-tile and cache-tile factors
        if not is_gpu:
            hw_tile_pairs = ((hw_plan.mr, hw_plan.nr),)
            hw_split_factors = tuple(
                dict.fromkeys(
                    f
                    for f in (hw_plan.simd_lanes, hw_plan.nr, hw_plan.mr, hw_plan.kc)
                    if f >= 2
                )
            )
        else:
            hw_tile_pairs = ((hw_plan.wg_m, hw_plan.wg_n),)
            hw_split_factors = tuple(
                dict.fromkeys(
                    f for f in (hw_plan.wg_m, hw_plan.kc) if f >= 2
                )
            )

        # 0c. Explicit 2D hardware-optimal micro-tile move on compatible outer loops
        if n_loops >= 2 and not _reached_limit():
            for ia in range(min(n_loops, 3)):
                if loop_is_tagged[ia] or loop_is_reduction[ia]:
                    continue
                for ib in range(ia + 1, min(n_loops, 3)):
                    if loop_is_tagged[ib] or loop_is_reduction[ib]:
                        continue
                    if entry is not None and not (loop_insns[ia] & loop_insns[ib]):
                        continue
                    la, lb = active[ia][0], active[ib][0]
                    sa, sb = lh_str[ia], lh_str[ib]
                    for tm_f, tn_f in hw_tile_pairs:
                        if _reached_limit():
                            return candidates
                        ext_a, ext_b = loop_max_ext[ia], loop_max_ext[ib]
                        if (ext_a is not None and ext_a <= tm_f) or (
                            ext_b is not None and ext_b <= tn_f
                        ):
                            continue
                        _add(
                            f"hw_tile_{sa}_{sb}_{tm_f}x{tn_f}",
                            f"Hardware-guided tile({sa}, {sb}, {tm_f}, {tn_f}) "
                            f"for {hw_plan.device_label}",
                            lambda s, a=la, b=lb, fm=tm_f, fn=tn_f: s.tile(
                                a, b, fm, fn
                            ),
                            "tiling",
                        )

    # 1. Tiling / splitting (skip tagged loops and oversized factors E <= k)
    base_splits = (4, 8, 16) if not is_gpu else (8, 16, 32)
    split_factors = tuple(dict.fromkeys((*hw_split_factors, *base_splits)))
    for idx, (lh, _inames) in enumerate(active):
        if _reached_limit():
            return candidates
        if loop_is_tagged[idx]:
            continue
        bound_ext, ls = loop_max_ext[idx], lh_str[idx]
        for factor in split_factors:
            if bound_ext is not None and bound_ext <= factor:
                continue
            ok = _add(
                f"split_{ls}_{factor}",
                f"Split loop {ls} by factor {factor}",
                lambda s, h=lh, f=factor: s.split(h, f),
                "tiling",
                cert=loop_split_fast[idx],
            )
            if not ok and not loop_split_fast[idx]:
                break
            if _reached_limit():
                return candidates

    # 2D tiling across pairs of compatible untagged outer loops
    if n_loops >= 2 and not _reached_limit():
        for ia in range(min(n_loops, 3)):
            if loop_is_tagged[ia]:
                continue
            ext_a = loop_max_ext[ia]
            for ib in range(ia + 1, min(n_loops, 3)):
                if loop_is_tagged[ib] or (
                    entry is not None and not (loop_insns[ia] & loop_insns[ib])
                ):
                    continue
                ext_b = loop_max_ext[ib]
                la, lb, sa, sb = active[ia][0], active[ib][0], lh_str[ia], lh_str[ib]
                p_cert = bool(
                    loop_split_fast[ia]
                    and loop_split_fast[ib]
                    and loop_single_order[ia]
                    and loop_single_order[ib]
                )
                for tf in (8, 16):
                    if (ext_a is not None and ext_a <= tf) or (
                        ext_b is not None and ext_b <= tf
                    ):
                        continue
                    ok = _add(
                        f"tile_{sa}_{sb}_{tf}",
                        f"Tile loops ({sa}, {sb}) by ({tf}, {tf})",
                        lambda s, a=la, b=lb, f=tf: s.tile(a, b, f, f),
                        "tiling",
                        cert=p_cert,
                    )
                    if not ok and not p_cert:
                        break
                    if _reached_limit():
                        return candidates

    # 2. Vectorization & unrolling
    for idx, (lh, inames) in enumerate(active):
        if _reached_limit():
            return candidates
        if loop_is_tagged[idx]:
            continue
        bound_ext, ls = loop_max_ext[idx], lh_str[idx]
        if not is_gpu:
            if not loop_red_exact[idx]:
                _add(
                    f"simd_{ls}",
                    f"Mark loop {ls} for SIMD vectorization",
                    lambda s, h=lh: s.simd(h),
                    "vectorization",
                    cert=loop_simd_fast[idx],
                )
                v_cert = loop_split_fast[idx] and loop_simd_fast[idx]
                for w in (4, 8):
                    if bound_ext is not None and bound_ext < w:
                        continue
                    ok = _add(
                        f"vectorize_{ls}_{w}",
                        f"Vectorize loop {ls} with width {w}",
                        lambda s, h=lh, ww=w: s.vectorize(h, ww),
                        "vectorization",
                        cert=v_cert,
                    )
                    if not ok and not v_cert:
                        break
        elif (
            not loop_is_reduction[idx]
            and entry is not None
            and all(_is_unit_stride_gpu_loop(entry, n) for n in inames)
        ):
            for w in (2, 4):
                if bound_ext is not None and (bound_ext < w or bound_ext % w != 0):
                    continue
                _add(
                    f"vectorize_{ls}_{w}",
                    f"Vectorize inner unit-stride loop {ls} (width {w})",
                    lambda s, h=lh, ww=w: s.vectorize(h, ww),
                    "vectorization",
                )
        for uf in (2, 4):
            if bound_ext is not None and bound_ext <= uf:
                continue
            ok = _add(
                f"unroll_{ls}_{uf}",
                f"Unroll loop {ls} by factor {uf}",
                lambda s, h=lh, f=uf: s.unroll(h, f),
                "unrolling",
                cert=loop_split_fast[idx],
            )
            if not ok and not loop_split_fast[idx]:
                break
            if _reached_limit():
                return candidates

    # 3. Parallelism (skip already-mapped loops and occupied GPU axes)
    for idx, (lh, _inames) in enumerate(active):
        if _reached_limit():
            return candidates
        if loop_is_tagged[idx] or loop_is_hw_mapped[idx]:
            continue
        ls = lh_str[idx]
        if not is_gpu:
            if not loop_is_reduction[idx]:
                _add(
                    f"parallel_{ls}",
                    f"Parallelize loop {ls} across host threads",
                    lambda s, h=lh: s.parallel(h),
                    "parallelism",
                    cert=fast_cert and loop_single_order[idx],
                )
        else:
            mi = loop_insns[idx]
            g_cert = bool(
                fast_cert and loop_single_order[idx] and not loop_is_reduction[idx]
            )
            if (
                not loop_is_reduction[idx]
                and not (mi & g0_insns)
                and (not all_insns or all_insns <= (mi | g0_insns))
            ):
                _add(
                    f"on_groups_{ls}",
                    f"Map loop {ls} to GPU work-groups",
                    lambda s, h=lh: s.on_groups(h),
                    "parallelism",
                    cert=g_cert,
                )
            if not (mi & l0_insns) and (not all_insns or all_insns <= (mi | l0_insns)):
                _add(
                    f"on_items_{ls}",
                    f"Map loop {ls} to GPU work-items",
                    lambda s, h=lh: s.on_items(h),
                    "parallelism",
                    cert=g_cert,
                )

    # 4. Local memory staging for read-reused arrays (+1 bank-conflict padding)
    if is_gpu and not has_any_local_item_tag and not _reached_limit():
        arr_handles = getattr(getattr(base_sched, "_source", None), "arrays", None)
        if arr_handles is not None:
            written = {s.assignee.array for s in getattr(base_sched.term, "stmts", ())}
            coords = getattr(getattr(base_sched, "_layout", None), "coords", {})
            outermost = {c[0] for c in coords.values() if c}
            elig = [
                (lh, inames)
                for i, (lh, inames) in enumerate(active)
                if not loop_is_reduction[i]
                and (not outermost or any(n in outermost for n in inames))
            ]
            grp = [
                (lh, inames)
                for lh, inames in elig
                if any(
                    str(tags.get(n, "")).strip().lower().startswith("g.")
                    for n in inames
                )
            ]
            at_cands = (grp or elig)[:2]
            for pname, ptype in base_sched.term.params:
                if _reached_limit():
                    return candidates
                if (
                    not hasattr(ptype, "axes")
                    or pname in written
                    or not hasattr(arr_handles, pname)
                ):
                    continue
                ah = getattr(arr_handles, pname)
                for lh, inames in at_cands:
                    if _reached_limit():
                        return candidates
                    if entry is not None and not _array_read_reused_at(
                        entry, pname, inames
                    ):
                        continue
                    pad_retry = False
                    try:
                        res_pad = base_sched.cache_local(ah, at=lh, pad=1)
                        if _move_result_is_legally_valid(res_pad, base_sched):
                            _add(
                                f"cache_local_{pname}_at_{lh}_pad1",
                                f"Stage read-reused array {pname} in local/shared "
                                f"memory at {lh} with +1 bank-conflict padding",
                                lambda s, a=ah, h=lh: s.cache_local(a, at=h, pad=1),
                                "memory",
                                cert=True,
                            )
                            continue
                        pad_retry = True
                    except (
                        IllegalCast,
                        UnbuildableSchedule,
                        ValueError,
                        TypeError,
                        RuntimeError,
                    ) as exc:
                        if "pad" in str(exc).lower():
                            pad_retry = True
                    if pad_retry and not _reached_limit():
                        _add(
                            f"cache_local_{pname}_at_{lh}",
                            f"Stage read-reused array {pname} in local/shared "
                            f"memory at {lh}",
                            lambda s, a=ah, h=lh: s.cache_local(a, at=h),
                            "memory",
                        )

    # 5. Timsort-style checked guarded specializations (divisible, exact small-N,
    #    accumulation unroll, and 2D tiled fast paths)
    if include_guarded and not _reached_limit():
        seen_gp: set[tuple[Any, ...]] = set()

        # Collect concrete shape frequencies from optional WorkloadSuite
        suite_param_weights: dict[str, dict[int, float]] = {}
        if suite is not None:
            for case in suite.cases:
                for p, v in case.shapes.items():
                    if v > 0:
                        bucket = suite_param_weights.setdefault(p, {})
                        bucket[v] = bucket.get(v, 0.0) + case.weight

        for idx, (lh, _inames) in enumerate(active):
            if _reached_limit():
                return candidates
            if loop_is_tagged[idx] or loop_max_ext[idx] is not None:
                continue
            mi = loop_insns[idx]
            if is_gpu and (
                loop_is_reduction[idx]
                or bool(mi & g0_insns)
                or bool(mi & l0_insns)
                or (
                    bool(all_insns)
                    and not (
                        all_insns <= (mi | g0_insns) and all_insns <= (mi | l0_insns)
                    )
                )
            ):
                continue
            if not is_gpu and loop_red_exact[idx]:
                continue
            s_cert = (
                loop_split_fast[idx] and loop_simd_fast[idx]
                if not is_gpu
                else (
                    loop_split_fast[idx]
                    and loop_single_order[idx]
                    and not loop_is_reduction[idx]
                )
            )
            ls = lh_str[idx]
            for pname in sorted(loop_size_params[idx]):
                observed = suite_param_weights.get(pname, {})
                # 5a. Workload-driven exact small-N / constant-bound full unroll
                if not is_gpu and observed:
                    small_vals = sorted(
                        (v for v in observed if 2 <= v <= 16),
                        key=lambda v: (-observed[v], v),
                    )[:3]
                    for sv in small_vals:
                        if _reached_limit():
                            return candidates
                        key_eq = ("eq_unroll", ls, pname, sv)
                        if key_eq in seen_gp:
                            continue
                        seen_gp.add(key_eq)
                        g_eq = Eq(pname, sv)
                        lbl_eq = f"{pname}_eq{sv}_unroll"

                        def _spec_eq(
                            s: Any,
                            h: Any = lh,
                            gd: Any = g_eq,
                            lb: str = lbl_eq,
                        ) -> Any:
                            return s.specialize_when(
                                gd, lambda br: br.unroll(h), label=lb
                            )

                        _add(
                            f"specialize_eq_{pname}_{sv}_unroll_{ls}",
                            f"Specialize when {pname} == {sv}: "
                            f"unroll({ls}) + fallback",
                            _spec_eq,
                            "guarded_specialization",
                            g_eq,
                        )

                # 5b. Divisible fast paths (default (8, 16) plus observed factors)
                div_factors: list[int] = [8, 16]
                if observed:
                    for extra_w in (4, 32):
                        if any(v >= extra_w and v % extra_w == 0 for v in observed):
                            div_factors.append(extra_w)

                for w in div_factors:
                    if _reached_limit():
                        return candidates
                    if (ls, pname, w) in seen_gp:
                        continue
                    seen_gp.add((ls, pname, w))
                    g, lbl = Divisible(pname, w), f"{pname}_div{w}"
                    if not is_gpu:

                        def _spec(
                            s: Any, h: Any = lh, f: int = w, gd: Any = g, lb: str = lbl
                        ) -> Any:
                            return s.specialize_when(
                                gd, lambda br: br.split(h, f).simd(h.inner), label=lb
                            )

                        desc = (
                            f"Specialize when {pname} % {w} == 0: "
                            f"split({ls}, {w}) + simd({ls}.inner) + fallback"
                        )
                    else:

                        def _spec(
                            s: Any, h: Any = lh, f: int = w, gd: Any = g, lb: str = lbl
                        ) -> Any:
                            return s.specialize_when(
                                gd,
                                lambda br: (
                                    br.split(h, f).on_groups(h.outer).on_items(h.inner)
                                ),
                                label=lb,
                            )

                        desc = (
                            f"Specialize when {pname} % {w} == 0: "
                            f"split({ls}, {w}) + GPU groups/items + fallback"
                        )
                    added_simd = _add(
                        f"specialize_div_{pname}_{w}_{ls}",
                        desc,
                        _spec,
                        "guarded_specialization",
                        g,
                        cert=s_cert and w in (8, 16),
                    )
                    # Also offer split + inner unroll on CPU (essential for
                    # carried-accumulation / reduction / integer-matrix loops
                    # where SIMD on the accumulation axis is illegal!)
                    if not is_gpu and (not added_simd or suite is not None) and w <= 16:
                        if _reached_limit():
                            return candidates
                        lbl_u = f"{pname}_div{w}_unroll"

                        def _spec_unroll(
                            s: Any,
                            h: Any = lh,
                            f: int = w,
                            gd: Any = g,
                            lb: str = lbl_u,
                        ) -> Any:
                            return s.specialize_when(
                                gd, lambda br: br.split(h, f).unroll(h.inner), label=lb
                            )

                        _add(
                            f"specialize_div_{pname}_{w}_unroll_{ls}",
                            f"Specialize when {pname} % {w} == 0: "
                            f"split({ls}, {w}) + unroll({ls}.inner) + fallback",
                            _spec_unroll,
                            "guarded_specialization",
                            g,
                        )

        # 5c. Workload-driven 2D tiled guarded fast paths when suite is supplied
        if suite is not None and not is_gpu and n_loops >= 2 and not _reached_limit():
            for ia in range(min(n_loops, 3)):
                if loop_is_tagged[ia] or loop_max_ext[ia] is not None:
                    continue
                for ib in range(ia + 1, min(n_loops, 3)):
                    if loop_is_tagged[ib] or loop_max_ext[ib] is not None:
                        continue
                    if entry is not None and not (loop_insns[ia] & loop_insns[ib]):
                        continue
                    la, lb = active[ia][0], active[ib][0]
                    sa, sb = lh_str[ia], lh_str[ib]
                    for pa in sorted(loop_size_params[ia]):
                        for pb in sorted(loop_size_params[ib]):
                            if pa == pb:
                                continue
                            obs_a = suite_param_weights.get(pa, {})
                            obs_b = suite_param_weights.get(pb, {})
                            for tf in (8, 16):
                                if _reached_limit():
                                    return candidates
                                if not (
                                    any(v >= tf and v % tf == 0 for v in obs_a)
                                    and any(v >= tf and v % tf == 0 for v in obs_b)
                                ):
                                    continue
                                g2d = All(Divisible(pa, tf), Divisible(pb, tf))
                                lbl2d = f"{pa}_{pb}_tile{tf}"

                                def _spec_2d(
                                    s: Any,
                                    ha: Any = la,
                                    hb: Any = lb,
                                    f: int = tf,
                                    gd: Any = g2d,
                                    lb2: str = lbl2d,
                                ) -> Any:
                                    return s.specialize_when(
                                        gd,
                                        lambda br: br.tile(ha, hb, f, f),
                                        label=lb2,
                                    )

                                _add(
                                    f"specialize_tile2d_{pa}_{pb}_{tf}_{sa}_{sb}",
                                    f"Specialize when {pa} % {tf} == 0 & "
                                    f"{pb} % {tf} == 0: tile({sa}, {sb}, {tf}, {tf})",
                                    _spec_2d,
                                    "guarded_specialization",
                                    g2d,
                                )

    return candidates
