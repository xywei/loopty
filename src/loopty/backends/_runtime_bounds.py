# SPDX-License-Identifier: MIT
"""Call-time bounds checking for compiled kernels with undecided ``in-bounds`` facts.

Returns ``None`` when ISL proves every access in bounds. Flat 1D unguarded RO
indirect accesses use :class:`FastIndirectCheck` (pickle/AOT-serializable); all
other undecided accesses use :class:`CompiledBoundsPlan`, which compiles and
disk-caches a native C99 pre-checker emitted by
:mod:`loopty.backends._runtime_bounds_c`.
"""

from __future__ import annotations

import ctypes
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

__all__ = [
    "CheckedBoundCallPlan",
    "CompiledBoundsPlan",
    "FastIndirectCheck",
    "NeedConcreteFallback",
    "RuntimeBoundsChecker",
    "build_runtime_bounds_checker",
    "has_unproved_in_bounds",
]


class NeedConcreteFallback(Exception):
    """Signal that a runtime edge case requires concrete interpreter fallback."""


@dataclass(frozen=True)
class FastIndirectCheck:
    """Compiled-once descriptor for an unguarded 1D indirect array access."""

    stmt_id: str
    target_array: str
    axis: int
    index_array: str
    offset: int = 0
    scale: int = 1


class _Artifact(NamedTuple):
    fn: Any
    lib: Any
    checks: tuple[Any, ...]
    size_names: tuple[str, ...]
    scalar_params: tuple[tuple[str, Any], ...]
    array_params: tuple[Any, ...]
    table_params: tuple[str, ...]
    c_source: str


_DUMMY_PTR = int(np.zeros(1, dtype=np.int64).ctypes.data)
_BC_VERSION = 11


def has_unproved_in_bounds(basis: Any) -> bool:
    """Return ``True`` if ``basis`` has any unwaived open ``in-bounds`` fact."""
    return basis is not None and any(
        getattr(f, "kind", None) == "in-bounds" for f in basis.open
    )


def _unwrap_host(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value
    fn = getattr(value, "numpy", None)
    return fn() if callable(fn) else value


def _unwrap_array(value: Any) -> np.ndarray | None:
    arr = _unwrap_host(value)
    return arr if isinstance(arr, np.ndarray) else None


def _match_indirect_index(
    expr: Any, loop_var: str, ro_1d: Mapping[str, Any]
) -> tuple[str, int, int] | None:
    """Match ``idx[i]``, ``idx[i] + c``, or ``a * idx[i] + c`` for a 1D RO array."""
    from loopty.ir.expr import ADD_TYPES, PRODUCT_TYPES, SUBSCRIPT_TYPES, VAR_TYPES

    def _sub(node: Any) -> str | None:
        if not isinstance(node, SUBSCRIPT_TYPES):
            return None
        agg, ix = node.aggregate, node.index
        if not isinstance(agg, VAR_TYPES) or agg.name not in ro_1d:
            return None
        if isinstance(ix, tuple):
            if len(ix) != 1:
                return None
            ix = ix[0]
        return agg.name if isinstance(ix, VAR_TYPES) and ix.name == loop_var else None

    def _scaled(node: Any) -> tuple[str, int] | None:
        if (s := _sub(node)) is not None:
            return s, 1
        if isinstance(node, PRODUCT_TYPES):
            found, coeff = None, 1
            for ch in node.children:
                if isinstance(ch, int) and not isinstance(ch, bool):
                    coeff *= int(ch)
                elif found is None and (s := _sub(ch)) is not None:
                    found = s
                else:
                    return None
            return (found, coeff) if found is not None and coeff != 0 else None
        return None

    if (d := _scaled(expr)) is not None:
        return d[0], 0, d[1]
    if isinstance(expr, ADD_TYPES):
        found, scale, offset = None, 1, 0
        for ch in expr.children:
            if isinstance(ch, int) and not isinstance(ch, bool):
                offset += int(ch)
            elif found is None and (sc := _scaled(ch)) is not None:
                found, scale = sc
            else:
                return None
        return (found, offset, scale) if found is not None else None
    return None


def _domain_matches_1d_extent(stmt_domain: Any, iname: str, extent: Any) -> bool:
    import islpy as isl

    if isinstance(extent, int) and not isinstance(extent, bool):
        expected = isl.Set(f"{{ [{iname}] : 0 <= {iname} < {int(extent)} }}")
    else:
        ext = getattr(extent, "name", None)
        if not isinstance(ext, str) or not ext.isidentifier():
            return False
        expected = isl.Set(f"[{ext}] -> {{ [{iname}] : 0 <= {iname} < {ext} }}")
    try:
        al = stmt_domain.align_params(expected.get_space())
        return bool(al.is_equal(expected.align_params(al.get_space())))
    except Exception:  # noqa: BLE001
        return False


def _extract_fast_checks(
    term: Any, open_in_bounds: tuple[Any, ...]
) -> tuple[FastIndirectCheck, ...] | None:
    """Compile open ``in-bounds`` facts into flat 1D fast checks when possible."""
    from lanky.terms import render as _render

    from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
    from loopty.ir.term import Access, ArrType
    from loopty.verify.refusal.core import walk

    if any(getattr(term, k, ()) for k in ("evaluations", "calls", "checks")):
        return None
    written = {s.assignee.array for s in term.stmts}
    dense = {
        nm: t for nm, t in term.params
        if isinstance(t, ArrType) and not any(t.ragged) and t.domain is None
    }
    ro_1d = {nm: t for nm, t in dense.items() if len(t.axes) == 1 and nm not in written}
    by_id = {s.id: s for s in term.stmts}
    checks, seen = [], set()
    for fact in open_in_bounds:
        parts = fact.id.split(":", 4)
        if len(parts) < 5:
            return None
        sid, role, ftext = parts[2], parts[3], parts[4]
        st = by_id.get(sid)
        if st is None or st.guard is not None or st.path or len(st.inames) != 1:
            return None
        iname, subj = st.inames[0], fact.statement.partition(" is in bounds")[0].strip()
        accs: list[tuple[str, tuple[Any, ...]]] = []
        if role in ("write", "acc"):
            accs.append((st.assignee.array, tuple(st.assignee.indices)))
        elif role == "read":
            for nd in walk(st.expr):
                if isinstance(nd, Access):
                    accs.append((nd.array, tuple(nd.indices)))
                elif isinstance(nd, SUBSCRIPT_TYPES) and isinstance(
                    nd.aggregate, VAR_TYPES
                ):
                    ix = nd.index
                    ixs = tuple(ix) if isinstance(ix, tuple) else (ix,)
                    accs.append((nd.aggregate.name, ixs))
        else:
            return None
        hit = False
        for nm, ixs in accs:
            txt = f"{nm}[{', '.join(_render(i) for i in ixs)}]"
            if (
                nm not in dense or (txt != ftext and txt != subj) or len(ixs) != 1
                or (m := _match_indirect_index(ixs[0], iname, ro_1d)) is None
                or not _domain_matches_1d_extent(st.domain, iname, ro_1d[m[0]].axes[0])
            ):
                continue
            chk = FastIndirectCheck(sid, nm, 0, m[0], m[1], m[2])
            if chk not in seen:
                seen.add(chk)
                checks.append(chk)
            hit = True
            break
        if not hit:
            return None
    return tuple(checks) if checks else None


def _extract_ragged(
    raw: Any, p: Any, supplied: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    from loopty.backends.compiled.types import Rows

    if isinstance(raw, Rows):
        va = raw.values
        va = va if va.flags.c_contiguous else np.ascontiguousarray(va)
        oa = raw.offsets
        if oa.dtype != np.int64 or not oa.flags.c_contiguous:
            oa = np.ascontiguousarray(oa, dtype=np.int64)
        return va, oa
    va = _unwrap_host(raw)
    if not isinstance(va, np.ndarray):
        raise NeedConcreteFallback(f"non-Rows ragged param {p.name}")
    if not va.flags.c_contiguous:
        va = np.ascontiguousarray(va)
    if p.offsets_param and p.offsets_param in supplied:
        raw_o = _unwrap_host(supplied[p.offsets_param])
        oa = np.ascontiguousarray(raw_o, dtype=np.int64)
    elif p.counts_param and p.counts_param in supplied:
        cnt = np.asarray(_unwrap_host(supplied[p.counts_param]), dtype=np.int64)
        oa = np.empty(cnt.size + 1, dtype=np.int64)
        oa[0] = 0
        np.cumsum(cnt, out=oa[1:])
    else:
        raise NeedConcreteFallback(f"missing offsets for ragged {p.name}")
    return va, oa


class CompiledBoundsPlan:
    """Disk-cached native C99 runtime bounds checker for a ``Term``."""

    __slots__ = (
        "_checked", "_compiled", "_producers", "_rag_layout", "_rag_owner",
        "_scalars", "_tables", "_tainted", "_tparams", "_temps", "_term", "_term_name",
    )

    def __init__(
        self, term: Any, tainted: set[str], producers: set[str], checked: set[str],
        rag_owner: Mapping[str, str],
        rag_layout: Mapping[str, tuple[str | None, str | None]],
    ) -> None:
        from loopty.backends._runtime_bounds_c import _lir_dt

        self._term, self._term_name = term, getattr(term, "name", "kernel")
        self._tainted, self._producers = set(tainted), set(producers)
        self._checked = set(checked)
        self._rag_owner, self._rag_layout = dict(rag_owner), dict(rag_layout)
        self._compiled: dict[tuple[Any, ...], _Artifact] = {}
        ats = term.array_types
        self._tparams = tuple(
            (nm, typ) for nm, typ in term.params if nm in ats and nm in tainted
        )
        self._scalars = tuple(
            (nm, _lir_dt(typ)) for nm, typ in term.params if nm not in ats
        )
        self._temps = tuple(
            (nm, _lir_dt(typ.dtype)) for nm, typ in term.temporaries if nm in tainted
        )
        self._tables = tuple(
            (nm, _lir_dt(np.asarray(v).dtype))
            for nm, v in term.tables if nm in tainted
        )

    def _resolve(
        self, supplied: Mapping[str, Any] | None
    ) -> tuple[dict[str, Any], dict[str, Any], tuple[Any, ...]]:
        from loopty.backends._runtime_bounds_c import _lir_dt
        from loopty.backends.compiled.types import Rows
        from loopty.ir.lir import types as T

        ad: dict[str, Any] = {}
        sd: dict[str, Any] = {}
        sig: list[tuple[str, str]] = []
        for nm, typ in self._tparams:
            if supplied is None:
                plt = _lir_dt(typ.dtype) or T.I64
            else:
                raw = supplied.get(nm)
                va = raw.values if isinstance(raw, Rows) else _unwrap_host(raw)
                plt_opt = _lir_dt(va.dtype) if isinstance(va, np.ndarray) else None
                if plt_opt is None:
                    raise NeedConcreteFallback(f"unsupported tainted param {nm}")
                plt = plt_opt
            ad[nm] = plt
            sig.append((nm, plt.scalar))
        for nm, slt in self._scalars:
            if slt is None:
                if supplied is None:
                    slt = T.I64
                else:
                    raw = supplied.get(nm)
                    if isinstance(raw, (bool, np.bool_)):
                        slt = T.BOOL
                    elif isinstance(raw, (int, np.integer)):
                        slt = _lir_dt(type(raw)) or T.I64
                    elif isinstance(raw, (float, np.floating)):
                        is_f32 = (
                            isinstance(raw, np.floating) and raw.dtype == np.float32
                        )
                        slt = T.F32 if is_f32 else T.F64
                    else:
                        raise NeedConcreteFallback(f"unsupported scalar {nm}")
            sd[nm] = slt
            sig.append((nm, slt.scalar))
        for pfx, items in (("t", self._temps), ("tbl", self._tables)):
            for nm, tlt in items:
                if tlt is None:
                    raise NeedConcreteFallback(f"unsupported {pfx} dtype {nm}")
                ad[nm] = tlt
                sig.append((f"{pfx}:{nm}", tlt.scalar))
        return ad, sd, tuple(sig)

    def _compile(
        self, ad: Mapping[str, Any], sd: Mapping[str, Any], key: tuple[Any, ...]
    ) -> _Artifact:
        from loopty.backends._runtime_bounds_c import _sid, compile_bounds_check_c

        try:
            dig = hashlib.sha256(
                f"v{_BC_VERSION}:{self._term_name}:{key}".encode()
            ).hexdigest()[:12]
            fn_name = f"loopty_rt_bc_{_sid(self._term_name)}_{dig}"
            built, c_src, meta = compile_bounds_check_c(self, ad, sd, fn_name)
        except Exception as exc:  # noqa: BLE001
            raise NeedConcreteFallback(str(exc)) from exc
        checks, size_names, scalar_params, array_params, table_params = meta
        art = _Artifact(
            built.fn,
            built.lib,
            checks,
            size_names,
            scalar_params,
            array_params,
            table_params,
            c_src,
        )
        self._compiled[key] = art
        return art

    def precompile_default(self) -> None:
        try:
            ad, sd, key = self._resolve(None)
            if key not in self._compiled:
                self._compile(ad, sd, key)
        except NeedConcreteFallback:
            pass

    def check(self, supplied: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
        from loopty.backends._runtime_bounds_c import _BCErr
        from loopty.ir.lir import types as T

        ad, sd, key = self._resolve(supplied)
        art = self._compiled.get(key) or self._compile(ad, sd, key)
        err, keep = _BCErr(), []
        args: list[Any] = [ctypes.byref(err)]
        for sz in art.size_names:
            if (val := sizes.get(sz)) is None:
                raise NeedConcreteFallback(f"missing size {sz}")
            args.append(int(val))
        for nm, sty in art.scalar_params:
            if (raw := supplied.get(nm)) is None:
                raise NeedConcreteFallback(f"missing scalar {nm}")
            val_c = (
                bool(raw)
                if sty == T.BOOL
                else (float(raw) if sty.is_float else int(raw))
            )
            args.append(val_c)
        for p in art.array_params:
            if p.ragged:
                va, oa = _extract_ragged(supplied.get(p.name), p, supplied)
                if oa.ndim != 1 or oa.size < 1:
                    raise NeedConcreteFallback(f"invalid offsets for ragged {p.name}")
                keep.append(oa)
                if p.tainted:
                    keep.append(va)
                    args.append(int(va.ctypes.data) if va.size > 0 else _DUMMY_PTR)
                args.extend((int(oa.ctypes.data), int(oa.size - 1)))
            else:
                arr = _unwrap_host(supplied.get(p.name))
                if not isinstance(arr, np.ndarray) or arr.ndim != p.ndim:
                    raise NeedConcreteFallback(f"non-ndarray dense param {p.name}")
                if p.cloned and not arr.flags.c_contiguous:
                    arr = np.ascontiguousarray(arr)
                if p.tainted:
                    keep.append(arr)
                    args.append(int(arr.ctypes.data) if arr.size > 0 else _DUMMY_PTR)
                args.extend(int(arr.shape[k]) for k in range(p.ndim))
                if p.tainted:
                    args.extend(int(arr.strides[k]) for k in range(p.ndim))
        if art.table_params:
            td = dict(self._term.tables)
            for nm in art.table_params:
                tbl = np.ascontiguousarray(td[nm])
                keep.append(tbl)
                args.append(int(tbl.ctypes.data) if tbl.size > 0 else _DUMMY_PTR)

        art.fn(*args)
        rc = int(err.err_code)
        if rc == 0:
            return
        if rc == 2:
            raise NeedConcreteFallback("OOM in compiled bounds pre-check")
        cid = int(err.check_id)
        if 0 <= cid < len(art.checks):
            m = art.checks[cid]
            if rc == 3:
                raise IndexError(
                    f"{self._term_name}, {m.stmt_id}: {m.array_name!r} "
                    f"index overflowed int64 for axis {m.axis} "
                    f"with size {int(err.bound)}"
                )
            raise IndexError(
                f"{self._term_name}, {m.stmt_id}: {m.array_name!r} "
                f"index {int(err.bad_index)} is out of bounds for axis {m.axis} "
                f"with size {int(err.bound)}"
            )
        raise IndexError(
            f"{self._term_name}: index {int(err.bad_index)} out of bounds "
            f"(size {int(err.bound)})"
        )


class RuntimeBoundsChecker:
    """Validates undecided array subscript bounds at call time before C execution."""

    __slots__ = ("_c_plan", "_fast_checks", "_term", "_term_name", "_written")

    def __init__(
        self,
        term: Any | None,
        fast_checks: tuple[FastIndirectCheck, ...] | None,
        *,
        term_name: str | None = None,
        c_plan: Any | None = None,
    ) -> None:
        self._term, self._fast_checks, self._c_plan = term, fast_checks, c_plan
        self._term_name = (
            term_name if term_name is not None else getattr(term, "name", "kernel")
        )
        self._written = (
            frozenset(s.assignee.array for s in term.stmts) if term else frozenset()
        )

    def serialize_fast(
        self,
    ) -> tuple[str, tuple[tuple[str, str, int, str, int, int], ...]] | None:
        """Return a pickle/digest-safe descriptor when fast checks cover all facts."""
        if self._fast_checks is None:
            return None
        return (
            self._term_name,
            tuple(
                (c.stmt_id, c.target_array, c.axis, c.index_array, c.offset, c.scale)
                for c in self._fast_checks
            ),
        )

    @classmethod
    def from_serialized_fast(
        cls, data: tuple[str, tuple[tuple[Any, ...], ...]]
    ) -> RuntimeBoundsChecker:
        """Reconstruct a fast-only checker from :meth:`serialize_fast`."""
        term_name, rows = data
        return cls(
            None, tuple(FastIndirectCheck(*row) for row in rows), term_name=term_name
        )

    def check(self, supplied: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
        """Raise ``IndexError`` if any undecided access would index out of bounds."""
        if self._fast_checks is not None:
            for c in self._fast_checks:
                idx_a = _unwrap_array(supplied.get(c.index_array))
                tgt_a = _unwrap_array(supplied.get(c.target_array))
                if idx_a is None or tgt_a is None:
                    self._check_concrete(supplied, sizes)
                    return
                if idx_a.size == 0:
                    continue
                bnd, off, sc = int(tgt_a.shape[c.axis]), c.offset, c.scale
                a, b = int(idx_a.min()) * sc + off, int(idx_a.max()) * sc + off
                mn, mx = (a, b) if a <= b else (b, a)
                if mn < 0 or mx >= bnd:
                    bad = next(
                        (
                            v
                            for r in idx_a.reshape(-1)
                            if (v := int(r) * sc + off) < 0 or v >= bnd
                        ),
                        mn if mn < 0 else mx,
                    )
                    raise IndexError(
                        f"{self._term_name}, {c.stmt_id}: {c.target_array!r} "
                        f"index {bad} is out of bounds for axis {c.axis} "
                        f"with size {bnd}"
                    )
            return
        if self._c_plan is not None:
            try:
                self._c_plan.check(supplied, sizes)
                return
            except NeedConcreteFallback:
                pass
        self._check_concrete(supplied, sizes)

    def _check_concrete(
        self, supplied: Mapping[str, Any], sizes: Mapping[str, int]
    ) -> None:
        from loopty.backends.compiled.types import Rows
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal.core import _executor_copy
        from loopty.verify.refusal.driver import _check_concrete_values
        from loopty.verify.refusal.spans import _wrapped_guards

        iso = {
            k: (
                _executor_copy(v.numpy() if isinstance(v, Rows) else v)
                if k in self._written
                else (v.numpy() if isinstance(v, Rows) else v)
            )
            for k, v in supplied.items()
        }
        assert self._term is not None
        flags = {fl for fl, _ in getattr(self._term, "checks", ())}
        with declining():
            refusal = _check_concrete_values(
                self._term, iso, flags, _wrapped_guards(self._term, sizes)
            )
        if refusal is not None:
            raise refusal


def build_runtime_bounds_checker(
    schedule: Any, basis: Any
) -> RuntimeBoundsChecker | None:
    """Return a :class:`RuntimeBoundsChecker` iff ``basis`` has open in-bounds facts."""
    if not has_unproved_in_bounds(basis):
        return None
    term = getattr(schedule, "_term", None)
    if term is None:
        origin = getattr(schedule, "_origin_schedule", None)
        term = getattr(origin, "_term", None) if origin is not None else None
    if term is None:
        return None
    open_ib = tuple(f for f in basis.open if getattr(f, "kind", None) == "in-bounds")
    fast = _extract_fast_checks(term, open_ib)
    c_plan = None
    if fast is None:
        from loopty.backends._runtime_bounds_c import analyze_bounds_plan

        spec = analyze_bounds_plan(term, open_ib)
        if spec is not None:
            c_plan = CompiledBoundsPlan(term, *spec)
            c_plan.precompile_default()
    return RuntimeBoundsChecker(term, fast, c_plan=c_plan)


class CheckedBoundCallPlan:
    """Wrapper around :class:`BoundCallPlan` enforcing undecided subscript bounds."""

    def __init__(
        self, inner: Any, bounds_checker: Any, *,
        term_params: Mapping[str, Any], bound_supplied: Mapping[str, Any],
        sizes: Mapping[str, int],
    ) -> None:
        self._inner, self._bounds_checker = inner, bounds_checker
        self._term_params = dict(term_params)
        self._bound_supplied, self._sizes = dict(bound_supplied), dict(sizes)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def replace(self, **updates: Any) -> CheckedBoundCallPlan:
        return CheckedBoundCallPlan(
            self._inner.replace(**updates), self._bounds_checker,
            term_params=self._term_params,
            bound_supplied={**self._bound_supplied, **updates}, sizes=self._sizes,
        )

    def __call__(self, **overrides: Any) -> Any:
        supplied = (
            {**self._bound_supplied, **overrides} if overrides else self._bound_supplied
        )
        fn = getattr(self._bounds_checker, "check_runtime_bounds", None)
        (fn if callable(fn) else self._bounds_checker.check)(supplied, self._sizes)
        return self._inner(**overrides)
