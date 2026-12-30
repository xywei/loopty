# SPDX-License-Identifier: MIT
"""C99 codegen for runtime bounds pre-checking emitted from ``Term`` + ISL domains.

Emits a standalone C99 pre-check function directly from the kernel's ``Term``
and ISL iteration domains (``isl.AstBuild``):
- Presburger projection eliminates irrelevant loop dimensions.
- Reuses Loopty's UB-free C99 helpers plus overflow-checked ``int64`` index
  arithmetic so wraparound indices are caught before execution.
- Skips untainted FP bodies and reads; clones only written buffers that feed an
  index/guard, freeing every temporary/clone on all exit paths.
"""

from __future__ import annotations

import ctypes
import itertools
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from loopty.ir.lir import types as T
from loopty.ir.lir._c_helpers import (
    _C_MATH_F32,
    _C_MATH_F64,
    emit_c_abs_call,
    emit_c_binary_op,
    emit_c_bitop_call,
    emit_c_helper_defs,
    wrap_c_narrow_int,
)
from loopty.ir.lir.types import LIRType

__all__ = ["analyze_bounds_plan", "compile_bounds_check_c", "emit_bounds_check_c"]


class _BCErr(ctypes.Structure):
    _fields_ = [
        ("err_code", ctypes.c_int32),
        ("check_id", ctypes.c_int32),
        ("bad_index", ctypes.c_int64),
        ("bound", ctypes.c_int64),
    ]


class _CheckMeta(NamedTuple):
    stmt_id: str
    array_name: str
    axis: int


class _ArgSpec(NamedTuple):
    name: str
    ragged: bool
    ndim: int
    tainted: bool
    cloned: bool
    counts_param: str | None = None
    offsets_param: str | None = None

_TYPES: dict[str, tuple[LIRType, Any, int]] = {
    "bool": (T.BOOL, ctypes.c_bool, -1), "uint8": (T.U8, ctypes.c_uint8, 0),
    "int8": (T.I8, ctypes.c_int8, 1), "uint16": (T.U16, ctypes.c_uint16, 2),
    "int16": (T.I16, ctypes.c_int16, 3), "uint32": (T.U32, ctypes.c_uint32, 4),
    "int32": (T.I32, ctypes.c_int32, 5), "uint64": (T.U64, ctypes.c_uint64, 6),
    "int64": (T.I64, ctypes.c_int64, 7), "float32": (T.F32, ctypes.c_float, 8),
    "float64": (T.F64, ctypes.c_double, 9),
}
_DTYPE_LIR = {k: v[0] for k, v in _TYPES.items()}
_LIR_CT = {v[0].scalar: v[1] for v in _TYPES.values()}
_RANK = {v[0].scalar: v[2] for v in _TYPES.values() if v[2] >= 0}
_SORT_LIR = {"Int": T.I64, "Nat": T.I64, "Real": T.F64, "Bool": T.BOOL}
_CMP_UI = {"==": 0, "<": 1, "<=": 2, ">": 3, ">=": 4, "!=": 5}
_CMP_IU = {"==": 0, "<": 3, "<=": 4, ">": 1, ">=": 2, "!=": 5}
_BIT_CALL = {"bit_and": "&", "bit_or": "|", "bit_xor": "^"}
_ATTRS = (
    "operand", "child", "argument", "left", "right", "numerator",
    "denominator", "base", "exponent", "condition", "then", "else_",
    "shift", "shiftee",
)
_I64_MIN_C = "(-9223372036854775807LL - 1LL)"
_ID_RE = re.compile(r"[^A-Za-z0-9_]")

_BC_PREAMBLE = """\
typedef struct {
    int32_t err_code; int32_t check_id; int64_t bad_index; int64_t bound;
} loopty_bc_err_t;
static inline int64_t loopty_bc_add_i64(int64_t a, int64_t b, int32_t *ovf) {
    if ((b > 0LL && a > INT64_MAX - b) || (b < 0LL && a < INT64_MIN - b))
        return (*ovf = 1, 0LL);
    return a + b;
}
static inline int64_t loopty_bc_neg_i64(int64_t a, int32_t *ovf) {
    return a == INT64_MIN ? (*ovf = 1, 0LL) : -a;
}
static inline int64_t loopty_bc_mul_i64(int64_t a, int64_t b, int32_t *ovf) {
    if (!a || !b) return 0LL;
    if ((a == -1LL && b == INT64_MIN) || (b == -1LL && a == INT64_MIN))
        return (*ovf = 1, 0LL);
    int64_t r = (int64_t)((uint64_t)a * (uint64_t)b);
    return r / a != b ? (*ovf = 1, 0LL) : r;
}
static inline int64_t loopty_bc_fdiv_i64(int64_t a, int64_t b, int32_t *ovf) {
    if (!b || (a == INT64_MIN && b == -1LL)) return (*ovf = 1, 0LL);
    int64_t q = a / b, r = a % b;
    return (r && ((r < 0LL) != (b < 0LL))) ? q - 1LL : q;
}
static inline int64_t loopty_bc_mod_i64(int64_t a, int64_t b, int32_t *ovf) {
    if (!b || (a == INT64_MIN && b == -1LL)) return (*ovf = 1, 0LL);
    int64_t r = a % b;
    return (r && ((r < 0LL) != (b < 0LL))) ? r + b : r;
}
static inline uint64_t loopty_bc_fdiv_u64(uint64_t a, uint64_t b, int32_t *ovf) {
    return b ? a / b : (*ovf = 1, 0ULL);
}
static inline uint64_t loopty_bc_mod_u64(uint64_t a, uint64_t b, int32_t *ovf) {
    return b ? a % b : (*ovf = 1, 0ULL);
}
static inline bool loopty_bc_cmp_ui(uint64_t a, int64_t b, int op) {
    if (b < 0LL) return op >= 3;
    uint64_t u = (uint64_t)b;
    return op == 0 ? a == u : op == 1 ? a < u : op == 2 ? a <= u
         : op == 3 ? a > u : op == 4 ? a >= u : a != u;
}
"""


def _sid(name: str) -> str:
    return _ID_RE.sub("_", name)


def _kids(node: Any) -> list[Any]:
    ch = getattr(node, "children", None)
    if ch is not None:
        raw = ch() if callable(ch) else ch
        return list(raw) if isinstance(raw, Iterable) else []
    out = [getattr(node, a) for a in _ATTRS if hasattr(node, a)]
    for sa in ("arguments", "parameters"):
        out.extend(getattr(node, sa, ()))
    return out


def _lir_dt(dt: Any) -> LIRType | None:
    if isinstance(dt, LIRType):
        return dt
    if dt is bool:
        return T.BOOL
    if dt is int:
        return T.I64
    if dt is float:
        return T.F64
    if isinstance(dt, np.dtype):
        return _DTYPE_LIR.get(dt.name)
    if isinstance(dt, type) and issubclass(dt, np.generic):
        return _DTYPE_LIR.get(np.dtype(dt).name)
    nm = getattr(dt, "name", None)
    return (_DTYPE_LIR.get(nm) or _SORT_LIR.get(nm)) if isinstance(nm, str) else None


def _promo(a: LIRType, b: LIRType) -> LIRType:
    if a.scalar == b.scalar:
        return a
    if a == T.BOOL or b == T.BOOL:
        return b if a == T.BOOL else a
    if a.scalar not in _RANK or b.scalar not in _RANK:
        return T.F64
    if (a == T.U64 and b.is_int and b.is_signed) or (
        b == T.U64 and a.is_int and a.is_signed
    ):
        return T.I64
    return a if _RANK[a.scalar] >= _RANK[b.scalar] else b


def _sub_parts(node: Any) -> tuple[str, tuple[Any, ...]] | None:
    from loopty.ir import expr as E
    from loopty.ir.term import Access

    if isinstance(node, Access):
        return node.array, tuple(node.indices)
    if isinstance(node, E.SUBSCRIPT_TYPES) and isinstance(node.aggregate, E.VAR_TYPES):
        ix = node.index
        return node.aggregate.name, (tuple(ix) if isinstance(ix, tuple) else (ix,))
    return None


def _render_acc(arr: str, idxs: Sequence[Any]) -> str:
    from lanky.terms import render as _render

    return f"{arr}[{', '.join(_render(i) for i in idxs)}]"


def _dom_refs(dom: Any, ref_map: Mapping[str, Any]) -> list[Any]:
    return [ref_map[pn] for pn in dom.get_var_names(0) if pn in ref_map]


def _set_names(dom: Any) -> list[str]:
    import islpy as isl

    dt = isl.dim_type.set
    return [dom.get_dim_name(dt, k) for k in range(dom.dim(dt))]


def _expr_refs(
    expr: Any, ref_map: Mapping[str, Any], rag_owner: Mapping[str, str],
    *, _seen: frozenset[str] = frozenset(),
) -> tuple[set[str], set[str]]:
    from loopty.ir import expr as E
    from loopty.ir.term import Reduction

    vs: set[str] = set()
    arrs: set[str] = set()
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (bool, int, float, str, np.generic)):
            continue
        if isinstance(cur, E.VAR_TYPES):
            vs.add(cur.name)
            if cur.name in ref_map and cur.name not in _seen:
                sv, sa = _expr_refs(
                    ref_map[cur.name], ref_map, rag_owner, _seen=_seen | {cur.name}
                )
                vs |= sv
                arrs |= sa
        elif (sp := _sub_parts(cur)) is not None:
            if sp[0] not in rag_owner:
                arrs.add(sp[0])
            stack.extend(sp[1])
        elif isinstance(cur, Reduction):
            import islpy as isl

            bd = set(cur.inames)
            for sub in (cur.body, cur.clause, *_dom_refs(cur.domain, ref_map)):
                if sub is not None:
                    sv, sa = _expr_refs(sub, ref_map, rag_owner, _seen=_seen)
                    vs |= sv - bd
                    arrs |= sa
            vs.update(
                pn
                for pn in cur.domain.get_var_names(isl.dim_type.param)
                if isinstance(pn, str)
            )
        else:
            stack.extend(_kids(cur))
    return vs, arrs


def _axis_proved(idx: Any, shape_e: Any, dom: Any, inames: Sequence[str]) -> bool:
    import islpy as isl

    from loopty.ir import expr as E

    if not isinstance(idx, E.VAR_TYPES) or idx.name not in inames:
        return False
    if isinstance(shape_e, (bool, np.bool_)):
        return False
    if isinstance(shape_e, (int, np.integer)):
        bnd, pd = str(int(shape_e)), ""
    elif isinstance(shape_e, E.VAR_TYPES) and shape_e.name.isidentifier():
        bnd, pd = shape_e.name, f"[{shape_e.name}] -> "
    else:
        return False
    try:
        sn = _set_names(dom)
        if idx.name not in sn:
            return False
        req = isl.Set(f"{pd}{{ [{', '.join(sn)}] : 0 <= {idx.name} < {bnd} }}")
        da = dom.align_params(req.get_space())
        return bool(da.subtract(req.align_params(da.get_space())).is_empty())
    except Exception:  # noqa: BLE001
        return False


def _coupled_dims(dom: Any) -> dict[str, set[str]]:
    import islpy as isl

    names = _set_names(dom)
    out: dict[str, set[str]] = {nm: set() for nm in names}
    for bs in dom.coalesce().get_basic_sets():
        for c in bs.get_constraints():
            aff = c.get_aff()
            pres = [
                names[k] for k in range(len(names))
                if int(aff.get_coefficient_val(isl.dim_type.in_, k).to_python()) != 0
            ]
            if len(pres) > 1:
                for a in pres:
                    out[a].update(b for b in pres if b != a)
    return out


def _project_out(dom: Any, drop: set[str]) -> Any:
    import islpy as isl

    res, dt = dom, isl.dim_type.set
    for k in range(res.dim(dt) - 1, -1, -1):
        if res.get_dim_name(dt, k) in drop:
            res = res.project_out(dt, k, 1)
    return res.coalesce() if drop else res


def _bind_dims(dom: Any, names: Sequence[str]) -> Any:
    import islpy as isl

    res, pt, st = dom, isl.dim_type.param, isl.dim_type.set
    for bnm in names:
        sn = _set_names(res)
        if bnm in sn:
            res = res.move_dims(pt, res.dim(pt), st, sn.index(bnm), 1)
    return res


def _isl_expr_c(ex: Any, nmap: Mapping[str, str], helpers: set[str]) -> str:
    import islpy as isl

    et = ex.get_type()
    if et == isl.ast_expr_type.int:
        v = int(ex.get_val().to_python())
        return _I64_MIN_C if v == -(1 << 63) else f"{v}LL"
    if et == isl.ast_expr_type.id:
        nm = ex.get_id().get_name()
        return nmap.get(nm, nm)
    op, ot = ex.get_op_type(), isl.ast_expr_op_type
    a = [_isl_expr_c(ex.get_op_arg(k), nmap, helpers) for k in range(ex.get_op_n_arg())]
    if op == ot.minus:
        return f"(-({a[0]}))"
    infix: dict[Any, str] = {
        ot.add: "+", ot.sub: "-", ot.mul: "*", ot.div: "/", ot.pdiv_q: "/",
        ot.pdiv_r: "%", ot.eq: "==", ot.le: "<=", ot.lt: "<", ot.ge: ">=",
        ot.gt: ">", getattr(ot, "and_", None): "&&", ot.and_then: "&&",
        getattr(ot, "or_", None): "||", ot.or_else: "||",
    }
    if op in infix:
        return f"(({a[0]}) {infix[op]} ({a[1]}))"
    if op in (ot.fdiv_q, ot.zdiv_r):
        fn = "floordiv_i64" if op == ot.fdiv_q else "mod_i64"
        helpers.add(fn)
        return f"loopty_{fn}({a[0]}, {a[1]})"
    if op in (ot.min, ot.max):
        fn = "min_i64" if op == ot.min else "max_i64"
        helpers.add(fn)
        acc = a[0]
        for nxt in a[1:]:
            acc = f"loopty_{fn}({acc}, {nxt})"
        return acc
    if op in (ot.cond, ot.select):
        return f"(({a[0]}) ? ({a[1]}) : ({a[2]}))"
    raise ValueError(f"Unsupported isl AstExpr op: {op}")


def _isl_node_c(
    node: Any, nmap: dict[str, str], helpers: set[str], out: list[str],
    ind: int, on_user: Callable[[list[str], int], None], fresh: Callable[[str], str],
) -> None:
    import islpy as isl

    pad, nt = "    " * ind, node.get_type()

    def _rec(n: Any, i: int) -> None:
        _isl_node_c(n, nmap, helpers, out, i, on_user, fresh)

    if nt == isl.ast_node_type.block:
        ch = node.block_get_children()
        for k in range(ch.n_ast_node()):
            _rec(ch.get_ast_node(k), ind)
    elif nt == isl.ast_node_type.mark:
        _rec(node.mark_get_node(), ind)
    elif nt == getattr(isl.ast_node_type, "if_", None):
        out.append(f"{pad}if ({_isl_expr_c(node.if_get_cond(), nmap, helpers)}) {{")
        _rec(node.if_get_then_node(), ind + 1)
        if node.if_has_else_node():
            out.append(f"{pad}}} else {{")
            _rec(node.if_get_else_node(), ind + 1)
        out.append(f"{pad}}}")
    elif nt == getattr(isl.ast_node_type, "for_", None):
        raw = node.for_get_iterator().get_id().get_name()
        cit = fresh(f"bc_{_sid(raw)}")
        init = _isl_expr_c(node.for_get_init(), nmap, helpers)
        prev = nmap.get(raw)
        nmap[raw] = cit
        try:
            cond = _isl_expr_c(node.for_get_cond(), nmap, helpers)
            inc = _isl_expr_c(node.for_get_inc(), nmap, helpers)
            out.append(f"{pad}for (int64_t {cit} = {init}; {cond}; {cit} += {inc}) {{")
            _rec(node.for_get_body(), ind + 1)
            out.append(f"{pad}}}")
        finally:
            if prev is None:
                nmap.pop(raw, None)
            else:
                nmap[raw] = prev
    elif nt == isl.ast_node_type.user:
        ex = node.user_get_expr()
        args = [
            _isl_expr_c(ex.get_op_arg(k), nmap, helpers)
            for k in range(1, ex.get_op_n_arg())
        ]
        on_user(args, ind)
    else:
        raise ValueError(f"Unsupported isl AstNode type: {nt}")


class _BoundsCEmitter:
    """Emits a C99 bounds pre-check function for a concrete dtype signature."""

    def __init__(
        self, plan: Any, arr_dts: Mapping[str, LIRType],
        sc_dts: Mapping[str, LIRType], fn_name: str,
    ) -> None:
        self.plan, self.term, self.fn_name = plan, plan._term, fn_name
        self.arr_dts, self.sc_dts = dict(arr_dts), dict(sc_dts)
        self.ref_map: dict[str, Any] = dict(self.term.reflected)
        self.arr_types = self.term.array_types
        self.tables = {nm: np.ascontiguousarray(v) for nm, v in self.term.tables}
        self.written = {s.assignee.array for s in self.term.stmts}
        self.param_arrs = {nm for nm, _ in self.term.params if nm in self.arr_types}
        self.helpers: set[str] = set()
        self.checks: list[_CheckMeta] = []
        self._cnt, self._done = 0, False
        self._allocs: list[str] = []
        self._clones: dict[str, str] = {}
        self._temps: dict[str, str] = {}
        self._tdims: dict[tuple[str, int], str] = {}
        self._nmap: dict[str, str] = {}
        self._vtypes: dict[str, LIRType] = {}
        self._skip: Mapping[str, set[int]] | None = None
        self.size_names: list[str] = []
        self.scalar_params: list[tuple[str, LIRType]] = []
        self.array_params: list[_ArgSpec] = []
        self.table_params: list[str] = []

    def _fresh(self, pfx: str) -> str:
        self._cnt += 1
        return f"_{pfx}_{self._cnt}"

    def _fail(
        self, out: list[str], pad: str, code: str | int, cid: int, bad: str, bnd: str
    ) -> None:
        self._done = True
        out.append(
            f"{pad}err->err_code = {code}; err->check_id = {cid}; "
            f"err->bad_index = (int64_t)({bad}); err->bound = (int64_t)({bnd}); "
            "goto bc_done;"
        )

    def _shape_c(self, arr: str, ax: int, out: list[str], pad: str, sid: str) -> str:
        if arr in self.param_arrs:
            sn, rag = _sid(arr), any(self.arr_types[arr].ragged)
            return f"p_{sn}_nrows" if rag else f"p_{sn}_sh{ax}"
        if arr in self.tables:
            return f"{int(self.tables[arr].shape[ax])}LL"
        if (arr, ax) in self._tdims:
            return self._tdims[(arr, ax)]
        ax_c = self._eval(self.arr_types[arr].axes[ax], out, pad, sid)[0]
        return f"(int64_t)({ax_c})"

    def _guard(
        self, idx_c: str, ity: LIRType, dim_c: str, ovf: str | None,
        sid: str, arr: str, ax: int, out: list[str], pad: str,
    ) -> str:
        cid, dv = len(self.checks), self._fresh("bdim")
        self.checks.append(_CheckMeta(sid, arr, ax))
        out.append(f"{pad}const int64_t {dv} = (int64_t)({dim_c});")
        if ity == T.U64:
            iv = self._fresh("buidx")
            out.append(f"{pad}const uint64_t {iv} = (uint64_t)({idx_c});")
            cond = f"{dv} <= 0LL || {iv} >= (uint64_t){dv}"
            out.append(f"{pad}if ({f'{ovf} || {cond}' if ovf else cond}) {{")
            self._fail(out, pad + "    ", f"({ovf} ? 3 : 1)" if ovf else 1, cid, iv, dv)
            out.append(f"{pad}}}")
            return f"(int64_t){iv}"
        iv = self._fresh("bidx")
        out.append(f"{pad}const int64_t {iv} = (int64_t)({idx_c});")
        if ovf:
            out.append(f"{pad}if ({ovf}) {{")
            self._fail(out, pad + "    ", 3, cid, "0LL", dv)
            out.append(f"{pad}}}")
        out.append(f"{pad}if ({iv} < 0LL || {iv} >= {dv}) {{")
        self._fail(out, pad + "    ", 1, cid, iv, dv)
        out.append(f"{pad}}}")
        return iv

    def _check_row(self, arr: str, idx: Any, out: list[str], pad: str, sid: str) -> str:
        ov = self._fresh("ovf")
        out.append(f"{pad}int32_t {ov} = 0;")
        rc, rt = self._eval(idx, out, pad, sid, in_idx=True, ovf=ov)
        return self._guard(rc, rt, f"p_{_sid(arr)}_nrows", ov, sid, arr, 0, out, pad)

    def _check_idx(
        self, arr: str, idxs: Sequence[Any], out: list[str], pad: str, sid: str,
        *, need_val: bool,
    ) -> tuple[list[str], str | None]:
        if any(self.arr_types[arr].ragged):
            if len(idxs) != 2:
                raise NotImplementedError("Only 2D ragged arrays are supported")
            sn, rv = _sid(arr), self._check_row(arr, idxs[0], out, pad, sid)
            rs, rl, co = self._fresh("rs"), self._fresh("rl"), self._fresh("ovf")
            out.append(
                f"{pad}const int64_t {rs} = p_{sn}_off[{rv}]; "
                f"const int64_t {rl} = p_{sn}_off[{rv} + 1LL] - {rs}; "
                f"int32_t {co} = 0;"
            )
            cc, ct = self._eval(idxs[1], out, pad, sid, in_idx=True, ovf=co)
            return [rv, self._guard(cc, ct, rl, co, sid, arr, 1, out, pad)], rs
        sk = self._skip.get(_render_acc(arr, idxs)) if self._skip else None
        ivs: list[str] = []
        for ax, ix in enumerate(idxs):
            if sk and ax in sk:
                if need_val:
                    ivs.append(f"(int64_t)({self._eval(ix, out, pad, sid)[0]})")
                else:
                    self._check_expr(ix, out, pad, sid)
                continue
            ov = self._fresh("ovf")
            out.append(f"{pad}int32_t {ov} = 0;")
            ic, it = self._eval(ix, out, pad, sid, in_idx=True, ovf=ov)
            dc = self._shape_c(arr, ax, out, pad, sid)
            ivs.append(self._guard(ic, it, dc, ov, sid, arr, ax, out, pad))
        return ivs, None

    def _flat_rm(
        self, arr: str, ivs: Sequence[str], out: list[str], pad: str, sid: str
    ) -> str:
        acc = ivs[0] if ivs else "0LL"
        for k in range(1, len(ivs)):
            acc = f"(({acc}) * ({self._shape_c(arr, k, out, pad, sid)}) + ({ivs[k]}))"
        return acc

    def _load_c(
        self, arr: str, ivs: Sequence[str], rs: str | None, out: list[str], pad: str,
        sid: str,
    ) -> tuple[str, LIRType]:
        ty, sn = self.arr_dts[arr], _sid(arr)
        if rs is not None:
            return f"{self._clones.get(arr, f'p_{sn}_vals')}[({rs}) + ({ivs[1]})]", ty
        loc = (
            self._temps.get(arr) or self._clones.get(arr)
            or (f"tbl_{sn}" if arr in self.tables else None)
        )
        if loc is not None:
            return f"{loc}[{self._flat_rm(arr, ivs, out, pad, sid)}]", ty
        boff = " + ".join(f"({ivs[k]}) * p_{sn}_st{k}" for k in range(len(ivs)))
        return f"(*(const {ty.c_type} *)((const char *)p_{sn} + ({boff or '0LL'})))", ty

    def _check_expr(
        self, expr: Any, out: list[str], pad: str, sid: str,
        *, outer: Sequence[str] = (), ctx: Any = None,
    ) -> None:
        from loopty.ir import expr as E
        from loopty.ir.term import Reduction

        if expr is None or isinstance(
            expr, (bool, int, float, str, np.generic, E.VAR_TYPES)
        ):
            return
        if (sp := _sub_parts(expr)) is not None:
            if sp[0] in self.plan._rag_owner:
                self._check_row(self.plan._rag_owner[sp[0]], sp[1][0], out, pad, sid)
            else:
                self._check_idx(sp[0], sp[1], out, pad, sid, need_val=False)
            return
        if isinstance(expr, E.IF_TYPES):
            out.append(f"{pad}if ({self._eval(expr.condition, out, pad, sid)[0]}) {{")
            self._check_expr(expr.then, out, pad + "    ", sid, outer=outer, ctx=ctx)
            out.append(f"{pad}}} else {{")
            self._check_expr(expr.else_, out, pad + "    ", sid, outer=outer, ctx=ctx)
            out.append(f"{pad}}}")
            return
        if isinstance(expr, (E.LOGICAL_AND_TYPES, E.LOGICAL_OR_TYPES)):
            is_and, kids = isinstance(expr, E.LOGICAL_AND_TYPES), expr.children
            for i, k in enumerate(kids):
                kp = pad + "    " * i
                if i == len(kids) - 1:
                    self._check_expr(k, out, kp, sid, outer=outer, ctx=ctx)
                else:
                    ck = self._eval(k, out, kp, sid)[0]
                    out.append(f"{kp}if ({ck if is_and else f'!({ck})'}) {{")
            out.extend(f"{pad}{'    ' * i}}}" for i in range(len(kids) - 2, -1, -1))
            return
        if isinstance(expr, Reduction):
            self._emit_red(
                expr, out, len(pad) // 4, sid, need_val=False, outer=outer, ctx=ctx
            )
            return
        for c in _kids(expr):
            self._check_expr(c, out, pad, sid, outer=outer, ctx=ctx)

    def _norm_op(self, expr: Any) -> tuple[str, Sequence[Any]] | None:
        import lanky.terms as lt

        from loopty.ir import expr as E

        if isinstance(expr, E.CALL_TYPES):
            f = expr.function
            fn = f.name if isinstance(f, E.VAR_TYPES) else str(f)
            return _BIT_CALL.get(fn, fn), expr.parameters
        if isinstance(expr, E.Cast):
            return "cast", (expr.operand, expr.dtype)
        for cls, op in (
            (E.BITWISE_AND_TYPES, "&"), (E.BITWISE_OR_TYPES, "|"),
            (E.BITWISE_XOR_TYPES, "^"), (E.MIN_TYPES, "min"), (E.MAX_TYPES, "max"),
        ):
            if isinstance(expr, cls):
                return op, expr.children
        if isinstance(expr, E.BITWISE_NOT_TYPES):
            return "bit_not", (expr.child,)
        if isinstance(expr, (E.LEFT_SHIFT_TYPES, E.RIGHT_SHIFT_TYPES)):
            op = "lshift" if isinstance(expr, E.LEFT_SHIFT_TYPES) else "rshift"
            return op, (expr.shiftee, expr.shift)
        if isinstance(expr, E.POWER_TYPES):
            return "pow", (expr.base, expr.exponent)
        if isinstance(expr, (E.QUOTIENT_TYPES, E.FLOORDIV_TYPES, E.REMAINDER_TYPES)):
            op = "/" if isinstance(expr, E.QUOTIENT_TYPES) else (
                "//" if isinstance(expr, E.FLOORDIV_TYPES) else "%"
            )
            return op, (expr.numerator, expr.denominator)
        if isinstance(expr, lt.Abs):
            return "abs", (expr.operand,)
        if isinstance(expr, lt.Elementary):
            return expr.function, (expr.argument,)
        if isinstance(expr, lt.Extremum):
            return expr.function, expr.arguments
        return None

    def _eval(
        self, expr: Any, out: list[str], pad: str, sid: str,
        *, in_idx: bool = False, ovf: str | None = None,
    ) -> tuple[str, LIRType]:
        from loopty.ir import expr as E
        from loopty.ir.term import Reduction

        if isinstance(expr, (bool, np.bool_)):
            return ("true" if bool(expr) else "false"), T.BOOL
        if isinstance(expr, (int, np.integer)):
            ty, iv = _lir_dt(type(expr)) or T.I64, int(expr)
            if ty == T.U64:
                return f"{iv}ULL", T.U64
            if iv == -(1 << 63):
                return _I64_MIN_C, T.I64
            narrow = ty.scalar in ("i8", "i16", "i32", "u8", "u16", "u32")
            return (f"(({ty.c_type}){iv})" if narrow else f"{iv}LL"), ty
        if isinstance(expr, (float, np.floating)):
            is_f32 = isinstance(expr, np.floating) and expr.dtype == np.float32
            ty, fv = (T.F32 if is_f32 else T.F64), float(expr)
            if math.isnan(fv):
                return "NAN", ty
            if math.isinf(fv):
                return ("INFINITY" if fv > 0 else "(-INFINITY)"), ty
            return repr(fv) + ("f" if ty == T.F32 else ""), ty
        if isinstance(expr, E.VAR_TYPES):
            if expr.name in self._nmap:
                return self._nmap[expr.name], self._vtypes.get(expr.name, T.I64)
            if expr.name in self.ref_map:
                return self._eval(
                    self.ref_map[expr.name], out, pad, sid, in_idx=in_idx, ovf=ovf
                )
            raise ValueError(f"Unbound variable in bounds check: {expr.name!r}")
        if (sp := _sub_parts(expr)) is not None:
            nm, idxs = sp
            if nm in self.plan._rag_owner:
                ow = self.plan._rag_owner[nm]
                rv = self._check_row(ow, idxs[0], out, pad, sid)
                v, sn = self._fresh("brlen"), _sid(ow)
                out.append(
                    f"{pad}const int64_t {v} = "
                    f"p_{sn}_off[{rv} + 1LL] - p_{sn}_off[{rv}];"
                )
                return v, T.I64
            ivs, rs = self._check_idx(nm, idxs, out, pad, sid, need_val=True)
            vc, ty = self._load_c(nm, ivs, rs, out, pad, sid)
            v = self._fresh("bval")
            out.append(f"{pad}const {ty.c_type} {v} = {vc};")
            return v, ty
        if isinstance(expr, E.IF_TYPES):
            cc = self._eval(expr.condition, out, pad, sid)[0]
            v = self._fresh("bsel")
            to: list[str] = []
            eo: list[str] = []
            tc, tt = self._eval(
                expr.then, to, pad + "    ", sid, in_idx=in_idx, ovf=ovf
            )
            ec, et = self._eval(
                expr.else_, eo, pad + "    ", sid, in_idx=in_idx, ovf=ovf
            )
            ty = _promo(tt, et)
            out.extend([
                f"{pad}{ty.c_type} {v};", f"{pad}if ({cc}) {{", *to,
                f"{pad}    {v} = ({ty.c_type})({tc});", f"{pad}}} else {{", *eo,
                f"{pad}    {v} = ({ty.c_type})({ec});", f"{pad}}}",
            ])
            return v, ty
        if isinstance(expr, (E.LOGICAL_AND_TYPES, E.LOGICAL_OR_TYPES)):
            is_and, v = isinstance(expr, E.LOGICAL_AND_TYPES), self._fresh("blog")
            c0 = self._eval(expr.children[0], out, pad, sid)[0]
            out.append(f"{pad}bool {v} = (bool)({c0});")
            for nxt in expr.children[1:]:
                out.append(f"{pad}if ({v if is_and else f'!{v}'}) {{")
                cn = self._eval(nxt, out, pad + "    ", sid)[0]
                out.extend([f"{pad}    {v} = (bool)({cn});", f"{pad}}}"])
            return v, T.BOOL
        if isinstance(expr, E.LOGICAL_NOT_TYPES):
            return f"(!({self._eval(expr.child, out, pad, sid)[0]}))", T.BOOL
        if isinstance(expr, E.COMPARISON_TYPES):
            lc, lt_ = self._eval(expr.left, out, pad, sid)
            rc, rt_ = self._eval(expr.right, out, pad, sid)
            op = expr.operator
            if lt_ == T.U64 and rt_.is_int and rt_.is_signed:
                return (
                    f"loopty_bc_cmp_ui((uint64_t)({lc}), (int64_t)({rc}), "
                    f"{_CMP_UI[op]})"
                ), T.BOOL
            if rt_ == T.U64 and lt_.is_int and lt_.is_signed:
                return (
                    f"loopty_bc_cmp_ui((uint64_t)({rc}), (int64_t)({lc}), "
                    f"{_CMP_IU[op]})"
                ), T.BOOL
            ty = _promo(lt_, rt_)
            return f"((({ty.c_type})({lc})) {op} (({ty.c_type})({rc})))", T.BOOL
        if isinstance(expr, (E.ADD_TYPES, E.PRODUCT_TYPES)):
            is_add, ch = isinstance(expr, E.ADD_TYPES), expr.children
            if (
                not is_add and len(ch) == 2 and isinstance(ch[0], (int, np.integer))
                and not isinstance(ch[0], (bool, np.bool_)) and int(ch[0]) == -1
            ):
                ic, it = self._eval(ch[1], out, pad, sid, in_idx=in_idx, ovf=ovf)
                if in_idx and ovf and it == T.I64:
                    return f"loopty_bc_neg_i64((int64_t)({ic}), &{ovf})", T.I64
                return wrap_c_narrow_int(it, f"(-({ic}))"), it
            return self._eval_nary(
                "+" if is_add else "*", ch, out, pad, sid, in_idx=in_idx, ovf=ovf
            )
        if isinstance(expr, Reduction):
            res = self._emit_red(expr, out, len(pad) // 4, sid, need_val=True)
            assert res is not None
            return res
        if (nop := self._norm_op(expr)) is not None:
            return self._eval_op(nop[0], nop[1], out, pad, sid, in_idx=in_idx, ovf=ovf)
        raise NotImplementedError(f"Unsupported Term expr: {type(expr).__name__}")

    def _eval_op(
        self, fn: str, ps: Sequence[Any], out: list[str], pad: str, sid: str,
        *, in_idx: bool, ovf: str | None,
    ) -> tuple[str, LIRType]:
        from loopty.ir import expr as E

        if fn in ("where", "select") and len(ps) == 3:
            return self._eval(
                E.Select(ps[0], ps[1], ps[2]), out, pad, sid, in_idx=in_idx, ovf=ovf
            )
        if fn == "cast" and len(ps) == 2:
            r = ps[1]
            dt = (
                r if isinstance(r, (type, np.dtype, LIRType))
                else getattr(r, "dtype", type(r))
            )
            if (tgt := _lir_dt(dt)) is None:
                raise NotImplementedError(f"Unsupported cast target: {r!r}")
            return f"(({tgt.c_type})({self._eval(ps[0], out, pad, sid)[0]}))", tgt
        if fn in ("&", "|", "^"):
            return self._eval_nary(fn, ps, out, pad, sid)
        if fn in ("min", "max") and len(ps) >= 2:
            return self._eval_nary(fn, ps, out, pad, sid, in_idx=in_idx, ovf=ovf)
        if fn in ("//", "%") and len(ps) == 2:
            lc, lt_ = self._eval(ps[0], out, pad, sid, in_idx=in_idx, ovf=ovf)
            rc, rt_ = self._eval(ps[1], out, pad, sid, in_idx=in_idx, ovf=ovf)
            ty = _promo(lt_, rt_)
            if ty.is_int:
                ov = ovf or self._fresh("ovf")
                if ovf is None:
                    out.append(f"{pad}int32_t {ov} = 0;")
                suf, ct = ("i64", "int64_t") if ty.is_signed else ("u64", "uint64_t")
                nm = "fdiv" if fn == "//" else "mod"
                c = f"loopty_bc_{nm}_{suf}(({ct})({lc}), ({ct})({rc}), &{ov})"
                return (c if ty.scalar == suf else f"(({ty.c_type})({c}))"), ty
            res = emit_c_binary_op(fn, ty, lc, rc, self.helpers)
            return (res or f"({lc}{fn}{rc})"), ty
        ev = [self._eval(p, out, pad, sid) for p in ps]
        if fn == "/" and len(ev) == 2:
            ty = _promo(ev[0][1], ev[1][1])
            ty = T.F64 if ty.is_int else ty
            return f"((({ty.c_type})({ev[0][0]})) / (({ty.c_type})({ev[1][0]})))", ty
        if fn == "pow" and len(ev) == 2:
            ty = _promo(ev[0][1], ev[1][1])
            rc = (
                f"powf({ev[0][0]}, {ev[1][0]})"
                if ty == T.F32
                else f"pow((double)({ev[0][0]}), (double)({ev[1][0]}))"
            )
            return (f"(({ty.c_type})({rc}))" if ty.is_int else rc), ty
        if fn in ("lshift", "rshift") and len(ev) == 2:
            op = "<<" if fn == "lshift" else ">>"
            sc = emit_c_binary_op(op, ev[0][1], ev[0][0], ev[1][0], self.helpers)
            return (sc or f"({ev[0][0]}{op}{ev[1][0]})"), ev[0][1]
        if fn == "bit_not" and len(ev) == 1:
            return wrap_c_narrow_int(ev[0][1], f"(~({ev[0][0]}))"), ev[0][1]
        if fn == "abs" and len(ev) == 1:
            return emit_c_abs_call(ev[0][1], ev[0][0], self.helpers), ev[0][1]
        if len(ev) == 1:
            b = emit_c_bitop_call(fn, ev[0][1], ev[0][0], self.helpers)
            if b is not None:
                return b, T.I32
        if fn in _C_MATH_F64:
            rty = T.F32 if (ev and ev[0][1] == T.F32) else T.F64
            cfn = (_C_MATH_F32 if rty == T.F32 else _C_MATH_F64)[fn]
            return f"{cfn}({', '.join(f'(({rty.c_type})({c}))' for c, _ in ev)})", rty
        raise NotImplementedError(f"Unsupported op in bounds check: {fn!r}")

    def _eval_nary(
        self, op: str, raw: Sequence[Any], out: list[str], pad: str, sid: str,
        *, in_idx: bool = False, ovf: str | None = None,
    ) -> tuple[str, LIRType]:
        kids = [self._eval(a, out, pad, sid, in_idx=in_idx, ovf=ovf) for a in raw]
        ac, at = kids[0]
        for nc, nt in kids[1:]:
            ty = _promo(at, nt)
            if op in ("min", "max"):
                ac = emit_c_binary_op(op, ty, ac, nc, self.helpers) or ac
            elif op in ("+", "*") and in_idx and ovf and ty == T.I64:
                hf = "add" if op == "+" else "mul"
                ac = f"loopty_bc_{hf}_i64((int64_t)({ac}), (int64_t)({nc}), &{ovf})"
            else:
                ac = wrap_c_narrow_int(
                    ty, f"((({ty.c_type})({ac})) {op} (({ty.c_type})({nc})))"
                )
            at = ty
        return ac, at

    def _emit_isl_nest(
        self, dom: Any, inames: Sequence[str], out: list[str], ind: int, sid: str,
        emit_leaf: Callable[[int, Any], None],
        *, bound: Sequence[str] = (), ctx: Any = None,
    ) -> None:
        import islpy as isl

        if dom.is_empty():
            return
        ipos = {nm: i for i, nm in enumerate(inames)}
        ref_lv: dict[int, list[str]] = {}
        for p in dom.get_var_names(isl.dim_type.param):
            if p in self.ref_map and p not in self._nmap:
                rv, _ = _expr_refs(self.ref_map[p], self.ref_map, self.plan._rag_owner)
                ref_lv.setdefault(
                    max((ipos[v] for v in rv if v in ipos), default=-1), []
                ).append(p)

        def _bind_refs(rps: Sequence[str], pad: str) -> None:
            for rp in rps:
                cv = self._fresh(f"ref_{_sid(rp)}")
                rc = self._eval(self.ref_map[rp], out, pad, sid)[0]
                out.append(f"{pad}const int64_t {cv} = (int64_t)({rc});")
                self._nmap[rp], self._vtypes[rp] = cv, T.I64

        saved_outer = (dict(self._nmap), dict(self._vtypes))
        _bind_refs(ref_lv.get(-1, ()), "    " * ind)
        try:
            splits = sorted(lv for lv in ref_lv if lv >= 0)
            ce = splits[0] + 1 if splits else len(inames)
            chunk, rest = list(inames[:ce]), list(inames[ce:])
            frefs = {rp for lv, rps in ref_lv.items() if lv >= ce - 1 for rp in rps}
            cd = _project_out(_bind_dims(dom, bound), set(rest))
            pt, st = isl.dim_type.param, isl.dim_type.set
            for fr in sorted(frefs):
                pns = list(cd.get_var_names(pt))
                if fr in pns:
                    ns = cd.dim(st)
                    cd = cd.move_dims(st, ns, pt, pns.index(fr), 1).project_out(
                        st, ns, 1
                    )
            cd = cd.coalesce().reset_tuple_id()
            csn = _set_names(cd)
            p_decl = ", ".join(cd.get_var_names(pt))
            pref = f"[{p_decl}] -> " if p_decl else ""
            smap = isl.Map(f"{pref}{{ [{', '.join(csn)}] -> [{', '.join(chunk)}] }}")
            smap = smap.intersect_domain(cd).set_tuple_name(isl.dim_type.in_, "L")
            if ctx is not None:
                cu = ctx.params().align_params(cd.params().get_space())
                smap = smap.align_params(cu.get_space())
            else:
                cu = isl.Set.universe(cd.params().get_space())
            ast = isl.AstBuild.from_context(cu).node_from_schedule_map(
                isl.UnionMap.from_map(smap)
            )
            nctx = cd
            for _ in range(len(chunk)):
                nctx = nctx.move_dims(pt, nctx.dim(pt), st, 0, 1)

            def _on_user(arg_cs: list[str], inner_i: int) -> None:
                saved_in = (dict(self._nmap), dict(self._vtypes))
                for nm, ac in zip(csn, arg_cs, strict=True):
                    self._nmap[nm], self._vtypes[nm] = ac, T.I64
                try:
                    if rest:
                        _bind_refs(ref_lv.get(ce - 1, ()), "    " * inner_i)
                        self._emit_isl_nest(
                            dom, rest, out, inner_i, sid, emit_leaf,
                            bound=(*bound, *chunk), ctx=nctx,
                        )
                    else:
                        emit_leaf(inner_i, nctx)
                finally:
                    self._nmap, self._vtypes = saved_in

            _isl_node_c(ast, self._nmap, self.helpers, out, ind, _on_user, self._fresh)
        finally:
            self._nmap, self._vtypes = saved_outer

    def _emit_red(
        self, red: Any, out: list[str], ind: int, sid: str, *, need_val: bool,
        outer: Sequence[str] = (), ctx: Any = None,
    ) -> tuple[str, LIRType] | None:
        from loopty.ir.lir.lower_term import _REDUCTION_COMBINE_OP

        dnames = _set_names(red.domain)
        if need_val:
            ob = [n for n in dnames if n not in red.inames and n in self._nmap]
            dom = red.domain
            aty = (_lir_dt(red.dtype) if red.dtype is not None else None) or (
                T.BOOL if red.op in ("any", "all") else T.I64
            )
            av, comb = self._fresh(f"red_{red.op}"), _REDUCTION_COMBINE_OP[red.op]
            init = {
                "sum": "0.0" if aty.is_float else "0LL",
                "prod": "1.0" if aty.is_float else "1LL",
                "max": "(-INFINITY)" if aty.is_float else _I64_MIN_C,
                "min": "INFINITY" if aty.is_float else "9223372036854775807LL",
                "any": "false", "all": "true",
            }[red.op]
            out.append(f"{'    ' * ind}{aty.c_type} {av} = ({aty.c_type})({init});")
        else:
            ob, aty, av, comb = list(outer), T.I64, "", ""
            dom = _project_out(red.domain, set(dnames) - set(outer) - set(red.inames))

        def _leaf(i: int, lc: Any) -> None:
            ip = "    " * i
            bp = ip + "    " if red.clause is not None else ip
            if red.clause is not None:
                out.append(f"{ip}if ({self._eval(red.clause, out, ip, sid)[0]}) {{")
            if need_val:
                bc = self._eval(red.body, out, bp, sid)[0]
                rhs = (
                    emit_c_binary_op(comb, aty, av, bc, self.helpers)
                    or f"({av} {comb} (({aty.c_type})({bc})))"
                )
                out.append(f"{bp}{av} = {rhs};")
            else:
                self._check_expr(
                    red.body, out, bp, sid, outer=(*ob, *red.inames), ctx=lc
                )
            if red.clause is not None:
                out.append(f"{ip}}}")

        self._emit_isl_nest(dom, red.inames, out, ind, sid, _leaf, bound=ob, ctx=ctx)
        return (av, aty) if need_val else None

    def _analyze_stmt(
        self, st: Any, *, need_rel: bool
    ) -> tuple[dict[str, set[int]], set[str]]:
        from loopty.ir import expr as E
        from loopty.ir.term import Reduction

        skip: dict[str, set[int]] = {}
        needed: set[str] = set()
        ro = self.plan._rag_owner

        def _add_v(ex: Any, bd: set[str]) -> None:
            needed.update(_expr_refs(ex, self.ref_map, ro)[0] - bd)

        def _visit(node: Any, dom: Any, ins: Sequence[str], bd: set[str]) -> None:
            if node is None or isinstance(node, (bool, int, float, str, np.generic)):
                return
            if (sp := _sub_parts(node)) is not None:
                nm, idxs = sp
                typ, proved = self.arr_types.get(nm), set()
                if typ is not None and not any(typ.ragged) and nm not in ro:
                    proved = {
                        ax for ax, ix in enumerate(idxs)
                        if ax < len(typ.axes)
                        and _axis_proved(ix, typ.axes[ax], dom, ins)
                    }
                    if proved:
                        key = _render_acc(nm, idxs)
                        skip[key] = proved if key not in skip else (skip[key] & proved)
                for ax, ix in enumerate(idxs):
                    if need_rel and (nm in ro or ax not in proved):
                        _add_v(ix, bd)
                    _visit(ix, dom, ins, bd)
                return
            if isinstance(node, Reduction):
                rin, rb = (*ins, *node.inames), bd | set(node.inames)
                _visit(node.body, node.domain, rin, rb)
                if node.clause is not None:
                    _visit(node.clause, node.domain, rin, rb)
                    if need_rel:
                        _add_v(node.clause, rb)
                if need_rel:
                    rc = _coupled_dims(node.domain)
                    for ri in node.inames:
                        needed.update(rc.get(ri, set()) - rb)
                    for re_ in _dom_refs(node.domain, self.ref_map):
                        _add_v(re_, rb)
                return
            if need_rel and isinstance(node, E.IF_TYPES):
                _add_v(node.condition, bd)
            for c in _kids(node):
                _visit(c, dom, ins, bd)

        for part in (st.assignee, st.expr, st.guard):
            _visit(part, st.domain, st.inames, set())
        if not need_rel:
            return skip, set()
        for ex in (st.guard, *_dom_refs(st.domain, self.ref_map)):
            if ex is not None:
                _add_v(ex, set())
        coupled, iset = _coupled_dims(st.domain), set(st.inames)
        keep, work = needed & iset, list(needed & iset)
        while work:
            for nb in coupled.get(work.pop(), ()):
                if nb in iset and nb not in keep:
                    keep.add(nb)
                    work.append(nb)
        return skip, keep

    def _emit_stmt_body(
        self, st: Any, out: list[str], ind: int, ctx: Any,
        *, sk: Mapping[str, set[int]] | None, ins: Sequence[str],
    ) -> None:
        pad, prev = "    " * ind, self._skip
        self._skip = sk
        try:
            ip = pad + "    " if st.guard is not None else pad
            if st.guard is not None:
                out.append(f"{pad}if ({self._eval(st.guard, out, pad, st.id)[0]}) {{")
            if st.id in self.plan._producers:
                vc = self._eval(st.expr, out, ip, st.id)[0]
                ivs, rs = self._check_idx(
                    st.assignee.array, st.assignee.indices,
                    out, ip, st.id, need_val=True,
                )
                tgt, tty = st.assignee.array, self.arr_dts[st.assignee.array]
                lhs = (
                    f"{self._clones[tgt]}[({rs}) + ({ivs[1]})]"
                    if rs is not None
                    else (
                        f"{self._temps.get(tgt) or self._clones[tgt]}"
                        f"[{self._flat_rm(tgt, ivs, out, ip, st.id)}]"
                    )
                )
                out.append(f"{ip}{lhs} = ({tty.c_type})({vc});")
            else:
                if st.assignee.array:
                    self._check_expr(st.assignee, out, ip, st.id, outer=ins, ctx=ctx)
                self._check_expr(st.expr, out, ip, st.id, outer=ins, ctx=ctx)
            if st.guard is not None:
                out.append(f"{pad}}}")
        finally:
            self._skip = prev

    def _emit_stateful(
        self, stmts: Sequence[Any], depth: int, bound: Sequence[str],
        ctx: Any, out: list[str], ind: int,
    ) -> None:
        if len(stmts) == 1:
            st = stmts[0]
            sk, _ = self._analyze_stmt(st, need_rel=False)
            self._emit_isl_nest(
                st.domain, st.inames[depth:], out, ind, st.id,
                lambda i, c: self._emit_stmt_body(st, out, i, c, sk=sk, ins=st.inames),
                bound=bound, ctx=ctx,
            )
            return
        if all(len(s.order) > depth for s in stmts):
            for _, giter in itertools.groupby(stmts, key=lambda s: s.order[depth]):
                grp = list(giter)
                if (
                    len(grp) > 1
                    and all(len(s.inames) > depth for s in grp)
                    and len({s.inames[depth] for s in grp}) == 1
                ):
                    sv, ud = grp[0].inames[depth], None
                    for s in grp:
                        dp = _project_out(s.domain, set(s.inames[depth + 1 :]))
                        ud = dp if ud is None else ud.align_params(
                            dp.get_space()
                        ).union(dp.align_params(ud.get_space()))
                    assert ud is not None
                    def _emit_grp(
                        i: int, c: Any, _g: Sequence[Any] = grp, _v: str = sv
                    ) -> None:
                        self._emit_stateful(_g, depth + 1, (*bound, _v), c, out, i)

                    self._emit_isl_nest(
                        ud.coalesce(), (sv,), out, ind, grp[0].id, _emit_grp,
                        bound=bound, ctx=ctx,
                    )
                    continue
                for s in grp:
                    self._emit_stateful([s], depth, bound, ctx, out, ind)
            return
        for s in stmts:
            self._emit_stateful([s], depth, bound, ctx, out, ind)

    def _emit_alloc(
        self, body: list[str], ty: LIRType, cv: str, dims: Sequence[str],
        *, total: str | None = None, copy_src: str | None = None,
    ) -> None:
        self.helpers.add("heap_alloc")
        cnt, nb = self._fresh("cnt"), self._fresh("nb")
        if total is not None:
            body.append(f"    size_t {cnt} = {total};")
        else:
            body.append(f"    size_t {cnt} = (size_t)1U;")
            for d in dims:
                body.append(
                    f"    {cnt} = loopty_checked_mul_size("
                    f"{cnt}, loopty_dim_to_size({d}));"
                )
        body.append(
            f"    size_t {nb} = loopty_checked_mul_size({cnt}, sizeof({ty.c_type}));"
        )
        fn = f"malloc({nb})" if copy_src else f"calloc({cnt}, sizeof({ty.c_type}))"
        body.append(
            f"    if ({nb} > 0U) {{ {cv} = ({ty.c_type} *){fn}; if ({cv} == NULL) {{"
        )
        self._fail(body, "        ", 2, -1, "0LL", "0LL")
        cp = f" memcpy({cv}, {copy_src}, {nb});" if copy_src else ""
        body.append(f"    }}{cp} }}")

    def emit(self) -> tuple[str, list[Any]]:
        sig: list[str] = ["loopty_bc_err_t *__restrict__ err"]
        atys: list[Any] = [ctypes.POINTER(_BCErr)]

        def _arg(decl: str, ct: Any) -> None:
            sig.append(decl)
            atys.append(ct)

        pnames = {nm for nm, _ in self.term.params}
        for sz in self.term.sizes:
            if sz not in pnames:
                cn = f"s_{_sid(sz)}"
                self.size_names.append(sz)
                self._nmap[sz], self._vtypes[sz] = cn, T.I64
                _arg(f"int64_t {cn}", ctypes.c_int64)
        for nm, _ in self.term.params:
            if nm not in self.arr_types:
                sty, cn = self.sc_dts[nm], f"p_{_sid(nm)}"
                self.scalar_params.append((nm, sty))
                self._nmap[nm], self._vtypes[nm] = cn, sty
                _arg(f"{sty.c_type} {cn}", _LIR_CT[sty.scalar])
        for nm, typ in self.term.params:
            if nm not in self.arr_types:
                continue
            sn, tnt = _sid(nm), nm in self.plan._tainted
            cln, rag = tnt and nm in self.written, any(typ.ragged)
            cp, op = (
                self.plan._rag_layout.get(nm, (None, None)) if rag else (None, None)
            )
            self.array_params.append(
                _ArgSpec(nm, rag, len(typ.axes), tnt, cln, cp, op)
            )
            ct = self.arr_dts[nm].c_type if tnt else ""
            if rag:
                if tnt:
                    _arg(f"const {ct} *__restrict__ p_{sn}_vals", ctypes.c_void_p)
                _arg(f"const int64_t *__restrict__ p_{sn}_off", ctypes.c_void_p)
                _arg(f"int64_t p_{sn}_nrows", ctypes.c_int64)
            else:
                if tnt:
                    _arg(f"const {ct} *__restrict__ p_{sn}", ctypes.c_void_p)
                for k in range(len(typ.axes)):
                    _arg(f"int64_t p_{sn}_sh{k}", ctypes.c_int64)
                if tnt:
                    for k in range(len(typ.axes)):
                        _arg(f"int64_t p_{sn}_st{k}", ctypes.c_int64)
        for nm in sorted(self.tables):
            if nm in self.plan._tainted:
                self.table_params.append(nm)
                _arg(
                    f"const {self.arr_dts[nm].c_type} *__restrict__ tbl_{_sid(nm)}",
                    ctypes.c_void_p,
                )

        body = [
            "    err->err_code = 0; err->check_id = -1; "
            "err->bad_index = 0LL; err->bound = 0LL;"
        ]
        t_temps = [nm for nm, _ in self.term.temporaries if nm in self.plan._tainted]
        cl_args = [p for p in self.array_params if p.cloned]
        for nm in t_temps:
            cv = f"t_{_sid(nm)}"
            self._temps[nm] = cv
            body.append(f"    {self.arr_dts[nm].c_type} *{cv} = NULL;")
            self._allocs.append(cv)
        for p in cl_args:
            cv = f"cl_{_sid(p.name)}"
            self._clones[p.name] = cv
            body.append(f"    {self.arr_dts[p.name].c_type} *{cv} = NULL;")
            self._allocs.append(cv)
        for nm in t_temps:
            dims: list[str] = []
            for ax, axe in enumerate(self.arr_types[nm].axes):
                dv = self._fresh(f"td_{_sid(nm)}_{ax}")
                self._tdims[(nm, ax)] = dv
                vc = self._eval(axe, body, "    ", "alloc")[0]
                body.append(f"    const int64_t {dv} = (int64_t)({vc});")
                dims.append(dv)
            self._emit_alloc(body, self.arr_dts[nm], self._temps[nm], dims)
        for p in cl_args:
            sn = _sid(p.name)
            if p.ragged:
                tot = (
                    f"(p_{sn}_nrows > 0LL ? "
                    f"loopty_dim_to_size(p_{sn}_off[p_{sn}_nrows]) : (size_t)0U)"
                )
                self._emit_alloc(
                    body, self.arr_dts[p.name], self._clones[p.name], (),
                    total=tot, copy_src=f"p_{sn}_vals",
                )
            else:
                self._emit_alloc(
                    body, self.arr_dts[p.name], self._clones[p.name],
                    [f"p_{sn}_sh{k}" for k in range(p.ndim)], copy_src=f"p_{sn}",
                )

        all_st = (*self.term.stmts, *getattr(self.term, "evaluations", ()))
        active = [
            s for s in all_st
            if s.id in self.plan._checked or s.id in self.plan._producers
        ]
        if all(s.order for s in active):
            active.sort(key=lambda s: s.order)
        if not self.plan._producers:
            for st in active:
                sk, keep = self._analyze_stmt(st, need_rel=True)
                pdom = _project_out(st.domain, set(st.inames) - keep)
                kin = tuple(v for v in st.inames if v in keep)
                def _emit_st(
                    i: int,
                    c: Any,
                    _s: Any = st,
                    _sk: Mapping[str, set[int]] = sk,
                    _k: tuple[str, ...] = kin,
                ) -> None:
                    self._emit_stmt_body(_s, body, i, c, sk=_sk, ins=_k)

                self._emit_isl_nest(pdom, kin, body, 1, st.id, _emit_st)
        else:
            self._emit_stateful(active, 0, (), None, body, 1)

        if self._done:
            body.append("bc_done:")
        body.extend(f"    free({hv});" for hv in reversed(self._allocs))
        src = "\n".join([
            "#include <math.h>", "#include <stdbool.h>", "#include <stdint.h>",
            "#include <stdlib.h>", "#include <string.h>", "",
            _BC_PREAMBLE, *emit_c_helper_defs(self.helpers),
            f"void {self.fn_name}({', '.join(sig)}) {{", *body, "}", "",
        ])
        return src, atys


def emit_bounds_check_c(
    plan: Any,
    arr_dts: Mapping[str, LIRType],
    sc_dts: Mapping[str, LIRType],
    fn_name: str,
) -> tuple[str, list[Any], tuple[Any, ...]]:
    """Emit C99 source, ctypes argtypes, and metadata tuple for ``plan``."""
    em = _BoundsCEmitter(plan, arr_dts, sc_dts, fn_name)
    c_src, atys = em.emit()
    meta = (
        tuple(em.checks),
        tuple(em.size_names),
        tuple(em.scalar_params),
        tuple(em.array_params),
        tuple(em.table_params),
    )
    return c_src, atys, meta


def compile_bounds_check_c(
    plan: Any,
    arr_dts: Mapping[str, LIRType],
    sc_dts: Mapping[str, LIRType],
    fn_name: str,
) -> tuple[Any, str, tuple[Any, ...]]:
    """Emit and compile (via disk cache) the C99 bounds pre-checker."""
    from loopty.backends.c_cache import compile_c_source_cached

    c_src, atys, meta = emit_bounds_check_c(plan, arr_dts, sc_dts, fn_name)
    built = compile_c_source_cached(
        c_src, entry_name=fn_name, openmp=False, native=True, opt_level=3, cache=True
    )
    built.fn.argtypes, built.fn.restype = atys, None
    return built, c_src, meta


def analyze_bounds_plan(
    term: Any, open_in_bounds: tuple[Any, ...]
) -> tuple[set[str], set[str], set[str], dict[str, str], Any] | None:
    """Analyze ``term`` for compiled C99 bounds pre-checking."""
    from loopty.ir import expr as E
    from loopty.ir.term import Reduction
    from loopty.ir.term.nodes import declared_layout

    if getattr(term, "calls", ()) or getattr(term, "checks", ()):
        return None
    ats = term.array_types
    rag_owner: dict[str, str] = {}
    for nm, typ in ats.items():
        if typ.domain is not None:
            return None
        if any(typ.ragged):
            if len(typ.axes) != 2 or tuple(typ.ragged) != (False, True):
                return None
            if isinstance(typ.axes[1], E.VAR_TYPES):
                rag_owner.setdefault(typ.axes[1].name, nm)

    by_id = {s.id: s for s in (*term.stmts, *getattr(term, "evaluations", ()))}
    checked: set[str] = set()
    for fact in open_in_bounds:
        parts = fact.id.split(":", 4)
        if len(parts) < 5 or parts[2] not in by_id:
            return None
        checked.add(parts[2])
    if not checked:
        return None

    ref_map = dict(term.reflected)
    tainted: set[str] = set()
    producers: set[str] = set()

    def _add(ex: Any) -> None:
        tainted.update(_expr_refs(ex, ref_map, rag_owner)[1])

    def _seed(node: Any) -> None:
        if node is None or isinstance(node, (bool, int, float, str, np.generic)):
            return
        if (sp := _sub_parts(node)) is not None:
            for ix in sp[1]:
                _add(ix)
        elif isinstance(node, E.IF_TYPES):
            _add(node.condition)
            _seed(node.then)
            _seed(node.else_)
        elif isinstance(node, (E.LOGICAL_AND_TYPES, E.LOGICAL_OR_TYPES)):
            for k in node.children[:-1]:
                _add(k)
            if node.children:
                _seed(node.children[-1])
        elif isinstance(node, Reduction):
            _seed(node.body)
            for ex in (node.clause, *_dom_refs(node.domain, ref_map)):
                if ex is not None:
                    _add(ex)
        else:
            for c in _kids(node):
                _seed(c)

    for sid in checked:
        st = by_id[sid]
        _seed(st.assignee)
        _seed(st.expr)
        for ex in (st.guard, *_dom_refs(st.domain, ref_map)):
            if ex is not None:
                _add(ex)

    changed = True
    while changed:
        bt, bp = len(tainted), len(producers)
        for s in term.stmts:
            if s.assignee.array in tainted:
                producers.add(s.id)
                for ex in (
                    s.expr, *s.assignee.indices, s.guard,
                    *_dom_refs(s.domain, ref_map),
                ):
                    if ex is not None:
                        _add(ex)
        changed = len(tainted) > bt or len(producers) > bp

    return (
        tainted & set(ats),
        producers,
        checked,
        rag_owner,
        declared_layout(term.params, term.offsets),
    )
