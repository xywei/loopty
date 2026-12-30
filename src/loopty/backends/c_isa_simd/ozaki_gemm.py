"""Ozaki I INT8-VNNI -> FP64 GEMM pattern detection, compiler, and runner."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .common import _compile_shared_c, c_isa_compile_flags, preferred_c_vnni_isa
from .ozaki_c_src import emit_c_ozaki_fp64_gemm_source

# ---------------------------------------------------------------------------
# Ozaki I INT8-VNNI -> FP64 GEMM (AVX-512 VNNI / AVX2 / ARM64 SDOT / C99)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OzakiGemmTimings:
    """Per-phase wall-clock breakdown (seconds) for an Ozaki INT8-VNNI FP64 GEMM."""

    split_s: float
    vnni_gemm_s: float
    recombine_s: float
    total_s: float

    def to_dict(self) -> dict[str, float]:
        return {
            "split_s": self.split_s,
            "vnni_gemm_s": self.vnni_gemm_s,
            "recombine_s": self.recombine_s,
            "total_s": self.total_s,
        }


@dataclass(frozen=True)
class COzakiFP64GemmLowering:
    """Verified native-C Ozaki INT8-VNNI -> FP64 GEMM lowering descriptor."""

    fn_name: str
    a_name: str
    b_name: str
    out_name: str
    trans_b: bool
    param_order: tuple[str, ...]
    slices: int = 8
    truncate_triangular: bool = True
    is_batched: bool = False
    a_batched: bool = False
    b_batched: bool = False
    certificate: Any = None


def detect_c_ozaki_fp64_gemm(
    term: Any,
    *,
    slices: int = 8,
    truncate_triangular: bool = True,
) -> COzakiFP64GemmLowering | None:
    """Detect a dense 2D or 3D-batched FP64 GEMM eligible for Ozaki INT8-VNNI.

    Enforces the permanent default-deny TCB domain-contract gate before
    accepting the template. Supports:

    - 2D GEMM: ``C[i, j] = sum_k A[i, k] * B[k, j]`` (``trans_b=False``) and
      ``C[i, j] = sum_k A[i, k] * B[j, k]`` (``trans_b=True``).
    - 3D Batched GEMM: ``C[b, i, j] = sum_k A[b, i, k] * B[b, k, j]``
      (including ``B[b, j, k]``, shared ``B[k, j]``/``B[j, k]``, or shared
      ``A[i, k]``).
    """
    from loopty.ir.contract import native_storage
    from loopty.ir.expr import (
        PRODUCT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import ArrType, Reduction
    from loopty.verify.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    try:
        cert = verify_template_domain_contract(
            term,
            template_name=f"c_ozaki_vnni_fp64:{term.name}",
            supported_masks=("dense",),
            allow_guards=False,
        )
    except UnsupportedTemplateLowering:
        return None

    if len(term.stmts) != 1:
        return None
    stmt = term.stmts[0]
    if (
        getattr(stmt, "kind", "assign") != "assign"
        or stmt.guard is not None
        or len(stmt.inames) not in (2, 3)
    ):
        return None
    if not isinstance(stmt.expr, Reduction):
        return None
    red = stmt.expr
    if red.op != "sum" or len(red.inames) != 1:
        return None

    params = dict(term.params)
    out_name = stmt.assignee.array
    out_typ = params.get(out_name)
    is_batched = len(stmt.inames) == 3
    expected_out_ndim = 3 if is_batched else 2
    if (
        not isinstance(out_typ, ArrType)
        or out_typ.ndim != expected_out_ndim
        or any(out_typ.ragged)
    ):
        return None
    if len(stmt.assignee.indices) != expected_out_ndim:
        return None
    if not all(isinstance(n, VAR_TYPES) for n in stmt.assignee.indices):
        return None
    out_idx_names = tuple(n.name for n in stmt.assignee.indices)
    if len(set(out_idx_names)) != expected_out_ndim:
        return None
    b_iname: str | None = out_idx_names[0] if is_batched else None
    i_name, j_name = (
        (out_idx_names[1], out_idx_names[2]) if is_batched else out_idx_names
    )
    k_name = red.inames[0]
    if k_name in out_idx_names:
        return None

    if not isinstance(red.body, PRODUCT_TYPES) or len(red.body.children) != 2:
        return None
    lhs, rhs = red.body.children
    if not (isinstance(lhs, SUBSCRIPT_TYPES) and isinstance(rhs, SUBSCRIPT_TYPES)):
        return None

    def _sub_names(sub: Any) -> tuple[str, tuple[str, ...]] | None:
        if not isinstance(sub.aggregate, VAR_TYPES):
            return None
        idx = sub.index if isinstance(sub.index, tuple) else (sub.index,)
        if len(idx) not in (2, 3) or not all(isinstance(v, VAR_TYPES) for v in idx):
            return None
        return sub.aggregate.name, tuple(v.name for v in idx)

    l_info = _sub_names(lhs)
    r_info = _sub_names(rhs)
    if l_info is None or r_info is None:
        return None

    a_name: str | None = None
    b_name: str | None = None
    trans_b = False
    a_batched = False
    b_batched = False
    for cand_a, cand_b in ((l_info, r_info), (r_info, l_info)):
        an, a_idx = cand_a
        bn, b_idx = cand_b
        if is_batched and a_idx == (b_iname, i_name, k_name):
            a_ok, ab = True, True
        elif a_idx == (i_name, k_name):
            a_ok, ab = True, False
        else:
            a_ok, ab = False, False
        if not a_ok:
            continue

        if is_batched and b_idx == (b_iname, k_name, j_name):
            b_ok, bb, tb = True, True, False
        elif is_batched and b_idx == (b_iname, j_name, k_name):
            b_ok, bb, tb = True, True, True
        elif b_idx == (k_name, j_name):
            b_ok, bb, tb = True, False, False
        elif b_idx == (j_name, k_name):
            b_ok, bb, tb = True, False, True
        else:
            b_ok, bb, tb = False, False, False

        if b_ok and (not is_batched or ab or bb):
            a_name, b_name, trans_b, a_batched, b_batched = an, bn, tb, ab, bb
            break

    if a_name is None or b_name is None:
        return None

    a_typ = params.get(a_name)
    b_typ = params.get(b_name)
    exp_a_ndim = 3 if a_batched else 2
    exp_b_ndim = 3 if b_batched else 2
    if (
        not isinstance(a_typ, ArrType)
        or not isinstance(b_typ, ArrType)
        or a_typ.ndim != exp_a_ndim
        or b_typ.ndim != exp_b_ndim
        or any(a_typ.ragged)
        or any(b_typ.ragged)
    ):
        return None

    for typ in (a_typ, b_typ, out_typ):
        if native_storage(typ.dtype) != np.float64:
            return None

    return COzakiFP64GemmLowering(
        fn_name=f"{term.name}_ozaki_vnni_fp64",
        a_name=a_name,
        b_name=b_name,
        out_name=out_name,
        trans_b=trans_b,
        param_order=tuple(name for name, _ in term.params),
        slices=int(slices),
        truncate_triangular=bool(truncate_triangular),
        is_batched=is_batched,
        a_batched=a_batched,
        b_batched=b_batched,
        certificate=cert,
    )


def detect_c_ozaki_sliced_term(
    term: Any,
    origin_term: Any = None,
) -> COzakiFP64GemmLowering | None:
    """Recognize an ``ozaki_slice(..., slice_dtype='int8')`` Term for VNNI lowering.

    Inspects the sliced ``int8 -> int32`` contraction statements (``_oz_qa``,
    ``_oz_qb``, ``_oz_dacc``, and ``_oz_dot``) directly in ``term`` to infer
    ``slices`` and ``truncate_triangular``, then verifies the underlying dense
    2D or 3D-batched FP64 GEMM contract via :func:`detect_c_ozaki_fp64_gemm`.
    """
    from loopty.ir.contract import native_storage
    from loopty.ir.term import ArrType

    temps = dict(getattr(term, "temporaries", ()))
    qa_typ = next(
        (
            t
            for nm, t in temps.items()
            if nm.startswith("_oz_qa") and isinstance(t, ArrType)
        ),
        None,
    )
    qb_typ = next(
        (
            t
            for nm, t in temps.items()
            if nm.startswith("_oz_qb") and isinstance(t, ArrType)
        ),
        None,
    )
    dacc_typ = next(
        (
            t
            for nm, t in temps.items()
            if nm.startswith("_oz_dacc") and isinstance(t, ArrType)
        ),
        None,
    )
    if qa_typ is None or qb_typ is None or dacc_typ is None:
        return None
    if (
        native_storage(qa_typ.dtype) != np.int8
        or native_storage(qb_typ.dtype) != np.int8
        or native_storage(dacc_typ.dtype) != np.int32
    ):
        return None
    if dacc_typ.ndim < 2:
        return None
    s_raw = dacc_typ.axes[-1]
    if not isinstance(s_raw, int) or s_raw < 1 or s_raw > 12:
        return None
    if dacc_typ.axes[-2] != s_raw:
        return None
    slices = int(s_raw)

    # Infer truncate_triangular directly from the ISL domain of the _oz_dot stmt
    dot_stmt = next(
        (st for st in getattr(term, "stmts", ()) if "_oz_dot" in st.id),
        None,
    )
    if dot_stmt is None or dot_stmt.guard is not None:
        return None
    truncate_triangular = False
    if slices > 1 and len(dot_stmt.assignee.indices) >= 2:
        import islpy as isl

        m_node, p_node = dot_stmt.assignee.indices[-2], dot_stmt.assignee.indices[-1]
        m_d = getattr(m_node, "name", None)
        p_d = getattr(p_node, "name", None)
        if m_d and p_d:
            dom = dot_stmt.domain
            ls = isl.LocalSpace.from_space(dom.get_space())
            # If (m_d = S-1, p_d = S-1) is excluded from dot_dom, it is triangular!
            corner = dom.add_constraint(
                isl.Constraint.eq_from_names(ls, {m_d: 1, 1: -(slices - 1)})
            ).add_constraint(
                isl.Constraint.eq_from_names(ls, {p_d: 1, 1: -(slices - 1)})
            )
            truncate_triangular = bool(corner.is_empty())

    if origin_term is not None:
        return detect_c_ozaki_fp64_gemm(
            origin_term,
            slices=slices,
            truncate_triangular=truncate_triangular,
        )

    # Pure Term-IR recognition directly from the Ozaki-sliced Term itself
    # (no provenance pointer required!).
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.verify.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    stmts = tuple(getattr(term, "stmts", ()))
    if any(st.guard is not None for st in stmts):
        return None
    load_a = next((st for st in stmts if "_oz_load_a" in st.id), None)
    load_b = next((st for st in stmts if "_oz_load_b" in st.id), None)
    out_st = next((st for st in stmts if "_oz_out" in st.id), None)
    if load_a is None or load_b is None or out_st is None:
        return None
    if getattr(out_st, "kind", "assign") != "assign":
        return None

    params = dict(term.params)
    # Reject if any other statement writes to an external parameter array
    for st in stmts:
        if st is not out_st and st.assignee.array in params:
            return None

    # Verify dense outer & reduction domains on the sliced term via TCB gate
    # (check outer output and load statements have dense domains, zero guards).
    if len(out_st.inames) not in (2, 3):
        return None
    is_batched = len(out_st.inames) == 3
    expected_out_ndim = 3 if is_batched else 2
    out_name = out_st.assignee.array
    out_typ = params.get(out_name)
    if (
        not isinstance(out_typ, ArrType)
        or out_typ.ndim != expected_out_ndim
        or any(out_typ.ragged)
        or len(out_st.assignee.indices) != expected_out_ndim
        or not all(isinstance(n, VAR_TYPES) for n in out_st.assignee.indices)
    ):
        return None
    out_idx_names = tuple(n.name for n in out_st.assignee.indices)
    if len(set(out_idx_names)) != expected_out_ndim:
        return None
    if len(load_a.inames) != expected_out_ndim + 1 or load_a.inames != load_b.inames:
        return None
    if tuple(load_a.inames[:expected_out_ndim]) != tuple(out_st.inames):
        return None
    k_name = load_a.inames[-1]
    if k_name in out_idx_names:
        return None

    b_iname: str | None = out_idx_names[0] if is_batched else None
    i_name, j_name = (
        (out_idx_names[1], out_idx_names[2]) if is_batched else out_idx_names
    )

    if not (
        isinstance(load_a.expr, SUBSCRIPT_TYPES)
        and isinstance(load_b.expr, SUBSCRIPT_TYPES)
    ):
        return None

    def _sub_names(sub: Any) -> tuple[str, tuple[str, ...]] | None:
        if not isinstance(sub.aggregate, VAR_TYPES):
            return None
        idx = sub.index if isinstance(sub.index, tuple) else (sub.index,)
        if len(idx) not in (2, 3) or not all(isinstance(v, VAR_TYPES) for v in idx):
            return None
        return sub.aggregate.name, tuple(v.name for v in idx)

    l_info = _sub_names(load_a.expr)
    r_info = _sub_names(load_b.expr)
    if l_info is None or r_info is None:
        return None

    a_name: str | None = None
    b_name: str | None = None
    trans_b = False
    a_batched = False
    b_batched = False
    for cand_a, cand_b in ((l_info, r_info), (r_info, l_info)):
        an, a_idx = cand_a
        bn, b_idx = cand_b
        if is_batched and a_idx == (b_iname, i_name, k_name):
            a_ok, ab = True, True
        elif a_idx == (i_name, k_name):
            a_ok, ab = True, False
        else:
            a_ok, ab = False, False
        if not a_ok:
            continue

        if is_batched and b_idx == (b_iname, k_name, j_name):
            b_ok, bb, tb = True, True, False
        elif is_batched and b_idx == (b_iname, j_name, k_name):
            b_ok, bb, tb = True, True, True
        elif b_idx == (k_name, j_name):
            b_ok, bb, tb = True, False, False
        elif b_idx == (j_name, k_name):
            b_ok, bb, tb = True, False, True
        else:
            b_ok, bb, tb = False, False, False

        if b_ok and (not is_batched or ab or bb):
            a_name, b_name, trans_b, a_batched, b_batched = an, bn, tb, ab, bb
            break

    if a_name is None or b_name is None:
        return None

    a_typ = params.get(a_name)
    b_typ = params.get(b_name)
    exp_a_ndim = 3 if a_batched else 2
    exp_b_ndim = 3 if b_batched else 2
    if (
        not isinstance(a_typ, ArrType)
        or not isinstance(b_typ, ArrType)
        or a_typ.ndim != exp_a_ndim
        or b_typ.ndim != exp_b_ndim
        or any(a_typ.ragged)
        or any(b_typ.ragged)
    ):
        return None
    for typ in (a_typ, b_typ, out_typ):
        if native_storage(typ.dtype) != np.float64:
            return None

    # Verify TCB domain contract on the outer/load statements of the sliced term
    from loopty.ir.term import Term as TermCls

    gate_term = TermCls(
        name=term.name,
        params=term.params,
        sizes=term.sizes,
        stmts=(load_a, load_b, out_st),
        post=None,
        temporaries=term.temporaries,
        where=term.where,
        binders=term.binders,
        size_conditions=term.size_conditions,
    )
    try:
        cert = verify_template_domain_contract(
            gate_term,
            template_name=f"c_ozaki_vnni_fp64:{term.name}",
            supported_masks=("dense",),
            allow_guards=False,
        )
    except UnsupportedTemplateLowering:
        return None

    return COzakiFP64GemmLowering(
        fn_name=f"{term.name}_ozaki_vnni_fp64",
        a_name=a_name,
        b_name=b_name,
        out_name=out_name,
        trans_b=trans_b,
        param_order=tuple(name for name, _ in term.params),
        slices=slices,
        truncate_triangular=truncate_triangular,
        is_batched=is_batched,
        a_batched=a_batched,
        b_batched=b_batched,
        certificate=cert,
    )


class CCompiledOzakiFP64Gemm:
    """Compiled native-C Ozaki I INT8-VNNI -> FP64 GEMM callable."""

    def __init__(
        self,
        *,
        slices: int = 8,
        truncate_triangular: bool = True,
        trans_b: bool = False,
        lowering: COzakiFP64GemmLowering | None = None,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> None:
        if slices < 1 or slices > 12:
            raise ValueError(f"Ozaki slices must be in [1, 12], got {slices}")
        self.slices = int(slices)
        self.bits_per_slice = 7
        self.covered_mantissa_bits = self.slices * self.bits_per_slice
        self.truncate_triangular = bool(truncate_triangular)
        self.n_slice_products = (
            self.slices * (self.slices + 1) // 2
            if self.truncate_triangular
            else self.slices * self.slices
        )
        self.lowering = lowering
        self.trans_b = (
            lowering.trans_b if lowering is not None else bool(trans_b)
        )
        base_name = (
            lowering.fn_name
            if lowering is not None
            else f"loopty_ozaki_fp64_gemm_s{self.slices}"
        )
        self.fn_name = (
            f"{base_name}_tri{int(self.truncate_triangular)}_tb{int(self.trans_b)}"
        )
        self.c_source = emit_c_ozaki_fp64_gemm_source(
            fn_name=self.fn_name,
            slices=self.slices,
            truncate_triangular=self.truncate_triangular,
            trans_b=self.trans_b,
        )
        # fp_contract_off preserves exact TwoSum EFT invariants (0-ULP ISA parity)
        flags = c_isa_compile_flags(
            native=native,
            openmp=openmp,
            fp_contract_off=True,
            extra_flags=extra_flags,
        )
        lib, used_flags, so_path = _compile_shared_c(
            self.c_source, self.fn_name, flags
        )
        self._lib = lib
        self.compile_flags = used_flags
        self.so_path = so_path
        self.native = native
        self.isa_label = preferred_c_vnni_isa() if native else "portable"

        fn = getattr(lib, self.fn_name)
        vp = ctypes.c_void_p
        i64 = ctypes.c_int64
        fn.argtypes = [i64, i64, i64, vp, vp, vp, vp, vp, vp, vp, vp, vp]
        fn.restype = None
        self._fn = fn

        self._ws_lock = threading.Lock()
        self._qa_ws = np.empty(0, dtype=np.int8)
        self._ea_ws = np.empty(0, dtype=np.int32)
        self._sa_ws = np.empty(0, dtype=np.int64)
        self._bp_ws = np.empty(0, dtype=np.uint8)
        self._eb_ws = np.empty(0, dtype=np.int32)

    def _ensure_workspace(
        self, m: int, n: int, k: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k4 = (k + 3) // 4
        k_pad = max(k4 * 4, 4)
        n_blocks = (n + 63) // 64
        qa_len = self.slices * m * k_pad
        sa_len = self.slices * m
        bp_len = self.slices * n_blocks * max(k4, 1) * 256
        if self._qa_ws.size < qa_len:
            self._qa_ws = np.empty(qa_len, dtype=np.int8)
        if self._ea_ws.size < m:
            self._ea_ws = np.empty(m, dtype=np.int32)
        if self._sa_ws.size < sa_len:
            self._sa_ws = np.empty(sa_len, dtype=np.int64)
        if self._bp_ws.size < bp_len:
            self._bp_ws = np.empty(bp_len, dtype=np.uint8)
        if self._eb_ws.size < n:
            self._eb_ws = np.empty(n, dtype=np.int32)
        return self._qa_ws, self._ea_ws, self._sa_ws, self._bp_ws, self._eb_ws

    def _execute_2d(
        self,
        a_arr: np.ndarray,
        b_arr: np.ndarray,
        *,
        out: np.ndarray | None = None,
        collect_timings: bool = False,
    ) -> tuple[np.ndarray, OzakiGemmTimings | None]:
        m, k = int(a_arr.shape[0]), int(a_arr.shape[1])
        if self.trans_b:
            n, kb = int(b_arr.shape[0]), int(b_arr.shape[1])
        else:
            kb, n = int(b_arr.shape[0]), int(b_arr.shape[1])
        if kb != k:
            raise ValueError(
                f"incompatible GEMM shapes A={a_arr.shape}, B={b_arr.shape} "
                f"(trans_b={self.trans_b})"
            )

        if out is None:
            out_arr = np.empty((m, n), dtype=np.float64)
        else:
            if out.shape != (m, n):
                raise ValueError(
                    f"out shape {out.shape} does not match expected {(m, n)}"
                )
            out_arr = out
        work_out = (
            out_arr
            if (out_arr.dtype == np.float64 and out_arr.flags.c_contiguous)
            else np.empty((m, n), dtype=np.float64)
        )

        timings_arr = np.zeros(4, dtype=np.float64) if collect_timings else None
        t_ptr = (
            ctypes.c_void_p(timings_arr.ctypes.data)
            if timings_arr is not None
            else ctypes.c_void_p(0)
        )
        vp = ctypes.c_void_p
        with self._ws_lock:
            qa, ea, sa, bp, eb = self._ensure_workspace(m, n, k)
            self._fn(
                m,
                n,
                k,
                vp(a_arr.ctypes.data),
                vp(b_arr.ctypes.data),
                vp(work_out.ctypes.data),
                vp(qa.ctypes.data),
                vp(ea.ctypes.data),
                vp(sa.ctypes.data),
                vp(bp.ctypes.data),
                vp(eb.ctypes.data),
                t_ptr,
            )

        if work_out is not out_arr:
            out_arr[...] = work_out.astype(out_arr.dtype, copy=False)

        timings = (
            OzakiGemmTimings(
                split_s=float(timings_arr[0]),
                vnni_gemm_s=float(timings_arr[1]),
                recombine_s=float(timings_arr[2]),
                total_s=float(timings_arr[3]),
            )
            if timings_arr is not None
            else None
        )
        return out_arr, timings

    def _input(self, name: str, value: Any) -> np.ndarray:
        """An input as contiguous float64. A NaN has no slices, so it is refused."""
        from loopty.ir.contract import argument_array

        array = argument_array(self.fn_name, name, value, np.float64, written=False)
        finite = np.isfinite(array)
        if not finite.all():
            at = tuple(int(i) for i in np.argwhere(~finite)[0])
            raise ValueError(
                f"{name}{list(at)} is {array[at]}, and {self.fn_name} multiplies "
                "finite numbers only: it splits each entry into integers"
            )
        return array

    def _execute(
        self,
        a: Any,
        b: Any,
        *,
        out: np.ndarray | None = None,
        collect_timings: bool = False,
    ) -> tuple[np.ndarray, OzakiGemmTimings | None]:
        from loopty.ir.contract import argument_array

        low = self.lowering
        names = (low.a_name, low.b_name, low.out_name) if low else ("A", "B", "out")
        a_arr = self._input(names[0], a)
        b_arr = self._input(names[1], b)
        if out is not None:
            # written through a copy where it has strides
            out = argument_array(
                self.fn_name, names[2], out, np.float64, written=True,
                in_place=lambda _array: True,
            )
        if a_arr.ndim == 2 and b_arr.ndim == 2:
            return self._execute_2d(
                a_arr, b_arr, out=out, collect_timings=collect_timings
            )
        if a_arr.ndim in (2, 3) and b_arr.ndim in (2, 3) and (
            a_arr.ndim == 3 or b_arr.ndim == 3
        ):
            a_bat = a_arr.ndim == 3
            b_bat = b_arr.ndim == 3
            if a_bat and b_bat and a_arr.shape[0] != b_arr.shape[0]:
                raise ValueError(
                    f"mismatched batch sizes: A={a_arr.shape}, B={b_arr.shape}"
                )
            batch = int(a_arr.shape[0]) if a_bat else int(b_arr.shape[0])
            m = int(a_arr.shape[-2])
            n = int(b_arr.shape[-2] if self.trans_b else b_arr.shape[-1])
            if out is None:
                out_arr = np.empty((batch, m, n), dtype=np.float64)
            else:
                if out.shape != (batch, m, n):
                    raise ValueError(
                        f"out shape {out.shape} does not match expected {(batch, m, n)}"
                    )
                out_arr = out
            tot_split = tot_vnni = tot_recomb = tot_all = 0.0
            for idx in range(batch):
                a_i = a_arr[idx] if a_bat else a_arr
                b_i = b_arr[idx] if b_bat else b_arr
                _, ti = self._execute_2d(
                    a_i, b_i, out=out_arr[idx], collect_timings=collect_timings
                )
                if ti is not None:
                    tot_split += ti.split_s
                    tot_vnni += ti.vnni_gemm_s
                    tot_recomb += ti.recombine_s
                    tot_all += ti.total_s
            timings = (
                OzakiGemmTimings(tot_split, tot_vnni, tot_recomb, tot_all)
                if collect_timings
                else None
            )
            return out_arr, timings
        raise ValueError(
            f"expected 2D or 3D-batched matrices A and B, got shapes "
            f"{a_arr.shape} and {b_arr.shape}"
        )

    def run_timed(
        self,
        a: Any,
        b: Any,
        *,
        out: np.ndarray | None = None,
    ) -> tuple[np.ndarray, OzakiGemmTimings]:
        """Execute Ozaki INT8-VNNI FP64 GEMM and return ``(C, timings)``."""
        res, timings = self._execute(a, b, out=out, collect_timings=True)
        assert timings is not None
        return res, timings

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.lowering is not None and (
            kwargs
            and any(
                k in kwargs
                for k in (
                    self.lowering.a_name,
                    self.lowering.b_name,
                    self.lowering.out_name,
                )
            )
        ):
            low = self.lowering
            bound = dict(zip(low.param_order, args, strict=False))
            bound.update(kwargs)
            a_raw = bound[low.a_name]
            b_raw = bound[low.b_name]
            out_raw = bound[low.out_name]
            if hasattr(a_raw, "numpy"):
                a_raw = a_raw.numpy()
            if hasattr(b_raw, "numpy"):
                b_raw = b_raw.numpy()
            if hasattr(out_raw, "numpy"):
                out_raw = out_raw.numpy()
            self._execute(a_raw, b_raw, out=out_raw, collect_timings=False)
            return {low.out_name: out_raw}

        if len(args) == 2 and not (set(kwargs) - {"out"}):
            res, _ = self._execute(
                args[0], args[1], out=kwargs.get("out"), collect_timings=False
            )
            return res
        if len(args) == 3 and not kwargs:
            res, _ = self._execute(args[0], args[1], out=args[2], collect_timings=False)
            return res
        if "a" in kwargs and "b" in kwargs:
            res, _ = self._execute(
                kwargs["a"], kwargs["b"], out=kwargs.get("out"), collect_timings=False
            )
            return res
        raise TypeError(
            "expected (A, B[, out]) or keyword kernel arguments matching lowering"
        )


def compile_c_ozaki_fp64_gemm(
    slices: int | None = None,
    *,
    truncate_triangular: bool | None = None,
    trans_b: bool = False,
    kernel: Any = None,
    lowering: COzakiFP64GemmLowering | None = None,
    native: bool = True,
    openmp: bool = True,
    extra_flags: Sequence[str] = (),
) -> CCompiledOzakiFP64Gemm:
    """Compile a verified Ozaki I INT8-VNNI -> FP64 GEMM native C callable.

    Splits FP64 inputs into ``slices`` exact non-overlapping 7-bit signed
    ``int8`` slices, which count in steps of the largest entry of the row of ``A``
    and of the column of ``B``. ``7 * slices`` bits below that entry are kept, and
    what is smaller is cut off (:func:`loopty.derive.accuracy.ozaki_slice` has the
    bound of the error).
    Executes the ``S*(S+1)/2`` upper-triangular slice products ``p + q < S``
    via AVX-512 VNNI ``_mm512_dpbusd_epi32`` (with AVX2, ARM64 ``vdotq_s32``,
    and portable C99 fallbacks), and recombines exact ``int64`` diagonal sums
    with double-double ``TwoSum`` + exact power-of-2 ``ldexp`` scaling.

    When ``kernel`` or ``lowering`` is provided, verifies the permanent TCB
    dense GEMM / batched-GEMM domain contract gate before lowering.
    """
    inferred_slices: int | None = lowering.slices if lowering is not None else None
    inferred_tri: bool | None = (
        lowering.truncate_triangular if lowering is not None else None
    )
    if lowering is None and kernel is not None:
        # Unwrap Derivation objects (from derive(k).factor(method="ozaki", ...))
        steps = getattr(kernel, "steps", None)
        if steps:
            last_meta = getattr(steps[-1], "metadata", None)
            if isinstance(last_meta, Mapping) and "derived_result" in last_meta:
                kernel = last_meta["derived_result"]
        if hasattr(kernel, "kernel") and hasattr(kernel, "evidence"):
            kernel = kernel.kernel
        origin = getattr(kernel, "_origin", None)
        term = None
        if origin is not None:
            import inspect as _inspect

            unbound_consts = getattr(origin, "unbound_const_params", None) or {}
            if not any(
                default is _inspect.Parameter.empty
                for _spec, default in unbound_consts.values()
            ):
                term = getattr(origin, "term", None)
        if term is None:
            term = getattr(kernel, "term", kernel)
        lowering = detect_c_ozaki_fp64_gemm(term)
        if lowering is None:
            raise ValueError(
                f"kernel {getattr(term, 'name', term)!r} is not a dense 2D or "
                "3D-batched FP64 GEMM eligible for Ozaki INT8-VNNI lowering "
                "(rejected by TCB gate)"
            )
        ev = getattr(kernel, "evidence", None)
        if ev is not None and isinstance(ev.higham_report, Mapping):
            rep = ev.higham_report
            if rep.get("slice_dtype") == "int8" and "slices" in rep:
                inferred_slices = int(rep["slices"])
            if "truncate_triangular" in rep:
                inferred_tri = bool(rep["truncate_triangular"])
    resolved_slices = (
        int(slices)
        if slices is not None
        else (inferred_slices if inferred_slices is not None else 8)
    )
    resolved_tri = (
        bool(truncate_triangular)
        if truncate_triangular is not None
        else (inferred_tri if inferred_tri is not None else True)
    )
    return CCompiledOzakiFP64Gemm(
        slices=resolved_slices,
        truncate_triangular=resolved_tri,
        trans_b=trans_b,
        lowering=lowering,
        native=native,
        openmp=openmp,
        extra_flags=extra_flags,
    )
