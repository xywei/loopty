"""BLIS-style C99 register-blocked microkernel and 5-loop driver code generation."""

from __future__ import annotations

import platform
from typing import TYPE_CHECKING, Any

import loopy as lp
import numpy as np
import pymbolic.primitives as prim

from loopty.ir.expr import VAR_TYPES
from loopty.verify.tcb_gate import verify_template_domain_contract

from .verify import PanelPackSpec, _GemmSpec

if TYPE_CHECKING:
    from loopty.schedule import Schedule


def _detect_host_simd_bits() -> int:
    """Detect host SIMD width in bits cheaply without compiling a probe."""
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        flags = set(line.split())
                        if "avx512f" in flags:
                            return 512
                        if "avx2" in flags:
                            return 256
                        return 128
        except OSError:
            pass
        return 256
    return 128


def _default_micro_tile(
    elem_bytes: int, simd_width_bits: int | None = None
) -> tuple[int, int, int]:
    """Return default ``(mr, nr, vec_bytes)`` for host SIMD width and dtype."""
    bits = simd_width_bits or _detect_host_simd_bits()
    if bits >= 512:
        vec_bytes = 64
        vl = max(1, vec_bytes // elem_bytes)
        return (12, 2 * vl, vec_bytes)
    if bits >= 256:
        vec_bytes = 32
        vl = max(1, vec_bytes // elem_bytes)
        return (6, 2 * vl, vec_bytes)
    vec_bytes = 16
    vl = max(1, vec_bytes // elem_bytes)
    mach = platform.machine().lower()
    if mach in ("aarch64", "arm64"):
        return (8, 3 * vl, vec_bytes)
    return (4, 2 * vl, vec_bytes)


def _c_dim_expr(dim: Any) -> str:
    if isinstance(dim, int):
        return f"((int64_t){dim})"
    if isinstance(dim, VAR_TYPES):
        return f"((int64_t){dim.name})"
    return f"((int64_t)({dim}))"


def _emit_tls_buffer_c(
    lines: list[str],
    *,
    prefix: str,
    ctype: str,
    align: int,
) -> None:
    """Emit a per-thread persistent aligned scratch buffer (zero barriers/faults)."""
    lines.extend(
        [
            f"static __thread char *{prefix}_raw = NULL;",
            f"static __thread size_t {prefix}_cap = 0;",
            f"static inline {ctype} *{prefix}_get(size_t n_elems) {{",
            f"  size_t need = n_elems * sizeof({ctype}) + {align};",
            f"  if ({prefix}_cap < need) {{",
            f"    char *nb = (char *)realloc({prefix}_raw, need);",
            "    if (!nb) return NULL;",
            f"    {prefix}_raw = nb; {prefix}_cap = need;",
            "  }",
            f"  uintptr_t p = ((uintptr_t){prefix}_raw + {align - 1})"
            f" & ~(uintptr_t){align - 1};",
            f"  return ({ctype} *)p;",
            "}",
        ]
    )


def _emit_blis_microkernel_c(
    *,
    tag: str,
    ctype: str,
    elem_bytes: int,
    mr: int,
    nr: int,
    vec_bytes: int,
    k_unroll: int,
    pack_a: bool,
    pack_b: bool,
    a_trans: bool,
    b_trans: bool,
    prefetch: bool,
    align: int,
    scale_expr: str | None,
) -> tuple[str, str]:
    """Generate the noinline zero-spill BLIS microkernel and panel packers in C99."""
    vl = vec_bytes // elem_bytes
    nv = nr // vl
    guard = f"LT_BLIS_KERNEL_{tag.upper()}"
    vec_t = f"lt_v_{tag}"
    uk_full = f"lt_uk_full_{tag}"
    uk_edge = f"lt_uk_edge_{tag}"
    pack_b_fn = f"lt_pack_b_{tag}"
    pack_a_fn = f"lt_pack_a_{tag}"

    lines: list[str] = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "#ifndef LT_PREFETCH",
        "#if defined(__GNUC__) || defined(__clang__)",
        "#define LT_PREFETCH(a, rw, loc) __builtin_prefetch((a), (rw), (loc))",
        "#define LT_ASSUME_ALIGNED(p, al) __builtin_assume_aligned((p), (al))",
        "#define LT_NOINLINE __attribute__((noinline))",
        "#else",
        "#define LT_PREFETCH(a, rw, loc) ((void)0)",
        "#define LT_ASSUME_ALIGNED(p, al) (p)",
        "#define LT_NOINLINE",
        "#endif",
        "#endif",
        f"typedef {ctype} {vec_t} __attribute__((vector_size({vec_bytes})));",
        "",
    ]

    # --- Pack B strip: B[pc:pc+kc, jc+j0:jc+j0+nr_eff] -> dst[kc][NR] ---
    if pack_b:
        lines.extend(
            [
                f"static inline void {pack_b_fn}(",
                f"    const {ctype} * restrict B, {ctype} * restrict dst,",
                "    int64_t K, int64_t N, int64_t pc, int64_t kc,",
                "    int64_t jc_col, int64_t nr_eff) {",
                f"  {ctype} * restrict d ="
                f" ({ctype} *)LT_ASSUME_ALIGNED(dst, {align});",
            ]
        )
        if not b_trans:
            lines.append("  (void)K;")
            lines.append(f"  if (nr_eff == {nr}) {{")
            lines.append("    for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append(
                f"      const {ctype} * restrict src = B + (pc + kk) * N + jc_col;"
            )
            if prefetch:
                lines.append(
                    "      if (kk + 4 < kc)"
                    " LT_PREFETCH(B + (pc + kk + 4) * N + jc_col, 0, 1);"
                )
            lines.append(
                f"      __builtin_memcpy(d + kk * {nr}, src,"
                f" {nr} * sizeof({ctype}));"
            )
            lines.append("    }")
            lines.append("  } else {")
            lines.append("    for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append(
                f"      const {ctype} * restrict src = B + (pc + kk) * N + jc_col;"
            )
            lines.append(
                f"      __builtin_memcpy(d + kk * {nr}, src,"
                f" (size_t)nr_eff * sizeof({ctype}));"
            )
            lines.append(
                f"      __builtin_memset(d + kk * {nr} + nr_eff, 0,"
                f" (size_t)({nr} - nr_eff) * sizeof({ctype}));"
            )
            lines.append("    }")
            lines.append("  }")
        else:
            lines.append("  (void)N;")
            lines.append("  for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append("    int64_t jj = 0;")
            lines.append("    for (; jj < nr_eff; ++jj)")
            lines.append(f"      d[kk * {nr} + jj] = B[(jc_col + jj) * K + pc + kk];")
            lines.append(f"    for (; jj < {nr}; ++jj) d[kk * {nr} + jj] = ({ctype})0;")
            lines.append("  }")
        lines.extend(["}", ""])

    # --- Pack A strip: A[ic+i0:ic+i0+mr_eff, pc:pc+kc] -> dst[kc][MR] ---
    if pack_a:
        lines.extend(
            [
                f"static inline void {pack_a_fn}(",
                f"    const {ctype} * restrict A, {ctype} * restrict dst,",
                "    int64_t M, int64_t K, int64_t ic_row, int64_t mr_eff,",
                "    int64_t pc, int64_t kc) {",
                "  (void)M;",
                f"  {ctype} * restrict d ="
                f" ({ctype} *)LT_ASSUME_ALIGNED(dst, {align});",
            ]
        )
        if not a_trans:
            # Copy 1 cache-line chunk (16 elems) per row into stack scratch first
            # so power-of-2 K strides never trigger 12-way L1D set thrashing!
            blk_k = 16 if elem_bytes == 4 else 8
            lines.append(f"  if (mr_eff == {mr}) {{")
            lines.append(
                f"    {ctype} tile[{mr}][{blk_k}] __attribute__((aligned({align})));"
            )
            lines.append("    int64_t kk = 0;")
            lines.append(f"    for (; kk + {blk_k} <= kc; kk += {blk_k}) {{")
            for r in range(mr):
                lines.append(
                    f"      __builtin_memcpy(tile[{r}],"
                    f" A + (ic_row + {r}) * K + pc + kk,"
                    f" {blk_k} * sizeof({ctype}));"
                )
            lines.append(f"      for (int64_t u = 0; u < {blk_k}; ++u) {{")
            for r in range(mr):
                lines.append(f"        d[(kk + u) * {mr} + {r}] = tile[{r}][u];")
            lines.append("      }")
            lines.append("    }")
            lines.append("    for (; kk < kc; ++kk) {")
            for r in range(mr):
                lines.append(
                    f"      d[kk * {mr} + {r}] = A[(ic_row + {r}) * K + pc + kk];"
                )
            lines.append("    }")
            lines.append("  } else {")
            lines.append("    for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append("      int64_t rr = 0;")
            lines.append("      for (; rr < mr_eff; ++rr)")
            lines.append(
                f"        d[kk * {mr} + rr] = A[(ic_row + rr) * K + pc + kk];"
            )
            lines.append(
                f"      for (; rr < {mr}; ++rr) d[kk * {mr} + rr] = ({ctype})0;"
            )
            lines.append("    }")
            lines.append("  }")
        else:
            lines.append("  (void)K;")
            lines.append("  for (int64_t kk = 0; kk < kc; ++kk) {")
            lines.append(
                f"    const {ctype} * restrict src = A + (pc + kk) * M + ic_row;"
            )
            lines.append(
                f"    __builtin_memcpy(d + kk * {mr}, src,"
                f" (size_t)mr_eff * sizeof({ctype}));"
            )
            lines.append(
                f"    if (mr_eff < {mr})"
                f" __builtin_memset(d + kk * {mr} + mr_eff, 0,"
                f" (size_t)({mr} - mr_eff) * sizeof({ctype}));"
            )
            lines.append("  }")
        lines.extend(["}", ""])

    def _emit_packed_step(u: int, indent_s: str) -> list[str]:
        """Emit one pointer-indexed FMA step (zero index multiplies, zero spills)."""
        out: list[str] = []
        for v in range(nv):
            off = u * nr + v * vl
            out.append(f"{indent_s}{vec_t} b{v} = *(const {vec_t} *)(bp + {off});")
        out.append(f"{indent_s}{ctype} av;")
        for r in range(mr):
            a_off = u * mr + r
            fma_ops = " ".join(f"c{r}_{v} += av * b{v};" for v in range(nv))
            out.append(f"{indent_s}av = ap[{a_off}]; {fma_ops}")
        return out

    def _emit_generic_step(k_c: str, indent_s: str, is_edge: bool) -> list[str]:
        """Emit one FMA step when A or B is unpacked."""
        out: list[str] = []
        if pack_b:
            for v in range(nv):
                out.append(
                    f"{indent_s}{vec_t} b{v} ="
                    f" *(const {vec_t} *)(bp + ({k_c}) * {nr} + {v * vl});"
                )
        else:
            out.append(
                f"{indent_s}{ctype} btmp[{nr}] __attribute__((aligned({align})));"
            )
            if not b_trans:
                out.append(
                    f"{indent_s}if (nr_eff == {nr}) {{"
                    f" __builtin_memcpy(btmp, B_base + ({k_c}) * ldb,"
                    f" {nr} * sizeof({ctype})); }} else {{"
                    f" __builtin_memcpy(btmp, B_base + ({k_c}) * ldb,"
                    f" (size_t)nr_eff * sizeof({ctype}));"
                    f" __builtin_memset(btmp + nr_eff, 0,"
                    f" (size_t)({nr} - nr_eff) * sizeof({ctype})); }}"
                )
            else:
                out.append(
                    f"{indent_s}for (int64_t jj = 0; jj < nr_eff; ++jj)"
                    f" btmp[jj] = B_base[jj * ldb + ({k_c})];"
                )
                out.append(
                    f"{indent_s}for (int64_t jj = nr_eff; jj < {nr}; ++jj)"
                    f" btmp[jj] = ({ctype})0;"
                )
            for v in range(nv):
                out.append(
                    f"{indent_s}{vec_t} b{v} = *(const {vec_t} *)(btmp + {v * vl});"
                )
        out.append(f"{indent_s}{ctype} av;")
        for r in range(mr):
            if pack_a:
                a_expr = f"ap[({k_c}) * {mr} + {r}]"
            elif not a_trans:
                a_expr = (
                    f"({r} < mr_eff ? A_base[{r} * lda + ({k_c})] : ({ctype})0)"
                    if is_edge
                    else f"A_base[{r} * lda + ({k_c})]"
                )
            else:
                a_expr = (
                    f"({r} < mr_eff ? A_base[({k_c}) * lda + {r}] : ({ctype})0)"
                    if is_edge
                    else f"A_base[({k_c}) * lda + {r}]"
                )
            fma_ops = " ".join(f"c{r}_{v} += av * b{v};" for v in range(nv))
            out.append(f"{indent_s}av = {a_expr}; {fma_ops}")
        return out

    # Emit full (noinline -> dedicated 32 ZMM reg allocation!) & edge microkernels
    for is_edge, fn_name in ((False, uk_full), (True, uk_edge)):
        params = [
            f"const {ctype} * restrict ap_in"
            if pack_a
            else f"const {ctype} * restrict A_base, int64_t lda",
            f"const {ctype} * restrict bp_in"
            if pack_b
            else f"const {ctype} * restrict B_base, int64_t ldb",
            f"{ctype} * restrict c_ptr",
            "int64_t ldc",
            "int64_t kc",
            "int first_k",
        ]
        if is_edge:
            params.extend(["int64_t mr_eff", "int64_t nr_eff"])
        elif not pack_b:
            params.append("int64_t nr_eff")
        if scale_expr is not None:
            params.append(f"int last_k, {ctype} alpha_scale")
        qual = "static LT_NOINLINE void" if not is_edge else "static inline void"
        lines.append(f"{qual} {fn_name}({', '.join(params)}) {{")
        if pack_a:
            lines.append(f"  const {ctype} * restrict ap = ap_in;")
        if pack_b:
            lines.append(
                f"  const {ctype} * restrict bp ="
                f" (const {ctype} *)LT_ASSUME_ALIGNED(bp_in, {align});"
            )
        if not is_edge and not pack_b:
            lines.append("  (void)nr_eff;")

        for r in range(mr):
            decl = ", ".join(f"c{r}_{v}" for v in range(nv))
            lines.append(f"  {vec_t} {decl};")

        lines.append("  if (first_k) {")
        for r in range(mr):
            zero_s = " ".join(f"c{r}_{v} = ({vec_t}){{0}};" for v in range(nv))
            lines.append(f"    {zero_s}")
        lines.append("  } else {")
        if not is_edge:
            for r in range(mr):
                for v in range(nv):
                    lines.append(
                        f"    __builtin_memcpy(&c{r}_{v},"
                        f" c_ptr + {r} * ldc + {v * vl}, sizeof({vec_t}));"
                    )
        else:
            lines.append(
                f"    {ctype} ctmp[{mr * nr}] __attribute__((aligned({align})));"
            )
            lines.append("    __builtin_memset(ctmp, 0, sizeof(ctmp));")
            lines.append("    for (int64_t rr = 0; rr < mr_eff; ++rr)")
            lines.append(
                f"      __builtin_memcpy(ctmp + rr * {nr}, c_ptr + rr * ldc,"
                f" (size_t)nr_eff * sizeof({ctype}));"
            )
            for r in range(mr):
                for v in range(nv):
                    off = r * nr + v * vl
                    lines.append(
                        f"    c{r}_{v} = *(const {vec_t} *)(ctmp + {off});"
                    )
        lines.append("  }")

        # Main K loop: pointer-incrementing hot path when both A & B are packed
        if pack_a and pack_b and not is_edge:
            lines.append("  int64_t k_rem = kc;")
            if k_unroll > 1:
                pf_ahead = max(8, 2 * k_unroll)
                lines.append(f"  for (; k_rem >= {k_unroll}; k_rem -= {k_unroll}) {{")
                if prefetch:
                    lines.append(f"    LT_PREFETCH(ap + {pf_ahead * mr}, 0, 3);")
                    lines.append(f"    LT_PREFETCH(bp + {pf_ahead * nr}, 0, 3);")
                for u in range(k_unroll):
                    lines.append("    {")
                    lines.extend(_emit_packed_step(u, "      "))
                    lines.append("    }")
                lines.append(f"    ap += {k_unroll * mr}; bp += {k_unroll * nr};")
                lines.append("  }")
            lines.append("  for (; k_rem > 0; --k_rem) {")
            lines.extend(_emit_packed_step(0, "    "))
            lines.append(f"    ap += {mr}; bp += {nr};")
            lines.append("  }")
        else:
            lines.append("  int64_t kk = 0;")
            if k_unroll > 1 and not is_edge:
                lines.append(f"  for (; kk + {k_unroll} <= kc; kk += {k_unroll}) {{")
                for u in range(k_unroll):
                    lines.append("    {")
                    lines.extend(_emit_generic_step(f"kk + {u}", "      ", False))
                    lines.append("    }")
                lines.append("  }")
            lines.append("  for (; kk < kc; ++kk) {")
            lines.extend(_emit_generic_step("kk", "    ", is_edge))
            lines.append("  }")

        if scale_expr is not None:
            lines.append("  if (last_k) {")
            for r in range(mr):
                sc_s = " ".join(f"c{r}_{v} *= alpha_scale;" for v in range(nv))
                lines.append(f"    {sc_s}")
            lines.append("  }")

        if not is_edge:
            for r in range(mr):
                for v in range(nv):
                    lines.append(
                        f"  __builtin_memcpy(c_ptr + {r} * ldc + {v * vl},"
                        f" &c{r}_{v}, sizeof({vec_t}));"
                    )
        else:
            lines.append(
                f"  {ctype} cout[{mr * nr}] __attribute__((aligned({align})));"
            )
            for r in range(mr):
                for v in range(nv):
                    off = r * nr + v * vl
                    lines.append(f"  *({vec_t} *)(cout + {off}) = c{r}_{v};")
            lines.append("  for (int64_t rr = 0; rr < mr_eff; ++rr)")
            lines.append(
                f"    __builtin_memcpy(c_ptr + rr * ldc, cout + rr * {nr},"
                f" (size_t)nr_eff * sizeof({ctype}));"
            )
        lines.extend(["}", ""])

    if pack_b:
        _emit_tls_buffer_c(lines, prefix=f"lt_bp_{tag}", ctype=ctype, align=align)
    if pack_a:
        _emit_tls_buffer_c(lines, prefix=f"lt_ap_{tag}", ctype=ctype, align=align)
    lines.append(f"#endif /* {guard} */")
    return guard, "\n".join(lines) + "\n"


def _emit_blis_driver_c(
    spec: _GemmSpec,
    *,
    tag: str,
    mc: int,
    kc: int,
    nc: int,
    mr: int,
    nr: int,
    pack_a: bool,
    pack_b: bool,
    align: int,
    omp_schedule: str,
    parallel: bool,
) -> str:
    """Generate the zero-barrier NUMA-local BLIS 5-loop driver in C99."""
    ctype = "float" if spec.elem_dtype == np.dtype(np.float32) else "double"
    uk_full = f"lt_uk_full_{tag}"
    uk_edge = f"lt_uk_edge_{tag}"
    pack_b_fn = f"lt_pack_b_{tag}"
    pack_a_fn = f"lt_pack_a_{tag}"
    bp_get = f"lt_bp_{tag}_get"
    ap_get = f"lt_ap_{tag}_get"

    a_name = spec.a_name
    b_name = spec.b_name
    c_name = spec.out_name
    lda_expr = "lt_M" if spec.a_trans else "lt_K"
    ldb_expr = "lt_K" if spec.b_trans else "lt_N"

    def _uk_call(is_edge: bool) -> str:
        if pack_a:
            a_arg = "ap_buf + is_ * a_strip_stride"
        elif not spec.a_trans:
            a_arg = f"{a_name} + (ic + i0) * lt_K + pc, {lda_expr}"
        else:
            a_arg = f"{a_name} + pc * lt_M + (ic + i0), {lda_expr}"
        if pack_b:
            b_arg = "bp_buf + js * b_strip_stride"
        elif not spec.b_trans:
            b_arg = f"{b_name} + pc * lt_N + (jc + j0), {ldb_expr}"
        else:
            b_arg = f"{b_name} + (jc + j0) * lt_K + pc, {ldb_expr}"
        args = [
            a_arg,
            b_arg,
            f"{c_name} + (ic + i0) * lt_N + (jc + j0)",
            "lt_N",
            "kc",
            "first_k",
        ]
        if is_edge:
            args.extend(["mr_eff", "nr_eff"])
        elif not pack_b:
            args.append("nr_eff")
        if spec.scale_expr is not None:
            args.extend(["last_k", f"({ctype})({spec.scale_expr})"])
        fn = uk_edge if is_edge else uk_full
        return f"{fn}({', '.join(args)});"

    lines: list[str] = [
        "{",
        f"  const int64_t lt_M = {spec.m_expr};",
        f"  const int64_t lt_K = {spec.k_expr};",
        f"  const int64_t lt_N = {spec.n_expr};",
        "  if (lt_M <= 0 || lt_N <= 0) { /* empty output */ }",
        "  else if (lt_K <= 0) {",
        f"    __builtin_memset({c_name}, 0,"
        f" (size_t)lt_M * (size_t)lt_N * sizeof({ctype}));",
        "  } else {",
        f"    const int64_t LT_MC = {mc};",
        f"    const int64_t LT_KC = {kc};",
        f"    const int64_t LT_NC = {nc};",
        f"    const int64_t total_is = (lt_M + {mr - 1}) / {mr};",
        f"    const int64_t total_js = (lt_N + {nr - 1}) / {nr};",
    ]

    if parallel:
        lines.extend(
            [
                "    int nt_req = 1;",
                "    #ifdef _OPENMP",
                "    if (lt_M * lt_N * lt_K >= 32768) nt_req = omp_get_max_threads();",
                "    #endif",
                "    int tm = 1, tn = nt_req;",
                "    if (nt_req > 1) {",
                "      int64_t best_score = (int64_t)1 << 60;",
                "      for (int d = 1; d <= nt_req; ++d) {",
                "        if (nt_req % d != 0) continue;",
                "        int dm = d, dn = nt_req / d;",
                "        int64_t max_i = (total_is + dm - 1) / dm;",
                "        int64_t max_j = (total_js + dn - 1) / dn;",
                "        /* Balance work + keep per-thread Ap/Bp square in L2 */",
                "        int64_t cost = max_i * max_j * 64 + max_i + max_j;",
                "        if (cost < best_score) {",
                "          best_score = cost; tm = dm; tn = dn;",
                "        }",
                "      }",
                "    }",
                "    const int n_tiles = tm * tn;",
                f"    #pragma omp parallel for schedule({omp_schedule})"
                " if(n_tiles > 1)",
                "    for (int tid = 0; tid < n_tiles; ++tid) {",
            ]
        )
    else:
        lines.extend(
            [
                "    const int tm = 1, tn = 1;",
                "    for (int tid = 0; tid < 1; ++tid) {",
            ]
        )

    lines.extend(
        [
            "      const int tid_m = tid / tn;",
            "      const int tid_n = tid % tn;",
            f"      const int64_t m_beg = ((total_is * tid_m) / tm) * {mr};",
            f"      int64_t m_end = ((total_is * (tid_m + 1)) / tm) * {mr};",
            "      if (m_end > lt_M) m_end = lt_M;",
            f"      const int64_t n_beg = ((total_js * tid_n) / tn) * {nr};",
            f"      int64_t n_end = ((total_js * (tid_n + 1)) / tn) * {nr};",
            "      if (n_end > lt_N) n_end = lt_N;",
            "      if (m_beg >= m_end || n_beg >= n_end) continue;",
            "      const int64_t my_M = m_end - m_beg;",
            "      const int64_t my_N = n_end - n_beg;",
            "      const int64_t my_KC = lt_K < LT_KC ? lt_K : LT_KC;",
        ]
    )

    al_elems = max(1, align // spec.elem_dtype.itemsize)
    if pack_b:
        lines.extend(
            [
                "      const int64_t my_NC = my_N < LT_NC ? my_N : LT_NC;",
                f"      const int64_t max_js = (my_NC + {nr - 1}) / {nr};",
                f"      const int64_t max_b_stride ="
                f" ((my_KC * {nr} + {al_elems - 1}) / {al_elems}) * {al_elems};",
                f"      {ctype} *bp_buf = {bp_get}("
                "(size_t)max_js * (size_t)max_b_stride);",
            ]
        )
    if pack_a:
        lines.extend(
            [
                "      const int64_t my_MC = my_M < LT_MC ? my_M : LT_MC;",
                f"      const int64_t max_is = (my_MC + {mr - 1}) / {mr};",
                f"      const int64_t max_a_stride ="
                f" ((my_KC * {mr} + {al_elems - 1}) / {al_elems}) * {al_elems};",
                f"      {ctype} *ap_buf = {ap_get}("
                "(size_t)max_is * (size_t)max_a_stride);",
            ]
        )

    lines.extend(
        [
            "      for (int64_t jc = n_beg; jc < n_end; jc += LT_NC) {",
            "        const int64_t nc = (n_end - jc) < LT_NC ? (n_end - jc) : LT_NC;",
            f"        const int64_t n_jstrips = (nc + {nr - 1}) / {nr};",
            "        for (int64_t pc = 0; pc < lt_K; pc += LT_KC) {",
            "          const int64_t kc = (lt_K - pc) < LT_KC ? (lt_K - pc) : LT_KC;",
            "          const int first_k = (pc == 0);",
        ]
    )
    if spec.scale_expr is not None:
        lines.append("          const int last_k = (pc + kc >= lt_K);")

    if pack_b:
        lines.extend(
            [
                f"          const int64_t b_strip_stride ="
                f" ((kc * {nr} + {al_elems - 1}) / {al_elems}) * {al_elems};",
                "          for (int64_t js = 0; js < n_jstrips; ++js) {",
                f"            const int64_t j0 = js * {nr};",
                f"            const int64_t nr_eff ="
                f" (nc - j0) < {nr} ? (nc - j0) : {nr};",
                f"            {pack_b_fn}({b_name}, bp_buf + js * b_strip_stride,"
                " lt_K, lt_N, pc, kc, jc + j0, nr_eff);",
                "          }",
            ]
        )

    lines.extend(
        [
            "          for (int64_t ic = m_beg; ic < m_end; ic += LT_MC) {",
            "            const int64_t mc ="
            " (m_end - ic) < LT_MC ? (m_end - ic) : LT_MC;",
            f"            const int64_t n_istrips = (mc + {mr - 1}) / {mr};",
        ]
    )

    if pack_a:
        lines.extend(
            [
                f"            const int64_t a_strip_stride ="
                f" ((kc * {mr} + {al_elems - 1}) / {al_elems}) * {al_elems};",
                "            for (int64_t is_ = 0; is_ < n_istrips; ++is_) {",
                f"              const int64_t i0 = is_ * {mr};",
                f"              const int64_t mr_eff ="
                f" (mc - i0) < {mr} ? (mc - i0) : {mr};",
                f"              {pack_a_fn}({a_name}, ap_buf + is_ * a_strip_stride,"
                " lt_M, lt_K, ic + i0, mr_eff, pc, kc);",
                "            }",
            ]
        )

    lines.extend(
        [
            "            for (int64_t js = 0; js < n_jstrips; ++js) {",
            f"              const int64_t j0 = js * {nr};",
            f"              const int64_t nr_eff ="
            f" (nc - j0) < {nr} ? (nc - j0) : {nr};",
            "              for (int64_t is_ = 0; is_ < n_istrips; ++is_) {",
            f"                const int64_t i0 = is_ * {mr};",
            f"                const int64_t mr_eff ="
            f" (mc - i0) < {mr} ? (mc - i0) : {mr};",
            f"                if (mr_eff == {mr} && nr_eff == {nr}) {{",
            f"                  {_uk_call(False)}",
            "                } else {",
            f"                  {_uk_call(True)}",
            "                }",
            "              }",
            "            }",
            "          }",
            "        }",
            "      }",
            "    }",
            "  }",
            "}",
        ]
    )
    return "\n".join(lines)


def _build_blis_packed_tu(
    schedule: Schedule,
    gemm: _GemmSpec,
    specs: tuple[PanelPackSpec, ...],
) -> Any:
    """Build a loopy TranslationUnit for the checked BLIS packed GEMM schedule."""
    verify_template_domain_contract(
        schedule.term,
        template_name="blis_packed_gemm_c",
        supported_masks={"dense"},
        reduction_axes={gemm.k_iname},
    )

    elem_bytes = gemm.elem_dtype.itemsize
    pack_a_spec = next((s for s in specs if s.array == gemm.a_name), None)
    pack_b_spec = next((s for s in specs if s.array == gemm.b_name), None)
    pack_a = pack_a_spec is not None
    pack_b = pack_b_spec is not None

    simd_bits = next(
        (s.simd_width_bits for s in reversed(specs) if s.simd_width_bits), None
    )
    def_mr, def_nr, vec_bytes = _default_micro_tile(elem_bytes, simd_bits)

    mr = (
        pack_a_spec.strip_width
        if pack_a_spec is not None
        else (
            next((s.mr_hint for s in reversed(specs) if s.mr_hint), None) or def_mr
        )
    )
    nr = (
        pack_b_spec.strip_width
        if pack_b_spec is not None
        else (
            next((s.nr_hint for s in reversed(specs) if s.nr_hint), None) or def_nr
        )
    )
    vl = max(1, vec_bytes // elem_bytes)
    if nr % vl != 0:
        for cand_bytes in (64, 32, 16, 8, elem_bytes):
            cand_vl = cand_bytes // elem_bytes
            if cand_vl >= 1 and nr % cand_vl == 0 and cand_bytes <= vec_bytes:
                vec_bytes = cand_bytes
                vl = cand_vl
                break

    kc_candidates = []
    if pack_b_spec is not None:
        kc_candidates.append(pack_b_spec.macro_tile[0])
    if pack_a_spec is not None:
        kc_candidates.append(pack_a_spec.macro_tile[1])
    kc = min(kc_candidates) if kc_candidates else 256
    mc = (
        pack_a_spec.macro_tile[0]
        if pack_a_spec is not None
        else max(mr, (384 // mr) * mr)
    )
    nc = (
        pack_b_spec.macro_tile[1]
        if pack_b_spec is not None
        else max(nr, (1024 // nr) * nr)
    )

    k_unroll = specs[-1].k_unroll
    prefetch = specs[-1].prefetch
    align = max(s.align for s in specs)
    omp_schedule = specs[-1].omp_schedule
    parallel = any(s.parallel for s in specs)

    elem_tag = "f32" if gemm.elem_dtype == np.dtype(np.float32) else "f64"
    flags_tag = (
        f"{elem_tag}_{mr}x{nr}_v{vec_bytes}_ku{k_unroll}_"
        f"pa{int(pack_a)}_pb{int(pack_b)}_ta{int(gemm.a_trans)}_tb{int(gemm.b_trans)}_"
        f"pf{int(prefetch)}_sc{int(gemm.scale_expr is not None)}"
    )
    ctype = "float" if gemm.elem_dtype == np.dtype(np.float32) else "double"

    _guard, helper_preamble = _emit_blis_microkernel_c(
        tag=flags_tag,
        ctype=ctype,
        elem_bytes=elem_bytes,
        mr=mr,
        nr=nr,
        vec_bytes=vec_bytes,
        k_unroll=k_unroll,
        pack_a=pack_a,
        pack_b=pack_b,
        a_trans=gemm.a_trans,
        b_trans=gemm.b_trans,
        prefetch=prefetch,
        align=align,
        scale_expr=gemm.scale_expr,
    )
    body_c = _emit_blis_driver_c(
        gemm,
        tag=flags_tag,
        mc=mc,
        kc=kc,
        nc=nc,
        mr=mr,
        nr=nr,
        pack_a=pack_a,
        pack_b=pack_b,
        align=align,
        omp_schedule=omp_schedule,
        parallel=parallel,
    )

    headers_preamble = (
        "00_lt_blis_headers",
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        "#ifdef _OPENMP\n"
        "#include <omp.h>\n"
        "#endif\n",
    )
    uk_preamble = (f"01_lt_blis_{flags_tag}", helper_preamble)

    schedule._ensure_loopy()
    e = schedule._kernel.default_entrypoint
    opts = list(e.options.build_options or ())
    if parallel and "-fopenmp" not in opts:
        opts.append("-fopenmp")
    new_options = e.options.copy(build_options=opts)

    existing_preambles = tuple(
        p
        for p in (e.preambles or ())
        if p[0] not in (headers_preamble[0], uk_preamble[0])
    )
    all_preambles = (*existing_preambles, headers_preamble, uk_preamble)

    c_insn = lp.CInstruction(
        (),
        body_c,
        read_variables=frozenset(e.arg_dict) - {gemm.out_name},
        assignees=(prim.Variable(gemm.out_name),),
        id="blis_packed_gemm",
    )
    return lp.make_kernel(
        "{ : }",
        [c_insn],
        list(e.args),
        name=e.name,
        target=e.target,
        assumptions=e.assumptions,
        options=new_options,
        preambles=all_preambles,
        index_dtype=np.int64,
        lang_version=(2018, 2),
    )
