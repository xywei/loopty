"""Wasm SIMD128 & Relaxed-SIMD block dot-product emitters and loop-fusion rewrites."""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Shared C index-algebra helpers (precompiled regexes)
# ---------------------------------------------------------------------------

_INT_RE = re.compile(r"-?\d+")
_DIGITS_RE = re.compile(r"\d+")
_MUL_CONST_RE = re.compile(r"(\d+)\s*\*\s*(\d+)")
_WS_RE = re.compile(r"\s+")
_DIM_SYM_RE = re.compile(r"-1\s*\+\s*([A-Za-z_]\w*)")


def _split_additive_index(expr: str) -> tuple[tuple[str, ...], int] | None:
    """Decompose an additive C index expression into ``(symbolic_terms, const)``."""
    terms: list[str] = []
    const = 0
    for raw in expr.split("+"):
        part = raw.strip()
        if not part:
            return None
        if _INT_RE.fullmatch(part):
            const += int(part)
            continue
        factors = [f.strip() for f in part.split("*")]
        if any(not f for f in factors):
            return None
        if all(_INT_RE.fullmatch(f) for f in factors):
            prod = 1
            for f in factors:
                prod *= int(f)
            const += prod
            continue
        coeff = 1
        syms: list[str] = []
        for f in factors:
            if _INT_RE.fullmatch(f):
                coeff *= int(f)
            else:
                syms.append(_WS_RE.sub(" ", f))
        if coeff == 0:
            continue
        syms.sort()
        term = " * ".join([str(coeff), *syms] if coeff != 1 else syms)
        terms.append(term)
    terms.sort()
    return tuple(terms), const


def _index_offset(expr_a: str, expr_b: str) -> int | None:
    """Return ``expr_b - expr_a`` if they differ only by an integer constant."""
    da, db = _split_additive_index(expr_a), _split_additive_index(expr_b)
    if da is None or db is None or da[0] != db[0]:
        return None
    return db[1] - da[1]


def _strip_linear_var(expr: str, var: str, coeff: int) -> str | None:
    """Return ``base`` if ``expr == base + coeff * var`` with ``var`` free."""
    terms = [part.strip() for part in expr.split("+")]
    if any(not t for t in terms):
        return None
    v = re.escape(var)
    target_pats = (
        (re.compile(rf"^{v}$"), re.compile(rf"^1\s*\*\s*{v}$"))
        if coeff == 1
        else (
            re.compile(rf"^{coeff}\s*\*\s*{v}$"),
            re.compile(rf"^{v}\s*\*\s*{coeff}$"),
        )
    )
    var_re = re.compile(rf"\b{v}\b")
    matched = False
    rest: list[str] = []
    for t in terms:
        if not matched and any(p.fullmatch(t) for p in target_pats):
            matched = True
            continue
        if var_re.search(t):
            return None
        rest.append(t)
    return (" + ".join(rest) if rest else "0") if matched else None


def _strip_symbolic_mul(expr: str, var: str, coeff_expr: str) -> str | None:
    """Return ``base`` if ``expr == base + coeff_expr * var``."""
    terms = [part.strip() for part in expr.split("+")]
    if any(not t for t in terms):
        return None
    nc = _WS_RE.sub(" ", coeff_expr.strip())
    var_re = re.compile(rf"\b{re.escape(var)}\b")
    matched = False
    rest: list[str] = []
    for t in terms:
        nt = _WS_RE.sub(" ", t)
        if not matched and nt in (f"{nc} * {var}", f"{var} * {nc}"):
            matched = True
            continue
        if var_re.search(nt):
            return None
        rest.append(t)
    return (" + ".join(rest) if rest else "0") if matched else None


def _norm_mul_terms(expr: str) -> set[tuple[str, ...]] | None:
    """Normalize an additive C index expression into a set of sorted factor tuples."""
    parts = [p.strip() for p in expr.split("+")]
    if not parts or any(not p for p in parts):
        return None
    out: set[tuple[str, ...]] = set()
    for part in parts:
        factors = [f.strip() for f in part.split("*")]
        if not factors or any(not f for f in factors):
            return None
        const = 1
        syms: list[str] = []
        for f in factors:
            if _DIGITS_RE.fullmatch(f):
                const *= int(f)
            else:
                syms.append(f)
        syms.sort()
        if const != 1 or not syms:
            syms.insert(0, str(const))
        out.add(tuple(syms))
    return out


def _idx_eq(expr: str, expected: str) -> bool:
    a, b = _norm_mul_terms(expr), _norm_mul_terms(expected)
    return a is not None and b is not None and a == b


def _dim_expr_from_hi(hi: str) -> str | None:
    """Resolve loop upper bound ``-1 + sym`` or constant ``N`` to trip count."""
    s = hi.strip()
    m = _DIM_SYM_RE.fullmatch(s)
    if m:
        return m.group(1)
    return str(int(s) + 1) if _DIGITS_RE.fullmatch(s) else None


# ---------------------------------------------------------------------------
# SIMD128 C helper emitters
# ---------------------------------------------------------------------------

_WASM_SIMD_HSUM4_I32X4 = """\
static inline v128_t loopty_wasm_hsum4_i32x4(v128_t r0, v128_t r1, v128_t r2,
    v128_t r3) {
  v128_t s01 = wasm_i32x4_add(wasm_i32x4_shuffle(r0, r1, 0, 1, 4, 5),
    wasm_i32x4_shuffle(r0, r1, 2, 3, 6, 7));
  v128_t s23 = wasm_i32x4_add(wasm_i32x4_shuffle(r2, r3, 0, 1, 4, 5),
    wasm_i32x4_shuffle(r2, r3, 2, 3, 6, 7));
  return wasm_i32x4_add(wasm_i32x4_shuffle(s01, s23, 0, 2, 4, 6),
    wasm_i32x4_shuffle(s01, s23, 1, 3, 5, 7));
}"""

_WASM_SIMD_HSUM4_I16X8_TO_I32X4 = """\
static inline v128_t loopty_wasm_hsum4_i16x8_to_i32x4(v128_t r0, v128_t r1,
    v128_t r2, v128_t r3) {
  v128_t s01 = wasm_i16x8_add(wasm_i64x2_shuffle(r0, r1, 0, 2),
    wasm_i64x2_shuffle(r0, r1, 1, 3));
  v128_t s23 = wasm_i16x8_add(wasm_i64x2_shuffle(r2, r3, 0, 2),
    wasm_i64x2_shuffle(r2, r3, 1, 3));
  return wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(
      wasm_i32x4_shuffle(s01, s23, 0, 2, 4, 6), wasm_i32x4_shuffle(s01, s23, 1, 3, 5,
    7)));
}"""


def _c_f32x4_fma(a: str, b: str, c: str, *, relaxed: bool) -> str:
    return (
        f"wasm_f32x4_relaxed_madd({a}, {b}, {c})"
        if relaxed
        else f"wasm_f32x4_add({c}, wasm_f32x4_mul({a}, {b}))"
    )


def _c_i8_pair_dot(
    w0: str, w1: str, x0: str, x1: str, x2: str, x3: str, ind: str = "  "
) -> str:
    return (
        f"wasm_i32x4_add(\n"
        f"{ind}    wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16("
        f"{w0}), {x0}),\n"
        f"{ind}        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16({w0}), {x1}))"
        ",\n"
        f"{ind}    wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16("
        f"{w1}), {x2}),\n"
        f"{ind}        wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16({w1}), {x3})))"
    )


def _emit_wasm_dot4_32(*, is_u4: bool, mode: str, batched: bool) -> str:
    """Emit 4-row U4xI8 or I8xI8 (block=32) dot-product helper (single or batched)."""
    relaxed = mode != "portable"
    kind = "u4_i8_32" if is_u4 else "i8_32"
    fn = f"loopty_wasm_dot4_{kind}_{'batch' if batched else 'acc'}"
    w_ty = "uint8_t" if is_u4 else "int8_t"
    xs_t = "float const *__restrict__ xs" if batched else "float xs"
    xsum_arg = (
        f"    {'int32_t const *__restrict__ xsum' if batched else 'int32_t xsum'},\n"
        if is_u4
        else ""
    )
    nt_arg = ",\n    int32_t nt" if batched else ""
    ind = "    " if batched else "  "
    xp, xs_v, xsum_v, op_v = (
        ("xq + p * 32", "xs[p]", "xsum[p]", "op")
        if batched
        else ("xq", "xs", "xsum", "out")
    )
    lines = [
        f"static inline void {fn}(\n    {w_ty} const *__restrict__ wq,\n    float "
        "const *__restrict__ ws,\n"
        f"    int8_t const *__restrict__ xq,\n    {xs_t},\n{xsum_arg}    float "
        f"*__restrict__ out{nt_arg}) {{"
    ]
    if is_u4:
        if not relaxed:
            lines.append("  (void)xsum;")
        lines.append("  v128_t mask = wasm_i8x16_splat(0x0f);")
        if mode == "portable":
            lines.append("  v128_t eight = wasm_i8x16_splat(8);")
        elif mode == "relaxed_i32":
            lines.append("  v128_t zero = wasm_i32x4_splat(0);")
        for r in range(4):
            off = f" + {r * 16}" if r else ""
            lines.append(f"  v128_t wb{r} = wasm_v128_load(wq{off});")
            if mode == "portable":
                lines.append(
                    f"  v128_t w{r}l = wasm_i8x16_sub(wasm_v128_and(wb{r}, mask), "
                    "eight);"
                )
                lines.append(
                    f"  v128_t w{r}h = wasm_i8x16_sub(wasm_u8x16_shr(wb{r}, 4), eight);"
                )
            else:
                lines.append(
                    f"  v128_t w{r}l = wasm_v128_and(wb{r}, mask), w{r}h = "
                    f"wasm_u8x16_shr(wb{r}, 4);"
                )
    else:
        for r in range(4):
            lines.append(
                f"  v128_t w{r}l = wasm_v128_load(wq + {r * 32}), w{r}h = "
                f"wasm_v128_load(wq + {r * 32 + 16});"
            )
    lines.append("  v128_t wsv = wasm_v128_load(ws);")
    if batched:
        lines.append("  for (int32_t p = 0; p < nt; ++p) {")
    if not is_u4 or mode == "portable":
        lines.append(f"{ind}int8_t const *xp = {xp};")
        for k in range(4):
            off = f" + {k * 8}" if k else ""
            lines.append(f"{ind}v128_t x{k} = wasm_i16x8_load8x8(xp{off});")
        for r in range(4):
            lines.append(
                f"{ind}v128_t d{r} = "
                f"{_c_i8_pair_dot(f'w{r}l', f'w{r}h', 'x0', 'x1', 'x2', 'x3', ind)};"
            )
        lines.append(f"{ind}v128_t iv = loopty_wasm_hsum4_i32x4(d0, d1, d2, d3);")
    else:
        lines.append(
            f"{ind}v128_t xl = wasm_v128_load({xp}), xh = wasm_v128_load({xp} + 16);"
        )
        if mode == "relaxed":
            for r in range(4):
                lines.append(
                    f"{ind}v128_t r{r} = wasm_i16x8_add("
                    f"wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, w{r}l), "
                    f"wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w{r}h));"
                )
            hsum = "loopty_wasm_hsum4_i16x8_to_i32x4(r0, r1, r2, r3)"
        else:
            for r in range(4):
                lines.append(
                    f"{ind}v128_t d{r} = wasm_i32x4_relaxed_dot_i8x16_i7x16_add("
                    f"xh, w{r}h, wasm_i32x4_relaxed_dot_i8x16_i7x16_add(xl, w{r}l, "
                    "zero));"
                )
            hsum = "loopty_wasm_hsum4_i32x4(d0, d1, d2, d3)"
        lines.append(
            f"{ind}v128_t iv = wasm_i32x4_add({hsum}, wasm_i32x4_splat(-8 * {xsum_v}));"
        )
    lines.append(f"{ind}v128_t sc = wasm_f32x4_mul(wsv, wasm_f32x4_splat({xs_v}));")
    if batched:
        lines.append(f"{ind}float *op = out + p * 4;")
    fma = _c_f32x4_fma(
        "wasm_f32x4_convert_i32x4(iv)", "sc", f"wasm_v128_load({op_v})", relaxed=relaxed
    )
    lines.append(f"{ind}wasm_v128_store({op_v}, {fma});")
    if batched:
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _emit_wasm_dot4_u4_64(*, relaxed: bool) -> str:
    """Emit 4-row U4xI8 (block=64) dot-product helper."""
    lines = [
        "static inline void loopty_wasm_dot4_u4_i8_64_acc(\n"
        "    uint8_t const *__restrict__ wq, float const *__restrict__ ws,\n"
        "    int8_t const *__restrict__ xq, float xs, int32_t xsum, float "
        "*__restrict__ out) {"
    ]
    if not relaxed:
        lines.append(
            "  (void)xsum;\n  v128_t mask = wasm_i8x16_splat(0x0f), eight = "
            "wasm_i8x16_splat(8);"
        )
        for k in range(8):
            off = f" + {k * 8}" if k else ""
            lines.append(f"  v128_t x{k} = wasm_i16x8_load8x8(xq{off});")
        lines.extend(
            [
                "  v128_t d[4];",
                "  for (int32_t r = 0; r < 4; ++r) {",
                "    v128_t wa = wasm_v128_load(wq + r * 32), wb = wasm_v128_load(wq "
                "+ r * 32 + 16);",
                "    v128_t wal = wasm_i8x16_sub(wasm_v128_and(wa, mask), eight), wbl "
                "= wasm_i8x16_sub(wasm_v128_and(wb, mask), eight);",
                "    v128_t wah = wasm_i8x16_sub(wasm_u8x16_shr(wa, 4), eight), wbh = "
                "wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), eight);",
                "    d[r] = wasm_i32x4_add("
                f"{_c_i8_pair_dot('wal', 'wbl', 'x0', 'x1', 'x2', 'x3', '    ')}, "
                f"{_c_i8_pair_dot('wah', 'wbh', 'x4', 'x5', 'x6', 'x7', '    ')});",
                "  }",
                "  v128_t iv = loopty_wasm_hsum4_i32x4(d[0], d[1], d[2], d[3]);",
            ]
        )
    else:
        lines.append(
            "  v128_t mask = wasm_i8x16_splat(0x0f), zero = wasm_i32x4_splat(0);"
        )
        for k in range(4):
            off = f" + {k * 16}" if k else ""
            lines.append(f"  v128_t x{k} = wasm_v128_load(xq{off});")
        lines.append("  v128_t d0, d1, d2, d3;")
        dot = "wasm_i32x4_relaxed_dot_i8x16_i7x16_add"
        for r in range(4):
            lines.append(
                f"  {{ v128_t wa = wasm_v128_load(wq + {r * 32}), "
                f"wb = wasm_v128_load(wq + {r * 32 + 16});\n"
                f"    d{r} = {dot}(x0, wasm_v128_and(wa, mask), zero);\n"
                f"    d{r} = {dot}(x1, wasm_v128_and(wb, mask), d{r});\n"
                f"    d{r} = {dot}(x2, wasm_u8x16_shr(wa, 4), d{r});\n"
                f"    d{r} = {dot}(x3, wasm_u8x16_shr(wb, 4), d{r}); }}"
            )
        lines.append(
            "  v128_t iv = wasm_i32x4_add(loopty_wasm_hsum4_i32x4(d0, d1, d2, d3), "
            "wasm_i32x4_splat(-8 * xsum));"
        )
    lines.append(
        "  v128_t sc = wasm_f32x4_mul(wasm_v128_load(ws), wasm_f32x4_splat(xs));"
    )
    fma = _c_f32x4_fma(
        "wasm_f32x4_convert_i32x4(iv)", "sc", "wasm_v128_load(out)", relaxed=relaxed
    )
    lines.append(f"  wasm_v128_store(out, {fma});\n}}")
    return "\n".join(lines)


def _emit_wasm_dot4_u4_kbatch_relaxed() -> str:
    """Emit the 4-row Relaxed-SIMD U4xI8 kbatch helper with (8, 4, 1) waterfall."""
    load_w4 = (
        "      uint8_t const *wp = wq + b * 64;\n"
        + "".join(
            f"      v128_t wb{r} = wasm_v128_load(wp + {r * 16}), "
            f"w{r}l = wasm_v128_and(wb{r}, mask), w{r}h = wasm_u8x16_shr(wb{r}, 4);\n"
            for r in range(4)
        )
        + "      v128_t wsv = wasm_v128_load(ws + b * 4);\n"
    )
    row_dots = "".join(
        f"        v128_t r{r} = wasm_i16x8_add(wasm_i16x8_relaxed_dot_i8x16_i7x16(xl, "
        f"w{r}l), "
        f"wasm_i16x8_relaxed_dot_i8x16_i7x16(xh, w{r}h)); \\\n"
        for r in range(4)
    )
    step = (
        "#define LOOPTY_KB_STEP(K, ACC) do { \\\n"
        "        v128_t xl = wasm_v128_load(xp + (K) * 32), xh = wasm_v128_load(xp + "
        "(K) * 32 + 16); \\\n"
        f"{row_dots}"
        "        v128_t iv = wasm_i32x4_add(loopty_wasm_hsum4_i16x8_to_i32x4(r0, r1, "
        "r2, r3), wasm_i32x4_splat(-8 * xsump[(K)])); \\\n"
        "        ACC = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(iv), "
        "wasm_f32x4_mul(wsv, wasm_f32x4_splat(xsp[(K)])), ACC); \\\n"
        "      } while (0)\n"
    )

    def _strip(w: int) -> str:
        loads = "\n".join(
            f"    v128_t a{k} = wasm_v128_load(out + (p0 + {k}) * 4);" for k in range(w)
        )
        steps = " ".join(f"LOOPTY_KB_STEP({k}, a{k});" for k in range(w))
        stores = "\n".join(
            f"    wasm_v128_store(out + (p0 + {k}) * 4, a{k});" for k in range(w)
        )
        cond, inc = (
            (f"p0 + {w - 1} < nt", f"p0 += {w}") if w > 1 else ("p0 < nt", "++p0")
        )
        return (
            f"  for (; {cond}; {inc}) "
            f"{{\n{loads}\n    for (int32_t b = 0; b < nb; ++b) {{\n{load_w4}"
            "      int8_t const *xp = xq + (b * nt + p0) * 32; float const *xsp = xs "
            "+ b * nt + p0; int32_t const *xsump = xsum + b * nt + p0;\n"
            f"      {steps}\n    }}\n{stores}\n  }}\n"
        )

    return (
        "static inline void loopty_wasm_dot4_u4_i8_32_kbatch(\n"
        "    uint8_t const *__restrict__ wq, float const *__restrict__ ws, int8_t "
        "const *__restrict__ xq,\n"
        "    float const *__restrict__ xs, int32_t const *__restrict__ xsum, float "
        "*__restrict__ out, int32_t nb, int32_t nt) {\n"
        f"  v128_t mask = wasm_i8x16_splat(0x0f);\n{step}"
        "  if (nt > 8 && nt < 16) {\n    for (int32_t b = 0; b < nb; ++b) {\n"
        f"{load_w4}"
        "      int8_t const *xp = xq + b * nt * 32; float const *xsp = xs + b * nt; "
        "int32_t const *xsump = xsum + b * nt;\n"
        "      for (int32_t p = 0; p < nt; ++p) "
        "{ float *op = out + p * 4; v128_t acc = wasm_v128_load(op); "
        "LOOPTY_KB_STEP(p, acc); wasm_v128_store(op, acc); }\n"
        "    }\n    return;\n  }\n"
        f"  int32_t p0 = 0;\n{_strip(8)}{_strip(4)}{_strip(1)}#undef LOOPTY_KB_STEP\n}}"
    )


def _emit_wasm_dot4_i8_kbatch_relaxed() -> str:
    """Emit the 4-row Relaxed-SIMD I8xI8 kbatch helper with (4, 1) tiling."""
    w_loads = "\n".join(
        f"      v128_t w{r}a = wasm_v128_load(wp + {r * 32}), w{r}b = "
        f"wasm_v128_load(wp + {r * 32 + 16});"
        for r in range(4)
    )
    row_exprs = "\n".join(
        f"        v128_t d{r} = "
        + _c_i8_pair_dot(
            f"w{r}a", f"w{r}b", "x0", "x1", "x2", "x3", "        "
        ).replace("\n", " \\\n")
        + "; \\"
        for r in range(4)
    )
    tail_rows = "\n".join(
        f"      v128_t d{r} = wasm_i32x4_add("
        f"wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + {r * 32}), x0), "
        f"wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + {r * 32 + 8}), x1)), "
        f"wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + {r * 32 + 16}), "
        "x2), "
        f"wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(wp + {r * 32 + 24}), x3)));"
        for r in range(4)
    )
    return (
        "static inline void loopty_wasm_dot4_i8_32_kbatch(\n"
        "    int8_t const *__restrict__ wq, float const *__restrict__ ws, int8_t "
        "const *__restrict__ xq,\n"
        "    float const *__restrict__ xs, float *__restrict__ out, int32_t nb, "
        "int32_t nt) {\n"
        "  int32_t p0 = 0;\n"
        "  for (; p0 + 3 < nt; p0 += 4) {\n"
        "    v128_t a0 = wasm_v128_load(out + (p0 + 0) * 4), a1 = wasm_v128_load(out "
        "+ (p0 + 1) * 4);\n"
        "    v128_t a2 = wasm_v128_load(out + (p0 + 2) * 4), a3 = wasm_v128_load(out "
        "+ (p0 + 3) * 4);\n"
        "    for (int32_t b = 0; b < nb; ++b) {\n"
        f"      int8_t const *wp = wq + b * 128;\n{w_loads}\n"
        "      v128_t wsv = wasm_v128_load(ws + b * 4);\n"
        "      int8_t const *xp = xq + (b * nt + p0) * 32; float const *xsp = xs + b "
        "* nt + p0;\n"
        "#define LOOPTY_I8KB4(K, ACC) do { \\\n"
        "        int8_t const *xr = xp + (K) * 32; \\\n"
        "        v128_t x0 = wasm_i16x8_load8x8(xr), x1 = wasm_i16x8_load8x8(xr + 8), "
        "x2 = wasm_i16x8_load8x8(xr + 16), x3 = wasm_i16x8_load8x8(xr + 24); \\\n"
        f"{row_exprs}\n"
        "        ACC = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(loopty_wasm_h"
        "sum4_i32x4(d0, d1, d2, d3)), wasm_f32x4_mul(wsv, wasm_f32x4_splat(xsp[(K)])),"
        " ACC); \\\n"
        "      } while (0)\n"
        "      LOOPTY_I8KB4(0, a0); LOOPTY_I8KB4(1, a1); LOOPTY_I8KB4(2, a2); "
        "LOOPTY_I8KB4(3, a3);\n#undef LOOPTY_I8KB4\n"
        "    }\n"
        "    wasm_v128_store(out + (p0 + 0) * 4, a0); wasm_v128_store(out + (p0 + 1) "
        "* 4, a1);\n"
        "    wasm_v128_store(out + (p0 + 2) * 4, a2); wasm_v128_store(out + (p0 + 3) "
        "* 4, a3);\n"
        "  }\n"
        "  for (; p0 < nt; ++p0) {\n"
        "    v128_t a0 = wasm_v128_load(out + p0 * 4);\n"
        "    for (int32_t b = 0; b < nb; ++b) {\n"
        "      int8_t const *wp = wq + b * 128, *xr = xq + (b * nt + p0) * 32;\n"
        "      v128_t x0 = wasm_i16x8_load8x8(xr), x1 = wasm_i16x8_load8x8(xr + 8), "
        "x2 = wasm_i16x8_load8x8(xr + 16), x3 = wasm_i16x8_load8x8(xr + 24);\n"
        f"{tail_rows}\n"
        "      a0 = wasm_f32x4_relaxed_madd(wasm_f32x4_convert_i32x4(loopty_wasm_hsum"
        "4_i32x4(d0, d1, d2, d3)), "
        "wasm_f32x4_mul(wasm_v128_load(ws + b * 4), wasm_f32x4_splat(xs[b * nt + p0]))"
        ", a0);\n"
        "    }\n    wasm_v128_store(out + p0 * 4, a0);\n  }\n}"
    )


_DOT4_U4_32_TABLE = {
    (m, b): _emit_wasm_dot4_32(is_u4=True, mode=m, batched=b)
    for m in ("portable", "relaxed", "relaxed_i32")
    for b in (False, True)
}
_DOT4_U4_64_TABLE = {r: _emit_wasm_dot4_u4_64(relaxed=r) for r in (False, True)}
_DOT4_I8_32_TABLE = {
    (r, b): _emit_wasm_dot4_32(
        is_u4=False, mode="relaxed" if r else "portable", batched=b
    )
    for r in (False, True)
    for b in (False, True)
}
_WASM_SIMD_DOT4_U4_I8_32_KBATCH_RELAXED = _emit_wasm_dot4_u4_kbatch_relaxed()
_WASM_SIMD_DOT4_I8_32_KBATCH_RELAXED = _emit_wasm_dot4_i8_kbatch_relaxed()

_WASM_SIMD_DOT4_U4_I8_32_KBATCH_WRAPPER = """\
static inline void loopty_wasm_dot4_u4_i8_32_kbatch(
    uint8_t const *__restrict__ wq, float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs, int32_t const *__restrict__ xsum,
    float *__restrict__ out, int32_t nb, int32_t nt) {
  for (int32_t b = 0; b < nb; ++b)
    loopty_wasm_dot4_u4_i8_32_batch(wq + b * 64, ws + b * 4, xq + b * nt * 32,
    xs + b * nt, xsum + b * nt, out, nt);
}"""

_WASM_SIMD_DOT4_I8_32_KBATCH_PORTABLE = """\
static inline void loopty_wasm_dot4_i8_32_kbatch(
    int8_t const *__restrict__ wq, float const *__restrict__ ws,
    int8_t const *__restrict__ xq,
    float const *__restrict__ xs, float *__restrict__ out, int32_t nb, int32_t nt) {
  for (int32_t b = 0; b < nb; ++b)
    loopty_wasm_dot4_i8_32_batch(wq + b * 128, ws + b * 4, xq + b * nt * 32,
    xs + b * nt, out, nt);
}"""

# ---------------------------------------------------------------------------
# Single-row dot, 4-row dot group, batch, and kbatch pattern matchers
# ---------------------------------------------------------------------------

_DOT_I8_32_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?P<acc>[A-Za-z_]\w*)\s*=\s*(?:\(int(?:16|32)_t\)\s*)?0;\n"
    r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<j>[A-Za-z_]\w*)\s*=\s*0;\s*(?P=j)"
    r"\s*<=\s*31;\s*\+\+(?P=j)\s*\)\n"
    r"[ \t]*(?P=acc)\s*=\s*(?P=acc)\s*\+\s*(?:\(\s*0\s*\+\s*|\(int32_t\)\s*\(\s*)"
    r"(?P<a>[A-Za-z_]\w*)\[(?P<aidx>[^\]]+)\]\s*\)\s*\*\s*"
    r"(?:\(\s*0\s*\+\s*|\(int32_t\)\s*\(\s*)(?P<b>[A-Za-z_]\w*)\[(?P<bidx>[^\]]+)"
    r"\]\s*\);"
)


def _compile_nibble_dot_regex(half: int, bias: int) -> re.Pattern[str]:
    return re.compile(
        r"(?m)^(?P<indent>[ \t]*)(?P<acc>[A-Za-z_]\w*)\s*=\s*(?:\(int(?:16|32)"
        r"_t\)\s*\(?0\)?|0);\n"
        r"[ \t]*for\s*\(\s*int(?:32|64)_t\s+(?P<j>[A-Za-z_]\w*)\s*=\s*0;\s*(?P=j)"
        rf"\s*<=\s*{half - 1};\s*\+\+(?P=j)\s*\)\n"
        r"[ \t]*(?P=acc)\s*=\s*(?P=acc)\s*\+\s*(?:\(int(?:16|32)_t\)\s*)"
        r"?\(\s*(?:\(int(?:16|32)_t\)\s*\(\s*)?"
        r"(?:\(int(?:16|32)_t\)\s*)"
        rf"?\(\s*{bias}\s*\+\s*\(uint8_t\)\s*\((?P<w>[A-Za-z_]\w*)"
        r"\[(?P<widx>[^\]]+)\]\s*&\s*15\)\s*\)\s*\*\s*(?:\(int(?:16|"
        r"32)_t\)\s*)?\(\s*0\s*\+\s*(?P<x>[A-Za-z_]\w*)"
        r"\[(?P<xidx>[^\]]+)\]\s*\)\s*\)?\s*\+\s*(?:\(int(?:16|32)"
        r"_t\)\s*\(\s*)?"
        rf"(?:\(int(?:16|32)_t\)\s*)?\(\s*{bias}\s*\+\s*loopty_rshift_uint8\((?P=w)"
        r"\[(?P<widx2>[^\]]+)\],\s*4\)\s*\)"
        r"\s*\*\s*(?:\(int(?:16|32)_t\)\s*)?\(\s*0\s*\+\s*(?P=x)\[(?P<xidx2>[^\]]+)"
        r"\]\s*\)\s*\)?\s*\);"
    )


_DOT_Q4_I8_32_RE = _compile_nibble_dot_regex(16, -8)
_DOT_U4_I8_32_RE = _compile_nibble_dot_regex(16, 0)
_DOT_U4_I8_64_RE = _compile_nibble_dot_regex(32, 0)

_DOT_CALL_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<acc>[A-Za-z_]\w*)\s*=\s*"
    r"loopty_wasm_dot_(?P<kind>u4_i8_32|u4_i8_64|i8_32)\(&\((?P<w>[A-Za-z_]\w*)"
    r"\[(?P<widx>[^\]]+)\]\),\s*"
    r"&\((?P<x>[A-Za-z_]\w*)\[(?P<xidx>[^\]]+)\]\)\);$"
)
_ACC_PREFIX = (
    r"^[ \t]*(?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\s*=\s*"
    r"(?:\(float\)\s*\(\s*)?(?P=out)\[(?P=oidx)\]\s*\+\s*"
    r"(?:\(double\)\s*)?\(\s*(?P<s>[A-Za-z_]\w*)\[(?P<sidx>[^\]]+)\]\s*\*\s*(?P<xs>[^)"
    r"]+)\)\s*\*\s*"
)
_ACC_U4_LINE_RE = re.compile(
    _ACC_PREFIX
    + r"\(\s*(?P<acc>[A-Za-z_]\w*)\s*"
    r"(?:\+\s*-1\s*\*\s*\(\s*8\s*\*\s*(?P<xsum1>[^)]+)\s*\)"
    r"|-\s*8\s*\*\s*(?P<xsum2>[^)]+))\s*\)\s*\)?;$"
)
_ACC_I8_LINE_RE = re.compile(_ACC_PREFIX + r"(?P<acc>[A-Za-z_]\w*)\s*\)?;$")


def _compile_dot4_batch_re(is_u4: bool) -> re.Pattern[str]:
    fn = "u4_i8_32" if is_u4 else "i8_32"
    xsum = r"(?P<xsum>[A-Za-z_]\w*)\[(?P<xsumidx>[^\]]+)\],\s*" if is_u4 else ""
    return re.compile(
        r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+(?P<p>[A-Za-z_]\w*)"
        r"\s*=\s*0;\s*"
        r"(?P=p)\s*<=\s*-1\s*\+\s*(?P<nt>[A-Za-z_]\w*);\s*\+\+(?P=p)\s*\)\n(?:[ "
        r"\t]*\{\n)?"
        rf"[ \t]*loopty_wasm_dot4_{fn}_acc\(&\((?P<w>[A-Za-z_]\w*)\[(?P<widx>[^\]]+)"
        r"\]\),\s*"
        r"&\((?P<s>[A-Za-z_]\w*)\[(?P<sidx>[^\]]+)\]\),\s*&\((?P<x>[A-Za-z_]\w*)"
        r"\[(?P<xidx>[^\]]+)\]\),\s*"
        rf"(?P<xs>[A-Za-z_]\w*)\[(?P<xsidx>[^\]]+)\],\s*{xsum}&\((?P<out>[A-Za-z_]\w*)"
        rf"\[(?P<oidx>[^\]]+)\]\)\);\n?(?:[ \t]*\}})?"
    )


def _compile_dot4_kbatch_re(is_u4: bool) -> re.Pattern[str]:
    fn = "u4_i8_32" if is_u4 else "i8_32"
    xsum = r"&\((?P<xsum>[A-Za-z_]\w*)\[(?P<xsumidx>[^\]]+)\]\),\s*" if is_u4 else ""
    return re.compile(
        r"(?m)^(?P<indent>[ \t]*)for\s*\(\s*int(?:32|64)_t\s+(?P<b>[A-Za-z_]\w*)"
        r"\s*=\s*0;\s*"
        r"(?P=b)\s*<=\s*-1\s*\+\s*(?P<nb>[A-Za-z_]\w*);\s*\+\+(?P=b)\s*\)\n"
        r"(?:[ \t]*if\s*\(\s*-1\s*\+\s*(?P<nt_if>[A-Za-z_]\w*)\s*>=\s*0\s*\)\n)?"
        rf"[ \t]*loopty_wasm_dot4_{fn}_batch\(&\((?P<w>[A-Za-z_]\w*)\[(?P<widx>[^\]]+)"
        r"\]\),\s*"
        r"&\((?P<s>[A-Za-z_]\w*)\[(?P<sidx>[^\]]+)\]\),\s*&\((?P<x>[A-Za-z_]\w*)"
        r"\[(?P<xidx>[^\]]+)\]\),\s*"
        r"&\((?P<xs>[A-Za-z_]\w*)\[(?P<xsidx>[^\]]+)\]\),"
        rf"\s*{xsum}&\((?P<out>[A-Za-z_]\w*)\[(?P<oidx>[^\]]+)\]\),\s*"
        r"\(int32_t\)\((?P<nt>[A-Za-z_]\w*)\)\);"
    )


_DOT4_BATCH_U4_LOOP_RE = _compile_dot4_batch_re(True)
_DOT4_BATCH_I8_LOOP_RE = _compile_dot4_batch_re(False)
_DOT4_KBATCH_U4_LOOP_RE = _compile_dot4_kbatch_re(True)
_DOT4_KBATCH_I8_LOOP_RE = _compile_dot4_kbatch_re(False)


def _parse_dot_acc_pair(line1: str, line2: str) -> dict[str, str] | None:
    m1 = _DOT_CALL_LINE_RE.match(line1)
    if m1 is None:
        return None
    kind, acc = m1.group("kind"), m1.group("acc")
    is_u4 = kind in ("u4_i8_32", "u4_i8_64")
    m2 = (_ACC_U4_LINE_RE if is_u4 else _ACC_I8_LINE_RE).match(line2)
    if m2 is None or m2.group("acc") != acc:
        return None
    return {
        "indent": m1.group("indent"),
        "kind": kind,
        "w": m1.group("w"),
        "widx": m1.group("widx").strip(),
        "x": m1.group("x"),
        "xidx": m1.group("xidx").strip(),
        "out": m2.group("out"),
        "oidx": m2.group("oidx").strip(),
        "s": m2.group("s"),
        "sidx": m2.group("sidx").strip(),
        "xs": m2.group("xs").strip(),
        "xsum": (m2.group("xsum1") or m2.group("xsum2") or "").strip() if is_u4 else "",
    }


def _fuse_simd128_dot4_groups(c_body: str) -> str:
    """Fuse 4 consecutive row-packed 32/64-el block dot updates into one SIMD call."""
    if "loopty_wasm_dot_" not in c_body:
        return c_body
    lines = c_body.splitlines()
    out_lines: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        if i + 7 < n:
            g = [
                _parse_dot_acc_pair(lines[i + 2 * k], lines[i + 2 * k + 1])
                for k in range(4)
            ]
            if all(p is not None for p in g):
                p0 = g[0]
                assert p0 is not None
                w_step = 16 if p0["kind"] == "u4_i8_32" else 32
                if all(
                    p is not None
                    and all(
                        p[k] == p0[k]
                        for k in (
                            "indent",
                            "kind",
                            "w",
                            "x",
                            "xidx",
                            "out",
                            "s",
                            "xs",
                            "xsum",
                        )
                    )
                    for p in g[1:]
                ) and all(
                    g[k] is not None
                    and _index_offset(p0["widx"], g[k]["widx"]) == k * w_step
                    and _index_offset(p0["sidx"], g[k]["sidx"]) == k
                    and _index_offset(p0["oidx"], g[k]["oidx"]) == k
                    for k in (1, 2, 3)
                ):
                    extra = f"{p0['xsum']}, " if p0["kind"] != "i8_32" else ""
                    out_lines.append(
                        f"{p0['indent']}loopty_wasm_dot4_{p0['kind']}_acc("
                        f"&({p0['w']}[{p0['widx']}]), &({p0['s']}[{p0['sidx']}]), "
                        f"&({p0['x']}[{p0['xidx']}]), {p0['xs']}, "
                        f"{extra}&({p0['out']}[{p0['oidx']}]));"
                    )
                    i += 8
                    continue
        out_lines.append(lines[i])
        i += 1
    return "\n".join(out_lines)


def _fuse_simd128_dot4_batch_loops(c_body: str) -> str:
    """Hoist loop-invariant 4-row weight loads across contiguous token/batch loops."""
    if "_acc(" not in c_body:
        return c_body

    def _make_repl(is_u4: bool):
        fn = (
            "loopty_wasm_dot4_u4_i8_32_batch"
            if is_u4
            else "loopty_wasm_dot4_i8_32_batch"
        )

        def _repl(m: re.Match[str]) -> str:
            p = m.group("p")
            var_re = re.compile(rf"\b{re.escape(p)}\b")
            if var_re.search(m.group("widx")) or var_re.search(m.group("sidx")):
                return m.group(0)
            xbase = _strip_linear_var(m.group("xidx"), p, 32)
            xsbase = _strip_linear_var(m.group("xsidx"), p, 1)
            obase = _strip_linear_var(m.group("oidx"), p, 4)
            xsumbase = _strip_linear_var(m.group("xsumidx"), p, 1) if is_u4 else ""
            if None in (xbase, xsbase, obase, xsumbase):
                return m.group(0)
            xsum_arg = f"&({m.group('xsum')}[{xsumbase}]), " if is_u4 else ""
            return (
                f"{m.group('indent')}{fn}(&({m.group('w')}[{m.group('widx').strip()}])"
                ", "
                f"&({m.group('s')}[{m.group('sidx').strip()}]), "
                f"&({m.group('x')}[{xbase}]), "
                f"&({m.group('xs')}[{xsbase}]), {xsum_arg}&({m.group('out')}[{obase}])"
                ", "
                f"(int32_t)({m.group('nt')}));"
            )

        return _repl

    c_body = _DOT4_BATCH_U4_LOOP_RE.sub(_make_repl(True), c_body)
    return _DOT4_BATCH_I8_LOOP_RE.sub(_make_repl(False), c_body)


def _fuse_simd128_dot4_kbatch_loops(c_body: str) -> str:
    """Promote 2D ``(b, p)`` batch-dot loops into register-accumulated K-loops."""
    if "_batch(" not in c_body:
        return c_body

    def _make_repl(is_u4: bool):
        fn = (
            "loopty_wasm_dot4_u4_i8_32_kbatch"
            if is_u4
            else "loopty_wasm_dot4_i8_32_kbatch"
        )
        w_stride = 64 if is_u4 else 128

        def _repl(m: re.Match[str]) -> str:
            b, nt = m.group("b"), m.group("nt")
            if (m.group("nt_if") and m.group("nt_if") != nt) or re.search(
                rf"\b{re.escape(b)}\b", m.group("oidx")
            ):
                return m.group(0)
            wbase = _strip_linear_var(m.group("widx"), b, w_stride)
            sbase = _strip_linear_var(m.group("sidx"), b, 4)
            xbase = _strip_symbolic_mul(m.group("xidx"), b, f"32 * {nt}")
            xsbase = _strip_symbolic_mul(m.group("xsidx"), b, nt)
            xsumbase = _strip_symbolic_mul(m.group("xsumidx"), b, nt) if is_u4 else ""
            if None in (wbase, sbase, xbase, xsbase, xsumbase):
                return m.group(0)
            xsum_arg = f"&({m.group('xsum')}[{xsumbase}]), " if is_u4 else ""
            return (
                f"{m.group('indent')}{fn}(&({m.group('w')}[{wbase}]), "
                f"&({m.group('s')}[{sbase}]), "
                f"&({m.group('x')}[{xbase}]), &({m.group('xs')}[{xsbase}]), {xsum_arg}"
                f"&({m.group('out')}[{m.group('oidx').strip()}]), (int32_t)"
                f"({m.group('nb')}), (int32_t)({nt}));"
            )

        return _repl

    c_body = _DOT4_KBATCH_U4_LOOP_RE.sub(_make_repl(True), c_body)
    return _DOT4_KBATCH_I8_LOOP_RE.sub(_make_repl(False), c_body)


def _lower_dot_idioms_core(c_body: str) -> str:
    """Lower single-row dot loops and fuse 4-row / batch / kbatch dot patterns."""
    if "<= 31;" in c_body or "<= 15;" in c_body:

        def _sub_i8(m: re.Match[str]) -> str:
            j = m.group("j")
            abase = _strip_linear_var(m.group("aidx"), j, 1)
            bbase = _strip_linear_var(m.group("bidx"), j, 1)
            if abase is None or bbase is None:
                return m.group(0)
            return (
                f"{m.group('indent')}{m.group('acc')} = "
                f"loopty_wasm_dot_i8_32(&({m.group('a')}[{abase}]), "
                f"&({m.group('b')}[{bbase}]));"
            )

        c_body = _DOT_I8_32_RE.sub(_sub_i8, c_body)
        if "loopty_rshift_uint8(" in c_body:

            def _sub_nib(fn: str, half: int):
                def _r(m: re.Match[str]) -> str:
                    j = m.group("j")
                    wbase = _strip_linear_var(m.group("widx"), j, 1)
                    wbase2 = _strip_linear_var(m.group("widx2"), j, 1)
                    xbase = _strip_linear_var(m.group("xidx"), j, 1)
                    xbase2 = _strip_linear_var(m.group("xidx2"), j, 1)
                    if (
                        wbase is None
                        or wbase2 is None
                        or xbase is None
                        or xbase2 is None
                        or _index_offset(wbase, wbase2) != 0
                        or _index_offset(xbase, xbase2) != half
                    ):
                        return m.group(0)
                    return (
                        f"{m.group('indent')}{m.group('acc')} = {fn}("
                        f"&({m.group('w')}[{wbase}]), "
                        f"&({m.group('x')}[{xbase}]));"
                    )

                return _r

            c_body = _DOT_Q4_I8_32_RE.sub(
                _sub_nib("loopty_wasm_dot_q4_i8_32", 16), c_body
            )
            c_body = _DOT_U4_I8_32_RE.sub(
                _sub_nib("loopty_wasm_dot_u4_i8_32", 16), c_body
            )
            c_body = _DOT_U4_I8_64_RE.sub(
                _sub_nib("loopty_wasm_dot_u4_i8_64", 32), c_body
            )
    return _fuse_simd128_dot4_kbatch_loops(
        _fuse_simd128_dot4_batch_loops(_fuse_simd128_dot4_groups(c_body))
    )
