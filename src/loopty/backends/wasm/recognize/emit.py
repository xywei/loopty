"""C body emission and replacement for recognized WebAssembly SIMD128 kernels."""

from __future__ import annotations

import re

from .exprs import WasmLoweringMatch

_C_SIG_RE = re.compile(
    r"(?ms)^(?P<prefix>(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+[A-Za-z_]\w*\s*"
    r"\((?P<params>[^)]*)\))\s*\{.*\}\s*$"
)
_C_PARAM_NAME_RE = re.compile(r"([A-Za-z_]\w*)\s*$")


def _extract_c_param_names(params_str: str) -> set[str]:
    names: set[str] = set()
    for part in params_str.split(","):
        m = _C_PARAM_NAME_RE.search(part.strip())
        if m:
            names.add(m.group(1))
    return names


def _row_ptr(arr: str, p: str, dim: str) -> str:
    return f"{arr} + (size_t){p} * (size_t)({dim})"


def emit_recognized_wasm_body(
    match: WasmLoweringMatch,
    *,
    c_params: set[str],
    fast_math: bool = False,
) -> str | None:
    """Emit the indented C function body statements for ``match``, or ``None``."""
    b = match.binding_map
    kind = match.kind

    def _has_sym(name: str | None) -> bool:
        if name is None:
            return True
        return name.isdigit() or name in c_params

    if kind == "wasm_simd_quant_row_i8":
        if not all(
            _has_sym(b[k]) for k in ("nt", "dim", "x", "x_q", "x_scale", "x_sum")
        ):
            return None
        nt, dim = b["nt"], b["dim"]
        return (
            f"  for (int32_t p = 0; p < (int32_t)({nt}); ++p)\n"
            f"    loopty_wasm_quant_row_i8((int32_t)({dim}), "
            f"{_row_ptr(b['x'], 'p', dim)}, {_row_ptr(b['x_q'], 'p', dim)}, "
            f"&({b['x_scale']}[p]), &({b['x_sum']}[p]));"
        )

    if kind == "wasm_simd_gelu_quant_row":
        if not all(
            _has_sym(b[k]) for k in ("nt", "dim", "x", "x_q", "x_scale", "x_sum")
        ):
            return None
        nt, dim = b["nt"], b["dim"]
        tmp = b["tmp"]
        tmp_arg = (
            _row_ptr(tmp, "p", dim)
            if (tmp is not None and tmp in c_params)
            else "(float *)0"
        )
        fn = (
            "loopty_wasm_gelu_quant_row_fast"
            if fast_math
            else "loopty_wasm_gelu_quant_row_exact"
        )
        return (
            f"  for (int32_t p = 0; p < (int32_t)({nt}); ++p)\n"
            f"    {fn}((int32_t)({dim}), {_row_ptr(b['x'], 'p', dim)}, {tmp_arg}, "
            f"{_row_ptr(b['x_q'], 'p', dim)}, &({b['x_scale']}[p]), "
            f"&({b['x_sum']}[p]));"
        )

    if kind == "wasm_simd_layernorm_quant_row":
        req = (
            "nt",
            "dim",
            "x",
            "w",
            "b",
            "inv_d",
            "eps",
            "y_out",
            "x_q",
            "x_scale",
            "x_sum",
        )
        if not all(_has_sym(b[k]) for k in req) or not _has_sym(b["residual"]):
            return None
        nt, dim = b["nt"], b["dim"]
        res = b["residual"]
        res_arg = _row_ptr(res, "p", dim) if res is not None else "(float const *)0"
        return (
            f"  for (int32_t p = 0; p < (int32_t)({nt}); ++p)\n"
            f"    loopty_wasm_layernorm_quant_row((int32_t)({dim}), "
            f"{_row_ptr(b['x'], 'p', dim)}, {res_arg}, {b['w']}, {b['b']}, "
            f"{b['inv_d']}, {b['eps']}, {_row_ptr(b['y_out'], 'p', dim)}, "
            f"{_row_ptr(b['x_q'], 'p', dim)}, &({b['x_scale']}[p]), "
            f"&({b['x_sum']}[p]));"
        )

    if kind == "wasm_simd_embedding_layernorm_quant":
        req_emb = (
            "nt",
            "dim",
            "we_q",
            "we_s",
            "tids",
            "pos",
            "tt",
            "emb_tmp",
            "w",
            "b",
            "inv_d",
            "eps",
            "y_out",
            "x_q",
            "x_scale",
            "x_sum",
        )
        if not all(_has_sym(b[k]) for k in req_emb):
            return None
        nt, dim, tids = b["nt"], b["dim"], b["tids"]
        return (
            f"  for (int32_t p = 0; p < (int32_t)({nt}); ++p)\n"
            f"    loopty_wasm_embedding_i8_layernorm_quant_row((int32_t)({dim}), "
            f"{b['we_q']} + (size_t){tids}[p] * (size_t)({dim}), "
            f"{b['we_s']}[{tids}[p]], {_row_ptr(b['pos'], 'p', dim)}, {b['tt']}, "
            f"{b['w']}, {b['b']}, {b['inv_d']}, {b['eps']}, "
            f"{_row_ptr(b['emb_tmp'], 'p', dim)}, {_row_ptr(b['y_out'], 'p', dim)}, "
            f"{_row_ptr(b['x_q'], 'p', dim)}, &({b['x_scale']}[p]), "
            f"&({b['x_sum']}[p]));"
        )

    if kind in ("wasm_simd_pade_gelu", "wasm_simd_pade_tanh"):
        if not all(_has_sym(b[k]) for k in ("x", "out")):
            return None
        # Ensure any symbolic names inside n_expr are present in c_params
        for sym in re.findall(r"[A-Za-z_]\w*", str(b["n_expr"])):
            if sym != "size_t" and sym not in c_params:
                return None
        return f"  {match.helper}((int32_t)({b['n_expr']}), {b['x']}, {b['out']});"

    return None


def replace_c_function_body(
    annotated_c: str, match: WasmLoweringMatch, *, fast_math: bool = False
) -> str | None:
    """Replace the function body in ``annotated_c`` using structured ``match``."""
    m = _C_SIG_RE.search(annotated_c)
    if m is None:
        return None
    c_params = _extract_c_param_names(m.group("params"))
    body = emit_recognized_wasm_body(match, c_params=c_params, fast_math=fast_math)
    if body is None:
        return None
    prefix = m.group("prefix")
    return f"{annotated_c[: m.start()]}{prefix}\n{{\n{body}\n}}{annotated_c[m.end() :]}"

