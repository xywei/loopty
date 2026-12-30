# SPDX-License-Identifier: MIT
"""LIR traversal and C99 emission helpers for :class:`LIRForeignCall`."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL, ForeignFunc

__all__ = [
    "collect_foreign_calls",
    "collect_foreign_cflags",
    "collect_foreign_link_flags",
    "emit_foreign_call_stmt",
    "emit_foreign_preamble",
    "has_foreign_calls",
]


def _c_string_literal(text: str) -> str:
    """Escape a Python string as a safe C99 double-quoted string literal."""
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _sanitize_c_ident(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", text)


def _format_ext_include(inc: str) -> str:
    s = inc.strip()
    if s.startswith("#include"):
        return s
    if (s.startswith("<") and s.endswith(">")) or (
        s.startswith('"') and s.endswith('"')
    ):
        return f"#include {s}"
    return f"#include <{s}>"


def collect_foreign_calls(
    kernel: Any,
    callees: Sequence[Any] = (),
) -> tuple[Any, ...]:
    """Collect all :class:`LIRForeignCall` statements in ``kernel`` and ``callees``."""
    from loopty.ir.lir.nodes import (
        LIRAffineRegion,
        LIRFor,
        LIRForeignCall,
        LIRIf,
        LIRWhile,
    )

    found: list[Any] = []

    def _walk(stmts: Sequence[Any]) -> None:
        for s in stmts:
            if isinstance(s, LIRForeignCall):
                found.append(s)
            elif isinstance(s, (LIRFor, LIRWhile, LIRAffineRegion)):
                _walk(s.body)
            elif isinstance(s, LIRIf):
                _walk(s.then_body)
                if s.else_body:
                    _walk(s.else_body)

    for knl in (kernel, *callees):
        _walk(knl.body)
    return tuple(found)


def has_foreign_calls(kernel: Any, callees: Sequence[Any] = ()) -> bool:
    """Return True if ``kernel`` or any callee contains an ``LIRForeignCall``."""
    return len(collect_foreign_calls(kernel, callees)) > 0


def collect_foreign_link_flags(foreign_calls: Sequence[Any]) -> tuple[str, ...]:
    """Collect deduplicated linker flags (``-lfoo``, ``-ldl``, ext mod libs)."""
    flags: list[str] = []
    seen: set[str] = set()

    def _add(flag: str) -> None:
        if flag and flag not in seen:
            seen.add(flag)
            flags.append(flag)

    needs_dl = False
    for fc in foreign_calls:
        spec: ForeignFunc = fc.spec if hasattr(fc, "spec") else fc
        kind = spec.library_kind
        if kind == "link_lib" and spec.library_link_flag:
            _add(spec.library_link_flag)
        elif kind == "dlopen":
            needs_dl = True
        elif kind == "external_module":
            mod = spec.external_module
            for lib in getattr(mod, "link_libs", ()):
                s = str(lib).strip()
                if s:
                    if (
                        s.startswith("-")
                        or "/" in s
                        or s.endswith((".a", ".so", ".dylib", ".lib"))
                    ):
                        _add(s)
                    else:
                        _add(f"-l{s}")
    if needs_dl:
        _add("-ldl")
    return tuple(flags)


def collect_foreign_cflags(foreign_calls: Sequence[Any]) -> tuple[str, ...]:
    """Collect deduplicated extra compiler flags from embedded external C modules."""
    flags: list[str] = []
    seen: set[str] = set()
    for fc in foreign_calls:
        spec: ForeignFunc = fc.spec if hasattr(fc, "spec") else fc
        if spec.library_kind == "external_module":
            mod = spec.external_module
            for fl in getattr(mod, "extra_cflags", ()):
                s = str(fl).strip()
                if s and s not in seen:
                    seen.add(s)
                    flags.append(s)
    return tuple(flags)


def emit_foreign_preamble(
    foreign_specs: Sequence[ForeignFunc],
) -> tuple[list[str], list[str], dict[tuple[str, str], str], str | None]:
    """Emit C99 includes, ``extern`` decls, embedded C modules, and dlopen table."""
    extra_includes: list[str] = []
    seen_inc: set[str] = set()
    decl_lines: list[str] = []
    dlopen_vars: dict[tuple[str, str], str] = {}
    seen_extern: set[str] = set()
    seen_ext_mods: set[tuple[str, str]] = set()
    dlopen_entries: list[tuple[str, str, str, str]] = []

    def _add_inc(inc_line: str) -> None:
        if inc_line not in seen_inc:
            seen_inc.add(inc_line)
            extra_includes.append(inc_line)

    if any(s.library_kind == "dlopen" for s in foreign_specs):
        _add_inc("#include <dlfcn.h>")
        _add_inc("#include <stddef.h>")
        _add_inc("#include <stdio.h>")
        _add_inc("#include <string.h>")

    if any(
        s.abi == "fortran" and any(p.is_char for p in s.params) for s in foreign_specs
    ):
        _add_inc("#include <stddef.h>")

    for spec in foreign_specs:
        kind = spec.library_kind
        if kind == "external_module":
            mod = spec.external_module
            sha = str(mod.source_sha256)
            actual_sha = hashlib.sha256(mod.c_source.encode("utf-8")).hexdigest()
            if actual_sha != sha:
                raise ValueError(
                    f"SHA-256 mismatch for AOTExternalCModule {mod.name!r}: "
                    f"expected {sha}, computed {actual_sha}"
                )
            mod_key = (mod.name, sha)
            if mod_key not in seen_ext_mods:
                seen_ext_mods.add(mod_key)
                for inc in getattr(mod, "includes", ()):
                    _add_inc(_format_ext_include(str(inc)))
                guard = (
                    f"LOOPTY_FOREIGN_EXTMOD_{_sanitize_c_ident(mod.name)}_{sha[:16]}"
                )
                decl_lines.extend(
                    [
                        f"/* Embedded AOTExternalCModule {mod.name!r} "
                        f"(sha256={sha}, evidence={FOREIGN_EVIDENCE_LABEL}) */",
                        f"#ifndef {guard}",
                        f"#define {guard}",
                    ]
                )
                if getattr(mod, "header_decls", ""):
                    decl_lines.append(mod.header_decls.rstrip())
                decl_lines.extend([mod.c_source.rstrip(), f"#endif /* {guard} */", ""])
        elif kind == "dlopen":
            dl_path = spec.library_dlopen_path
            assert dl_path is not None
            key = (dl_path, spec.c_symbol)
            if key not in dlopen_vars:
                idx = len(dlopen_entries)
                safe_sym = _sanitize_c_ident(spec.c_symbol)
                typedef_name = f"__loopty_ffi_fn_{idx}_{safe_sym}_t"
                fn_var = f"__loopty_ffi_fp_{idx}_{safe_sym}"
                ret_c = (
                    "void" if spec.return_type is None else spec.return_type.c_type
                )
                ptypes = spec.c_abi_param_types()
                param_str = ", ".join(ptypes) if ptypes else "void"
                decl_lines.append(
                    f"typedef {ret_c} (*{typedef_name})({param_str});"
                )
                decl_lines.append(f"static {typedef_name} {fn_var} = NULL;")
                dlopen_vars[key] = fn_var
                dlopen_entries.append((dl_path, spec.c_symbol, fn_var, typedef_name))
        else:
            c_sym = spec.c_symbol
            if c_sym not in seen_extern:
                seen_extern.add(c_sym)
                decl_lines.extend(
                    [
                        f"/* Foreign FFI ({spec.abi}, "
                        f"evidence={FOREIGN_EVIDENCE_LABEL}) */",
                        spec.c_extern_declaration(),
                        "",
                    ]
                )

    resolver_name: str | None = None
    if dlopen_entries:
        resolver_name = "__loopty_resolve_foreign_syms"
        decl_lines.extend(
            [
                f"static void {resolver_name}(void) {{",
                "    static int __loopty_ffi_ready = 0;",
                "    if (__loopty_ffi_ready) return;",
                "#ifdef _OPENMP",
                "    #pragma omp critical(loopty_ffi_dlopen)",
                "#endif",
                "    {",
                "        if (!__loopty_ffi_ready) {",
            ]
        )
        path_to_hvar: dict[str, str] = {}
        for idx, (dl_path, c_sym, fn_var, _typedef) in enumerate(dlopen_entries):
            if dl_path not in path_to_hvar:
                hvar = f"__ffi_h_{len(path_to_hvar)}"
                path_to_hvar[dl_path] = hvar
                lit = _c_string_literal(dl_path)
                decl_lines.extend(
                    [
                        f"            void *{hvar} = dlopen({lit}, "
                        "RTLD_LAZY | RTLD_LOCAL);",
                        f"            if (!{hvar}) {{",
                        f'                fprintf(stderr, "loopty FFI dlopen failed '
                        f'for %s: %s\\n", {lit}, dlerror());',
                        "                abort();",
                        "            }",
                    ]
                )
            hvar = path_to_hvar[dl_path]
            sym_lit = _c_string_literal(c_sym)
            svar = f"__ffi_s_{idx}"
            decl_lines.extend(
                [
                    f"            void *{svar} = dlsym({hvar}, {sym_lit});",
                    f"            if (!{svar}) {{",
                    f'                fprintf(stderr, "loopty FFI dlsym failed '
                    f'for %s: %s\\n", {sym_lit}, dlerror());',
                    "                abort();",
                    "            }",
                    f"            memcpy(&{fn_var}, &{svar}, sizeof({fn_var}));",
                ]
            )
        decl_lines.extend(
            [
                "            __loopty_ffi_ready = 1;",
                "        }",
                "    }",
                "}",
                "",
            ]
        )

    return (extra_includes, decl_lines, dlopen_vars, resolver_name)


def emit_foreign_call_stmt(
    stmt: Any,
    formatted_args: Sequence[str],
    *,
    dlopen_vars: Mapping[tuple[str, str], str],
    pad: str,
    fresh_tmp: Callable[[str], str],
    result_is_alloc: bool,
    result_name: str | None = None,
) -> list[str]:
    """Emit ABI-accurate C99 lines for one :class:`LIRForeignCall` statement."""
    spec: ForeignFunc = stmt.spec
    lines: list[str] = []
    call_args: list[str] = []
    hidden_lens: list[str] = []

    for param, raw_arg_c in zip(spec.params, formatted_args, strict=True):
        if param.is_buffer:
            call_args.append(raw_arg_c)
        elif spec.abi == "fortran":
            tmp = fresh_tmp(f"__ffi_{param.name}")
            if param.is_char:
                lines.append(f"{pad}const char {tmp} = (char)({raw_arg_c});")
                call_args.append(f"&{tmp}")
                hidden_lens.append("(size_t)1")
            else:
                lines.append(
                    f"{pad}const {param.c_base_type} {tmp} = "
                    f"({param.c_base_type})({raw_arg_c});"
                )
                call_args.append(f"&{tmp}")
        else:
            if param.is_char:
                call_args.append(f"(char)({raw_arg_c})")
            elif param.dtype.is_complex:
                call_args.append(raw_arg_c)
            else:
                call_args.append(f"({param.c_base_type})({raw_arg_c})")

    call_args.extend(hidden_lens)
    args_str = ", ".join(call_args)

    if spec.library_kind == "dlopen":
        assert spec.library_dlopen_path is not None
        callee_expr = dlopen_vars[(spec.library_dlopen_path, spec.c_symbol)]
    else:
        callee_expr = spec.c_symbol

    lines.append(
        f"{pad}/* lir.foreign_call: {spec.c_symbol} "
        f"(abi={spec.abi}, evidence={spec.evidence}) */"
    )
    c_res = result_name if result_name is not None else stmt.result
    if c_res is None:
        lines.append(f"{pad}{callee_expr}({args_str});")
    elif result_is_alloc:
        lines.append(f"{pad}{c_res} = {callee_expr}({args_str});")
    else:
        rdt = stmt.result_dtype or spec.return_type
        assert rdt is not None
        lines.append(
            f"{pad}const {rdt.c_type} {c_res} = {callee_expr}({args_str});"
        )
    return lines
