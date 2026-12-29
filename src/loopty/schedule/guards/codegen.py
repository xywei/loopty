"""Branch-hoisted C / Wasm / OpenCL codegen and zero-Python native C dispatcher."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any as TypingAny

from loopty.schedule.guards.types import DispatchBranch

if TYPE_CHECKING:
    from loopty.schedule.guards.dispatch import DispatchSchedule

def _sanitize_c_ident(label: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in label)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip("_") or "fast"
    if cleaned[0].isdigit():
        cleaned = f"b_{cleaned}"
    return cleaned


def _split_c_kernel_source(
    source: str,
    *,
    is_opencl: bool = False,
) -> tuple[str, str, str, str, str]:
    """Split generated kernel source into ``(preamble, qual, fn_name, sig, body)``."""
    import re

    if is_opencl:
        pat = re.compile(
            r"((?:__kernel|kernel)\s+(?:__attribute__\s*\(\(.*?\)\)\s+)*void"
            r"(?:\s+__attribute__\s*\(\(.*?\)\))*)\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{",
            re.MULTILINE | re.DOTALL,
        )
    else:
        pat = re.compile(
            r"((?:(?:extern|static|inline|__attribute__\s*\(\(.*?\)\))\s+)*void"
            r"(?:\s+__attribute__\s*\(\(.*?\)\))*)\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{",
            re.MULTILINE | re.DOTALL,
        )
    matches = list(pat.finditer(source))
    if not matches:
        raise ValueError("could not locate generated kernel function definition")
    m = matches[-1]
    preamble = source[: m.start()].strip()
    qual = m.group(1).strip()
    fn_name = m.group(2).strip()
    sig = " ".join(m.group(3).split())
    body = source[m.end() - 1 :].strip()
    return preamble, qual, fn_name, sig, body


def _parse_c_param_names(sig: str) -> tuple[tuple[str, str], ...]:
    """Extract ``((c_type, param_name), ...)`` from a C/OpenCL parameter list."""
    import re

    out: list[tuple[str, str]] = []
    if not sig.strip() or sig.strip() == "void":
        return ()
    for raw in sig.split(","):
        part = raw.strip()
        if not part:
            continue
        m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", part)
        if m is None:
            raise ValueError(f"cannot parse C parameter declaration: {part!r}")
        name = m.group(1)
        ctype = part[: m.start()].strip()
        out.append((ctype, name))
    return tuple(out)


def _split_preamble_blocks(preamble: str) -> list[str]:
    """Split a C/OpenCL preamble into atomic logical blocks."""
    lines = preamble.splitlines()
    blocks: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        # Keep #if ... #endif block atomic (respecting nesting)
        if stripped.startswith(("#if ", "#ifdef ", "#ifndef ")):
            buf = [line]
            depth = 1
            i += 1
            while i < n and depth > 0:
                cur = lines[i]
                cs = cur.strip()
                if cs.startswith(("#if ", "#ifdef ", "#ifndef ")):
                    depth += 1
                elif cs.startswith("#endif"):
                    depth -= 1
                buf.append(cur)
                i += 1
            blocks.append("\n".join(buf))
            continue
        # Keep backslash-continued #define blocks atomic
        if line.rstrip().endswith("\\"):
            buf = [line]
            i += 1
            while i < n:
                buf.append(lines[i])
                if not lines[i].rstrip().endswith("\\"):
                    i += 1
                    break
                i += 1
            blocks.append("\n".join(buf))
            continue
        blocks.append(line)
        i += 1
    return blocks


def _merge_preambles(preambles: Sequence[str]) -> str:
    """Deduplicate C/Wasm/OpenCL preambles safely across multiple Loopy branches."""
    includes_and_pragmas: list[str] = []
    macro_def_block: str | None = None
    helper_blocks: list[str] = []
    seen_inc: set[str] = set()
    seen_helpers: set[str] = set()
    has_undef_call = False

    for pre in preambles:
        if not pre:
            continue
        blocks = _split_preamble_blocks(pre)
        idx = 0
        while idx < len(blocks):
            blk = blocks[idx]
            s = blk.strip()
            if s.startswith("#define LOOPY_CALL_WITH_INTEGER_TYPES"):
                macro_def_block = blk
                idx += 1
                continue
            if s == "#undef LOOPY_CALL_WITH_INTEGER_TYPES":
                has_undef_call = True
                idx += 1
                continue
            if s.startswith("#define LOOPY_DEFINE_"):
                # Group #define LOOPY_DEFINE_X + call macro + #undef X
                group = [blk]
                j = idx + 1
                while j < len(blocks) and j <= idx + 2:
                    nxt = blocks[j].strip()
                    if nxt.startswith(
                        ("LOOPY_CALL_WITH_INTEGER_TYPES(", "#undef LOOPY_DEFINE_")
                    ):
                        group.append(blocks[j])
                        j += 1
                    else:
                        break
                combined = "\n".join(group)
                if combined not in seen_helpers:
                    seen_helpers.add(combined)
                    helper_blocks.append(combined)
                idx = j
                continue
            if s.startswith(("#include", "#pragma", "#if ", "#ifdef ", "#ifndef ")):
                if blk not in seen_inc:
                    seen_inc.add(blk)
                    includes_and_pragmas.append(blk)
                idx += 1
                continue
            if blk not in seen_helpers:
                seen_helpers.add(blk)
                helper_blocks.append(blk)
            idx += 1

    out: list[str] = []
    out.extend(includes_and_pragmas)
    if macro_def_block is not None:
        out.append(macro_def_block)
    out.extend(helper_blocks)
    if macro_def_block is not None and has_undef_call:
        out.append("#undef LOOPY_CALL_WITH_INTEGER_TYPES")
    return "\n".join(out)


def _emit_dispatch_code(
    dispatch: DispatchSchedule,
    target: str | None = None,
) -> str:
    """Emit branch-hoisted C, Wasm, or OpenCL dispatch code for ``dispatch``."""
    eff_target = (target or dispatch.target or "c").strip().lower()
    is_wasm = eff_target == "wasm"
    is_opencl = eff_target == "opencl" or eff_target.startswith("opencl:")

    def _emit_one(sched: TypingAny) -> str:
        s = sched if sched.target == eff_target else sched.retarget(eff_target)
        if is_wasm:
            from loopty.backends.wasm import emit_wasm_c

            return emit_wasm_c(s)
        from loopty.backends.executor import emit_code

        return emit_code(s, target=eff_target)

    fb_src = _emit_one(dispatch.fallback)
    fb_pre, fb_qual, fn_name, fb_sig, fb_body = _split_c_kernel_source(
        fb_src, is_opencl=is_opencl
    )
    param_pairs = _parse_c_param_names(fb_sig)
    call_args = ", ".join(pname for _, pname in param_pairs)

    preambles: list[str] = [fb_pre]
    helper_defs: list[str] = []
    branch_calls: list[tuple[DispatchBranch, str, str | None]] = []

    helper_qual = "static void" if is_opencl else "static inline void"

    for idx, br in enumerate(dispatch.branches):
        br_src = _emit_one(br.schedule)
        br_pre, _br_qual, _br_fn, br_sig, br_body = _split_c_kernel_source(
            br_src, is_opencl=is_opencl
        )
        preambles.append(br_pre)
        safe_lbl = _sanitize_c_ident(br.label)
        helper_name = f"{fn_name}__fastpath_{idx}_{safe_lbl}"
        c_expr = br.guard.to_c_expr()
        helper_defs.append(
            f"/* Fast path {idx}: {br.label} when ({br.guard}) */\n"
            f"{helper_qual} {helper_name}({br_sig})\n{br_body}"
        )
        branch_calls.append((br, helper_name, c_expr))

    fb_helper = f"{fn_name}__fallback"
    helper_defs.append(
        f"/* General fallback path */\n"
        f"{helper_qual} {fb_helper}({fb_sig})\n{fb_body}"
    )

    merged_preamble = _merge_preambles(preambles)
    all_c_hoistable = all(c_expr is not None for _, _, c_expr in branch_calls)

    dispatch_lines: list[str] = []
    if all_c_hoistable:
        dispatch_lines.append(
            f"/* Verified branch-hoisted dispatcher for {dispatch.name} */"
        )
        dispatch_lines.append(f"{fb_qual} {fn_name}({fb_sig})")
        dispatch_lines.append("{")
        for br, helper_name, c_expr in branch_calls:
            assert c_expr is not None
            dispatch_lines.append(f"  if ({c_expr}) /* {br.label} */")
            dispatch_lines.append("  {")
            dispatch_lines.append(f"    {helper_name}({call_args});")
            dispatch_lines.append("    return;")
            dispatch_lines.append("  }")
        dispatch_lines.append(f"  {fb_helper}({call_args});")
        dispatch_lines.append("}")
    else:
        dispatch_lines.append(
            f"/* Runtime-guarded dispatcher for {dispatch.name}: "
            "non-Presburger guards are evaluated by host CompiledDispatch */"
        )
        for br, helper_name, c_expr in branch_calls:
            kind = f"c_expr={c_expr}" if c_expr is not None else "runtime-guard"
            dispatch_lines.append(
                f"/*   branch {br.label}: {br.guard} ({kind}) -> {helper_name} */"
            )
        dispatch_lines.append(f"{fb_qual} {fn_name}({fb_sig})")
        dispatch_lines.append("{")
        for br, helper_name, c_expr in branch_calls:
            if c_expr is not None:
                dispatch_lines.append(f"  if ({c_expr}) /* {br.label} */")
                dispatch_lines.append("  {")
                dispatch_lines.append(f"    {helper_name}({call_args});")
                dispatch_lines.append("    return;")
                dispatch_lines.append("  }")
        dispatch_lines.append(f"  {fb_helper}({call_args});")
        dispatch_lines.append("}")

    sections = [
        s for s in (merged_preamble, *helper_defs, "\n".join(dispatch_lines)) if s
    ]
    return "\n\n".join(sections) + "\n"


_NATIVE_C_LIB_CACHE: dict[str, TypingAny] = {}
_NATIVE_C_LOCK = threading.Lock()


def _c_type_to_ctypes(ctype: str) -> tuple[TypingAny, bool]:
    """Map a C parameter type string to ``(ctypes_type, is_pointer)``."""
    import ctypes

    norm = " ".join(ctype.replace("__restrict__", "").replace("restrict", "").split())
    if "*" in norm:
        return ctypes.c_void_p, True
    base = norm.replace("const", "").strip()
    mapping = {
        "int8_t": ctypes.c_int8,
        "uint8_t": ctypes.c_uint8,
        "int16_t": ctypes.c_int16,
        "uint16_t": ctypes.c_uint16,
        "int32_t": ctypes.c_int32,
        "uint32_t": ctypes.c_uint32,
        "int64_t": ctypes.c_int64,
        "uint64_t": ctypes.c_uint64,
        "int": ctypes.c_int,
        "long": ctypes.c_long,
        "float": ctypes.c_float,
        "double": ctypes.c_double,
        "bool": ctypes.c_bool,
        "_Bool": ctypes.c_bool,
    }
    if base not in mapping:
        raise TypeError(f"unsupported scalar C type for NativeCDispatch: {ctype!r}")
    return mapping[base], False


def _pointee(ctype: str, param: tuple[TypingAny, str, TypingAny] | None) -> TypingAny:
    """The dtype that C code reads the array argument of type ``ctype`` in."""
    import numpy as np

    from loopty.ir.contract import array_storage

    words = [w for w in ctype.replace("*", " ").split() if "restrict" not in w]
    try:
        return np.dtype(_c_type_to_ctypes(" ".join(words))[0])
    except TypeError:
        stored = None if param is None else array_storage(*param)
        if stored is None:
            raise
        return stored


def _dispatch_schedule_build_options(dispatch: DispatchSchedule) -> tuple[str, ...]:
    """Collect unique host C ``build_options`` from all branches and fallback."""
    seen: list[str] = []
    schedules = [*(br.schedule for br in dispatch.branches), dispatch.fallback]
    for sched in schedules:
        kernel = getattr(sched, "kernel", None)
        entry = getattr(kernel, "default_entrypoint", kernel)
        opts = getattr(getattr(entry, "options", None), "build_options", None) or ()
        for flag in opts:
            s = str(flag)
            if s not in seen:
                seen.append(s)
    return tuple(seen)


def _omp_flags_for_c_source(c_source: str) -> tuple[str, ...]:
    """Return OpenMP compiler flags needed for pragmas present in ``c_source``."""
    if any(
        tok in c_source
        for tok in ("#pragma omp parallel", "#pragma omp for", "#pragma omp atomic")
    ):
        return ("-fopenmp",)
    if "#pragma omp simd" in c_source or "#pragma omp" in c_source:
        return ("-fopenmp-simd",)
    return ()


def _collect_dispatch_c_flags(
    dispatch: DispatchSchedule,
    c_source: str,
    *,
    native: bool | None = None,
    fast_math: bool | None = None,
) -> tuple[str, ...]:
    """Resolve safe C compiler flags for :class:`NativeCDispatch`."""
    from loopty.backends.fast_math import c_compiler_flags, math_policy_for

    base_policy = math_policy_for(dispatch.fallback)
    if fast_math is True:
        policy = math_policy_for(dispatch.fallback, exactness="approx")
    elif fast_math is False:
        target_ex = "exact" if base_policy.exactness == "exact" else "reassoc"
        policy = math_policy_for(dispatch.fallback, exactness=target_ex)
    else:
        policy = base_policy

    sched_opts = _dispatch_schedule_build_options(dispatch)
    want_native = ("-march=native" in sched_opts) if native is None else bool(native)

    flags: list[str] = []
    for flag in _omp_flags_for_c_source(c_source):
        if flag not in flags:
            flags.append(flag)
    if want_native:
        flags += ["-march=native", "-fno-trapping-math"]
    if "-fno-trapping-math" in sched_opts and "-fno-trapping-math" not in flags:
        flags.append("-fno-trapping-math")
    for flag in c_compiler_flags(policy):
        if flag not in flags:
            flags.append(flag)
    return tuple(flags)


class NativeCDispatch:
    """Zero-Python-branching native C dispatcher compiled from branch-hoisted C."""

    def __init__(
        self,
        dispatch: DispatchSchedule,
        *,
        native: bool | None = None,
        fast_math: bool | None = None,
    ) -> None:
        import ctypes
        import subprocess
        import tempfile
        from pathlib import Path

        from loopty.pipeline.arena import _find_c_compiler

        for br in dispatch.branches:
            if br.guard.to_c_expr() is None:
                raise ValueError(
                    f"compile_c() requires C-expressible guards, but branch "
                    f"{br.label!r} uses runtime-only guard ({br.guard}); "
                    f"use .compiled('c') instead"
                )

        self._dispatch = dispatch
        self._term = dispatch.term
        self._param_types = dict(self._term.params)
        self._param_names = tuple(name for name, _ in self._term.params)
        self._written = tuple(
            dict.fromkeys(
                stmt.assignee.array for stmt in getattr(self._term, "stmts", ())
            )
        )

        self._c_source = _emit_dispatch_code(dispatch, target="c")
        _pre, _qual, fn_name, sig, _body = _split_c_kernel_source(
            self._c_source, is_opencl=False
        )
        self._fn_name = fn_name
        self._sig_params = _parse_c_param_names(sig)

        argtypes: list[TypingAny] = []
        param_meta: list[tuple[str, TypingAny, TypingAny]] = []
        for ctype, pname in self._sig_params:
            ct, is_ptr = _c_type_to_ctypes(ctype)
            argtypes.append(ct)
            typ = self._param_types.get(pname)
            sort = getattr(typ, "dtype", None)
            param = None if sort is None else (self._term, pname, sort)
            param_meta.append((pname, ct, _pointee(ctype, param) if is_ptr else None))
        self._param_meta = tuple(param_meta)
        from loopty.backends.device_contract import CallContract
        from loopty.ir.size_conditions import assumed

        self._size_conditions = assumed(self._term, dispatch.fallback.assumptions)
        contract = CallContract(self._param_types, queue=None)
        self._contract = contract.checking_once(
            name
            for name in self._param_types
            if name not in self._written and contract.properties(name)
        )

        # Precompute fast size-parameter extraction from array arguments:
        # map each size parameter name -> (array_param_name, axis_index) when direct.
        size_extractors: dict[str, tuple[str, int]] = {}
        for pname, ptype in self._term.params:
            axes = getattr(ptype, "axes", None)
            if axes is None:
                continue
            for ax_idx, ax in enumerate(axes):
                ax_name = getattr(ax, "name", None)
                if isinstance(ax_name, str) and ax_name not in size_extractors:
                    size_extractors[ax_name] = (pname, ax_idx)
        self._size_extractors = size_extractors

        from loopty.backends.toolchain import build_flags

        cc = _find_c_compiler()
        compile_flags = (
            *build_flags(cc),
            *_collect_dispatch_c_flags(
                dispatch,
                self._c_source,
                native=native,
                fast_math=fast_math,
            ),
        )
        self._compile_flags = compile_flags
        from loopty.backends.disk_cache import (
            cache_root,
            get_native_lib,
            native_lib_key,
            put_native_lib,
        )

        cache_key = native_lib_key(
            cc=cc,
            c_source=self._c_source,
            cflags=("-O3", "-fPIC", "-shared", *compile_flags),
            libraries=("m",),
            fn_name=fn_name,
            kind="native_dispatch_so",
        )
        root = cache_root()
        mem_key = f"{root}:{cache_key}" if root is not None else None
        with _NATIVE_C_LOCK:
            lib = _NATIVE_C_LIB_CACHE.get(mem_key) if mem_key is not None else None
            if lib is None and root is not None:
                cached_so = get_native_lib(cache_key, suffix=".so")
                if cached_so is not None:
                    try:
                        lib = ctypes.CDLL(str(cached_so))
                        meta_path = cached_so.with_suffix(".meta.json")
                        if meta_path.is_file():
                            import json as _json

                            meta = _json.loads(meta_path.read_text(encoding="utf-8"))
                            if isinstance(meta.get("effective_flags"), list):
                                self._compile_flags = tuple(meta["effective_flags"])
                    except OSError:
                        try:
                            cached_so.unlink(missing_ok=True)
                        except OSError:
                            pass
                        lib = None
            if lib is None:
                with tempfile.TemporaryDirectory(
                    prefix="loopty_native_dispatch_"
                ) as build_dir:
                    bdir = Path(build_dir)
                    c_path = bdir / f"{fn_name}.c"
                    so_path = bdir / f"{fn_name}.so"
                    c_path.write_text(self._c_source, encoding="utf-8")
                    cmd = [
                        cc,
                        "-O3",
                        "-fPIC",
                        "-shared",
                        *compile_flags,
                        str(c_path),
                        "-o",
                        str(so_path),
                        "-lm",
                    ]
                    done = subprocess.run(cmd, check=False, capture_output=True)
                    if done.returncode != 0 and "-fopenmp-simd" in compile_flags:
                        # Some C toolchains lack -fopenmp-simd; retry with -fopenmp.
                        fallback_flags = tuple(
                            "-fopenmp" if f == "-fopenmp-simd" else f
                            for f in compile_flags
                        )
                        cmd = [
                            cc,
                            "-O3",
                            "-fPIC",
                            "-shared",
                            *fallback_flags,
                            str(c_path),
                            "-o",
                            str(so_path),
                            "-lm",
                        ]
                        done = subprocess.run(cmd, check=True, capture_output=True)
                        self._compile_flags = fallback_flags
                    elif done.returncode != 0:
                        done.check_returncode()
                    stored = (
                        put_native_lib(
                            cache_key,
                            so_path,
                            suffix=".so",
                            meta={
                                "fn_name": fn_name,
                                "cc": cc,
                                "effective_flags": list(self._compile_flags),
                            },
                        )
                        if root is not None
                        else None
                    )
                    if stored is not None:
                        lib = ctypes.CDLL(str(stored))
                    else:
                        lib = ctypes.CDLL(str(so_path))
            if mem_key is not None:
                _NATIVE_C_LIB_CACHE[mem_key] = lib

        fn = getattr(lib, fn_name)
        fn.argtypes = argtypes
        fn.restype = None
        self._fn = fn

    @property
    def c_source(self) -> str:
        """The compiled branch-hoisted C translation unit."""
        return self._c_source

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """Compiler optimization, ISA, and OpenMP flags used to build this dispatch."""
        return self._compile_flags

    @property
    def dispatch_schedule(self) -> DispatchSchedule:
        return self._dispatch

    def __call__(
        self, *args: TypingAny, **arguments: TypingAny
    ) -> dict[str, TypingAny]:
        import ctypes

        if args:
            merged = dict(zip(self._param_names, args, strict=False))
            merged.update(arguments)
            arguments = merged

        from loopty.ir.contract import (
            argument_array,
            resolve_sizes,
            stored_number,
        )
        from loopty.ir.size_conditions import check_size_conditions

        self._contract.check(self._param_types, arguments, {}, self._written)
        if self._size_conditions:
            sizes = resolve_sizes(self._param_types, arguments)
            check_size_conditions(self._term.name, self._size_conditions, sizes)

        # The arrays the code reads: the caller's, or a converted copy of an input
        raw_arrays: dict[str, TypingAny] = {}
        c_args: list[TypingAny] = []
        resolved_sizes: dict[str, int] | None = None

        for pname, ct, dtype in self._param_meta:
            if dtype is not None:
                np_arr = argument_array(
                    self._term.name, pname, arguments[pname], dtype,
                    written=pname in self._written,
                )
                raw_arrays[pname] = np_arr
                c_args.append(ctypes.c_void_p(int(np_arr.ctypes.data)))
            elif pname in arguments:
                value = arguments[pname]
                kind = getattr(ct, "_type_", "d")
                if kind not in "fd?":
                    value = stored_number(pname, value, ct)
                c_args.append(ct(value))
            elif pname in self._size_extractors:
                arr_name, ax_idx = self._size_extractors[pname]
                np_arr = raw_arrays.get(arr_name)
                if np_arr is None:
                    val = arguments[arr_name]
                    np_arr = val.numpy() if hasattr(val, "numpy") else val
                    raw_arrays[arr_name] = np_arr
                c_args.append(ct(int(np_arr.shape[ax_idx])))
            else:
                if resolved_sizes is None:
                    resolved_sizes = resolve_sizes(self._param_types, arguments)
                c_args.append(ct(int(resolved_sizes[pname])))

        self._fn(*c_args)
        return {name: arguments[name] for name in self._written if name in arguments}

