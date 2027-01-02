"""Freestanding Wasm C99 post-processing, caching, and bundle emission."""

from __future__ import annotations

import re
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from loopty.backends.wasm.js import (
    _NODE_RUNNER_SCRIPT as _NODE_RUNNER_SCRIPT,
)
from loopty.backends.wasm.js import (
    _generate_mjs as _generate_mjs,
)
from loopty.backends.wasm.js import (
    _generate_worker_js as _generate_worker_js,
)
from loopty.backends.wasm.js import (
    _js_array_ctor as _js_array_ctor,
)
from loopty.backends.wasm.js import (
    _run_js_runner_script as _run_js_runner_script,
)
from loopty.backends.wasm.js import (
    _run_with_js_runtime as _run_with_js_runtime,
)
from loopty.backends.wasm.math import (
    _FAST_MATH_DELEGATED as _FAST_MATH_DELEGATED,
)
from loopty.backends.wasm.math import (
    _MATH_DEPS as _MATH_DEPS,
)
from loopty.backends.wasm.math import (
    _MATH_IMPLS as _MATH_IMPLS,
)
from loopty.backends.wasm.math import (
    _build_math_preamble as _build_math_preamble,
)
from loopty.backends.wasm.math import (
    _needed_math_symbols as _needed_math_symbols,
)
from loopty.backends.wasm.recognize import (
    WasmLoweringMatch as WasmLoweringMatch,
)
from loopty.backends.wasm.recognize import (
    recognize_wasm_lowering as recognize_wasm_lowering,
)
from loopty.backends.wasm.w7a8 import (
    _detect_template_kind as _detect_template_kind,
)
from loopty.backends.wasm.w7a8 import (
    _expr_contains_tanh as _expr_contains_tanh,
)
from loopty.backends.wasm.w7a8 import (
    _lower_simd128_dot_idioms as _lower_simd128_dot_idioms,
)

from .types import WasmKernelSig, WasmParam

_STRIPPED_HEADERS = frozenset(
    {
        "stdlib.h",
        "stdio.h",
        "math.h",
        "omp.h",
        "stdint.h",
        "stdbool.h",
        "stddef.h",
        "float.h",
        "limits.h",
    }
)
_INCLUDE_RE = re.compile(r"^#\s*include\s*<([^>]+)>")
_OMP_SIMD_RE = re.compile(r"^#\s*pragma\s+omp\s+simd\b")
_OMP_ANY_RE = re.compile(r"^#\s*pragma\s+omp\b")
_VOID_FN_RE = re.compile(r"(?m)^void\s+([A-Za-z_]\w*)\s*\(")



def _strip_headers_and_pragmas(
    c_source: str, *, simd128: bool = True, preserve_openmp: bool = False
) -> str:
    lines: list[str] = []
    for line in c_source.splitlines():
        stripped = line.strip()
        if (inc := _INCLUDE_RE.match(stripped)) and inc.group(1) in _STRIPPED_HEADERS:
            continue
        if stripped.startswith("#pragma GCC"):
            continue
        if not preserve_openmp:
            if _OMP_SIMD_RE.match(stripped):
                if simd128:
                    indent = line[: len(line) - len(line.lstrip())]
                    lines.append(f"{indent}#pragma clang loop vectorize(enable)")
                continue
            if _OMP_ANY_RE.match(stripped):
                continue
        lines.append(line)
    return "\n".join(lines).strip()


def _annotate_entrypoint(
    c_body: str, fn_name: str, export_name: str, *, noinline: bool = False
) -> str:
    """Attach ``__attribute__((export_name(...)))`` and ensure ``__restrict__``."""
    match = re.search(rf"(?m)^(void\s+{re.escape(fn_name)}\s*\(([^)]*)\))", c_body)
    if match is None:
        return c_body
    new_params = [
        p.replace("*", "*__restrict__ ", 1) if ("*" in p and "restrict" not in p) else p
        for part in match.group(2).split(",")
        if (p := part.strip()) is not None
    ]
    c_fn_name = export_name if export_name != fn_name else fn_name
    attr = (
        f'noinline, export_name("{export_name}")'
        if noinline
        else f'export_name("{export_name}")'
    )
    hdr = f"__attribute__(({attr}))\nvoid {c_fn_name}({', '.join(new_params)})"
    return f"{c_body[: match.start()]}{hdr}{c_body[match.end() :]}"


def _split_helpers_and_body(
    c_body: str, fn_name: str
) -> tuple[list[tuple[str, str]], str]:
    """Separate Loopy's ``static inline`` helpers from the main kernel function."""
    match = re.search(
        rf"(?m)^(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+{re.escape(fn_name)}\s*\(",
        c_body,
    )
    if match is None:
        return [], c_body
    prefix, main = c_body[: match.start()].strip(), c_body[match.start() :].strip()
    if not prefix:
        return [], main
    blocks: list[tuple[str, str]] = []
    buf: list[str] = []
    depth = 0
    for line in prefix.splitlines():
        buf.append(line)
        depth += line.count("{") - line.count("}")
        stripped = line.strip()
        if (
            depth <= 0
            and stripped
            and not stripped.endswith("\\")
            and (stripped.endswith(("}", ";", ")")) or stripped.startswith("#"))
        ):
            if text := "\n".join(buf).strip():
                blocks.append((text.splitlines()[0].strip(), text))
            buf, depth = [], 0
    if buf and (text := "\n".join(buf).strip()):
        blocks.append((text.splitlines()[0].strip(), text))
    return blocks, main


def postprocess_wasm_c(
    c_source: str,
    *,
    kernel: Any = None,
    lowering: Any = None,
    term: Any = None,
    export_name: str | None = None,
    simd128: bool = True,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
    fast_math: bool = False,
) -> str:
    """Transform Loopy-generated C99 into standalone freestanding Wasm32 C99."""
    if relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")
    fn_name: str | None = (
        kernel.default_entrypoint.name
        if kernel is not None
        else (lowering.name if lowering is not None else None)
    )
    if fn_name is None:
        m = _VOID_FN_RE.search(c_source)
        fn_name = m.group(1) if m else "kernel"
    exp_name = export_name or fn_name
    eff_term = term if term is not None else getattr(lowering, "term", None)
    body = _annotate_entrypoint(
        _strip_headers_and_pragmas(c_source, simd128=simd128), fn_name, exp_name
    )
    body = _lower_simd128_dot_idioms(
        body, simd128=simd128, fast_math=fast_math, term=eff_term, export_name=exp_name
    )
    preamble = _build_math_preamble(
        body, relaxed_simd=relaxed_simd, relaxed_dot_mode=relaxed_dot_mode
    )
    return f"{preamble}\n\n{body}\n"


# ---------------------------------------------------------------------------
# Shared stage-lowering & C-generation cache
# ---------------------------------------------------------------------------

_MAX_STAGE_CACHE = 256
_TERM_STAGE_CACHE: dict[tuple[int, str], tuple[Any, Any, Any]] = {}
_SCHED_STAGE_CACHE: weakref.WeakKeyDictionary[Any, dict[str, tuple[Any, Any, Any]]] = (
    weakref.WeakKeyDictionary()
)
_RAW_C_CACHE: dict[int, tuple[Any, str]] = {}
_WASM_ITEM_CACHE: dict[
    tuple[int, str, bool, bool, bool], tuple[Any, list[tuple[str, str]], str]
] = {}


def _is_identity_schedule(sched: Any) -> bool:
    """Return True iff ``sched`` has no schedule transforms over its traced term."""
    return (
        getattr(sched, "_term", None) is getattr(sched, "_traced", object())
        and not getattr(sched, "_steps", ())
        and not getattr(sched, "_history", ())
        and not getattr(sched, "_tags", None)
        and not getattr(sched, "_precomputes", None)
        and not getattr(sched, "_rewrites", None)
        and not getattr(sched, "_substituted", None)
        and not getattr(sched, "_tabulates", None)
        and not getattr(sched, "_layouts", None)
        and not getattr(sched, "_strides", None)
        and not getattr(sched, "_assumptions", None)
        and not getattr(sched, "_windows", None)
        and not getattr(sched, "_reassoc", None)
        and not getattr(sched, "_atomic", None)
        and not getattr(sched, "_implementations", None)
        and not getattr(sched, "_scoped_memory", None)
        and not getattr(sched, "_data_dependent", None)
        and not getattr(sched, "_records", None)
    )


def _unwrap_sched_or_kernel(obj: Any) -> Any:
    from loopty.schedule import Schedule

    if not isinstance(obj, Schedule) and hasattr(obj, "schedule"):
        return obj.schedule
    if (
        not isinstance(obj, Schedule)
        and hasattr(obj, "kernel")
        and not hasattr(obj, "term")
    ):
        return obj.kernel
    return obj


def _resolve_stage_for_target(obj: Any, target: str) -> tuple[Any, Any, Any]:
    """Resolve and cache ``(term, lp_kernel, lowering)`` for ``obj`` on ``target``."""
    from loopty.backends.executor import _off_the_stack, _resolve
    from loopty.schedule import Schedule
    from loopty.verify.decided import check_basis
    from loopty.verify.tolerance_claim import check_claim

    obj = _unwrap_sched_or_kernel(obj)
    is_sched = isinstance(obj, Schedule)
    identity_term: Any = None
    if is_sched:
        if _is_identity_schedule(obj):
            identity_term = obj._traced
        else:
            by_tgt = _SCHED_STAGE_CACHE.get(obj)
            if by_tgt is not None and target in by_tgt:
                check_basis(obj, checked_by_calls=False)
                return by_tgt[target]
    elif hasattr(obj, "term"):
        identity_term = obj.term

    if identity_term is not None:
        tkey = (id(identity_term), target)
        cached = _TERM_STAGE_CACHE.get(tkey)
        if cached is not None and cached[0] is identity_term:
            check_claim(obj, target)  # the term alone does not know the claim
            check_basis(identity_term, checked_by_calls=False)
            return cached

    if is_sched:
        sched = obj if obj.target == target else obj.retarget(target)
        term, lp_kernel, lowering, _t = _resolve(sched, target, running=False)
    else:
        term, lp_kernel, lowering, _t = _resolve(obj, target, running=False)
    lp_kernel, _heap = _off_the_stack(lp_kernel, term)
    res = (term, lp_kernel, lowering)

    if identity_term is not None and term is identity_term:
        if len(_TERM_STAGE_CACHE) >= _MAX_STAGE_CACHE:
            _TERM_STAGE_CACHE.clear()
        _TERM_STAGE_CACHE[(id(identity_term), target)] = res
    elif is_sched:
        _SCHED_STAGE_CACHE.setdefault(obj, {})[target] = res
    return res


def _cached_loopy_device_code(lp_kernel: Any, lowering: Any) -> str:
    """Return cached Loopy C device code for an immutable ``lp_kernel``."""
    key = id(lp_kernel)
    cached = _RAW_C_CACHE.get(key)
    if cached is not None and cached[0] is lp_kernel:
        return cached[1]
    import loopy as lp

    from loopty.verify.refusal import naming_the_fix

    with naming_the_fix(lowering):
        raw_c = lp.generate_code_v2(lp_kernel).device_code()
    if len(_RAW_C_CACHE) >= _MAX_STAGE_CACHE:
        _RAW_C_CACHE.clear()
    _RAW_C_CACHE[key] = (lp_kernel, raw_c)
    return raw_c


def _resolve_for_wasm(obj: Any) -> tuple[Any, Any, Any]:
    """Resolve a Loopty ``Kernel``, ``Schedule``, or quantized/fused wrapper."""
    return _resolve_stage_for_target(obj, "wasm")


def _extract_signature(
    lp_kernel: Any, term: Any, lowering: Any, export_name: str
) -> WasmKernelSig:
    """Build exact ABI metadata from a lowered Loopy kernel."""
    import loopy as lp

    entry = lp_kernel.default_entrypoint
    outputs = tuple(lowering.outputs)
    output_set, temp_set = set(outputs), set(lowering.temporaries)
    array_arg_set, value_arg_set = set(lowering.array_args), set(lowering.value_args)
    param_names = {name for name, _ in term.params}
    params: list[WasmParam] = []
    size_params: list[str] = []
    for arg in entry.args:
        is_ptr = isinstance(arg, lp.ArrayArg)
        params.append(
            WasmParam(
                name=arg.name,
                dtype=np.dtype(arg.dtype.numpy_dtype),
                is_pointer=is_ptr,
                is_output=arg.name in output_set,
                is_temporary=arg.name in temp_set,
                alignment=16,
                shape_exprs=tuple(arg.shape) if (is_ptr and arg.shape) else (),
            )
        )
        if not is_ptr and arg.name not in param_names:
            size_params.append(arg.name)
    return WasmKernelSig(
        name=export_name,
        params=tuple(params),
        outputs=outputs,
        array_args=tuple(
            p.name for p in params if p.is_pointer and p.name in array_arg_set
        ),
        value_args=tuple(
            p.name for p in params if not p.is_pointer and p.name in value_arg_set
        ),
        temporary_args=tuple(p.name for p in params if p.is_temporary),
        size_params=tuple(size_params),
    )


def _generate_bundle_c(
    items: Sequence[tuple[str, Any]],
    *,
    simd128: bool = True,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
    fast_math: bool | None = False,
    entry_glue: str | None = None,
) -> tuple[
    str,
    dict[str, WasmKernelSig],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, str],
]:
    """Generate one freestanding Wasm C99 translation unit for one or more kernels."""
    from loopty.verify.isl_reading import declining

    if relaxed_simd and not simd128:
        raise ValueError("relaxed_simd=True requires simd128=True")

    exports: dict[str, WasmKernelSig] = {}
    terms: dict[str, Any] = {}
    lowerings: dict[str, Any] = {}
    kernels: dict[str, Any] = {}
    seen_helpers: dict[str, str] = {}
    resolved_items: list[tuple[str, Any, Any, Any, Any]] = []
    specialized_lowerings: dict[str, str] = {}

    with declining():
        for export_name, obj in items:
            if export_name in exports:
                raise ValueError(f"duplicate Wasm export name {export_name!r}")
            term, lp_kernel, lowering = _resolve_for_wasm(obj)
            exports[export_name] = _extract_signature(
                lp_kernel, term, lowering, export_name
            )
            terms[export_name] = term
            lowerings[export_name] = lowering
            kernels[export_name] = lp_kernel
            unwrapped = _unwrap_sched_or_kernel(obj)
            sched_obj = unwrapped if hasattr(unwrapped, "_layouts") else None
            resolved_items.append((export_name, term, lp_kernel, lowering, sched_obj))

        use_fast_math, _ = _fast_math_for(items, terms, fast_math)
        noinline = bool(entry_glue)
        kernel_bodies: list[str] = []
        for export_name, term, lp_kernel, lowering, sched_obj in resolved_items:
            ikey = (id(lp_kernel), export_name, simd128, use_fast_math, noinline)
            cached = _WASM_ITEM_CACHE.get(ikey)
            if cached is not None and cached[0] is lp_kernel:
                helpers, lowered_body = cached[1], cached[2]
                if simd128:
                    match = recognize_wasm_lowering(
                        sched_obj if sched_obj is not None else term,
                        simd128=simd128,
                        fast_math=use_fast_math,
                    )
                    if match is not None:
                        specialized_lowerings[export_name] = match.kind
                    elif "loopty_wasm_" in lowered_body:
                        specialized_lowerings[export_name] = _detect_template_kind(
                            lowered_body
                        )
            else:
                fn_name = lp_kernel.default_entrypoint.name
                raw_c = _cached_loopy_device_code(lp_kernel, lowering)
                cleaned = _strip_headers_and_pragmas(raw_c, simd128=simd128)
                helpers, main_fn = _split_helpers_and_body(cleaned, fn_name)
                annotated = _annotate_entrypoint(
                    main_fn, fn_name, export_name, noinline=noinline
                )
                lowered_body = _lower_simd128_dot_idioms(
                    annotated,
                    simd128=simd128,
                    fast_math=use_fast_math,
                    term=term,
                    export_name=export_name,
                    schedule=sched_obj,
                )
                if simd128 and lowered_body != annotated:
                    match = recognize_wasm_lowering(
                        sched_obj if sched_obj is not None else term,
                        simd128=simd128,
                        fast_math=use_fast_math,
                    )
                    specialized_lowerings[export_name] = (
                        match.kind
                        if match is not None
                        else _detect_template_kind(lowered_body)
                    )
                if len(_WASM_ITEM_CACHE) >= _MAX_STAGE_CACHE:
                    _WASM_ITEM_CACHE.clear()
                _WASM_ITEM_CACHE[ikey] = (lp_kernel, helpers, lowered_body)
            for sig_key, block in helpers:
                seen_helpers.setdefault(sig_key, block)
            kernel_bodies.append(lowered_body)

    combined_body = "\n\n".join([*seen_helpers.values(), *kernel_bodies])
    if entry_glue and (glue_clean := entry_glue.strip()):
        combined_body = (
            f"{combined_body}\n\n"
            f"/* Caller-supplied in-Wasm pipeline entrypoints */\n{glue_clean}"
        )
    preamble = _build_math_preamble(
        combined_body, relaxed_simd=relaxed_simd, relaxed_dot_mode=relaxed_dot_mode
    )
    return (
        f"{preamble}\n\n{combined_body}\n",
        exports,
        terms,
        lowerings,
        kernels,
        specialized_lowerings,
    )


def _normalize_bundle(obj: Any, *, name: str | None = None) -> list[tuple[str, Any]]:
    """Normalize a kernel, schedule, sequence, or mapping into ``(name, obj)`` pairs."""
    if isinstance(obj, Mapping):
        return [(str(k), v) for k, v in obj.items()]
    if isinstance(obj, Sequence) and not isinstance(obj, str | bytes):
        return [(_default_export_name(item), item) for item in obj]
    return [(name or _default_export_name(obj), obj)]


def _default_export_name(obj: Any) -> str:
    obj = _unwrap_sched_or_kernel(obj)
    if hasattr(obj, "term"):
        return str(obj.term.name)
    if hasattr(obj, "__name__"):
        return str(obj.__name__)
    return "kernel"


def emit_wasm_c(
    sched_or_list: Any,
    *,
    simd128: bool = True,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
    fast_math: bool = False,
    entry_glue: str | None = None,
    name: str | None = None,
) -> str:
    """Emit standalone freestanding Wasm32 C99 source (no Wasm compiler required)."""
    c_source, *_ = _generate_bundle_c(
        _normalize_bundle(sched_or_list, name=name),
        simd128=simd128,
        relaxed_simd=relaxed_simd,
        relaxed_dot_mode=relaxed_dot_mode,
        fast_math=fast_math,
        entry_glue=entry_glue,
    )
    return c_source



def _fast_math_for(
    items: Sequence[tuple[str, Any]], terms: Mapping[str, Any], asked: bool | None
) -> tuple[bool, str]:
    """Whether a module of ``items`` gets ``-ffast-math``, and why not.

    Without a choice of the caller it does where every output permits rounding that is
    not exact. A kernel that corrects how operations round never gets it.
    """
    from loopty.backends.fast_math import _off_because, refuse_fast_math, rounding_step
    from loopty.backends.lower import allows_contraction

    if asked is not None:
        if asked:
            for name, obj in items:
                refuse_fast_math(obj, name)
        return bool(asked), ""
    if not terms or not all(allows_contraction(t) for t in terms.values()):
        return False, ""
    for name, obj in items:
        if step := rounding_step(obj):
            return False, f"Fast math is off: {_off_because(step, name)}."
    return True, ""


