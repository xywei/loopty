# SPDX-License-Identifier: MIT
"""Term synthesis and Tier 2 C99 compilation, parity, and micro-benchmarking."""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from loopty.ir.arena import (
    NodeId,
    OpTag,
    TermArena,
)
from loopty.ir.lir import (
    LIRKernel,
    LIRParam,
)

from .candidates import _rebuild_node
from .models import (
    RSICostModel,
    structural_hash_arena,
)

# ---------------------------------------------------------------------------
# Term Extraction / Synthesis Helpers (Lazy islpy / loopty.ir.term)
# ---------------------------------------------------------------------------


def _extract_term_and_stmt(
    target_spec: Any,
    arena: TermArena,
    cost_model: RSICostModel,
    *,
    stmt_index: int | None = None,
    array_vars: Sequence[str] | None = None,
) -> tuple[Any, int, NodeId, str]:
    """Normalize ``@kernel`` / ``Term`` / expr into ``(term, idx, root, ctx)``."""
    term = getattr(target_spec, "term", target_spec)
    if hasattr(term, "stmts") and hasattr(term, "params"):
        stmts = term.stmts
        if not stmts:
            raise ValueError(f"Term {getattr(term, 'name', '')!r} has no statements")
        if stmt_index is not None:
            idx = stmt_index
            root_id = arena.intern_expr(stmts[idx].expr)
        else:
            best_idx = 0
            best_cost = -1.0
            best_root: NodeId = 0
            for pos, st in enumerate(stmts):
                try:
                    nid = arena.intern_expr(st.expr)
                    sc = cost_model.score(arena, nid).total_cost
                except TypeError:
                    continue
                if sc > best_cost:
                    best_cost = sc
                    best_idx = pos
                    best_root = nid
            idx = best_idx
            root_id = best_root
        ctx_tag = _term_context_signature(term, idx, arena)
        return term, idx, root_id, ctx_tag

    # Bare expression (lanky.terms / pymbolic / NodeId): wrap into a 1D Term.
    if isinstance(target_spec, int) and not isinstance(target_spec, bool):
        root_id = target_spec
    else:
        root_id = arena.intern_expr(target_spec)
    synthesized_term, rewritten_root = _synthesize_1d_term(
        arena, root_id, array_vars=array_vars
    )
    ctx_tag = _term_context_signature(synthesized_term, 0, arena)
    return synthesized_term, 0, rewritten_root, ctx_tag


def _term_context_signature(term: Any, stmt_idx: int, arena: TermArena) -> str:
    """Stable hash of everything in ``term`` outside ``stmts[stmt_idx].expr``."""
    parts: list[str] = [
        f"name={term.name}",
        f"sizes={term.sizes!r}",
        f"stmt_idx={stmt_idx}",
    ]
    for pname, ptype in term.params:
        parts.append(f"param:{pname}={ptype!r}")
    for pos, st in enumerate(term.stmts):
        parts.append(
            f"stmt[{pos}]:id={st.id}|inames={st.inames!r}|dom={st.domain}|"
            f"assignee={st.assignee!r}|guard={st.guard!r}"
        )
        if pos != stmt_idx:
            try:
                other_nid = arena.intern_expr(st.expr)
                other_hash = structural_hash_arena(arena, other_nid)
                parts.append(f"other_expr[{pos}]={other_hash}")
            except TypeError:
                parts.append(f"other_expr[{pos}]={st.expr!r}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def _synthesize_1d_term(
    arena: TermArena,
    root_id: NodeId,
    *,
    array_vars: Sequence[str] | None = None,
) -> tuple[Any, NodeId]:
    """Wrap a pure scalar expression into a 1D vectorized ``Term`` over ``0..n``."""
    import islpy as isl
    import lanky.terms as lt
    from lanky.prelude import Real

    from loopty.ir.term import Access, ArrType, Stmt, Term

    # Collect free variables & loads.
    free_vars: list[str] = []
    seen_vars: set[str] = set()
    existing_loads: set[str] = set()
    for nid in arena.topological_order(root_id):
        op = arena.op_tags[nid]
        if op is OpTag.VAR:
            name = str(arena.literals[nid])
            if name not in seen_vars:
                seen_vars.add(name)
                free_vars.append(name)
        elif op is OpTag.LOAD:
            existing_loads.add(str(arena.literals[nid]))

    # Choose which variables become 1D input arrays.
    if array_vars is not None:
        arr_set = set(array_vars)
    elif existing_loads:
        arr_set = set(existing_loads)
    else:
        # Default: vectorize 'x' if present, else the last variable in the expr.
        if "x" in seen_vars:
            arr_set = {"x"}
        elif free_vars:
            arr_set = {free_vars[0]}
        else:
            arr_set = set()

    # Rewrite chosen scalar vars -> load(v, var("i")) in arena if no loads yet.
    rewritten_root = root_id
    if not existing_loads and arr_set:
        i_var = arena.var("i")
        remap: dict[NodeId, NodeId] = {}
        for nid in arena.topological_order(root_id):
            op = arena.op_tags[nid]
            kids = tuple(remap[c] for c in arena.children[nid])
            lit = arena.literals[nid]
            if op is OpTag.VAR and str(lit) in arr_set:
                remap[nid] = arena.load(str(lit), i_var)
            elif kids == arena.children[nid]:
                remap[nid] = nid
            else:
                remap[nid] = _rebuild_node(arena, op, kids, lit)
        rewritten_root = remap[root_id]

    out_name = "y"
    while out_name in seen_vars or out_name in arr_set or out_name == "n":
        out_name += "_out"

    size_name = "n"
    while size_name in seen_vars or size_name in arr_set or size_name == out_name:
        size_name += "_sz"

    params: list[tuple[str, Any]] = []
    for v in sorted(arr_set):
        params.append((v, ArrType((lt.Var(size_name),), Real, (False,))))
    params.append((out_name, ArrType((lt.Var(size_name),), Real, (False,))))
    for v in sorted(seen_vars - arr_set - {"i"}):
        params.append((v, Real))

    expr_lanky = arena.to_expr(rewritten_root, dialect="lanky")
    stmt = Stmt(
        id="S0",
        inames=("i",),
        domain=isl.Set(f"[{size_name}] -> {{ [i] : 0 <= i < {size_name} }}"),
        assignee=Access(out_name, (lt.Var("i"),)),
        expr=expr_lanky,
        kind="assign",
        guard=None,
        where="rsi_loop",
        order=(0, 0),
    )
    term = Term(
        name="rsi_expr_kernel",
        params=tuple(params),
        sizes=(size_name,),
        stmts=(stmt,),
        post=None,
    )
    return term, rewritten_root


def _replace_term_stmt_expr(term: Any, stmt_idx: int, new_expr: Any) -> Any:
    """Return a copy of ``term`` with ``stmts[stmt_idx].expr`` replaced."""
    old_stmts = list(term.stmts)
    old_stmts[stmt_idx] = dataclasses.replace(old_stmts[stmt_idx], expr=new_expr)
    return dataclasses.replace(term, stmts=tuple(old_stmts))


# ---------------------------------------------------------------------------
# Tier 2 Compilation, Execution, Parity & Micro-Benchmarking Helpers
# ---------------------------------------------------------------------------

_SCALAR_CTYPES: dict[str, Any] = {
    "f64": ctypes.c_double,
    "f32": ctypes.c_float,
    "i64": ctypes.c_int64,
    "i32": ctypes.c_int32,
    "u64": ctypes.c_uint64,
    "u32": ctypes.c_uint32,
    "bool": ctypes.c_bool,
}

_SCALAR_NUMPY_DTYPES: dict[str, str] = {
    "f64": "float64",
    "f32": "float32",
    "i64": "int64",
    "i32": "int32",
    "u64": "uint64",
    "u32": "uint32",
    "bool": "bool",
}


def _find_c_compiler(preferred: str | None = None) -> str | None:
    if preferred:
        found = shutil.which(preferred)
        if found is not None:
            return found
    env_cc = os.environ.get("CC", "").strip()
    if env_cc:
        found = shutil.which(env_cc)
        if found is not None:
            return found
    for cand in ("cc", "gcc", "clang"):
        found = shutil.which(cand)
        if found is not None:
            return found
    return None


def _merge_c99_units(sources: Sequence[str]) -> str:
    """Combine standalone ``emit_c()`` outputs into one C99 translation unit."""
    includes: list[str] = []
    seen_includes: set[str] = set()
    helpers: list[str] = []
    seen_helpers: set[str] = set()
    bodies: list[str] = []

    for src in sources:
        lines = src.splitlines()
        idx = 0
        n = len(lines)
        while idx < n:
            line = lines[idx]
            if line.startswith("#include "):
                if line not in seen_includes:
                    seen_includes.add(line)
                    includes.append(line)
                idx += 1
                continue
            if line.startswith("static inline "):
                block = [line]
                idx += 1
                while idx < n:
                    block.append(lines[idx])
                    if lines[idx] == "}":
                        idx += 1
                        break
                    idx += 1
                if line not in seen_helpers:
                    seen_helpers.add(line)
                    helpers.append("\n".join(block))
                continue
            if line.startswith("/* Generated by loopty.ir.lir.emit_c"):
                idx += 1
                continue
            if not line.strip():
                idx += 1
                continue
            # Remainder of this source is the kernel function definition.
            bodies.append("\n".join(lines[idx:]))
            break

    sections: list[str] = [
        "/* Batched C99 unit emitted via loopty.ir.lir.emit_c (zero-loopy) */",
        *includes,
        "",
    ]
    for helper in helpers:
        sections.append(helper)
        sections.append("")
    for body in bodies:
        sections.append(body)
        sections.append("")
    return "\n".join(sections)


def _compile_c99_shared(
    c_source: str,
    build_dir: Path,
    stem: str,
    cc: str,
) -> ctypes.CDLL:
    src_path = build_dir / f"{stem}.c"
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = build_dir / f"lib{stem}{suffix}"
    if not lib_path.exists():
        src_path.write_text(c_source, encoding="utf-8")
        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(lib_path),
            "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"C99 compilation failed ({res.returncode}):\n{res.stderr}\n"
                f"SOURCE:\n{c_source}"
            )
    return ctypes.CDLL(str(lib_path))


def _resolve_static_shape(
    param: LIRParam,
    scalar_env: Mapping[str, int],
    default_size: int,
) -> tuple[int, ...]:
    from loopty.ir.lir import LIRBinary, LIRConst, LIRVar

    def eval_dim(expr: Any) -> int:
        if isinstance(expr, LIRConst):
            return int(expr.value)
        if isinstance(expr, LIRVar):
            return int(scalar_env.get(expr.name, default_size))
        if isinstance(expr, LIRBinary):
            lv = eval_dim(expr.left)
            rv = eval_dim(expr.right)
            if expr.op == "+":
                return lv + rv
            if expr.op == "-":
                return lv - rv
            if expr.op == "*":
                return lv * rv
        return default_size

    return tuple(max(eval_dim(d), 1) for d in param.shape)


def _prepare_tier2_call_args(
    kernel: LIRKernel,
    user_inputs: Mapping[str, Any] | None,
    *,
    sample_size: int,
    seed: int,
) -> tuple[list[Any], dict[str, Any], list[Any]]:
    """Build ctypes ``argtypes``, concrete buffer/scalar dict, and output names."""
    import numpy as np

    rng = np.random.default_rng(seed)
    inputs = dict(user_inputs) if user_inputs else {}

    # Pass 1: infer scalar integer sizes from any user-provided arrays.
    inferred_sizes: dict[str, int] = {}
    for p in kernel.params:
        if p.is_buffer and p.name in inputs:
            arr = np.asarray(inputs[p.name])
            for ax_expr, dim_len in zip(p.shape, arr.shape, strict=False):
                if hasattr(ax_expr, "name"):
                    inferred_sizes.setdefault(ax_expr.name, int(dim_len))

    # Populate scalar values first so output buffer shapes can reference them.
    scalar_vals: dict[str, Any] = {}
    int_env: dict[str, int] = dict(inferred_sizes)
    for p in kernel.params:
        if p.is_buffer:
            continue
        if p.name in inputs:
            val = inputs[p.name]
        elif p.dtype.is_int:
            val = int_env.get(p.name, sample_size)
        elif p.dtype.is_float:
            val = float(rng.uniform(-1.5, 1.5))
        else:
            val = True
        scalar_vals[p.name] = val
        if p.dtype.is_int and not isinstance(val, bool):
            int_env[p.name] = int(val)

    # Build buffers and ctypes argtypes.
    argtypes: list[Any] = []
    values: dict[str, Any] = {}
    output_names: list[str] = []

    for p in kernel.params:
        ctype = _SCALAR_CTYPES[p.dtype.scalar]
        if p.is_buffer:
            argtypes.append(ctypes.POINTER(ctype))
            np_dtype = np.dtype(_SCALAR_NUMPY_DTYPES[p.dtype.scalar])
            if p.name in inputs:
                arr = np.ascontiguousarray(inputs[p.name], dtype=np_dtype)
                if not p.readonly:
                    arr = arr.copy()
            else:
                shape = _resolve_static_shape(p, int_env, sample_size)
                if p.readonly:
                    if p.dtype.is_float:
                        arr = rng.uniform(-1.5, 1.5, size=shape).astype(np_dtype)
                    elif p.dtype.is_int:
                        arr = rng.integers(0, 8, size=shape).astype(np_dtype)
                    else:
                        arr = rng.integers(0, 2, size=shape).astype(np_dtype)
                    arr = np.ascontiguousarray(arr)
                else:
                    arr = np.zeros(shape, dtype=np_dtype)
            values[p.name] = arr
            if not p.readonly:
                output_names.append(p.name)
        else:
            argtypes.append(ctype)
            val = scalar_vals[p.name]
            values[p.name] = ctype(val)

    return argtypes, values, output_names


def _invoke_c_kernel(
    fn: Any,
    kernel: LIRKernel,
    argtypes: Sequence[Any],
    base_values: Mapping[str, Any],
    output_names: Sequence[str],
) -> dict[str, Any]:
    """Execute ``fn`` on fresh copies of output buffers and return output arrays."""
    fn.argtypes = list(argtypes)
    fn.restype = None

    call_args: list[Any] = []
    outputs: dict[str, Any] = {}
    out_set = set(output_names)

    for p in kernel.params:
        val = base_values[p.name]
        if p.is_buffer:
            ctype = _SCALAR_CTYPES[p.dtype.scalar]
            arr = val.copy() if p.name in out_set else val
            if p.name in out_set:
                arr.fill(0)
                outputs[p.name] = arr
            call_args.append(arr.ctypes.data_as(ctypes.POINTER(ctype)))
        else:
            call_args.append(val)

    fn(*call_args)
    return outputs


def _benchmark_c_kernel(
    fn: Any,
    kernel: LIRKernel,
    argtypes: Sequence[Any],
    base_values: Mapping[str, Any],
    output_names: Sequence[str],
    *,
    warmup: int,
    repeats: int,
) -> float:
    """Measure median execution latency in microseconds."""
    fn.argtypes = list(argtypes)
    fn.restype = None

    out_set = set(output_names)
    buffers: list[Any] = []
    call_args: list[Any] = []
    for p in kernel.params:
        val = base_values[p.name]
        if p.is_buffer:
            ctype = _SCALAR_CTYPES[p.dtype.scalar]
            arr = val.copy() if p.name in out_set else val
            buffers.append(arr)
            call_args.append(arr.ctypes.data_as(ctypes.POINTER(ctype)))
        else:
            call_args.append(val)

    for _ in range(max(warmup, 1)):
        fn(*call_args)

    # Calibrate batch size so each timing sample spans >= 200 us.
    t0 = time.perf_counter_ns()
    fn(*call_args)
    single_ns = max(time.perf_counter_ns() - t0, 1)
    batch = max(1, min(4000, int(200_000 // single_ns)))

    samples_us: list[float] = []
    for _ in range(max(repeats, 3)):
        ts = time.perf_counter_ns()
        for _ in range(batch):
            fn(*call_args)
        elapsed_ns = time.perf_counter_ns() - ts
        samples_us.append((elapsed_ns / batch) / 1_000.0)

    # Keep buffers alive through the benchmark.
    _ = buffers
    return float(statistics.median(samples_us))
