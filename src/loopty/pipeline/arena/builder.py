"""Host C / Wasm pipeline compilation and ``pipeline_from_program`` builder."""

from __future__ import annotations

import functools
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .codegen import (
    CompiledPipeline,
    _emit_pipeline_c_bundle,
)
from .transforms import Pipeline
from .types import (
    BufferSpec,
    Stage,
    _numpy_dtype_to_ctypes,
    _resolve_numpy_dtype,
)
from .views import _stage_rw_params


def _find_c_compiler() -> str:
    import shutil

    for candidate in (os.environ.get("CC", ""), "cc", "gcc", "clang"):
        if candidate and shutil.which(candidate):
            return candidate
    raise RuntimeError(
        "no C compiler (CC/cc/gcc/clang) found to compile native pipeline"
    )


def _host_c_math_flags(
    *, fast_math: bool = False, math_policy: Any = None
) -> tuple[str, ...]:
    from loopty.backends.fast_math import MathPolicy, c_compiler_flags, math_policy_for

    if math_policy is not None:
        if not isinstance(math_policy, MathPolicy):
            raise TypeError(
                "math_policy must be a MathPolicy or None, "
                f"got {type(math_policy).__name__}"
            )
        policy = math_policy_for(math_policy, target="c")
    else:
        policy = math_policy_for("approx" if fast_math else "exact", target="c")
    return c_compiler_flags(policy)


def _pipeline_host_c_flags(
    pipeline: Pipeline,
    c_source: str,
    *,
    native: bool | None = None,
    fast_math: bool = False,
    math_policy: Any = None,
) -> tuple[str, ...]:
    """Resolve OpenMP, host-ISA, and math flags for host C pipeline compilation."""
    math_flags = _host_c_math_flags(fast_math=fast_math, math_policy=math_policy)
    stage_opts: list[str] = []

    def _walk_stages(stages: Sequence[Any]) -> None:
        for st in stages:
            if hasattr(st, "body") and isinstance(st.body, Sequence):
                _walk_stages(st.body)
            sched = getattr(st, "schedule", None)
            kernel = getattr(sched, "kernel", None)
            entry = getattr(kernel, "default_entrypoint", kernel)
            opts = getattr(getattr(entry, "options", None), "build_options", None) or ()
            for flag in opts:
                s = str(flag)
                if s not in stage_opts:
                    stage_opts.append(s)

    _walk_stages(getattr(pipeline, "stages", ()))
    want_native = ("-march=native" in stage_opts) if native is None else bool(native)

    flags: list[str] = []
    if any(
        tok in c_source
        for tok in ("#pragma omp parallel", "#pragma omp for", "#pragma omp atomic")
    ):
        flags.append("-fopenmp")
    elif "#pragma omp simd" in c_source or "#pragma omp" in c_source:
        flags.append("-fopenmp-simd")
    if want_native:
        flags += ["-march=native", "-fno-trapping-math"]
    if "-fno-trapping-math" in stage_opts and "-fno-trapping-math" not in flags:
        flags.append("-fno-trapping-math")
    for flag in math_flags:
        if flag not in flags:
            flags.append(flag)
    return tuple(flags)


def compile_pipeline(
    pipeline: Pipeline,
    *,
    target: str = "c",
    sizes: Mapping[str, int] | None = None,
    alignment: int | None = None,
    opt_level: int = 3,
    simd128: bool = True,
    relaxed_simd: bool = False,
    fast_math: bool = False,
    math_policy: Any = None,
    native: bool | None = None,
) -> CompiledPipeline:
    """Compile a :class:`Pipeline` into a single-entrypoint C or Wasm binary.

    ``sizes`` and ``size_hints`` plan the memory ahead of the first call. They do not
    limit the calls: the arrays decide what is computed.
    """
    options = {
        "target": target, "alignment": alignment, "opt_level": opt_level,
        "simd128": simd128, "relaxed_simd": relaxed_simd, "fast_math": fast_math,
        "math_policy": math_policy, "native": native,
    }
    built = _build_pipeline(pipeline, sizes=sizes, **options)
    if built.static_arena_plan is not None:
        built._unplanned = functools.partial(
            _build_pipeline, pipeline, sizes=None, planned=False, **options
        )
    from loopty.backends.verdict.gather import remember

    compiler = _find_c_compiler() if target == "c" else ""
    return remember(built, pipeline, compiler=compiler)


def _build_pipeline(
    pipeline: Pipeline,
    *,
    target: str,
    sizes: Mapping[str, int] | None,
    alignment: int | None,
    opt_level: int,
    simd128: bool,
    relaxed_simd: bool,
    fast_math: bool,
    math_policy: Any,
    native: bool | None,
    planned: bool = True,
) -> CompiledPipeline:
    """:func:`compile_pipeline`, with the places of the buffers fixed or computed."""
    import ctypes
    import tempfile

    from loopty.backends.fast_math import refuse_fast_math

    fast = _host_c_math_flags(fast_math=fast_math, math_policy=math_policy)
    for flat in pipeline._flat_stages:
        refuse_fast_math(flat.stage.schedule, flat.term.name, fast)

    c_source, sig_params, static_plan = _emit_pipeline_c_bundle(
        pipeline, target=target, sizes=sizes, alignment=alignment,
        simd128=simd128, relaxed_simd=relaxed_simd, planned=planned,
    )

    if target == "wasm":
        from loopty.backends.wasm import (
            WasmKernelSig,
            WasmModule,
            WasmParam,
            _compile_c_to_wasm,
            inspect_wasm_binary,
        )

        if math_policy is not None:
            from loopty.backends.fast_math import MathPolicy

            if not isinstance(math_policy, MathPolicy):
                raise TypeError(
                    "math_policy must be a MathPolicy or None, "
                    f"got {type(math_policy).__name__}"
                )
            wasm_fast_math = math_policy.fast_transcendentals
        else:
            wasm_fast_math = fast_math

        wasm_bytes, tc_kind = _compile_c_to_wasm(
            c_source, simd128=simd128, relaxed_simd=relaxed_simd,
            opt_level=opt_level, fast_math=wasm_fast_math,
        )
        info = inspect_wasm_binary(wasm_bytes)
        wparams = tuple(
            WasmParam(
                name=p, dtype=dt, is_pointer=is_ptr, is_output=(role == "output"),
                is_temporary=False, alignment=pipeline.alignment,
            )
            for p, role, is_ptr, dt in sig_params
        )
        wsig = WasmKernelSig(
            name=pipeline.name, params=wparams,
            outputs=tuple(p for p, r, _, _ in sig_params if r == "output"),
            array_args=tuple(p for p, _, ptr, _ in sig_params if ptr),
            value_args=tuple(
                p for p, r, ptr, _ in sig_params if not ptr and r == "input"
            ),
            temporary_args=(),
            size_params=tuple(
                p for p, r, _, _ in sig_params if r in ("size", "loop_count")
            ),
        )
        wmod = WasmModule(
            wasm_bytes=wasm_bytes, c_source=c_source, exports={pipeline.name: wsig},
            simd128=simd128, simd_opcode_count=info["simd_opcode_count"],
            simd_opcode_breakdown=info["simd_opcode_breakdown"],
            toolchain=tc_kind, opt_level=opt_level,
            fast_math=wasm_fast_math, relaxed_simd=relaxed_simd,
        )
        return CompiledPipeline(
            pipeline=pipeline, target="wasm", c_source=c_source,
            sig_params=tuple(sig_params), static_arena_plan=static_plan,
            _wasm_module=wmod,
        )

    from loopty.backends.toolchain import build_flags

    cc = _find_c_compiler()
    extra_flags = (
        *build_flags(cc),
        *_pipeline_host_c_flags(
            pipeline,
            c_source,
            native=native,
            fast_math=fast_math,
            math_policy=math_policy,
        ),
    )
    from loopty.backends.disk_cache import (
        cache_root,
        get_native_lib,
        native_lib_key,
        put_native_lib,
    )

    cache_key = native_lib_key(
        cc=cc,
        c_source=c_source,
        cflags=("-std=c99", f"-O{int(opt_level)}", "-shared", "-fPIC", *extra_flags),
        libraries=("m",),
        fn_name=pipeline.name,
        kind="pipeline_c_so",
    )
    root = cache_root()
    so_path: Path | None = (
        get_native_lib(cache_key, suffix=".so") if root is not None else None
    )
    lib: Any = None
    if so_path is not None:
        try:
            lib = ctypes.CDLL(str(so_path))
            meta_path = so_path.with_suffix(".meta.json")
            if meta_path.is_file():
                import json as _json

                meta = _json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta.get("effective_flags"), list):
                    extra_flags = tuple(meta["effective_flags"])
        except OSError:
            try:
                so_path.unlink(missing_ok=True)
            except OSError:
                pass
            so_path = None
            lib = None

    if lib is None:
        with tempfile.TemporaryDirectory(prefix="loopty_pipeline_") as build_dir:
            bdir = Path(build_dir)
            c_path = bdir / f"{pipeline.name}.c"
            tmp_so = bdir / f"{pipeline.name}.so"
            c_path.write_text(c_source, encoding="utf-8")
            res = subprocess.run(
                [cc, "-std=c99", f"-O{int(opt_level)}", "-shared", "-fPIC",
                 *extra_flags, str(c_path), "-o", str(tmp_so), "-lm"],
                capture_output=True, text=True, check=False,
            )
            if res.returncode != 0 and "-fopenmp-simd" in extra_flags:
                fallback_flags = tuple(
                    "-fopenmp" if f == "-fopenmp-simd" else f for f in extra_flags
                )
                res = subprocess.run(
                    [cc, "-std=c99", f"-O{int(opt_level)}", "-shared", "-fPIC",
                     *fallback_flags, str(c_path), "-o", str(tmp_so), "-lm"],
                    capture_output=True, text=True, check=False,
                )
                if res.returncode == 0:
                    extra_flags = fallback_flags
            if res.returncode != 0:
                raise RuntimeError(
                    f"failed to compile pipeline {pipeline.name!r} with {cc}:\n"
                    f"{res.stderr}\n--- C source ---\n{c_source}"
                )
            stored = (
                put_native_lib(
                    cache_key,
                    tmp_so,
                    suffix=".so",
                    meta={
                        "fn_name": pipeline.name,
                        "cc": cc,
                        "effective_flags": list(extra_flags),
                    },
                )
                if root is not None
                else None
            )
            if stored is not None:
                so_path = stored
                lib = ctypes.CDLL(str(stored))
            else:
                so_path = tmp_so
                lib = ctypes.CDLL(str(tmp_so))
    fn = getattr(lib, pipeline.name)
    fn.restype = None
    fn.argtypes = [
        ctypes.c_void_p if is_ptr else _numpy_dtype_to_ctypes(dt)
        for _p, _r, is_ptr, dt in sig_params
    ]
    return CompiledPipeline(
        pipeline=pipeline, target="c", c_source=c_source,
        sig_params=tuple(sig_params), static_arena_plan=static_plan,
        _ctypes_fn=fn, _lib_path=so_path, compile_flags=extra_flags,
    )


def pipeline_from_program(
    prog: Any,
    *,
    name: str | None = None,
    schedules: Mapping[str, Any] | None = None,
    alignment: int = 64,
    size_hints: Mapping[str, int] | None = None,
) -> Pipeline:
    """Build a :class:`Pipeline` directly from an existing Loopty ``@program``."""
    from loopty.ir.compose import ProgramValue, _Call, _Made, _record_program_body
    from loopty.ir.term import ArrType

    term = prog.term
    recorder, _ = _record_program_body(prog)
    sched_map = dict(schedules or {})
    written_params: set[str] = set()
    param_types = dict(term.params)

    stages: list[Stage] = []
    made_zero: set[str] = set()
    for ev in recorder.events:
        if isinstance(ev, _Made):
            made_zero.add(ev.value.name)
            continue
        if not isinstance(ev, _Call):
            continue
        callee = ev.kernel
        callee_name = getattr(callee, "_base_name", callee.__name__)
        _r, w = _stage_rw_params(callee.term)
        stage_args: dict[str, Any] = {}
        for cparam, val in ev.bound.items():
            if isinstance(val, ProgramValue):
                stage_args[cparam] = val.name
                if cparam in w and val.name in param_types:
                    written_params.add(val.name)
            else:
                stage_args[cparam] = val
        stages.append(
            Stage(sched_map.get(callee_name, callee), args=stage_args, name=callee_name)
        )

    inputs: dict[str, BufferSpec] = {}
    outputs: dict[str, BufferSpec] = {}
    for pname, ptype in term.params:
        if isinstance(ptype, ArrType):
            spec = BufferSpec(
                name=pname, shape=tuple(ptype.axes),
                dtype=_resolve_numpy_dtype(ptype.dtype), is_scalar=False,
            )
            (outputs if pname in written_params else inputs)[pname] = spec
        else:
            inputs[pname] = BufferSpec(
                name=pname, dtype=_resolve_numpy_dtype(ptype), is_scalar=True
            )

    buffers = {
        tname: BufferSpec(
            name=tname, shape=tuple(ttype.axes),
            dtype=_resolve_numpy_dtype(ttype.dtype), zero_init=(tname in made_zero),
        )
        for tname, ttype in term.temporaries
    }
    return Pipeline(
        name or prog.__name__, stages, inputs=inputs, outputs=outputs,
        buffers=buffers, alignment=alignment, size_hints=size_hints,
    )
