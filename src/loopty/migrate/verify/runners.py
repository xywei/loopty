"""Input synthesis and execution runners for legacy and migrated kernels."""

from __future__ import annotations

import inspect
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from loopty.migrate._common import C_TYPE_TO_CANONICAL
from loopty.migrate.c_lifter import extract_grid_and_bounds, parse_c_kernel

from .metrics import _RunnerFn


def _default_size_cases(
    size_names: Sequence[str], *, allow_zero: bool = True
) -> list[dict[str, int]]:
    n = len(size_names)
    if n == 0:
        return [{}]
    if n == 1:
        tuples: list[tuple[int, ...]] = [
            (v,) for v in (0, 1, 7, 15, 17, 31, 32, 33, 64)
        ]
    elif n == 2:
        tuples = [
            (0, 0), (1, 1), (1, 7), (7, 1), (7, 15),
            (15, 17), (17, 31), (32, 33), (32, 64),
        ]
    else:
        tuples = [
            (0, 0, 0), (1, 1, 1), (1, 7, 1), (7, 5, 15),
            (15, 9, 17), (17, 13, 31), (32, 16, 33), (32, 32, 64),
        ]
    if not allow_zero:
        tuples = [t for t in tuples if all(v > 0 for v in t)]
    return [{name: t[i % len(t)] for i, name in enumerate(size_names)} for t in tuples]


def _eval_axis_size(axis: Any, sizes: Mapping[str, int]) -> int:
    from loopty.ir.expr import VAR_TYPES

    if isinstance(axis, int | np.integer):
        return int(axis)
    if isinstance(axis, VAR_TYPES):
        return int(sizes[axis.name])
    from loopty.perf.cost_model import _eval_int_expr

    val = _eval_int_expr(axis, sizes)
    if val is None:
        raise ValueError(
            f"Could not evaluate symbolic axis {axis!r} under sizes {sizes}"
        )
    return int(val)


def _needs_positive_inputs(term: Any) -> bool:
    text = repr(term).lower()
    return any(t in text for t in ("sqrt", "log", "log2", "log10", "log1p", "rsqrt"))


def _has_extreme_reduction(term: Any) -> bool:
    text = repr(term)
    if any(t in text for t in ("Extreme(", "reduce_max", "reduce_min")):
        return True
    return any(
        getattr(st, "guard", None) is not None and "> 0" in str(st.guard)
        for st in getattr(term, "stmts", ())
    )


def _make_inputs(
    term: Any, sizes: Mapping[str, int], rng: np.random.Generator, *, positive: bool
) -> dict[str, Any]:
    from loopty.ir.contract import compiled_storage
    from loopty.ir.term import ArrType

    inputs: dict[str, Any] = {}
    for name, typ in term.params:
        if isinstance(typ, ArrType):
            shape = tuple(_eval_axis_size(ax, sizes) for ax in typ.axes)
            dt = compiled_storage(typ.dtype) or np.dtype(np.float64)
            if dt.kind == "f":
                raw = (
                    rng.uniform(0.5, 2.5, size=shape)
                    if positive
                    else rng.standard_normal(shape)
                )
                arr = raw.astype(dt)
            elif dt.kind == "c":
                re_p, im_p = rng.standard_normal(shape), rng.standard_normal(shape)
                arr = (re_p + 1j * im_p).astype(dt)
            elif dt.kind in ("i", "u"):
                arr = rng.integers(1, 10, size=shape, dtype=dt)
            elif dt.kind == "b":
                arr = rng.integers(0, 2, size=shape).astype(np.bool_)
            else:
                arr = np.zeros(shape, dtype=dt)
            inputs[name] = np.ascontiguousarray(arr)
        else:
            dt = compiled_storage(typ) or np.dtype(np.float64)
            if dt.kind == "f":
                inputs[name] = dt.type(rng.uniform(0.5, 2.0))
            elif dt.kind == "c":
                val = rng.uniform(0.5, 2.0) + 1j * rng.uniform(-1.0, 1.0)
                inputs[name] = dt.type(val)
            elif dt.kind in ("i", "u"):
                inputs[name] = dt.type(int(rng.integers(1, 5)))
            elif dt.kind == "b":
                inputs[name] = dt.type(True)
            else:
                inputs[name] = 1.5
    return inputs


def _written_array_names(term: Any) -> list[str]:
    param_names = {n for n, _ in term.params}
    written: list[str] = []
    for stmt in term.stmts:
        arr = getattr(stmt.assignee, "array", None)
        if isinstance(arr, str) and arr in param_names and arr not in written:
            written.append(arr)
    return written


def _try_get_opencl_queue(queue: Any = None) -> Any | None:
    if queue is not None:
        return queue
    try:
        import pyopencl as cl

        return cl.CommandQueue(cl.create_some_context(interactive=False))
    except Exception:  # noqa: BLE001
        return None


def _run_candidate_case(
    sched: Any,
    inputs: Mapping[str, Any],
    written: Sequence[str],
    *,
    compiled_runner: Any,
    queue: Any | None,
) -> tuple[dict[str, np.ndarray], float]:
    args_copy = {
        k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in inputs.items()
    }
    if sched is not None and sched.target == "opencl" and queue is not None:
        import pyopencl.array as cla

        dev_args = {
            k: (
                cla.to_device(queue, np.ascontiguousarray(v))
                if isinstance(v, np.ndarray)
                else v
            )
            for k, v in args_copy.items()
        }
        queue.finish()
        t0 = time.perf_counter()
        evt = compiled_runner(**dev_args)
        if evt is not None and hasattr(evt, "wait"):
            evt.wait()
        queue.finish()
        elapsed = time.perf_counter() - t0
        return {w: dev_args[w].get(queue=queue) for w in written}, elapsed

    t0 = time.perf_counter()
    compiled_runner(**args_copy)
    return {w: np.asarray(args_copy[w]) for w in written}, time.perf_counter() - t0


def _mangle_c_extremes(kernel: Any, name: str) -> Any:
    if name in ("HUGE_VAL", "HUGE_VALF"):
        import loopy as lp

        dt = np.float64 if name == "HUGE_VAL" else np.float32
        return lp.types.NumpyType(dt), name
    return None


def _prepare_loopy_runner(
    legacy_tunit: Any, *, kernel_name: str | None, queue: Any | None
) -> _RunnerFn:
    import loopy as lp

    if isinstance(legacy_tunit, lp.TranslationUnit):
        tunit = legacy_tunit
        knl = tunit[kernel_name] if kernel_name else tunit.default_entrypoint
    else:
        knl = legacy_tunit
        tunit = lp.TranslationUnit(
            callables_table={knl.name: lp.CallableKernel(knl)},
            target=knl.target,
            entrypoints=frozenset({knl.name}),
        )
    arg_names = [a.name for a in knl.args]
    arg_dtypes = {a.name: getattr(a.dtype, "numpy_dtype", None) for a in knl.args}
    gpu_tag_types = lp.kernel.data.GroupInameTag | lp.kernel.data.LocalInameTag
    has_gpu_tags = any(
        isinstance(t, gpu_tag_types)
        for iname in knl.inames.values()
        for t in iname.tags
    )
    use_opencl = queue is not None and has_gpu_tags

    if use_opencl:
        tu_cl = lp.set_options(
            tunit.copy(target=lp.PyOpenCLTarget()), return_dict=True
        )
        executor = tu_cl.executor(queue)
    else:
        tu_cpu = tunit
        if has_gpu_tags:
            from loopy.kernel.data import ForceSequentialTag

            new_inames = {
                iname: obj.copy(
                    tags=frozenset(
                        t for t in obj.tags if not isinstance(t, gpu_tag_types)
                    )
                    or frozenset({ForceSequentialTag()})
                )
                for iname, obj in knl.inames.items()
            }
            tu_cpu = tu_cpu.with_kernel(knl.copy(inames=new_inames))
        if any(
            any(
                tok in repr(getattr(ins, "expression", "")).lower()
                for tok in ("maxreductionoperation", "minreductionoperation")
            )
            for ins in knl.instructions
        ):
            tu_cpu = lp.register_symbol_manglers(tu_cpu, [_mangle_c_extremes])
        tu_exec = lp.set_options(
            tu_cpu.copy(target=lp.ExecutableCTarget()), return_dict=True
        )
        executor = tu_exec.executor()

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        kwargs: dict[str, Any] = {}
        for name in arg_names:
            if name in inputs:
                v = inputs[name]
                kwargs[name] = v.copy() if isinstance(v, np.ndarray) else v
            elif name in sizes:
                dt = np.dtype(arg_dtypes.get(name) or np.int32)
                kwargs[name] = dt.type(sizes[name])
        zero_check = any if use_opencl else all
        if zero_check(
            isinstance(kwargs.get(w), np.ndarray) and kwargs[w].size == 0
            for w in written
        ):
            return {w: kwargs[w].copy() for w in written}, 0.0
        if use_opencl:
            queue.finish()
            t0 = time.perf_counter()
            evt, out_dict = executor(queue, **kwargs)
            if evt is not None and hasattr(evt, "wait"):
                evt.wait()
            queue.finish()
            dt_s = time.perf_counter() - t0
            return {w: np.asarray(out_dict[w]) for w in written}, dt_s
        for k, v in list(kwargs.items()):
            if isinstance(v, np.ndarray) and v.size == 0 and k not in written:
                kwargs[k] = np.zeros((1,) * max(v.ndim, 1), dtype=v.dtype)
        t0 = time.perf_counter()
        _evt, out_dict = executor(**kwargs)
        return {w: np.asarray(out_dict[w]) for w in written}, time.perf_counter() - t0

    return _run


def _c_scalar_numpy_dtype(c_type: str) -> np.dtype:
    if c_type == "size_t":
        return np.dtype(np.uint64)
    return np.dtype(C_TYPE_TO_CANONICAL.get(c_type, "int32"))


def _extract_opencl_grid_axes(parsed: Any) -> dict[int, str]:
    grid_vars, grid_bounds, _, _ = extract_grid_and_bounds(parsed.body, "opencl")
    return {gv.axis: grid_bounds[gv.name] for gv in grid_vars if gv.name in grid_bounds}


def _compute_opencl_global_size(
    axis_bounds: Mapping[int, str],
    inputs: Mapping[str, Any],
    sizes: Mapping[str, int],
    written: Sequence[str],
) -> tuple[int, ...]:
    if not axis_bounds:
        first_out = inputs[written[0]]
        return tuple(reversed(first_out.shape)) if first_out.ndim > 0 else (1,)
    gsize: list[int] = []
    for ax in range(max(axis_bounds) + 1):
        b = axis_bounds.get(ax)
        gsize.append(1 if b is None else (int(b) if b.isdigit() else int(sizes[b])))
    return tuple(gsize)


def _extract_c_scalar_val(
    p: Any, inputs: Mapping[str, Any], sizes: Mapping[str, int], kname: str
) -> tuple[np.dtype, Any]:
    dt = _c_scalar_numpy_dtype(p.c_type)
    if p.name in inputs:
        return dt, dt.type(inputs[p.name])
    if p.name in sizes:
        return dt, dt.type(sizes[p.name])
    raise KeyError(f"Missing scalar argument {p.name!r} for OpenCL kernel {kname!r}")


def _marshal_c_args(
    parsed: Any,
    inputs: Mapping[str, Any],
    sizes: Mapping[str, int],
    *,
    make_ptr: Callable[[np.ndarray], tuple[Any, Any]],
    make_scalar: Callable[[np.dtype, Any], Any],
) -> tuple[dict[str, Any], list[Any]]:
    from loopty.ir.contract import stored_array

    bufs: dict[str, Any] = {}
    args: list[Any] = []
    for p in parsed.params:
        if p.is_pointer:
            given = inputs[p.name].copy()
            # The C may name another type than the kernel's, and reads the bytes as it.
            if p.c_type in C_TYPE_TO_CANONICAL:
                given = stored_array(p.name, given, _c_scalar_numpy_dtype(p.c_type))
            buf, arg = make_ptr(np.ascontiguousarray(given))
            bufs[p.name] = buf
            args.append(arg)
        else:
            dt, val = _extract_c_scalar_val(p, inputs, sizes, parsed.name)
            args.append(make_scalar(dt, val))
    return bufs, args


def _prepare_opencl_c_runner(
    source: str, *, kernel_name: str | None, queue: Any
) -> _RunnerFn:
    import pyopencl as cl
    import pyopencl.array as cla

    parsed = parse_c_kernel(source, "opencl", kernel_name=kernel_name)
    axis_bounds = _extract_opencl_grid_axes(parsed)
    cl_kernel = getattr(cl.Program(queue.context, source).build(), parsed.name)

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        global_size = _compute_opencl_global_size(axis_bounds, inputs, sizes, written)
        if any(g <= 0 for g in global_size):
            return {w: inputs[w].copy() for w in written}, 0.0
        dev_bufs, cl_args = _marshal_c_args(
            parsed,
            inputs,
            sizes,
            make_ptr=lambda arr: ((b := cla.to_device(queue, arr)), b.data),
            make_scalar=lambda _dt, val: val,
        )
        queue.finish()
        t0 = time.perf_counter()
        cl_kernel(queue, global_size, None, *cl_args).wait()
        queue.finish()
        elapsed = time.perf_counter() - t0
        return {w: dev_bufs[w].get(queue=queue) for w in written}, elapsed

    return _run


_OPENCL_WG_RE = re.compile(
    r"\b(?:barrier|work_group_barrier|get_local_id|get_local_size|"
    r"get_group_id|get_num_groups|__local|atomic_\w+)\b"
)

_OPENCL_CPU_PREAMBLE = """\
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#define __kernel
#define kernel
#define __global
#define global
#define __constant const
#define constant const
#define __private
#define __read_only
#define __write_only
#define restrict __restrict__
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned long ulong;
static size_t _loopty_gid[3] = {0, 0, 0};
static size_t _loopty_gsize[3] = {1, 1, 1};
static inline size_t get_global_id(unsigned int d) {
  return d < 3 ? _loopty_gid[d] : 0;
}
static inline size_t get_global_size(unsigned int d) {
  return d < 3 ? _loopty_gsize[d] : 1;
}
"""


def _ctypes_for_numpy_dtype(dt: np.dtype) -> Any:
    import ctypes

    if dt == np.dtype(np.float64):
        return ctypes.c_double
    if dt == np.dtype(np.float32):
        return ctypes.c_float
    ctype = getattr(ctypes, f"c_{dt.name}", None)
    if ctype is not None and dt.kind in ("i", "u"):
        return ctype
    raise TypeError(f"unsupported scalar dtype {dt} for CPU OpenCL fallback")


def _try_prepare_opencl_c_cpu_runner(
    source: str, *, kernel_name: str | None
) -> _RunnerFn | None:
    import ctypes
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from loopty.backends.toolchain import build_flags

    if _OPENCL_WG_RE.search(source):
        return None
    cc = next((p for n in ("cc", "gcc", "clang") if (p := shutil.which(n))), None)
    if cc is None:
        return None
    try:
        parsed = parse_c_kernel(source, "opencl", kernel_name=kernel_name)
    except Exception:  # noqa: BLE001
        return None
    if any(p.is_local for p in parsed.params):
        return None

    axis_bounds = _extract_opencl_grid_axes(parsed)
    wrapper_params: list[str] = []
    call_args: list[str] = []
    argtypes: list[Any] = []
    for p in parsed.params:
        if p.is_pointer:
            qual = "const " if p.is_const else ""
            wrapper_params.append(f"void *_{p.name}")
            call_args.append(f"({qual}{p.c_type} *)_{p.name}")
            argtypes.append(ctypes.c_void_p)
        else:
            try:
                ctype = _ctypes_for_numpy_dtype(_c_scalar_numpy_dtype(p.c_type))
            except TypeError:
                return None
            wrapper_params.append(f"{p.c_type} {p.name}")
            call_args.append(p.name)
            argtypes.append(ctype)

    wrapper_params.extend(["size_t _g0", "size_t _g1", "size_t _g2"])
    argtypes.extend([ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t])

    c_code = (
        f"{_OPENCL_CPU_PREAMBLE}\n{source}\n\n"
        f"void _loopty_cl_launch({', '.join(wrapper_params)}) {{\n"
        "  _loopty_gsize[0] = _g0; _loopty_gsize[1] = _g1; _loopty_gsize[2] = _g2;\n"
        "  for (size_t z = 0; z < _g2; ++z) {\n    _loopty_gid[2] = z;\n"
        "    for (size_t y = 0; y < _g1; ++y) {\n      _loopty_gid[1] = y;\n"
        "      for (size_t x = 0; x < _g0; ++x) {\n        _loopty_gid[0] = x;\n"
        f"        {parsed.name}({', '.join(call_args)});\n"
        "      }\n    }\n  }\n}\n"
    )

    tmp_dir = tempfile.TemporaryDirectory(prefix="loopty_ocl_cpu_")
    src_path = Path(tmp_dir.name) / "kernel.c"
    so_path = Path(tmp_dir.name) / "kernel.so"
    src_path.write_text(c_code, encoding="utf-8")
    flags = ["-shared", "-fPIC", "-O2", *build_flags(cc)]
    proc = subprocess.run(
        [cc, *flags, str(src_path), "-o", str(so_path), "-lm"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        tmp_dir.cleanup()
        return None
    try:
        launch_fn = ctypes.CDLL(str(so_path))._loopty_cl_launch
        launch_fn.argtypes = argtypes
        launch_fn.restype = None
    except Exception:  # noqa: BLE001
        tmp_dir.cleanup()
        return None

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        _ = tmp_dir
        global_size = _compute_opencl_global_size(axis_bounds, inputs, sizes, written)
        if any(g <= 0 for g in global_size):
            return {w: inputs[w].copy() for w in written}, 0.0
        host_bufs, c_args = _marshal_c_args(
            parsed,
            inputs,
            sizes,
            make_ptr=lambda arr: (arr, ctypes.c_void_p(arr.ctypes.data)),
            make_scalar=lambda dt, val: _ctypes_for_numpy_dtype(dt)(val.item()),
        )
        g0, g1, g2 = (global_size[i] if i < len(global_size) else 1 for i in range(3))
        t0 = time.perf_counter()
        launch_fn(*c_args, g0, g1, g2)
        return {w: host_bufs[w] for w in written}, time.perf_counter() - t0

    return _run


def _prepare_callable_runner(fn: Callable[..., Any]) -> _RunnerFn:
    sig = inspect.signature(fn)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    param_names = set(sig.parameters)

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        args_copy = {
            k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k, v in inputs.items()
        }
        call_kw = {
            k: v for k, v in args_copy.items() if accepts_var_kw or k in param_names
        }
        for k, v in sizes.items():
            if k not in call_kw and (accepts_var_kw or k in param_names):
                call_kw[k] = v
        t0 = time.perf_counter()
        ret = fn(**call_kw)
        elapsed = time.perf_counter() - t0

        if isinstance(ret, Mapping):
            return {w: np.asarray(ret[w]) for w in written}, elapsed
        if ret is not None and len(written) == 1:
            arr = np.asarray(ret)
            if arr.ndim == 0 and inputs[written[0]].shape == (1,):
                arr = arr.reshape((1,))
            return {written[0]: arr}, elapsed
        return {w: np.asarray(args_copy[w]) for w in written}, elapsed

    return _run


def _try_compile_python_source(
    source: str, kernel_name: str | None
) -> Callable[..., Any] | None:
    ns: dict[str, Any] = {"np": np, "numpy": np}
    try:
        import scipy
        import scipy.linalg
        import scipy.special

        ns.update({"scipy": scipy, "special": scipy.special, "linalg": scipy.linalg})
    except Exception:  # noqa: BLE001
        pass
    try:
        exec(compile(source, "<legacy_python>", "exec"), ns)
    except Exception:  # noqa: BLE001
        return None
    if kernel_name and callable(ns.get(kernel_name)):
        return ns[kernel_name]
    skip = {"np", "numpy", "scipy", "special", "linalg"}
    for name, val in ns.items():
        if (
            not name.startswith("_")
            and name not in skip
            and callable(val)
            and getattr(val, "__module__", None) is None
        ):
            return val
    return None


def _try_prepare_julia_runner(source: str, kernel_name: str | None) -> _RunnerFn | None:
    import json
    import shutil
    import subprocess
    import tempfile

    if (julia_bin := shutil.which("julia")) is None:
        return None
    from loopty.migrate.julia_lifter import _extract_julia_function

    try:
        raw_name, params, _, _ = _extract_julia_function(source, kernel_name, [])
    except Exception:  # noqa: BLE001
        return None

    def _run(
        inputs: Mapping[str, Any], sizes: Mapping[str, int], written: Sequence[str]
    ) -> tuple[dict[str, np.ndarray], float]:
        with tempfile.TemporaryDirectory() as tmpdir:
            payload = {
                "arrays": {
                    k: {"shape": list(v.shape), "data": v.ravel(order="C").tolist()}
                    for k, v in inputs.items()
                    if isinstance(v, np.ndarray)
                },
                "scalars": {
                    k: float(v) if isinstance(v, float | np.floating) else int(v)
                    for k, v in inputs.items()
                    if not isinstance(v, np.ndarray)
                },
                "sizes": dict(sizes),
                "written": list(written),
            }
            in_path = f"{tmpdir}/in.json"
            out_path = f"{tmpdir}/out.json"
            jl_path = f"{tmpdir}/driver.jl"
            with open(in_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)

            arg_exprs = [
                f"arrs[{p.name!r}]"
                if (p.name in inputs and isinstance(inputs[p.name], np.ndarray))
                else (
                    f"scalars[{p.name!r}]"
                    if p.name in inputs
                    else f"Int(sizes[{p.name!r}])"
                )
                for p in params
                if p.name in inputs or p.name in sizes
            ]
            driver = "\n".join(
                [
                    source,
                    "using JSON",
                    f"data = JSON.parsefile({in_path!r})",
                    "arrs = Dict{String, Any}()",
                    'for (k, v) in data["arrays"]',
                    '    sh = Tuple(Int(x) for x in v["shape"])',
                    '    flat = Float64.(v["data"])',
                    "    arrs[k] = length(sh) <= 1 ? flat : "
                    "permutedims(reshape(flat, reverse(sh)...), reverse(1:length(sh)))",
                    "end",
                    'scalars = data["scalars"]',
                    'sizes = data["sizes"]',
                    "t0 = time_ns()",
                    f"ret = {raw_name}({', '.join(arg_exprs)})",
                    "elapsed = (time_ns() - t0) * 1e-9",
                    'out = Dict{String, Any}("elapsed" => elapsed, '
                    '"written" => Dict{String, Any}())',
                    'for w in data["written"]',
                    "    a = haskey(arrs, w) ? arrs[w] : ret",
                    '    out["written"][w] = ndims(a) <= 1 ? collect(vec(a)) : '
                    "collect(vec(permutedims(a, reverse(1:ndims(a)))))",
                    "end",
                    f'open({out_path!r}, "w") do io; JSON.print(io, out); end',
                    "",
                ]
            )
            with open(jl_path, "w", encoding="utf-8") as fh:
                fh.write(driver)
            proc = subprocess.run(
                [julia_bin, jl_path], capture_output=True, text=True, check=False
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Julia execution failed: {proc.stderr}")
            with open(out_path, encoding="utf-8") as fh:
                res = json.load(fh)
            outs = {
                w: np.asarray(res["written"][w], dtype=inputs[w].dtype).reshape(
                    inputs[w].shape
                )
                for w in written
            }
            return outs, float(res["elapsed"])

    return _run


