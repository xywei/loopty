# SPDX-License-Identifier: MIT
"""Peer ``LoopyBackend`` descriptor and hybrid LIR + Loopy C99 execution."""

from __future__ import annotations

import ctypes
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from pathlib import Path
from typing import Any

from loopty.backends.protocol import (
    DEFAULT_REGISTRY,
    BackendRegistry,
    TargetCaps,
)
from loopty.ir.lir import (
    AddressSpace,
    LIRAffineRegion,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRParam,
    LIRStmt,
    LIRType,
    LIRWhile,
    emit_c,
    verify_lir,
)

from .lower import (
    _lir_type_to_numpy,
    specialize_region_with_loopy,
)
from .types import (
    HybridExecutionResult,
    OutlinedLIRProgram,
    OutlinedRegion,
    SpecializedLoopyRegion,
)

LOOPY_CAPS = TargetCaps(
    name="loopy",
    kind="gpu",
    host_callable=True,
    requires_queue=False,
    address_spaces=frozenset({"global", "local", "shared", "private", "constant"}),
    supports_shared_mem=True,
    supports_subgroups=True,
    supports_simd=True,
    simd_widths=(2, 4, 8, 16),
    supports_relaxed_simd=False,
    supports_fp64=True,
    supports_fp16=True,
    supports_bf16=False,
    supports_tensor_cores=False,
    supports_openmp=False,
    supports_mpi=False,
    c_flags_applicable=True,
    needs_constant_local_bounds=True,
    aliases=("loopy-affine",),
)


class LoopyBackend:
    """Peer :class:`~loopty.backends.protocol.Backend` for affine-region specialization.

    Complements Loopty's zero-``loopy`` LIR backends (``c``, ``c-source``,
    ``opencl``, ``cuda``, ``wasm``) by specializing strictly quasi-affine
    outlined :class:`~loopty.ir.lir.LIRKernel` sub-regions (or full polyhedral
    schedules) via ``loopy``. Never imports ``loopy`` until compilation or
    specialization is invoked.
    """

    def __init__(self, *, default_target: str = "c") -> None:
        self._default_target = default_target

    @property
    def name(self) -> str:
        return LOOPY_CAPS.name

    @property
    def caps(self) -> TargetCaps:
        return LOOPY_CAPS

    @property
    def default_target(self) -> str:
        return self._default_target

    def is_available(self) -> tuple[bool, str]:
        """Return ``(available, reason)`` without eagerly importing ``loopy``."""
        if importlib.util.find_spec("loopy") is None:
            return False, "loopy is not installed"
        return True, "loopy affine-region specialization backend available"

    def specialize_region(
        self,
        outlined_region: OutlinedRegion | LIRKernel,
        *,
        transforms: Sequence[Callable[[Any], Any] | tuple[Any, ...]] = (),
        target: str | Any | None = None,
    ) -> SpecializedLoopyRegion:
        """Translate and specialize an outlined affine region via ``loopy``."""
        resolved_target = self._default_target if target is None else target
        return specialize_region_with_loopy(
            outlined_region,
            transforms=transforms,
            target=resolved_target,
        )

    def compile_schedule(self, schedule: Any, *args: Any, **kwargs: Any) -> Any:
        """Compile a ``Schedule``, ``OutlinedRegion``, or affine ``LIRKernel``."""
        if isinstance(schedule, (OutlinedRegion, LIRKernel)):
            transforms = kwargs.pop("transforms", ())
            target = kwargs.pop("target", self._default_target)
            return self.specialize_region(
                schedule, transforms=transforms, target=target
            )
        if hasattr(schedule, "compiled") and callable(schedule.compiled):
            return schedule.compiled(*args, **kwargs)
        raise TypeError(
            "LoopyBackend.compile_schedule expects an OutlinedRegion, LIRKernel, "
            f"or Schedule; got {type(schedule).__name__}"
        )

    def hardware_profile(self, device: Any = None) -> Any:
        return None

    def __repr__(self) -> str:
        return (
            f"LoopyBackend(name={self.name!r}, "
            f"default_target={self._default_target!r})"
        )


def register_loopy_backend(
    registry: BackendRegistry | None = None,
    *,
    default_target: str = "c",
    replace: bool = True,
) -> LoopyBackend:
    """Register :class:`LoopyBackend` in ``registry`` (or ``DEFAULT_REGISTRY``)."""
    reg = DEFAULT_REGISTRY if registry is None else registry
    backend = LoopyBackend(default_target=default_target)
    reg.register(backend, replace=replace)
    return backend


def _find_c_compiler() -> str:
    for cand in ("cc", "gcc", "clang"):
        found = shutil.which(cand)
        if found is not None:
            return found
    raise RuntimeError("No C compiler (cc/gcc/clang) found on PATH")


def _lir_type_to_ctypes(dtype: LIRType) -> Any:
    mapping = {
        "f32": ctypes.c_float,
        "f64": ctypes.c_double,
        "i32": ctypes.c_int32,
        "i64": ctypes.c_int64,
        "u8": ctypes.c_uint8,
        "u16": ctypes.c_uint16,
        "u32": ctypes.c_uint32,
        "u64": ctypes.c_uint64,
        "bool": ctypes.c_bool,
    }
    return mapping[dtype.scalar]


def _prepare_ctypes_call(
    kernel: LIRKernel,
    args: Mapping[str, Any],
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Build ctypes ``argtypes``, marshaled call values, and output array dict."""
    import numpy as np

    from loopty.ir._lir_shapes import (
        solve_lir_symbolic_sizes,
        validate_lir_buffer_shapes,
    )

    sizes = solve_lir_symbolic_sizes(kernel.params, args)
    validate_lir_buffer_shapes(kernel.name, kernel.params, args, sizes)

    argtypes: list[Any] = []
    call_vals: list[Any] = []
    outputs: dict[str, Any] = {}

    for p in kernel.params:
        if p.name not in args:
            raise KeyError(
                f"Missing argument {p.name!r} for kernel {kernel.name!r}"
            )
        val = args[p.name]
        c_scalar = _lir_type_to_ctypes(p.dtype)
        if p.is_buffer:
            np_dt = _lir_type_to_numpy(p.dtype)
            arr = np.ascontiguousarray(val, dtype=np_dt)
            if not p.readonly and arr is not val and isinstance(val, np.ndarray):
                # Keep caller array synced if non-contiguous copy was made.
                outputs[p.name] = arr
            elif not p.readonly:
                outputs[p.name] = arr
            argtypes.append(ctypes.POINTER(c_scalar))
            call_vals.append(arr.ctypes.data_as(ctypes.POINTER(c_scalar)))
        else:
            argtypes.append(c_scalar)
            if p.dtype.is_bool:
                call_vals.append(bool(val))
            elif p.dtype.is_float:
                call_vals.append(float(val))
            else:
                call_vals.append(int(val))

    return argtypes, call_vals, outputs


def execute_lir_c(
    kernel: LIRKernel,
    args: Mapping[str, Any],
    *,
    callees: Sequence[LIRKernel] = (),
    extra_cflags: Sequence[str] = (),
) -> tuple[dict[str, Any], str]:
    """Compile and execute a pure-LIR :class:`LIRKernel` as C99 (zero ``loopy``)."""
    errors = verify_lir(kernel)
    if errors:
        raise ValueError(
            f"Invalid LIRKernel {kernel.name!r}: " + "; ".join(errors)
        )
    cc = _find_c_compiler()
    c_source = emit_c(
        kernel,
        openmp=False,
        callees=callees,
        emit_callee_defs=bool(callees),
    )

    with tempfile.TemporaryDirectory(prefix="loopty_lir_c_") as tmpdir:
        tmp = Path(tmpdir)
        src_path = tmp / f"{kernel.name}.c"
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        lib_path = tmp / f"lib{kernel.name}{suffix}"
        src_path.write_text(c_source, encoding="utf-8")
        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Werror",
            "-shared",
            "-fPIC",
            *extra_cflags,
            str(src_path),
            "-o",
            str(lib_path),
            "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"LIR C99 compilation failed ({res.returncode}):\n"
                f"STDERR:\n{res.stderr}\nSOURCE:\n{c_source}"
            )
        lib = ctypes.CDLL(str(lib_path))
        fn = getattr(lib, kernel.name)
        argtypes, call_vals, outputs = _prepare_ctypes_call(kernel, args)
        fn.argtypes = argtypes
        fn.restype = (
            None
            if kernel.return_type is None
            else _lir_type_to_ctypes(kernel.return_type)
        )
        fn(*call_vals)
        return outputs, c_source


def _rewrite_callee_names(
    stmts: tuple[LIRStmt, ...],
    rename_map: Mapping[str, str],
) -> tuple[LIRStmt, ...]:
    out: list[LIRStmt] = []
    for s in stmts:
        if isinstance(s, LIRKernelCall) and s.callee in rename_map:
            out.append(
                LIRKernelCall(
                    callee=rename_map[s.callee],
                    args=s.args,
                    result=s.result,
                    result_dtype=s.result_dtype,
                    is_outlined_region=s.is_outlined_region,
                )
            )
        elif isinstance(s, LIRFor):
            out.append(
                LIRFor(
                    var=s.var,
                    start=s.start,
                    stop=s.stop,
                    step=s.step,
                    body=_rewrite_callee_names(s.body, rename_map),
                    parallel=s.parallel,
                    unroll=s.unroll,
                    vector_lanes=s.vector_lanes,
                )
            )
        elif isinstance(s, LIRWhile):
            out.append(
                LIRWhile(
                    cond=s.cond,
                    body=_rewrite_callee_names(s.body, rename_map),
                    max_iters=s.max_iters,
                    name=s.name,
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRIf):
            out.append(
                LIRIf(
                    cond=s.cond,
                    then_body=_rewrite_callee_names(s.then_body, rename_map),
                    else_body=_rewrite_callee_names(s.else_body, rename_map),
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRAffineRegion):
            out.append(
                LIRAffineRegion(
                    name=s.name,
                    body=_rewrite_callee_names(s.body, rename_map),
                    inputs=s.inputs,
                    outputs=s.outputs,
                    params=s.params,
                )
            )
        else:
            out.append(s)
    return tuple(out)


def _format_c_param(p: LIRParam) -> str:
    if p.is_buffer:
        qual = (
            "const "
            if (p.readonly or p.address_space is AddressSpace.CONSTANT)
            else ""
        )
        return f"{qual}{p.dtype.c_type} *__restrict__ {p.name}"
    return f"{p.dtype.c_type} {p.name}"


def execute_hybrid_lir_loopy(
    outlined_program: OutlinedLIRProgram,
    specializations: Mapping[str, SpecializedLoopyRegion],
    args: Mapping[str, Any],
    *,
    extra_cflags: Sequence[str] = (),
) -> HybridExecutionResult:
    """Compile and execute enclosing non-affine LIR invoking Loopy inner kernels.

    Compiles the enclosing non-affine ``outlined_program.host_kernel`` with
    strict ``-std=c99 -Wall -Wextra -Werror`` and links it natively against
    each ``loopy``-specialized C99 affine inner kernel, automatically bridging
    any unused ``ValueArg`` parameters pruned by ``loopy``.
    """
    missing = set(outlined_program.regions) - set(specializations)
    if missing:
        raise KeyError(
            f"Missing Loopy specialization(s) for outlined region(s): {sorted(missing)}"
        )
    for rname, spec in specializations.items():
        if spec.target != "c":
            raise ValueError(
                f"execute_hybrid_lir_loopy links C-target Loopy specializations; "
                f"region {rname!r} has target {spec.target!r}"
            )

    cc = _find_c_compiler()

    # Build ABI bridges where loopy pruned or reordered parameters.
    rename_map: dict[str, str] = {}
    bridge_lines: list[str] = []
    direct_callees: list[LIRKernel] = []

    for rname, region in outlined_program.regions.items():
        spec = specializations[rname]
        param_by_name = {p.name: p for p in region.kernel.params}
        expected_order = tuple(p.name for p in region.kernel.params)
        if spec.arg_order == expected_order:
            direct_callees.append(region.kernel)
        else:
            bridge_name = f"__loopty_bridge_{rname}"
            rename_map[rname] = bridge_name
            lp_sig = ", ".join(
                _format_c_param(param_by_name[aname]) for aname in spec.arg_order
            )
            full_sig = ", ".join(
                _format_c_param(p) for p in region.kernel.params
            )
            unused = [nm for nm in expected_order if nm not in spec.arg_order]
            void_casts = "".join(f"    (void){nm};\n" for nm in unused)
            fwd_args = ", ".join(spec.arg_order)
            bridge_lines.append(
                f"extern void {rname}({lp_sig or 'void'});\n"
                f"static void {bridge_name}({full_sig or 'void'}) {{\n"
                f"{void_casts}"
                f"    {rname}({fwd_args});\n"
                f"}}\n"
            )

    host_to_emit = (
        LIRKernel(
            name=outlined_program.host_kernel.name,
            params=outlined_program.host_kernel.params,
            body=_rewrite_callee_names(
                outlined_program.host_kernel.body, rename_map
            ),
            return_type=outlined_program.host_kernel.return_type,
        )
        if rename_map
        else outlined_program.host_kernel
    )

    host_c = emit_c(
        host_to_emit,
        openmp=False,
        callees=tuple(direct_callees),
        emit_callee_defs=False,
    )
    if bridge_lines:
        # Insert bridge definitions right before the host kernel function.
        ret_ty = (
            "void"
            if host_to_emit.return_type is None
            else host_to_emit.return_type.c_type
        )
        sig_marker = f"{ret_ty} {host_to_emit.name}("
        idx = host_c.find(sig_marker)
        assert idx >= 0
        host_c = host_c[:idx] + "\n".join(bridge_lines) + "\n" + host_c[idx:]

    with tempfile.TemporaryDirectory(prefix="loopty_hybrid_") as tmpdir:
        tmp = Path(tmpdir)
        obj_files: list[Path] = []

        # 1. Compile enclosing non-affine LIR host kernel with strict warnings.
        host_src = tmp / f"{host_to_emit.name}_host.c"
        host_obj = tmp / f"{host_to_emit.name}_host.o"
        host_src.write_text(host_c, encoding="utf-8")
        res = subprocess.run(
            [
                cc,
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Werror",
                "-fPIC",
                "-c",
                *extra_cflags,
                str(host_src),
                "-o",
                str(host_obj),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Hybrid host LIR C99 compilation failed ({res.returncode}):\n"
                f"STDERR:\n{res.stderr}\nSOURCE:\n{host_c}"
            )
        obj_files.append(host_obj)

        # 2. Compile each loopy-specialized affine inner kernel verbatim.
        spec_codes: dict[str, str] = {}
        for rname, spec in specializations.items():
            spec_codes[rname] = spec.code
            reg_src = tmp / f"loopy_{rname}.c"
            reg_obj = tmp / f"loopy_{rname}.o"
            # Ensure math.h is available if loopy emits sqrt/exp/fabs/etc.
            reg_code = "#include <math.h>\n" + spec.code
            reg_src.write_text(reg_code, encoding="utf-8")
            res = subprocess.run(
                [
                    cc,
                    "-std=c99",
                    "-O2",
                    "-fPIC",
                    "-c",
                    *extra_cflags,
                    str(reg_src),
                    "-o",
                    str(reg_obj),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"Loopy specialized region {rname!r} compilation failed "
                    f"({res.returncode}):\nSTDERR:\n{res.stderr}\n"
                    f"SOURCE:\n{reg_code}"
                )
            obj_files.append(reg_obj)

        # 3. Link host LIR + Loopy specialized inner kernels into one shared library.
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        lib_path = tmp / f"lib{host_to_emit.name}_hybrid{suffix}"
        res = subprocess.run(
            [
                cc,
                "-shared",
                "-fPIC",
                *(str(o) for o in obj_files),
                "-o",
                str(lib_path),
                "-lm",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Hybrid LIR+Loopy linking failed ({res.returncode}):\n"
                f"STDERR:\n{res.stderr}"
            )

        lib = ctypes.CDLL(str(lib_path))
        fn = getattr(lib, host_to_emit.name)
        argtypes, call_vals, outputs = _prepare_ctypes_call(host_to_emit, args)
        fn.argtypes = argtypes
        fn.restype = (
            None
            if host_to_emit.return_type is None
            else _lir_type_to_ctypes(host_to_emit.return_type)
        )
        fn(*call_vals)

        return HybridExecutionResult(
            outputs=outputs,
            host_c_code=host_c,
            specialized_codes=spec_codes,
            backend_kind="hybrid-lir-c99+loopy-c",
        )
