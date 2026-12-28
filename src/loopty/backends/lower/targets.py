"""Target classes, OpenCL/C expression/code mappers, and target dispatch."""

from __future__ import annotations

import functools
import math
import sys
from typing import Any

import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from loopy.target.pyopencl import (
    ExpressionToPyOpenCLCExpressionMapper,
    PyOpenCLCASTBuilder,
    PyOpenCLPythonASTBuilder,
)
from loopy.types import NumpyType

from loopty.backends.fast_math import CUDA_NO_CONTRACTION_NOTE
from loopty.backends.names import SafeNames, unless_declared
from loopty.backends.targets import (
    HalfRegistry,
    HostExecutor,
    LoweringError,
    _CCode,
    _CText,
    _ExecutableCCode,
    _HostCodeWithoutConditionals,
    _make_cuda_target,
    _ProcessCompiler,
    _ReadDeclining,
    cuda_arch_of,
    is_cuda_target,
)
from loopty.backends.widths import WideAddresses, WideDeclarations, argument_dtype
from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.operations import (
    CODE_DIGEST,
    NumpyArithmetic,
    ScalarLiteral,
    intrinsic_callables,
    numpy_arithmetic_preambles,
)
from loopty.ir.term import COUNT_PARAM

_TABLE_FLOATS = ("float32", "float64", "complex64", "complex128")

_LANG_VERSION = (2018, 2)

#: The C compiler flag that keeps ``a * b + c`` two roundings, set on a kernel
NO_CONTRACTION_FLAG = "-ffp-contract=off"

#: GCC's own spelling of the flag in the source, behind a guard that keeps it
GCC_NO_CONTRACTION_PRAGMA = (
    "#if defined(__GNUC__) && !defined(__clang__)\n"
    '#pragma GCC optimize ("fp-contract=off")\n'
    "#endif"
)

#: The pragmas that ask the same in the source, per target. C99's is honoured
NO_CONTRACTION_PRAGMAS = {
    "c": f"#pragma STDC FP_CONTRACT OFF\n{GCC_NO_CONTRACTION_PRAGMA}",
    "c-source": f"#pragma STDC FP_CONTRACT OFF\n{GCC_NO_CONTRACTION_PRAGMA}",
    "wasm": "#pragma STDC FP_CONTRACT OFF",
    "opencl": "#pragma OPENCL FP_CONTRACT OFF",
    "cuda": CUDA_NO_CONTRACTION_NOTE,
}

#: Where the pragma sorts among loopy's own preambles: after OpenCL's extension
_NO_CONTRACTION_TAG = "05_loopty_fp_contract"

#: The headers a power needs on the C targets (:func:`_power_preambles`).
POWER_INCLUDES = "#include <stdint.h>\n#include <math.h>"

#: Where they sort among loopy's preambles: after the pragma above, and before
_POWER_TAG = "06_loopty_power"

#: The header a power of a complex base needs there too, for ``double complex``
_COMPLEX_INCLUDE = "#include <complex.h>"


def count_param_name(counts: str, iname: str) -> str:
    """The domain parameter standing for a ragged bound; see :data:`COUNT_PARAM`."""
    return COUNT_PARAM.format(counts=counts, iname=iname)


@functools.cache
def process_compiler() -> _ProcessCompiler:
    """The default C compiler shared by this process."""
    return _ProcessCompiler()


_process_compiler = process_compiler


class _ProcessCTarget(lp.ExecutableCTarget):
    """Ordinary Loopy code generation with Loopty's process-local compiler."""

    def __init__(self, compiler: Any = None, fortran_abi: bool = False) -> None:
        if compiler is None:
            compiler = _process_compiler()
        super().__init__(compiler=compiler, fortran_abi=fortran_abi)

    def __getstate__(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items() if key != "compiler"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.compiler = _process_compiler()


class InProcessCTarget(SafeNames, _ReadDeclining, _ProcessCTarget):
    """``lp.ExecutableCTarget``, with every condition in the code that runs."""

    hash_fields = (*lp.ExecutableCTarget.hash_fields, "arithmetic")
    arithmetic = CODE_DIGEST
    wide_sizes = True
    narrows_sizes = False

    def get_dtype_registry(self) -> Any:
        return HalfRegistry(super().get_dtype_registry(), "loopty_fp16_bits")

    def get_host_ast_builder(self) -> Any:
        return _HostCodeWithoutConditionals(self)

    def get_device_ast_builder(self) -> Any:
        return _ExecutableCCode(self)

    def get_kernel_executor(self, t_unit: Any, *args: Any, **kwargs: Any) -> Any:
        return HostExecutor(t_unit, kwargs["entrypoint"], self.compiler)


class SourceCTarget(SafeNames, _ReadDeclining, lp.CTarget):
    """``lp.CTarget``, whose code is only printed, with numpy's arithmetic."""

    hash_fields = (*lp.CTarget.hash_fields, "arithmetic")
    language = "wasm"
    arithmetic = CODE_DIGEST
    #: Whether sizes, offsets, strides and counters are 64 bits wide, and whether
    #: one that isl bounds is declared in 32 (:mod:`loopty.backends.widths`).
    wide_sizes = True
    narrows_sizes = False

    def get_dtype_registry(self) -> Any:
        return HalfRegistry(super().get_dtype_registry(), "loopty_fp16_bits")

    def get_device_ast_builder(self) -> Any:
        return _CCode(self)


class WasmCTarget(SourceCTarget):
    """The C a WebAssembly compiler reads, for a memory addressed in 32 bits."""

    hash_fields = (*SourceCTarget.hash_fields, "wide_sizes")
    wide_sizes = False


class LaunchWithoutConditionals(PyOpenCLPythonASTBuilder):
    """The host code of :class:`InKernelOpenCLTarget`, which holds no ``if``."""

    @property
    def can_implement_conditionals(self) -> bool:
        return False

    def get_kernel_call(
        self, codegen_state: Any, subkernel_name: str, gsize: Any, lsize: Any
    ) -> Any:
        """loopy's launch, which packs each size as wide as the kernel declares it."""
        kernel = codegen_state.kernel
        args = [
            arg.copy(dtype=argument_dtype(arg, kernel))
            if isinstance(arg, lp.ValueArg) and arg.dtype.numpy_dtype == np.int32
            else arg
            for arg in kernel.args
        ]
        return super().get_kernel_call(
            codegen_state.copy(kernel=kernel.copy(args=args)),
            subkernel_name, gsize, lsize,
        )


class _OpenCLExpressions(
    WideAddresses, NumpyArithmetic, ExpressionToPyOpenCLCExpressionMapper
):
    """loopy's OpenCL C expressions, with numpy's arithmetic."""

    typed_operations = True
    axes = ("get_group_id({})", "get_local_id({})")

    # OpenCL's signed operations can be represented with unsigned arithmetic
    # followed by a bit-preserving conversion. Signed literals stay signed.
    wraps = True
    _in_half_lhs = False

    def make_subscript(self, array: Any, base_expr: Any, subscript: Any) -> Any:
        is_promoted_temp = isinstance(
            array, lp.TemporaryVariable
        ) and array.address_space in (lp.AddressSpace.LOCAL, lp.AddressSpace.PRIVATE)
        if (
            not self._in_half_lhs
            and not is_promoted_temp
            and isinstance(array.dtype, NumpyType)
            and array.dtype.numpy_dtype == np.float16
        ):
            offset = subscript[0] if isinstance(subscript, tuple) else subscript
            return prim.Variable("vload_half")(offset, base_expr)
        return super().make_subscript(array, base_expr, subscript)

    def wrap_in_typecast(
        self, actual_type: Any, needed_type: Any, s: Any
    ) -> Any:
        if isinstance(needed_type, NumpyType) and needed_type.numpy_dtype == np.float16:
            return super().wrap_in_typecast(actual_type, NumpyType(np.float32), s)
        return super().wrap_in_typecast(actual_type, needed_type, s)

    def map_constant(self, expr: Any, type_context: Any) -> Any:
        if isinstance(expr, np.float16):
            return super().map_constant(np.float32(expr), type_context)
        return super().map_constant(expr, type_context)

    def _signed_operation(self, expr: Any, type_context: Any) -> Any:
        """Compute a signed sum or product modulo its inferred integer width."""
        dtype = self.infer_type(expr).numpy_dtype
        if dtype.kind != "i":
            return None
        identity = 0 if isinstance(expr, ADD_TYPES) else 1
        children = tuple(
            child for child in expr.children
            if not (isinstance(child, int | np.integer) and child == identity)
        )
        if not children:
            return identity
        if len(children) == 1 and self.infer_type(children[0]).numpy_dtype == dtype:
            return self.rec(children[0], "i")
        if all(isinstance(child, int | np.integer) for child in children):
            # OpenCL array dimensions at file scope must be integer constant
            combine = sum if isinstance(expr, ADD_TYPES) else math.prod
            value = combine(int(child) for child in children)
            half = 1 << (8 * dtype.itemsize - 1)
            signed = (value + half) % (2 * half) - half
            return self.rec(dtype.type(signed), type_context)
        # uint avoids the promotion of ushort * ushort to signed int.
        name = self.kernel.target.dtype_to_typename(lp.types.NumpyType(dtype))
        work = "ulong" if dtype.itemsize == 8 else "uint"
        convert = prim.Variable(f"convert_{work}")
        # The operands are integers, also inside a floating-point expression.
        # Its context would write -1 as -1.0, and OpenCL does not define what
        # convert_uint gives for a negative number that is not an integer type.
        operands = tuple(convert(self._operand(child, dtype)) for child in children)
        total = type(expr)(operands)
        if dtype.itemsize < 4:
            total = prim.Variable(f"convert_u{name}")(total)
        return prim.Variable(f"as_{name}")(total)

    def _operand(self, child: Any, dtype: np.dtype) -> Any:
        """An operand in the width of ``dtype``, its sign extended.

        OpenCL takes the low bits of an integer converted to an unsigned type that
        does not hold it (6.2.3.3), and does not say what the high ones are.
        """
        if dtype.itemsize < 8:
            return self.rec(child, "i")
        if isinstance(child, int | np.integer):
            if child < 0:
                return prim.Variable(f"{int(child)}l")
            return self.rec(child, "i")
        own = self.infer_type(child).numpy_dtype
        wide = lp.types.NumpyType(dtype) if own.kind == "i" and own != dtype else None
        return self.rec(child, "i", wide)

    def map_sum(self, expr: Any, type_context: Any) -> Any:
        expr = self._converted(expr)
        wrapped = self._signed_operation(expr, type_context)
        return super().map_sum(expr, type_context) if wrapped is None else wrapped

    def map_product(self, expr: Any, type_context: Any) -> Any:
        expr = self._converted(expr)
        wrapped = self._signed_operation(expr, type_context)
        return super().map_product(expr, type_context) if wrapped is None else wrapped

    compare_complex_equality_by_parts = True

    def _complex_projection_names(self, common: Any) -> tuple[str, str]:
        name = self.complex_type_name(common)
        return f"{name}_real", f"{name}_imag"

    def map_call(self, expr: Any, type_context: Any) -> Any:
        """Retain the side of the complex sqrt cut indicated by signed zero."""
        from loopy.codegen import SeenFunction
        from loopy.symbolic import ResolvedFunction

        fn_var = (
            expr.function.function
            if isinstance(expr.function, ResolvedFunction)
            else expr.function
        )
        if (
            isinstance(fn_var, VAR_TYPES)
            and fn_var.name == "loopty_subgroup_ballot"
            and len(expr.parameters) == 1
        ):
            i32 = NumpyType(np.dtype(np.int32))
            u32 = NumpyType(np.dtype(np.uint32))
            self.codegen_state.seen_functions.add(
                SeenFunction(
                    "loopty_subgroup_ballot",
                    "loopty_subgroup_ballot",
                    (i32,),
                    (u32,),
                )
            )
            pred = self.rec(expr.parameters[0], "i", i32)
            return prim.Variable("loopty_subgroup_ballot")(
                pred, prim.Variable("_loopty_sg_ballot")
            )

        # loopy writes complex products only in a kernel with a complex array, and
        # ``(1j * x[i]).imag`` has one where every array is real (#847).
        if not self.allow_complex:
            self.allow_complex = any(
                self.infer_type(operand).is_complex() for operand in expr.parameters
            )
        result = super().map_call(expr, type_context)
        if isinstance(result, CALL_TYPES) and isinstance(result.function, VAR_TYPES):
            function = result.function.name
            if function in ("cfloat_sqrt", "cdouble_sqrt"):
                typ = self.infer_type(expr)
                name = f"loopty_{function}"
                self.codegen_state.seen_functions.add(
                    SeenFunction("loopty_complex_sqrt", name, (typ,), (typ,))
                )
                return prim.Call(prim.Variable(name), result.parameters)
        return result

    def map_power(self, expr: Any, type_context: Any) -> Any:
        """A complex number to a small natural power, as numpy multiplies it."""
        exponent = expr.exponent
        dtype = self.infer_type(expr)
        power_type = self.infer_type(exponent)
        if dtype.numpy_dtype.kind == "i" and power_type.numpy_dtype.kind in "iu":
            from loopy.codegen import SeenFunction

            name = f"loopty_pow_{dtype.numpy_dtype}_{power_type.numpy_dtype}"
            self.codegen_state.seen_functions.add(
                SeenFunction("loopty_signed_pow", name, (dtype, power_type), (dtype,))
            )
            return prim.Variable(name)(
                self.rec(expr.base, "i"), self.rec(exponent, "i")
            )
        if isinstance(exponent, ScalarLiteral):
            exponent = exponent.value
        if (
            isinstance(exponent, int | np.integer)
            and not isinstance(exponent, bool)
            and 0 < exponent < _PRODUCT_POWERS
            and self.infer_type(expr.base).is_complex()
        ):
            return self.rec(_natural_power(expr.base, int(exponent)), type_context)
        return super().map_power(expr, type_context)


#: The exponents below which a complex power is written as products, as numpy
_PRODUCT_POWERS = 100


def _natural_power(base: Any, n: int) -> Any:
    """``base ** n`` as the products numpy's complex power by an integer takes."""
    if n == 1:
        return base
    if n == 2:
        return prim.Product((base, base))
    if n == 3:
        return prim.Product((base, prim.Product((base, base))))
    result, square, mask = None, base, 1
    while True:
        if n & mask:
            result = square if result is None else prim.Product((result, square))
        mask <<= 1
        if n < mask:
            return result
        square = prim.Product((square, square))


def _opencl_fp16_preamble_generator(preamble_info: Any) -> Any:
    """Guard ``#pragma OPENCL EXTENSION cl_khr_fp16 : enable`` when half is used."""
    has_half = any(
        isinstance(dtype, NumpyType) and dtype.numpy_dtype == np.float16
        for dtype in preamble_info.seen_dtypes
    )
    if has_half:
        yield (
            "00_enable_half",
            "#ifdef cl_khr_fp16\n#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n#endif",
        )


class _OpenCLCode(WideDeclarations, PyOpenCLCASTBuilder):
    """The kernel code of :class:`InKernelOpenCLTarget`; see :class:`_CCode`."""

    def symbol_manglers(self) -> Any:
        return [unless_declared(each) for each in super().symbol_manglers()]

    @property
    def known_callables(self) -> Any:
        callables = super().known_callables
        callables.update(intrinsic_callables(opencl=True))
        return callables

    def preamble_generators(self) -> Any:
        return [
            *super().preamble_generators(),
            _opencl_fp16_preamble_generator,
            numpy_arithmetic_preambles,
        ]

    def get_expression_to_c_expression_mapper(self, codegen_state: Any) -> Any:
        return _OpenCLExpressions(codegen_state)

    def get_c_expression_to_code_mapper(self) -> Any:
        return _CText()

    def emit_sequential_loop(
        self, codegen_state, iname, iname_dtype, lbound, ubound, inner, hints
    ):
        from loopty.backends.targets import _inject_while_bounded_break

        inner = _inject_while_bounded_break(inner)
        return super().emit_sequential_loop(
            codegen_state, iname, iname_dtype, lbound, ubound, inner, hints
        )

    def get_function_definition(
        self,
        codegen_state: Any,
        codegen_result: Any,
        schedule_index: int,
        function_decl: Any,
        function_body: Any,
    ) -> Any:
        seen = {
            getattr(f, "name", "")
            for f in getattr(codegen_state, "seen_functions", ())
        }
        if "loopty_subgroup_ballot" in seen:
            from cgen import Block, Statement

            buf_size = 32
            try:
                _gsize, lsize = (
                    codegen_state.kernel.get_grid_size_upper_bounds_as_exprs(
                        codegen_state.callables_table, ignore_auto=True
                    )
                )
                if lsize and isinstance(lsize[0], int | np.integer):
                    buf_size = max(32, int(lsize[0]))
                else:
                    buf_size = 1024
            except Exception:  # noqa: BLE001 - dynamic workgroup bound
                buf_size = 1024
            decl = Statement(f"__local unsigned int _loopty_sg_ballot[{buf_size}]")
            if isinstance(function_body, Block):
                function_body = Block([decl, *function_body.contents])
            else:
                function_body = Block([decl, function_body])
        return super().get_function_definition(
            codegen_state, codegen_result, schedule_index, function_decl, function_body
        )

    def get_temporary_var_declarator(self, codegen_state: Any, tv: Any) -> Any:
        if (
            tv.address_space in (lp.AddressSpace.LOCAL, lp.AddressSpace.PRIVATE)
            and isinstance(tv.dtype, NumpyType)
            and tv.dtype.numpy_dtype == np.float16
        ):
            # Core OpenCL 1.2+/3.0 without cl_khr_fp16 forbids __local/__private
            tv = tv.copy(dtype=NumpyType(np.float32))
        return super().get_temporary_var_declarator(codegen_state, tv)

    def emit_assignment(self, codegen_state: Any, insn: Any) -> Any:
        from cgen import Assign, Statement
        from pymbolic.mapper.stringifier import PREC_NONE

        (assignee_var_name,) = insn.assignee_var_names()
        lhs_var = codegen_state.kernel.get_var_descriptor(assignee_var_name)
        lhs_dtype = lhs_var.dtype
        is_half = (
            isinstance(lhs_dtype, NumpyType)
            and lhs_dtype.numpy_dtype == np.float16
            and not insn.atomicity
        )
        if not is_half:
            return super().emit_assignment(codegen_state, insn)

        ecm = codegen_state.expression_to_code_mapper
        f32 = NumpyType(np.float32)
        if isinstance(
            lhs_var, lp.TemporaryVariable
        ) and lhs_var.address_space in (lp.AddressSpace.LOCAL, lp.AddressSpace.PRIVATE):
            lhs_code = ecm(insn.assignee, prec=PREC_NONE, type_context=None)
            rhs_code = ecm(
                insn.expression, prec=PREC_NONE, type_context="f", needed_dtype=f32
            )
            return Assign(lhs_code, rhs_code)

        prev_flag = ecm._in_half_lhs
        ecm._in_half_lhs = True
        try:
            lhs_c_expr = ecm.rec(insn.assignee, None)
        finally:
            ecm._in_half_lhs = prev_flag
        if isinstance(lhs_c_expr, SUBSCRIPT_TYPES):
            code_mapper = self.get_c_expression_to_code_mapper()
            base_code = code_mapper(lhs_c_expr.aggregate, PREC_NONE)
            idx = (
                lhs_c_expr.index[0]
                if isinstance(lhs_c_expr.index, tuple)
                else lhs_c_expr.index
            )
            offset_code = code_mapper(idx, PREC_NONE)
            rhs_code = ecm(
                insn.expression, prec=PREC_NONE, type_context="f", needed_dtype=f32
            )
            return Statement(
                f"vstore_half_rte({rhs_code}, {offset_code}, {base_code})"
            )
        return super().emit_assignment(codegen_state, insn)


class InKernelOpenCLTarget(SafeNames, _ReadDeclining, lp.PyOpenCLTarget):
    """``lp.PyOpenCLTarget``, with every condition in the kernel."""

    hash_fields = (*lp.PyOpenCLTarget.hash_fields, "arithmetic")
    language = "opencl"
    arithmetic = CODE_DIGEST
    wide_sizes = True
    narrows_sizes = True

    def get_host_ast_builder(self) -> Any:
        return LaunchWithoutConditionals(self)

    def get_device_ast_builder(self) -> Any:
        return _OpenCLCode(self)

    def get_dtype_registry(self) -> Any:
        return HalfRegistry(super().get_dtype_registry(), "half")


class CheckedOpenCLTarget(SafeNames, _ReadDeclining, lp.OpenCLTarget):
    """The ``opencl`` target where pyopencl is not installed: checked, not run."""

    hash_fields = (*lp.OpenCLTarget.hash_fields, "arithmetic")
    language = "opencl"
    arithmetic = CODE_DIGEST
    wide_sizes = True
    narrows_sizes = True
    #: What the kernel's declaration reads off the PyOpenCL target, at the
    limit_arg_size_nbytes = None
    pointer_size_nbytes = tuple.__itemsize__

    def get_device_ast_builder(self) -> Any:
        return _OpenCLCode(self)

    def get_dtype_registry(self) -> Any:
        """loopy's OpenCL C types, and pyopencl's ``cfloat_t`` and ``cdouble_t``."""
        return _checked_opencl_types(self.atomics_flavor, self.use_int8_for_bool)


@functools.cache
def _checked_opencl_types(atomics_flavor: str, use_int8_for_bool: bool) -> Any:
    """The types of :class:`CheckedOpenCLTarget`, wrapped as loopy wraps its own."""
    from loopy.target.c import CompyteDTypeRegistryWrapper
    from loopy.target.c.compyte.dtypes import (
        DTypeRegistry,
        fill_registry_with_opencl_c_types,
    )
    from loopy.target.opencl import (
        DTypeRegistryWrapperWithCL1Atomics,
        DTypeRegistryWrapperWithInt8ForBool,
        _register_vector_types,
    )

    registry = DTypeRegistry()
    fill_registry_with_opencl_c_types(registry)
    registry.get_or_register_dtype("half", np.float16)
    registry.get_or_register_dtype("cfloat_t", np.complex64)
    registry.get_or_register_dtype("cdouble_t", np.complex128)
    _register_vector_types(registry)
    result = CompyteDTypeRegistryWrapper(registry)
    if atomics_flavor != "cl1":
        raise NotImplementedError(f"atomics flavor: {atomics_flavor}")
    result = DTypeRegistryWrapperWithCL1Atomics(result)
    if use_int8_for_bool:
        result = DTypeRegistryWrapperWithInt8ForBool(result)
    return result


@functools.cache
def pyopencl_installed() -> bool:
    """Whether pyopencl is installed, asked without importing it."""
    import importlib.util

    return importlib.util.find_spec("pyopencl") is not None


def require_pyopencl(kernel: Any) -> None:
    """Refuse to run a :class:`CheckedOpenCLTarget` kernel; its code is printed."""
    if isinstance(kernel.target, CheckedOpenCLTarget):
        raise ImportError(
            "running OpenCL code needs pyopencl, which is not installed here; "
            "the schedule's facts are checked and its code is generated "
            "without it. Install loopty's opencl extra where the device is"
        )


def target_for(target: str = "c") -> Any:
    """The loopy target named by ``target``."""
    if target in ("c", None):
        return InProcessCTarget()
    if target == "c-source":
        return SourceCTarget()
    if target == "wasm":
        return WasmCTarget()
    if target == "opencl":
        lower_pkg = sys.modules.get("loopty.backends.lower")
        check_ocl = (
            getattr(lower_pkg, "pyopencl_installed", pyopencl_installed)
            if lower_pkg is not None
            else pyopencl_installed
        )
        if not check_ocl():
            return CheckedOpenCLTarget()
        return InKernelOpenCLTarget()
    if is_cuda_target(target):
        return _make_cuda_target(cuda_arch_of(target))
    raise LoweringError(
        f"unknown target {target!r}; expected 'c', 'opencl', 'cuda', or 'wasm'"
    )

