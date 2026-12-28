"""Lowering: from a checked term to a loopy kernel."""

from __future__ import annotations

import dataclasses
import functools
import math
import os
import re
import warnings
import weakref
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from constantdict import constantdict
from loopy.kernel.function_interface import CallableKernel, ScalarCallable
from loopy.kernel.tools import CallablesIDCollector
from loopy.symbolic import Reduction as LoopyReduction
from loopy.target.pyopencl import (
    ExpressionToPyOpenCLCExpressionMapper,
    PyOpenCLCASTBuilder,
    PyOpenCLPythonASTBuilder,
)
from loopy.types import NumpyType

from loopty.backends.exprs import (  # noqa: F401
    _BITWISE_LOWER,
    ExpressionLowerer,
    _arrays_read_in_loopy_expr,
    _beyond_integers,
    _children,
    _converted,
    _distinguish_scalars,
    _expr_paths,
    _hoist_lets,
    _is_literal,
    _is_trivial_let,
    _Keys,
    _loopy_reduction_inames,
    _names_in,
    _order_is_prefix,
    _outermost_loopy_sums,
    _Path,
    _read_where,
    _real_absolute,
    _real_isfinite,
    _reduction_nesting,
    _refuse_untyped,
    _ReplaceExprByKey,
    _same_set,
    _scalar_dag,
    _share_scalars,
    _shared_sums,
    _subtracted_zero,
    _SumsByName,
    _untyped,
    _untyped_message,
    _without_widening,
    expr_children,
    reductions_of,
    walk,
)
from loopty.backends.fast_math import CUDA_NO_CONTRACTION_NOTE
from loopty.backends.names import (
    C_LIBRARY_FUNCTIONS,
    C_LIBRARY_MACROS,
    HELPER_FUNCTION,
    KERNEL_NAMES_TAKEN,
    OPENCL_FAMILIES,
    OPENCL_FUNCTIONS,
    OPENCL_MACROS,
    OPENCL_TYPES,
    RESERVED_PREFIX,
    RESERVED_WORDS,
    STDINT_TYPE,
    SafeNames,
    is_reserved,
    language_of,
    meaning,
    unless_declared,
)
from loopty.backends.opencl_vec import (  # noqa: F401
    _OPENCL_VEC_DTYPES,
    _default_outer_strides,
    _exact_div_expr,
    _flatten_additive_terms,
    _isl_divisible,
    _split_vec_subscript,
    _vec_iname_full_width,
    lower_opencl_vector_axes,
)
from loopty.backends.targets import (  # noqa: F401
    _GPU_TARGETS,
    _LOOSER_IN_C,
    _OPERATIONS,
    OPENMP_FLAG,
    OPENMP_SIMD_FLAG,
    ExecutableCCode,
    HalfRegistry,
    HostExecutor,
    HostLanes,
    HostThreads,
    InKernelCudaTarget,
    LoweringError,
    ScalarArg,
    _c_direct_atomic_op,
    _CCode,
    _CExpressions,
    _CText,
    _CudaExpressions,
    _CudaFastExp2,
    _ExecutableCCode,
    _expr_contains,
    _extreme_start,
    _FiniteMax,
    _FiniteMin,
    _host_pragma,
    _HostCodeWithoutConditionals,
    _lanes_around,
    _LooptyCudaCode,
    _make_cuda_target,
    _NativeExp2,
    _ProcessCompiler,
    _ReadDeclining,
    _RealExp2,
    _RealLog2,
    _simd_reduction_op,
    array_dtype,
    cuda_arch_of,
    is_cuda_target,
    normalize_target_name,
    numpy_dtype,
    with_host_flags,
)
from loopty.backends.toolchain import C_FLAGS, MATH_ERRNO_FLAG, WRAP_FLAG
from loopty.backends.widths import (
    WideAddresses,
    WideDeclarations,
    argument_dtype,
)
from loopty.ir.contract import compiled_storage
from loopty.ir.domain import STORAGES, Union
from loopty.ir.flow import (
    DirectBound,
    NonAffine,
    _bound_rows,
    access_relation,
    bounds_dimension,
    counts_families,
    direct_bounds,
    expr_text,
    ragged_bound_params,
    statement_accesses,
)
from loopty.ir.idx import linearize
from loopty.ir.library import called_symbols, register_callables
from loopty.ir.names import check_names, rename
from loopty.ir.operations import (
    CODE_DIGEST,
    OPERATIONS,
    NumpyArithmetic,
    ScalarLiteral,
    intrinsic_callables,
    numpy_arithmetic_preambles,
)
from loopty.ir.packing import packed_place
from loopty.ir.promotion import MATH_FUNCTIONS, Promotion
from loopty.ir.term import (
    COUNT_PARAM,
    COUNT_PARAM_REFLECTED,
    Access,
    ArrType,
    FiberSelector,
    Reduction,
    Stmt,
    Term,
    count_param_names,
    declared_layout,
    free_name_sorts,
    free_name_sorts_message,
)
from loopty.verify.isl_reading import declining
from loopty.verify.named import to_named_set

if TYPE_CHECKING:
    from loopty.ir.layout import Layout
from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

__all__ = [
    "COUNT_PARAM",
    "COUNT_PARAM_REFLECTED",
    "DEFAULT_MAX_STACK_BYTES",
    "GCC_NO_CONTRACTION_PRAGMA",
    "NO_CONTRACTION_FLAG",
    "NO_CONTRACTION_PRAGMAS",
    "OPENMP_FLAG",
    "OPENMP_SIMD_FLAG",
    "POWER_INCLUDES",
    "RESERVED_PREFIX",
    "RESERVED_WORDS",
    "C_FLAGS",
    "MATH_ERRNO_FLAG",
    "WRAP_FLAG",
    "CheckedOpenCLTarget",
    "ExpressionLowerer",
    "HostLanes",
    "HostThreads",
    "InKernelOpenCLTarget",
    "InProcessCTarget",
    "LaunchWithoutConditionals",
    "LoweringError",
    "Lowering",
    "SourceCTarget",
    "WasmCTarget",
    "StackLimitWarning",
    "allows_contraction",
    "array_dtype",
    "count_param_name",
    "count_param_names",
    "heap_temporaries",
    "is_library_name",
    "is_reserved",
    "lower",
    "lower_generic",
    "max_stack_bytes",
    "numpy_dtype",
    "pyopencl_installed",
    "require_pyopencl",
    "target_for",
    "with_host_flags",
]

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
        if not pyopencl_installed():
            return CheckedOpenCLTarget()
        return InKernelOpenCLTarget()
    if is_cuda_target(target):
        return _make_cuda_target(cuda_arch_of(target))
    raise LoweringError(
        f"unknown target {target!r}; expected 'c', 'opencl', 'cuda', or 'wasm'"
    )


@dataclass(frozen=True)
class Lowering:
    """A lowered term: the loopy kernel, and how to find one's way back."""

    term: Term
    kernel: Any
    insn_ids: dict[str, str]
    array_args: tuple[str, ...]
    value_args: tuple[str, ...]
    outputs: tuple[str, ...]
    ragged: dict[str, str]
    target: str = "c"
    reduction_inames: dict[str, tuple[str, ...]] = field(default_factory=dict)
    contraction: bool = True
    temporaries: tuple[str, ...] = ()
    storage: dict[str, str | Layout] = field(default_factory=dict)
    tables: dict[str, str] = field(default_factory=dict)
    bases: dict[str, tuple[str, int]] = field(default_factory=dict)
    checks: dict[str, str] = field(default_factory=dict)
    row_length_inits: dict[str, str] = field(default_factory=dict)
    temporary_sizes: dict[str, str] = field(default_factory=dict)
    sum_statements: dict[str, str] = field(default_factory=dict)
    math_policy: Any = None

    @property
    def name(self) -> str:
        """The kernel's name."""
        return self.term.name

    @property
    def results(self) -> tuple[str, ...]:
        """The outputs that are parameters of the term: every one but the flags."""
        return tuple(name for name in self.outputs if name not in self.checks)


def _reads_assignee(stmt: Stmt) -> bool:
    """Does the statement's expression read the very cell the statement writes?"""
    target = _render(stmt.assignee)
    for node in walk(stmt.expr):
        if isinstance(node, Access | SUBSCRIPT_TYPES) and _render(node) == target:
            return True
    return False


def _render(reference: Any) -> str:
    """A plain-pymbolic rendering of an array reference, for comparing two."""
    if isinstance(reference, Access):
        indices = tuple(_plain(index) for index in reference.indices)
        return f"{reference.array}{indices!r}"
    if isinstance(reference, SUBSCRIPT_TYPES) and isinstance(
        reference.aggregate, VAR_TYPES
    ):
        index = reference.index
        indices = tuple(
            _plain(i) for i in (index if isinstance(index, tuple) else (index,))
        )
        return f"{reference.aggregate.name}{indices!r}"
    return repr(reference)


@functools.cache
def _known_functions() -> frozenset[str]:
    """Every function name loopy resolves on a target loopty lowers for."""
    from loopy.library.function import get_loopy_callables
    from loopy.target.pyopencl import get_pyopencl_callables

    names = set(get_loopy_callables())
    for target in (lp.CTarget(), lp.OpenCLTarget()):
        names |= set(target.get_device_ast_builder().known_callables)
    names |= set(get_pyopencl_callables())
    names |= set(OPERATIONS)
    names.update(f"loopty_table_{dtype}" for dtype in _TABLE_FLOATS)
    return frozenset(names)


def is_library_name(name: str) -> bool:
    """Whether a function of this name collides with one the generated code sees."""
    if name in _known_functions() or name in C_LIBRARY_FUNCTIONS:
        return True
    if name in C_LIBRARY_MACROS or name in OPENCL_FUNCTIONS:
        return True
    if name in KERNEL_NAMES_TAKEN:
        return True
    return bool(
        STDINT_TYPE.match(name)
        or HELPER_FUNCTION.match(name)
        or OPENCL_FAMILIES.match(name)
        or OPENCL_MACROS.match(name)
        or OPENCL_TYPES.match(name)
    )


def _said(term: Term, stmt_id: str) -> str:
    """A statement as a message names it: ``y[i] = x[i] (f.py:3)``."""
    from loopty.ir.handles import statement_names

    return statement_names(term)(stmt_id)


def _sanitize(name: str) -> str:
    """A loopy-safe identifier: every non-word character becomes an underscore."""
    return re.sub(r"\W", "_", name)


def _refuse_colliding_ids(term: Term) -> None:
    """Refuse two statements whose ids spell one instruction id (#88)."""
    seen: dict[str, str] = {}
    for stmt in term.stmts:
        insn_id = _sanitize(stmt.id)
        first = seen.get(insn_id)
        if first is None:
            seen[insn_id] = stmt.id
            continue
        both = (
            f"two statements have the id {stmt.id!r}"
            if first == stmt.id
            else f"statements {first!r} and {stmt.id!r} both spell the "
            f"instruction id {insn_id!r}"
        )
        raise LoweringError(
            f"{both} in {term.name}. A statement is lowered as the instruction "
            "named by its id, with every character other than a letter, a "
            "digit or an underscore written '_', and loopy needs one "
            "instruction per id: give the statements ids that stay apart"
        )


def _kernel_name(name: str, taken: Sequence[str], language: str = "c") -> str:
    """A C-safe function name for a lowered term, renamed where it has to be."""
    base = _sanitize(name)
    if not base or base[0].isdigit():
        base = f"k_{base}"
    elif RESERVED_PREFIX.match(base):
        # ``_Generic`` stays reserved with any suffix, so it gets a prefix.
        base = f"k{base}"
    taken = set(taken)

    def clashes(candidate: str) -> bool:
        return (
            candidate in taken
            or is_reserved(candidate)
            or is_library_name(candidate)
            or meaning(candidate, language) is not None
        )

    if not clashes(base):
        return base
    candidate = f"{base}_knl"
    if clashes(candidate):
        # A family of OpenCL C's built-ins takes in any ending (``atomic_add``
        candidate = f"knl_{base}"
    while clashes(candidate):
        candidate = f"{candidate}_"
    return candidate


def _called_functions(term: Term) -> frozenset[str]:
    """The C library functions the code generated for ``term`` may call."""
    names: set[str] = set()

    def forms(function: str) -> set[str]:
        return {
            spelled
            for base in (function, f"c{function}")
            for spelled in (base, f"{base}f", f"{base}l")
        }

    from lanky.terms import Abs

    for stmt in term.stmts:
        sources = (stmt.expr, stmt.guard, tuple(stmt.assignee.indices))
        for node in walk(sources):
            if isinstance(node, CALL_TYPES) and isinstance(node.function, VAR_TYPES):
                names |= forms(node.function.name)
                names |= called_symbols(node.function.name)
                if node.function.name == "abs":
                    names |= forms("fabs")
            elif isinstance(node, Abs):
                names |= forms("abs") | forms("fabs")
            elif isinstance(node, POWER_TYPES):
                names |= forms("pow")
    return frozenset(names)


def _refuse_free_name_sorts(term: Term) -> None:
    """Refuse a parameter whose sort is a free name, such as ``Var("float")``."""
    found = free_name_sorts(term.params)
    if found:
        raise LoweringError(free_name_sorts_message(term.name, term.params, found))


def _refuse_bounds_over_reduction_binders(term: Term, builder: _Builder) -> None:
    """Refuse a nested reduction whose bound is read off an outer reduction's binder."""
    reflected = dict(term.reflected)
    families = builder.counts_families
    for stmt in term.stmts:
        for outer in reductions_of(stmt.expr):
            binders = set(outer.inames)
            spelled = {
                spelling: (f"{counts}[{binder}]", {binder})
                for counts in families
                for binder in binders
                for spelling in count_param_names(counts, binder)
            }
            for inner in reductions_of(outer.body):
                for param in _domain_params(inner.domain):
                    if param in reflected:
                        depends = _names_in(reflected[param]) & binders
                        if not depends:
                            continue
                        bound = str(_plain(reflected[param]))
                    elif param in spelled:
                        bound, depends = spelled[param]
                    else:
                        continue
                    over = ", ".join(sorted(depends))
                    raise LoweringError(
                        f"the statement {_said(term, stmt.id)} of {term.name} has a "
                        f"reduction over {', '.join(inner.inames)} bounded by "
                        f"{bound}, which depends on {over}, the binder of the "
                        "reduction it is nested in. A bound that is not affine "
                        "is computed inside the loop over the row it depends "
                        "on, and a reduction's binder has no loop another "
                        "instruction can run in, so this nesting cannot be "
                        f"lowered. Write the reduction over {over} as a for "
                        "loop that accumulates into the output "
                        f"('for {over} in ...: out[...] += reduce_sum(...)'), "
                        f"or keep each inner sum in a cell indexed by {over} "
                        f"('rows[{over}] = reduce_sum(...)' in that loop) and "
                        "reduce over those cells."
                    )


def _written_arrays(term: Term) -> tuple[str, ...]:
    """Arrays the term assigns to, in first-seen order."""
    names: list[str] = []
    for stmt in term.stmts:
        if stmt.assignee.array not in names:
            names.append(stmt.assignee.array)
    return tuple(names)


class _Builder:
    """Mutable scratch space for one lowering; see :func:`lower_generic`."""

    def __init__(
        self,
        term: Term,
        target: str,
        layouts: Mapping[str, str | Layout] | None = None,
        *,
        fast_math: bool = False,
    ) -> None:
        self.term = term
        self.target = target
        self.fast_math = fast_math
        self.direct_bounds: dict[str, list[DirectBound]] = {}
        for stmt in term.stmts:
            for site in direct_bounds(stmt, term):
                if any(loop not in stmt.inames for loop in site.inames):
                    raise LoweringError(
                        f"the bound {site.value} at {stmt.where} depends on a "
                        "reduction binder. Write the outer sum as a statement loop "
                        "so its body "
                        "can compute the bound"
                    )
                self.direct_bounds.setdefault(site.name, []).append(site)
        self.bit_tables = {
            name: values.dtype
            for name, values in term.tables if values.words is not None
        }
        #: Parameters and a program's temporaries alike: an access is lowered
        self.arr_types: dict[str, ArrType] = term.array_types
        self.scalar_types: dict[str, Any] = {
            name: typ for name, typ in term.params if not isinstance(typ, ArrType)
        }
        self.written = _written_arrays(term)
        #: The row lengths the body reads as values, ``val.dom[r].size``, each
        rows = _bound_rows(term) if term.lengths_read else {}
        self.row_lengths: dict[str, tuple[str, Any]] = {
            name: rows[name] for name in term.lengths_read
        }
        self.ragged: dict[str, str] = {}
        #: The layout of every array over a domain, and the argument holding
        self.storage = _storage_plan(term, layouts)
        self.tables: dict[str, str] = {}
        self.temporary_sizes: dict[str, str] = {}
        #: The value arguments holding where a piece of a union starts, where
        self.bases: dict[str, tuple[str, int]] = {}
        self.extra_domains: list[isl.Set] = []
        self.extra_args: list[Any] = []
        self.value_args: list[str] = []
        self._ragged_bounds: dict[str, tuple[str, str]] | None = None
        #: Per reduction, the binders it had to rename, its domain over the
        self.reduction_renames: dict[tuple[str, int], dict[str, str]] = {}
        self.reduction_domains: dict[tuple[str, int], isl.Set] = {}
        self.extra_inames: set[str] = set()
        #: The binders of each statement's sums, by statement id.
        self._binders: dict[str, set[str]] = {}
        #: The private temporaries that hold a statement's sums once each
        self.shared_sums: set[str] = set()
        self.shared_scalars: set[str] = set()
        #: Private scalar temporaries and per-statement specs for argmin/argmax.
        self.argext_temps: dict[str, np.dtype] = {}
        self.pending_argexts: list[tuple[Any, ...]] = []
        self.argext_inames: list[str] = []
        #: Cross-statement and explicit-``let`` reduction hoisting plan;
        self.forced_hoisted_reductions: dict[tuple[str, int], str] = {}
        self.reused_reductions: dict[tuple[str, int], tuple[str, Reduction, str]] = {}
        #: Per-statement lowering scratch for shared/forced reductions and lets.
        self.used_shared_reductions: set[str] = set()
        self.forced_loopy_sums: dict[int, str] = {}
        self.statement_lets: dict[str, list[Any]] = {}
        self._renames: list[dict[str, str]] = []
        #: The statement whose expressions are being lowered, which is the
        self.statement: str | None = None
        #: The type numpy computes each operation in, and where the lowered
        self.promotion = Promotion(term)
        self.expr = ExpressionLowerer(self)


    def ragged_axis(self, name: str) -> int | None:
        """Index of the ragged axis of array ``name``, or ``None`` if dense."""
        typ = self.arr_types.get(name)
        if typ is None:
            return None
        for k, flag in enumerate(typ.ragged):
            if flag:
                return k
        return None

    @property
    def counts_families(self) -> tuple[str, ...]:
        """The counts array of every ragged parameter, in signature order."""
        names: list[str] = []
        for name in self.arr_types:
            if self.ragged_axis(name) is None:
                continue
            counts = self.counts_name(name)
            if counts not in names:
                names.append(counts)
        return tuple(names)

    @property
    def ragged_bound_params(self) -> dict[str, tuple[str, str]]:
        """Domain parameters standing for a ragged bound: name -> counts, iname."""
        if self._ragged_bounds is None:
            # The counts families first: a ragged axis that names no counts
            # array is refused here, with the reason, as it always was.
            self.counts_families  # noqa: B018 - raises for an unnamed bound
            self._ragged_bounds = ragged_bound_params(self.term)
        return self._ragged_bounds

    def count_param_spellings(self, counts: str, iname: str) -> tuple[str, ...]:
        """Every name this one ragged bound could go by, most direct first."""
        names = list(count_param_names(counts, iname))
        for symbol, pair in self.ragged_bound_params.items():
            if pair == (counts, iname) and symbol not in names:
                names.append(symbol)
        return tuple(names)

    def counts_name(self, name: str) -> str:
        """The name of the counts family of a ragged array's ragged axis."""
        typ = self.arr_types[name]
        axis = self.ragged_axis(name)
        assert axis is not None
        size = typ.axes[axis]
        if isinstance(size, VAR_TYPES):
            return size.name
        raise LoweringError(
            f"the ragged axis of {name} is bounded by {size!r}; a ragged bound "
            "must name the counts array so that its offsets can be found"
        )

    def row_length(self, counts: str, row: Any) -> Any:
        """The length of row ``row`` of the ragged family ``counts``, computed."""
        if counts in dict(self.term.params):
            value: Any = prim.Subscript(prim.Variable(counts), (row,))
        else:
            array = next(
                name
                for name in self.arr_types
                if self.ragged_axis(name) is not None
                and self.counts_name(name) == counts
            )
            offsets = prim.Variable(self.offsets_for(array))
            value = prim.Subscript(offsets, (row + 1,)) - prim.Subscript(
                offsets, (row,)
            )
        return _converted(value, _count_dtype(self.target))

    def offsets_for(self, name: str) -> str:
        """The offsets argument that flattens array ``name``."""
        if name in self.ragged:
            return self.ragged[name]
        counts = self.counts_name(name)
        declared = self.term.offsets_of(counts)
        if declared is not None:
            self.ragged[name] = declared
            return declared
        candidate = f"off_{counts}"
        used = set(self.term.param_names) | set(self.term.sizes)
        used |= {temporary for temporary, _ in self.term.temporaries}
        used |= {name for name, _ in self.term.stored_counts}
        used |= {name for name, _ in self.term.tables}
        used |= {symbol for symbol, _ in self.term.reflected}
        for stmt in self.term.stmts:
            used |= set(stmt.inames)
            for reduction in reductions_of(stmt.expr):
                used |= set(reduction.inames)
        while candidate in used:
            candidate = f"{candidate}_"
        typ = self.arr_types[name]
        outer = typ.axes[0]
        self.extra_args.append(
            lp.GlobalArg(
                candidate,
                _offset_dtype(self.target),
                shape=(_plus_one(outer),),
                is_input=True,
                is_output=False,
            )
        )
        self.ragged[name] = candidate
        return candidate

    def access(self, name: str, indices: tuple[Any, ...]) -> prim.Expression:
        """The flat-storage reference for an index tuple in index-type axes."""
        variable = prim.Variable(name)
        if name in self.bit_tables:
            dtype = self.bit_tables[name]
            words = (
                tuple(prim.Subscript(variable, (*indices, part)) for part in (0, 1))
                if dtype.kind == "c" else (prim.Subscript(variable, indices),)
            )
            return prim.Variable(f"loopty_table_{dtype.name}")(*words)
        typ = self.arr_types.get(name)
        if typ is not None and typ.domain is not None:
            return self.domain_access(name, typ, indices)
        axis = self.ragged_axis(name)
        if axis is None:
            if not indices:
                return variable
            return prim.Subscript(variable, indices)
        if axis != 1 or len(indices) != 2:
            raise LoweringError(
                f"{name} is ragged in axis {axis} with {len(indices)} indices; "
                "only a two-axis ragged array (row, fiber) is lowered today"
            )
        offsets = self.offsets_for(name)
        flat = prim.Subscript(prim.Variable(offsets), (indices[0],)) + indices[1]
        return prim.Subscript(variable, (flat,))

    def domain_access(
        self, name: str, typ: ArrType, indices: tuple[Any, ...]
    ) -> prim.Expression:
        """The reference into an array over a domain, through its layout."""
        # A logical uint64 cell is converted only after its access was proved
        # or checked. Combining it with signed strides otherwise gives float64.
        indices = tuple(
            _converted(index, np.dtype(np.int64))
            if isinstance(index, SUBSCRIPT_TYPES)
            and isinstance(index.aggregate, VAR_TYPES)
            and (source := self.arr_types.get(index.aggregate.name)) is not None
            and numpy_dtype(source.dtype) == np.dtype(np.uint64) else index
            for index in indices
        )
        domain = typ.domain
        if typ.layout is not None:
            return prim.Subscript(
                prim.Variable(name), typ.layout.physical_indices(indices)
            )
        union = isinstance(domain, Union)
        pieces = domain.pieces if union else (domain,)
        if union:
            position = indices[0]
            if not isinstance(position, int | np.integer):
                raise LoweringError(
                    f"{name} is indexed by {position!r} in its piece, and the "
                    f"piece of the union {domain} is chosen by an integer"
                )
            position = int(position)
            rest = tuple(indices[1 : 1 + pieces[position].ndim])
        else:
            position, rest = 0, tuple(indices)
        variable = prim.Variable(name)
        boxes = [tuple(_plain(extent) for extent in piece.box()) for piece in pieces]
        if self.storage[name] == "box":
            if not union:
                if box_is_shape(domain):
                    return prim.Subscript(variable, rest)
                # A flat buffer, addressed row-major in the box: the address
                # of a point is the same term, and no extent is a shape.
                return prim.Subscript(variable, (linearize(rest, boxes[0]),))
            base = self.piece_base(name, position, boxes, "box")
            flat = _plus(base, linearize(rest, boxes[position]))
            return prim.Subscript(variable, (flat,))
        place = None if union else packed_place(domain)
        if place is not None:
            return prim.Subscript(variable, (_plain(place.at(rest)),))
        rows = [box[:-1] for box in boxes]
        base = self.piece_base(name, position, rows, "packed")
        entry = _plus(base, linearize(rest[:-1], rows[position]) if rest[:-1] else 0)
        start = prim.Subscript(prim.Variable(self.table_for(name)), (entry,))
        return prim.Subscript(variable, (_plus(start, rest[-1]),))

    def piece_base(
        self, name: str, position: int, boxes: Sequence[Sequence[Any]], storage: str
    ) -> Any:
        """Where piece ``position`` of the union ``name`` starts in its buffer."""
        if position == 0:
            return 0
        domain = self.arr_types[name].domain
        known = True
        for piece, box in zip(domain.pieces[:position], boxes, strict=False):
            known = known and all(piece.extents_never_negative()[: len(box)])
        if known:
            return _total(_volume(box) for box in boxes[:position])
        for argument, key in self.bases.items():
            if key == (name, position):
                return prim.Variable(argument)
        argument = self.fresh_argument(f"base_{name}_{position}")
        self.bases[argument] = (name, position)
        return prim.Variable(argument)

    def fresh_argument(self, base: str) -> str:
        """``base``, suffixed while it is a name the kernel already uses."""
        taken = set(dict(self.term.params)) | set(self.term.sizes)
        taken.update(name for name, _ in self.term.stored_counts)
        taken.update(name for name, _ in self.term.tables)
        taken.update(name for name, _ in self.term.temporaries)
        taken |= {iname for stmt in self.term.stmts for iname in stmt.inames}
        taken |= {symbol for symbol, _ in self.term.reflected}
        taken |= {arg.name for arg in self.extra_args}
        taken |= set(self.bases) | set(self.temporary_sizes.values())
        candidate = base
        while candidate in taken:
            candidate = f"{candidate}_"
        return candidate

    def table_for(self, name: str) -> str:
        """The argument holding the table of row starts of a packed array."""
        if name in self.tables:
            return self.tables[name]
        candidate = self.fresh_argument(f"off_{name}")
        self.extra_args.append(
            lp.GlobalArg(
                candidate,
                np.dtype(np.int32),
                shape=None,
                is_input=True,
                is_output=False,
            )
        )
        self.tables[name] = candidate
        return candidate


    def plan_reductions(self) -> None:
        """Give every reduction binders that are its own in the generated kernel."""
        taken = set(self.term.sizes) | set(dict(self.term.params))
        taken |= set(dict(self.term.stored_counts))
        taken |= set(dict(self.term.temporaries))
        taken |= set(dict(self.term.tables))
        taken |= {iname for stmt in self.term.stmts for iname in stmt.inames}
        taken |= {symbol for symbol, _ in self.term.reflected}
        for stmt in self.term.stmts:
            for reduction in reductions_of(stmt.expr):
                taken |= set(reduction.inames)
        self._plan_shared_reductions(taken)
        owner: dict[str, str] = {}
        for stmt in self.term.stmts:
            for iname in stmt.inames:
                owner.setdefault(iname, stmt.id)
        for stmt in self.term.stmts:
            seen: dict[tuple[str, ...], list[tuple[isl.Set, tuple[str, ...]]]] = {}
            self._plan_in(stmt.id, stmt.expr, {}, owner, seen, taken)

    def _plan_shared_reductions(self, taken: set[str]) -> None:
        """Identify reductions shared across statements or bound with ``let``."""
        key = _Keys()
        layout = declared_layout(self.term.params, self.term.offsets)
        reflected = dict(self.term.reflected)
        counts_to_arrays: dict[str, set[str]] = {}
        for arr_name, (counts, offsets) in layout.items():
            if counts is not None:
                bucket = counts_to_arrays.setdefault(counts, set())
                bucket.add(counts)
                if offsets is not None:
                    bucket.add(offsets)
            if offsets is not None:
                counts_to_arrays.setdefault(arr_name, set()).add(offsets)

        def reduction_reads(red: Reduction) -> frozenset[str]:
            reads: set[str] = set()
            for node in walk(red.body):
                if isinstance(node, Access):
                    reads.add(node.array)
                elif isinstance(node, SUBSCRIPT_TYPES) and isinstance(
                    node.aggregate, VAR_TYPES
                ):
                    reads.add(node.aggregate.name)
            for arr_name in list(reads):
                pair = layout.get(arr_name)
                if pair is not None:
                    counts, offsets = pair
                    if counts is not None:
                        reads.add(counts)
                    if offsets is not None:
                        reads.add(offsets)
            for sub in reductions_of(red):
                for param in _domain_params(sub.domain):
                    if param in reflected:
                        for node in walk(reflected[param]):
                            if isinstance(node, Access):
                                reads.add(node.array)
                            elif isinstance(node, SUBSCRIPT_TYPES) and isinstance(
                                node.aggregate, VAR_TYPES
                            ):
                                reads.add(node.aggregate.name)
                    for counts, arrs in counts_to_arrays.items():
                        if param.startswith(f"{counts}_") or param.startswith(
                            f"nl_{counts}_"
                        ):
                            reads.update(arrs)
            return frozenset(reads)

        def canonical_key(
            expr: Any,
            mapping: Mapping[str, str],
            domains: list[isl.Set],
            depth: int = 0,
        ) -> Any:
            if isinstance(expr, VAR_TYPES):
                return ("var", mapping.get(expr.name, expr.name))
            if isinstance(expr, Access):
                return (
                    "access",
                    expr.array,
                    tuple(
                        canonical_key(idx, mapping, domains, depth)
                        for idx in expr.indices
                    ),
                )
            if isinstance(expr, Reduction):
                canon_inames = tuple(
                    f"__r_{depth}_{k}" for k in range(len(expr.inames))
                )
                inner_map = {
                    **mapping,
                    **dict(zip(expr.inames, canon_inames, strict=True)),
                }
                dom = _domain_over(expr.domain, expr.inames)
                wanted = {
                    old: new
                    for old, new in inner_map.items()
                    if old != new
                    and (
                        dom.find_dim_by_name(isl.dim_type.set, old) >= 0
                        or dom.find_dim_by_name(isl.dim_type.param, old) >= 0
                    )
                }
                if wanted:
                    dom = rename(
                        dom, wanted, what="a reduction's domain during CSE"
                    )
                domains.append(dom)
                return (
                    "reduction",
                    expr.op,
                    expr.exactness,
                    len(expr.inames),
                    expr.unnarrowed,
                    canonical_key(expr.body, inner_map, domains, depth + 1),
                )
            if _is_literal(expr):
                return ("lit", key(expr))
            if isinstance(expr, EXPR_NODE_TYPES):
                return (
                    type(expr),
                    tuple(
                        canonical_key(child, mapping, domains, depth)
                        for child in _children(expr)
                    ),
                )
            if isinstance(expr, tuple | list):
                return (
                    type(expr),
                    tuple(
                        canonical_key(child, mapping, domains, depth)
                        for child in expr
                    ),
                )
            return ("other", key(expr))

        def has_reduction_in_condition(expr: Any) -> bool:
            for node in walk(expr):
                if isinstance(node, IF_TYPES) and reductions_of(node.condition):
                    return True
                if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
                    if any(reductions_of(child) for child in node.children[:-1]):
                        return True
            return False

        def outermost_in_stmt(expr: Any) -> list[tuple[Reduction, bool]]:
            found: list[tuple[Reduction, bool]] = []
            stack: list[tuple[Any, bool]] = [(expr, True)]
            while stack:
                node, uncond = stack.pop()
                if isinstance(node, Reduction):
                    if node.op not in ("argmin", "argmax"):
                        found.append((node, uncond))
                    continue
                if (
                    isinstance(node, CALL_TYPES)
                    and isinstance(node.function, VAR_TYPES)
                    and node.function.name == "imag"
                    and len(node.parameters) == 1
                ):
                    compiled = self.promotion.types(node.parameters[0])[1]
                    if compiled is not None and compiled.kind != "c":
                        # imag of a real expression lowers to 0 without emitting
                        # the operand, so its reductions are never evaluated.
                        continue
                if isinstance(node, IF_TYPES):
                    stack.append((node.else_, False))
                    stack.append((node.then, False))
                    stack.append((node.condition, uncond))
                    continue
                if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
                    operands = tuple(node.children)
                    for pos in reversed(range(len(operands))):
                        stack.append((operands[pos], uncond and pos == 0))
                    continue
                children = _children(node)
                if children:
                    stack.extend((child, uncond) for child in reversed(children))
            return found

        def guards_compatible(owner_stmt: Stmt, consumer_stmt: Stmt) -> bool:
            if owner_stmt.guard is None and consumer_stmt.guard is None:
                return _same_set(owner_stmt.domain, consumer_stmt.domain)
            if owner_stmt.guard is not None and consumer_stmt.guard is not None:
                if not _same_set(owner_stmt.domain, consumer_stmt.domain):
                    return False
                if key(owner_stmt.guard) != key(consumer_stmt.guard):
                    return False
                if owner_stmt.loop_domain is None and consumer_stmt.loop_domain is None:
                    return True
                return (
                    owner_stmt.loop_domain is not None
                    and consumer_stmt.loop_domain is not None
                    and _same_set(owner_stmt.loop_domain, consumer_stmt.loop_domain)
                )
            if owner_stmt.guard is None and consumer_stmt.guard is not None:
                consumer_loop = consumer_stmt.loop_domain or consumer_stmt.domain
                return _same_set(owner_stmt.domain, consumer_loop) and (
                    consumer_stmt.domain.is_subset(owner_stmt.domain)
                )
            return False

        @dataclass
        class _Cand:
            stmt: Stmt
            red: Reduction
            same_stmt_reds: list[Reduction]
            canon_shape: Any
            canon_domains: tuple[isl.Set, ...]
            dtype: np.dtype | None
            reads: frozenset[str]
            temp_name: str | None = None

        active: list[_Cand] = []
        used_names = set(taken)

        def alloc_temp(stmt_id: str, slot: int) -> str:
            base = f"sum_{_sanitize(stmt_id)}_{slot}"
            candidate = self.fresh_argument(base)
            suffix = 0
            while candidate in used_names:
                candidate = self.fresh_argument(f"{base}_{suffix}")
                suffix += 1
            used_names.add(candidate)
            return candidate

        def match_cand(
            cand: _Cand,
            shape: Any,
            doms: tuple[isl.Set, ...],
            dtype: np.dtype | None,
        ) -> bool:
            return (
                cand.canon_shape == shape
                and cand.dtype == dtype
                and len(cand.canon_domains) == len(doms)
                and all(
                    _same_set(a, b)
                    for a, b in zip(cand.canon_domains, doms, strict=True)
                )
            )

        for stmt in self.term.stmts:
            order_prefix = stmt.order[:-1] if stmt.order else ()
            active = [
                cand
                for cand in active
                if _order_is_prefix(
                    cand.stmt.order[:-1] if cand.stmt.order else (), stmt.order
                )
                and (
                    bool(cand.stmt.order and stmt.order)
                    or cand.stmt.inames == stmt.inames
                )
            ]

            cond_has_red = has_reduction_in_condition(stmt.expr)
            let_red_shapes: list[tuple[Any, tuple[isl.Set, ...], np.dtype | None]] = []
            for item in stmt.lets:
                if isinstance(item, Reduction):
                    doms: list[isl.Set] = []
                    shape = canonical_key(item, {}, doms)
                    let_red_shapes.append(
                        (shape, tuple(doms), self.promotion.types(item)[1])
                    )

            pending: list[_Cand] = []
            slot = 0
            for red, uncond in outermost_in_stmt(stmt.expr):
                doms = []
                shape = canonical_key(red, {}, doms)
                doms_t = tuple(doms)
                dtype = self.promotion.types(red)[1]

                is_let = any(
                    l_shape == shape
                    and l_dtype == dtype
                    and len(l_doms) == len(doms_t)
                    and all(
                        _same_set(a, b)
                        for a, b in zip(l_doms, doms_t, strict=True)
                    )
                    for l_shape, l_doms, l_dtype in let_red_shapes
                )
                if not stmt.inames and not is_let:
                    continue

                matched: _Cand | None = None
                for cand in active:
                    if (
                        cand.stmt.inames == stmt.inames
                        and (
                            not (cand.stmt.order and stmt.order)
                            or cand.stmt.order[:-1] == order_prefix
                        )
                        and guards_compatible(cand.stmt, stmt)
                        and match_cand(cand, shape, doms_t, dtype)
                    ):
                        matched = cand
                        break

                if matched is not None:
                    if matched.temp_name is None:
                        matched.temp_name = alloc_temp(
                            matched.stmt.id, len(self.forced_hoisted_reductions)
                        )
                        for owner_red in matched.same_stmt_reds:
                            self.forced_hoisted_reductions[
                                (matched.stmt.id, id(owner_red))
                            ] = matched.temp_name
                    self.reused_reductions[(stmt.id, id(red))] = (
                        matched.stmt.id,
                        matched.red,
                        matched.temp_name,
                    )
                    continue

                if not uncond or cond_has_red:
                    continue

                existing = next(
                    (
                        cand
                        for cand in pending
                        if match_cand(cand, shape, doms_t, dtype)
                    ),
                    None,
                )
                if existing is not None:
                    existing.same_stmt_reds.append(red)
                    if existing.temp_name is not None:
                        self.forced_hoisted_reductions[(stmt.id, id(red))] = (
                            existing.temp_name
                        )
                    continue

                cand = _Cand(
                    stmt=stmt,
                    red=red,
                    same_stmt_reds=[red],
                    canon_shape=shape,
                    canon_domains=doms_t,
                    dtype=dtype,
                    reads=reduction_reads(red),
                )
                if is_let:
                    cand.temp_name = alloc_temp(stmt.id, slot)
                    slot += 1
                    self.forced_hoisted_reductions[(stmt.id, id(red))] = cand.temp_name
                pending.append(cand)

            written = stmt.assignee.array
            active = [cand for cand in active if written not in cand.reads]
            for cand in pending:
                if written not in cand.reads:
                    active.append(cand)

    def _copy_reused_renames(
        self,
        stmt_id: str,
        consumer_red: Reduction,
        owner_stmt_id: str,
        owner_red: Reduction,
    ) -> None:
        """Record a reused reduction's iname mapping from its owner's plan."""
        for c_red, o_red in zip(
            reductions_of(consumer_red), reductions_of(owner_red), strict=True
        ):
            o_rename = self.reduction_renames.get((owner_stmt_id, id(o_red)), {})
            o_chosen = tuple(o_rename.get(name, name) for name in o_red.inames)
            self.reduction_renames[stmt_id, id(c_red)] = {
                old: new
                for old, new in zip(c_red.inames, o_chosen, strict=True)
                if old != new
            }

    def reused_reduction(self, reduction: Reduction) -> str | None:
        """Temporary name if ``reduction`` reuses an earlier statement's hoisted sum."""
        if self.statement is None:
            return None
        entry = self.reused_reductions.get((self.statement, id(reduction)))
        if entry is None:
            return None
        temp_name = entry[2]
        self.used_shared_reductions.add(temp_name)
        return temp_name

    def note_forced_reduction(
        self, reduction: Reduction, lowered: LoopyReduction
    ) -> None:
        """Record a pre-assigned temporary name when ``reduction`` must be hoisted."""
        if self.statement is None:
            return
        temp_name = self.forced_hoisted_reductions.get(
            (self.statement, id(reduction))
        )
        if temp_name is not None:
            self.forced_loopy_sums[id(lowered)] = temp_name

    def _loops_left_out(self, stmt_id: str, domain: isl.Set) -> isl.Set:
        """A reduction's ``domain`` without the loops of its statement it ignores."""
        stmt = next(s for s in self.term.stmts if s.id == stmt_id)
        binders = self._binders.get(stmt_id)
        if binders is None:
            binders = {
                name
                for reduction in reductions_of(stmt.expr)
                for name in reduction.inames
            }
            self._binders[stmt_id] = binders
        binders = binders | self.extra_inames
        return _without_loops_ignored(
            domain,
            _domain_over(stmt.domain, stmt.inames),
            known={*self.term.sizes, *self.scalar_types, *binders},
        )

    def _plan_in(
        self,
        stmt_id: str,
        expr: Any,
        renaming: Mapping[str, str],
        owner: dict[str, str],
        seen: dict[tuple[str, ...], list[tuple[isl.Set, tuple[str, ...]]]],
        taken: set[str],
    ) -> None:
        """Plan the reductions of ``expr``, outermost first."""
        for reduction in _outermost_reductions(expr):
            reused = self.reused_reductions.get((stmt_id, id(reduction)))
            if reused is not None:
                owner_stmt_id, owner_red, _temp_name = reused
                self._copy_reused_renames(stmt_id, reduction, owner_stmt_id, owner_red)
                continue
            names = tuple(reduction.inames)
            domain = self._loops_left_out(
                stmt_id,
                _rename_params(_domain_over(reduction.domain, names), renaming),
            )
            known = seen.setdefault(names, [])
            chosen: tuple[str, ...] | None = None
            if all(owner.get(name, stmt_id) == stmt_id for name in names):
                for other, allocated in known:
                    if _same_set(domain, other):
                        chosen = allocated
                        break
                if chosen is None and not any(name in owner for name in names):
                    chosen = names
            else:
                # Binders another statement has: fresh ones, and the same fresh
                for other, allocated in known:
                    if allocated != names and _same_set(domain, other):
                        chosen = allocated
                        break
            if chosen is None:
                chosen = self._fresh_inames(names, taken)
            if not any(allocated == chosen for _other, allocated in known):
                known.append((domain, chosen))
            for name in chosen:
                owner.setdefault(name, stmt_id)
            rename = {
                old: new for old, new in zip(names, chosen, strict=True) if old != new
            }
            self.reduction_renames[stmt_id, id(reduction)] = rename
            self.reduction_domains[stmt_id, id(reduction)] = _domain_over(
                domain, chosen
            )
            self.extra_inames.update(chosen)
            self._plan_in(
                stmt_id, reduction.body, {**renaming, **rename}, owner, seen, taken
            )

    @staticmethod
    def _fresh_inames(names: Sequence[str], taken: set[str]) -> tuple[str, ...]:
        """Fresh loopy inames for a reduction whose binders are already spoken for."""
        out: list[str] = []
        for stem in names:
            suffix = 0
            candidate = f"{stem}_{suffix}"
            while candidate in taken:
                suffix += 1
                candidate = f"{stem}_{suffix}"
            taken.add(candidate)
            out.append(candidate)
        return tuple(out)

    def reduction_rename(
        self, reduction: Reduction, statement: str | None = None
    ) -> dict[str, str]:
        """How this reduction's binders were renamed, if they were."""
        key = (self.statement if statement is None else statement, id(reduction))
        return self.reduction_renames.get(key, {})

    def push_renaming(self, renaming: Mapping[str, str]) -> None:
        """Rename these variables while the reduction's body is lowered."""
        self._renames.append(dict(renaming))

    def pop_renaming(self) -> None:
        """Close the innermost renaming."""
        self._renames.pop()

    def rename(self, name: str) -> str:
        """The loopy name of a variable, innermost renaming first."""
        for renaming in reversed(self._renames):
            if name in renaming:
                return renaming[name]
        return name


    def add_reduction_domain(
        self, reduction: Reduction, inames: Sequence[str] | None = None
    ) -> None:
        """Record a reduction's iteration domain as a domain of the kernel."""
        planned = self.reduction_domains.get((self.statement, id(reduction)))
        if planned is not None:
            self.extra_domains.append(planned)
            return
        names = tuple(reduction.inames) if inames is None else tuple(inames)
        self.extra_domains.append(_domain_over(reduction.domain, names))

    def add_binder_domains(self, binders: Sequence[Any]) -> None:
        """Record domains for a lanky ``Sum`` the tracer did not convert."""
        for binder, domain in binders:
            size = getattr(domain, "bound", getattr(domain, "size", None))
            if size is None:
                raise LoweringError(
                    f"the binder {binder} of a lanky sum has no size to build a "
                    "domain from; trace the kernel so the reduction carries one"
                )
            from loopty.ir.idx import to_set

            self.extra_domains.append(to_set((size,), names=(binder.name,)))


def _storage_plan(
    term: Term, layouts: Mapping[str, str | Layout] | None
) -> dict[str, str | Layout]:
    """Each domain array's layout, with scheduled choices overriding declarations."""
    arrays = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    plan = {
        name: typ.layout or "box"
        for name, typ in arrays.items()
        if typ.domain is not None
    }
    made = {name: typ for name, typ in term.temporaries if typ.domain is not None}
    plan.update((name, typ.layout or "box") for name, typ in made.items())
    for name, storage in (*term.temporary_storage, *(layouts or {}).items()):
        if name not in plan:
            raise LoweringError(
                f"{name} is not an array over a Where, Sigma or union domain of "
                f"{term.name}, so it has no layout to choose; a dense or ragged "
                "array is stored one way"
            )
        declared = (made[name] if name in made else arrays[name]).layout
        if declared is not None:
            if storage is not declared:
                raise LoweringError(
                    f"{name} declares storage through "
                    f"{declared.name} in its type"
                )
            continue
        if storage not in STORAGES:
            raise LoweringError(
                f"an array over a domain is stored "
                f"{' or '.join(map(repr, STORAGES))}, not {storage!r}"
            )
        plan[name] = storage
    return plan


def box_is_shape(domain: Any) -> bool:
    """Whether a single domain stored boxed is an array of the box's shape."""
    return not isinstance(domain, Union) and all(domain.extents_never_negative())


def _refuse_packed_without_interval_rows(term: Term, builder: _Builder) -> None:
    """Refuse a packed array whose domain has a row that is not an interval."""
    for name, storage in builder.storage.items():
        if storage != "packed":
            continue
        domain = builder.arr_types[name].domain
        pieces = domain.pieces if isinstance(domain, Union) else (domain,)
        for piece in pieces:
            if piece.rows_are_intervals():
                continue
            raise LoweringError(
                f"{name} of {term.name} is stored packed, a row at a time from "
                f"its first column, and a row of {piece} is not an interval "
                "for every size: a constraint with a remainder or a floor "
                "division skips columns inside a row. Store it boxed."
            )


def _volume(extents: Sequence[Any]) -> Any:
    """The number of cells of a box, folded where the extents are integers."""
    total: Any = 1
    for extent in extents:
        if isinstance(total, int) and isinstance(extent, int):
            total *= extent
        elif isinstance(total, int) and total == 1:
            total = extent
        else:
            total = prim.Product((total, extent))
    return total


def _plus(left: Any, right: Any) -> Any:
    """``left + right``, folded where either is the integer ``0``."""
    if isinstance(left, int) and left == 0:
        return right
    if isinstance(right, int) and right == 0:
        return left
    if isinstance(left, int) and isinstance(right, int):
        return left + right
    return prim.Sum((left, right))


def _total(terms: Iterator[Any] | Sequence[Any]) -> Any:
    """The sum of ``terms``, folded as :func:`_plus` folds."""
    out: Any = 0
    for term in terms:
        out = _plus(out, term)
    return out


def _plus_one(size: Any) -> Any:
    """``size + 1``, folded when the size is an integer literal."""
    if isinstance(size, int):
        return size + 1
    return prim.Sum((_plain(size), 1))


def _plain(expr: Any) -> Any:
    """A size expression rebuilt out of plain pymbolic nodes."""
    if isinstance(expr, int):
        return expr
    return ExpressionLowerer(_NullBuilder())(expr)


class _NullBuilder:
    """A builder for expressions that cannot contain array references."""

    #: A size expression is an integer, which numpy and C compute alike.
    promotion = None

    def access(self, name: str, indices: tuple[Any, ...]) -> prim.Expression:
        variable = prim.Variable(name)
        return prim.Subscript(variable, indices) if indices else variable

    def rename(self, name: str) -> str:
        return name

    def reduction_rename(
        self, reduction: Reduction, statement: str | None = None
    ) -> dict[str, str]:
        return {}

    def reused_reduction(self, reduction: Reduction) -> str | None:
        return None

    def note_forced_reduction(
        self, reduction: Reduction, lowered: LoopyReduction
    ) -> None:
        return None

    def add_reduction_domain(
        self, reduction: Reduction, inames: Sequence[str] | None = None
    ) -> None:
        raise LoweringError("a size expression may not contain a reduction")

    def add_binder_domains(self, binders: Sequence[Any]) -> None:
        raise LoweringError("a size expression may not contain a reduction")


def _domain_over(domain: isl.Set, inames: Sequence[str]) -> isl.Set:
    """``domain`` with its set dimensions named exactly ``inames``."""
    n_dim = domain.dim(isl.dim_type.set)
    n_inames = len(inames)
    if n_dim < n_inames:
        raise LoweringError(
            f"domain {domain} has {n_dim} dimensions but {n_inames} inames"
        )
    if n_dim > n_inames:
        extra = n_dim - n_inames
        domain = domain.move_dims(isl.dim_type.param, 0, isl.dim_type.set, 0, extra)
    for k, iname in enumerate(inames):
        domain = domain.set_dim_name(isl.dim_type.set, k, iname)
    return check_names(domain, f"a domain over {', '.join(inames)}")


def _rename_params(domain: isl.Set, renaming: Mapping[str, str]) -> isl.Set:
    """``domain`` with each parameter ``renaming`` names renamed."""
    params = set(_domain_params(domain))
    wanted = {old: new for old, new in renaming.items() if old in params}
    if not wanted:
        return domain
    return rename(domain, wanted, what="a nested sum's domain, its binders renamed")


def _without_loops_ignored(
    domain: isl.Set, nest: isl.Set, known: set[str] | frozenset[str]
) -> isl.Set:
    """``domain``, a sum's, with the loops its points do not depend on left out."""
    loops = set(nest.get_var_names(isl.dim_type.set))
    named = set(_domain_params(domain))
    present = named & loops
    if not present or not named - loops <= set(known):
        return domain
    # the nest, its loops as parameters: the points the sum runs at
    context = nest.move_dims(
        isl.dim_type.param,
        nest.dim(isl.dim_type.param),
        isl.dim_type.set,
        0,
        nest.dim(isl.dim_type.set),
    ).params()
    if context.is_empty():
        return domain
    simpler = domain.gist_params(context)
    ignored = {name for name in present if not _names_param(simpler, name)}
    if not ignored:
        return domain
    # gist states the result over the context's parameters too; a loop left
    kept = named - ignored
    for name in _domain_params(simpler):
        if name in kept:
            continue
        if _names_param(simpler, name):  # pragma: no cover - gist added a bound
            return domain
        simpler = simpler.remove_dims(
            isl.dim_type.param, simpler.find_dim_by_name(isl.dim_type.param, name), 1
        )
    same = _same_set(
        simpler.align_params(domain.get_space()).intersect_params(context),
        domain.intersect_params(context),
    )
    if not same or (domain.is_bounded() and not simpler.is_bounded()):
        return domain  # pragma: no cover - gist is that set within the context
    return check_names(simpler, "a sum's domain, with the loops it ignores left out")


def guarded_on_its_loops(stmt: Stmt, scalars: Collection[str]) -> bool:
    """Whether the kernel runs ``stmt`` over its loops, its guard a predicate."""
    if not stmt.path or stmt.guard is None or stmt.loop_domain is None:
        return False
    return any(
        _names_param(stmt.domain, name) and not _names_param(stmt.loop_domain, name)
        for name in scalars
    )


def _names_param(domain: isl.Set, name: str) -> bool:
    """Does a constraint of ``domain`` name its parameter ``name``?"""
    position = domain.find_dim_by_name(isl.dim_type.param, name)
    return position >= 0 and domain.involves_dims(isl.dim_type.param, position, 1)


def _outermost_reductions(expr: Any) -> tuple[Reduction, ...]:
    """The reductions of ``expr`` that no other reduction in it encloses."""
    if isinstance(expr, Reduction):
        return (expr,)
    return tuple(
        reduction
        for child in _children(expr)
        for reduction in _outermost_reductions(child)
    )


def _domain_params(domain: isl.Set) -> tuple[str, ...]:
    """Parameter names of an isl set."""
    return tuple(domain.get_var_names(isl.dim_type.param))


def _forget_params(domain: isl.Set, params: Sequence[str]) -> isl.Set:
    """Drop ``params`` from a set, existentially, then remove the dimensions."""
    for param in params:
        position = domain.find_dim_by_name(isl.dim_type.param, param)
        if position < 0:
            continue
        domain = domain.eliminate(isl.dim_type.param, position, 1)
        domain = domain.project_out(isl.dim_type.param, position, 1)
    return domain


def _shared_loops(stmt: Stmt, other: Stmt) -> int:
    """How many loops, outermost first, two statements have in common."""
    shared = 0
    for mine, theirs in zip(stmt.inames, other.inames, strict=False):
        if mine != theirs:
            break
        shared += 1
    return shared


def _ragged_rows(
    stmt: Stmt, ragged_bounds: Mapping[str, tuple[str, str]]
) -> dict[str, int]:
    """The ragged row lengths bounding ``stmt``, each with its row's position."""
    inames = tuple(stmt.inames)
    params = set(_domain_params(_domain_over(stmt.domain, inames)))
    return {
        param: inames.index(row)
        for param, (_counts, row) in ragged_bounds.items()
        if param in params and row in inames
    }


def _depth_cuts(
    term: Term, ragged_bounds: Mapping[str, tuple[str, str]] | None = None
) -> dict[str, frozenset[int]]:
    """Where each statement's domain is cut so that every loop is defined once."""
    cuts: dict[str, set[int]] = {stmt.id: set() for stmt in term.stmts}
    for stmt in term.stmts:
        for other in term.stmts:
            if other is stmt:
                continue
            shared = _shared_loops(stmt, other)
            if 0 < shared < len(stmt.inames):
                cuts[stmt.id].add(shared - 1)
        rows = _ragged_rows(stmt, ragged_bounds or {})
        if rows and max(rows.values()) < len(stmt.inames) - 1:
            cuts[stmt.id].add(max(rows.values()))
        if rows:
            full = _domain_over(stmt.domain, stmt.inames)
            for param, row in rows.items():
                if row + 2 >= len(stmt.inames):
                    continue
                position = full.find_dim_by_name(isl.dim_type.param, param)
                first_bound = next(
                    (
                        axis
                        for axis in range(row + 1, len(stmt.inames))
                        if bounds_dimension(full, axis, position)
                    ),
                    None,
                )
                if first_bound is not None and first_bound > row + 1:
                    # The intervening dense axes can launch from their own
                    # range. Only the fiber needs the per-row scalar.
                    cuts[stmt.id].update((row, first_bound - 1))
    changed = True
    while changed:
        changed = False
        for stmt in term.stmts:
            for other in term.stmts:
                if other is stmt:
                    continue
                shared = _shared_loops(stmt, other)
                for cut in sorted(cuts[stmt.id]):
                    if cut < shared and cut < len(other.inames) - 1:
                        if cut not in cuts[other.id]:
                            cuts[other.id].add(cut)
                            changed = True
    return {key: frozenset(value) for key, value in cuts.items()}


def _outer_part(domain: isl.Set, keep: int, exactly: bool = False) -> isl.Set:
    """``domain`` over its first ``keep`` dimensions: the loops outside the rest.

    It keeps the constraints on those loops alone, unless ``exactly`` is asked.
    """
    total = domain.dim(isl.dim_type.set)
    if keep >= total:
        return domain
    inner = total - keep
    if exactly:
        return domain.project_out(isl.dim_type.set, keep, inner)
    dropped = (
        domain.drop_constraints_involving_dims(isl.dim_type.set, keep, inner)
        .project_out(isl.dim_type.set, keep, inner)
        .drop_constraints_not_involving_dims(isl.dim_type.set, 0, keep)
    )
    if dropped.is_bounded():
        return dropped
    return domain.project_out(isl.dim_type.set, keep, inner)


def _statement_domains(
    stmt: Stmt,
    ragged_bounds: Mapping[str, tuple[str, str]],
    cuts: frozenset[int] = frozenset(),
    exactly: bool = False,
) -> list[isl.Set]:
    """The domains a statement contributes, one per stretch of its loop nest."""
    inames = tuple(stmt.inames)
    full = _domain_over(stmt.domain, inames)
    params = set(_domain_params(full))
    present = [p for p in ragged_bounds if p in params]
    rows = _ragged_rows(stmt, ragged_bounds)
    positions = set(cuts)
    if rows:
        positions.add(max(rows.values()))
    ends = sorted(p for p in positions if 0 <= p < len(inames) - 1)
    if not ends:
        return [full]

    out: list[isl.Set] = []
    start = 0
    for end in ends:
        stretch = _outer_part(full, end + 1, exactly)
        # A row length whose row is not one of these loops at all is forgotten
        # too: no loop around this statement assigns it.
        stretch = _forget_params(
            stretch, [
                param for param in present
                if rows.get(param, start) >= start or not _names_param(stretch, param)
            ],
        )
        out.append(_domain_over(stretch, inames[start : end + 1]))
        start = end + 1
    out.append(_domain_over(full, inames[start:]))
    return out


def _gist_against_outer(
    inner: isl.Set,
    outer_domains: Sequence[isl.Set],
    keep_params: Collection[str] = (),
) -> isl.Set:
    """Drop constraints from ``inner`` already implied by ``outer_domains``, and r..."""
    if inner.is_empty():
        return inner
    outer_inames: list[str] = []
    context: isl.Set | None = None
    for dom in outer_domains:
        if dom.is_empty():
            return inner
        names = list(dom.get_var_names(isl.dim_type.set))
        outer_inames.extend(names)
        as_param = dom.move_dims(
            isl.dim_type.param,
            dom.dim(isl.dim_type.param),
            isl.dim_type.set,
            0,
            dom.dim(isl.dim_type.set),
        ).params()
        if context is None:
            context = as_param
        else:
            context = context.align_params(as_param.get_space()).intersect(
                as_param.align_params(context.get_space())
            )
    if context is None or context.is_empty():
        return inner
    context = context.align_params(inner.get_space())
    gisted = inner.align_params(context.get_space()).gist_params(context)
    keep = set(keep_params)
    # Only detach as an independent root domain when every outer iname is unused
    if outer_inames and all(
        name not in keep and not _names_param(gisted, name) for name in outer_inames
    ):
        unused = [
            name
            for name in outer_inames
            if gisted.find_dim_by_name(isl.dim_type.param, name) >= 0
        ]
        if unused:
            gisted = _forget_params(gisted, unused)
    return gisted


def _detach_branching_domains(
    domains: list[isl.Set],
    insns: Sequence[Any],
    keep_params: Collection[str] = (),
) -> list[isl.Set]:
    """Detach independent inner domains only when an instruction branches the tree."""
    if len(domains) < 2:
        return domains
    inames_list = [set(d.get_var_names(isl.dim_type.set)) for d in domains]
    params_list = [set(d.get_var_names(isl.dim_type.param)) for d in domains]

    # Mirror Loopy's exact parent-per-domain rule on the already-nested list.
    parent: list[int | None] = [None] * len(domains)
    for k in range(len(domains)):
        p: int | None = None
        for i in range(k - 1, -1, -1):
            if inames_list[i] & params_list[k]:
                p = i
                break
        parent[k] = p

    def ancestors(k: int) -> list[int]:
        path: list[int] = [k]
        cur = parent[k]
        while cur is not None and cur not in path:
            path.append(cur)
            cur = parent[cur]
        return path

    home: dict[str, int] = {}
    for idx, names in enumerate(inames_list):
        for name in names:
            home.setdefault(name, idx)

    branching: set[int] = set()
    for insn in insns:
        used_inames = set(insn.within_inames) | set(insn.reduction_inames())
        dom_idxs = {home[name] for name in used_inames if name in home}
        if len(dom_idxs) < 2:
            continue
        root_to_paths: dict[int, list[list[int]]] = {}
        for idx in dom_idxs:
            path = ancestors(idx)
            root_to_paths.setdefault(path[-1], []).append(path)
        for paths in root_to_paths.values():
            if len(paths) < 2:
                continue
            for i, pi in enumerate(paths):
                si = set(pi)
                for pj in paths[i + 1 :]:
                    sj = set(pj)
                    if not (si <= sj or sj <= si):
                        # Neither is an ancestor of the other: mark both
                        # diverging branches up to their lowest common ancestor.
                        for node in pi:
                            if node in sj:
                                break
                            branching.add(node)
                        for node in pj:
                            if node in si:
                                break
                            branching.add(node)

    if not branching:
        return domains

    ragged_params = set(keep_params)
    updated = list(domains)
    changed = False
    for idx in sorted(branching):
        if params_list[idx] & ragged_params:
            continue
        anc_idxs = ancestors(idx)[1:]
        if not anc_idxs:
            continue
        outer = [domains[a] for a in reversed(anc_idxs)]
        detached = _gist_against_outer(domains[idx], outer)
        if detached is not domains[idx] and (
            detached.get_var_names(isl.dim_type.param)
            != domains[idx].get_var_names(isl.dim_type.param)
            or not detached.align_params(domains[idx].get_space()).is_equal(
                domains[idx].align_params(detached.get_space())
            )
        ):
            updated[idx] = detached
            changed = True
    return _nest_domains(updated) if changed else domains


def _refuse_redefined_inames(domains: Sequence[isl.Set], term: Term) -> None:
    """Refuse a kernel in which two domains still define one loop."""
    defined: dict[str, isl.Set] = {}
    for domain in domains:
        for iname in domain.get_var_names(isl.dim_type.set):
            earlier = defined.setdefault(iname, domain)
            if earlier is domain:
                continue
            nests = {
                tuple(stmt.inames[: list(stmt.inames).index(iname) + 1])
                for stmt in term.stmts
                if iname in stmt.inames
            }
            if len(nests) == 1:
                users = ", ".join(
                    stmt.id for stmt in term.stmts if iname in stmt.inames
                )
                raise LoweringError(
                    f"{term.name} could not be lowered: the loop {iname}, which "
                    f"{users} share, came out of the lowering in two domains, "
                    f"{earlier} and {domain}, and loopy defines each loop in "
                    "one. This is a limit of loopty's lowering, which could not "
                    "cut the statements' domains alike, and not of the kernel; "
                    "moving the statements that differ into loops of their "
                    "own avoids it."
                )
            raise LoweringError(
                f"{term.name} uses the loop variable {iname} for two different "
                f"loops, whose domains {earlier} and {domain} cannot be one "
                "domain: loopy defines each loop variable once. Give one of "
                "the loops a name of its own."
            )


def _offset_dtype(target: str) -> np.dtype:
    """The type CSR ragged row offsets (``row_ptr``) are stored in.

    64-bit on C, OpenCL, and CUDA by default (#950) so ragged problems scale
    past ``2^31 - 1`` elements without wrapping; 32-bit on WebAssembly.
    """
    return np.dtype(np.int32 if target == "wasm" else np.int64)


def _count_dtype(target: str) -> np.dtype:
    """The type a row's length is kept in: a size's, as the target declares it."""
    return np.dtype(np.int32 if target == "wasm" else np.int64)


def _count_inits(
    term: Term, builder: _Builder, domains: Sequence[isl.Set]
) -> tuple[list[Any], dict[str, str], dict[str, frozenset[str]]]:
    """Instructions assigning the ragged bound parameters, their ids, and reads."""
    wanted: dict[str, str] = {}
    for domain in domains:
        for param in _domain_params(domain):
            wanted.setdefault(param, param)

    params = dict(term.params)
    insns: list[Any] = []
    ids: dict[str, str] = {}
    reads: dict[str, frozenset[str]] = {}
    for name in builder.arr_types:
        axis = builder.ragged_axis(name)
        if axis is None:
            continue
        counts = builder.counts_name(name)
        for stmt in term.stmts:
            for iname in stmt.inames:
                candidates = [
                    name
                    for name in builder.count_param_spellings(counts, iname)
                    if name in wanted
                ]
                if not candidates or candidates[0] in ids:
                    continue
                param = candidates[0]
                row = prim.Variable(iname)
                insn_id = f"{param}_init"
                if counts in params:
                    value: Any = prim.Subscript(prim.Variable(counts), (row,))
                    reads[insn_id] = frozenset({counts})
                else:
                    offsets = builder.offsets_for(name)
                    value = prim.Subscript(
                        prim.Variable(offsets), (row + 1,)
                    ) - prim.Subscript(prim.Variable(offsets), (row,))
                    reads[insn_id] = frozenset({offsets})
                enclosing = stmt.inames[: stmt.inames.index(iname) + 1]
                insns.append(
                    lp.Assignment(
                        assignee=prim.Variable(param),
                        expression=value,
                        id=insn_id,
                        within_inames=frozenset(enclosing),
                        # The row loop and the loops around it, and none that
                        within_inames_is_final=True,
                        temp_var_type=lp.Optional(_count_dtype(builder.target)),
                    )
                )
                ids[param] = insn_id
    from loopty.ir.trace import accesses_in

    for name, sites in builder.direct_bounds.items():
        site = sites[0]
        if any(other.inames != site.inames for other in sites[1:]):
            raise LoweringError(
                f"the bound {site.value} is read in different loop nests. "
                "Store the count once before the loops that share it"
            )
        if isinstance(site.value, FiberSelector):
            dtype = np.dtype(np.int64)
            value = prim.If(
                builder.expr(site.value.condition),
                _converted(builder.expr(site.value.then), dtype), dtype.type(-1),
            )
        else:
            dtype = builder.promotion.types(site.value)[1]
            if dtype is None or dtype.kind not in "iu":
                raise LoweringError(
                    f"the loop bound {site.value} must be a whole number"
                )
            value = builder.expr(site.value)
        guards = tuple(s.guard for s in sites)
        if all(guard is not None for guard in guards):
            conditions = tuple(builder.expr(guard) for guard in guards)
            value = prim.If(prim.LogicalOr(conditions), value, 0)
        insn_id = f"{name}_init"
        insns.append(lp.Assignment(
            assignee=prim.Variable(name), expression=value, id=insn_id,
            within_inames=frozenset(site.inames), within_inames_is_final=True,
            temp_var_type=lp.Optional(dtype),
        ))
        ids[name] = insn_id
        reads[insn_id] = frozenset(
            access.array for access in accesses_in((site.value, *guards))
        )
    return insns, ids, reads


def _loops_before_fiber(loops: isl.Set, param: str) -> int:
    """How many loops of a statement enclose the innermost loop ``param`` bounds."""
    index = loops.find_dim_by_name(isl.dim_type.param, param)
    total = loops.dim(isl.dim_type.set)
    if index < 0:
        return total
    bounded = [
        position
        for position in range(total)
        if bounds_dimension(loops, position, index)
    ]
    return bounded[-1] if bounded else total


def _refuse_bounds_rewritten_in_a_loop(
    term: Term,
    count_insns: Sequence[Any],
    count_params: Mapping[str, str],
    count_reads: Mapping[str, frozenset[str]],
    uses: Mapping[str, Sequence[tuple[Stmt, int]]],
    direct: Collection[str],
) -> None:
    """Refuse a row length that a loop inside its row would read stale."""
    rows = {insn.id: len(insn.within_inames) for insn in count_insns}
    families = set(counts_families(term))
    for count_id, users in uses.items():
        row = rows[count_id]
        # ``cnt[r]``, or ``off[r]`` and ``off[r + 1]`` when the counts are not
        # a parameter (see _count_inits).
        for writer in term.stmts:
            source = writer.assignee.array
            if source not in count_reads[count_id]:
                continue
            shifts = (0,) if source in families else (0, 1)
            for user, fiber in users:
                shared = 0
                for mine, theirs in zip(user.inames, writer.inames, strict=False):
                    if mine != theirs:
                        break
                    shared += 1
                if min(shared, fiber) <= row:
                    continue
                if count_params[count_id] not in direct and not _writes_its_row(
                    writer, row, shifts
                ):
                    continue
                loop = user.inames[row]
                raise LoweringError(
                    f"the statement {_said(term, user.id)} is bounded by the row "
                    f"length {count_params[count_id]}, which is computed from "
                    f"{source} once per row, before the loop over {loop}; "
                    f"{_said(term, writer.id)} rewrites that row's {source} inside "
                    "that loop, so from its second iteration on it would see the "
                    "old length "
                    "where the body reads the new one. Rewrite it outside the "
                    f"loop over {loop}, or in a kernel of its own."
                )


def _writes_its_row(writer: Stmt, row: int, shifts: Sequence[int]) -> bool:
    """Can ``writer`` write a cell its own row's length is read from?"""
    indices = tuple(writer.assignee.indices)
    if len(indices) != 1:
        return True
    written = access_relation(writer.inames, writer.domain, indices)
    source = ", ".join(writer.inames)
    iname = writer.inames[row - 1]
    for shift in shifts:
        cell = isl.Map(f"{{ [{source}] -> [{iname} + {shift}] }}")
        cell = cell.align_params(written.get_space())
        if not written.align_params(cell.get_space()).intersect(cell).is_empty():
            return True
    return False


@declining()
def lower_generic(
    term: Term,
    target: str = "c",
    layouts: Mapping[str, str | Layout] | None = None,
    *,
    fast_math: bool = False,
    math_policy: Any = None,
) -> Lowering:
    """Lower ``term``, keeping the map from term statements to instructions."""
    _refuse_free_name_sorts(term)
    _refuse_colliding_ids(term)
    if term.evaluations:
        from lanky.ledger import Status

        from loopty.verify.oracle import IslOracle
        from loopty.verify.typing import evaluation_bounds

        oracle = IslOracle()
        for fact in evaluation_bounds(term):
            answer = oracle.establish(fact) or fact
            if answer.status not in (Status.DECIDED, Status.PROVED):
                raise LoweringError(
                    f"the unused condition at {fact.where} still evaluates its "
                    f"array reads. {fact.statement} is {answer.status.value}. "
                    "Guard the index before reading it"
                )
    from loopty.backends.fast_math import (
        MathPolicy,
        c_compiler_flags,
        fp_contract_pragma,
        math_policy_for,
    )

    base_contraction = allows_contraction(term)
    base_policy = math_policy_for(term, target=target or "c")
    explicit_policy: MathPolicy | None = None
    if math_policy is not None or fast_math:
        if math_policy is not None:
            if not isinstance(math_policy, MathPolicy):
                raise TypeError(
                    "math_policy must be a MathPolicy or None, "
                    f"got {type(math_policy).__name__}"
                )
            # Exact outputs never enable unsafe FMA or fast-math lowering.
            if base_policy.exactness == "exact":
                explicit_policy = base_policy
            else:
                explicit_policy = math_policy_for(math_policy, target=target or "c")
        else:
            explicit_policy = base_policy
    effective_fast_math = (
        explicit_policy.fast_transcendentals if explicit_policy is not None else False
    )

    builder = _Builder(term, target, layouts, fast_math=effective_fast_math)
    _refuse_packed_without_interval_rows(term, builder)
    _refuse_bounds_over_reduction_binders(term, builder)
    builder.plan_reductions()
    expr = builder.expr
    ragged_bounds = {
        **builder.ragged_bound_params,
        **{name: ("", sites[0].inames[-1])
           for name, sites in builder.direct_bounds.items() if sites[0].inames},
    }

    domains: list[isl.Set] = []
    insns: list[Any] = []
    insn_ids: dict[str, str] = {}
    writes_before: dict[str, list[str]] = {}
    reads_before: dict[str, list[str]] = {}

    #: The domains each statement contributed, kept so that a statement whose
    own_domains: dict[str, list[isl.Set]] = {}
    #: Unguarded loop-nest stretches per tuple of inames, when ``stmt.loop_domain``
    #: is available (used by :func:`_widen_outer_guarded_domains`, #924).
    unguarded_domains: dict[tuple[str, ...], list[isl.Set]] = {}
    #: The same loops with every bound their statements give them.
    exact_domains: list[isl.Set] = []
    #: Each instruction that computes a sum of a statement once, before it
    sum_statements: dict[str, str] = {}
    #: Instruction id that computes each hoisted shared reduction temporary.
    sum_insn_of_temp: dict[str, str] = {}
    cuts = _depth_cuts(term, ragged_bounds)

    for stmt in term.stmts:
        if not isinstance(stmt, Stmt):  # pragma: no cover - defensive
            raise LoweringError(f"not a statement: {stmt!r}")
        # A scalar introduced by a guard can be far outside the array's
        loop_stmt = stmt
        # So is a guard on a row's length (val.dom[r].size > 0), which the
        if guarded_on_its_loops(stmt, {*builder.scalar_types, *builder.row_lengths}):
            loop_stmt = dataclasses.replace(stmt, domain=stmt.loop_domain)
        mine = _statement_domains(loop_stmt, ragged_bounds, cuts[stmt.id])
        target_name = stmt.assignee.array
        target_type = builder.arr_types.get(target_name)
        zeroes_union = (
            stmt.id == f"{target_name}.zeros" and target_type is not None
            and isinstance(target_type.domain, Union)
        )
        own_domains[_sanitize(stmt.id)] = list(mine)
        if stmt.guard is not None and stmt.loop_domain is not None and cuts[stmt.id]:
            unguarded_stretches = _statement_domains(
                dataclasses.replace(stmt, domain=stmt.loop_domain),
                ragged_bounds,
                cuts[stmt.id],
            )
        else:
            unguarded_stretches = mine
        for stretch in unguarded_stretches:
            unguarded_domains.setdefault(
                tuple(stretch.get_var_names(isl.dim_type.set)), []
            ).append(stretch)
        exact_domains += _statement_domains(
            loop_stmt, ragged_bounds, cuts[stmt.id], exactly=True
        )
        if zeroes_union:
            # Independently sized pieces need not form one convex loop.
            for points in mine:
                loop = points
                if points.n_basic_set() > 1:
                    for size in target_type.domain.extent_names():
                        pos = loop.find_dim_by_name(isl.dim_type.param, size)
                        if pos >= 0:
                            loop = loop.lower_bound_val(isl.dim_type.param, pos, 0)
                    loop = _single_basic_set_hull(loop)
                domains.append(loop)
        else:
            domains.extend(mine)

        if stmt.kind not in ("assign", "accumulate"):
            raise LoweringError(
                f"statement {stmt.id} has kind {stmt.kind!r}; "
                "expected 'assign' or 'accumulate'"
            )
        if stmt.kind == "accumulate" and not _reads_assignee(stmt):
            raise LoweringError(
                f"statement {stmt.id} has kind 'accumulate' but its expression "
                f"does not read {_render(stmt.assignee)}. An accumulating "
                "statement records the complete right-hand side, so "
                "'y[r] += t' is Stmt(assignee=y[r], expr=y[r] + t); see "
                "loopty.ir.term.Stmt. Write the whole right-hand side, or use "
                "kind='assign'."
            )
        # A reduction's plan is looked up by the statement it is lowered in;
        # see _Builder.plan_reductions.
        builder.statement = stmt.id
        builder.used_shared_reductions.clear()
        builder.forced_loopy_sums.clear()
        builder.pending_argexts.clear()
        builder.argext_inames.clear()
        if zeroes_union:
            # The compiler-generated initialization visits all pieces in one
            # logical statement. Each piece has its own base and row table.
            piece, *rest = (expr(index) for index in stmt.assignee.indices)
            addresses = [
                builder.domain_access(
                    target_name, target_type, (p, *rest)
                ).index_tuple[0]
                for p in range(len(target_type.domain.pieces))
            ]
            address = addresses[-1]
            for p in reversed(range(len(addresses) - 1)):
                address = prim.If(
                    prim.Comparison(piece, "==", p), addresses[p], address
                )
            assignee = prim.Subscript(prim.Variable(target_name), address)
        else:
            assignee = expr(stmt.assignee)
        if stmt.lets:
            let_term_key = _Keys()
            let_keys: dict[int, int] = {}
            for idx, item in enumerate(stmt.lets):
                let_keys.setdefault(let_term_key(item), idx)
            expr.start_lets(let_term_key, let_keys)
            try:
                body = expr(stmt.expr)
            finally:
                captured_lets = expr.finish_lets()
        else:
            captured_lets = []
            body = expr(stmt.expr)

        # What this statement reads, from the one collector every rule uses:
        read_arrays = {
            array
            for array, _indices, kind, _inames, _domain in statement_accesses(
                stmt, term
            )
            if kind in ("read", "acc")
        }
        written = stmt.assignee.array

        # Order the statements by their data: a statement runs after every
        depends: set[str] = set()
        for array in read_arrays:
            depends.update(writes_before.get(array, ()))
        depends.update(writes_before.get(written, ()))
        depends.update(reads_before.get(written, ()))

        insn_id = _sanitize(stmt.id)
        insn_ids[stmt.id] = insn_id
        predicates = frozenset()
        if stmt.guard is not None:
            condition = expr.condition(stmt.guard)
            if written in _names_in(condition):
                from lanky.terms import render

                cell = render(
                    prim.Subscript(prim.Variable(written), stmt.assignee.indices)
                )
                text = stmt.text or f"{cell} = {render(stmt.expr)}"
                raise LoweringError(
                    f"{text} at {stmt.where}: its guard {render(stmt.guard)} "
                    f"reads {written}, the array this statement writes. "
                    f"For an in-bounds cell, write {cell} = "
                    f"({render(stmt.expr)} if {render(stmt.guard)} else {cell}). "
                    "For a conditional address, save the guard in a separate array"
                )
            predicates = frozenset([condition])
        for temp_name in builder.used_shared_reductions:
            owner_sum_id = sum_insn_of_temp.get(temp_name)
            if owner_sum_id is not None:
                depends.add(owner_sum_id)
        sums, body = _shared_sums(
            body,
            f"sum_{insn_id}",
            builder,
            forced=builder.forced_loopy_sums or None,
        )
        if captured_lets:
            if sums:
                sum_key = _Keys()
                sum_names = {
                    sum_key(reduction): name for name, reduction, _where in sums
                }
                sum_mapper = _SumsByName(sum_names, sum_key)
                captured_lets = [sum_mapper(item) for item in captured_lets]
            builder.statement_lets[insn_id] = captured_lets
        # The sums wait for what the statement waits for, and not for one
        before = frozenset(depends)
        argext_done: dict[str, str] = {}
        for position, (
            arg_op,
            j_name,
            nested_outer,
            arg_body,
            val_dtype,
            best_idx_name,
            best_val_name,
            cur_val_name,
            take_name,
        ) in enumerate(builder.pending_argexts):
            outer_set = frozenset((*stmt.inames, *nested_outer))
            inner_set = frozenset((*outer_set, j_name))
            prefix = f"{insn_id}_arg{position}"
            init_idx_id = f"{prefix}_init_idx"
            init_val_id = f"{prefix}_init_val"
            eval_id = f"{prefix}_eval"
            cmp_id = f"{prefix}_cmp"
            upd_val_id = f"{prefix}_upd_val"
            upd_idx_id = f"{prefix}_upd_idx"
            inner_deps = set(before)
            for name in _names_in(arg_body):
                if name in argext_done:
                    inner_deps.add(argext_done[name])
            op_cmp = "<" if arg_op == "argmin" else ">"
            arg_insns = [
                lp.Assignment(
                    assignee=prim.Variable(best_idx_name),
                    expression=np.int64(-1),
                    id=init_idx_id,
                    within_inames=outer_set,
                    within_inames_is_final=True,
                    depends_on=before,
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(best_val_name),
                    expression=val_dtype.type(0),
                    id=init_val_id,
                    within_inames=outer_set,
                    within_inames_is_final=True,
                    depends_on=before,
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(cur_val_name),
                    expression=arg_body,
                    id=eval_id,
                    within_inames=inner_set,
                    within_inames_is_final=True,
                    depends_on=frozenset(inner_deps | {init_idx_id, init_val_id}),
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(take_name),
                    expression=prim.If(
                        prim.LogicalOr(
                            (
                                prim.Comparison(
                                    prim.Variable(best_idx_name), "<", np.int64(0)
                                ),
                                prim.Comparison(
                                    prim.Variable(cur_val_name),
                                    op_cmp,
                                    prim.Variable(best_val_name),
                                ),
                            )
                        ),
                        np.int32(1),
                        np.int32(0),
                    ),
                    id=cmp_id,
                    within_inames=inner_set,
                    within_inames_is_final=True,
                    depends_on=frozenset({eval_id}),
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(best_val_name),
                    expression=prim.If(
                        prim.Comparison(prim.Variable(take_name), "!=", np.int32(0)),
                        prim.Variable(cur_val_name),
                        prim.Variable(best_val_name),
                    ),
                    id=upd_val_id,
                    within_inames=inner_set,
                    within_inames_is_final=True,
                    depends_on=frozenset({cmp_id}),
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
                lp.Assignment(
                    assignee=prim.Variable(best_idx_name),
                    expression=prim.If(
                        prim.Comparison(prim.Variable(take_name), "!=", np.int32(0)),
                        _converted(prim.Variable(j_name), np.dtype(np.int64)),
                        prim.Variable(best_idx_name),
                    ),
                    id=upd_idx_id,
                    within_inames=inner_set,
                    within_inames_is_final=True,
                    depends_on=frozenset({cmp_id, upd_val_id}),
                    depends_on_is_final=True,
                    predicates=predicates,
                ),
            ]
            insns.extend(arg_insns)
            for arg_insn in arg_insns:
                own_domains[arg_insn.id] = own_domains[_sanitize(stmt.id)]
                sum_statements[arg_insn.id] = stmt.id
            for array in _arrays_read_in_loopy_expr(arg_body, builder):
                reads_before.setdefault(array, []).append(eval_id)
            argext_done[best_idx_name] = upd_idx_id
            depends.add(upd_idx_id)
        for position, (name, reduction, where) in enumerate(sums):
            sum_id = f"{insn_id}_sum{position}"
            insns.append(
                lp.Assignment(
                    assignee=prim.Variable(name),
                    expression=reduction,
                    id=sum_id,
                    within_inames=frozenset(stmt.inames),
                    within_inames_is_final=True,
                    depends_on=before,
                    depends_on_is_final=True,
                    predicates=(
                        predicates if where is None else predicates | {where}
                    ),
                )
            )
            own_domains[sum_id] = own_domains[_sanitize(stmt.id)]
            sum_statements[sum_id] = stmt.id
            sum_insn_of_temp[name] = sum_id
            for array in _arrays_read_in_loopy_expr(reduction, builder):
                reads_before.setdefault(array, []).append(sum_id)
            depends.add(sum_id)
        insns.append(
            lp.Assignment(
                assignee=assignee,
                expression=body,
                id=insn_id,
                within_inames=frozenset(stmt.inames),
                # Final too: these are every loop around the statement, and no
                within_inames_is_final=True,
                depends_on=frozenset(depends),
                # Final, so that loopy adds nothing to it. Its single-writer
                depends_on_is_final=True,
                predicates=predicates,
            )
        )
        for array in read_arrays:
            reads_before.setdefault(array, []).append(insn_id)
        writes_before.setdefault(written, []).append(insn_id)

    domains.extend(builder.extra_domains)

    count_insns, count_ids, count_reads = _count_inits(term, builder, domains)
    statement_of = {insn_id: stmt_id for stmt_id, insn_id in insn_ids.items()}
    for param, count_id in count_ids.items():
        if count_id in statement_of:
            raise LoweringError(
                f"statement {statement_of[count_id]!r} of {term.name} is "
                f"lowered as the instruction {count_id!r}, which is the id of "
                f"the instruction that computes the row length {param}, and "
                "loopy needs one instruction per id: give the statement "
                "another id"
            )
    if count_insns:
        # A bound's instruction is ordered by the same rule as the statements,
        by_id = {insn.id: insn for insn in insns}
        count_params = {count_id: param for param, count_id in count_ids.items()}
        count_depends: dict[str, frozenset[str]] = {}
        first_use: dict[str, str] = {}
        rewritten: dict[str, str] = {}
        writers: dict[str, list[str]] = {}
        uses: dict[str, list[tuple[Stmt, int]]] = {}
        for stmt in term.stmts:
            insn = by_id[insn_ids[stmt.id]]
            loops = _domain_over(stmt.domain, stmt.inames)
            nest = (
                loops
                if stmt.loop_domain is None
                else _domain_over(stmt.loop_domain, stmt.inames)
            )
            needed = {
                count_ids[param]
                for param in _domain_params(loops)
                if param in count_ids
            }
            for count_id in needed:
                uses.setdefault(count_id, []).append(
                    (stmt, _loops_before_fiber(nest, count_params[count_id]))
                )
            for reduction in reductions_of(stmt.expr):
                for param in _domain_params(reduction.domain):
                    if param in count_ids:
                        needed.add(count_ids[param])
                        # A sum is evaluated inside every loop of its statement.
                        uses.setdefault(count_ids[param], []).append(
                            (stmt, len(stmt.inames))
                        )
            stale = sorted(needed & rewritten.keys())
            if stale:
                count_id = stale[0]
                source = next(
                    stmt.assignee.array for stmt in term.stmts
                    if stmt.id == rewritten[count_id]
                )
                raise LoweringError(
                    f"the statement {_said(term, stmt.id)} is bounded by the row "
                    f"length {count_params[count_id]}, which is computed from "
                    f"{source} once, where {_said(term, first_use[count_id])} first "
                    f"needs it; {_said(term, rewritten[count_id])} rewrites {source} "
                    "before it runs, so it would see the old length. Rewrite "
                    f"{source} after the last statement bounded by it, or in a "
                    "kernel of its own."
                )
            for count_id in needed - count_depends.keys():
                count_depends[count_id] = frozenset(
                    writer for name in count_reads[count_id]
                    for writer in writers.get(name, ())
                )
                first_use[count_id] = stmt.id
            written = stmt.assignee.array
            overwrites = {
                count_id
                for count_id in count_depends
                if written in count_reads[count_id]
            }
            for count_id in overwrites:
                rewritten.setdefault(count_id, stmt.id)
            needed |= overwrites
            if needed:
                by_id[insn.id] = insn.copy(depends_on=insn.depends_on | needed)
                for sum_id, owner_id in sum_statements.items():
                    if owner_id == stmt.id and sum_id in by_id:
                        by_id[sum_id] = by_id[sum_id].copy(
                            depends_on=by_id[sum_id].depends_on | needed
                        )
            writers.setdefault(written, []).append(insn.id)
        _refuse_bounds_rewritten_in_a_loop(
            term, count_insns, count_params, count_reads, uses, builder.direct_bounds
        )
        insns = [by_id[insn.id] for insn in insns]
        # A bound no statement needs keeps the heuristic, as before.
        count_insns = [
            insn.copy(depends_on=count_depends[insn.id], depends_on_is_final=True)
            if insn.id in count_depends
            else insn
            for insn in count_insns
        ]
        insns = count_insns + insns

    insns = _hoist_lets(insns, term, builder, insn_ids, own_domains, sum_statements)
    merged = _nest_domains(_bounded(_merge_domains(domains), exact_domains))
    merged = _detach_branching_domains(merged, insns, set(ragged_bounds))
    merged = _widen_outer_guarded_domains(
        merged, insns, own_domains, unguarded_domains, set(ragged_bounds)
    )
    _refuse_redefined_inames(merged, term)
    insns = _restore_narrower_domains(insns, own_domains, merged)
    called = _called_functions(term)
    insns = _share_scalars(
        insns, builder, statement_of, sum_statements,
        math_calls=bool(called & MATH_FUNCTIONS),
    )

    args, array_args, value_args, outputs = _arguments(
        term, builder, domains, count_ids, insns
    )

    contraction = (
        base_contraction and explicit_policy.allow_fma
        if explicit_policy is not None
        else base_contraction
    )
    if explicit_policy is not None:
        pragma = fp_contract_pragma(explicit_policy)
        preambles = () if pragma is None else ((_NO_CONTRACTION_TAG, pragma),)
    else:
        preambles = () if contraction else _no_contraction_preambles(target)
    made_for = target_for(target)
    kernel = lp.make_kernel(
        [_backend_domain(domain) for domain in merged],
        _distinguish_scalars(insns),
        args,
        target=made_for,
        lang_version=_LANG_VERSION,
        name=_kernel_name(
            term.name, [arg.name for arg in args], language_of(made_for)
        ),
        preambles=(*preambles, *_power_preambles(term, target)),
        assumptions=to_named_set(_no_assumptions(merged)),
    )
    for dtype in sorted(set(builder.bit_tables.values()), key=lambda d: d.name):
        name = f"loopty_table_{dtype.name}"
        decoder, _ = _TableValue(name).with_types({}, None)
        kernel = lp.register_callable(kernel, name, decoder)
    if builder.bit_tables:
        entry = kernel.default_entrypoint
        kernel = kernel.copy(callables_table=kernel.callables_table.set(
            entry.name, _TableKernel(entry)
        ))
    if target in ("c", None):
        if explicit_policy is not None:
            flags = [*C_FLAGS, *c_compiler_flags(explicit_policy)]
        else:
            flags = [*C_FLAGS] if contraction else [*C_FLAGS, NO_CONTRACTION_FLAG]
        kernel = lp.set_options(kernel, build_options=flags)
    cuda_fast_exp2 = (
        effective_fast_math and is_cuda_target(target) and "exp2" in called
    )
    for function, callable_type in (("log2", _RealLog2), ("exp2", _RealExp2)):
        if function in called:
            for name in (function, f"{function}f"):
                if name == "exp2f" and cuda_fast_exp2:
                    continue
                kernel = lp.register_callable(kernel, name, callable_type(name))
    if effective_fast_math and target == "opencl" and "exp2" in called:
        kernel = lp.register_callable(kernel, "native_exp2", _NativeExp2("native_exp2"))
    if cuda_fast_exp2:
        kernel = lp.register_callable(kernel, "exp2f", _CudaFastExp2("exp2f"))
    kernel = register_callables(kernel, term, target)
    assumptions = _scalar_assumptions(term, {arg.name for arg in args}, builder)
    if assumptions is not None:
        # Not ``if assumptions:``: truthiness on an isl set is ``__len__``,
        # which islpy deprecates for a BasicSet.
        kernel = lp.assume(kernel, to_named_set(assumptions))
    # Pin the loop nest to the order the body was written in. loopy is free to
    for stmt in term.stmts:
        if len(stmt.inames) > 1:
            kernel = lp.prioritize_loops(kernel, ",".join(stmt.inames))
    return Lowering(
        term=term,
        kernel=kernel,
        insn_ids=insn_ids,
        array_args=array_args,
        value_args=value_args,
        outputs=outputs,
        ragged=dict(builder.ragged),
        target=target,
        reduction_inames=_reduction_inames(term, builder),
        contraction=contraction,
        temporaries=tuple(
            name for name, _ in term.temporaries if name not in dict(term.checks)
        ),
        storage=dict(builder.storage),
        tables=dict(builder.tables),
        bases=dict(builder.bases),
        temporary_sizes=dict(builder.temporary_sizes),
        checks=dict(term.checks),
        row_length_inits=count_ids,
        sum_statements=sum_statements,
        math_policy=explicit_policy or base_policy,
    )


def _reduction_inames(term: Term, builder: _Builder) -> dict[str, tuple[str, ...]]:
    """Each reduction's inames in the generated kernel; see :class:`Lowering`."""
    out: dict[str, tuple[str, ...]] = {}
    for stmt in term.stmts:
        for position, reduction in enumerate(reductions_of(stmt.expr)):
            renaming = builder.reduction_rename(reduction, stmt.id)
            out[f"{stmt.id}:{position}"] = tuple(
                renaming.get(name, name) for name in reduction.inames
            )
    return out


def allows_contraction(term: Term) -> bool:
    """Whether the compiled code may fuse ``a * b + c`` into one multiply-add."""
    from loopty.backends.executor import exactness_of_output

    return not any(
        exactness_of_output(term, None, name) == "exact"
        for name in _written_arrays(term)
    )


def _no_contraction_preambles(target: str | None) -> tuple[tuple[str, str], ...]:
    """The preamble that asks the target's compiler not to contract, if any."""
    pragma = NO_CONTRACTION_PRAGMAS.get((target or "c").partition(":")[0])
    return () if pragma is None else ((_NO_CONTRACTION_TAG, pragma),)


def _power_preambles(term: Term, target: str | None) -> tuple[tuple[str, str], ...]:
    """The headers a power needs on the C targets, when the term has one."""
    if (target or "c") not in ("c", "c-source", "wasm"):
        return ()
    nodes = [
        node
        for stmt in term.stmts
        for node in walk((stmt.assignee, stmt.expr, stmt.guard))
    ]
    if not any(
        isinstance(node, POWER_TYPES)
        and not _written_as_product(node)
        or _integer_power_call(node)
        for node in nodes
    ):
        return ()
    sorts = [typ.dtype for typ in term.array_types.values()]
    sorts += [sort for _, sort in term.params if not isinstance(sort, ArrType)]
    stored = [compiled_storage(sort) for sort in sorts]
    complex_term = any(dtype is not None and dtype.kind == "c" for dtype in stored)
    complex_term = complex_term or any(
        isinstance(node, complex | np.complexfloating) for node in nodes
    )
    if complex_term:
        return ((_POWER_TAG, f"{POWER_INCLUDES}\n{_COMPLEX_INCLUDE}"),)
    return ((_POWER_TAG, POWER_INCLUDES),)


def _integer_power_call(node: Any) -> bool:
    """Whether ``node`` is ``ipow(x, n)``, which loopy writes as its own power."""
    return (
        isinstance(node, CALL_TYPES)
        and isinstance(node.function, VAR_TYPES)
        and node.function.name in ("ipow", "pow")
        and not (
            len(node.parameters) == 2
            and isinstance(node.parameters[1], int | np.integer)
            and node.parameters[1] in (0, 1, 2)
        )
    )


def _written_as_product(power: prim.Power) -> bool:
    """Whether loopy writes a power without a call: exponent ``0``, ``1`` or ``2``."""
    exponent = power.exponent
    return isinstance(exponent, int | float | np.number) and exponent in (0, 1, 2)


def _backend_domain(domain: isl.Set) -> Any:
    """``domain`` as loopy keeps a kernel's domain: one piece when it is convex."""
    if domain.n_basic_set() > 1:
        hull = domain.simple_hull().to_set()
        if hull.is_equal(domain):
            domain = hull
    return to_named_set(domain)


def _no_assumptions(domains: Sequence[isl.Set]) -> isl.BasicSet:
    """The kernel's first assumptions: none, over its parameters in a fixed order."""
    loops = {
        name for domain in domains for name in domain.get_var_names(isl.dim_type.set)
    }
    names: list[str] = []
    for domain in domains:
        for name in _domain_params(domain):
            if name not in loops and name not in names:
                names.append(name)
    context = domains[0].get_ctx() if domains else isl.DEFAULT_CONTEXT
    space = isl.Space.params_alloc(context, len(names))
    for position, name in enumerate(names):
        space = space.set_dim_name(isl.dim_type.param, position, name)
    return isl.BasicSet.universe(space)


def _scalar_assumptions(
    term: Term, declared: set[str], builder: _Builder
) -> isl.BasicSet | None:
    """What the sorts of the scalar parameters say about them, for loopy."""
    from loopty.ir.contract import sort_bound

    pieces: list[str] = []
    names: set[str] = set()
    for name, typ in term.params:
        if isinstance(typ, ArrType) or name not in declared:
            continue
        sort = typ
        base = getattr(sort, "base", None)  # a lanky refinement T & prop
        if base is not None and base is not sort:
            sort = base
        bound = getattr(sort, "bound", None)
        if bound is not None and not isinstance(bound, int | np.integer):
            # ``Fin[n]`` or ``Fin[n + 1]`` with a symbolic bound: sort_bound
            from lanky.terms import free_variables

            from loopty.ir import idx

            free = set(free_variables(bound))
            if not idx.is_affine(bound) or not free <= declared:
                continue
            pieces.append(f"{name} >= 0")
            pieces.append(f"{name} < {idx.isl_expr(bound)}")
            names |= {name, *free}
            continue
        limits = sort_bound(typ, {})
        if limits is not None:
            low, high = limits
            pieces.append(f"{name} >= {low}")
            if high is not None:
                pieces.append(f"{name} < {high}")
            names.add(name)
    for name in term.sizes:
        if name in declared:
            pieces.append(f"{name} >= 0")
            names.add(name)
    for condition in term.size_conditions:
        if condition.names <= declared:
            pieces.append(condition.constraint())
            names |= condition.names
    # The executor allocates a flat temporary from its domain at the call's
    # sizes. Tell loopy that length when its affine box volume is exact.
    for name, length in builder.temporary_sizes.items():
        domain = builder.arr_types[name].domain
        regions = domain.pieces if isinstance(domain, Union) else (domain,)
        if not all(all(region.extents_never_negative()) for region in regions):
            continue
        if builder.storage[name] == "packed" and any(
            region.constraints or len(region.binders) != 1 for region in regions
        ):
            continue
        size = _total(
            _volume(tuple(_plain(extent) for extent in region.box()))
            for region in regions
        )
        free = _names_in(size)
        if not free <= declared:
            continue
        try:
            expression = expr_text(size)
        except NonAffine:
            continue
        names.update({length, *free})
        pieces.append(f"{length} = {expression}")
    if not pieces:
        return None
    # A set rather than the text ``lp.assume`` also accepts: that path wraps the
    params = ", ".join(sorted(names))
    return isl.BasicSet(f"[{params}] -> {{ : {' and '.join(pieces)} }}")


def _bounding_box_hull(domain: isl.Set) -> isl.Set:
    """Intersect ``domain.simple_hull()`` with per-dimension min/max bounds."""
    box = isl.Set.from_basic_set(domain.simple_hull())
    n_set = domain.dim(isl.dim_type.set)
    for axis in range(n_set):
        try:
            lo = domain.dim_min(axis)
            hi = domain.dim_max(axis)
        except Exception:  # noqa: BLE001 - best-effort per-axis bound
            continue
        for pw_aff, is_lower in ((lo, True), (hi, False)):
            pieces = pw_aff.get_pieces()
            if len(pieces) != 1:
                continue
            _, aff = pieces[0]
            # Construct constraint: dim >= aff (or dim <= aff) on box's space.
            try:
                aff = aff.align_params(box.get_space())
                ls = isl.LocalSpace.from_space(box.get_space())
                c = isl.Constraint.inequality_alloc(ls)
                sign = 1 if is_lower else -1
                c = c.set_coefficient_val(isl.dim_type.set, axis, sign)
                c = c.set_constant_val(-sign * aff.get_constant_val())
                for p in range(aff.dim(isl.dim_type.param)):
                    coeff = aff.get_coefficient_val(isl.dim_type.param, p)
                    if not coeff.is_zero():
                        pname = aff.get_dim_name(isl.dim_type.param, p)
                        ppos = box.find_dim_by_name(isl.dim_type.param, pname)
                        if ppos >= 0:
                            c = c.set_coefficient_val(
                                isl.dim_type.param, ppos, -sign * coeff
                            )
                box = box.add_constraint(c)
            except Exception:  # noqa: BLE001 - non-affine or div piece
                continue
    return box


def _single_basic_set_hull(union: isl.Set) -> isl.Set:
    """Over-approximate ``union`` by one convex piece without exponential hull blowup.

    ``isl.Set.convex_hull()`` uses exact dual-representation vertex enumeration,
    which can blow up or hang in ``islpy 2026.1`` on banded / sliding-window
    parameterized domains (#805). ``simple_hull()`` is polynomial-time and always
    produces a sound single-``BasicSet`` superset; every instruction whose own
    domain is narrower is predicated back to its exact domain by
    :func:`_restore_narrower_domains`. When ``simple_hull()`` loses boundedness on
    a bounded union, we fall back to a quota-guarded ``convex_hull()`` and then
    per-dimension bounding-box constraints.
    """
    if union.n_basic_set() <= 1:
        return union
    hull = isl.Set.from_basic_set(union.simple_hull())
    if hull.n_basic_set() == 1 and (hull.is_bounded() or not union.is_bounded()):
        return hull
    from loopty.verify.isl_quota import IslQuotaExceeded, isl_quota

    try:
        with isl_quota(
            max_ops=200_000, objects=(union,), label="_merge_domains.convex_hull"
        ):
            convex = isl.Set.from_basic_set(union.convex_hull())
        if convex.n_basic_set() == 1 and (
            convex.is_bounded() or not union.is_bounded()
        ):
            return convex
    except IslQuotaExceeded:
        pass
    box = _bounding_box_hull(union)
    if box.n_basic_set() == 1 and union.is_subset(box):
        return box
    return hull


def _merge_domains(domains: Sequence[isl.Set]) -> list[isl.Set]:
    """One domain per tuple of inames, because loopy defines each iname once."""
    groups: list[tuple[tuple[str, ...], list[isl.Set]]] = []
    for domain in domains:
        names = tuple(domain.get_var_names(isl.dim_type.set))
        for group_names, group_domains in groups:
            if group_names == names:
                group_domains.append(domain)
                break
        else:
            groups.append((names, [domain]))

    merged: list[isl.Set] = []
    for names, group_domains in groups:
        if len(group_domains) == 1:
            merged.append(group_domains[0])
            continue
        acc = group_domains[0]
        extras: list[isl.Set] = []
        changed = False
        for domain in group_domains[1:]:
            try:
                left = acc.align_params(domain.get_space())
                right = domain.align_params(acc.get_space())
            except Exception:  # pragma: no cover - isl declines to align
                extras.append(domain)
                continue
            if left.is_equal(right):
                continue
            acc = left.union(right)
            changed = True
        if changed:
            union = acc.coalesce()
            if union.n_basic_set() > 1:
                union = _single_basic_set_hull(union)
            if union.n_basic_set() > 1:  # pragma: no cover - a hull is one piece
                raise LoweringError(
                    f"two domains over {names} that do not merge into one: "
                    f"{group_domains[0]} and {group_domains[-1]}. loopy gives "
                    "an iname a single domain, so the two loops need different "
                    "inames."
                )
            acc = union
        merged.append(acc)
        merged.extend(extras)
    return merged


def _bounded(merged: Sequence[isl.Set], exact: Sequence[isl.Set]) -> list[isl.Set]:
    """``merged`` with bounds for the loops the merge has left without one.

    A guard such as ``i == 0`` turns the bound ``i < n`` into ``0 < n``, which names
    no loop, so :func:`_outer_part` leaves it out. The hull of ``i == 0`` for every
    ``n`` and of ``0 <= i < n`` has no upper bound. With ``0 < n`` it has.
    """
    out = []
    for domain in merged:
        if not domain.is_bounded():
            names = domain.get_var_names(isl.dim_type.set)
            same = [d for d in exact if d.get_var_names(isl.dim_type.set) == names]
            if same:
                (domain,) = _merge_domains(same)
        out.append(domain)
    return out


def _nest_domains(domains: Sequence[isl.Set]) -> list[isl.Set]:
    """The domains in the order loopy reads their nesting from."""
    inames = [set(domain.get_var_names(isl.dim_type.set)) for domain in domains]
    params = [set(domain.get_var_names(isl.dim_type.param)) for domain in domains]

    def owners(k: int) -> list[int]:
        return [i for i in range(len(domains)) if i != k and inames[i] & params[k]]

    depth: dict[int, int] = {}

    def depth_of(k: int, visiting: frozenset[int] = frozenset()) -> int:
        if k not in depth:
            above = [i for i in owners(k) if i not in visiting]
            depth[k] = 1 + max(
                (depth_of(i, visiting | {k}) for i in above), default=-1
            )
        return depth[k]

    children: dict[int | None, list[int]] = {}
    for k in range(len(domains)):
        above = owners(k)
        parent = max(above, key=lambda i: (depth_of(i), i)) if above else None
        children.setdefault(parent, []).append(k)

    order: list[int] = []

    def place(k: int) -> None:
        order.append(k)
        for child in children.get(k, ()):
            if child not in order:
                place(child)

    for root in children.get(None, ()):
        place(root)
    # A domain caught in a cycle of parameters has no root to hang from; it
    # keeps its place at the end, and loopy says what it makes of it.
    order.extend(k for k in range(len(domains)) if k not in order)
    return [domains[k] for k in order]


def _outer_param_context(prior: Sequence[isl.Set], target: isl.Set) -> isl.Set:
    """Enclosing parameter constraints on ``target`` from outer domains ``prior``."""
    tparams = set(target.get_var_names(isl.dim_type.param))
    ctx = isl.Set.universe(target.get_space())
    outer_names: set[str] = set()
    for od in prior:
        snames = list(od.get_var_names(isl.dim_type.set))
        outer_names.update(snames)
        if not (set(snames) & tparams):
            continue
        cur = od
        for pos in range(len(snames) - 1, -1, -1):
            if snames[pos] not in tparams:
                cur = cur.project_out(isl.dim_type.set, pos, 1)
            else:
                cur = cur.move_dims(
                    isl.dim_type.param,
                    cur.dim(isl.dim_type.param),
                    isl.dim_type.set,
                    pos,
                    1,
                )
        cparams = list(cur.get_var_names(isl.dim_type.param))
        for pos in range(len(cparams) - 1, -1, -1):
            if cparams[pos] not in tparams:
                cur = cur.project_out(isl.dim_type.param, pos, 1)
        ctx = ctx.intersect_params(cur.params().align_params(target.get_space()))
    # Keep pure parameter constraints on ``target`` that do not involve outer inames.
    pure = target.params()
    pure_params = list(pure.get_var_names(isl.dim_type.param))
    for pos in range(len(pure_params) - 1, -1, -1):
        if pure_params[pos] in outer_names:
            pure = pure.project_out(isl.dim_type.param, pos, 1)
    ctx = ctx.intersect_params(pure.align_params(target.get_space()))
    return ctx


def _widen_outer_guarded_domains(
    merged: Sequence[isl.Set],
    insns: Sequence[Any],
    own_domains: Mapping[str, Sequence[isl.Set]],
    unguarded_domains: Mapping[tuple[str, ...], Sequence[isl.Set]],
    ragged_params: Collection[str],
) -> list[isl.Set]:
    """Leave outer-only guards out of inner loop domains when statements test them.

    When an inner loop's isl domain holds a guard on an outer loop alone (such as
    ``i <= 1`` or ``i == 0``), unrolling the outer loop can leave one unrolled lane
    with no points in the inner loop; loopy's ``pw_aff_to_pw_aff_implemented_by_expr``
    then raises ``IndexError`` on the empty piecewise-affine bound (#924).

    Widening the inner domain to its unguarded loop bounds — only when every
    instruction running inside it has its own domain tracked and can be predicated
    back to its exact domain by :func:`_restore_narrower_domains` — preserves exact
    semantics while keeping every unrolled lane's inner loop bounds well-defined.
    """
    if len(merged) < 2:
        return list(merged)
    ragged = set(ragged_params)
    out = list(merged)
    outer_inames: set[str] = set()
    for idx, dom in enumerate(out):
        names = tuple(dom.get_var_names(isl.dim_type.set))
        name_set = set(names)
        params = set(dom.get_var_names(isl.dim_type.param))
        if not (params & outer_inames) or (params & ragged) or dom.is_empty():
            outer_inames |= name_set
            continue
        users = [
            insn
            for insn in insns
            if (set(insn.within_inames) | set(insn.reduction_inames())) & name_set
        ]
        # Every instruction touching these inames must be tracked in ``own_domains``
        # over ``names`` so ``_restore_narrower_domains`` predicates each one back
        # to its exact domain.
        if not users or not all(
            insn.id in own_domains
            and any(
                tuple(d.get_var_names(isl.dim_type.set)) == names
                for d in own_domains[insn.id]
            )
            for insn in users
        ):
            outer_inames |= name_set
            continue

        outer_ctx = _outer_param_context(out[:idx], dom)
        candidates: list[isl.Set] = []
        raw_unguarded = unguarded_domains.get(names)
        if raw_unguarded:
            try:
                merged_unguarded = _merge_domains(raw_unguarded)
                if len(merged_unguarded) == 1:
                    candidates.append(merged_unguarded[0])
            except LoweringError:
                pass
        dropped = dom.drop_constraints_not_involving_dims(
            isl.dim_type.set, 0, dom.dim(isl.dim_type.set)
        ).intersect(outer_ctx)
        candidates.append(dropped)

        dom_params = dom.params()
        chosen: isl.Set | None = None
        for cand in candidates:
            if cand.n_basic_set() != 1 or not cand.is_bounded():
                continue
            try:
                dom_a = dom.align_params(cand.get_space())
                cand_a = cand.align_params(dom.get_space())
            except Exception:  # noqa: BLE001
                continue
            if not dom_a.is_subset(cand_a) or cand_a.is_equal(dom_a):
                continue
            # Only widen when the candidate actually relaxes outer-parameter
            # constraints (never widen pure inner-loop bounds needlessly).
            cand_params = cand_a.params()
            dp_a = dom_params.align_params(cand_params.get_space())
            cp_a = cand_params.align_params(dp_a.get_space())
            if cp_a.is_subset(dp_a):
                continue
            # Verify that every user instruction's narrowing predicate is
            # expressible as a loopy condition before accepting the widening.
            by_names = {names: cand}
            try:
                for insn in users:
                    _narrowing_predicates(insn.id, own_domains[insn.id], by_names)
            except LoweringError:
                continue
            chosen = cand
            break

        if chosen is not None:
            out[idx] = chosen
        outer_inames |= name_set
    return out


def _restore_narrower_domains(
    insns: Sequence[Any],
    own_domains: Mapping[str, Sequence[isl.Set]],
    merged: Sequence[isl.Set],
) -> list[Any]:
    """Predicate every instruction whose domain :func:`_merge_domains` widened."""
    by_names: dict[tuple[str, ...], isl.Set] = {}
    for domain in merged:
        by_names[tuple(domain.get_var_names(isl.dim_type.set))] = domain
    out: list[Any] = []
    for insn in insns:
        own = own_domains.get(insn.id)
        if not own:
            out.append(insn)
            continue
        extra = _narrowing_predicates(insn.id, own, by_names)
        out.append(insn.copy(predicates=insn.predicates | extra) if extra else insn)
    return out


def _narrowing_predicates(
    insn_id: str,
    own: Sequence[isl.Set],
    by_names: Mapping[tuple[str, ...], isl.Set],
) -> frozenset[Any]:
    """The conditions that cut a merged domain back to ``own``."""
    out: list[Any] = []
    for domain in own:
        names = tuple(domain.get_var_names(isl.dim_type.set))
        wider = by_names.get(names)
        if wider is None:  # pragma: no cover - every domain was merged
            continue
        narrow = domain.align_params(wider.get_space())
        wide = wider.align_params(narrow.get_space())
        if narrow.is_equal(wide):
            continue
        if narrow.is_empty():
            # The term says this statement has no instances at all (a guard
            out.append(prim.Comparison(0, ">", 0))
            continue
        extra = narrow.gist(wide)
        if extra.plain_is_universe():  # pragma: no cover - is_equal caught this
            continue
        try:
            from loopty.verify.isl_bridge import set_to_cond_expr

            out.append(set_to_cond_expr(extra))
        except Exception as exc:
            raise LoweringError(
                f"the domain of {insn_id}, {domain}, is narrower than the "
                f"domain its inames {names} end up with, {wider}, and the "
                f"difference cannot be written as a condition on the loop "
                f"variables ({exc}). Running the statement over the wider "
                "domain would execute instances the term does not contain, so "
                "the two loops need different inames."
            ) from exc
    return frozenset(out)


def _used_names(domains: Sequence[isl.Set], insns: Sequence[Any]) -> set[str]:
    """Names the generated code itself mentions: domain parameters and variables."""
    names: set[str] = set()
    for domain in domains:
        names.update(_domain_params(domain))
    stack: list[Any] = []
    for insn in insns:
        stack += (insn.assignee, insn.expression, *getattr(insn, "predicates", ()))
    while stack:
        node = stack.pop()
        if isinstance(node, VAR_TYPES):
            names.add(node.name)
        elif isinstance(node, CALL_TYPES) and isinstance(node.function, VAR_TYPES):
            # The callee is a function the target provides, whatever array has
            # the same name.
            stack += node.parameters
        else:
            stack += expr_children(node)
    return names


def _arguments(
    term: Term,
    builder: _Builder,
    domains: Sequence[isl.Set],
    count_ids: dict[str, str],
    insns: Sequence[Any],
) -> tuple[list[Any], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """The loopy arguments of a term, in signature order."""
    used = _used_names(domains, insns)
    # An array the generated code never mentions cannot be passed: loopy's C
    aside = term.omittable_inputs
    untouched = [
        name
        for name, typ in term.params
        if isinstance(typ, ArrType) and name not in used and name not in aside
    ]
    if untouched:
        plural = "s" if len(untouched) > 1 else ""
        raise LoweringError(
            f"the array parameter{plural} {', '.join(untouched)} of {term.name} "
            f"{'are' if plural else 'is'} never read or written by the body, and "
            "loopy's C target cannot pass such an argument: the device function's "
            "signature lists only the arrays the body touches while the host "
            "wrapper passes every argument, so every later argument would land in "
            "the wrong register. Read the array somewhere, or drop the parameter "
            "and take the size it determines from an array that is used "
            "(docs/loopy-notes.md, note 1)"
        )
    provided = {arg.name for arg in builder.extra_args} | set(builder.ragged.values())
    provided |= set(builder.bases) | set(dict(term.stored_counts))
    known_inames = {iname for stmt in term.stmts for iname in stmt.inames}
    for stmt in term.stmts:
        for reduction in reductions_of(stmt.expr):
            known_inames.update(reduction.inames)
    # A reduction binder that had to be renamed is an iname of the generated
    # kernel and not a size the caller passes; see _Builder.plan_reductions.
    known_inames |= builder.extra_inames
    temporaries = dict(term.temporaries)
    tables = dict(term.tables)
    sizes = [
        name
        for name in used
        if name not in count_ids
        and name not in known_inames
        and name not in provided
        and name not in dict(term.params)
        and name not in temporaries
        and name not in tables
        and name not in builder.shared_sums
        and name not in builder.shared_scalars
        and name not in builder.argext_temps
    ]
    scalars = {name for name, typ in term.params if not isinstance(typ, ArrType)}

    args: list[Any] = []
    array_args: list[str] = []
    value_args: list[str] = []
    outputs: list[str] = []
    declared: set[str] = set()

    def declare_value(name: str, dtype: np.dtype, kind: Any = lp.ValueArg) -> None:
        if name in declared:
            return
        args.append(kind(name, dtype))
        value_args.append(name)
        declared.add(name)

    # Sizes first: an array's shape may only mention names that are arguments.
    for name in sorted(sizes):
        declare_value(name, np.dtype(np.int32))
    # Then where a piece of a union starts, where that is not a term of them.
    for name in sorted(builder.bases):
        declare_value(name, np.dtype(np.int32))

    def shape_of(typ: ArrType, ragged: bool, name: str) -> tuple[Any, ...] | None:
        if ragged:
            return None
        if typ.layout is not None:
            from loopty.ir.layout import components

            shape = tuple(_plain(extent) for extent in components(typ.layout.buffer))
        elif typ.domain is not None:
            # Only a single domain in a box has a shape, and only when no
            if builder.storage[name] != "box" or not box_is_shape(typ.domain):
                return None
            shape = tuple(_plain(extent) for extent in typ.domain.box())
        else:
            shape = tuple(_plain(size) for size in typ.axes)
        # Retain every extent the source bounds reader can express, including
        dimensions = []
        for size in shape:
            try:
                expr_text(size)
            except NonAffine:
                bound = term.reflections.symbol(size)
                if bound not in declared or bound not in dict(term.reflected):
                    return None
                dimensions.append(prim.Variable(bound))
            else:
                dimensions.append(size)
        shape = tuple(dimensions)
        free: set[str] = set()
        for size in shape:
            free |= {name for name in _names_in(size)}
        return shape if free <= declared | scalars else None

    def strides_of(typ: ArrType, ragged: bool) -> str | None:
        """Row-major strides for an array whose shape cannot be declared."""
        if typ.layout is not None:
            from loopty.ir.layout import components

            axes = components(typ.layout.buffer)
        else:
            axes = typ.axes
        if ragged or len(axes) < 2:
            return None
        trailing = [_plain(size) for size in axes[1:]]
        strides: list[Any] = [1]
        for size in reversed(trailing):
            strides.insert(0, size * strides[0] if strides[0] != 1 else size)
        return ",".join(
            f"stride:{stride}"
            if _names_in(stride) <= declared | scalars
            else "stride:auto"
            for stride in strides
        )

    for name, typ in term.params:
        if not isinstance(typ, ArrType):
            declare_value(name, numpy_dtype(typ), ScalarArg)
            continue
        if name in aside and name not in used:
            continue
        is_output = name in builder.written
        ragged = builder.ragged_axis(name) is not None
        if ragged:
            builder.offsets_for(name)  # make sure the offsets argument exists
        shape = shape_of(typ, ragged, name)
        strides = strides_of(typ, ragged) if shape is None else None
        args.append(
            lp.GlobalArg(
                name,
                array_dtype(term, name, typ.dtype),
                shape=shape,
                dim_tags=strides,
                is_input=True,
                is_output=is_output,
            )
        )
        array_args.append(name)
        declared.add(name)
        if is_output:
            outputs.append(name)

    for name, owner in term.stored_counts:
        if name not in used:
            continue
        typ = builder.arr_types[owner]
        args.append(lp.GlobalArg(
            name, np.int64, shape=(_plain(typ.axes[0]),), is_input=True, is_output=False
        ))
        array_args.append(name)
        declared.add(name)
    for extra in builder.extra_args:
        if extra.name in declared:
            continue
        args.append(extra)
        array_args.append(extra.name)
        declared.add(extra.name)

    flags = dict(term.checks)
    for name, typ in term.temporaries:
        if name in flags:
            # A checked point's flag is the program's own, and an argument all
            args.append(
                lp.GlobalArg(
                    name,
                    numpy_dtype(typ.dtype),
                    shape=(1,),
                    is_input=True,
                    is_output=True,
                )
            )
            array_args.append(name)
            outputs.append(name)
            declared.add(name)
            continue
        length = None
        if typ.layout is None and typ.domain is not None and (
            builder.storage[name] == "packed" or not box_is_shape(typ.domain)
        ):
            length = builder.fresh_argument(f"size_{name}")
            builder.temporary_sizes[name] = length
            declare_value(length, np.dtype(np.int64))
        args.append(_temporary(
            term, name, typ, builder.target, declared | scalars, length
        ))
        declared.add(name)
    for name, values in term.tables:
        args.append(_table(name, values, builder.target))
        declared.add(name)
    for name in sorted(builder.shared_sums | builder.shared_scalars):
        args.append(
            lp.TemporaryVariable(
                name, None, shape=(), address_space=lp.AddressSpace.PRIVATE
            )
        )
        declared.add(name)
    for name, temp_dtype in sorted(builder.argext_temps.items()):
        args.append(
            lp.TemporaryVariable(
                name, temp_dtype, shape=(), address_space=lp.AddressSpace.PRIVATE
            )
        )
        declared.add(name)

    return args, tuple(array_args), tuple(value_args), tuple(outputs)


_TABLE_FLOATS = ("float32", "float64", "complex64", "complex128")


class _TableKernel(CallableKernel):
    """Keep table decoders reached only from Loopy instruction predicates."""

    def _predicate_decoders(self, callables: Mapping) -> set:
        collect = CallablesIDCollector()
        return {
            name for insn in self.subkernel.instructions for pred in insn.predicates
            for name in collect(pred) if isinstance(callables.get(name), _TableValue)
        }

    def get_called_callables(self, callables_table: Mapping, recursive=True):
        return super().get_called_callables(callables_table, recursive) | (
            self._predicate_decoders(callables_table)
        )

    def with_types(self, arg_id_to_dtype: Mapping, clbl_inf_ctx: Any):
        kernel, ctx = super().with_types(arg_id_to_dtype, clbl_inf_ctx)
        for name in kernel._predicate_decoders(ctx.callables):
            ctx, _ = ctx.with_callable(name, ctx.callables[name])
        return kernel, ctx


class _TableValue(ScalarCallable):
    """Reinterpret immutable integer words as the table's NumPy scalar."""

    def with_types(self, arg_id_to_dtype: Mapping, clbl_inf_ctx: Any) -> tuple:
        dtype = np.dtype(self.name.removeprefix("loopty_table_"))
        parts = 2 if dtype.kind == "c" else 1
        word = NumpyType(np.dtype(f"u{dtype.itemsize // parts}"))
        args = {0: word, -1: NumpyType(dtype)}
        if parts == 2:
            args[1] = word
        return self.copy(
            arg_id_to_dtype=constantdict(args), name_in_target=self.name
        ), clbl_inf_ctx

    def generate_preambles(self, target: Any) -> Iterator[tuple[str, str]]:
        dtype = self.arg_id_to_dtype[-1].dtype
        word = self.arg_id_to_dtype[0].dtype
        floating = "float" if word.itemsize == 4 else "double"
        if isinstance(target, lp.OpenCLTarget):
            unsigned = "uint" if word.itemsize == 4 else "ulong"
            result = floating
            returned = f"as_{floating}(r)"
            args = f"{unsigned} r"
            if dtype.kind == "c":
                result = f"c{floating}_t"
                args += f", {unsigned} i"
                returned = f"c{floating}_new(as_{floating}(r), as_{floating}(i))"
            code = f"inline {result} {self.name}({args}) {{ return {returned}; }}"
        else:
            result = floating + (" complex" if dtype.kind == "c" else "")
            unsigned = f"uint{8 * word.itemsize}_t"
            args = f"{unsigned} r"
            words = "r"
            if dtype.kind == "c":
                args += f", {unsigned} i"
                words = "r, i"
            code = (
                "#include <stdint.h>\n#include <string.h>\n"
                + ("#include <complex.h>\n" if dtype.kind == "c" else "")
                + f"static inline {result} {self.name}({args}) {{\n"
                f"  const {unsigned} words[] = {{{words}}};\n"
                f"  {result} value;\n  memcpy(&value, words, sizeof(value));\n"
                "  return value;\n}"
            )
        yield f"40_{self.name}", code


def _table(name: str, values: Any, target: str | None) -> Any:
    """The loopy temporary for a constant table (:class:`loopty.ir.table.Table`)."""
    initializer = values.values if values.words is None else values.words
    private = target == "opencl" and initializer.dtype.kind == "c"
    return lp.TemporaryVariable(
        name,
        initializer.dtype,
        shape=initializer.shape,
        initializer=initializer,
        read_only=True,
        address_space=(
            lp.AddressSpace.PRIVATE if private else lp.AddressSpace.GLOBAL
        ),
    )


def _temporary(
    term: Term, name: str, typ: ArrType, target: str | None, declared: set[str],
    flat_length: str | None = None,
) -> Any:
    """The loopy temporary for one of a program's own arrays."""
    if any(typ.ragged):
        raise LoweringError(
            f"{name} is an array {term.name} makes for itself, and it is ragged; "
            "a temporary has no offsets for its rows to be found by, so make "
            "it a parameter of the program instead"
        )
    if typ.layout is not None:
        from loopty.ir.layout import components

        axes = components(typ.layout.buffer)
    elif flat_length is not None:
        axes = (prim.Variable(flat_length),)
    else:
        axes = typ.axes if typ.domain is None else typ.domain.box()
    shape = tuple(_plain(size) for size in axes)
    missing = sorted(
        {found for size in shape for found in _names_in(size)} - declared
    )
    if missing:
        raise LoweringError(
            f"the temporary {name} of {term.name} is sized by "
            f"{', '.join(missing)}, which nothing else in the kernel names, so "
            "loopy would have no value for it"
        )
    scoped = term.scoped_temp(name)
    if scoped is not None:
        if target in _GPU_TARGETS or is_cuda_target(target):
            space = (
                lp.AddressSpace.LOCAL
                if scoped.memory == "local"
                else lp.AddressSpace.PRIVATE
            )
            # GPU C dialects forbid zero-sized private/local arrays.
            shape = tuple(
                max(1, int(size)) if isinstance(size, int) else size
                for size in shape
            )
        else:
            space = lp.AddressSpace.PRIVATE
    else:
        space = (
            lp.AddressSpace.GLOBAL
            if (target in _GPU_TARGETS or is_cuda_target(target))
            else lp.AddressSpace.PRIVATE
        )
    return lp.TemporaryVariable(
        name, array_dtype(term, name, typ.dtype), shape=shape, address_space=space
    )


#: Default per-invocation C stack budget (256 KiB) for stack-allocated local arrays.
DEFAULT_MAX_STACK_BYTES = 256 * 1024


class StackLimitWarning(UserWarning):
    """Emitted when stack-allocated local arrays exceed ``LOOPTY_MAX_STACK_BYTES``."""


def max_stack_bytes() -> int:
    """Per-invocation C stack budget (bytes) from ``LOOPTY_MAX_STACK_BYTES``."""
    raw = os.environ.get("LOOPTY_MAX_STACK_BYTES")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_STACK_BYTES
    try:
        value = int(raw.strip())
    except ValueError:
        warnings.warn(
            f"ignoring invalid LOOPTY_MAX_STACK_BYTES={raw!r}; "
            f"using default {DEFAULT_MAX_STACK_BYTES}",
            UserWarning,
            stacklevel=2,
        )
        return DEFAULT_MAX_STACK_BYTES
    return max(0, value)


def _static_stack_bytes(temporary: Any) -> int | None:
    """Exact static byte size of ``temporary``, or ``None`` if symbolic."""
    np_dt = getattr(temporary.dtype, "numpy_dtype", None)
    if np_dt is None or not temporary.shape:
        return None
    total = int(np_dt.itemsize)
    for extent in temporary.shape:
        if isinstance(extent, int | np.integer) and not isinstance(extent, bool):
            total *= max(0, int(extent))
        else:
            return None
    return total


def _stack_bytes_of(
    temporary: Any, sizes: Mapping[str, int] | None
) -> tuple[int | None, tuple[int, ...] | None]:
    """Return ``(nbytes, concrete_shape)`` of ``temporary`` at ``sizes`` (if known)."""
    np_dt = getattr(temporary.dtype, "numpy_dtype", None)
    if np_dt is None or not temporary.shape:
        return None, None
    static = _static_stack_bytes(temporary)
    if static is not None:
        shape = tuple(int(extent) for extent in temporary.shape)
        return static, shape
    if sizes is None:
        return None, None
    from loopty.ir.expr import eval_expr

    try:
        shape = tuple(int(eval_expr(extent, dict(sizes))) for extent in temporary.shape)
    except Exception:  # noqa: BLE001 - a size the call does not give
        return None, None
    if any(extent < 0 for extent in shape):
        return None, None
    return int(np_dt.itemsize) * math.prod(shape), shape


def _can_heap_promote_scoped(kernel_entry: Any, scoped: Any) -> bool:
    """Whether ``scoped`` can be safely promoted from C stack to a heap argument."""
    from loopy.kernel.data import ConcurrentTag

    if not scoped.scope:
        return True
    inames = getattr(kernel_entry, "inames", {})
    for iname_name, iname_obj in inames.items():
        if iname_name in scoped.scope or any(
            iname_name.startswith(f"{s}_") for s in scoped.scope
        ):
            for tag in getattr(iname_obj, "tags", ()):
                if isinstance(tag, ConcurrentTag | HostThreads | HostLanes):
                    return False
    return True


def _plan_heap_moves(
    kernel: Any, term: Term, sizes: Mapping[str, int] | None = None
) -> tuple[
    list[str],
    dict[str, tuple[tuple[int, ...], np.dtype]],
    dict[str, Any],
    list[tuple[str, int]],
    int,
]:
    """Choose temporaries to promote off the C stack and detect stack-limit breaches."""
    from loopty.ir.expr import eval_expr

    _kernel, _term, movable, scoped_stack, _made = _heap_entry(kernel, term)
    limit = max_stack_bytes()
    moving: list[str] = []
    allocations: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    all_temps: dict[str, Any] = dict(movable)

    for name, temporary in movable:
        if sizes is not None:
            try:
                shape = tuple(
                    int(eval_expr(extent, dict(sizes))) for extent in temporary.shape
                )
            except Exception:  # noqa: BLE001 - a size the call does not give
                continue
            if not all(extent > 0 for extent in shape):
                continue
            allocations[name] = (shape, temporary.dtype.numpy_dtype)
        moving.append(name)

    # Evaluate stack-resident scoped temporaries against LOOPTY_MAX_STACK_BYTES.
    # Top-level symbolic scoped temps have unbounded VLA stack sizes and are
    # always promoted; oversized or cumulatively oversized promotable scoped
    # temps are auto-promoted to heap; non-promotable (OpenMP-parallel) ones warn.
    resident: list[tuple[str, Any, Any, bool, int | None, tuple[int, ...] | None]] = []
    for name, temporary, scoped, promotable in scoped_stack:
        all_temps[name] = temporary
        static_bytes = _static_stack_bytes(temporary)
        nbytes, concrete_shape = _stack_bytes_of(temporary, sizes)
        if not scoped.scope and static_bytes is None and promotable:
            if sizes is not None:
                if concrete_shape is None or not all(e > 0 for e in concrete_shape):
                    continue
                allocations[name] = (concrete_shape, temporary.dtype.numpy_dtype)
            moving.append(name)
            continue
        if nbytes is not None and nbytes > limit and promotable:
            if sizes is not None:
                if concrete_shape is None or not all(e > 0 for e in concrete_shape):
                    continue
                allocations[name] = (concrete_shape, temporary.dtype.numpy_dtype)
            moving.append(name)
            continue
        resident.append((name, temporary, scoped, promotable, nbytes, concrete_shape))

    known_resident = [
        (idx, item)
        for idx, item in enumerate(resident)
        if item[4] is not None and item[4] > 0
    ]
    total_stack = sum(item[4] for _idx, item in known_resident if item[4] is not None)
    promoted_idxs: set[int] = set()
    if total_stack > limit:
        # Auto-promote the largest promotable stack arrays first until within budget.
        promotable_known = sorted(
            ((idx, item) for idx, item in known_resident if item[3]),
            key=lambda pair: pair[1][4] or 0,
            reverse=True,
        )
        for idx, item in promotable_known:
            if total_stack <= limit:
                break
            name, temporary, _scoped, _promotable, nbytes, concrete_shape = item
            if sizes is not None:
                if concrete_shape is None or not all(e > 0 for e in concrete_shape):
                    continue
                allocations[name] = (concrete_shape, temporary.dtype.numpy_dtype)
            moving.append(name)
            promoted_idxs.add(idx)
            total_stack -= nbytes or 0

    remaining_over: list[tuple[str, int]] = []
    if total_stack > limit:
        for idx, item in known_resident:
            if idx not in promoted_idxs and item[4] is not None:
                remaining_over.append((item[0], item[4]))

    return moving, allocations, all_temps, remaining_over, limit


def heap_temporaries(
    kernel: Any, term: Term, sizes: Mapping[str, int] | None = None
) -> tuple[Any, dict[str, tuple[tuple[int, ...], np.dtype]]]:
    """``kernel`` with a program's arrays off the C stack, and what to allocate."""
    _kernel, _term, _movable, _scoped_stack, made = _heap_entry(kernel, term)
    moving, allocations, all_temps, remaining_over, limit = _plan_heap_moves(
        kernel, term, sizes
    )
    if remaining_over:
        total = sum(nb for _n, nb in remaining_over)
        names_desc = ", ".join(
            f"{n} ({nb / 1024:.1f} KiB)" for n, nb in remaining_over
        )
        warnings.warn(
            f"{term.name}: stack-allocated local array(s) {names_desc} require "
            f"{total:,} bytes ({total / 1024:.1f} KiB), exceeding "
            f"LOOPTY_MAX_STACK_BYTES={limit:,} bytes ({limit / 1024:.1f} KiB) "
            "and cannot be auto-promoted to heap because they are private to a "
            "parallel loop. Consider lowering tile size, moving storage to a "
            "top-level local(...) array, or raising LOOPTY_MAX_STACK_BYTES.",
            StackLimitWarning,
            stacklevel=3,
        )
    if not moving:
        return kernel, allocations
    key = tuple(moving)
    heaped = made.get(key)
    if heaped is None:
        heaped = _moved_off_the_stack(kernel, all_temps, key)
        made[key] = heaped
    return heaped, allocations


#: For a kernel and a term, by their ids: each by a weak reference, so that
_HEAP: dict[
    tuple[int, int],
    tuple[
        Any,
        Any,
        tuple[tuple[str, Any], ...],
        tuple[tuple[str, Any, Any, bool], ...],
        dict,
    ],
] = {}


def _heap_entry(
    kernel: Any, term: Term
) -> tuple[
    Any,
    Any,
    tuple[tuple[str, Any], ...],
    tuple[tuple[str, Any, Any, bool], ...],
    dict,
]:
    """The kept :data:`_HEAP` entry of ``kernel`` and ``term``, made if need be."""
    key = (id(kernel), id(term))
    entry = _HEAP.get(key)
    if entry is not None and entry[0]() is kernel and entry[1]() is term:
        return entry
    flags = dict(term.checks)
    kernel_entry = kernel.default_entrypoint
    touched: set[str] = set()
    for insn in kernel_entry.instructions:
        touched |= insn.dependency_names()
        touched |= set(insn.assignee_var_names())
    movable: list[tuple[str, Any]] = []
    scoped_stack: list[tuple[str, Any, Any, bool]] = []
    scoped_by_name = {st.name: st for st in term.scoped_temporaries}
    for name, _typ in term.temporaries:
        temporary = kernel_entry.temporary_variables.get(name)
        if (
            name in flags
            or name not in touched
            or temporary is None
            or temporary.address_space != lp.AddressSpace.PRIVATE
            or not temporary.shape
            or getattr(temporary.dtype, "numpy_dtype", None) is None
            or getattr(temporary, "base_storage", None) is not None
        ):
            continue
        scoped = scoped_by_name.get(name)
        if scoped is not None:
            promotable = _can_heap_promote_scoped(kernel_entry, scoped)
            scoped_stack.append((name, temporary, scoped, promotable))
            continue
        movable.append((name, temporary))
    if len(_HEAP) >= 256:
        _HEAP.clear()
    entry = (
        _referent(kernel),
        _referent(term),
        tuple(movable),
        tuple(scoped_stack),
        {},
    )
    _HEAP[key] = entry
    try:
        # The kernels made from this one are its own: they go with it.
        weakref.finalize(kernel, _HEAP.pop, key, None)
    except TypeError:
        pass
    return entry


def _referent(obj: Any) -> Any:
    """A weak reference to ``obj``; a strong one where it takes none."""
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda: obj


def movable_temporaries(kernel: Any, term: Term) -> tuple[str, ...]:
    """The arrays :func:`heap_temporaries` moves off the stack where none is empty."""
    moving, _allocs, _temps, _over, _limit = _plan_heap_moves(kernel, term, None)
    return tuple(moving)


def _moved_off_the_stack(
    kernel: Any, temporaries: Mapping[str, Any], names: Sequence[str]
) -> Any:
    """``kernel`` with the private temporaries ``names`` made arguments."""
    entry = kernel.default_entrypoint
    moved = {
        name: lp.GlobalArg(
            name,
            temporaries[name].dtype,
            shape=temporaries[name].shape,
            dim_tags=temporaries[name].dim_tags,
            is_input=True,
            is_output=False,
        )
        for name in names
    }
    entry = entry.copy(
        args=[*entry.args, *moved.values()],
        temporary_variables={
            name: temporary
            for name, temporary in entry.temporary_variables.items()
            if name not in moved
        },
    )
    return kernel.with_kernel(entry)


def lower(
    term: Term,
    target: str = "c",
    layouts: Mapping[str, str | Layout] | None = None,
    *,
    fast_math: bool = False,
    math_policy: Any = None,
) -> Any:
    """Build the loopy kernel for ``term`` on ``target``."""
    return lower_generic(
        term,
        target,
        layouts,
        fast_math=fast_math,
        math_policy=math_policy,
    ).kernel


def _register_term_lowering() -> None:
    """Tell lanky how loopty turns its ``Sum`` term into a loopy reduction."""
    try:
        from lanky.plugins import registry
        from lanky.terms import Sum
    except ImportError:  # pragma: no cover - lanky is a hard dependency
        return

    def lower_sum(expr: Any, rec: Any = None) -> Any:
        inames = tuple(binder.name for binder, _domain in expr.binders)
        body = expr.body if rec is None else rec(expr.body)
        return LoopyReduction("sum", inames, body)

    registry.term_lowerings.setdefault(Sum, lower_sum)


_register_term_lowering()
