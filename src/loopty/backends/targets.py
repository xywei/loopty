"""Target definitions, expression printers, and C/OpenCL/CUDA AST builders."""

from __future__ import annotations

import atexit
import copy
import os
import shutil
import tempfile
from typing import Any

import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from loopy.kernel.array import ArrayBase
from loopy.library.reduction import MaxReductionOperation, MinReductionOperation
from loopy.schedule.tools import get_kernel_arg_info
from loopy.symbolic import TypeCast, get_dependencies
from loopy.target.c import CASTBuilder, CFamilyASTBuilder, CMathCallable
from loopy.target.c.c_execution import CCompiler, CExecutor
from loopy.target.c.codegen.expression import (
    CExpressionToCodeMapper,
    ExpressionToCExpressionMapper,
)
from loopy.target.cuda import ExpressionToCudaCExpressionMapper
from loopy.types import NumpyType
from pymbolic.mapper.stringifier import PREC_COMPARISON, PREC_PRODUCT, PREC_SUM
from pytools import memoize_method
from pytools.tag import UniqueTag, tag_dataclass

from loopty.backends.cuda.target import CudaTarget as _BaseCudaTarget
from loopty.backends.cuda.target import _CudaCode as _BaseCudaCode
from loopty.backends.fast_math import CUDA_NO_CONTRACTION_NOTE
from loopty.backends.names import unless_declared
from loopty.backends.toolchain import compiler_workarounds
from loopty.ir.contract import array_storage, compiled_storage
from loopty.ir.operations import (
    NumpyArithmetic,
    for_device,
    intrinsic_callables,
    numpy_arithmetic_preambles,
)
from loopty.ir.promotion import _c_result
from loopty.ir.quiet import ignored_warnings
from loopty.ir.term import Term
from loopty.verify.isl_reading import require_active

C_COUNTER_DTYPE = np.dtype(np.int64)


class ScalarArg(lp.ValueArg):
    """A number the kernel's author declared, which the C keeps in its own type.

    Every other integer a kernel is passed is a size, an offset or a stride. The
    C target declares those in 64 bits, like its loop counters, so that a product
    of them is an address in an array of any length (:func:`argument_dtype`).
    """

    def update_persistent_hash(self, key_hash: Any, key_builder: Any) -> None:
        super().update_persistent_hash(key_hash, key_builder)
        key_builder.rec(key_hash, type(self).__name__)


def argument_dtype(arg: Any) -> np.dtype:
    """The type the C target declares a scalar argument in."""
    dtype = arg.dtype.numpy_dtype
    if dtype == np.int32 and not isinstance(arg, ScalarArg):
        return C_COUNTER_DTYPE
    return dtype


class LoweringError(TypeError):
    """A term that cannot be handed to loopy as it stands."""


def numpy_dtype(sort: Any) -> np.dtype:
    """The numpy dtype a lanky sort or an index type is stored in."""
    dtype = compiled_storage(sort)
    if dtype is None:
        raise LoweringError(f"no numpy dtype for {sort!r}")
    return dtype


def array_dtype(term: Term, name: str, sort: Any) -> np.dtype:
    """The numpy dtype the array ``name`` of ``term`` is stored in."""
    dtype = array_storage(term, name, sort)
    if dtype is None:
        raise LoweringError(f"no numpy dtype for {sort!r}")
    return dtype


class HalfRegistry:
    """A registry of C types where ``numpy.float16`` has the name ``half``."""

    def __init__(self, wrapped: Any, half: str) -> None:
        self.wrapped_registry = wrapped
        self.half = half

    def dtype_to_ctype(self, dtype: Any) -> str:
        if (isinstance(dtype, NumpyType) and dtype.numpy_dtype == np.float16) or (
            isinstance(dtype, np.dtype) and dtype == np.float16
        ):
            return self.half
        return self.wrapped_registry.dtype_to_ctype(dtype)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapped_registry, name)


class _HostCodeWithoutConditionals(CFamilyASTBuilder):
    """The host code of :class:`InProcessCTarget`, which holds no ``if``."""

    @property
    def can_implement_conditionals(self) -> bool:
        return False


class _CExpressions(NumpyArithmetic, ExpressionToCExpressionMapper):
    """loopy's C expressions, with ``//``, ``%``, ``<<`` and ``>>`` numpy's."""

    def map_subscript(self, expr: Any, type_context: Any) -> Any:
        """A subscript, whose address is computed in 64 bits.

        ``x[cell[c], 1]`` of an ``x`` with rows of 2 is ``x[2 * cell[c] + 1]``. The
        product leaves the 32 bits of ``cell`` before the row does.
        """
        if isinstance(expr.aggregate, prim.Variable):
            tags = getattr(self.find_array(expr), "dim_tags", None) or ()
            index = expr.index_tuple
            if len(tags) == len(index) > 1:
                wide = tuple(
                    self._widened(each)
                    if type(getattr(tag, "stride", 1)) is int and tag.stride != 1
                    else each
                    for each, tag in zip(index, tags, strict=True)
                )
                if any(a is not b for a, b in zip(index, wide, strict=True)):
                    expr = prim.Subscript(expr.aggregate, wide)
        return super().map_subscript(expr, type_context)

    def make_subscript(self, array: Any, base_expr: Any, subscript: Any) -> Any:
        """A cell, converted to ``float`` where the array holds ``float16``."""
        from loopy.codegen import SeenFunction

        cell = super().make_subscript(array, base_expr, subscript)
        if getattr(array.dtype, "numpy_dtype", None) != np.float16:
            return cell
        self.codegen_state.seen_functions.add(SeenFunction(
            "loopty_from_fp16", "loopty_from_fp16_uint16",
            (array.dtype,), (NumpyType(np.float32),),
        ))
        return prim.Variable("loopty_from_fp16_uint16")(cell)

    def _map_integer_div_operator(self, name: str, *rest: Any) -> Any:
        """loopy's rounding quotient, whose function took a counter as an ``int``.

        loopy defines the function for every width once one of them is called.
        """
        out = super()._map_integer_div_operator(name, *rest)
        target = self.codegen_state.ast_builder.target
        if target.wide_sizes and isinstance(out, prim.Call):
            called = out.function.name
            if called.startswith(name) and called.endswith("_int32"):
                wide = prim.Variable(called.removesuffix("32") + "64")
                return prim.Call(wide, out.parameters)
        return out

    def _widened(self, index: Any) -> Any:
        """``index`` converted to 64 bits, where it reads something narrower."""
        reads = get_dependencies(index) - self.kernel.all_inames()
        narrow = any(
            name in self.kernel.temporary_variables
            or isinstance(self.kernel.arg_dict.get(name), ArrayBase | ScalarArg)
            for name in reads
        )
        if not narrow or self.infer_type(index).numpy_dtype.itemsize == 8:
            return index
        return TypeCast(np.dtype(np.int64), index)


#: The operations C binds more loosely than a comparison, or than ``<`` where
_LOOSER_IN_C = (prim.BitwiseAnd, prim.BitwiseXor, prim.BitwiseOr, prim.Comparison)


class _CText(CExpressionToCodeMapper):
    """loopy's printer of C expressions, with C's precedence and the term's nesting."""

    def map_comparison(self, expr: Any, enclosing_prec: int) -> str:
        left, right = (
            self.rec_with_force_parens_around(
                operand, PREC_COMPARISON, force_parens_around=_LOOSER_IN_C
            )
            for operand in (expr.left, expr.right)
        )
        return self.parenthesize_if_needed(
            f"{left} {expr.operator} {right}", enclosing_prec, PREC_COMPARISON
        )

    def map_sum(self, expr: Any, enclosing_prec: int) -> str:
        """Sum with any nested Sum after the first operand parenthesized."""
        children = expr.children
        rec = self.rec
        parts = [rec(children[0], PREC_SUM)]
        for child in children[1:]:
            rendered = rec(child, PREC_SUM)
            parts.append(f"({rendered})" if isinstance(child, prim.Sum) else rendered)
        return self.parenthesize_if_needed(" + ".join(parts), enclosing_prec, PREC_SUM)

    def map_product(self, expr: Any, enclosing_prec: int) -> str:
        """Product with nested Product (after first) and div/rem parenthesized."""
        around = (prim.Quotient, prim.FloorDiv, prim.Remainder)
        around_rest = (*around, prim.Product)
        children = expr.children
        rec = self.rec
        first = children[0]
        r0 = rec(first, PREC_PRODUCT)
        parts = [f"({r0})" if isinstance(first, around) else r0]
        for child in children[1:]:
            rendered = rec(child, PREC_PRODUCT)
            parts.append(
                f"({rendered})" if isinstance(child, around_rest) else rendered
            )
        return self.parenthesize_if_needed(
            " * ".join(parts), enclosing_prec, PREC_PRODUCT
        )


class _RealLog2(CMathCallable):
    """The platform's log2, which has the argument and result types of log."""

    #: The function loopy knows whose types this one has.
    model = "log"

    def with_types(self, arg_id_to_dtype: Any, context: Any) -> Any:
        typed, context = CMathCallable(self.model).with_types(arg_id_to_dtype, context)
        return self.copy(
            arg_id_to_dtype=typed.arg_id_to_dtype,
            name_in_target=self.name if typed.name_in_target is not None else None,
        ), context


class _FiniteMax(MaxReductionOperation):
    """loopy's max reduction, started from a value its type inference reads."""

    def neutral_element(
        self, *dtypes: Any, callables_table: Any, target: Any
    ) -> tuple[Any, Any]:
        (dtype,) = dtypes
        return _extreme_start(dtype, -1), callables_table

    def __str__(self) -> str:
        return "max"


class _FiniteMin(MinReductionOperation):
    """loopy's min reduction, started from ``inf`` or the largest integer."""

    def neutral_element(
        self, *dtypes: Any, callables_table: Any, target: Any
    ) -> tuple[Any, Any]:
        (dtype,) = dtypes
        return _extreme_start(dtype, 1), callables_table

    def __str__(self) -> str:
        return "min"


def _extreme_start(dtype: Any, sign: int) -> Any:
    """``sign * inf`` of a floating ``dtype``; the far end of an integer one."""
    kind = dtype.numpy_dtype
    if kind.kind == "f":
        return kind.type(sign * np.inf)
    info = np.iinfo(kind)
    if sign > 0:
        return kind.type(info.max)
    if kind.kind == "u":
        return kind.type(0)
    return prim.Sum((kind.type(info.min + 1), kind.type(-1)))


#: The loopy reduction of each operation a term's reduction has.
_OPERATIONS = {"max": _FiniteMax(), "min": _FiniteMin()}


class _RealExp2(_RealLog2):
    """The platform's exp2, which has the argument and result types of exp."""

    model = "exp"


class _NativeExp2(_RealExp2):
    """OpenCL ``native_exp2``: single-precision SFU base-2 exponential."""

    model = "exp"


class _CudaFastExp2(_RealExp2):
    """CUDA ``exp2f``: single-precision base-2 exponential device intrinsic."""

    model = "exp"


_GPU_TARGETS: tuple[str, ...] = ("opencl", "cuda")


def is_cuda_target(target: str | None) -> bool:
    """Return True for ``'cuda'`` or ``'cuda:sm_XX'`` target specs."""
    return isinstance(target, str) and (
        target == "cuda" or target.startswith("cuda:")
    )


def normalize_target_name(target: str | None) -> str:
    """Return canonical target name (``'cuda:sm_90a' -> 'cuda'``)."""
    if target is None:
        return "c"
    if is_cuda_target(target):
        return "cuda"
    return target


def cuda_arch_of(target: str | None) -> str:
    """Resolve the CUDA SM architecture from ``target``, env, or live GPU."""
    import os

    from loopty.backends.cuda.target import detect_cuda_arch

    if isinstance(target, str) and target.startswith("cuda:"):
        return target.split(":", 1)[1].strip()
    env_arch = os.environ.get("LOOPTY_CUDA_ARCH", "").strip()
    if env_arch:
        return env_arch
    return detect_cuda_arch()


@tag_dataclass
class HostThreads(UniqueTag):
    """A loop whose iterations run on the host's threads: ``Schedule.parallel``."""


@tag_dataclass
class HostLanes(UniqueTag):
    """A loop whose iterations run in the host's vector lanes: ``Schedule.simd``."""


#: The flag a kernel with a :class:`HostThreads` loop is built with.
OPENMP_FLAG = "-fopenmp"

#: The flag a kernel with a :class:`HostLanes` loop is built with.
OPENMP_SIMD_FLAG = "-fopenmp-simd"


def _simd_reduction_op(kernel: Any, iname: str, var_name: str) -> str | None:
    """Return the OpenMP SIMD reduction operator for scalar ``var_name``, or None."""
    from loopy.symbolic import ResolvedFunction, get_dependencies

    op_found: str | None = None
    saw_write = False
    for insn in kernel.instructions:
        if iname not in insn.within_inames:
            continue
        writes = set(insn.assignee_var_names())
        reads = set(insn.read_dependency_names())
        if var_name not in writes:
            if var_name in reads:
                return None
            continue
        if not isinstance(insn, lp.Assignment) or insn.assignee != prim.Variable(
            var_name
        ):
            return None
        saw_write = True
        expr = insn.expression
        op: str | None = None
        rest: tuple[Any, ...] = ()
        if isinstance(expr, prim.Sum):
            children = expr.children
            matches = [c for c in children if c == prim.Variable(var_name)]
            if len(matches) == 1:
                op = "+"
                rest = tuple(c for c in children if c != prim.Variable(var_name))
        elif isinstance(expr, prim.Product):
            children = expr.children
            matches = [c for c in children if c == prim.Variable(var_name)]
            if len(matches) == 1:
                op = "*"
                rest = tuple(c for c in children if c != prim.Variable(var_name))
        elif isinstance(expr, prim.Call):
            fn = expr.function
            fn_name = (
                fn.name
                if isinstance(fn, prim.Variable | ResolvedFunction)
                else None
            )
            if fn_name in ("fmax", "max", "fmin", "min") and len(expr.parameters) == 2:
                params = expr.parameters
                matches = [p_i for p_i in params if p_i == prim.Variable(var_name)]
                if len(matches) == 1:
                    op = "max" if fn_name in ("fmax", "max") else "min"
                    rest = tuple(
                        p_i for p_i in params if p_i != prim.Variable(var_name)
                    )
        if op is None:
            return None
        if any(
            var_name
            in {
                v.name if isinstance(v, prim.Variable) else str(v)
                for v in get_dependencies(r)
            }
            for r in rest
        ):
            return None
        if op_found is not None and op_found != op:
            return None
        op_found = op
    return op_found if saw_write else None


def _temp_partitioned_by_iname(kernel: Any, iname: str, var_name: str) -> bool:
    """Return True if every write in ``iname`` indexes ``var_name`` directly by it.

    Requires ``prim.Variable(iname)`` to appear directly as an index axis (not
    inside a modular expression like ``(4 * i_outer + i_inner) % 4``, which is
    non-injective in ``i_outer`` and still requires ``private(...)``).
    """
    tvar = kernel.temporary_variables.get(var_name)
    if tvar is None or not tvar.shape:
        return False
    target_var = prim.Variable(iname)
    saw_write = False
    axis_pos: int | None = None
    for insn in kernel.instructions:
        if iname not in insn.within_inames:
            continue
        if var_name not in insn.assignee_var_names():
            continue
        saw_write = True
        assignee = getattr(insn, "assignee", None)
        if not isinstance(assignee, prim.Subscript):
            return False
        idx = assignee.index
        axes = idx if isinstance(idx, tuple) else (idx,)
        matches = [pos for pos, ax in enumerate(axes) if ax == target_var]
        if len(matches) != 1:
            return False
        if axis_pos is None:
            axis_pos = matches[0]
        elif axis_pos != matches[0]:
            return False
    return saw_write


def _host_pragma(codegen_state: Any, iname: str) -> str | None:
    """The OpenMP pragma before the loop over ``iname``, or ``None``."""
    kernel = codegen_state.kernel
    tags = kernel.inames[iname].tags if iname in kernel.inames else frozenset()
    if any(isinstance(tag, HostThreads) for tag in tags):
        lanes = _lanes_around(kernel, iname)
        if lanes:
            raise ValueError(
                f"the loop over {iname} runs on the host's threads inside the "
                f"loop over {', '.join(lanes)}, which runs in vector lanes: "
                "OpenMP allows no threads inside a simd loop, and the C "
                "compiler would refuse the code. Put simd() on a loop inside "
                "the threads' loop, or leave one of the two steps out"
            )
        head = "omp parallel for"
    elif any(isinstance(tag, HostLanes) for tag in tags):
        head = "omp simd"
    else:
        return None
    from loopy.types import AtomicType

    temporaries = set(kernel.temporary_variables)
    atomic_temps = {
        name
        for name, tvar in kernel.temporary_variables.items()
        if isinstance(tvar.dtype, AtomicType)
    }
    inside: set[str] = set()
    outside: set[str] = set()
    reads_outside: set[str] = set()
    for insn in kernel.instructions:
        written = set(insn.assignee_var_names()) & temporaries
        if iname in insn.within_inames:
            inside |= written
        else:
            outside |= written
            reads_outside.update(insn.read_dependency_names())
    inside -= atomic_temps
    if head == "omp parallel for":
        # An array temporary whose every write inside ``iname`` already indexes
        # by ``iname`` is thread-partitioned in shared storage; marking it
        # ``private(...)`` would duplicate an O(extent(iname)) VLA onto every
        # worker thread's stack.
        partitioned = {
            name
            for name in inside
            if _temp_partitioned_by_iname(kernel, iname, name)
        }
        inside -= partitioned
    shared = inside & (outside | reads_outside)
    simd_reductions: dict[str, list[str]] = {}
    if head == "omp simd" and shared:
        scalar_shared = {
            name for name in shared if not kernel.temporary_variables[name].shape
        }
        unhandled_scalars: set[str] = set()
        for name in sorted(scalar_shared):
            red_op = _simd_reduction_op(kernel, iname, name)
            if red_op is not None:
                simd_reductions.setdefault(red_op, []).append(name)
            else:
                unhandled_scalars.add(name)
        if unhandled_scalars:
            raise ValueError(
                f"cannot privatize {', '.join(sorted(unhandled_scalars))} for SIMD on "
                f"{iname}: the temporary is also used outside the loop"
            )
        inside -= shared
    # A temporary a statement outside the threads' loop reads stays shared: a
    inside -= reads_outside
    clauses = []
    if inside - outside:
        clauses.append(f"private({', '.join(sorted(inside - outside))})")
    if inside & outside:
        clauses.append(f"firstprivate({', '.join(sorted(inside & outside))})")
    for op in sorted(simd_reductions):
        clauses.append(f"reduction({op}:{', '.join(sorted(simd_reductions[op]))})")
    return " ".join([head, *clauses])


def _lanes_around(kernel: Any, iname: str) -> list[str]:
    """The loops in vector lanes that enclose a loop over ``iname``."""
    from loopy.schedule import EnterLoop, LeaveLoop

    open_loops: list[str] = []
    around: list[str] = []
    for item in kernel.linearization or ():
        if isinstance(item, EnterLoop):
            if item.iname == iname:
                around.extend(
                    name for name in open_loops
                    if name not in around and name in kernel.inames
                    and any(
                        isinstance(tag, HostLanes)
                        for tag in kernel.inames[name].tags
                    )
                )
            open_loops.append(item.iname)
        elif isinstance(item, LeaveLoop):
            open_loops.pop()
    return around


def order_ilp_privatization(kernel: Any, order: Any = ()) -> Any:
    """Privatize multi-axis ILP temporaries deterministically in schedule order.

    Loopy's built-in ``realize_ilp`` passes a ``frozenset`` of ILP inames to
    ``privatize_temporaries_with_inames``, making the axis layout and unroll
    order of multi-axis ILP accumulators (e.g. ``acc_t[MR * NR]`` vs
    ``acc_t[NR * MR]``) depend on ``PYTHONHASHSEED``. Privatizing one ILP iname
    at a time in outermost-to-innermost schedule order guarantees contiguous
    innermost vector accesses and deterministic SIMD codegen.
    """
    from loopy.kernel import KernelState
    from loopy.kernel.data import IlpBaseTag, filter_iname_tags_by_type

    from loopty.verify.isl_reading import declining

    if not isinstance(kernel, lp.TranslationUnit):
        return kernel
    entry = kernel.default_entrypoint
    if entry.state >= KernelState.PREPROCESSED:
        return kernel
    ilp_set = {
        name
        for name, iname in entry.inames.items()
        if filter_iname_tags_by_type(iname.tags, (IlpBaseTag,))
    }
    if len(ilp_set) < 2:
        return kernel
    rank = {name: idx for idx, name in enumerate(order)}
    ordered_ilp = sorted(ilp_set, key=lambda n: (rank.get(n, len(rank)), n))
    with declining():
        out = lp.realize_reduction(kernel)
        for iname in ordered_ilp:
            out = lp.privatize_temporaries_with_inames(out, iname)
        # Pin relative loop priority for each instruction sharing >= 2 ILP axes.
        entry_out = out.default_entrypoint
        existing = set(entry_out.loop_priority)
        for insn in entry_out.instructions:
            shared = tuple(n for n in ordered_ilp if n in insn.within_inames)
            if len(shared) >= 2 and shared not in existing:
                existing.add(shared)
        if len(existing) != len(entry_out.loop_priority):
            out = out.with_kernel(
                entry_out.copy(loop_priority=frozenset(existing))
            )
    return out


def with_host_flags(kernel: Any) -> Any:
    """``kernel`` built with the OpenMP flag each of its host loop tags needs."""
    entry = (
        kernel.default_entrypoint
        if isinstance(kernel, lp.TranslationUnit)
        else kernel
    )
    tags = {type(tag) for iname in entry.inames.values() for tag in iname.tags}
    wanted = []
    if HostThreads in tags:
        wanted.append(OPENMP_FLAG)
    if HostLanes in tags and HostThreads not in tags:
        wanted.append(OPENMP_SIMD_FLAG)
    options = list(entry.options.build_options or ())
    missing = [flag for flag in wanted if flag not in options]
    if not missing:
        return kernel
    return lp.set_options(kernel, build_options=[*options, *missing])


def _last_tile_preambles(info: Any) -> Any:
    """No warning of GCC about the last tile, whose code is apart from the others.

    GCC does not know that a size is at least zero. For a negative one it sees a last
    tile longer than the array of the tile, and says that it "overflows the
    destination". isl has checked these bounds for every size a call accepts.
    The pragma: https://gcc.gnu.org/onlinedocs/gcc/Diagnostic-Pragmas.html
    """
    if any(slab != (0, 0) for slab in info.kernel.iname_slab_increments.values()):
        yield "05_loopty_last_tile", """
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
"""


class _CCode(CASTBuilder):
    """The device code of loopty's C targets: loopy's, with numpy's arithmetic."""

    def symbol_manglers(self) -> Any:
        return [unless_declared(each) for each in super().symbol_manglers()]

    @property
    def known_callables(self) -> Any:
        callables = super().known_callables
        callables.update(intrinsic_callables(opencl=False))
        return callables

    def preamble_generators(self) -> Any:
        return [
            *super().preamble_generators(), numpy_arithmetic_preambles,
            _last_tile_preambles,
        ]

    def emit_assignment(self, codegen_state: Any, insn: Any) -> Any:
        for name in insn.assignee_var_names():
            dtype = codegen_state.kernel.get_var_descriptor(name).dtype
            if getattr(dtype, "numpy_dtype", None) == np.float16:
                raise LoweringError(
                    f"the kernel stores into {name}, which is float16: the C target "
                    "reads float16 arrays and does not store them; make "
                    f"{name} float32"
                )
        return super().emit_assignment(codegen_state, insn)

    def emit_sequential_loop(
        self, codegen_state, iname, iname_dtype, lbound, ubound, inner, hints
    ):
        pragma = _host_pragma(codegen_state, iname)
        if pragma is not None:
            from cgen import Pragma

            hints = [*hints, Pragma(pragma)]
        if iname_dtype.numpy_dtype == np.int32:
            # Declared wider than loopy types it; see C_COUNTER_DTYPE.
            iname_dtype = NumpyType(C_COUNTER_DTYPE)
        return super().emit_sequential_loop(
            codegen_state, iname, iname_dtype, lbound, ubound, inner, hints
        )

    def emit_initializer(
        self, codegen_state: Any, dtype: Any, name: str, val_str: Any, is_const: bool
    ) -> Any:
        """The one value of a loop that runs once, wide where a size enters it."""
        literal = str(val_str).removeprefix("-").isdigit()
        if self.target.wide_sizes and not literal and dtype.numpy_dtype == np.int32:
            dtype = NumpyType(C_COUNTER_DTYPE)
        return super().emit_initializer(codegen_state, dtype, name, val_str, is_const)

    def get_expression_to_c_expression_mapper(self, codegen_state: Any) -> Any:
        return _CExpressions(codegen_state)

    def arg_to_cgen_declarator(
        self, kernel: Any, passed_name: str, is_written: bool
    ) -> Any:
        arg = kernel.arg_dict.get(passed_name)
        if isinstance(arg, lp.ValueArg):
            if not self.target.wide_sizes:
                return super().arg_to_cgen_declarator(kernel, passed_name, is_written)
            return self.get_value_arg_declarator(
                arg.name, NumpyType(argument_dtype(arg)), is_written
            )
        return super().arg_to_cgen_declarator(kernel, passed_name, is_written)

    def get_c_expression_to_code_mapper(self) -> Any:
        return _CText()

    def emit_atomic_init(
        self,
        codegen_state: Any,
        lhs_atomicity: Any,
        lhs_var: Any,
        lhs_expr: Any,
        rhs_expr: Any,
        lhs_dtype: Any,
        rhs_type_context: str | None,
    ) -> Any:
        from cgen import Assign, Block, Pragma
        from loopy.target.c import POD
        from pymbolic.mapper.stringifier import PREC_NONE

        plain_dtype = NumpyType(lhs_dtype.numpy_dtype)
        ecm = codegen_state.expression_to_code_mapper
        init_var = codegen_state.var_name_generator("loopy_init_val")
        lhs_code = ecm(lhs_expr, prec=PREC_NONE, type_context=None)
        rhs_code = ecm(
            rhs_expr,
            prec=PREC_NONE,
            type_context=rhs_type_context,
            needed_dtype=plain_dtype,
        )
        return Block(
            [
                POD(self, plain_dtype, init_var),
                Assign(init_var, rhs_code),
                Pragma("omp atomic write"),
                Assign(lhs_code, init_var),
            ]
        )

    def emit_atomic_update(
        self,
        codegen_state: Any,
        lhs_atomicity: Any,
        lhs_var: Any,
        lhs_expr: Any,
        rhs_expr: Any,
        lhs_dtype: Any,
        rhs_type_context: str | None,
    ) -> Any:
        from cgen import Assign, Block, DoWhile, Line, Pragma, Statement
        from loopy.kernel.data import TemporaryVariable
        from loopy.symbolic import SubstitutionMapper
        from loopy.target.c import POD
        from pymbolic import var
        from pymbolic.mapper.stringifier import PREC_NONE
        from pymbolic.mapper.substitutor import make_subst_func

        np_dtype = lhs_dtype.numpy_dtype
        if np_dtype not in (np.int32, np.int64, np.float32, np.float64):
            raise NotImplementedError(f"C atomic update for '{lhs_dtype}'")
        plain_dtype = NumpyType(np_dtype)
        ecm = codegen_state.expression_to_code_mapper
        lhs_code = ecm(lhs_expr, prec=PREC_NONE, type_context=None)

        direct = _c_direct_atomic_op(lhs_expr, rhs_expr, np_dtype)
        if direct is not None:
            op_sym, delta_expr = direct
            delta_var = codegen_state.var_name_generator("loopy_delta")
            delta_code = ecm(
                delta_expr,
                prec=PREC_NONE,
                type_context=rhs_type_context,
                needed_dtype=plain_dtype,
            )
            return Block(
                [
                    POD(self, plain_dtype, delta_var),
                    Assign(delta_var, delta_code),
                    Pragma("omp atomic update"),
                    Statement(f"{lhs_code} {op_sym} {delta_var}"),
                ]
            )

        old_val_var = codegen_state.var_name_generator("loopy_old_val")
        new_val_var = codegen_state.var_name_generator("loopy_new_val")
        ptr_var = codegen_state.var_name_generator("loopy_ptr")
        sub_ecm = ecm.with_assignments(
            {
                old_val_var: TemporaryVariable(old_val_var, plain_dtype, shape=()),
                new_val_var: TemporaryVariable(new_val_var, plain_dtype, shape=()),
            }
        )
        subst = SubstitutionMapper(make_subst_func({lhs_expr: var(old_val_var)}))
        rhs_code = sub_ecm(
            subst(rhs_expr),
            prec=PREC_NONE,
            type_context=rhs_type_context,
            needed_dtype=plain_dtype,
        )
        ctype = self.target.dtype_to_typename(plain_dtype)
        if np_dtype.kind in "iu":
            return Block(
                [
                    Statement(f"{ctype} *{ptr_var} = &({lhs_code})"),
                    POD(self, plain_dtype, old_val_var),
                    POD(self, plain_dtype, new_val_var),
                    DoWhile(
                        Line(
                            f"!__atomic_compare_exchange_n({ptr_var}, "
                            f"&{old_val_var}, {new_val_var}, 0, "
                            "__ATOMIC_RELAXED, __ATOMIC_RELAXED)"
                        ),
                        Block(
                            [
                                Statement(
                                    f"{old_val_var} = __atomic_load_n("
                                    f"{ptr_var}, __ATOMIC_RELAXED)"
                                ),
                                Assign(new_val_var, rhs_code),
                            ]
                        ),
                    ),
                ]
            )
        uint_ctype = "uint32_t" if np_dtype == np.float32 else "uint64_t"
        old_u_var = codegen_state.var_name_generator("loopy_old_u")
        new_u_var = codegen_state.var_name_generator("loopy_new_u")
        return Block(
            [
                Statement(f"{ctype} *{ptr_var} = &({lhs_code})"),
                Statement(f"union {{ {ctype} f; {uint_ctype} u; }} {old_u_var}"),
                Statement(f"union {{ {ctype} f; {uint_ctype} u; }} {new_u_var}"),
                POD(self, plain_dtype, old_val_var),
                POD(self, plain_dtype, new_val_var),
                DoWhile(
                    Line(
                        f"!__atomic_compare_exchange_n(({uint_ctype} *) {ptr_var}, "
                        f"&{old_u_var}.u, {new_u_var}.u, 0, "
                        "__ATOMIC_RELAXED, __ATOMIC_RELAXED)"
                    ),
                    Block(
                        [
                            Statement(
                                f"{old_u_var}.u = __atomic_load_n("
                                f"({uint_ctype} *) {ptr_var}, __ATOMIC_RELAXED)"
                            ),
                            Statement(f"{old_val_var} = {old_u_var}.f"),
                            Assign(new_val_var, rhs_code),
                            Statement(f"{new_u_var}.f = {new_val_var}"),
                        ]
                    ),
                ),
            ]
        )


def _expr_contains(expr: Any, target: Any) -> bool:
    """Whether ``target`` appears anywhere inside pymbolic expression ``expr``."""
    from loopty.backends.exprs import walk

    return any(type(node) is type(target) and node == target for node in walk(expr))


def _c_direct_atomic_op(
    lhs_expr: Any, rhs_expr: Any, np_dtype: np.dtype
) -> tuple[str, Any] | None:
    """Detect ``lhs += delta`` or ``lhs |= delta`` for ``#pragma omp atomic``."""
    if isinstance(rhs_expr, prim.Sum):
        matches = [
            k
            for k, child in enumerate(rhs_expr.children)
            if type(child) is type(lhs_expr) and child == lhs_expr
        ]
        if len(matches) != 1:
            return None
        rest = tuple(c for k, c in enumerate(rhs_expr.children) if k != matches[0])
        if any(_expr_contains(c, lhs_expr) for c in rest):
            return None
        delta = rest[0] if len(rest) == 1 else prim.Sum(rest)
        return "+=", delta
    if isinstance(rhs_expr, prim.BitwiseOr) and np_dtype in (np.int32, np.int64):
        matches = [
            k
            for k, child in enumerate(rhs_expr.children)
            if type(child) is type(lhs_expr) and child == lhs_expr
        ]
        if len(matches) != 1:
            return None
        rest = tuple(c for k, c in enumerate(rhs_expr.children) if k != matches[0])
        if any(_expr_contains(c, lhs_expr) for c in rest):
            return None
        delta = rest[0] if len(rest) == 1 else prim.BitwiseOr(rest)
        return "|=", delta
    return None


class ExecutableCCode(_CCode):
    """Match the argument list the in-process C executor passes through ctypes."""

    def get_function_declaration(self, codegen_state, codegen_result, schedule_index):
        from cgen import FunctionDeclaration
        from loopy.schedule.tools import get_kernel_arg_info, get_subkernel_arg_info
        from loopy.target.c import FunctionDeclarationWrapper

        preambles, declaration = super().get_function_declaration(
            codegen_state, codegen_result, schedule_index
        )
        if not codegen_state.is_entrypoint:
            return preambles, declaration
        kernel = codegen_state.kernel
        host = get_kernel_arg_info(kernel)
        name = kernel.linearization[schedule_index].kernel_name
        device = get_subkernel_arg_info(kernel, name)
        if host.passed_names == device.passed_names:
            return preambles, declaration
        missing = set(device.passed_names) - set(host.passed_names)
        if missing:
            raise LoweringError(
                f"the C executor cannot pass {', '.join(sorted(missing))} to {name}"
            )
        args = [
            self.arg_to_cgen_declarator(
                kernel, arg, is_written=arg in device.written_names
            )
            for arg in host.passed_names
        ]
        return preambles, FunctionDeclarationWrapper(
            FunctionDeclaration(declaration.subdecl.subdecl, args)
        )


_ExecutableCCode = ExecutableCCode


class _ReadDeclining:
    """A target of loopty's, whose kernels loopy checks only with loopty's readings."""

    def preprocess(self, kernel: Any) -> Any:
        require_active(repr(kernel.name))
        return super().preprocess(kernel)

    def pre_codegen_entrypoint_check(self, kernel: Any, callables_table: Any) -> None:
        require_active(repr(kernel.name))
        super().pre_codegen_entrypoint_check(kernel, callables_table)


def _complex_argument(kind: Any) -> Any:
    """loopy's ctypes structure for a complex number, made from the number.

    loopy calls its structure with the number alone, which fills only the first
    of the two fields: the imaginary part of a numpy scalar was dropped, and a
    Python complex refused.
    """

    class Number(kind):
        def __init__(self, value: Any) -> None:
            value = complex(value)
            super().__init__(value.real, value.imag)

    Number.__name__ = Number.__qualname__ = kind.__name__
    return Number


class HostExecutor(CExecutor):
    """loopy's C executor, passing each scalar in the type the C declares it in."""

    @memoize_method
    def translation_unit_info(self, arg_to_dtype: Any = None) -> Any:
        info = super().translation_unit_info(arg_to_dtype)
        kernel = info.t_unit[self.entrypoint]
        names = get_kernel_arg_info(kernel).passed_names

        def passed(name: str, kind: Any) -> Any:
            arg = kernel.arg_dict[name]
            if not isinstance(arg, lp.ValueArg):
                return kind
            if arg.dtype.numpy_dtype == np.int32:
                return np.ctypeslib.as_ctypes_type(argument_dtype(arg))
            return _complex_argument(kind) if arg.dtype.is_complex() else kind

        for built in info.c_kernels:
            built._fn.argtypes = [
                passed(name, kind)
                for name, kind in zip(names, built._fn.argtypes, strict=True)
            ]
        return info


class _ProcessCompiler(CCompiler):
    """loopy's C compiler, with one build directory per process, removed at exit.

    Compiled shared libraries are also persisted in Loopty's content-addressed
    on-disk cache (:mod:`loopty.backends.disk_cache`) so cross-process runs skip
    redundant ``gcc``/``clang`` invocations when the C source, compiler
    identity, flags, and ABI match.
    """

    def __init__(self) -> None:
        # The compiler and flags of loopy's own C compiler, and the workarounds.
        flags = ["-std=c99", "-O3", "-fPIC", *compiler_workarounds("gcc")]
        super().__init__(cc="gcc", cflags=flags)
        self._owner = os.getpid()
        self._removed = False
        atexit.register(self._remove)

    def build(self, *args: Any, **kwargs: Any) -> Any:
        # Loopy 2025.2 calls codepy's deprecated Toolchain.copy internally.
        # Keep every other diagnostic, including compiler warnings.
        with ignored_warnings(
            r"'.*Toolchain\.copy' is deprecated",
            DeprecationWarning, r"loopy\.target\.c\.c_execution$",
        ):
            return self._build_in_process(*args, **kwargs)

    def _disk_cache_key(
        self,
        name: str,
        code: str,
        *,
        debug: bool = False,
        extra_build_options: Any = (),
    ) -> tuple[str, str]:
        from loopty.backends.disk_cache import native_lib_key

        tc = self.toolchain
        so_ext = str(getattr(tc, "so_ext", ".so") or ".so")
        key = native_lib_key(
            cc=str(getattr(tc, "cc", "gcc")),
            c_source=code,
            cflags=(*getattr(tc, "cflags", ()), *extra_build_options),
            ldflags=tuple(getattr(tc, "ldflags", ())),
            libraries=tuple(getattr(tc, "libraries", ())),
            library_dirs=tuple(getattr(tc, "library_dirs", ())),
            include_dirs=tuple(getattr(tc, "include_dirs", ())),
            defines=tuple(getattr(tc, "defines", ())),
            undefines=tuple(getattr(tc, "undefines", ())),
            fn_name=name,
            debug=bool(debug),
            source_suffix=str(getattr(self, "source_suffix", "c")),
            kind="loopy_c_so",
        )
        return key, so_ext

    def _build_in_process(self, *args: Any, **kwargs: Any) -> Any:
        if self._owner != os.getpid():
            self.tempdir = tempfile.mkdtemp(prefix="tmp_loopy")
            self._owner = os.getpid()
            self._removed = False

        import ctypes
        from pathlib import Path

        from loopty.backends.disk_cache import (
            cache_root,
            get_native_lib,
            put_native_lib,
        )

        name = args[0] if len(args) >= 1 else kwargs.get("name", "")
        code = args[1] if len(args) >= 2 else kwargs.get("code", "")
        debug = args[2] if len(args) >= 3 else kwargs.get("debug", False)
        extra_opts = (
            args[5] if len(args) >= 6 else kwargs.get("extra_build_options", ())
        )

        cache_key: str | None = None
        so_ext = ".so"
        if isinstance(name, str) and isinstance(code, str) and cache_root() is not None:
            cache_key, so_ext = self._disk_cache_key(
                name, code, debug=bool(debug), extra_build_options=extra_opts
            )
            cached = get_native_lib(cache_key, suffix=so_ext)
            if cached is not None:
                try:
                    return ctypes.CDLL(str(cached))
                except OSError:
                    # Corrupted or incompatible cached binary: evict and rebuild.
                    try:
                        cached.unlink(missing_ok=True)
                    except OSError:
                        pass

        if self._removed:
            # An earlier-registered application exit handler can still build.
            # Its build must clean up here since our exit handler already ran.
            with tempfile.TemporaryDirectory(
                prefix="tmp_loopy", ignore_cleanup_errors=True
            ) as directory:
                late = copy.copy(self)
                late.tempdir = directory
                built = CCompiler.build(late, *args, **kwargs)
                if cache_key is not None and getattr(built, "_name", None):
                    stored = put_native_lib(
                        cache_key,
                        Path(built._name),
                        suffix=so_ext,
                        meta={"fn_name": name, "cc": str(self.toolchain.cc)},
                    )
                    if stored is not None:
                        try:
                            return ctypes.CDLL(str(stored))
                        except OSError:
                            pass
                return built

        built = super().build(*args, **kwargs)
        if cache_key is not None and getattr(built, "_name", None):
            stored = put_native_lib(
                cache_key,
                Path(built._name),
                suffix=so_ext,
                meta={"fn_name": name, "cc": str(self.toolchain.cc)},
            )
            if stored is not None:
                try:
                    return ctypes.CDLL(str(stored))
                except OSError:
                    pass
        return built

    def _tempname(self, name: str) -> str:
        """``name`` as it is, so that codepy keeps a kernel's source in its entry."""
        return name

    def _remove(self) -> None:
        if self._owner == os.getpid():
            self._removed = True
            shutil.rmtree(self.tempdir, ignore_errors=True)


class _CudaExpressions(NumpyArithmetic, ExpressionToCudaCExpressionMapper):
    """CUDA C expression mapper with NumPy arithmetic and FP16 conversion."""

    _in_half_lhs = False

    def make_subscript(self, array: Any, base_expr: Any, subscript: Any) -> Any:
        is_promoted_temp = isinstance(
            array, lp.TemporaryVariable
        ) and array.address_space in (lp.AddressSpace.LOCAL, lp.AddressSpace.PRIVATE)
        sub = super().make_subscript(array, base_expr, subscript)
        if (
            not self._in_half_lhs
            and not is_promoted_temp
            and isinstance(array.dtype, NumpyType)
            and array.dtype.numpy_dtype == np.float16
        ):
            return prim.Variable("__half2float")(sub)
        return sub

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

    def map_sum(self, expr: Any, type_context: Any) -> Any:
        return self._never_fused("add", expr, type_context, super().map_sum)

    def map_product(self, expr: Any, type_context: Any) -> Any:
        return self._never_fused("mul", expr, type_context, super().map_product)

    def _never_fused(
        self, operation: str, expr: Any, type_context: Any, plain: Any
    ) -> Any:
        """``__dadd_rn(a, b)`` for ``a + b``, where the kernel has an exact result.

        nvcc fuses ``a * b + c`` unless told not to, and never these functions
        (Mathematical Functions, "Intrinsic Functions", in NVIDIA's CUDA guide).
        """
        if CUDA_NO_CONTRACTION_NOTE not in (text for _, text in self.kernel.preambles):
            return plain(expr, type_context)
        context = self._literal_context(expr, type_context)

        def c_type(operand: Any) -> np.dtype:
            if isinstance(operand, int | float) and not isinstance(operand, np.generic):
                literal = {"d": np.float64, "i": np.int64}.get(context, np.float32)
                return np.dtype(literal)
            dtype = self.infer_type(operand).numpy_dtype
            return np.dtype(np.float32) if dtype == np.float16 else dtype

        first, *rest = expr.children
        sign = isinstance(first, int | float) and first == -1 and len(rest) == 1
        if operation == "mul" and sign:
            # A sign rounds nothing, and fused or not it gives the same number.
            return plain(expr, type_context)
        result, dtype = self.rec(first, context), c_type(first)
        for operand in rest:
            code, other = self.rec(operand, context), c_type(operand)
            common = _c_result(dtype, other)
            assert common is not None
            dtype = common
            if dtype.kind == "f":
                letter = "d" if dtype == np.float64 else "f"
                result = prim.Variable(f"__{letter}{operation}_rn")(result, code)
            else:
                result = type(expr)((result, code))
        return result


class _LooptyCudaCode(_BaseCudaCode):
    """CUDA AST builder with NumPy arithmetic, warp-shuffle, and FP16 conversion."""

    def preamble_generators(self) -> Any:
        def on_device(info: Any) -> Any:
            """loopy's own helpers, of an integer power, which it writes for C."""
            for generate in inherited:
                for tag, text in generate(info):
                    yield tag, for_device(text)

        inherited = super().preamble_generators()
        return [on_device, numpy_arithmetic_preambles]

    @property
    def known_callables(self) -> Any:
        return super().known_callables | intrinsic_callables(opencl=False)

    def get_expression_to_c_expression_mapper(self, codegen_state: Any) -> Any:
        return _CudaExpressions(codegen_state)

    def get_c_expression_to_code_mapper(self) -> Any:
        return _CText()

    def get_temporary_var_declarator(self, codegen_state: Any, tv: Any) -> Any:
        if (
            tv.address_space in (lp.AddressSpace.LOCAL, lp.AddressSpace.PRIVATE)
            and isinstance(tv.dtype, NumpyType)
            and tv.dtype.numpy_dtype == np.float16
        ):
            tv = tv.copy(dtype=NumpyType(np.float32))
        return super().get_temporary_var_declarator(codegen_state, tv)

    def emit_assignment(self, codegen_state: Any, insn: Any) -> Any:
        from cgen import Assign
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
        ) and lhs_var.address_space in (
            lp.AddressSpace.LOCAL,
            lp.AddressSpace.PRIVATE,
        ):
            lhs_code = ecm(insn.assignee, prec=PREC_NONE, type_context=None)
            rhs_code = ecm(
                insn.expression, prec=PREC_NONE, type_context="f", needed_dtype=f32
            )
            return Assign(lhs_code, rhs_code)

        prev_flag = ecm._in_half_lhs
        ecm._in_half_lhs = True
        try:
            lhs_code = ecm(insn.assignee, prec=PREC_NONE, type_context=None)
        finally:
            ecm._in_half_lhs = prev_flag
        rhs_code = ecm(
            insn.expression, prec=PREC_NONE, type_context="f", needed_dtype=f32
        )
        return Assign(lhs_code, f"__float2half_rn({rhs_code})")


class InKernelCudaTarget(_ReadDeclining, _BaseCudaTarget):
    """Module-level CUDA target integrated with loopty's declining arithmetic."""

    def dtype_to_typename(self, dtype: Any) -> str:
        if isinstance(dtype, NumpyType) and dtype.numpy_dtype.kind == "c":
            raise LoweringError(
                f"the kernel computes with {dtype.numpy_dtype}, and loopty writes no "
                "complex numbers for CUDA; split them into a real and an imaginary "
                'array each: Schedule(k, target="cuda").split_complex()'
            )
        return super().dtype_to_typename(dtype)

    def get_device_ast_builder(self) -> Any:
        return _LooptyCudaCode(self)


def _make_cuda_target(arch: str) -> Any:
    """Build an :class:`InKernelCudaTarget` for ``arch``."""
    return InKernelCudaTarget(arch)
