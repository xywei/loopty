"""Lowering: from a checked term to a loopy kernel.

There is no translation of the expression language. loopty and lanky both use
pymbolic, and loopy's instructions are pymbolic too, so a term's index and
scalar expressions are already in the target language. The work is structural:
statement domains become the ``lp.make_kernel`` domains, each
:class:`~loopty.term.Stmt` becomes one instruction with its own iname set,
:class:`~loopty.term.Reduction` becomes ``lp.Reduction``, and argument shapes and
dtypes come from the :class:`~loopty.term.ArrType` of each parameter.

Two things are nevertheless rebuilt rather than passed through.

*lanky's nodes are rebuilt as plain pymbolic nodes.* lanky's expression classes
subclass pymbolic's, but they redefine ``==`` to build a proposition instead of
answering a bool, and loopy compares expressions for equality everywhere. So
:class:`ExpressionLowerer` walks the term and reconstructs it out of
``pymbolic.primitives`` nodes. The mapper dispatch is the ordinary one, which is
exactly why lanky's decision to subclass pays off here.

*A ragged axis becomes what it already is in memory.* For
``val: Arr[Fin[n], Fin[cnt], Real]`` the term indexes ``val[r, j]`` in the array's
own index-type axes; storage is a flat buffer plus an offsets array, so the
lowered access is ``val[off[r] + j]``. The loop bound ``cnt[r]`` is not
expressible in isl, and does not have to be: loopy takes a domain parameter whose
value is assigned to a scalar temporary inside the enclosing loop, so
``{ [j] : 0 <= j < cnt_r }`` with ``cnt_r = off[r+1] - off[r]`` generates exactly
the C loop a CSR product wants. Naming that parameter is the one piece of
vocabulary shared between the tracer, which builds the domains, and this module,
which reads them: :data:`COUNT_PARAM` is the direct spelling and
:data:`COUNT_PARAM_REFLECTED` the one the tracer produces when it reflects the
non-affine term ``cnt[r]`` into a fresh isl parameter. Both are recognized, by
:func:`loopty.flow.ragged_bound_params`, which is also how the access collector
lists the read the assignment makes; the spellings live in :mod:`loopty.term`.

*An array over a polyhedral domain is stored in the layout the lowering is
given* (:mod:`loopty.domain`). The domain itself needs nothing: a statement's
domain already carries the constraints of the fibers it runs over, so the
triangle is a triangular loop nest. Only the address is the layout's. Boxed, a
single domain is an array of the box's shape and ``L[i, j]`` is left to loopy;
a union's pieces follow one another in a flat buffer, each boxed, at a base that
is a sum of the boxes before it. Packed, ``L[i, j]`` is ``L[off_L[i] + j]``
through a table of row starts that the executor computes from the domain and
passes in, as it passes a ragged array's offsets.

An extent of a box can be negative at some sizes, ``n - 1`` at ``n = 0`` for
``Sigma[i: Fin[n], Fin[i]]``, where the domain is empty and its box has no
cells. Such an extent is no shape and no part of a base: a single domain whose
box has one is a flat buffer addressed row-major (:func:`box_is_shape`), and a
piece after one starts at a value argument the executor computes
(:meth:`_Builder.piece_base`), since a term would put it a cell or more away.
"""

from __future__ import annotations

import atexit
import copy
import dataclasses
import functools
import math
import os
import re
import shutil
import tempfile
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
from loopy.library.reduction import MaxReductionOperation, MinReductionOperation
from loopy.symbolic import IdentityMapper, TypeCast, set_to_cond_expr
from loopy.symbolic import Reduction as LoopyReduction
from loopy.target.c import CASTBuilder, CFamilyASTBuilder, CMathCallable
from loopy.target.c.c_execution import CCompiler
from loopy.target.c.codegen.expression import (
    CExpressionToCodeMapper,
    ExpressionToCExpressionMapper,
)
from loopy.target.cuda import ExpressionToCudaCExpressionMapper
from loopy.target.pyopencl import (
    ExpressionToPyOpenCLCExpressionMapper,
    PyOpenCLCASTBuilder,
    PyOpenCLPythonASTBuilder,
)
from loopy.types import NumpyType
from pymbolic.mapper import Mapper
from pymbolic.mapper.stringifier import PREC_COMPARISON, PREC_PRODUCT, PREC_SUM
from pytools.tag import UniqueTag, tag_dataclass

from loopty.contract import CONVERSIONS, array_storage, compiled_storage
from loopty.cuda.target import CudaTarget as _BaseCudaTarget
from loopty.cuda.target import _CudaCode as _BaseCudaCode
from loopty.domain import STORAGES, Union
from loopty.flow import (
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
from loopty.idx import linearize
from loopty.isl_reading import affine_form, declining, require_active
from loopty.library import called_symbols, lowered_call, register_callables
from loopty.named import to_named, to_named_set
from loopty.names import check_names, rename
from loopty.operations import (
    CODE_DIGEST,
    OPERATIONS,
    NumpyArithmetic,
    ScalarLiteral,
    intrinsic_callables,
    numpy_arithmetic_preambles,
)
from loopty.promotion import MATH_FUNCTIONS, Promotion
from loopty.term import (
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
    subtracted,
)

if TYPE_CHECKING:
    from loopty.layout import Layout

__all__ = [
    "COUNT_PARAM",
    "COUNT_PARAM_REFLECTED",
    "C_COUNTER_DTYPE",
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
    "LoweringError",
    "Lowering",
    "SourceCTarget",
    "allows_contraction",
    "array_dtype",
    "count_param_name",
    "count_param_names",
    "heap_temporaries",
    "is_library_name",
    "is_reserved",
    "lower",
    "lower_generic",
    "numpy_dtype",
    "pyopencl_installed",
    "require_pyopencl",
    "target_for",
    "with_host_flags",
]

_LANG_VERSION = (2018, 2)

#: The C compiler flag that keeps ``a * b + c`` two roundings, set on a kernel
#: with an ``exact`` output (see :func:`allows_contraction`). GCC and clang both
#: take it, and GCC ignores the standard pragma below. loopy compiles with
#: ``-std=c99``, in which GCC does not contract anyway, but clang does, and the
#: flag says so rather than leaving it to the compiler.
NO_CONTRACTION_FLAG = "-ffp-contract=off"

#: The C compiler flag that makes signed integer overflow wrap round, as numpy's
#: integer arithmetic does, set on every kernel the C target builds. C leaves
#: the overflow undefined, and GCC at ``-O3`` folds ``x[i] + 1 > x[i]`` to true
#: where numpy wraps ``2**63 - 1`` round to the smallest ``int64`` and finds it
#: false; ``Nat`` and ``Int`` hold the whole ``int64`` range since #101. GCC and
#: clang both take it; OpenCL C has no such build option (note 20).
WRAP_FLAG = "-fwrapv"

#: The C compiler flag that says a math library call sets no ``errno``, set on
#: every kernel the C target builds. C lets ``sinh`` or ``sqrt`` set
#: ``errno``, so without it a compiler must make each call where the source
#: makes it: a call whose inputs do not change in an inner loop stays in that
#: loop, and ``sqrt`` stays a library call rather than a vector instruction.
#: No loopty kernel can read ``errno``, and GCC and clang document the flag as
#: dropping that side effect alone, so it changes no value. A quadrature whose
#: nodes are mapped by ``sinh`` and ``cosh`` in the outer loop ran 15 times
#: faster with it (the same outputs, bit for bit).
MATH_ERRNO_FLAG = "-fno-math-errno"

#: The flags every kernel the C target builds has, before any step's.
C_FLAGS = (WRAP_FLAG, MATH_ERRNO_FLAG)

#: The type the C target declares its loop counters in. loopy declares them
#: in its index type, ``int32``, and under :data:`WRAP_FLAG` a 32-bit counter
#: in a subscript such as ``O[n * ro[t] + i]`` may wrap round, so GCC cannot
#: prove the address affine in ``i`` and leaves the loop scalar ("not
#: vectorized"); with a 64-bit counter the same loop, built with the same
#: flags, is vectorized. Only the declaration changes. loopy still types a
#: loop variable as ``int32``, so every operation, conversion and helper it
#: writes is the one it wrote, and a counter, which stays below its loop's
#: bound, has the value it had; where an operation of loop variables could
#: leave 32 bits, the lowering computes it in 64 bits already (#149). The
#: sizes are still passed as ``int32``, and OpenCL keeps 32-bit counters.
C_COUNTER_DTYPE = np.dtype(np.int64)


#: GCC's own spelling of the flag in the source, behind a guard that keeps it
#: from any other compiler. The flag pins the build loopty runs; this pins the
#: source that ``loopty run --emit-code`` prints, which someone may compile by
#: hand with GCC in a GNU dialect, where GCC contracts by default whenever
#: ``-march`` gives it an FMA instruction. GCC documents the ``optimize``
#: pragma as meant for debugging; here it asks for less optimization, not
#: more, and for exactly the one thing the flag asks for.
GCC_NO_CONTRACTION_PRAGMA = (
    "#if defined(__GNUC__) && !defined(__clang__)\n"
    '#pragma GCC optimize ("fp-contract=off")\n'
    "#endif"
)

#: The pragmas that ask the same in the source, per target. C99's is honoured
#: by clang and ignored by GCC, which :data:`GCC_NO_CONTRACTION_PRAGMA` and the
#: flag cover. OpenCL C may contract by default and has no build option to stop
#: it, so there the pragma is the way.
NO_CONTRACTION_PRAGMAS = {
    "c": f"#pragma STDC FP_CONTRACT OFF\n{GCC_NO_CONTRACTION_PRAGMA}",
    "c-source": f"#pragma STDC FP_CONTRACT OFF\n{GCC_NO_CONTRACTION_PRAGMA}",
    "wasm": "#pragma STDC FP_CONTRACT OFF",
    "opencl": "#pragma OPENCL FP_CONTRACT OFF",
}

#: Where the pragma sorts among loopy's own preambles: after OpenCL's extension
#: pragmas (``00_``) and before the includes (``10_``).
_NO_CONTRACTION_TAG = "05_loopty_fp_contract"

#: The headers a power needs on the C targets (:func:`_power_preambles`).
POWER_INCLUDES = "#include <stdint.h>\n#include <math.h>"

#: Where they sort among loopy's preambles: after the pragma above, and before
#: loopy's definition of an integer power (``07_``), which needs ``int32_t``.
_POWER_TAG = "06_loopty_power"

#: The header a power of a complex base needs there too, for ``double complex``
#: in the signature of loopy's integer power; only a term with complex values
#: gets it, since it defines ``I``.
_COMPLEX_INCLUDE = "#include <complex.h>"


class LoweringError(TypeError):
    """A term that cannot be handed to loopy as it stands.

    Raised rather than guessed at: a silently wrong lowering would be checked
    against nothing, since the isl obligations are stated about the term and not
    about the generated code.
    """


def count_param_name(counts: str, iname: str) -> str:
    """The domain parameter standing for a ragged bound; see :data:`COUNT_PARAM`."""
    return COUNT_PARAM.format(counts=counts, iname=iname)


# {{{ dtypes and targets


def numpy_dtype(sort: Any) -> np.dtype:
    """The numpy dtype a lanky sort or an index type is stored in.

    ``Real`` is double precision, ``Nat`` and ``Int`` are 64-bit, as numpy's
    integers are (#101), ``Bool`` is a byte, and an index type such as
    ``Fin[m]``, which is the element type of a column-index array, is 32-bit,
    which is what an index into an array is on every target loopy generates
    for. A numpy dtype or scalar type is itself, and Python's ``float`` and
    ``complex`` are double precision, which is how
    :func:`loopty.contract.native_storage` has them stored natively too. The
    rule is :func:`loopty.contract.compiled_storage`, which the contract reads
    too: a value of an integral sort outside the range it is stored in is
    refused there (:func:`loopty.contract.integral_range`).
    """
    dtype = compiled_storage(sort)
    if dtype is None:
        raise LoweringError(f"no numpy dtype for {sort!r}")
    return dtype


def array_dtype(term: Term, name: str, sort: Any) -> np.dtype:
    """The numpy dtype the array ``name`` of ``term`` is stored in.

    :func:`numpy_dtype` of its element sort, except for an integral array a
    checked point of a program reads, which is 64 bits wide
    (:func:`loopty.contract.array_storage`, #128).
    """
    dtype = array_storage(term, name, sort)
    if dtype is None:
        raise LoweringError(f"no numpy dtype for {sort!r}")
    return dtype


class _HostCodeWithoutConditionals(CFamilyASTBuilder):
    """The host code of :class:`InProcessCTarget`, which holds no ``if``."""

    @property
    def can_implement_conditionals(self) -> bool:
        return False


class _CExpressions(NumpyArithmetic, ExpressionToCExpressionMapper):
    """loopy's C expressions, with ``//``, ``%``, ``<<`` and ``>>`` numpy's."""


#: The operations C binds more loosely than a comparison, or than ``<`` where
#: the comparison is ``==``, and Python more tightly or as tightly.
_LOOSER_IN_C = (prim.BitwiseAnd, prim.BitwiseXor, prim.BitwiseOr, prim.Comparison)


class _CText(CExpressionToCodeMapper):
    """loopy's printer of C expressions, with C's precedence and the term's nesting.

    loopy prints by pymbolic's precedences, which are Python's: there ``&``,
    ``^`` and ``|`` bind more tightly than a comparison, and every comparison
    as tightly as any other. C binds a comparison more tightly than ``&``,
    ``^`` and ``|``, and ``<`` more tightly than ``==``. So ``(k[i] ^ 1) == 0``
    was printed ``k[i] ^ 1 == 0``, which C reads as ``k[i] ^ (1 == 0)``, and
    ``k[i] < (k[i] ^ 1)`` as ``k[i] < k[i] ^ 1``, ``(k[i] < k[i]) ^ 1``, true
    at every ``k``. An operand of a comparison that is one of these is
    bracketed (note 20). A sum or a product nested after the first operand of
    another is bracketed too, so that C adds and multiplies in the order the
    term does (note 25).
    """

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
        """A sum, with a sum after its first operand in brackets.

        pymbolic prints a sum of sums flat, since addition is associative, and
        C adds from the left: ``x[i] + (y[i] + z[i])`` was ``x[i] + y[i] +
        z[i]``, rounded otherwise than numpy rounds it, and ``1.0 + (k[i] +
        j[i])`` was added in double, where numpy adds the integers first and
        wraps round. A sum the term nests to the left prints as before.
        """
        first, *rest = expr.children
        parts = [self.rec(first, PREC_SUM)] + [
            self.rec_with_force_parens_around(
                child, PREC_SUM, force_parens_around=(prim.Sum,)
            )
            for child in rest
        ]
        return self.parenthesize_if_needed(" + ".join(parts), enclosing_prec, PREC_SUM)

    def map_product(self, expr: Any, enclosing_prec: int) -> str:
        """A product, with a product after its first operand in brackets.

        As :meth:`map_sum`: ``1.0 * (k[i] * j[i])`` was ``1.0 * k[i] * j[i]``,
        which C multiplies in double from the left, where numpy multiplies the
        integers first. A quotient, a floor division or a remainder is in
        brackets anywhere, as loopy puts it.
        """
        around = (prim.Quotient, prim.FloorDiv, prim.Remainder)
        first, *rest = expr.children
        parts = [
            self.rec_with_force_parens_around(
                first, PREC_PRODUCT, force_parens_around=around
            )
        ] + [
            self.rec_with_force_parens_around(
                child, PREC_PRODUCT, force_parens_around=(*around, prim.Product)
            )
            for child in rest
        ]
        # Spaces keep ``* *z`` from reading as a dereference, as loopy's do.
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
    """loopy's max reduction, started from a value its type inference reads.

    loopy 2025.2 starts a max from ``-HUGE_VAL`` (``-INFINITY`` for a
    ``float``) and an integer one from ``LONG_MIN``, names its C target's
    type inference does not know ("name not known in type inference:
    HUGE_VAL"). These start from the same values as numbers of the type,
    ``-inf`` and the smallest integer, which loopy writes as ``-INFINITY``
    and as a literal.
    """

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
    """``sign * inf`` of a floating ``dtype``; the far end of an integer one.

    The smallest ``int64`` is written as one more than it, less one: C reads
    ``-9223372036854775808`` as the negation of a constant no signed type
    holds.
    """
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
    """The platform's exp2, which has the argument and result types of exp.

    loopy 2025.2 knows neither ``log2`` nor ``exp2``. C has both, ``exp2f``
    for a ``float``, and OpenCL C both, of either type.
    """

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

    from loopty.cuda.target import detect_cuda_arch

    if isinstance(target, str) and target.startswith("cuda:"):
        return target.split(":", 1)[1].strip()
    env_arch = os.environ.get("LOOPTY_CUDA_ARCH", "").strip()
    if env_arch:
        return env_arch
    return detect_cuda_arch()


@tag_dataclass
class HostThreads(UniqueTag):
    """A loop whose iterations run on the host's threads: ``Schedule.parallel``.

    loopy 2025.2's C target has no parallel loop; loopy runs a loop with
    this tag in sequence, as any loop with no implementation tag, and the C
    code builders of loopty (:class:`_CCode`) put ``#pragma omp parallel for``
    before it, with every temporary its iterations write private to each
    thread. The kernel is then built with ``-fopenmp`` (:data:`OPENMP_FLAG`).
    """


@tag_dataclass
class HostLanes(UniqueTag):
    """A loop whose iterations run in the host's vector lanes: ``Schedule.simd``.

    ``#pragma omp simd`` before the loop, with the temporaries its iterations
    write private to each lane, built with ``-fopenmp-simd``
    (:data:`OPENMP_SIMD_FLAG`), which honours the pragma and links nothing.
    """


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


def _host_pragma(codegen_state: Any, iname: str) -> str | None:
    """The OpenMP pragma before the loop over ``iname``, or ``None``.

    Every temporary an instruction inside the loop writes is a variable of
    the function in loopy's code, declared once at its top, so each thread
    (or lane) needs its own: ``private`` where nothing outside the loop
    writes it too, ``firstprivate`` where something does, so that what it
    held before the loop is what each thread starts from. One that a
    statement outside the loop reads stays shared: a window of a program's
    array, kept per row and read after the loop, is one.
    """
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
    # private copy would leave what the iterations stored with the threads,
    # and the read after the loop would see the copy declared at the top,
    # never stored. Distinct iterations store distinct cells of it, or the
    # step was refused with the pair that touches one cell from two iterations.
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
    """The loops in vector lanes that enclose a loop over ``iname``.

    Read from the code's own loop nest (loopy's linearization), so the answer
    holds however the nest came about: the order a body was written in, a
    reordering step, or loopy's choice between two statements' loops.
    """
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


class _CCode(CASTBuilder):
    """The device code of loopty's C targets: loopy's, with numpy's arithmetic.

    ``//``, ``%``, ``<<`` and ``>>`` are calls of functions defined as numpy
    defines them (:mod:`loopty.operations`), whose definitions are preambles,
    and expressions are printed with C's precedence (:class:`_CText`). A loop
    on the host's threads or lanes gets its OpenMP pragma
    (:func:`_host_pragma`).
    """

    @property
    def known_callables(self) -> Any:
        callables = super().known_callables
        callables.update(intrinsic_callables(opencl=False))
        return callables

    def preamble_generators(self) -> Any:
        return [*super().preamble_generators(), numpy_arithmetic_preambles]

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

    def get_expression_to_c_expression_mapper(self, codegen_state: Any) -> Any:
        return _CExpressions(codegen_state)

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
    """A target of loopty's, whose kernels loopy checks only with loopty's readings.

    loopy calls ``preprocess`` while it preprocesses a kernel, before its
    bounds check, and ``pre_codegen_entrypoint_check`` before it generates
    code, and both refuse outside :func:`loopty.isl_reading.declining`: a
    kernel loopty built is written for loopty's readings of its subscripts
    and guards, and loopy's code cache, whose key does not say which readings
    made an entry, would serve code made outside to a run inside (see
    :mod:`loopty.isl_reading`). A kernel served from the cache was made
    inside, since nothing outside gets that far.
    """

    def preprocess(self, kernel: Any) -> Any:
        require_active(repr(kernel.name))
        return super().preprocess(kernel)

    def pre_codegen_entrypoint_check(self, kernel: Any, callables_table: Any) -> None:
        require_active(repr(kernel.name))
        super().pre_codegen_entrypoint_check(kernel, callables_table)


class _ProcessCompiler(CCompiler):
    """loopy's C compiler, with one build directory per process, removed at exit.

    loopy 2025.2's ``CCompiler`` makes a directory with ``tempfile.mkdtemp``
    when it is made, builds every kernel it is given there (the source, the
    shared library the kernel runs from, codepy's lock), and nothing removes
    it. ``lp.ExecutableCTarget`` makes a compiler with each target, and loopty
    makes a target with each kernel it lowers, so every run left a
    ``tmp_loopy*`` directory in ``$TMPDIR`` per kernel, and an empty one where
    nothing was compiled (#335, note 34 in ``docs/loopy-notes.md``). Every
    :class:`InProcessCTarget` builds with the one compiler of its process
    instead (:func:`_process_compiler`), and the process removes its directory
    when it exits.

    Not before: a library a kernel was loaded from stays mapped into the
    process, so removing the files at exit takes nothing from a kernel in use,
    while codepy, building into a cache directory that is gone, waits forever
    for its lock there. codepy keys its cache by the source and the
    toolchain's command line, the kernel's build options included, so the
    kernels of every target share the directory, and a kernel built twice in
    a process is compiled once (:meth:`_tempname`).

    A forked child allocates its own directory on its first build. Only its
    owner removes a directory. A build in a later exit handler uses a fresh
    temporary directory for that call.
    """

    def __init__(self) -> None:
        super().__init__()
        self._owner = os.getpid()
        self._removed = False
        atexit.register(self._remove)

    def build(self, *args: Any, **kwargs: Any) -> Any:
        # Loopy 2025.2 calls codepy's deprecated Toolchain.copy internally.
        # Keep every other diagnostic, including compiler warnings.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", r"'.*Toolchain\.copy' is deprecated",
                DeprecationWarning, r"loopy\.target\.c\.c_execution$",
            )
            return self._build_in_process(*args, **kwargs)

    def _build_in_process(self, *args: Any, **kwargs: Any) -> Any:
        if self._owner != os.getpid():
            self.tempdir = tempfile.mkdtemp(prefix="tmp_loopy")
            self._owner = os.getpid()
            self._removed = False
        if self._removed:
            # An earlier-registered application exit handler can still build.
            # Its build must clean up here since our exit handler already ran.
            with tempfile.TemporaryDirectory(
                prefix="tmp_loopy", ignore_cleanup_errors=True
            ) as directory:
                late = copy.copy(self)
                late.tempdir = directory
                return CCompiler.build(late, *args, **kwargs)
        return super().build(*args, **kwargs)

    def _tempname(self, name: str) -> str:
        """``name`` as it is, so that codepy keeps a kernel's source in its entry.

        loopy's ``build`` names the source ``code.c`` in the directory itself,
        and codepy joins that name to the entry of its cache the kernel's hash
        names, where an absolute path stays what it is: every kernel's source
        went to the one file. A kernel built again after another failed
        codepy's check of the source it kept ("hash collision in compiler
        cache", a warning) and was compiled again. A relative name is a file
        of the entry.
        """
        return name

    def _remove(self) -> None:
        if self._owner == os.getpid():
            self._removed = True
            shutil.rmtree(self.tempdir, ignore_errors=True)


@functools.cache
def process_compiler() -> _ProcessCompiler:
    """The default C compiler shared by this process."""
    return _ProcessCompiler()


_process_compiler = process_compiler


class _ProcessCTarget(lp.ExecutableCTarget):
    """Ordinary Loopy code generation with Loopty's process-local compiler.

    Put kernel-specific flags in Loopy build_options. They survive pickling
    and participate in the compiler cache key without mutating the toolchain.
    """

    def __init__(self, compiler: Any = None, fortran_abi: bool = False) -> None:
        if compiler is None:
            compiler = _process_compiler()
        super().__init__(compiler=compiler, fortran_abi=fortran_abi)

    def __getstate__(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items() if key != "compiler"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.compiler = _process_compiler()


class InProcessCTarget(_ReadDeclining, _ProcessCTarget):
    """``lp.ExecutableCTarget``, with every condition in the code that runs.

    loopy hoists a condition shared by every instruction of a kernel as far out
    as the iname it names allows, and one that names no iname, such as a
    ``if flag:`` or ``if a > 0.5:`` around the whole body, goes out of the
    device function into the host code around its call. ``lp.ExecutableCTarget``
    generates that host code and never runs it: its executor calls the device
    function directly. So the guard was gone and the body ran unconditionally
    (#90). With host code that cannot hold a condition, loopy hoists the guard
    no further than the device function's body, and it is emitted there.
    Note 18 in ``docs/loopy-notes.md`` has the details.

    Its device code writes ``//``, ``%``, ``<<`` and ``>>`` as numpy computes
    them (:class:`_CCode`, note 20), and the definitions are hashed in, with
    the plan and the lowering, so that loopy's cache keeps no code of other
    ones (:data:`loopty.operations.CODE_DIGEST`). loopy checks and generates
    its kernels only inside :func:`loopty.isl_reading.declining`
    (:class:`_ReadDeclining`).

    It builds with the compiler of its process (:class:`_ProcessCompiler`),
    whose directory is removed when the process exits, unless it is given
    another. A compiler is not part of a pickled target: loopy's persistent
    caches keep kernels with their targets, and a compiler's directory is the
    process's that made it, gone once that process exits, so a target read
    back builds with the compiler of the process reading it. One pickled by
    loopty 0.4.0 or before, with its compiler, drops it too.
    """

    hash_fields = (*lp.ExecutableCTarget.hash_fields, "arithmetic")
    arithmetic = CODE_DIGEST

    def get_host_ast_builder(self) -> Any:
        return _HostCodeWithoutConditionals(self)

    def get_device_ast_builder(self) -> Any:
        return _ExecutableCCode(self)


class SourceCTarget(_ReadDeclining, lp.CTarget):
    """``lp.CTarget``, whose code is only printed, with numpy's arithmetic.

    The source ``loopty run --emit-code`` prints for target ``c-source``: the
    device code of :class:`InProcessCTarget`, with no host code, and made, as
    its is, inside :func:`loopty.isl_reading.declining`.
    """

    hash_fields = (*lp.CTarget.hash_fields, "arithmetic")
    arithmetic = CODE_DIGEST

    def get_device_ast_builder(self) -> Any:
        return _CCode(self)


class _LaunchWithoutConditionals(PyOpenCLPythonASTBuilder):
    """The host code of :class:`InKernelOpenCLTarget`, which holds no ``if``."""

    @property
    def can_implement_conditionals(self) -> bool:
        return False


class _OpenCLExpressions(NumpyArithmetic, ExpressionToPyOpenCLCExpressionMapper):
    """loopy's OpenCL C expressions, with numpy's arithmetic.

    A complex number is a struct in OpenCL C, pyopencl's ``cdouble_t`` or
    ``cfloat_t``, which ``==`` and ``!=`` do not compare: loopy wrote ``z[i]
    == w[i]`` as it is, and the kernel did not build (#158). numpy compares
    two complex numbers by both parts, in the complex type of the two, a
    real operand taken with a zero imaginary part, and so does
    :meth:`map_comparison`.
    """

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
        identity = 0 if isinstance(expr, prim.Sum) else 1
        children = tuple(
            child for child in expr.children
            if not (isinstance(child, int | np.integer) and child == identity)
        )
        if not children:
            return identity
        if len(children) == 1 and self.infer_type(children[0]).numpy_dtype == dtype:
            return self.rec(children[0], type_context)
        if all(isinstance(child, int | np.integer) for child in children):
            # OpenCL array dimensions at file scope must be integer constant
            # expressions. Builtins such as as_int do not qualify, even when
            # every operand is a literal. Fold in the same signed width.
            combine = sum if isinstance(expr, prim.Sum) else math.prod
            value = combine(int(child) for child in children)
            half = 1 << (8 * dtype.itemsize - 1)
            signed = (value + half) % (2 * half) - half
            return self.rec(dtype.type(signed), type_context)
        # uint avoids the promotion of ushort * ushort to signed int.
        # Unwrap AtomicNumpyType so OpenCL emits as_int/as_long rather than
        # invalid `as_volatile int(...)` inside AtomicUpdate expressions.
        name = self.kernel.target.dtype_to_typename(lp.types.NumpyType(dtype))
        work = "ulong" if dtype.itemsize == 8 else "uint"
        convert = prim.Variable(f"convert_{work}")
        operands = tuple(
            convert(self.rec(child, type_context)) for child in children
        )
        total = type(expr)(operands)
        if dtype.itemsize < 4:
            total = prim.Variable(f"convert_u{name}")(total)
        return prim.Variable(f"as_{name}")(total)

    def map_sum(self, expr: Any, type_context: Any) -> Any:
        wrapped = self._signed_operation(expr, type_context)
        return super().map_sum(expr, type_context) if wrapped is None else wrapped

    def map_product(self, expr: Any, type_context: Any) -> Any:
        wrapped = self._signed_operation(expr, type_context)
        return super().map_product(expr, type_context) if wrapped is None else wrapped

    compare_complex_equality_by_parts = True

    def _complex_projection_names(self, common: Any) -> tuple[str, str]:
        name = self.complex_type_name(common)
        return f"{name}_real", f"{name}_imag"

    def map_call(self, expr: Any, type_context: Any) -> Any:
        """Retain the side of the complex sqrt cut indicated by signed zero."""
        from loopy.codegen import SeenFunction

        result = super().map_call(expr, type_context)
        if isinstance(result, prim.Call) and isinstance(result.function, prim.Variable):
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
        """A complex number to a small natural power, as numpy multiplies it.

        loopy writes a complex power by 2, 3 or 4 as products, and by any
        other exponent, 1 and 5 included, as pyopencl's ``cdouble_powr``,
        which is ``exp(n log z)``: a logarithm and an exponential where numpy
        multiplies, and not exact even for ``z**1``. A line-Taylor series
        written ``(-beta / alpha) ** k``, whose terms a constant sum writes
        out, paid that for its first and fifth terms on every pair. A power by
        an integer ``n`` with ``0 < n < 100`` is numpy's products here
        (:func:`_natural_power`); any other is loopy's.
        """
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
                self.rec(expr.base, type_context), self.rec(exponent, type_context)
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
#: computes one (``npy_cpow``), which multiplies for ``|n| < 100``.
_PRODUCT_POWERS = 100


def _natural_power(base: Any, n: int) -> Any:
    """``base ** n`` as the products numpy's complex power by an integer takes.

    ``z`` for 1, ``z * z``, and ``z * (z * z)`` for 3; from 4 on, by squaring,
    multiplying in the square for each bit of ``n`` from the lowest, so that
    ``z**5`` is ``z * ((z * z) * (z * z))``. Each product is one multiply of
    the target, so the rounding is numpy's wherever a complex product is.
    """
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


class _DTypeRegistryWithFP16:
    """Wrap an OpenCL DTypeRegistry so ``np.float16`` maps to OpenCL ``half``."""

    def __init__(self, wrapped: Any) -> None:
        self.wrapped_registry = wrapped

    def dtype_to_ctype(self, dtype: Any) -> str:
        if (isinstance(dtype, NumpyType) and dtype.numpy_dtype == np.float16) or (
            isinstance(dtype, np.dtype) and dtype == np.float16
        ):
            return "half"
        return self.wrapped_registry.dtype_to_ctype(dtype)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapped_registry, name)


def _opencl_fp16_preamble_generator(preamble_info: Any) -> Any:
    """Guard ``#pragma OPENCL EXTENSION cl_khr_fp16 : enable`` when half is used.

    Core OpenCL 1.2+ provides ``half *`` storage with ``vload_half`` and
    ``vstore_half_rte`` without requiring ``cl_khr_fp16`` (which NVIDIA OpenCL
    3.0 does not expose), while guarding the pragma enables ``cl_khr_fp16`` on
    platforms that advertise it.
    """
    has_half = any(
        isinstance(dtype, NumpyType) and dtype.numpy_dtype == np.float16
        for dtype in preamble_info.seen_dtypes
    )
    if has_half:
        yield (
            "00_enable_half",
            "#ifdef cl_khr_fp16\n#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n#endif",
        )


class _OpenCLCode(PyOpenCLCASTBuilder):
    """The kernel code of :class:`InKernelOpenCLTarget`; see :class:`_CCode`."""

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

    def get_temporary_var_declarator(self, codegen_state: Any, tv: Any) -> Any:
        if (
            tv.address_space in (lp.AddressSpace.LOCAL, lp.AddressSpace.PRIVATE)
            and isinstance(tv.dtype, NumpyType)
            and tv.dtype.numpy_dtype == np.float16
        ):
            # Core OpenCL 1.2+/3.0 without cl_khr_fp16 forbids __local/__private
            # half arrays and scalars (only global half* with vload_half /
            # vstore_half_rte is core). Promote local/private staging buffers
            # and accumulators to float32, matching standard FP16->FP32 compute.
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
        if isinstance(lhs_c_expr, prim.Subscript):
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


class InKernelOpenCLTarget(_ReadDeclining, lp.PyOpenCLTarget):
    """``lp.PyOpenCLTarget``, with every condition in the kernel.

    The PyOpenCL target's host code is Python that runs, and a condition
    hoisted into it, as on the C target (#90), wraps the kernel's launch and
    the line that names the launch's event. The host code returns that event
    either way, so a run whose guard is false raised ``UnboundLocalError``
    instead of writing nothing. With host code that cannot hold a condition,
    the guard is emitted in the kernel, as it is for ``lp.OpenCLTarget``,
    which generates no host code. Building one imports pyopencl, as
    ``lp.PyOpenCLTarget`` does; defining the class does not. Its kernel
    writes numpy's arithmetic, and is checked and generated inside
    :func:`loopty.isl_reading.declining`, as :class:`InProcessCTarget`'s are.
    """

    hash_fields = (*lp.PyOpenCLTarget.hash_fields, "arithmetic")
    arithmetic = CODE_DIGEST

    def get_host_ast_builder(self) -> Any:
        return _LaunchWithoutConditionals(self)

    def get_device_ast_builder(self) -> Any:
        return _OpenCLCode(self)

    def get_dtype_registry(self) -> Any:
        return _DTypeRegistryWithFP16(super().get_dtype_registry())


class CheckedOpenCLTarget(_ReadDeclining, lp.OpenCLTarget):
    """The ``opencl`` target where pyopencl is not installed: checked, not run.

    What a schedule for a device claims (the order of its loops, which work
    item runs each instance, whether loopy can build it) is read off the
    kernel's loops and accesses (:class:`loopty.schedule.Schedule`), and
    needs neither pyopencl nor a device. loopy's PyOpenCL target imports
    pyopencl when it is built; its plain OpenCL target has the same kernels
    and imports nothing. So where pyopencl is not installed, a schedule for
    ``"opencl"`` is built on this one, and its facts are the ones it has
    where pyopencl is: a file keeps its device schedules beside the others,
    ``python file.py`` and ``lanky check file.py`` run anywhere, and the
    ledger lists their facts.

    Its kernel code is :class:`InKernelOpenCLTarget`'s, numpy's arithmetic
    and pyopencl's complex numbers included (:class:`_OpenCLCode`), since
    writing it needs nothing of pyopencl's but the names of its two complex
    types (:meth:`get_dtype_registry`): ``loopty run --emit-code`` prints the
    code a device runs on a machine with no device (#291). Running it is
    pyopencl's, and is refused here, saying so (:func:`require_pyopencl`).
    """

    hash_fields = (*lp.OpenCLTarget.hash_fields, "arithmetic")
    arithmetic = CODE_DIGEST
    #: What the kernel's declaration reads off the PyOpenCL target, at the
    #: values :class:`InKernelOpenCLTarget` has: no argument passed in a
    #: buffer of overflow arguments, and a host pointer's size.
    limit_arg_size_nbytes = None
    pointer_size_nbytes = tuple.__itemsize__

    def get_device_ast_builder(self) -> Any:
        return _OpenCLCode(self)

    def get_dtype_registry(self) -> Any:
        """loopy's OpenCL C types, and pyopencl's ``cfloat_t`` and ``cdouble_t``.

        A complex number of the kernel is one of pyopencl's two structs, which
        its header defines (``pyopencl-complex.h``, which the code includes).
        The PyOpenCL target names them from pyopencl's registry of types, and
        importing pyopencl is what registers them there; this one names them
        itself, so that the code is the same.
        """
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


class _LooptyCudaCode(_BaseCudaCode):
    """CUDA AST builder with NumPy arithmetic, warp-shuffle, and FP16 conversion."""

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

    hash_fields = (*_BaseCudaTarget.hash_fields, "arithmetic")
    arithmetic = CODE_DIGEST

    def get_device_ast_builder(self) -> Any:
        return _LooptyCudaCode(self)


def _make_cuda_target(arch: str) -> Any:
    """Build an :class:`InKernelCudaTarget` for ``arch``."""
    return InKernelCudaTarget(arch)


def target_for(target: str = "c") -> Any:
    """The loopy target named by ``target``.

    ``"c"`` is :class:`InProcessCTarget`, ``lp.ExecutableCTarget`` with every
    condition in the device function, which compiles with the system toolchain
    and runs in process; it is the only target a laptop or CI ever uses.
    ``"c-source"`` is :class:`SourceCTarget`, whose code is only printed.
    ``"opencl"`` is :class:`InKernelOpenCLTarget`, ``lp.PyOpenCLTarget`` with
    every condition in the kernel, and pyopencl is imported when it is built,
    here and nowhere else, inside the branch, so that importing loopty on a
    machine without a device costs nothing and can never fail; where
    pyopencl is not installed, it is :class:`CheckedOpenCLTarget`, whose
    schedules are checked and whose code is printed, and not run.
    ``"cuda"`` (or ``"cuda:sm_90a"``) builds a :class:`~loopty.cuda.CudaTarget`
    with NumPy arithmetic, warp-shuffle helpers, and FP16/BF16 support.
    """
    if target in ("c", None):
        return InProcessCTarget()
    if target in ("c-source", "wasm"):
        return SourceCTarget()
    if target == "opencl":
        if not pyopencl_installed():
            return CheckedOpenCLTarget()
        return InKernelOpenCLTarget()
    if is_cuda_target(target):
        return _make_cuda_target(cuda_arch_of(target))
    raise LoweringError(
        f"unknown target {target!r}; expected 'c', 'opencl', 'cuda', or 'wasm'"
    )


# }}}


# {{{ walking terms


def expr_children(expr: Any) -> tuple[Any, ...]:
    """The subexpressions of a node, for the generic walks below."""
    if isinstance(expr, Access):
        return tuple(expr.indices)
    if isinstance(expr, Reduction):
        return (expr.body,)
    if isinstance(expr, prim.Subscript):
        index = expr.index
        return (expr.aggregate, *(index if isinstance(index, tuple) else (index,)))
    if isinstance(expr, prim.ExpressionNode):
        if dataclasses.is_dataclass(expr):
            return tuple(getattr(expr, f.name) for f in dataclasses.fields(expr))
        return tuple(expr.__getinitargs__())
    if isinstance(expr, tuple | list):
        return tuple(expr)
    return ()


_children = expr_children


def walk(expr: Any) -> Iterator[Any]:
    """Every node of an expression tree, parents before children.

    With a stack of its own rather than one generator per level: a nested
    generator hands each node up through every level above it, which made a
    walk of a deep expression (a statement whose Python temporaries hold
    sums, each written out at every use) cost its size times its depth.
    """
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        children = _children(node)
        if children:
            stack.extend(reversed(children))


def _distinguish_scalars(insns: list[Any]) -> list[Any]:
    """Protect equal subexpressions whose immediate literals have different types.

    Loopy caches rebuilt expressions by ordinary pymbolic equality, which
    equates numpy constants across dtypes. Keep the usual literal IR wherever
    that cache would agree with the intended dtype (#170).
    """
    def scalars(items: tuple[Any, ...]) -> Iterator[Any]:
        for item in items:
            if _is_literal(item):
                yield item
            elif isinstance(item, tuple):
                yield from scalars(item)

    seen: dict[Any, tuple[Any, ...]] = {}
    protect: set[int] = set()
    for insn in insns:
        exprs = (insn.assignee, insn.expression, tuple(insn.predicates))
        for node in walk(exprs):
            if not isinstance(node, prim.ExpressionNode):
                continue
            values = tuple(scalars(_children(node)))
            if not values:
                continue
            before = seen.setdefault(node, values)
            if before is values:
                continue
            for left, right in zip(before, values, strict=True):
                if type(left) is not type(right) or (
                    isinstance(left, np.generic) and left.tobytes() != right.tobytes()
                ):
                    protect.update(
                        id(v) for v in (left, right) if isinstance(v, np.generic)
                    )
    if not protect:
        return insns

    class ProtectScalars(IdentityMapper):
        def get_cache_key(self, expr: Any) -> int:
            # The old expression's equality is precisely what this pass repairs.
            return id(expr)

        def map_constant(self, expr: Any) -> Any:
            return ScalarLiteral.of(expr) if id(expr) in protect else expr

    mapper = ProtectScalars()
    return [insn.with_transformed_expressions(mapper) for insn in insns]


# ``arrays_of`` used to live here, walking one expression for the array names in
# it. It was a second answer to "what does this statement touch?", and it was
# the wrong one: it was given ``stmt.expr`` and the assignee's subscripts and
# never the guard. :func:`loopty.flow.statement_accesses` is the only answer
# now, and the instruction dependencies below read it.


#: A sum's path: what C asks before it evaluates the sum, outermost first, as
#: ``(condition, holds)`` pairs (:func:`_outermost_loopy_sums`).
_Path = tuple[tuple[Any, bool], ...]


def _outermost_loopy_sums(expr: Any) -> list[tuple[Any, _Path]]:
    """The loopy reductions of ``expr`` that no other reduction holds, in order.

    Each with its path: for every select ``c ? a : b`` it is an arm of,
    ``(c, True)`` or ``(c, False)``, and for every ``&&`` or ``||`` it is a
    later operand of, the operands before it, which have to be true or false
    for C to evaluate it. C evaluates a sum with an empty path wherever it
    evaluates ``expr``, and one with a path only where the path holds.
    """
    found: list[tuple[Any, _Path]] = []
    stack: list[tuple[Any, _Path]] = [(expr, ())]
    while stack:
        node, path = stack.pop()
        if isinstance(node, LoopyReduction):
            found.append((node, path))
            continue
        if isinstance(node, prim.If):
            stack.append((node.else_, (*path, (node.condition, False))))
            stack.append((node.then, (*path, (node.condition, True))))
            stack.append((node.condition, path))
            continue
        if isinstance(node, prim.LogicalAnd | prim.LogicalOr):
            holds = isinstance(node, prim.LogicalAnd)
            operands = tuple(node.children)
            for position in reversed(range(len(operands))):
                asked = tuple((before, holds) for before in operands[:position])
                stack.append((operands[position], (*path, *asked)))
            continue
        children = _children(node)
        if children:
            stack.extend((child, path) for child in reversed(children))
    return found


class _Keys:
    """Exact keys for the nodes of one expression, as small integers.

    Two nodes get one key when they are alike node for node and their numbers
    agree in type and bits. pymbolic's equality finds ``1 == 1.0``,
    ``np.float32(2) == np.float64(2)`` and ``-0.0 == 0.0``, which
    :func:`_distinguish_scalars` keeps apart only once the instructions are
    made: two sums that differ in a literal's type alone are two sums, of two
    types. It also compares two large trees node by node wherever it is
    asked, and a statement whose Python temporaries hold sums is asked about
    the same few hundred sums and conditions tens of thousands of times. A
    key is given once per node object, from its kind and its children's keys.
    The nodes have to stay alive while the keys are used, as the nodes of a
    statement's value do while it is lowered.
    """

    def __init__(self) -> None:
        self._of: dict[int, tuple[Any, int]] = {}
        self._table: dict[Any, int] = {}

    def __call__(self, expr: Any) -> int:
        known = self._of.get(id(expr))
        if known is not None:
            return known[1]
        stack: list[tuple[Any, bool]] = [(expr, False)]
        while stack:
            node, ready = stack.pop()
            if id(node) in self._of:
                continue
            children = () if _is_literal(node) else _children(node)
            if children and not ready:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(children))
                continue
            if _is_literal(node):
                shape: Any = (
                    ("number", type(node), node.dtype.str, node.tobytes())
                    if isinstance(node, np.generic)
                    else ("number", type(node), repr(node))
                )
            elif isinstance(node, Access):
                shape = (
                    Access,
                    node.array,
                    tuple(self._of[id(child)][1] for child in children),
                )
            elif isinstance(node, Reduction):
                shape = (
                    Reduction,
                    node.op,
                    node.inames,
                    node.exactness,
                    node.unnarrowed,
                    str(node.domain),
                    repr(node.dtype),
                    repr(node.clause),
                    self._of[id(node.body)][1],
                )
            elif children or isinstance(node, prim.ExpressionNode | tuple | list):
                shape = (
                    type(node),
                    tuple(self._of[id(child)][1] for child in children),
                )
            else:
                try:
                    hash(node)
                    shape = ("leaf", type(node), node)
                except TypeError:
                    shape = ("leaf", type(node), repr(node))
            # Retain a strong reference to ``node`` alongside its key so CPython
            # cannot free intermediate AST nodes and reuse their ``id()`` for
            # newly allocated nodes during rewriting passes such as ``_hoist_lets``.
            self._of[id(node)] = (node, self._table.setdefault(shape, len(self._table)))
        return self._of[id(expr)][1]


def _read_where(paths: Sequence[_Path], key: _Keys) -> Any | None:
    """Where C evaluates a sum it reaches along ``paths``; ``None`` for everywhere.

    A disjunction of the paths, each a conjunction of its conditions in the
    order C asks them, so that ``&&`` asks a condition only where the ones
    before it hold, as the selects did. A path that asks one condition both
    ways, or holds only where a shorter one does, is left out; and two paths
    alike but for one condition, which one asks true and the other false, are
    one path without it, since C asks the conditions after it either way. A
    sum read in both arms of a select is read wherever the select is.
    Conditions are told apart by ``key``, and the paths kept in an order of
    their own, so that the code is the same at every build.
    """
    conditions: dict[int, Any] = {}
    conjunctions: set[tuple[tuple[int, bool], ...]] = set()
    for path in paths:
        asked: dict[tuple[int, bool], None] = {}
        for condition, holds in path:
            name = key(condition)
            conditions.setdefault(name, condition)
            asked.setdefault((name, holds), None)
        if not asked:
            return None
        conjunctions.add(tuple(asked))
    # A path that asks one condition true and false is never taken: the
    # condition reads the same cells both times.
    taken = {
        asked
        for asked in conjunctions
        if not any((name, not holds) in asked for name, holds in asked)
    }
    if taken:
        conjunctions = taken
    while True:
        minimal: list[tuple[tuple[int, bool], ...]] = []
        sets: list[frozenset[tuple[int, bool]]] = []
        for asked in sorted(conjunctions, key=lambda asked: (len(asked), asked)):
            mine = frozenset(asked)
            if not any(other <= mine for other in sets):
                minimal.append(asked)
                sets.append(mine)
        holes: dict[Any, tuple[tuple[int, bool], ...]] = {}
        used: set[tuple[tuple[int, bool], ...]] = set()
        shorter: set[tuple[tuple[int, bool], ...]] = set()
        for asked in minimal:
            for position, (name, holds) in enumerate(asked):
                hole = (asked[:position], name, asked[position + 1 :])
                other = holes.get((hole, not holds))
                if other is not None and other not in used:
                    if position == 0 and len(asked) == 1:
                        return None
                    used.update((asked, other))
                    shorter.add(asked[:position] + asked[position + 1 :])
                    break
                holes.setdefault((hole, holds), asked)
        if not used:
            break
        conjunctions = (set(minimal) - used) | shorter

    def conjunction(asked: tuple[tuple[int, bool], ...]) -> Any:
        terms = tuple(
            conditions[name] if holds else prim.LogicalNot(conditions[name])
            for name, holds in asked
        )
        return terms[0] if len(terms) == 1 else prim.LogicalAnd(terms)

    terms = tuple(conjunction(asked) for asked in minimal)
    return terms[0] if len(terms) == 1 else prim.LogicalOr(terms)


class _SumsByName(IdentityMapper):
    """Each reduction ``names`` has a temporary for, read from it instead.

    ``names`` is keyed by ``key`` (:class:`_Keys`), and the mapper's cache by
    the node itself: by pymbolic's equality, two sums that differ in a
    literal's type are one.
    """

    def __init__(self, names: Mapping[int, str], key: _Keys) -> None:
        super().__init__()
        self.names = names
        self.key = key

    def get_cache_key(self, expr: Any, *args: Any, **kwargs: Any) -> int:
        return id(expr)

    def map_reduction(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        name = self.names.get(self.key(expr))
        if name is not None:
            return prim.Variable(name)
        return super().map_reduction(expr, *args, **kwargs)


def _shared_sums(
    body: Any,
    prefix: str,
    builder: _Builder,
    forced: Mapping[int, str] | None = None,
) -> tuple[list[tuple[str, Any, Any | None]], Any]:
    """A statement's sums, each computed once, where one is written more than once.

    A Python temporary that holds a sum is written out at every use of it in
    the statement's value, ``d = sqrt((o - q) * (o - q) + ...)`` with ``q`` a
    ``where`` of three sums, and the sums of a value of a few lines multiplied
    into hundreds. loopy realizes each occurrence as a loop of its own:
    building such a kernel took minutes and ran out of memory. Where a sum
    occurs twice or more (or is explicitly forced by cross-statement reduction
    sharing or :func:`loopty.let`), every outermost sum of the value is
    assigned to a private temporary of its own in the statement's loops, before
    it and under its guard, and the value reads the temporaries: each sum is
    computed once per instance, and loopy realizes one loop per distinct sum.
    All of them are, and not only the repeated ones, so that the statement
    reduces over nothing while the sums it waits for do (note 8 in
    ``docs/loopy-notes.md``).

    A sum is computed where C would evaluate it in the value, and nowhere
    else: one read only in an arm of a select (a ``where``, or an ``if`` on
    data) is computed where its arm is taken, under the conditions that choose
    the arm (:func:`_read_where`). The arm not taken may read past an array
    there, ``u[nbr[a], j]`` where ``nbr[a]`` is ``-1``, and nothing checks
    those reads, as nothing makes them. Where one of those conditions reads a
    sum itself, the value is left as it is: a sum's instruction would have to
    wait for another's, which loopy cannot order when the two share a loop.

    Sums are told apart by :class:`_Keys`, so that two that differ in a
    literal's type alone get a temporary each. Returns the temporaries, by
    name, with the sum each holds and where it is computed (``None`` for
    wherever the statement is), and the value.
    """
    key = _Keys()
    found = _outermost_loopy_sums(body)
    keys = [key(reduction) for reduction, _path in found]
    forced_by_key: dict[int, str] = {}
    if forced:
        for name, (reduction, _path) in zip(keys, found, strict=True):
            if id(reduction) in forced:
                forced_by_key.setdefault(name, forced[id(reduction)])
    if len(keys) == len(set(keys)) and not forced_by_key:
        return [], body
    sums: dict[int, Any] = {}
    paths: dict[int, list[_Path]] = {}
    for name, (reduction, path) in zip(keys, found, strict=True):
        sums.setdefault(name, reduction)
        paths.setdefault(name, []).append(path)
    where = {name: _read_where(paths[name], key) for name in sums}
    for condition in where.values():
        if condition is not None and _outermost_loopy_sums(condition):
            return [], body
    names: dict[int, str] = {}
    for name in sums:
        if name in forced_by_key:
            names[name] = forced_by_key[name]
        else:
            names[name] = builder.fresh_argument(f"{prefix}_{len(names)}")
    builder.shared_sums.update(names.values())
    return [(names[name], sums[name], where[name]) for name in sums], (
        _SumsByName(names, key)(body)
    )


def _loopy_reduction_inames(expr: Any) -> frozenset[str]:
    """All reduction binder inames occurring inside ``expr``."""
    found: set[str] = set()
    for node in walk(expr):
        if isinstance(node, LoopyReduction):
            found.update(node.inames)
    return frozenset(found)


def _expr_paths(body: Any, target_key: int, key: _Keys) -> list[_Path]:
    """Paths in ``body`` to every subexpression matching ``target_key``."""
    found: list[_Path] = []
    stack: list[tuple[Any, _Path]] = [(body, ())]
    while stack:
        node, path = stack.pop()
        if not _is_literal(node) and key(node) == target_key:
            found.append(path)
            continue
        if isinstance(node, LoopyReduction):
            stack.append((node.expr, path))
            continue
        if isinstance(node, prim.If):
            stack.append((node.else_, (*path, (node.condition, False))))
            stack.append((node.then, (*path, (node.condition, True))))
            stack.append((node.condition, path))
            continue
        if isinstance(node, prim.LogicalAnd | prim.LogicalOr):
            holds = isinstance(node, prim.LogicalAnd)
            operands = tuple(node.children)
            for position in reversed(range(len(operands))):
                asked = tuple((before, holds) for before in operands[:position])
                stack.append((operands[position], (*path, *asked)))
            continue
        children = _children(node)
        if children:
            stack.extend((child, path) for child in reversed(children))
    return found


class _ReplaceExprByKey(IdentityMapper):
    """Replace every subexpression matching ``target_key`` with ``temp_name``."""

    def __init__(self, target_key: int, temp_name: str, key: _Keys) -> None:
        super().__init__()
        self.target_key = target_key
        self.temp_name = temp_name
        self.key = key

    def get_cache_key(self, expr: Any, *args: Any, **kwargs: Any) -> int:
        return id(expr)

    def rec(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_literal(expr) and self.key(expr) == self.target_key:
            return prim.Variable(self.temp_name)
        return super().rec(expr, *args, **kwargs)

    __call__ = rec


def _is_trivial_let(expr: Any) -> bool:
    """Whether ``expr`` is already a leaf variable or literal."""
    return _is_literal(expr) or isinstance(expr, prim.Variable | ScalarLiteral)


def _arrays_read_in_loopy_expr(expr: Any, builder: _Builder) -> frozenset[str]:
    """Array and temporary names read by a lowered pymbolic expression."""
    known = (
        set(builder.arr_types)
        | set(builder.ragged.values())
        | set(builder.shared_sums)
        | set(builder.shared_scalars)
        | set(builder.argext_temps)
    )
    return frozenset(_names_in(expr) & known)


def _order_is_prefix(prefix: tuple[int, ...], order: tuple[int, ...]) -> bool:
    """Whether ``prefix`` is a prefix of ``order`` (or empty for hand-built terms)."""
    return not prefix or (len(order) >= len(prefix) and order[: len(prefix)] == prefix)


def _hoist_lets(
    insns: list[Any],
    term: Term,
    builder: _Builder,
    insn_ids: Mapping[str, str],
    own_domains: dict[str, list[isl.Set]],
    sum_statements: dict[str, str],
) -> list[Any]:
    """Hoist explicit :func:`loopty.let` scalar bindings into ``PRIVATE`` temporaries.

    Handles both within-statement and cross-statement reuse across all dtypes,
    respecting loop nest scope, statement domains/predicates, conditional arms,
    and intervening writes to any array read by the hoisted expression.
    """
    if not builder.statement_lets:
        return insns
    stmt_by_insn = {insn_ids[stmt.id]: stmt for stmt in term.stmts}
    taken = (
        {insn.id for insn in insns}
        | set(builder.shared_sums)
        | set(builder.shared_scalars)
        | set(builder.argext_temps)
    )
    key = _Keys()

    @dataclass
    class _ActiveLet:
        temp_name: str
        expr_key: int
        stmt: Stmt
        predicates: frozenset[Any]
        reads: frozenset[str]

    active: list[_ActiveLet] = []
    # Every hoisted let in the current loop nest, for WAR edges when a later
    # statement overwrites an array read by the hoisted let.
    all_hoisted: list[tuple[str, tuple[int, ...], frozenset[str]]] = []
    out: list[Any] = []

    for insn in insns:
        stmt = stmt_by_insn.get(insn.id)
        if stmt is None:
            out.append(insn)
            continue

        order_prefix = stmt.order[:-1] if stmt.order else ()
        active = [
            entry
            for entry in active
            if _order_is_prefix(
                entry.stmt.order[:-1] if entry.stmt.order else (), stmt.order
            )
            and (
                bool(entry.stmt.order and stmt.order)
                or entry.stmt.inames == stmt.inames
            )
        ]
        all_hoisted = [
            entry
            for entry in all_hoisted
            if _order_is_prefix(entry[1], stmt.order)
        ]

        current_body = insn.expression
        extra_depends: set[str] = set()
        new_let_insns: list[Any] = []
        pending_active: list[_ActiveLet] = []
        applied: list[tuple[int, str]] = []
        let_index = 0

        red_inames = _loopy_reduction_inames(current_body)
        for raw_let in builder.statement_lets.get(insn.id, ()):
            candidate = raw_let
            for prev_key, prev_name in applied:
                candidate = _ReplaceExprByKey(prev_key, prev_name, key)(candidate)
            if _is_trivial_let(candidate) or _outermost_loopy_sums(candidate):
                continue
            if red_inames and (_names_in(candidate) & red_inames):
                continue
            cand_key = key(candidate)
            paths = _expr_paths(current_body, cand_key, key)
            if not paths:
                continue
            where = _read_where(paths, key)
            if where is not None and (
                _outermost_loopy_sums(where)
                or (red_inames and (_names_in(where) & red_inames))
            ):
                continue

            reused: _ActiveLet | None = None
            if where is None:
                for entry in active:
                    if (
                        entry.expr_key == cand_key
                        and entry.stmt.inames == stmt.inames
                        and (
                            not (entry.stmt.order and stmt.order)
                            or entry.stmt.order[:-1] == order_prefix
                        )
                        and _same_set(entry.stmt.domain, stmt.domain)
                        and (
                            entry.predicates == insn.predicates
                            or not entry.predicates
                        )
                    ):
                        reused = entry
                        break
            if reused is not None:
                current_body = _ReplaceExprByKey(cand_key, reused.temp_name, key)(
                    current_body
                )
                extra_depends.add(reused.temp_name)
                applied.append((cand_key, reused.temp_name))
                continue

            name = builder.fresh_argument(f"let_{insn.id}_{let_index}")
            while name in taken:
                let_index += 1
                name = builder.fresh_argument(f"let_{insn.id}_{let_index}")
            let_index += 1
            taken.add(name)
            builder.shared_scalars.add(name)
            reads = _arrays_read_in_loopy_expr(candidate, builder)
            let_depends = frozenset(insn.depends_on | extra_depends)
            let_preds = (
                insn.predicates if where is None else insn.predicates | {where}
            )
            let_insn = lp.Assignment(
                assignee=prim.Variable(name),
                expression=candidate,
                id=name,
                within_inames=insn.within_inames,
                within_inames_is_final=True,
                depends_on=let_depends,
                depends_on_is_final=True,
                predicates=let_preds,
            )
            own_domains[name] = own_domains[insn.id]
            sum_statements[name] = stmt.id
            new_let_insns.append(let_insn)
            current_body = _ReplaceExprByKey(cand_key, name, key)(current_body)
            extra_depends.add(name)
            applied.append((cand_key, name))
            all_hoisted.append((name, order_prefix, reads))
            if where is None:
                pending_active.append(
                    _ActiveLet(name, cand_key, stmt, insn.predicates, reads)
                )

        written = stmt.assignee.array
        for let_id, _prefix, reads in all_hoisted:
            if written in reads:
                extra_depends.add(let_id)

        out.extend(new_let_insns)
        if new_let_insns or extra_depends:
            out.append(
                insn.copy(
                    expression=current_body,
                    depends_on=frozenset(insn.depends_on | extra_depends),
                )
            )
        else:
            out.append(insn)

        active = [entry for entry in active if written not in entry.reads]
        for entry in pending_active:
            if written not in entry.reads:
                active.append(entry)

    return out


def _scalar_dag(
    expr: Any, builder: _Builder, written: set[str], key: _Keys
) -> tuple[list[Any], ...]:
    """Group uses in a single binary64 formula over immutable input elements.

    Stop at array reads. Count outgoing edges once per distinct parent, so
    sharing a whole subtree doesn't create a temporary for every child.
    Other operations, including guards and casts, keep their evaluation site.
    An integer literal is a leaf too: a difference is lowered as a product
    with ``-1``, which C converts to the other operand's ``double`` (exactly,
    as any integer up to ``2**53`` in magnitude), so ``pr * xr - pi * xi`` is
    still a formula of reals. Sharing does not change the conversion.
    """
    uses: dict[int, list[Any]] = {}
    pending = [expr]
    while pending:
        node = pending.pop()
        if isinstance(node, prim.Subscript):
            if not isinstance(node.aggregate, prim.Variable):
                return ()
            name = node.aggregate.name
            if (
                name in written or name not in builder.arr_types
                or compiled_storage(builder.arr_types[name].dtype) != np.float64
                or not all(isinstance(i, prim.Variable | int) for i in node.index_tuple)
            ):
                return ()
        elif isinstance(node, prim.Sum | prim.Product | prim.Quotient):
            group = uses.setdefault(key(node), [])
            group.append(node)
            if len(group) == 1:
                if isinstance(node, prim.Quotient):
                    pending.extend((node.numerator, node.denominator))
                else:
                    pending.extend(node.children)
        elif type(node) not in (float, np.float64, int):
            return ()
    return tuple(group for group in uses.values() if len(group) > 1)


def _share_scalars(
    insns: list[Any], builder: _Builder, statements: dict[str, str],
    owners: dict[str, str], *, math_calls: bool,
) -> list[Any]:
    """Share arithmetic within one statement and math calls across statements.

    Group consumers only when they have identical loops and predecessors.
    Leave conditional bodies, reductions and external calls untouched. The
    expression must read only immutable inputs. A matching expression after
    a write could otherwise name a different value. Exact keys distinguish
    equal literals of different dtypes and opposite signs of zero.
    """
    written = {name for insn in insns for name in insn.assignee_var_names()}
    calls: dict[tuple, list[tuple[Any, Any]]] = {}
    groups = []
    key = _Keys()
    skip = (LoopyReduction, prim.If, prim.LogicalAnd, prim.LogicalOr)
    for insn in insns:
        if insn.id not in statements or insn.predicates:
            continue
        for uses in _scalar_dag(insn.expression, builder, written, key):
            groups.append([(node, insn) for node in uses])
        if not math_calls:
            continue
        candidates = []
        for node in walk(insn.expression):
            if isinstance(node, skip):
                break
            if isinstance(node, prim.Call):
                if not (
                    isinstance(node.function, prim.Variable)
                    and node.function.name in MATH_FUNCTIONS
                ):
                    break
                candidates.append(node)
        else:
            for call in candidates:
                if not written.intersection(_names_in(call)):
                    group = (insn.within_inames, insn.depends_on, key(call))
                    calls.setdefault(group, []).append((call, insn))
    replacements: dict[str, dict[int, str]] = {}
    definitions = {}
    taken = {insn.id for insn in insns}
    for uses in [*calls.values(), *groups]:
        if len(uses) < 2:
            continue
        kind = "call" if isinstance(uses[0][0], prim.Call) else "scalar"
        name = builder.fresh_argument(f"shared_{kind}_{len(definitions)}")
        while name in taken:
            name = builder.fresh_argument(name + "_")
        taken.add(name)
        for node, insn in uses:
            replacements.setdefault(insn.id, {})[id(node)] = name
        definitions[name] = uses[0]
    if not definitions:
        return insns

    class ByName(IdentityMapper):
        def __init__(self, insn_id: str):
            super().__init__()
            self.names = replacements[insn_id]

        def get_cache_key(self, expr: Any) -> int:
            return id(expr)

        def expand(self, expr: Any) -> Any:
            return getattr(super(), expr.mapper_method)(expr)

        def map_call(self, expr: Any) -> Any:
            if (name := self.names.get(id(expr))) is not None:
                return prim.Variable(name)
            return self.expand(expr)

        map_sum = map_product = map_quotient = map_call

    def replace(insn: Any, body: Any) -> Any:
        depends = insn.depends_on | (definitions.keys() & _names_in(body))
        return insn.copy(expression=body, depends_on=frozenset(depends))

    builder.shared_scalars.update(definitions)
    out = []
    for name, (node, insn) in definitions.items():
        mapper = ByName(insn.id)
        body = mapper.expand(node)
        owners[name] = statements[insn.id]
        out.append(replace(insn.copy(id=name, assignee=prim.Variable(name)), body))
    for insn in insns:
        if insn.id in replacements:
            insn = replace(insn, ByName(insn.id)(insn.expression))
        out.append(insn)
    return out


def reductions_of(expr: Any) -> tuple[Reduction, ...]:
    """Every :class:`~loopty.term.Reduction` in ``expr``, outermost first."""
    return tuple(node for node in walk(expr) if isinstance(node, Reduction))


def _reduction_nesting(expr: Any) -> list[tuple[Reduction, tuple[int, ...]]]:
    """Every reduction in ``expr``, with the reductions it is nested in.

    In the order of :func:`reductions_of`, so that a position names the same
    reduction in both, and each paired with the positions of the reductions
    enclosing it, outermost first.
    """
    out: list[tuple[Reduction, tuple[int, ...]]] = []

    def visit(node: Any, enclosing: tuple[int, ...]) -> None:
        if isinstance(node, Reduction):
            position = len(out)
            out.append((node, enclosing))
            visit(node.body, (*enclosing, position))
            return
        for child in _children(node):
            visit(child, enclosing)

    visit(expr, ())
    return out


# }}}


# {{{ expressions


class ExpressionLowerer(Mapper):
    """Rebuild a term's expression out of plain pymbolic nodes.

    Four jobs in one walk. lanky's subclasses are replaced by pymbolic's, so
    that loopy's structural comparisons work (lanky's ``==`` builds a
    proposition). :class:`~loopty.term.Access` and bare subscripts are turned
    into flat storage accesses, which is where a ragged layout's ``off[r] + j``
    enters. :class:`~loopty.term.Reduction` becomes ``lp.Reduction`` over its
    inames, and the reduction's domain is collected on the side so the caller can
    add it to the kernel. An operation whose operands C would compute in
    another type than numpy does natively has them converted
    (:mod:`loopty.promotion`): ``k[i] / 2`` of an integer ``k`` is
    ``(double) (k[i]) / 2``, ``0.1`` beside a ``float32`` is ``0.1f``, and
    ``col[i] * col[i]`` of a ``Fin[m]`` array is computed in 64 bits. So is a
    subscript, ``x[(i * i) % n]`` (#129), a sum of loop variables and sizes in
    it included (#149), unless loopy reads it as affine with no division
    (:meth:`_index`). A guard that reads no array is a
    condition on the loops, which loopy reads into isl too (note 20 in
    ``docs/loopy-notes.md``), so nothing in one is cast at all: a literal is
    still written in numpy's dtype, an operand is converted by a product with
    ``1.0`` or a 64-bit ``1``, and loopy computes a quotient of integers in
    double in a comparison of its own accord (:meth:`condition`). An
    operation C leaves undefined where numpy does not, ``//``, ``%``, ``<<``
    and ``>>``, is rebuilt as it is, and loopty's targets write it as numpy
    computes it (:mod:`loopty.operations`, :func:`target_for`).
    """

    def __init__(self, lowering: _Builder | _NullBuilder) -> None:
        super().__init__()
        self.lowering = lowering
        #: How many subscripts deep the walk is.
        self._subscripts = 0
        #: Whether the index being lowered keeps its integers' widening, and
        #: how many widenings the walk has left out; see :meth:`_index`.
        self._widened_index = False
        self._left_out = 0
        #: Each lowered node of a widened subscript that C computes in 64 bits
        #: where the plan says fewer, by id, with the node, so that its id
        #: stays its: an index sum widened there, and what is computed of one
        #: (:meth:`_index`, :meth:`_wide`).
        self._wide_nodes: dict[int, Any] = {}
        #: The guard the walk is in, when it reads no array; see
        #: :meth:`condition`.
        self._on_loops: Any = None
        #: Whether the walk is in a guard at all; see :meth:`_absolute`.
        self._in_guard = False
        #: Active ``let`` target keys while lowering one statement's expression.
        self._let_term_key: _Keys | None = None
        self._let_keys: dict[int, int] = {}
        self._captured_lets: dict[int, Any] = {}

    def start_lets(self, term_key: _Keys, let_keys: dict[int, int]) -> None:
        """Begin capturing lowered subexpressions matching ``let_keys``."""
        self._let_term_key = term_key
        self._let_keys = let_keys
        self._captured_lets = {}

    def finish_lets(self) -> list[Any]:
        """Return captured ``let`` expressions in original bottom-up order."""
        captured = [
            self._captured_lets[idx] for idx in sorted(self._captured_lets)
        ]
        self._let_term_key = None
        self._let_keys = {}
        self._captured_lets = {}
        return captured

    def condition(self, guard: Any) -> Any:
        """Lower a statement's guard.

        A guard that reads no array names loop variables, sizes and scalars
        alone, and loopy reads such a predicate as an isl set
        (``loopy.symbolic.condition_to_set``) for its bounds check, whose
        evaluator raised on a cast instead of declining it:
        ``if i ** 0.5 > 1.5:`` failed there. It declines one now
        (:mod:`loopty.isl_reading`), but an integer is still widened without
        one, by a product with a 64-bit ``1``, so that loopy reads an affine
        guard and narrows its bounds check by it: ``if i * i < m:`` is
        ``1l * i * i < m``, which wrapped round at ``i = 46341`` when its
        integers were left in 32 bits, and ``100000l * i < m`` is read. An
        operand numpy computes in double is multiplied by ``1.0``, which C
        computes in double exactly as it would the cast: ``s * a`` of an
        ``Int`` ``s`` and a ``float32`` ``a`` is computed in double so, as
        numpy computes it, where C computed it in single precision when the
        cast was left out. loopy reads no guard computed in floating point,
        which rounds where isl's integers do not (note 23 in
        ``docs/loopy-notes.md``). An operand numpy rounds to single
        precision, ``(i + 1) ** -1`` beside a ``float32`` scalar ``a``, is
        cast (:meth:`_convert`). ``abs`` of a real is written without a call
        (:meth:`_absolute`, #154).
        """
        lengths = getattr(self.lowering, "row_lengths", {})
        reads = any(
            isinstance(node, Access | prim.Subscript)
            or (isinstance(node, prim.Variable) and node.name in lengths)
            for node in walk(guard)
        )
        self._in_guard = True
        try:
            if reads:
                return self.rec(guard)
            self._on_loops = guard
            try:
                return self.rec(guard)
            finally:
                self._on_loops = None
        finally:
            self._in_guard = False

    @property
    def in_subscript(self) -> bool:
        """Whether the expression being lowered is index arithmetic."""
        return self._subscripts > 0

    def _indices(self, indices: Sequence[Any]) -> tuple[Any, ...]:
        """Lower the indices of a subscript, each by :meth:`_index`."""
        return tuple(self._index(index) for index in indices)

    def _index(self, index: Any) -> Any:
        """Lower one index of a subscript, widened as everywhere else or not.

        loopy reads a subscript into isl, and one it reads as affine it
        simplifies to the affine expression isl gives back, which it computes
        in its 32-bit index type whatever the subscript was written as. One
        it does not read so it generates as it is written. So an index is
        lowered first with no integer widened (a step converting an operand
        to an integer dtype left out). Where that left nothing out, it is the
        index. So it is where loopy reads it as affine and isl's form has no
        division: ``x[2 * i]`` stays readable, and its bounds checked, as it
        always was, and C computes its sums and products modulo ``2**32``
        under ``-fwrapv`` (:data:`WRAP_FLAG`), which gives the cell a
        subscript in bounds names. A division in isl's form is computed of
        the wrapped value, which is not: ``x[(i * 499999) // 1000000]`` is
        ``x[(499999 * i) / 1000000]``, a negative cell from ``i = 4295``.
        Otherwise the index is lowered again with every widening the plan
        asks for, as anywhere else (#129): ``x[(i * i) % n]`` is
        ``x[loopty_mod_int64((int64_t) (i) * i, (int64_t) (n))]``, where
        ``i * i`` wrapped round at ``i = 46341``. loopy's reader declines the
        cast (:mod:`loopty.isl_reading`), so the subscript is generated with
        it. A reduction's domain the first walk recorded is dropped before
        the second records it again.

        What the plan leaves in 32 bits, a sum of loop variables, sizes and
        small literals (:meth:`loopty.promotion.Promotion.index_sum`), counts
        as a widening left out: in a subscript lowered again it is widened
        too (:meth:`_index_sum`), since a division, a remainder or a 64-bit
        sum of it uses its value as it is, which wraps round once it passes
        ``2**31``: ``x[(i + k) % m]`` is ``x[loopty_mod_int64((int64_t) (i)
        + k, (int64_t) (m))]``, and ``x[(i + n) // 2]``, which loopy wrote
        ``x[(i + n) / 2]``, is widened as well (#149). A conversion of a
        result back into a narrower type numpy computes in is no widening,
        and is kept in both walks (:func:`_without_widening`, #157).
        """
        outer = self._widened_index
        domains = getattr(self.lowering, "extra_domains", None)
        recorded = None if domains is None else len(domains)
        captured_before = dict(self._captured_lets) if self._let_keys else None
        left_out = self._left_out
        self._subscripts += 1
        try:
            self._widened_index = False
            narrow = self.rec(index)
            if self._left_out == left_out:
                return narrow
            form = affine_form(narrow)
            if form is not None and not form.dim(isl.dim_type.div):
                return narrow
            if domains is not None:
                del domains[recorded:]
            if captured_before is not None:
                self._captured_lets = captured_before
            self._widened_index = True
            return self.rec(index)
        finally:
            self._subscripts -= 1
            self._widened_index = outer

    # The dispatcher: two of our node types are not pymbolic nodes at all, so
    # they are recognized before the mapper method lookup.
    def rec(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(expr, Access):
            result = self.map_access(expr)
        elif isinstance(expr, Reduction):
            result = self.map_term_reduction(expr)
        else:
            result = super().rec(expr, *args, **kwargs)
        if (
            self._let_keys
            and self._let_term_key is not None
            and not _is_literal(expr)
        ):
            idx = self._let_keys.get(self._let_term_key(expr))
            if idx is not None and idx not in self._captured_lets:
                self._captured_lets[idx] = result
        return result

    __call__ = rec

    def map_access(self, expr: Access) -> prim.Expression:
        """An array reference in index-type axes becomes one in flat storage."""
        return self.lowering.access(expr.array, self._indices(expr.indices))

    def map_term_reduction(self, expr: Reduction) -> prim.Expression:
        """``Reduction`` becomes ``lp.Reduction``; its domain is collected.

        The binders may have been renamed so that this reduction keeps its own
        domain; see :meth:`_Builder.plan_reductions`. The renaming is pushed
        while the body is walked, so every occurrence of the binder inside it
        follows, and popped afterwards, so a sibling reduction with the same
        written name is unaffected.
        """
        reused = self.lowering.reused_reduction(expr)
        if reused is not None:
            return prim.Variable(reused)
        renaming = self.lowering.reduction_rename(expr)
        inames = tuple(renaming.get(name, name) for name in expr.inames)
        self.lowering.add_reduction_domain(expr, inames)
        if expr.op in ("argmin", "argmax"):
            if len(inames) != 1:
                raise LoweringError(
                    f"{expr.op} expects a 1-D reduction domain, got {inames!r}"
                )
            (j_name,) = inames
            self.lowering.argext_inames.append(j_name)
            try:
                if not renaming:
                    lowered_body = self.rec(expr.body)
                else:
                    self.lowering.push_renaming(renaming)
                    try:
                        lowered_body = self.rec(expr.body)
                    finally:
                        self.lowering.pop_renaming()
            finally:
                self.lowering.argext_inames.pop()
            val_dtype = np.dtype(np.int64)
            if self.lowering.promotion is not None:
                native_types, compiled_dtype = self.lowering.promotion.types(expr.body)
                if compiled_dtype is not None:
                    val_dtype = np.dtype(compiled_dtype)
                elif native_types:
                    val_dtype = np.result_type(*native_types)
            best_idx = self.lowering.fresh_argument(f"{expr.op}_idx")
            best_val = self.lowering.fresh_argument(f"{expr.op}_val")
            cur_val = self.lowering.fresh_argument(f"{expr.op}_cur")
            take_flag = self.lowering.fresh_argument(f"{expr.op}_take")
            self.lowering.argext_temps[best_idx] = np.dtype(np.int64)
            self.lowering.argext_temps[best_val] = val_dtype
            self.lowering.argext_temps[cur_val] = val_dtype
            self.lowering.argext_temps[take_flag] = np.dtype(np.int32)
            self.lowering.pending_argexts.append(
                (
                    expr.op,
                    j_name,
                    tuple(self.lowering.argext_inames),
                    lowered_body,
                    val_dtype,
                    best_idx,
                    best_val,
                    cur_val,
                    take_flag,
                )
            )
            return prim.Variable(best_idx)
        operation = _OPERATIONS.get(expr.op, expr.op)
        if not renaming:
            result = LoopyReduction(operation, inames, self._summed(expr))
        else:
            self.lowering.push_renaming(renaming)
            try:
                body = self._summed(expr)
            finally:
                self.lowering.pop_renaming()
            result = LoopyReduction(operation, inames, body)
        self.lowering.note_forced_reduction(expr, result)
        return result

    def map_lanky_sum(self, expr: Any) -> prim.Expression:
        """A lanky ``Sum`` the tracer left in place becomes a loopy reduction.

        The tracer normally replaces it with :class:`~loopty.term.Reduction`,
        which carries an isl domain. When it does not, the binders' index types
        are read for their sizes, which covers ``lanky.sum(... for j in Fin[n])``.
        """
        inames = tuple(binder.name for binder, _domain in expr.binders)
        self.lowering.add_binder_domains(expr.binders)
        return LoopyReduction("sum", inames, self._summed(expr))

    def _summed(self, expr: Any) -> Any:
        """The body of a sum, converted where numpy adds its terms in more bits.

        loopy accumulates in the type of the body, and numpy adds the terms to
        ``0``, so the count a sum of truth values is, or a sum of indices, is
        64 bits wide natively (:meth:`loopty.promotion.Promotion._summed`).
        """
        body = self.rec(expr.body)
        promotion = self.lowering.promotion
        steps = () if promotion is None else promotion.steps(expr)
        for step in steps:
            if step.right is not None:
                body = self._convert(body, step.right)
        return body

    def map_constant(self, expr: Any) -> Any:
        """A Python ``float`` becomes ``np.float64``, a ``complex`` ``np.complex128``.

        loopy gives a bare Python number the type of the place it stands in,
        and does not say so. Its C code generator writes one in the type
        context of the expression around it, which on the right-hand side of
        an assignment is the assignee's: ``c[i] = u[i] * 0.5`` into an integer
        ``c`` came out as ``c[i] = (int32_t) (u[i] * 0)``. Its type inference
        takes a float that single precision holds for a ``float32``, so
        ``k[i] * 0.5`` of an integer ``k`` was computed in single precision
        while numpy computes it in double. A numpy scalar is typed explicitly,
        and loopy writes it as it is. Double precision is what numpy gives a
        Python float beside an integer or a double, which is what the native
        run computes with; see note 17 in ``docs/loopy-notes.md``. Beside a
        ``float32`` numpy gives it single precision, and the operation it
        stands in writes it so (:meth:`_operation`, note 19).

        Integers and booleans are left alone. A numpy scalar already says its
        type, and ``np.float64`` is a subclass of ``float``, so it is asked
        about first. An integer past 64 bits, which loopy types as neither
        ``int32`` nor ``int64`` ("integer constant too large"), is refused
        here; an operation writes one in numpy's type where that holds it
        (:meth:`_operation`, #140), and the trace refuses it elsewhere.
        """
        if isinstance(expr, int) and _untyped(expr):
            raise LoweringError(_untyped_message(expr))
        if isinstance(expr, np.generic | bool | int):
            return expr
        if isinstance(expr, float):
            return np.float64(expr)
        if isinstance(expr, complex):
            return np.complex128(expr)
        return expr

    def map_variable(self, expr: Any) -> Any:
        length = getattr(self.lowering, "row_lengths", {}).get(expr.name)
        if length is not None:
            # val.dom[r].size, read from the layout where the body reads it
            counts, row = length
            return self.lowering.row_length(counts, self._index(row))
        return prim.Variable(self.lowering.rename(expr.name))

    def map_subscript(self, expr: Any) -> prim.Expression:
        if not isinstance(expr.aggregate, prim.Variable):
            raise LoweringError(f"cannot lower a subscript of {expr.aggregate!r}")
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return self.lowering.access(expr.aggregate.name, self._indices(index))

    def _operation(
        self, expr: Any, operands: Sequence[Any], build: Any
    ) -> prim.Expression:
        """An operation, with its operands converted where numpy's type is not C's.

        ``build`` makes the node from a list of lowered operands. The plan is
        :meth:`loopty.promotion.Promotion.steps`, one step per operand after
        the first, evaluated from the left as numpy and C both evaluate a sum
        or a product of several: a step that converts its left operand
        converts everything to the left of it, as one cast around the
        operands before, and a step that converts its result converts
        everything up to its operand (``(int8_t) (a[i] * b[i])``, #122). An
        operation the plan leaves alone is rebuilt as it was, so a kernel
        whose arithmetic C and numpy type alike lowers to the code it always
        did. See note 19 in ``docs/loopy-notes.md``.

        Inside a subscript loopy reads as affine with no division an integer
        is not widened: a step converting an operand to an integer dtype is
        left out there (:meth:`_index`), and an index sum stays in 32 bits;
        in any other subscript an index sum is widened (:meth:`_index_sum`).
        In a guard on the loops no operand is cast at all (:meth:`_convert`).
        An integer literal past 64 bits is written in the dtype its step gives
        it, and refused where none does (#140).
        """
        promotion = self.lowering.promotion
        # The plan of the whole operation first: a sum plans the negations
        # it adds, ``a - b``, before they are lowered (Promotion._subtracted).
        steps = () if promotion is None else promotion.steps(expr)
        lowered = [
            operand if _untyped(operand) else self.rec(operand)
            for operand in operands
        ]
        index_sum = (
            self.in_subscript and promotion is not None and promotion.index_sum(expr)
        )
        if self.in_subscript and not self._widened_index:
            narrow = tuple(_without_widening(step) for step in steps)
            self._left_out += sum(
                before is not after for before, after in zip(steps, narrow)
            )
            # An index sum is a widening left out too: whether it may stay in
            # 32 bits is the subscript's question (_index, #149).
            self._left_out += index_sum
            steps = narrow
        if self._widened_index and index_sum:
            return self._wide(self._index_sum(lowered, build))
        if not any(step.converts for step in steps):
            _refuse_untyped(lowered)
            return self._widened(build(lowered), lowered, steps)
        head = [lowered[0]]
        for operand, step in zip(lowered[1:], steps, strict=True):
            if step.left is not None:
                before = head[0] if len(head) == 1 else build(head)
                head = [self._convert(before, step.left)]
            if step.right is not None:
                operand = self._convert(operand, step.right)
            head.append(operand)
            if step.result is not None:
                head = [self._convert(build(head), step.result, narrowing=True)]
        _refuse_untyped(head)
        if len(head) == 1:
            return head[0]
        return self._widened(build(head), lowered, steps)

    def _index_sum(self, lowered: Sequence[Any], build: Any) -> prim.Expression:
        """An index sum of a widened subscript, computed in 64 bits (#149).

        The plan leaves a sum of loop variables, sizes and small literals in
        32 bits, as loopy computes a loop bound
        (:meth:`loopty.promotion.Promotion.index_sum`), and so does loopy a
        subscript it reads as affine with no division, which is right modulo
        ``2**32`` for a subscript in bounds. Anywhere else in a subscript its
        value is used as it is: a division or a remainder of ``i + n``, or a
        sum of it with a 64-bit value, is wrong once ``i + n`` passes
        ``2**31``, at ``n`` past ``2**30``. So its first operand is converted
        to 64 bits, ``(int64_t) (i) + n``, unless an operand already is one
        (``j + ((int64_t) (i) + n)``), and C computes the sum in 64 bits.
        """
        operands = list(lowered)
        if not any(self._is_wide(operand) for operand in operands):
            operands[0] = self._convert(operands[0], np.dtype(np.int64))
        return build(operands)

    def _wide(self, node: Any) -> Any:
        """``node``, recorded as computed in 64 bits; see :attr:`_wide_nodes`."""
        self._wide_nodes[id(node)] = node
        return node

    def _is_wide(self, node: Any) -> bool:
        """Whether ``node`` is one :meth:`_wide` recorded."""
        return self._wide_nodes.get(id(node)) is node

    def _widened(self, node: Any, operands: Sequence[Any], steps: Sequence[Any]) -> Any:
        """``node``, recorded as 64 bits wide when an operand is and it is integral.

        C computes an integer operation of a 64-bit operand in 64 bits, so an
        operation of a widened index sum is one too, whatever the plan says
        of it, unless the plan converts its result into another type, or the
        result is a truth value or no integer.
        """
        if not any(self._is_wide(operand) for operand in operands):
            return node
        compiled = steps[-1].compiled if steps else None
        if any(step.result is not None for step in steps) or compiled is None:
            return node
        if compiled.kind not in "iu":
            return node
        return self._wide(node)

    def _convert(self, operand: Any, dtype: np.dtype, narrowing: bool = False) -> Any:
        """``operand`` computed in ``dtype``, as a guard on the loops allows.

        A literal is written in the dtype, and anything else is cast, but in a
        guard on the loops (see :meth:`condition`): there an integer is had
        by a product with ``1`` in its dtype, which C computes from the left
        in that type exactly as it would the cast, and which loopy's isl
        reader takes as the number it is, or declines with any product of two
        variables, and a double by a product with ``1.0``, which the reader
        declines, as it declines any guard computed in floating point. A
        conversion to another type has no such product, and is a cast, which
        the reader declines too: numpy rounds ``(i + 1) ** -1`` to single
        precision beside a ``float32`` scalar, and so does C with the cast,
        where it kept it in double without one. The ``1.0`` comes first: loopy
        prints ``s * (1.0 * a)`` as ``s * 1.0 * a``, which C computes in
        double from the left as well, where ``s * a * 1.0`` would multiply ``s
        * a`` in single precision, and ``1l * i * i`` is a product of longs.
        So is a conversion of a result back into the integer type numpy
        computes it in (``narrowing``, #122), which no product can narrow: it
        is a cast as well.
        """
        if not narrowing and dtype == np.int64 and self._is_wide(operand):
            # Already 64 bits wide: an index sum of a widened subscript.
            return operand
        if self._on_loops is None or (_is_literal(operand) and not narrowing):
            return _converted(operand, dtype)
        if not narrowing and (dtype == np.float64 or dtype.kind in "iu"):
            return prim.Product((dtype.type(1), operand))
        return TypeCast(dtype, operand)

    def map_sum(self, expr: Any) -> prim.Expression:
        promotion = self.lowering.promotion
        last = len(expr.children) - 1
        if promotion is not None and promotion.subtracts_minimum_int64(expr, last):
            # Add half the modulus by toggling the sign bit. ~INT64_MAX
            # spells that bit in signed int64 on C and OpenCL without a
            # literal past int64 or a signed addition that can overflow.
            start = expr.children[:last]
            left = start[0] if len(start) == 1 else prim.Sum(start)
            sign_bit = prim.BitwiseNot(np.int64(2**63 - 1))
            return prim.BitwiseXor((self.rec(left), sign_bit))
        operands = _subtracted_zero(expr, promotion)
        return self._operation(expr, operands, lambda ops: prim.Sum(tuple(ops)))

    def map_product(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, expr.children, lambda ops: prim.Product(tuple(ops))
        )

    def map_quotient(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.numerator, expr.denominator), lambda ops: prim.Quotient(*ops)
        )

    def map_floor_div(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.numerator, expr.denominator), lambda ops: prim.FloorDiv(*ops)
        )

    def map_remainder(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.numerator, expr.denominator), lambda ops: prim.Remainder(*ops)
        )

    def map_power(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.base, expr.exponent), lambda ops: prim.Power(*ops)
        )

    def map_bitwise_and(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, expr.children, lambda ops: prim.BitwiseAnd(tuple(ops))
        )

    def map_bitwise_or(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, expr.children, lambda ops: prim.BitwiseOr(tuple(ops))
        )

    def map_bitwise_not(self, expr: Any) -> prim.Expression:
        return prim.BitwiseNot(self.rec(expr.child))

    def map_bitwise_xor(self, expr: Any) -> prim.Expression:
        """``a ^ b``, which C computes as numpy does in the type numpy does (#107)."""
        return self._operation(
            expr, expr.children, lambda ops: prim.BitwiseXor(tuple(ops))
        )

    def map_left_shift(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.shiftee, expr.shift), lambda ops: prim.LeftShift(*ops)
        )

    def map_right_shift(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.shiftee, expr.shift), lambda ops: prim.RightShift(*ops)
        )

    def map_call(self, expr: Any) -> prim.Expression:
        library = lowered_call(self, expr)  # a function of a target's library
        if library is not None:
            return library
        function = expr.function
        if (
            isinstance(function, prim.Variable)
            and function.name == "abs"
            and len(expr.parameters) == 1
        ):
            return self._absolute(expr, expr.parameters[0])
        if (
            isinstance(function, prim.Variable)
            and function.name in _BITWISE_LOWER
            and len(expr.parameters) == 2
        ):
            return self._operation(
                expr, expr.parameters, _BITWISE_LOWER[function.name]
            )
        if (
            isinstance(function, prim.Variable)
            and function.name in MATH_FUNCTIONS
            and len(expr.parameters) in (1, 2)
        ):
            if len(expr.parameters) == 2:
                return self._binary_math(expr, function.name, *expr.parameters)
            return self._math(expr, function.name, expr.parameters[0])
        if (
            isinstance(function, prim.Variable)
            and function.name in CONVERSIONS
            and len(expr.parameters) == 1
        ):
            return self._conversion(CONVERSIONS[function.name], expr.parameters[0])
        if (
            isinstance(function, prim.Variable)
            and function.name == "cast"
            and len(expr.parameters) == 2
            and isinstance(expr.parameters[1], np.generic)
        ):
            return self._conversion(expr.parameters[1].dtype, expr.parameters[0])
        if (
            isinstance(function, prim.Variable)
            and function.name == "ipow"
            and len(expr.parameters) == 2
        ):
            return self._integer_power(expr, *expr.parameters)
        return prim.Call(
            self.rec(expr.function), tuple(self.rec(p) for p in expr.parameters)
        )

    def _conversion(self, dtype: np.dtype, operand: Any) -> prim.Expression:
        """A scalar a called kernel converts into its sort's storage, ``np.float32(e)``.

        A kernel called inside another kernel's loop is given its scalars
        converted, as its contract converts them natively (:mod:`loopty.calls`),
        and the conversion is C's cast, which rounds a double to single
        precision and truncates a real to an integer as numpy's does, and
        wraps an integer round as numpy wraps a numpy one. Nothing is written
        where the operand is computed in the type already, a comparison for a
        truth value; a number converted into a truth value is ``e != 0``, which
        is what ``np.bool_`` makes of it. A widening into ``long`` or
        ``double`` is had as :meth:`_convert` has one, without a cast in a
        guard on the loops.
        """
        promotion = self.lowering.promotion
        compiled = None if promotion is None else promotion.types(operand)[1]
        lowered = self.rec(operand)
        if dtype.kind == "b" and _is_literal(operand):
            # pymbolic takes no truth value for a number; C's is 0 or 1.
            return int(bool(np.real(operand)))
        is_index_var = (
            isinstance(operand, prim.Variable)
            and promotion is not None
            and operand.name not in promotion.scalars
            and operand.name not in promotion.arrays
        )
        if compiled == dtype and not (is_index_var and dtype == np.int32):
            return lowered
        if dtype.kind == "b":
            if compiled is not None and compiled.kind == "b":
                return lowered
            return prim.Comparison(lowered, "!=", 0)
        widening = dtype == np.float64 or (
            dtype == np.int64 and compiled is not None and compiled.kind in "bi"
        )
        return self._convert(lowered, dtype, narrowing=not widening)

    def _math(self, expr: Any, name: str, operand: Any) -> prim.Expression:
        """A function of :mod:`loopty.math`, computed in the type numpy computes it in.

        Of a complex operand it is the library's, which loopy writes for its
        type: ``csqrt``, ``clog``, ``creal``, ``cimag`` and ``conj`` on the C
        target, ``cdouble_sqrt`` and the rest on OpenCL. Of any other, numpy's
        type is the operand's own or a floating one, and loopy's is not:
        ``sqrt`` of an integer is a double natively, and loopy refuses an
        integer operand on the C target and takes it for a ``float`` on
        OpenCL, and ``real``, ``imag`` and ``conj`` of a real it writes as
        ``creal`` of a complex one on the C target. So the operand is
        converted into numpy's type before the call, ``sqrt((double)
        k[i])``, and ``real`` and ``conj`` are the operand itself in that
        type, and ``imag`` a zero of it
        (:func:`loopty.promotion._math_compiled`).
        """
        promotion = self.lowering.promotion
        if promotion is None:
            lowered_name = (
                f"loopty_{name}"
                if name in ("popcount", "clz", "isfinite", "rint", "exp1")
                else name
            )
            return prim.Call(prim.Variable(lowered_name), (self.rec(operand),))
        native_arg, compiled = promotion.types(operand)
        target = promotion.types(expr)[1]
        if name in ("popcount", "clz"):
            from loopty.promotion import _weak_integers

            lowered = self.rec(operand)
            if (
                _weak_integers(native_arg)
                and compiled is not None
                and compiled.itemsize < 8
            ):
                lowered = self._convert(lowered, np.dtype(np.int64))
            return prim.Call(prim.Variable(f"loopty_{name}"), (lowered,))
        if name == "isfinite":
            lowered = self.rec(operand)
            if self._in_guard:
                if compiled is not None and compiled.kind in "biu":
                    return 1
                if compiled is not None and compiled.kind == "f":
                    return _real_isfinite(lowered, compiled)
            if compiled is not None and compiled.kind == "c":
                re = prim.Call(prim.Variable("real"), (lowered,))
                im = prim.Call(prim.Variable("imag"), (lowered,))
                return prim.LogicalAnd((
                    prim.Call(prim.Variable("loopty_isfinite"), (re,)),
                    prim.Call(prim.Variable("loopty_isfinite"), (im,)),
                ))
            if compiled is not None and compiled.kind in "biu":
                lowered = self._convert(lowered, np.dtype(np.float64))
            return prim.Call(prim.Variable("loopty_isfinite"), (lowered,))
        if compiled is not None and compiled.kind != "c":
            if name == "imag":
                return (target if target is not None else compiled).type(0)
            if name in ("real", "conj"):
                lowered = self.rec(operand)
                if target is not None and target != compiled:
                    lowered = self._convert(lowered, target)
                return lowered
        lowered = self.rec(operand)
        if compiled is None or target is None:
            lowered_name = (
                f"loopty_{name}" if name in ("rint", "exp1") else name
            )
            return prim.Call(prim.Variable(lowered_name), (lowered,))
        if compiled.kind == "c":
            if name in ("asin", "acos", "atan") and self.lowering.target == "opencl":
                from loopty.math import _PUBLIC_NAME

                public = _PUBLIC_NAME[name]
                raise LoweringError(
                    f"OpenCL has no complex {public}; use the C target for a "
                    f"complex result or {public}(real(x)) for a real one"
                )
            if name in ("log2", "log10"):
                real_type = np.float32 if target == np.complex64 else np.float64
                base = 2 if name == "log2" else 10
                return prim.Quotient(
                    prim.Call(prim.Variable("log"), (lowered,)),
                    np.log(real_type(base)),
                )
            return prim.Call(prim.Variable(name), (lowered,))
        if target != compiled:
            lowered = self._convert(lowered, target)
        if name in ("floor", "ceil") and target.kind in "biu":
            return lowered
        if name in ("rint", "exp1"):
            return prim.Call(prim.Variable(f"loopty_{name}"), (lowered,))
        if (
            name == "exp2"
            and self.lowering.target == "opencl"
            and target == np.float32
            and self.lowering.fast_math
        ):
            name = "native_exp2"
        elif (
            name == "exp2"
            and is_cuda_target(self.lowering.target)
            and target == np.float32
            and self.lowering.fast_math
        ):
            name = "exp2f"
        elif (
            name in ("log2", "exp2")
            and (self.lowering.target == "c" or is_cuda_target(self.lowering.target))
            and target == np.float32
        ):
            name = f"{name}f"
        return prim.Call(prim.Variable(name), (lowered,))

    def _binary_math(self, expr: Any, name: str, left: Any, right: Any) -> Any:
        """Convert both operands into the dtype of numpy's ufunc loop."""
        promotion = self.lowering.promotion
        target = None if promotion is None else promotion.types(expr)[1]
        if target is None:
            return prim.Call(prim.Variable(name), (self.rec(left), self.rec(right)))
        values = []
        for operand in (left, right):
            value = self.rec(operand)
            if promotion.types(operand)[1] != target:
                value = self._convert(value, target)
            values.append(value)
        x, y = values
        if name == "pow":
            return prim.Power(x, y)
        if name not in ("fmin", "fmax"):
            return prim.Call(prim.Variable(name), (x, y))

        # Numpy's scalar loops preserve the first operand on a tie or two
        # NaNs, and ignore a single NaN (either component of a complex value).
        inclusive = "<=" if name == "fmin" else ">="
        if target.kind == "c":
            xr, yr = (prim.Call(prim.Variable("real"), (v,)) for v in (x, y))
            xi, yi = (prim.Call(prim.Variable("imag"), (v,)) for v in (x, y))
            ordered = prim.LogicalOr((
                prim.Comparison(xr, inclusive[0], yr),
                prim.LogicalAnd((
                    prim.Comparison(xr, "==", yr), prim.Comparison(xi, inclusive, yi),
                )),
            ))
            xnan = prim.LogicalOr((
                prim.Comparison(xr, "!=", xr), prim.Comparison(xi, "!=", xi),
            ))
            ynan = prim.LogicalOr((
                prim.Comparison(yr, "!=", yr), prim.Comparison(yi, "!=", yi),
            ))
            take_x = prim.LogicalOr((
                ynan, prim.LogicalAnd((prim.LogicalNot(xnan), ordered)),
            ))
        else:
            take_x = prim.Comparison(x, inclusive, y)
            if target.kind == "f":
                take_x = prim.LogicalOr((take_x, prim.Comparison(y, "!=", y)))
        return prim.If(take_x, x, y)

    def _integer_power(self, expr: Any, base: Any, exponent: Any) -> prim.Expression:
        """``ipow(x, n)`` of :mod:`loopty.math`: loopy's own integer power.

        Written as the power it is, with the exponent left an integer, so that
        loopy calls the ``loopy_pow_<base>_<exponent>`` it defines, which
        multiplies as :func:`loopty.math.integer_power` does natively; ``x **
        n`` would get a floating exponent and the C library's ``pow``
        (:mod:`loopty.promotion`). The base is converted into numpy's type of
        the result where the lowering computes it in another.
        """
        promotion = self.lowering.promotion
        lowered = self.rec(base)
        power = self.rec(exponent)
        if promotion is not None:
            compiled = promotion.types(base)[1]
            target = promotion.types(expr)[1]
            if compiled is not None and target is not None and compiled != target:
                lowered = self._convert(lowered, target)
        return prim.Power(lowered, power)

    def _absolute(self, expr: Any, operand: Any) -> prim.Expression:
        """``abs(operand)``: C's ``abs`` of a number, and numpy's of an integer.

        loopy resolves ``abs`` as the C library's, ``fabs`` or ``cabs``, which
        it refuses for an integer (``abs does not support type float32``,
        #123). numpy's ``abs`` of an integer is ``-k`` where ``k`` is negative
        and ``k`` elsewhere, the smallest value of its type included, which
        it returns as it is, as ``-k`` wraps round to it. A truth value or an
        unsigned integer, of which ``abs`` is itself, is written as itself.
        An integer is written without a branch, ``(k ^ s) - s``, where ``s =
        k >> 63`` (``>> 31`` in C's ``int``) is ``-1`` for a negative ``k``
        and ``0`` otherwise, which C computes so with ``-fwrapv``. Not as ``k
        < 0 ? -1 * k : k``: GCC reads that as its ``abs``, which it takes to
        be non-negative even under ``-fwrapv``, and folded ``1 >= abs(k)`` to
        false at the smallest ``int32``, where numpy's is true, at ``-O0``
        too; and loopy realizes a sum in a branch of an ``If`` under the
        ``If``'s condition, so ``acc < 0 ? -acc : acc`` added a term only
        where the sum so far was negative (note 25). Of an integer narrower
        than ``int`` the result is converted back into its type, which C's
        ``int`` leaves (:meth:`loopty.promotion.Promotion._absolute`), in a
        subscript too (#157); of an index sum a widened subscript computes in
        64 bits the sign is bit 63 (#149). The operand is written three
        times; a sum in it is computed for each.

        In a guard, ``abs`` of a real is written without a call as well
        (:func:`_real_absolute`): loopy's type inference visits a statement's
        value and never its guard, so a function only a guard calls was never
        resolved, and loopy failed with ``KeyError: 'abs'`` (#154, note 20).
        """
        promotion = self.lowering.promotion
        native, compiled = (
            (None, None) if promotion is None else promotion.types(operand)
        )
        lowered = self.rec(operand)
        if compiled is None or compiled.kind not in "biu":
            if self._in_guard and compiled is not None and compiled.kind == "f":
                return _real_absolute(lowered, compiled)
            return prim.Call(prim.Variable("abs"), (lowered,))
        truths = bool(native) and all(
            isinstance(sample, bool | np.bool_) for sample in native
        )
        if compiled.kind in "bu" or truths:
            return lowered
        wide = self._is_wide(lowered)
        bits = 63 if wide else 8 * max(compiled.itemsize, 4) - 1
        sign = prim.RightShift(lowered, bits)
        value: Any = prim.Sum(
            (prim.BitwiseXor((lowered, sign)), prim.Product((-1, sign)))
        )
        assert promotion is not None
        steps = promotion.steps(expr)
        for step in steps:
            if step.result is not None:
                value = self._convert(value, step.result, narrowing=True)
        if wide and not steps:
            # abs of an index sum of a widened subscript, in 64 bits too.
            return self._wide(value)
        return value

    def map_comparison(self, expr: Any) -> prim.Expression:
        """A comparison, its sign compared first where C would lose it (#122).

        Where C compares two integers in an unsigned type and one of them may
        be negative (:attr:`loopty.promotion.Step.sign`), ``u[i] < k[i]`` of a
        ``uint32`` ``u`` and an ``int32`` ``k`` is ``k[i] >= 0 && u[i] <
        k[i]``, and ``u[i] != -1`` is ``-1 < 0 || u[i] != -1``: where the
        signed operand is negative the comparison is decided by its sign, as
        numpy decides it, and C compares the two only where it is not.

        An integer literal past 64 bits that a ``uint64`` does not hold either
        is compared with an integer as a double (``_compared`` in
        :mod:`loopty.promotion`), and is written as ``2.0 ** 65`` with its
        sign (:func:`_beyond_integers`): every integer of 64 bits is on the
        same side of that as of the literal, which numpy compares exactly,
        where the literal's own double rounds ``2**64`` and ``-2**63 - 1``
        onto values a ``uint64`` and an ``int64`` reach: ``u[i] < 2**64`` was
        false at ``2**64 - 1`` (#140).
        """
        promotion = self.lowering.promotion
        steps = () if promotion is None else promotion.steps(expr)
        sign = steps[0].sign if steps else None
        operands = (expr.left, expr.right)
        if promotion is not None:
            operands = tuple(
                _beyond_integers(operand, promotion.types(other)[1])
                for operand, other in zip(operands, operands[::-1], strict=True)
            )

        def build(ops: Sequence[Any]) -> prim.Expression:
            compared = prim.Comparison(ops[0], expr.operator, ops[1])
            if sign is None:
                return compared
            signed = ops[sign]
            # Whether the comparison holds where the signed operand is
            # negative and the other, unsigned, is not.
            holds = ("<", "<=", "!=") if sign == 0 else (">", ">=", "!=")
            if expr.operator in holds:
                return prim.LogicalOr((prim.Comparison(signed, "<", 0), compared))
            return prim.LogicalAnd((prim.Comparison(signed, ">=", 0), compared))

        return self._operation(expr, operands, build)

    def map_logical_and(self, expr: Any) -> prim.Expression:
        return prim.LogicalAnd(tuple(self.rec(c) for c in expr.children))

    def map_logical_or(self, expr: Any) -> prim.Expression:
        return prim.LogicalOr(tuple(self.rec(c) for c in expr.children))

    def map_logical_not(self, expr: Any) -> prim.Expression:
        return prim.LogicalNot(self.rec(expr.child))

    def map_if(self, expr: Any) -> prim.Expression:
        """A select, ``a if c else b``, which C computes with ``c ? a : b`` (#266).

        A conditional expression of the body on data is one statement whose
        value two paths choose between (:class:`loopty.trace.Select`); C
        evaluates only the branch chosen, as the native run does.
        """
        return prim.If(
            self.rec(expr.condition), self.rec(expr.then), self.rec(expr.else_)
        )

    def map_lanky_abs(self, expr: Any) -> prim.Expression:
        """lanky's ``Abs``, as a call of ``abs`` is (:meth:`_absolute`)."""
        return self._absolute(expr, expr.operand)

    # lanky's Abs may dispatch under either name depending on its mapper method.
    map_abs = map_lanky_abs

    def map_extremum(self, expr: Any) -> prim.Expression:
        """The smaller or larger value, keeping Python's first value on a tie."""
        promotion = self.lowering.promotion
        if promotion is None:
            # The size mapper feeds loopy's PwAff reader. Its dedicated nodes
            # retain the piecewise-affine shape through the bounds check.
            node = prim.Min if expr.function == "min" else prim.Max
            return node(tuple(self.rec(arg) for arg in expr.arguments))
        types = {promotion.types(arg)[1] for arg in expr.arguments}
        if len(types) == 1:
            dtype = next(iter(types))
            if dtype is not None and dtype.kind in "iu":
                selected = self.rec(expr.arguments[0])
                function = prim.Variable(expr.function)
                for argument in expr.arguments[1:]:
                    selected = function(selected, self.rec(argument))
                return selected
        # A floating-point min/max intrinsic drops a leading NaN and can
        # choose the other signed zero. Python updates only on a strict order.
        chosen = expr.arguments[0]
        operator = "<" if expr.function == "min" else ">"
        for argument in expr.arguments[1:]:
            condition = prim.Comparison(argument, operator, chosen)
            chosen = prim.If(condition, argument, chosen)
        return self.rec(chosen)

    def map_reduction(self, expr: Any) -> prim.Expression:
        """A loopy reduction that is already lowered passes through."""
        return LoopyReduction(expr.operation, tuple(expr.inames), self.rec(expr.expr))

    def handle_unsupported_expression(
        self, expr: Any, *args: Any, **kwargs: Any
    ) -> Any:
        raise LoweringError(
            f"cannot lower {type(expr).__name__} into a loopy expression: {expr!r}"
        )


def _real_isfinite(operand: Any, dtype: np.dtype) -> prim.Expression:
    """``isfinite`` of a real ``operand`` of ``dtype``, written without a call.

    Used in guards where loopy does not resolve scalar callables (note 20):
    ``-MAX <= x && x <= MAX`` is true for every finite IEEE-754 value
    (including ``+-0.0``, subnormals, and ``+-MAX``) and false for ``+-inf``
    and ``NaN``.
    """
    limit = dtype.type(np.finfo(dtype).max)
    return prim.LogicalAnd((
        prim.Comparison(ScalarLiteral.of(-limit), "<=", operand),
        prim.Comparison(operand, "<=", ScalarLiteral.of(limit)),
    ))


def _real_absolute(operand: Any, dtype: np.dtype) -> prim.Expression:
    """``abs`` of a real ``operand`` of ``dtype``, written without a call (#154).

    ``x < 0 ? -1 * x : (x == 0 ? 0 : x)``: the negation of a negative ``x``,
    and ``x`` itself elsewhere, but for ``-0.0``, which is ``0.0``, as numpy's
    ``abs`` makes it, and as ``1 / abs(x)`` tells. A NaN is itself, its sign
    unchanged where numpy's ``abs`` clears it, and nothing a guard computes
    reads that sign: a comparison of a NaN is false, and arithmetic on one is
    a NaN. The literals are written in ``dtype``, so a ``float32`` is
    compared and negated in single precision.
    """
    zero = dtype.type(0)
    return prim.If(
        prim.Comparison(operand, "<", zero),
        prim.Product((dtype.type(-1), operand)),
        prim.If(prim.Comparison(operand, "==", zero), zero, operand),
    )


def _subtracted_zero(expr: Any, promotion: Promotion | None) -> tuple[Any, ...]:
    """The operands of a sum, the integer ``0`` a real difference subtracts as ``-0.0``.

    pymbolic builds ``x[i] - 0`` as ``x[i] + 0``, and C computes ``-0.0 + 0``
    as ``0.0``, where numpy computes ``-0.0 - 0`` as ``-0.0`` (#151). Written
    as ``-0.0`` in the difference's real precision, ``x + -0.0`` is ``x`` at
    every ``x``, as ``x - 0`` is. A literal the plan converts is written in its
    dtype, which keeps the sign (:func:`_converted`).
    """
    children = tuple(expr.children)
    last = len(children) - 1
    zero = children[last]
    if (
        promotion is None
        or not subtracted(expr, last)
        or isinstance(zero, bool)
        or not isinstance(zero, int)
        or zero != 0
    ):
        return children
    steps = promotion.steps(expr)
    dtype = steps[-1].compiled if len(steps) == last else None
    if dtype is None or dtype.kind not in "fc":
        return children
    return (*children[:last], np.finfo(dtype).dtype.type(-0.0))


def _without_widening(step: Any) -> Any:
    """``step`` without converting an operand to an integer dtype.

    What :meth:`ExpressionLowerer._index` lowers a subscript with first, to
    ask whether loopy reads it as affine without the widening: an operand
    converted into a wider integer holds the value it had, and loopy computes
    a subscript it reads so in its 32-bit index type, modulo ``2**32``. A
    conversion of the result (:attr:`loopty.promotion.Step.result`) is kept:
    it takes the value round in numpy's narrower type, ``(uint8_t) (s + i)``
    of an ``np.uint8`` ``s``, which no computation modulo ``2**32`` does, and
    a subscript is computed as numpy computes it, cast and all, which loopy's
    reader declines (#157).
    """

    def kept(dtype: np.dtype | None) -> np.dtype | None:
        return dtype if dtype is None or dtype.kind not in "biu" else None

    left, right = kept(step.left), kept(step.right)
    if left is step.left and right is step.right:
        return step
    return dataclasses.replace(step, left=left, right=right)


def _untyped(expr: Any) -> bool:
    """Whether ``expr`` is a Python int loopy cannot type, past 64 bits (#140)."""
    return (
        isinstance(expr, int)
        and not isinstance(expr, bool)
        and not -(2**63) <= expr < 2**63
    )


def _beyond_integers(operand: Any, other: np.dtype | None) -> Any:
    """``operand`` as :meth:`ExpressionLowerer.map_comparison` compares it.

    An integer literal that neither an ``int64`` nor a ``uint64`` holds,
    beside an integer, is ``2.0 ** 65`` with its sign, a double past every
    integer of 64 bits; any other operand is itself.
    """
    if (
        not _untyped(operand)
        or other is None
        or other.kind not in "biu"
        or 0 <= operand < 2**64
    ):
        return operand
    return np.float64(2.0**65 if operand > 0 else -(2.0**65))


def _untyped_message(value: int, where: str = "") -> str:
    """Why an integer literal past 64 bits is refused, and what to write."""
    at = f" at {where}" if where else ""
    exponent = abs(value).bit_length() - 1
    try:
        real = float(value)
    except OverflowError:
        # Past the largest double: numpy refuses it beside a real too.
        fix = (
            "no real holds it either (numpy raises 'int too large to convert "
            "to float'), so compute without it"
        )
    else:
        if abs(value) == 2**exponent:
            spelled = f"{'-' if value < 0 else ''}2.0 ** {exponent}"
        else:
            spelled = repr(real)
        fix = f"write it as a real, {spelled}, which both runs compute with alike"
    return (
        f"the integer {value}{at} is past 64 bits, and the compiled kernel has "
        "no integer type that holds it: loopy types an integer literal as "
        "int32 or int64. Such a literal is written in numpy's type where numpy "
        "computes the operation it stands in in a real or a uint64 that holds "
        f"it, x[i] * 2**70, and nowhere else; {fix}"
    )


def _refuse_untyped(operands: Sequence[Any]) -> None:
    """Refuse an integer literal past 64 bits that no step wrote in a type."""
    for operand in operands:
        if _untyped(operand):
            raise LoweringError(_untyped_message(operand))


def _is_literal(expr: Any) -> bool:
    """Whether ``expr`` is a number, which :func:`_converted` writes in a dtype."""
    return isinstance(expr, bool | int | float | complex | np.number | np.bool_)


def _converted(expr: Any, dtype: np.dtype) -> Any:
    """``expr`` computed in ``dtype``: a literal written in it, anything else cast.

    A literal is a constant of the dtype, which loopy writes as it is
    (``0.1f`` for a ``float32``), so a literal beside a ``float32`` operand
    is what numpy makes of it there; a cast would round the double instead,
    which is the same value and more to read.
    """
    if _is_literal(expr):
        return dtype.type(expr)
    return TypeCast(dtype, expr)


# }}}


@dataclass(frozen=True)
class Lowering:
    """A lowered term: the loopy kernel, and how to find one's way back.

    ``insn_ids`` maps a :class:`~loopty.term.Stmt` id to the id of the loopy
    instruction it became, which is what lets a rejected schedule name a term
    statement rather than a generated instruction. ``value_args`` and
    ``array_args`` name the arguments in call order, ``outputs`` those the kernel
    writes, and ``ragged`` records, per array, the offsets argument its flat
    storage is indexed through.

    ``reduction_inames`` gives the inames each reduction has in the generated
    kernel, keyed ``"S0:0"`` by its statement and its position in
    :func:`reductions_of`. They are its binders unless
    :meth:`_Builder.plan_reductions` had to rename them, and a schedule names a
    reduction's loops by them. ``contraction`` says whether the compiler may
    fuse ``a * b + c`` into one multiply-add; it is ``False`` when an output is
    compared bit for bit, see :func:`allows_contraction`. ``temporaries``
    names the arrays declared as loopy temporaries, a program's own arrays
    (:attr:`loopty.term.Term.temporaries`), which are no argument of the
    program's; on C the executor passes each as one it allocates
    (:func:`heap_temporaries`).

    ``storage`` says, for every array over a polyhedral domain, which layout
    it is stored in, ``"box"`` or ``"packed"`` (:mod:`loopty.domain`), and
    ``tables`` names the argument holding the table of row starts of each
    packed one, which the executor computes and passes. ``bases`` maps a
    value argument to the ``(array, piece)`` whose start it holds, for a piece
    of a union whose start is not a term of the sizes (see
    :meth:`_Builder.piece_base`); the executor computes that too, in the
    array's layout. ``temporary_sizes`` maps each flat temporary to its
    physical capacity argument, computed from that same layout at call time.

    ``checks`` maps the flag of each checked point of a program to what a
    failure raises (:attr:`loopty.term.Term.checks`). A flag is a one-cell
    argument the kernel writes, so it is among ``outputs``; the executor
    passes it zeroed, reads it after the run, and keeps it out of the
    results, which :attr:`results` lists.

    ``sum_statements`` maps an instruction computing a shared sum or
    elementary call to its first consumer. Diagnostics can name the original
    statement even for a scalar introduced during lowering.
    """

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
    """Does the statement's expression read the very cell the statement writes?

    This is the invariant :class:`~loopty.term.Stmt` states for
    ``kind == "accumulate"``, not a guess at what the expression means: an
    accumulating statement records the *complete* right-hand side, so the cell
    it adds into occurs in ``expr``. Lowering asks the question in order to
    refuse a term that breaks the invariant, because the two readings
    (``expr`` as the increment, ``expr`` as the whole right-hand side) differ by
    one addition and nothing downstream could tell them apart.
    """
    target = _render(stmt.assignee)
    for node in walk(stmt.expr):
        if isinstance(node, Access | prim.Subscript) and _render(node) == target:
            return True
    return False


def _render(reference: Any) -> str:
    """A plain-pymbolic rendering of an array reference, for comparing two."""
    if isinstance(reference, Access):
        indices = tuple(_plain(index) for index in reference.indices)
        return f"{reference.array}{indices!r}"
    if isinstance(reference, prim.Subscript) and isinstance(
        reference.aggregate, prim.Variable
    ):
        index = reference.index
        indices = tuple(
            _plain(i) for i in (index if isinstance(index, tuple) else (index,))
        )
        return f"{reference.aggregate.name}{indices!r}"
    return repr(reference)


#: Words the generated code cannot use as an identifier. C's keywords (C23),
#: plus the type names and keywords OpenCL C adds (its vector types, ``pipe``
#: and the image types, which clang reads as keywords there, #124), because the
#: same term is lowered for both targets and a name that compiles on one has to
#: compile on the other.
RESERVED_WORDS = frozenset(
    """
    alignas alignof auto bool break case char const constexpr continue default
    do double else enum extern false float for goto if inline int long nullptr
    register restrict return short signed sizeof static static_assert struct
    switch thread_local true typedef typeof union unsigned void volatile while
    complex imaginary generic noreturn
    half quad uchar ushort uint ulong char2 char3 char4 char8 char16 uchar2
    uchar3 uchar4 uchar8 uchar16 short2 short3 short4 short8 short16 ushort2
    ushort3 ushort4 ushort8 ushort16 int2 int3 int4 int8 int16 uint2 uint3
    uint4 uint8 uint16 long2 long3 long4 long8 long16 ulong2 ulong3 ulong4
    ulong8 ulong16 float2 float3 float4 float8 float16 double2 double3 double4
    double8 double16 kernel global local constant private read_only write_only
    read_write half2 half3 half4 half8 half16 pipe image1d_t image1d_array_t
    image1d_buffer_t image2d_t image2d_array_t image2d_depth_t
    image2d_array_depth_t image2d_msaa_t image2d_array_msaa_t
    image2d_msaa_depth_t image2d_array_msaa_depth_t image3d_t
    """.split()
)

#: The identifiers C reserves by their spelling rather than by a list: every
#: name that starts with an underscore and a capital letter, or with two
#: underscores. That is where C puts its own later keywords (``_Bool``,
#: ``_Complex``, ``_Generic``, ``_Static_assert``, ``_Thread_local`` and the
#: rest, which C23 still accepts beside the new spellings), and where OpenCL C
#: puts its address-space and access qualifiers (``__global``, ``__kernel``,
#: ``__read_only``). A name of either shape is a keyword or a name the
#: implementation may define, so none of them can be declared by generated
#: code.
RESERVED_PREFIX = re.compile(r"_[A-Z_]")


#: The functions C99's ``math.h`` declares, each also with an ``f`` and an
#: ``l`` suffix, and ``complex.h``'s, which the generated code includes for a
#: power (:func:`_power_preambles`) and for complex values, and for
#: :mod:`loopty.operations`.
_C_LIBRARY_FUNCTIONS = frozenset(
    form
    for function in """
    acos asin atan atan2 cos sin tan acosh asinh atanh cosh sinh tanh exp exp2
    expm1 frexp ilogb ldexp log log10 log1p log2 logb modf scalbn scalbln cbrt
    fabs hypot pow sqrt erf erfc lgamma tgamma ceil floor nearbyint rint lrint
    llrint round lround llround trunc fmod remainder remquo copysign nan
    nextafter nexttoward fdim fmax fmin fma
    cabs cacos cacosh carg casin casinh catan catanh ccos ccosh cexp cimag clog
    conj cpow cproj creal csin csinh csqrt ctan ctanh
""".split()
    for form in (function, f"{function}f", f"{function}l")
)

#: What those headers, and ``stdint.h``, define as macros or types: a
#: function of that name is expanded, or declared over a type. A ``uint8_t``
#: and every other exact, least and fast width is matched by
#: :data:`_STDINT_TYPE`.
_C_LIBRARY_MACROS = frozenset(
    """
    fpclassify isfinite isinf isnan isnormal signbit isgreater isgreaterequal
    isless islessequal islessgreater isunordered NAN INFINITY HUGE_VAL
    HUGE_VALF HUGE_VALL FP_INFINITE FP_NAN FP_NORMAL FP_SUBNORMAL FP_ZERO
    FP_FAST_FMA FP_FAST_FMAF FP_FAST_FMAL FP_ILOGB0 FP_ILOGBNAN MATH_ERRNO
    MATH_ERREXCEPT math_errhandling float_t double_t I CMPLX CMPLXF CMPLXL
    intmax_t uintmax_t intptr_t uintptr_t
""".split()
)

_STDINT_TYPE = re.compile(
    r"u?int(_least|_fast)?(8|16|32|64)_t$"
    r"|U?INT\w*_(MIN|MAX|C)$|(SIZE|PTRDIFF|SIG_ATOMIC|WCHAR|WINT)_(MIN|MAX)$"
)

#: The macros of :data:`_C_LIBRARY_MACROS` that a name alone expands, with the
#: header that defines each: a variable of such a name is the macro's body in
#: the generated code, so ``I`` declared as a parameter of a kernel with
#: complex values was ``complex.h``'s imaginary unit, and gcc read
#: ``double complex const *I`` as ``... *(__extension__ 1.0iF)`` (#124). A
#: macro that expands only before a ``(`` (``isnan``) and a function do not,
#: and a variable may take their names. The types are declared over as the
#: ``stdint.h`` ones are.
_OBJECT_MACROS = {
    **{
        name: "math.h"
        for name in """
        NAN INFINITY HUGE_VAL HUGE_VALF HUGE_VALL FP_INFINITE FP_NAN FP_NORMAL
        FP_SUBNORMAL FP_ZERO FP_FAST_FMA FP_FAST_FMAF FP_FAST_FMAL FP_ILOGB0
        FP_ILOGBNAN MATH_ERRNO MATH_ERREXCEPT math_errhandling float_t double_t
        """.split()
    },
    "I": "complex.h",
    **{
        name: "stdint.h"
        for name in "intmax_t uintmax_t intptr_t uintptr_t".split()
    },
}

#: What OpenCL C predefines as a macro: ``NULL``, its limits, its constants,
#: the arguments of its fences and image functions, the status of an event,
#: the initializers of its atomics, and a macro for each extension the device
#: has (``cl_khr_fp64``); and what PoCL, which loopy's OpenCL code is run on in
#: tests, defines beside them (``MAX_WORK_DIM``, ``IMG_RO_AQ``). The same term
#: is lowered for both targets, so a name of one of these is refused as a C
#: header's is.
_OPENCL_MACROS = re.compile(
    r"(NULL|MAXFLOAT|CHAR_BIT|[US]?CHAR_MAX|U?(SHRT|INT|LONG)_MAX"
    r"|(S?CHAR|SHRT|INT|LONG)_MIN|FP_FAST_FMA_HALF|ATOMIC_FLAG_INIT"
    r"|MAX_WORK_DIM|IMG_(RO|WO|RW)_AQ)$"
    r"|(FLT|DBL|HALF)_(DIG|MANT_DIG|MAX_10_EXP|MAX_EXP|MIN_10_EXP|MIN_EXP"
    r"|RADIX|MAX|MIN|EPSILON)$"
    r"|M_(E|LOG2E|LOG10E|LN2|LN10|PI|PI_2|PI_4|1_PI|2_PI|2_SQRTPI|SQRT2"
    r"|SQRT1_2)(_F|_H)?$"
    r"|CLK_\w+$|CL_VERSION_\d+_\d+$|CL_(COMPLETE|RUNNING|SUBMITTED|QUEUED)$"
    r"|cl_(khr|ext|intel|amd|nv|arm|img|qcom|apple|APPLE|clang|pocl)_\w+$|POCL_\w+$"
)

#: The types OpenCL C declares, and the constants of its enumerations: a
#: kernel of one of these names redeclares it at file scope on the OpenCL
#: target (``redefinition of 'size_t' as different kind of symbol``, #131). A
#: variable may take one of these names, which hides the type in its block.
_OPENCL_TYPES = re.compile(
    r"(size_t|ptrdiff_t|intptr_t|uintptr_t|event_t|sampler_t|queue_t"
    r"|clk_event_t|reserve_id_t|ndrange_t|kernel_enqueue_flags_t"
    r"|clk_profiling_info|cl_mem_fence_flags)$"
    r"|memory_(order|scope)(_\w+)?$"
)

#: OpenCL C's built-in functions (its specification's section 6.13 and 6.15),
#: and the macros it defines that take arguments, which expand only before a
#: ``(``, as a kernel's declaration has (``ATOMIC_VAR_INIT``, and PoCL's
#: ``kernel_exec``): a kernel of one of these names shares it with the
#: built-in on the OpenCL target (#131). Those C also has are in
#: :data:`_C_LIBRARY_FUNCTIONS`, and the families of many names in
#: :data:`_OPENCL_FAMILIES`.
_OPENCL_FUNCTIONS = frozenset(
    """
    get_work_dim get_global_size get_global_id get_local_size
    get_enqueued_local_size get_local_id get_num_groups get_group_id
    get_global_offset get_global_linear_id get_local_linear_id
    get_sub_group_size get_max_sub_group_size get_num_sub_groups
    get_enqueued_num_sub_groups get_sub_group_id get_sub_group_local_id
    acospi asinpi atanpi atan2pi cospi sinpi tanpi exp10 fract mad maxmag minmag
    pown powr rootn rsqrt sincos lgamma_r
    abs abs_diff add_sat hadd rhadd clamp clz ctz mad_hi mad_sat max min mul_hi
    rotate sub_sat upsample popcount mad24 mul24
    degrees mix radians step smoothstep sign
    cross dot distance length normalize fast_distance fast_length
    fast_normalize
    isequal isnotequal isgreater isgreaterequal isless islessequal
    islessgreater isfinite isinf isnan isnormal isordered isunordered signbit
    any all bitselect select
    barrier mem_fence read_mem_fence write_mem_fence atomic_work_item_fence
    to_global to_local to_private get_fence
    async_work_group_copy async_work_group_strided_copy wait_group_events
    prefetch vec_step shuffle shuffle2 printf
    read_pipe write_pipe reserve_read_pipe reserve_write_pipe commit_read_pipe
    commit_write_pipe is_valid_reserve_id get_pipe_num_packets
    get_pipe_max_packets
    enqueue_kernel enqueue_marker retain_event release_event create_user_event
    is_valid_event set_user_event_status capture_event_profiling_info
    get_default_queue ndrange_1D ndrange_2D ndrange_3D
    get_kernel_work_group_size get_kernel_preferred_work_group_size_multiple
    get_kernel_sub_group_count_for_ndrange
    get_kernel_max_sub_group_size_for_ndrange ATOMIC_VAR_INIT kernel_exec
    """.split()
)

#: Names no kernel may take: OpenCL C refuses a kernel called ``main``
#: ("kernel cannot be called 'main'"), and C has the program's entry point by
#: that name.
_KERNEL_NAMES_TAKEN = frozenset({"main"})

#: The families of OpenCL C built-ins named by a pattern: conversions
#: (``convert_int4_sat_rte``), reinterpretations (``as_float``), vector loads
#: and stores, atomics, work-group and sub-group functions, images, and the
#: ``half_`` and ``native_`` forms of the math functions.
_OPENCL_FAMILIES = re.compile(
    r"(convert|as)_(u?(char|short|int|long)|half|float|double)\d*(_sat)?"
    r"(_rt[ezpn])?$"
    r"|v(load|store)a?(_half)?\d*(_rt[ezpn])?$"
    r"|(atomic|atom)_\w+$|(work_group|sub_group)_\w+$"
    r"|(read|write)_image\w*$|get_image_\w+$"
    r"|(half|native)_(cos|divide|exp|exp2|exp10|log|log2|log10|powr|recip|rsqrt"
    r"|sin|sqrt|tan)$"
)

#: The functions the OpenCL target's code calls on a loop it runs in parallel,
#: whatever the kernel computes: a variable of such a name would shadow them.
#: ``barrier`` is what loopy syncs the work items of a sum on a local axis
#: with: a parameter ``barrier`` failed to build there (``called object type
#: 'const __global double *' is not a function``).
_OPENCL_WORK_ITEM = frozenset(
    name for name in _OPENCL_FUNCTIONS if name.startswith("get_") and "_id" in name
) | frozenset({"get_local_size", "get_global_size", "get_num_groups", "barrier"})

#: The helper functions loopy and loopty define in a preamble:
#: ``loopy_floor_div_pos_b_int32``, ``loopy_pow_int32_int32``,
#: ``loopty_mod_int64``. A name with anything after the types is not one, so
#: the ``_knl`` a clash adds ends the clash.
_BITWISE_LOWER: dict[str, Any] = {
    "bit_and": lambda ops: prim.BitwiseAnd(tuple(ops)),
    "bit_or": lambda ops: prim.BitwiseOr(tuple(ops)),
    "bit_xor": lambda ops: prim.BitwiseXor(tuple(ops)),
    "lshift": lambda ops: prim.LeftShift(*ops),
    "rshift": lambda ops: prim.RightShift(*ops),
}

_HELPER_FUNCTION = re.compile(
    r"loopt?y_(floor_div(_pos_b)?|mod(_pos_b)?|pow|lshift|rshift"
    r"|popcount|clz|isfinite|rint|exp1)"
    r"(_(u?int|float|complex)\d+)+$"
)


@functools.cache
def _known_functions() -> frozenset[str]:
    """Every function name loopy resolves on a target loopty lowers for.

    loopy looks a call up among its own functions (``make_tuple``), the
    target's (``floor``, ``sqrt``, ``conj`` on C; ``dot`` and ``make_float2``
    on OpenCL) and a translation unit's, the kernel itself included, and the
    target's win: a kernel named ``floor`` is looked up as the function. The
    targets are asked for their lists, so a loopy that knows more names is
    followed; :mod:`loopty.operations` adds its own.
    """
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
    """Whether a function of this name collides with one the generated code sees.

    A function loopy resolves a call by (:func:`_known_functions`), one the C
    headers the generated code includes declare, with its ``f`` and ``l``
    forms, or define as a macro or a type, or a helper loopy or loopty
    defines in a preamble. A kernel of such a name failed inside loopy
    (``KeyError: 'floor'``) or in the C compiler (``conflicting types for
    'cpow'``), #108. So does a built-in function, a macro or a type of OpenCL
    C, on the OpenCL target (``get_global_id``, ``clamp``, ``convert_int``,
    ``NULL``, ``size_t``, #131), whatever target the kernel is lowered for, as
    a keyword of either is, and so does ``main``.
    """
    if name in _known_functions() or name in _C_LIBRARY_FUNCTIONS:
        return True
    if name in _C_LIBRARY_MACROS or name in _OPENCL_FUNCTIONS:
        return True
    if name in _KERNEL_NAMES_TAKEN:
        return True
    return bool(
        _STDINT_TYPE.match(name)
        or _HELPER_FUNCTION.match(name)
        or _OPENCL_FAMILIES.match(name)
        or _OPENCL_MACROS.match(name)
        or _OPENCL_TYPES.match(name)
    )


def is_reserved(name: str) -> bool:
    """Whether generated C or OpenCL C code cannot declare ``name``.

    A word of :data:`RESERVED_WORDS`, or a name that starts the way
    :data:`RESERVED_PREFIX` says C reserves.
    """
    return name in RESERVED_WORDS or RESERVED_PREFIX.match(name) is not None


def _said(term: Term, stmt_id: str) -> str:
    """A statement as a message names it: ``y[i] = x[i] (f.py:3)``."""
    from loopty.handles import statement_names

    return statement_names(term)(stmt_id)


def _sanitize(name: str) -> str:
    """A loopy-safe identifier: every non-word character becomes an underscore."""
    return re.sub(r"\W", "_", name)


def _refuse_colliding_ids(term: Term) -> None:
    """Refuse two statements whose ids spell one instruction id (#88).

    A statement's instruction is named by its id with every character other
    than a letter, a digit or an underscore written ``_`` (:func:`_sanitize`),
    and loopy refuses two instructions of one id from inside ``lp.make_kernel``
    ("duplicate instruction id"), which names neither statement. A traced
    kernel's ids (``S0``, ``S1``, ...) and a program's (its call labels, unique
    once spelled) cannot collide; a term built by hand can, and
    ``Schedule.affine`` reads an instruction's id as the one statement it
    names.
    """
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


def _kernel_name(name: str, taken: Sequence[str]) -> str:
    """A C-safe function name for a lowered term, renamed where it has to be.

    loopy passes the kernel's name straight through to the generated source, so
    a kernel written ``def double(...)`` produces ``void double(...)``, which no
    C compiler accepts, and a kernel whose name is also an argument's name
    produces a function whose own name is shadowed by a parameter. Neither is
    diagnosed anywhere downstream: the first is a compiler error about generated
    code the user never wrote, and the second is undefined behaviour. The name
    is therefore renamed here, deterministically, with an ``_knl`` suffix, or
    with a ``k`` prefix for a name C reserves by its first two characters
    (:data:`RESERVED_PREFIX`), which no suffix can make legal. Renaming rather
    than refusing keeps a legal Python name legal: nothing
    outside the generated source refers to the kernel by this name, because
    callers hold the :class:`Lowering` and address arguments by name.

    A name a function the generated code sees already has is renamed the same
    way (:func:`is_library_name`): a kernel named ``floor`` was looked up by
    loopy as C's ``floor`` and failed with ``KeyError: 'floor'``, and one
    named ``cpow`` over complex arrays clashed in the C compiler with the
    ``cpow`` that ``complex.h`` declares (#108). So is a name of OpenCL C's
    built-ins (#131), but for one of a family of them that takes in any
    ending (``atomic_add``, ``work_group_reduce_add``), which gets a ``knl_``
    prefix instead: ``knl_atomic_add``.
    """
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
        )

    if not clashes(base):
        return base
    candidate = f"{base}_knl"
    if clashes(candidate):
        # A family of OpenCL C's built-ins takes in any ending (``atomic_add``
        # and ``atomic_add_knl`` are both ``atomic_\w+``), so no suffix leaves
        # it, and appending one ran forever. Every family and pattern is
        # matched from a name's start, which a prefix leaves.
        candidate = f"knl_{base}"
    while clashes(candidate):
        candidate = f"{candidate}_"
    return candidate


def _refuse_reserved_names(term: Term) -> None:
    """Refuse a term that would make the generated code use a keyword as a name.

    Every name the term chooses reaches the generated source verbatim: a
    parameter as an argument, a size as the value argument loopy infers from a
    shape (``Arr[Fin[long], Real]`` gives ``int32_t const long``), and a loop or
    reduction variable as the counter of a ``for`` (``for double in x.dom``
    gives ``for (int32_t double = 0; ...)``). Each is a compiler error about
    code the user never wrote, so all of them are checked, not only the
    parameters.

    None of them is renamed the way the kernel is (see :func:`_kernel_name`).
    A caller passes a parameter by name, and may pass a size the same way; a
    schedule's loops are the binders' (``split(spmv.j, 2)``), and so are the
    ledger's messages.
    A rename would break each of those silently, where a refusal says what to
    change. The names loopty generates itself (``off_cnt``, ``nl_cnt_r``, a
    suffixed reduction binder) carry a prefix or a suffix and cannot be a
    keyword.

    A keyword is a word of :data:`RESERVED_WORDS` or a name of the shape C
    reserves, :data:`RESERVED_PREFIX`: ``for _Bool in x.dom`` fails in the
    compiler exactly as ``for double in x.dom`` does. So is the name of a
    helper loopy or loopty defines in the generated code
    (``loopty_mod_int64``, ``loopy_pow_int64_int32``): a parameter of that
    name shadows the helper in the kernel's body, and a call of it fails to
    compile.

    So is a name the generated code already gives a meaning to (#124,
    :func:`_shadowing`): a macro a header defines, ``I`` with complex values,
    ``NAN`` or ``INT32_MAX``, and a function the kernel calls, ``pow`` with a
    power or ``floor`` beside a call of ``floor``. The message names what the
    code means by each.
    """
    roles: dict[str, list[str]] = {
        "parameters": [name for name, _ in term.params],
        "program-local arrays": [name for name, _ in term.temporaries],
        "constant tables": [name for name, _ in term.tables],
        "sizes": list(term.sizes),
        "loop variables": [],
        "reduction variables": [],
    }
    for stmt in term.stmts:
        roles["loop variables"].extend(stmt.inames)
        for reduction in reductions_of(stmt.expr):
            roles["reduction variables"].extend(reduction.inames)
    found = []
    for role, names in roles.items():
        refused = sorted(
            {
                name
                for name in names
                if is_reserved(_sanitize(name))
                or _HELPER_FUNCTION.match(_sanitize(name))
            }
        )
        if refused:
            found.append(f"{role} {', '.join(refused)}")
    if found:
        raise LoweringError(
            f"{term.name} has names the generated code cannot use: "
            f"{'; '.join(found)}. These are reserved words in C or OpenCL C, "
            "start with an underscore and a capital letter or with two "
            "underscores, which C reserves, or name a helper function loopy or "
            "loopty defines in the generated code; rename them in the kernel (a "
            "parameter in its signature, a size in its annotations, a loop or "
            "reduction variable where it is bound, a table where it is "
            "declared), or in the program that makes a program-local array."
        )
    called = _called_functions(term)
    shadowed = []
    for role, names in roles.items():
        reasons = {
            name: reason
            for name in sorted(set(names))
            if (reason := _shadowing(_sanitize(name), called)) is not None
        }
        if reasons:
            listed = ", ".join(f"{name} ({reason})" for name, reason in reasons.items())
            shadowed.append(f"{role} {listed}")
    if shadowed:
        raise LoweringError(
            f"{term.name} has names the generated code gives another meaning: "
            f"{'; '.join(shadowed)}. A macro is expanded wherever its name "
            "stands, a declaration of the name included, and a variable of a "
            "function's name hides the function from the code the kernel "
            "calls it in, so the C would not compile (#124); rename them in the "
            "kernel (a parameter in its signature, a size in its annotations, "
            "a loop or reduction variable where it is bound), or in the program "
            "that makes a program-local array."
        )


def _shadowing(name: str, called: frozenset[str]) -> str | None:
    """What the generated code means by ``name`` already, if anything.

    A macro that a header the code includes defines and that its name alone
    expands, a type of ``stdint.h``, a macro OpenCL C predefines
    (:data:`_OBJECT_MACROS`, :data:`_STDINT_TYPE`, :data:`_OPENCL_MACROS`), a
    function the kernel's code calls (:func:`_called_functions`), or a
    function OpenCL code calls on a parallel loop. A variable may have the
    name of any other function: a parameter ``exp`` of a kernel that never
    calls ``exp`` is fine.
    """
    header = _OBJECT_MACROS.get(name)
    if header is not None:
        return f"a macro or type {header} defines"
    if _STDINT_TYPE.match(name):
        return "a type or macro stdint.h defines"
    if _OPENCL_MACROS.match(name):
        return "a macro OpenCL C defines"
    if name in called:
        return "a C library function the kernel calls"
    if name in _OPENCL_WORK_ITEM:
        return "a function OpenCL code calls on a parallel loop"
    return None


def _called_functions(term: Term) -> frozenset[str]:
    """The C library functions the code generated for ``term`` may call.

    Each function a statement calls, ``sqrt``, in every form loopy may write
    it in by the type (``sqrtf``, ``sqrtl``, ``csqrt``, ...), ``abs`` as
    ``fabs`` and ``cabs`` too, the forms of ``pow`` where a statement has
    a power, and the symbols of a library function it calls, ``jn`` for
    ``bessel_j`` (:mod:`loopty.library`). The helpers of loopy and loopty are
    refused by their pattern (:data:`_HELPER_FUNCTION`) whether called or not.
    """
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
            if isinstance(node, prim.Call) and isinstance(node.function, prim.Variable):
                names |= forms(node.function.name)
                names |= called_symbols(node.function.name)
                if node.function.name == "abs":
                    names |= forms("fabs")
            elif isinstance(node, Abs):
                names |= forms("abs") | forms("fabs")
            elif isinstance(node, prim.Power):
                names |= forms("pow")
    return frozenset(names)


def _refuse_free_name_sorts(term: Term) -> None:
    """Refuse a parameter whose sort is a free name, such as ``Var("float")``.

    A traced kernel is refused before it gets here (see
    :meth:`loopty.kernel.Kernel.trace`); a hand-built term is refused here,
    rather than by :func:`numpy_dtype` with "no numpy dtype for float", which
    does not say where the name came from or what to write instead.
    """
    found = free_name_sorts(term.params)
    if found:
        raise LoweringError(free_name_sorts_message(term.name, term.params, found))


def _refuse_bounds_over_reduction_binders(term: Term, builder: _Builder) -> None:
    """Refuse a nested reduction whose bound is read off an outer reduction's binder.

    ``reduce_sum(reduce_sum(val[q, j] for j in val.dom[q]) for q in val.dom)``
    is a term the analysis decides, and one loopy cannot be given. The inner
    bound ``cnt[q]`` is not affine, so it reaches isl as a parameter
    (``nl_cnt_q``), and the lowering computes such a parameter in a scalar
    temporary assigned inside the loop over its row (see :func:`_count_inits`).
    When the row is a statement's loop variable there is such a loop. When it is
    the binder of an enclosing reduction there is none: a reduction is one
    instruction's expression, and no other instruction can run inside its
    loop. Nothing assigned the parameter, loopy declared it a value argument,
    and the run failed with "value argument 'nl_cnt_q' was not given", which
    names neither the reduction nor a way out.

    An inner bound that is affine in the outer binder (``Fin[i + 1]``, the
    lower triangle) needs no temporary and still lowers; only a bound that had
    to be reflected, or that a hand-built term spells as a row length
    (:data:`COUNT_PARAM`), over an outer binder is refused.
    """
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
        #: the same way whoever allocates the array.
        self.arr_types: dict[str, ArrType] = term.array_types
        self.scalar_types: dict[str, Any] = {
            name: typ for name, typ in term.params if not isinstance(typ, ArrType)
        }
        self.written = _written_arrays(term)
        #: The row lengths the body reads as values, ``val.dom[r].size``, each
        #: with its counts family and row; see :meth:`row_length`.
        rows = _bound_rows(term) if term.lengths_read else {}
        self.row_lengths: dict[str, tuple[str, Any]] = {
            name: rows[name] for name in term.lengths_read
        }
        self.ragged: dict[str, str] = {}
        #: The layout of every array over a domain, and the argument holding
        #: the table of row starts of each packed one; see Lowering.
        self.storage = _storage_plan(term, layouts)
        self.tables: dict[str, str] = {}
        self.temporary_sizes: dict[str, str] = {}
        #: The value arguments holding where a piece of a union starts, where
        #: that is not a term of the sizes; see :meth:`piece_base`.
        self.bases: dict[str, tuple[str, int]] = {}
        self.extra_domains: list[isl.Set] = []
        self.extra_args: list[Any] = []
        self.value_args: list[str] = []
        self._ragged_bounds: dict[str, tuple[str, str]] | None = None
        #: Per reduction, the binders it had to rename, its domain over the
        #: names it ends up with, and the inames those renames introduce; see
        #: :meth:`plan_reductions`. A reduction is keyed by the statement it is
        #: planned in and its identity, because a term built by hand may hold
        #: one ``Reduction`` object in two statements, and each of them has to
        #: reduce over inames of its own.
        self.reduction_renames: dict[tuple[str, int], dict[str, str]] = {}
        self.reduction_domains: dict[tuple[str, int], isl.Set] = {}
        self.extra_inames: set[str] = set()
        #: The binders of each statement's sums, by statement id.
        self._binders: dict[str, set[str]] = {}
        #: The private temporaries that hold a statement's sums once each
        #: (:func:`_shared_sums`).
        self.shared_sums: set[str] = set()
        self.shared_scalars: set[str] = set()
        #: Private scalar temporaries and per-statement specs for argmin/argmax.
        self.argext_temps: dict[str, np.dtype] = {}
        self.pending_argexts: list[tuple[Any, ...]] = []
        self.argext_inames: list[str] = []
        #: Cross-statement and explicit-``let`` reduction hoisting plan;
        #: populated by :meth:`_plan_shared_reductions`.
        self.forced_hoisted_reductions: dict[tuple[str, int], str] = {}
        self.reused_reductions: dict[tuple[str, int], tuple[str, Reduction, str]] = {}
        #: Per-statement lowering scratch for shared/forced reductions and lets.
        self.used_shared_reductions: set[str] = set()
        self.forced_loopy_sums: dict[int, str] = {}
        self.statement_lets: dict[str, list[Any]] = {}
        self._renames: list[dict[str, str]] = []
        #: The statement whose expressions are being lowered, which is the
        #: other half of a reduction's key.
        self.statement: str | None = None
        #: The type numpy computes each operation in, and where the lowered
        #: code has to convert an operand to compute it in that type too.
        self.promotion = Promotion(term)
        self.expr = ExpressionLowerer(self)

    # {{{ ragged storage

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
        """Domain parameters standing for a ragged bound: name -> counts, iname.

        :func:`loopty.flow.ragged_bound_params`, the recognition the access
        collector lists the bound's read by, so that the parameter lowering
        assigns and the read the rules check are recognized alike. It keeps
        the bounds whose row is a loop variable of a statement, which are the
        ones a scalar temporary inside that loop can hold.
        """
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
        if isinstance(size, prim.Variable):
            return size.name
        raise LoweringError(
            f"the ragged axis of {name} is bounded by {size!r}; a ragged bound "
            "must name the counts array so that its offsets can be found"
        )

    def row_length(self, counts: str, row: Any) -> Any:
        """The length of row ``row`` of the ragged family ``counts``, computed.

        As :func:`_count_inits` computes a loop's bound: the counts array's
        cell when the counts are a parameter, and the difference of two
        offsets when they are not, both read where the body reads
        ``val.dom[r].size``, which is a value of a statement here and not a
        loop's bound. In 32 bits, as the bound is.
        """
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
        return _converted(value, np.dtype(np.int32))

    def offsets_for(self, name: str) -> str:
        """The offsets argument that flattens array ``name``.

        The first of :data:`loopty.term.OFFSETS_CANDIDATES` that is a parameter
        of the term wins, which makes ``spmv(off, col, val, x, y)`` work with no
        configuration; when none is, an ``int32`` argument is added. The choice
        is :meth:`loopty.term.Term.offsets_of`, the same one the access
        collector makes when it lists the read of the offsets, and a term that
        states its offsets (a program's) has them taken as stated.

        The added argument is ``off_<counts>``, suffixed with underscores when
        the term already uses that name. Only a term that states its offsets
        can: a kernel with a parameter of that name has it found as declared.
        """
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
                np.dtype(np.int32),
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
        """The reference into an array over a domain, through its layout.

        See the module docstring: boxed, a single domain is indexed as it is
        and a union's piece at its base in a flat buffer; packed, through the
        table of row starts, ``L[off_L[i] + j]``. The piece of a union is a
        Python integer in every access (the tracer refuses anything else), so
        its base is a term of the sizes alone.
        """
        # A logical uint64 cell is converted only after its access was proved
        # or checked. Combining it with signed strides otherwise gives float64.
        indices = tuple(
            _converted(index, np.dtype(np.int64))
            if isinstance(index, prim.Subscript)
            and isinstance(index.aggregate, prim.Variable)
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
        rows = [box[:-1] for box in boxes]
        base = self.piece_base(name, position, rows, "packed")
        entry = _plus(base, linearize(rest[:-1], rows[position]) if rest[:-1] else 0)
        start = prim.Subscript(prim.Variable(self.table_for(name)), (entry,))
        return prim.Subscript(variable, (_plus(start, rest[-1]),))

    def piece_base(
        self, name: str, position: int, boxes: Sequence[Sequence[Any]], storage: str
    ) -> Any:
        """Where piece ``position`` of the union ``name`` starts in its buffer.

        ``boxes`` are the boxes the pieces take up in it: the whole box of each
        for ``"box"``, and the box of its rows for the table of ``"packed"``.
        The start is the sum of the volumes of the boxes before it, which is a
        term of the sizes when every extent in them is non-negative at every
        size (:meth:`loopty.domain.Polyhedron.extents_never_negative`). One that
        can be negative belongs to a piece that is empty at those sizes and
        takes up no cells, which the term would not say (``(n - 1) * (n - 1)``
        is ``1`` at ``n = 0``), so the start is then a value argument the
        executor computes from the domain at the call's sizes, as it computes
        the table (:attr:`loopty.domain.Fixed.box_bases` and
        :attr:`~loopty.domain.Fixed.table_bases`).
        """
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
        """The argument holding the table of row starts of a packed array.

        ``off_<name>``, suffixed while it is a name the kernel already uses, and
        an ``int32`` argument of no declared shape, which the executor fills
        from the array's domain (:meth:`loopty.domain.Fixed.table`).
        """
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

    # }}}

    # {{{ reduction binders

    def plan_reductions(self) -> None:
        """Give every reduction binders that are its own in the generated kernel.

        loopy defines an iname once, with one domain, and :func:`_merge_domains`
        unions two domains over the same iname. For two *statements* that is
        right and :func:`_restore_narrower_domains` cuts each back with a
        predicate. For two reductions it is not: a reduction is one instruction's
        expression and cannot carry a predicate of its own, so a reduction over
        ``0 <= j < 2`` beside one over ``0 <= j < 4`` would silently become a sum
        over four points, reading two cells past the end of its input.

        Nor can two *instructions* share a reduction iname, even over one
        domain. loopy realizes a reduction as a loop inside the instruction, and
        a loop over an iname two instructions reduce over is one loop for both:
        when the second statement depends on the first, as ``y[1]`` after
        ``y[0]`` does, it has to run inside a loop that must finish before it
        starts, and loopy stops with a ``CycleError``. The same goes for a name
        another statement uses as a loop variable. So a reduction keeps its
        binders only when no other statement has them, as loop variables
        anywhere in the kernel or as the binders of an earlier reduction, and
        gets fresh inames otherwise; see note 8 in ``docs/loopy-notes.md``.

        Within one statement a reduction keeps the name the kernel wrote
        whenever the domain under that name is the one it already has, and gets
        a fresh iname when it is not. Keeping the name in the common case
        matters: the generated code and the messages name reduction inames as
        the source does, and renaming unconditionally would rename them all
        (a schedule's handle, ``split(spmv.j, ...)``, finds a renamed one
        through :attr:`Lowering.reduction_inames`).

        A nested reduction's domain names its enclosing binders as parameters,
        so when an outer binder is renamed, the parameter follows it: the domain
        compared here and handed to loopy is stated over the names the kernel
        will actually have (see :meth:`add_reduction_domain`).

        A plan belongs to a reduction *in a statement*. The tracer builds a
        fresh :class:`~loopty.term.Reduction` for every statement, but a term
        built by hand may hold one object in two, and a plan keyed by the
        object alone was one plan for both: the second statement's overwrote
        the first's, both instructions reduced over one iname, and loopy
        stopped with the ``CycleError`` above. Keyed by statement as well, the
        shared object is planned twice, once in each, like two equal objects.
        """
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
        """Identify reductions shared across statements or bound with ``let``.

        Walks statements in source order. Two outermost reductions in the same
        loop nest, domain, and compatible guard share a single ``PRIVATE``
        scalar temporary whenever no intervening statement (nor the producer
        statement itself) writes to any array read by the reduction. An
        explicit ``let(reduce_sum(...))`` is also marked for hoisting even if
        referenced only once.
        """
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
                elif isinstance(node, prim.Subscript) and isinstance(
                    node.aggregate, prim.Variable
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
                            elif isinstance(node, prim.Subscript) and isinstance(
                                node.aggregate, prim.Variable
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
            if isinstance(expr, prim.Variable):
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
            if isinstance(expr, prim.ExpressionNode):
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
                if isinstance(node, prim.If) and reductions_of(node.condition):
                    return True
                if isinstance(node, prim.LogicalAnd | prim.LogicalOr):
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
                    isinstance(node, prim.Call)
                    and isinstance(node.function, prim.Variable)
                    and node.function.name == "imag"
                    and len(node.parameters) == 1
                ):
                    compiled = self.promotion.types(node.parameters[0])[1]
                    if compiled is not None and compiled.kind != "c":
                        # imag of a real expression lowers to 0 without emitting
                        # the operand, so its reductions are never evaluated.
                        continue
                if isinstance(node, prim.If):
                    stack.append((node.else_, False))
                    stack.append((node.then, False))
                    stack.append((node.condition, uncond))
                    continue
                if isinstance(node, prim.LogicalAnd | prim.LogicalOr):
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
        """A reduction's ``domain`` without the loops of its statement it ignores.

        See :func:`_without_loops_ignored`; the loops are those of statement
        ``stmt_id``, over its domain, the points its instruction runs at: an
        affine ``if`` narrows the domain, and the rest of a guard is the
        instruction's predicate. The names a domain may name besides them are
        the ones a call fixes, its sizes and its scalars, and the binders of
        the statement's sums.
        """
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
        """Plan the reductions of ``expr``, outermost first.

        See :meth:`plan_reductions` for the rules.

        ``renaming`` is what the enclosing reductions' binders became, ``owner``
        the statement each name already belongs to, and ``seen`` the domains
        the names of this statement's reductions stand for so far.
        """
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
                # ones for every sum of this statement over the same domain, as
                # its own binders would be. A sum a Python temporary holds,
                # written out at every use, is then one sum (_shared_sums).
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
        """How this reduction's binders were renamed, if they were.

        ``statement`` is the statement the reduction is read in, the one being
        lowered when it is not given.
        """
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

    # }}}

    def add_reduction_domain(
        self, reduction: Reduction, inames: Sequence[str] | None = None
    ) -> None:
        """Record a reduction's iteration domain as a domain of the kernel.

        A planned reduction contributes the domain :meth:`plan_reductions`
        stated over the kernel's names, in which a renamed enclosing binder is
        renamed too; the domain under the written names would tie the inner
        loop to the outer reduction of a different statement.
        """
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
            from loopty.idx import to_set

            self.extra_domains.append(to_set((size,), names=(binder.name,)))


def _storage_plan(
    term: Term, layouts: Mapping[str, str | Layout] | None
) -> dict[str, str | Layout]:
    """Each domain array's layout, with scheduled choices overriding declarations.

    ``layouts`` may name only arrays over a domain, and only a layout of
    :data:`loopty.domain.STORAGES`; anything else is refused, since a dense or
    ragged array has one layout and no choice to make.
    """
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
    """Whether a single domain stored boxed is an array of the box's shape.

    It is when every extent of its box is non-negative at every size
    (:meth:`loopty.domain.Polyhedron.extents_never_negative`). Otherwise a
    size at which an extent is negative, ``n - 1`` at ``n = 0``, would give
    the array a negative shape, where the argument, whose domain is empty
    there, has a box of no cells; such a domain is a flat buffer instead,
    addressed row-major through the same extents, which differ from the
    argument's only where there is no point to address.
    """
    return not isinstance(domain, Union) and all(domain.extents_never_negative())


def _refuse_packed_without_interval_rows(term: Term, builder: _Builder) -> None:
    """Refuse a packed array whose domain has a row that is not an interval.

    The packed layout stores a row as the run from its first column to its
    last, and addresses ``(r, j)`` as ``table[r] + j``, so a column the row
    skips (``j % 2 == 0``) would take a cell it does not have. Asked of isl
    for every size (:meth:`loopty.domain.Polyhedron.rows_are_intervals`).
    """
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
    """``domain`` with its set dimensions named exactly ``inames``.

    A statement domain may arrive with more dimensions than the inames it is
    being used for: a reduction's domain carries the enclosing inames so that a
    ragged bound can depend on the row. The extra leading dimensions become
    parameters, which is how they reach loopy (as the scalar temporaries that
    hold ``off[r+1] - off[r]``).
    """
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
    """``domain`` with each parameter ``renaming`` names renamed.

    How a nested reduction's domain follows an enclosing binder that
    :meth:`_Builder.plan_reductions` renamed: the binder is a parameter of the
    inner domain, and it has to name the loop the renamed binder became. All
    at once, by :func:`loopty.names.rename`, which checks the result.
    """
    params = set(_domain_params(domain))
    wanted = {old: new for old, new in renaming.items() if old in params}
    if not wanted:
        return domain
    return rename(domain, wanted, what="a nested sum's domain, its binders renamed")


def _without_loops_ignored(
    domain: isl.Set, nest: isl.Set, known: set[str] | frozenset[str]
) -> isl.Set:
    """``domain``, a sum's, with the loops its points do not depend on left out.

    A sum's domain names every loop around its statement as a parameter (see
    :func:`_domain_over`), and loopy reads a domain that names a loop as one
    defined inside that loop: it opens the sum's loop inside it. For a loop it
    runs in sequence that is where the sum runs anyway. For a loop tagged
    ``ilp`` it is not: loopy then opens one loop of the sum per lane and runs
    the lanes one after another, where a sum over the same box beside the
    lanes, as plain loopy writes it, runs them interleaved in one loop, each
    lane with an accumulator of its own (#264).

    So a loop is left out when the sum's points do not depend on it: within
    ``nest``, the statement's loops over its loop variables, isl's gist of
    ``domain`` names it in no constraint. ``gist`` keeps the domain the same
    set wherever ``nest`` holds, which is wherever loopy runs the sum's update,
    since the update carries the statement's own predicates. A loop a bound
    reads (a triangle's ``j < i``, a clause the sum is narrowed by, ``if k ==
    j``) stays, and so does the nesting it makes. The result is checked to be
    that same set, and bounded where ``domain`` is; a domain isl does not
    simplify so is kept as it was, and so is one whose statement never runs,
    within which any set is the same.

    ``known`` names the parameters other than the loops that a domain may name
    and still lose them: the sizes, the scalars and the binders of sums, which
    nothing in the kernel assigns. A domain that names anything else keeps
    every loop, as it was. That is a ragged row's length, ``cnt_r`` or
    ``nl_cnt_r``, which is assigned inside the row's loop, and only a domain
    that names the row's loop is nested where it is assigned.
    """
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
    # out, or one the domain never named, must not come back as a parameter,
    # since loopy nests a domain inside every loop it names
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
    """Whether the kernel runs ``stmt`` over its loops, its guard a predicate.

    So it is where the guard narrows the domain by a scalar parameter,
    ``if i + k < m``: the compiled loops keep the traced limits and the
    guard is computed at each point, in numpy's types (see
    :func:`lower_generic`). Elsewhere the loops run over the narrowed domain,
    the points isl counts.
    """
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


def _same_set(left: isl.Set, right: isl.Set) -> bool:
    """Are two domains the same set, once their parameters are aligned?"""
    try:
        first = left.align_params(right.get_space())
        second = right.align_params(first.get_space())
    except Exception:  # pragma: no cover - isl declines to align
        return False
    return bool(first.is_equal(second))


def _forget_params(domain: isl.Set, params: Sequence[str]) -> isl.Set:
    """Drop ``params`` from a set, existentially, then remove the dimensions.

    Eliminating first and projecting second is the point: projecting a parameter
    out of ``0 <= j < cnt_r`` alone would leave ``cnt_r > 0`` behind as a
    constraint on the remaining dimensions, and a row loop that skipped empty
    rows is not the loop the term describes.
    """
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
    """The ragged row lengths bounding ``stmt``, each with its row's position.

    A row length is assigned inside its row loop, so the statement's domain
    has to be cut after that loop: see :func:`_statement_domains`. Only the
    lengths whose row is one of the statement's loops are listed.
    """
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
    """Where each statement's domain is cut so that every loop is defined once.

    loopy defines an iname in exactly one domain, and a statement's domain is
    over every loop around it. Two statements at different depths of one loop,
    ``y[r] = y[r] + a[r, j]`` inside the loop over ``j`` and ``z[r] = 1.0``
    after it, contributed ``{ [r, j] }`` and ``{ [r] }``, and loopy refused the
    second for redefining ``r`` with a bare ``RuntimeError``. So a statement's
    domain is cut after every loop at which another statement leaves its nest:
    after position ``k`` when the other's loops agree with its first ``k + 1``
    and then stop or go on into a different loop. ``{ [r, j] }`` becomes
    ``{ [r] }`` and ``[r] -> { [j] }``, the first merges with the other
    statement's domain, and the nest is the one the source wrote.

    A statement bounded by a ragged row length is cut after the row loop as
    well, because the length is assigned inside it (``ragged_bounds``, see
    :func:`_statement_domains`). Dense loops before the first loop the length
    bounds get their own stretch. Every cut is then passed on to each statement
    that has the loops up to it and more loops beyond: two statements that
    share the loops ``r`` and ``i``, one of which goes on into a fiber of row
    ``r``, have to be cut alike after ``r``, or the one cut there defines ``r``
    in ``{ [r] }`` and ``i`` in ``[r] -> { [i] }`` while the other defines both
    in ``{ [r, i] }``, and no two of those domains merge. Passing a cut on can
    call for another, so it is repeated until nothing changes.

    A traced term gives every loop an iname of its own (a second ``for r`` is
    ``r_0``), so agreeing on a name is agreeing on a loop. A statement whose
    loops need no cut keeps its single domain, as every statement did before.
    """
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


def _outer_part(domain: isl.Set, keep: int) -> isl.Set:
    """``domain`` over its first ``keep`` dimensions: the loops outside the rest.

    The constraints that mention an inner dimension are dropped, not projected
    out. Projecting ``j`` out of ``0 <= j < m`` leaves ``m >= 1`` behind, which
    says when the inner loop has an iteration and bounds nothing about ``r``.
    Two inner loops side by side, over ``m`` and over ``p``, would then give the
    loop over ``r`` the union of ``m >= 1`` and ``p >= 1``, which is not convex
    and so cannot be one loop: :func:`_merge_domains` would refuse the kernel.
    Beside a statement at the outer depth the union is the whole range again,
    and the constraint would only come back as a predicate on the inner
    statement. What is dropped is not lost: the innermost domain of the
    statement keeps every constraint, so the statement's instances are its
    domain, exactly. So are the constraints on the sizes alone (``m >= 0``),
    which bound no loop: kept, they would make this range differ from the same
    loop's range in a statement that has no ``m``, and the merged loop would
    carry them as a predicate.

    Dropping can leave a loop without a bound when its bound was written
    through an inner loop (``0 <= r <= j < n``), which no loop a person writes
    does. The projection is used then, which is a loop range too.
    """
    total = domain.dim(isl.dim_type.set)
    if keep >= total:
        return domain
    inner = total - keep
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
) -> list[isl.Set]:
    """The domains a statement contributes, one per stretch of its loop nest.

    loopy refuses a domain whose parameter is written inside a loop the same
    domain provides ("domain parameter may not be written inside a domain
    dependent on it"), and a ragged bound is exactly that: ``cnt_r`` is assigned
    inside the ``r`` loop, and it bounds ``j``. The cure is the shape loopy wants
    anyway, a nest of domains: ``{ [r] : 0 <= r < n }`` outside, and
    ``[r, cnt_r] -> { [j] : 0 <= j < cnt_r }`` inside it.

    The nest is also cut at each position of ``cuts``, where another statement
    leaves the loop (see :func:`_depth_cuts`). Each stretch of loops is a domain
    over those loops, with the loops outside it as parameters and the loops
    inside it dropped (see :func:`_outer_part`); a row length assigned inside
    the stretch, or deeper, is forgotten from every stretch but the last. A
    dense statement no other one leaves keeps its single domain.
    """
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
        stretch = _outer_part(full, end + 1)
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
    """Drop constraints from ``inner`` already implied by ``outer_domains``,
    and remove outer-loop parameters that ``inner`` no longer constrains.

    Used when an instruction references two sibling child domains under the
    same ancestor (which would otherwise branch Loopy's domain tree): an
    independent inner loop such as ``0 <= e < d`` no longer carries redundant
    constraints on the outer loops, so Loopy places it as its own root domain.
    """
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
    # and not kept; dropping a middle outer iname while keeping an ancestor
    # (e.g. keeping `r` and dropping `i` in `r -> i -> j`) would branch Loopy's
    # domain tree.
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
    """Detach independent inner domains only when an instruction branches the tree.

    Loopy forbids an instruction whose ``within_inames`` reach two distinct
    leaves of the same domain tree (``CannotBranchDomainTree``), e.g. an outer
    nest with both a reduction domain ``j_3`` and an independent feature loop
    ``0 <= e < d``.  Detaching *only* domains participating in such a branch
    keeps ordinary nested inner loops (such as ``r -> j``) nested under their
    parent domain.
    """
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
    """Refuse a kernel in which two domains still define one loop.

    What is left once :func:`_merge_domains` has merged the domains over the
    same loops and :func:`_depth_cuts` has cut every nest another statement
    leaves: a term built by hand that uses one name for two different loops,
    such as ``j`` inside ``r`` in one statement and on its own in another.
    loopy would refuse it with a bare ``RuntimeError`` about a generated
    domain; this names the loop and the two domains.

    Which of the two it is is read off the term. Every statement that has the
    loop has the same loops around it when the name is one loop, as it always
    is in a traced term, and then the name is not the problem, and asking for a
    rename would send the reader after one that does not exist: the refusal
    says instead that the lowering could not give the loop one domain, and
    which statements share it.
    """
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


def _count_inits(
    term: Term, builder: _Builder, domains: Sequence[isl.Set]
) -> tuple[list[Any], dict[str, str], dict[str, frozenset[str]]]:
    """Instructions assigning the ragged bound parameters, their ids, and reads.

    A domain parameter named ``cnt_r`` (see :data:`COUNT_PARAM`) is a ragged
    bound: the length of row ``r`` of whichever array has ``cnt`` as its counts
    family. It is emitted as a scalar temporary inside the ``r`` loop, computed
    from the counts array when that is a parameter and from the offsets when it
    is not. loopy then generates ``for (j = 0; j < cnt_r; ++j)``.

    The three results are the instructions, the id of each parameter's
    instruction, and the array each instruction reads, which is what
    :func:`lower_generic` orders it by.
    """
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
                        # loopy would infer from a writer of the counts; see
                        # the statements' instructions in lower_generic.
                        within_inames_is_final=True,
                        temp_var_type=lp.Optional(np.dtype(np.int32)),
                    )
                )
                ids[param] = insn_id
    from loopty.trace import accesses_in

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
    """How many loops of a statement enclose the innermost loop ``param`` bounds.

    ``loops`` is the statement's loop nest over its loop variables, before a
    guard narrowed it (its ``loop_domain``). A loop over a ragged fiber reads
    its bound where it starts, once per iteration of the loops around it, so
    those are the loops across whose iterations the body sees a row length
    change, and the innermost loop the length bounds has the most of them:
    in ``for j in val.dom[r]: for k in val.dom[r]:`` the loop over ``k``
    reads the length once per ``j``, and only counting the loop over ``j``
    missed a rewrite inside it (#111). A guard can make that loop's bound
    follow from another's, ``if k == j:``, which isl then leaves out of the
    narrowed domain, and the body still reads it. When ``param`` bounds none
    of the loops, all of them count.
    """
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
    """Refuse a row length that a loop inside its row would read stale.

    The lowered kernel computes the length of row ``r`` once per row, in the
    loop over ``r`` (:func:`_count_inits`). The body reads it where the loop
    over the row's fiber starts, once per iteration of every loop around that
    one. The two agree unless a statement rewrites the cell the length is read
    from inside a loop that sits between the two and also encloses a statement
    bounded by it::

        for r in y.dom:
            for i in x.dom:
                y[r] = y[r] + x[i] + reduce_sum(val[r, j] for j in val.dom[r])
                cnt[r] = 1

    From the second ``i`` on, the body sums a row of the new length and the
    lowered kernel one of the old. :func:`lower_generic` refuses the rewrite
    that comes between two statements in the body's order; this is the same
    stale length across the iterations of a loop the two share, whichever of
    them comes first in the body, and it is refused the same way. Two rewrites
    are not refused. One inside the loop over the fiber itself: that loop reads
    its bound once, when it starts, in the body as in the lowered kernel. And
    one of another row's cell (:func:`_writes_its_row`): ``cnt[r + 1] = 0``
    inside row ``r`` changes a length that both runs read when row ``r + 1``
    starts.

    ``uses`` maps a bound's instruction to each statement bounded by it, with
    how many of the statement's loops enclose the start of the innermost loop
    the bound bounds (:func:`_loops_before_fiber`, or every loop for a sum).
    """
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
    """Can ``writer`` write a cell its own row's length is read from?

    The row is ``writer``'s loop variable at depth ``row - 1``, and the cells
    are that variable plus each of ``shifts``: ``cnt[r]``, or ``off[r]`` and
    ``off[r + 1]``. Asked of the statement's domain, so a write a guard masks
    where isl can state the guard is not counted. An index isl cannot state
    reaches every cell (:func:`loopty.flow.access_relation`), so the answer
    errs towards a refusal.
    """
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
    """Lower ``term``, keeping the map from term statements to instructions.

    This is :func:`lower` plus bookkeeping. A schedule needs to say *which term
    statement* it would reorder, and an executor needs to know which arguments
    the kernel writes; both are recorded here rather than recovered by matching
    names against generated code.

    ``layouts`` chooses the layout of an array over a polyhedral domain,
    ``{"L": "packed"}``; every such array is boxed otherwise.

    Every kernel loopty makes is built here, inside
    :func:`loopty.isl_reading.declining`, so that loopy reads its subscripts,
    when the lowering asks it to and while it builds the kernel, as it reads
    them when it checks and generates the kernel.
    """
    _refuse_reserved_names(term)
    _refuse_free_name_sorts(term)
    _refuse_colliding_ids(term)
    if term.evaluations:
        from lanky.ledger import Status

        from loopty.oracle import IslOracle
        from loopty.typing import evaluation_bounds

        oracle = IslOracle()
        for fact in evaluation_bounds(term):
            answer = oracle.establish(fact) or fact
            if answer.status not in (Status.DECIDED, Status.PROVED):
                raise LoweringError(
                    f"the unused condition at {fact.where} still evaluates its "
                    f"array reads. {fact.statement} is {answer.status.value}. "
                    "Guard the index before reading it"
                )
    from loopty.fast_math import (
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
    #: domain is widened by :func:`_merge_domains` can get it back as a
    #: predicate; see :func:`_restore_narrower_domains`.
    own_domains: dict[str, list[isl.Set]] = {}
    #: Each instruction that computes a sum of a statement once, before it
    #: (:func:`_shared_sums`), and the statement.
    sum_statements: dict[str, str] = {}
    #: Instruction id that computes each hoisted shared reduction temporary.
    sum_insn_of_temp: dict[str, str] = {}
    cuts = _depth_cuts(term, ragged_bounds)

    for stmt in term.stmts:
        if not isinstance(stmt, Stmt):  # pragma: no cover - defensive
            raise LoweringError(f"not a statement: {stmt!r}")
        # A scalar introduced by a guard can be far outside the array's
        # extent. For 0 <= i + k < m, a piecewise loopy bound on an empty
        # domain can start at -k and run through n-1 even when k is near
        # INT64_MAX. Keep the traced loop limits and apply the original
        # guard as an instruction predicate, including on shared sums.
        loop_stmt = stmt
        # So is a guard on a row's length (val.dom[r].size > 0), which the
        # predicate computes where the statement runs (_Builder.row_length):
        # the length is assigned inside the row's loop, which no domain of the
        # row's loop may name.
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
        if zeroes_union:
            # Independently sized pieces need not form one convex loop.
            # All extent parameters are nonnegative for a valid allocation.
            # Keep the exact pieces as instruction predicates inside a bounded
            # hull, including where one of them is empty.
            for points in mine:
                loop = points
                if points.n_basic_set() > 1:
                    for size in target_type.domain.extent_names():
                        pos = loop.find_dim_by_name(isl.dim_type.param, size)
                        if pos >= 0:
                            loop = loop.lower_bound_val(isl.dim_type.param, pos, 0)
                    loop = isl.Set.from_basic_set(loop.convex_hull())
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
                "loopty.term.Stmt. Write the whole right-hand side, or use "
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
        # the right-hand side, the subscripts of the assignee, the guard, the
        # accumulated cell, and the offsets a ragged access, read or written,
        # indexes through. A name missing here is a dependence edge that is
        # never drawn, so the list is not written out a second time. The last
        # of those is the edge loopy's single-writer heuristic used to supply
        # when one statement wrote the offsets; the dependences below are
        # final, so it has to come from the collector, and it follows the body.
        read_arrays = {
            array
            for array, _indices, kind, _inames, _domain in statement_accesses(
                stmt, term
            )
            if kind in ("read", "acc")
        }
        written = stmt.assignee.array

        # Order the statements by their data: a statement runs after every
        # earlier one it could read from, write over, or overwrite the input of.
        # This is the whole of the order within one iteration, which is why the
        # instruction's dependences can be final.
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
        # another: two instructions that reduce over one iname, one after the
        # other, are a cycle to loopy (note 8 in docs/loopy-notes.md).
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
                # others. Left open, loopy adds to an instruction the loops of
                # every instruction that writes what it reads, less the loops
                # the writer's subscripts name, so ``z[r] = z[r] + y[r]`` after
                # the loop over ``j`` that accumulates ``y[r]`` was put inside
                # that loop, ran once per ``j``, and never ran for a row whose
                # loop over ``j`` is empty. See note 12 in docs/loopy-notes.md.
                within_inames_is_final=True,
                depends_on=frozenset(depends),
                # Final, so that loopy adds nothing to it. Its single-writer
                # heuristic makes an instruction depend on the only writer of
                # anything it reads, wherever that writer is in the body. When
                # the writer comes later and feeds this statement only across
                # an iteration of an enclosing loop, as the pressure a wave
                # update reads from the previous time level does, the edge
                # points against the one drawn here and loopy refuses the
                # cycle. An instruction dependence orders two statements within
                # one iteration; the order across iterations is the loop's.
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
        # at the place of the first statement that needs it: after every
        # earlier writer of the array it reads, and before every later one.
        # Left to loopy's single-writer heuristic, it waited for that writer
        # wherever it was in the body, and when the writer came later (a
        # statement that rewrites the offsets after a ragged loop has read
        # through them) the three instructions made a cycle.
        #
        # A bound is computed once, so a statement that needs it after its array
        # has been rewritten would see the old row length, and through the new
        # offsets when those are what was rewritten. That order is refused.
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
    merged = _nest_domains(_merge_domains(domains))
    merged = _detach_branching_domains(merged, insns, set(ragged_bounds))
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
    kernel = lp.make_kernel(
        [_backend_domain(domain) for domain in merged],
        _distinguish_scalars(insns),
        args,
        target=target_for(target),
        lang_version=_LANG_VERSION,
        name=_kernel_name(term.name, [arg.name for arg in args]),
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
    # choose an order otherwise, and its choice is not checked against the term:
    # for the Jacobi stencil it puts the space loop outside the time loop, which
    # reverses a dependence. The traced order is the one the term means, and any
    # departure from it is a schedule, hence a cast, hence checked.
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
    """Whether the compiled code may fuse ``a * b + c`` into one multiply-add.

    Not when any output is ``exact``. A fused multiply-add rounds once where
    the native run, which is Python and numpy arithmetic, rounds after the
    multiplication and again after the addition, so the two can differ in the
    last bit, and an ``exact`` output is compared bit for bit. The class is the
    one the differential test judges the output by
    (:func:`loopty.executor.exactness_of_output`): the element sort joined with
    the accumulations that write it, so ``Real.exact`` pins contraction off and
    ``Real`` leaves it to the compiler. The pin covers the whole kernel, since
    a compiler flag and a file-scope pragma cannot pick out one output. Which
    compilers contract when is note 9 in ``docs/loopy-notes.md``.
    """
    from loopty.executor import exactness_of_output

    return not any(
        exactness_of_output(term, None, name) == "exact"
        for name in _written_arrays(term)
    )


def _no_contraction_preambles(target: str | None) -> tuple[tuple[str, str], ...]:
    """The preamble that asks the target's compiler not to contract, if any."""
    pragma = NO_CONTRACTION_PRAGMAS.get(target or "c")
    return () if pragma is None else ((_NO_CONTRACTION_TAG, pragma),)


def _power_preambles(term: Term, target: str | None) -> tuple[tuple[str, str], ...]:
    """The headers a power needs on the C targets, when the term has one.

    loopy writes ``x ** 2`` as ``x * x``, and any other power as a call: of
    ``pow`` (``powf``) for a floating exponent, whose header ``math.h`` it
    never includes (note 2 in ``docs/loopy-notes.md``), and of a
    ``loopy_pow_<base>_<exponent>`` it defines for an integer one, whose
    signature names ``int32_t`` above the ``stdint.h`` it includes. Both
    failed to compile, ``x ** -1`` and ``x ** 0.5`` alike (#84). The lowering
    gives a floating power a floating exponent (:mod:`loopty.promotion`),
    which leaves the integer definition to integer powers. A complex base
    keeps an integer exponent, and the definition's signature names
    ``double complex`` above the ``complex.h`` loopy includes, so a term with
    complex values gets that header here too. See note 19.
    """
    if (target or "c") not in ("c", "c-source", "wasm"):
        return ()
    nodes = [
        node
        for stmt in term.stmts
        for node in walk((stmt.assignee, stmt.expr, stmt.guard))
    ]
    if not any(
        isinstance(node, prim.Power)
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
        isinstance(node, prim.Call)
        and isinstance(node.function, prim.Variable)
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
    """``domain`` as loopy keeps a kernel's domain: one piece when it is convex.

    loopy main keeps a domain as a set of several pieces, and the disjoint
    cases of ``i < min(n, m)`` then acquire a nonconvex gist in its bounds
    generation; a convex domain is given to it as its hull. loopy 2025.2
    makes the same hull of a set itself (``isl_helpers.convexify``).
    """
    if domain.n_basic_set() > 1:
        hull = domain.simple_hull().to_set()
        if hull.is_equal(domain):
            domain = hull
    return to_named_set(domain)


def _no_assumptions(domains: Sequence[isl.Set]) -> isl.BasicSet:
    """The kernel's first assumptions: none, over its parameters in a fixed order.

    loopy's own, when it is given none, is the universe over the parameters
    of the domains that are no loop, taken from a ``frozenset``, so their
    order followed the process's hash seed, and with it the order isl writes
    the sizes in every bound it generates (``-4 + nt + nx`` or ``-4 + nx +
    nt``), and the text ``loopty run --emit-code`` prints (#125). Here they
    come in the order the domains name them first, which is the term's.
    """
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
    """What the sorts of the scalar parameters say about them, for loopy.

    ``i: Fin[n]`` is a *declaration* that ``0 <= i < n``, and loopy has no other
    way to learn it: a scalar is a plain value argument, so a kernel writing
    ``x[i]`` fails loopy's own bounds check ("could not establish ... is a
    subset of ...") for the legal call as readily as for the illegal one, which
    is a blanket refusal rather than a safety net.

    Telling loopy is sound because the declaration is enforced where it can be:
    :func:`loopty.contract.scalar_parameters` refuses an argument outside its
    sort at both entry points that run a kernel, so no run reaches here with an
    ``i`` the assumption is false of. ``Nat`` contributes non-negativity and
    ``Int`` nothing. A constraint naming something loopy does not have as a
    parameter is dropped rather than guessed at.

    The sizes the kernel is passed are said to be non-negative too, always.
    loopy main checks an access over the domain of its instruction intersected
    with the kernel's assumptions, aligned by name, which brings every
    parameter of the kernel into it (loopy 2025.2 left the assumptions out
    when they said nothing), and it checks an access only when that domain
    names everything the array's shape does. So ``off[0]`` of ``off:
    Arr[Fin[n + 1], Nat]``, written outside any loop, is checked, and refused
    for ``n = -1`` unless loopy is told that sizes are not negative. The
    contract refuses the one argument that would make it so, an ``off`` of
    no cells (:func:`loopty.contract.sizes_not_negative`), and every fact
    about a kernel is decided with its sizes non-negative.
    """
    from loopty.contract import sort_bound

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
            # cannot resolve the sizes without the call's arguments, but loopy
            # has every size the bound names as a parameter, so the bound is
            # stated as an affine constraint over them.
            from lanky.terms import free_variables

            from loopty import idx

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
    # constraint in the kernel's own outer parameters, and a scalar argument is
    # not one of them until this assumption introduces it.
    params = ", ".join(sorted(names))
    return isl.BasicSet(f"[{params}] -> {{ : {' and '.join(pieces)} }}")


def _merge_domains(domains: Sequence[isl.Set]) -> list[isl.Set]:
    """One domain per tuple of inames, because loopy defines each iname once.

    Every statement contributes its own domain, so two statements in the same
    loop contribute the same domain twice and loopy refuses the second one:
    "redefines iname 't' that is part of a previous domain". A reduction over a
    fiber contributes the same inner domain as the statements inside that fiber,
    for the same reason. Identical domains are therefore dropped.

    Two domains over the same inames that are genuinely different sets are
    merged by union, which is what a branch produces: the statement under an
    ``if`` has a narrower domain and the loop has to run over the wider of the
    two. The narrower statement does not simply inherit the union;
    :func:`_restore_narrower_domains` gives it back its own domain as an
    instruction predicate, so the loop is the union and the statement is not. A
    union that is not convex, ``i == 0`` and ``i == n - 1`` from ``if i == 0 or
    i == n - 1:``, is no single domain loopy can give an iname, and the loop
    runs over its convex hull instead, every statement predicated back to its
    own points the same way. A hull isl cannot give as one piece is refused
    here, naming the domains, rather than left to loopy to fail on later.
    """
    merged: list[isl.Set] = []
    for domain in domains:
        names = tuple(domain.get_var_names(isl.dim_type.set))
        for position, seen in enumerate(merged):
            if tuple(seen.get_var_names(isl.dim_type.set)) != names:
                continue
            try:
                left = seen.align_params(domain.get_space())
                right = domain.align_params(seen.get_space())
            except Exception:  # pragma: no cover - isl declines to align
                merged.append(domain)
                break
            if left.is_equal(right):
                break
            union = left.union(right).coalesce()
            if union.n_basic_set() != 1:
                union = isl.Set.from_basic_set(union.convex_hull())
            if union.n_basic_set() != 1:  # pragma: no cover - a hull is one piece
                raise LoweringError(
                    f"two domains over {names} that do not merge into one: "
                    f"{seen} and {domain}. loopy gives an iname a single "
                    "domain, so the two loops need different inames."
                )
            merged[position] = union
            break
        else:
            merged.append(domain)
    return merged


def _nest_domains(domains: Sequence[isl.Set]) -> list[isl.Set]:
    """The domains in the order loopy reads their nesting from.

    loopy has no explicit tree of domains. It walks the list and nests a domain
    inside the one before it when its parameters name that domain's inames,
    and otherwise climbs out until it finds a domain it depends on or reaches
    the top (``LoopKernel.parents_per_domain``). So the row-length domain
    ``[q, nl_cnt_q] -> { [j] : ... }`` of a ragged loop has to come after the
    domain of ``q`` with nothing unrelated in between. The domains are
    collected statement by statement, with the reductions' domains after all
    of them, and a kernel whose ragged loop is followed by a second loop gave
    ``[{q}, {p}, {j over q}]``: loopy made the ``j`` domain a root, and only
    got its loop right by moving ``q`` out of the parameters again inside
    ``combine_domains``, through a call islpy deprecates.

    Each domain is put right after the domain whose inames it names as
    parameters, the deepest one when it names several, and the order is
    otherwise the order the domains came in. A list that was already nested
    is returned in the same order.
    """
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


def _restore_narrower_domains(
    insns: Sequence[Any],
    own_domains: Mapping[str, Sequence[isl.Set]],
    merged: Sequence[isl.Set],
) -> list[Any]:
    """Predicate every instruction whose domain :func:`_merge_domains` widened.

    loopy gives an iname one domain, so two statements over the same iname with
    different bounds have to share the union of the two. Sharing it silently is
    wrong: a statement written over ``0 <= i < 2`` would then execute over the
    four points of ``0 <= i < 4``, writing cells the term says it does not
    write. The union is still the loop, and each statement gets back its own
    domain as an instruction predicate, which loopy emits as an ``if`` around
    the statement inside the wider loop.

    The predicate is the *gist* of the statement's domain relative to the merged
    one, so a statement that was not widened gets nothing and the generated code
    is unchanged. A gist isl cannot render as a condition (an existentially
    quantified constraint, say) is refused rather than dropped: dropping it is
    exactly the silent widening this exists to prevent.
    """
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
            # that is affine and contradictory). It still has to be an
            # instruction, because loopy builds the loop from the merged
            # domain, so it gets a condition nothing satisfies rather than
            # running everywhere the wider domain does.
            out.append(prim.Comparison(0, ">", 0))
            continue
        extra = narrow.gist(wide)
        if extra.plain_is_universe():  # pragma: no cover - is_equal caught this
            continue
        try:
            out.append(set_to_cond_expr(to_named(extra)))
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
    """Names the generated code itself mentions: domain parameters and variables.

    This is not a nicety. loopy builds the device function's signature from the
    names the kernel body needs, and the host wrapper's call from the names the
    kernel *has*; a value argument that occurs only in another argument's shape
    is in the second list and not in the first, and the two lists then disagree
    about what is being passed. Declaring only the names the code uses keeps
    them the same list.
    """
    names: set[str] = set()
    # The callee of a call is the name of a function the target provides, such
    # as ``sqrt``, and loopy resolves it through its callable registry. It is
    # not a value the kernel is passed, so it must not become a value argument;
    # it is collected separately and removed at the end.
    functions: set[str] = set()
    for domain in domains:
        names.update(_domain_params(domain))
    for insn in insns:
        for expr in (
            insn.assignee,
            insn.expression,
            *getattr(insn, "predicates", ()),
        ):
            for node in walk(expr):
                if isinstance(node, prim.Call) and isinstance(
                    node.function, prim.Variable
                ):
                    functions.add(node.function.name)
                elif isinstance(node, prim.Variable):
                    names.add(node.name)
    return names - functions


def _arguments(
    term: Term,
    builder: _Builder,
    domains: Sequence[isl.Set],
    count_ids: dict[str, str],
    insns: Sequence[Any],
) -> tuple[list[Any], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """The loopy arguments of a term, in signature order.

    Sizes the code uses become value arguments, and an array keeps its symbolic
    shape when every name in it is one of those, which is how loopy deduces ``n``
    from the array that was passed for ``y``. A size that appears in no loop
    bound and no expression is deliberately not declared, and the arrays whose
    shape mentions it are declared without one: see :func:`_used_names`. A ragged
    array is a flat buffer of a length no loop bound knows, so it is always in
    that case, and its offsets argument is what gives its rows back.

    A program's temporaries (:attr:`loopty.term.Term.temporaries`) come last,
    as loopy temporaries: see :func:`_temporary`.
    """
    used = _used_names(domains, insns)
    # An array the generated code never mentions cannot be passed: loopy's C
    # target lists only the arrays the body touches in the device function's
    # signature and passes every argument from the host wrapper, so such a
    # parameter shifts every later argument into the wrong register (observed
    # as zeros and a corrupted heap). Refuse the term instead; see
    # docs/loopy-notes.md, note 1.
    # An array a math step left unread is set aside: the schedule takes it, as
    # the kernel does, and the compiled run neither declares nor passes it.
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

    def declare_value(name: str, dtype: np.dtype) -> None:
        if name in declared:
            return
        args.append(lp.ValueArg(name, dtype))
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
            from loopty.layout import components

            shape = tuple(_plain(extent) for extent in components(typ.layout.buffer))
        elif typ.domain is not None:
            # Only a single domain in a box has a shape, and only when no
            # extent of the box can be negative (box_is_shape); a union, or
            # packed rows, is a flat buffer of a length no loop bound states.
            if builder.storage[name] != "box" or not box_is_shape(typ.domain):
                return None
            shape = tuple(_plain(extent) for extent in typ.domain.box())
        else:
            shape = tuple(_plain(size) for size in typ.axes)
        # Retain every extent the source bounds reader can express, including
        # min/max and arithmetic on their affine regions. A product of named
        # sizes still needs a reflected integer in the device signature.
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
        """Row-major strides for an array whose shape cannot be declared.

        An array of several axes whose first extent is a size the code never
        mentions, ``coords: Arr[Fin[nv], Fin[2], Real]`` read only as
        ``coords[cell[c, k], d]``, is declared without a shape (see
        :func:`_used_names`), and loopy then indexes it in one dimension only.
        Its strides need only the extents after the first. Give the known
        strides directly and let loopy pass other strides from the supplied
        buffer. Such a stride is a device argument even for a constant index.
        """
        if typ.layout is not None:
            from loopty.layout import components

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
            declare_value(name, numpy_dtype(typ))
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
            # the same: the executor passes it zeroed and reads it after the
            # run, which a temporary would not let it do (loopty.compose).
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
    """The loopy temporary for a constant table (:class:`loopty.table.Table`).

    Read-only, with the table's values as its initializer, and in global
    memory: loopy writes it once, outside the kernel's function, as a
    ``static`` array on the C target and a ``__constant`` one on OpenCL, with
    every digit of each value (its ``repr``), so the compiled run reads the
    numbers the native one does. A private one would be an array on the stack
    of every call, initialized at every call.

    But for a complex table on OpenCL, which is private: pyopencl's complex
    numbers are structs, and loopy writes each value as a call,
    ``cfloat_new(1.0f, 2.0f)``, which is no constant expression, and an array
    outside the kernel's function, whose initializer has to be one, did not
    build ("initializer element is not a compile-time constant"). An array of
    the kernel's function may be initialized by calls.
    """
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
    """The loopy temporary for one of a program's own arrays.

    Where it lives depends on the target, because loopy 2025.2 allocates a
    temporary in global memory on one target and not on the other (note 16 in
    ``docs/loopy-notes.md``). On OpenCL it is a global temporary, which the
    PyOpenCL host code allocates for each call. On C it is private, which the
    C target declares as a variable-length array on the stack of the call
    (``double f[n];``): the C host code never allocates a global temporary and
    passes the device function a pointer it never set, so a global one there
    crashes the process. A schedule transforms it as a temporary
    (:meth:`loopty.schedule.Schedule.substitute` computes one where it is
    read), and the executor then takes it off the stack, as an argument it
    allocates itself (:func:`heap_temporaries`, #62).

    A ragged temporary is refused, since nothing would give it its offsets, and
    so is one whose shape names a size nothing else in the kernel uses, which
    loopy would have no value for.
    """
    if any(typ.ragged):
        raise LoweringError(
            f"{name} is an array {term.name} makes for itself, and it is ragged; "
            "a temporary has no offsets for its rows to be found by, so make "
            "it a parameter of the program instead"
        )
    if typ.layout is not None:
        from loopty.layout import components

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


def heap_temporaries(
    kernel: Any, term: Term, sizes: Mapping[str, int] | None = None
) -> tuple[Any, dict[str, tuple[tuple[int, ...], np.dtype]]]:
    """``kernel`` with a program's arrays off the C stack, and what to allocate.

    On the C targets a program's own array is a private temporary, which loopy
    declares as a variable-length array on the stack of the call
    (:func:`_temporary`), so the thread's stack bounded how large an
    intermediate could be, and one larger crashed the compiled run with no
    diagnostic (#62). Here each of them that is still a private temporary of
    ``kernel`` and that an instruction reads or writes (a substituted one is
    gone) becomes an argument instead, ``double *__restrict__ f`` after the
    others, with the temporary's shape and dtype, and the caller allocates it
    on the heap: :meth:`loopty.executor.LoopyExecutor.run` passes zeros, of
    the shape the call's ``sizes`` give it. The term and the schedule keep it
    a temporary, which is what a schedule's steps transform.

    With ``sizes``, one with no cells at them is left on the stack, where it
    takes none: loopy's C invoker cannot pass an empty array (note 3 in
    ``docs/loopy-notes.md``). Returns the kernel and, with ``sizes``, each
    argument added, with the shape and the dtype to allocate it in.

    The kernel is made once for each set of arrays moved and kept, so that
    calls at any sizes that move the same arrays share one translation unit,
    whose code is the same at every size: its shapes stay symbolic.
    """
    from pymbolic import evaluate

    _kernel, _term, movable, made = _heap_entry(kernel, term)
    moving: list[str] = []
    allocations: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    for name, temporary in movable:
        if sizes is not None:
            try:
                shape = tuple(
                    int(evaluate(extent, dict(sizes))) for extent in temporary.shape
                )
            except Exception:  # noqa: BLE001 - a size the call does not give
                continue
            if not all(extent > 0 for extent in shape):
                continue
            allocations[name] = (shape, temporary.dtype.numpy_dtype)
        moving.append(name)
    if not moving:
        return kernel, allocations
    key = tuple(moving)
    heaped = made.get(key)
    if heaped is None:
        heaped = _moved_off_the_stack(kernel, dict(movable), key)
        made[key] = heaped
    return heaped, allocations


#: For a kernel and a term, by their ids: each by a weak reference, so that
#: an id is told apart from a later object's and the entry goes with the
#: kernel; the temporaries :func:`heap_temporaries` may move; and the kernel
#: with each set of them moved.
_HEAP: dict[tuple[int, int], tuple[Any, Any, tuple[tuple[str, Any], ...], dict]] = {}


def _heap_entry(
    kernel: Any, term: Term
) -> tuple[Any, Any, tuple[tuple[str, Any], ...], dict]:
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
    scoped_names = {st.name for st in term.scoped_temporaries}
    for name, _typ in term.temporaries:
        temporary = kernel_entry.temporary_variables.get(name)
        if (
            name in flags
            or name in scoped_names
            or name not in touched
            or temporary is None
            or temporary.address_space != lp.AddressSpace.PRIVATE
            or not temporary.shape
            or getattr(temporary.dtype, "numpy_dtype", None) is None
        ):
            continue
        movable.append((name, temporary))
    if len(_HEAP) >= 256:
        _HEAP.clear()
    entry = (_referent(kernel), _referent(term), tuple(movable), {})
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
    return tuple(name for name, _temporary in _heap_entry(kernel, term)[2])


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


def _names_in(expr: Any) -> set[str]:
    """Free variable names of a size expression."""
    return {node.name for node in walk(expr) if isinstance(node, prim.Variable)}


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


_OPENCL_VEC_DTYPES: frozenset[np.dtype] = frozenset(
    np.dtype(t)
    for t in (
        np.float32,
        np.float64,
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
    )
)


def _isl_divisible(expr: Any, width: int, assumptions: Any) -> bool:
    """Return True iff ISL proves ``(expr) mod width == 0`` under ``assumptions``."""
    import islpy as isl

    if isinstance(expr, int):
        return expr % width == 0
    if assumptions is None:
        return False
    try:
        param_names = [
            assumptions.get_dim_name(isl.dim_type.param, i)
            for i in range(assumptions.dim(isl.dim_type.param))
        ]
        names = _names_in(expr)
        if not names.issubset(set(param_names)):
            return False
        param_str = ", ".join(param_names)
        a_set = (
            isl.Set.from_basic_set(assumptions)
            if isinstance(assumptions, isl.BasicSet)
            else assumptions
        )
        not_div = isl.Set(
            f"[{param_str}] -> {{ : ({expr}) mod {width} != 0 }}"
        )
        return a_set.intersect(not_div).is_empty()
    except Exception:
        return False


def _flatten_additive_terms(expr: Any) -> list[Any]:
    """Flatten ``expr`` into additive terms, distributing products over sums."""
    if isinstance(expr, prim.Sum):
        out: list[Any] = []
        for child in expr.children:
            out.extend(_flatten_additive_terms(child))
        return out
    if isinstance(expr, prim.Product):
        acc: list[list[Any]] = [[]]
        for child in expr.children:
            sub_terms = _flatten_additive_terms(child)
            acc = [[*prefix, t] for prefix in acc for t in sub_terms]
        out = []
        for factors in acc:
            coeff = 1
            rest: list[Any] = []
            for f in factors:
                if isinstance(f, int | np.integer):
                    coeff *= int(f)
                elif isinstance(f, prim.Product):
                    for sf in f.children:
                        if isinstance(sf, int | np.integer):
                            coeff *= int(sf)
                        else:
                            rest.append(sf)
                else:
                    rest.append(f)
            if coeff == 0:
                continue
            if not rest:
                out.append(coeff)
            elif coeff == 1:
                out.append(rest[0] if len(rest) == 1 else prim.Product(tuple(rest)))
            else:
                out.append(prim.Product((coeff, *rest)))
        return out or [0]
    return [expr]


def _exact_div_expr(expr: Any, width: int, assumptions: Any) -> Any | None:
    """Divide affine ``expr`` by ``width`` iff every term is provably divisible."""
    terms = _flatten_additive_terms(expr)
    quotients: list[Any] = []
    for term in terms:
        if isinstance(term, int | np.integer):
            ival = int(term)
            if ival % width != 0:
                return None
            if ival != 0:
                quotients.append(ival // width)
            continue
        if isinstance(term, prim.Product):
            factors = list(term.children)
            divided = False
            for idx, factor in enumerate(factors):
                if isinstance(factor, int | np.integer) and int(factor) % width == 0:
                    q_fac = int(factor) // width
                    if q_fac == 1:
                        factors.pop(idx)
                    else:
                        factors[idx] = q_fac
                    divided = True
                    break
            if not divided:
                return None
            if not factors:
                quotients.append(1)
            elif len(factors) == 1:
                quotients.append(factors[0])
            else:
                quotients.append(prim.Product(tuple(factors)))
            continue
        if isinstance(term, prim.Variable) and _isl_divisible(
            term, width, assumptions
        ):
            quotients.append(prim.FloorDiv(term, width))
            continue
        return None
    if not quotients:
        return 0
    return prim.flattened_sum(quotients)


def _split_vec_subscript(
    expr: Any, vec_name: str, width: int, assumptions: Any
) -> Any | None:
    """Decompose ``expr == width * q + vec_name`` and return ``q``, or ``None``."""
    terms = _flatten_additive_terms(expr)
    vec_count = 0
    base_terms: list[Any] = []
    for term in terms:
        if isinstance(term, prim.Variable) and term.name == vec_name:
            vec_count += 1
        else:
            if vec_name in _names_in(term):
                return None
            base_terms.append(term)
    if vec_count != 1:
        return None
    if not base_terms:
        return 0
    return _exact_div_expr(prim.flattened_sum(base_terms), width, assumptions)


def _vec_iname_full_width(entry: Any, vec_iname: str) -> int | None:
    """Return constant width W in (2,4,8,16) if ``vec_iname`` has full lanes [0,W)."""
    import islpy as isl
    from loopy.isl_helpers import static_max_of_pw_aff, static_min_of_pw_aff

    def _const_int(val: Any) -> int | None:
        if isinstance(val, int):
            return val
        if hasattr(val, "is_cst") and val.is_cst():
            return int(val.get_constant_val().to_python())
        return None

    try:
        bounds = entry.get_iname_bounds(vec_iname, constants_only=True)
        lo = _const_int(
            static_min_of_pw_aff(bounds.lower_bound_pw_aff, constants_only=True)
        )
        hi = _const_int(
            static_max_of_pw_aff(bounds.upper_bound_pw_aff, constants_only=True)
        )
        if lo is None or hi is None:
            return None
        width = hi - lo + 1
        if lo != 0 or width not in (2, 4, 8, 16):
            return None
    except Exception:
        return None

    # Verify via ISL that no instruction using vec_iname has a partial tail.
    assump = entry.assumptions
    for insn in entry.instructions:
        if vec_iname not in insn.within_inames:
            continue
        dom = entry.get_inames_domain(insn.within_inames)
        dom_set = isl.Set.from_basic_set(dom) if isinstance(dom, isl.BasicSet) else dom
        if assump is not None:
            a_set = (
                isl.Set.from_basic_set(assump)
                if isinstance(assump, isl.BasicSet)
                else assump
            )
            dom_set, a_set = isl.align_two(dom_set, a_set)
            dom_set = dom_set.intersect_params(a_set)
        dim_names = [
            dom_set.get_dim_name(isl.dim_type.set, i)
            for i in range(dom_set.dim(isl.dim_type.set))
        ]
        if vec_iname not in dim_names:
            return None
        v_idx = dim_names.index(vec_iname)
        param_names = [
            dom_set.get_dim_name(isl.dim_type.param, i)
            for i in range(dom_set.dim(isl.dim_type.param))
        ]
        projected = dom_set.project_out(isl.dim_type.set, v_idx, 1)
        rebuilt = projected.insert_dims(isl.dim_type.set, v_idx, 1)
        rebuilt = rebuilt.set_dim_name(isl.dim_type.set, v_idx, vec_iname)
        p_str = ", ".join(param_names)
        d_str = ", ".join(dim_names)
        box = isl.Set(
            f"[{p_str}] -> {{ [{d_str}] : 0 <= {vec_iname} < {width} }}"
        )
        if not dom_set.is_equal(rebuilt.intersect(box)):
            return None
    return width


def _default_outer_strides(shape: tuple[Any, ...]) -> list[Any]:
    """Compute C-order element strides for axes ``0 .. len(shape) - 2``."""
    from loopy.kernel.array import FixedStrideArrayDimTag

    strides: list[Any] = []
    for axis in range(len(shape) - 1):
        stride: Any = 1
        for dim in shape[axis + 1 :]:
            stride = dim if stride == 1 else stride * dim
        strides.append(FixedStrideArrayDimTag(stride))
    return strides


def lower_opencl_vector_axes(t_unit: Any) -> Any:
    """Promote aligned unit-stride OpenCL arrays for ``VectorizeTag`` loops.

    Loopy's OpenCL C emitter only generates native vector types (``float4``,
    ``double2``, etc.) and vector loads/stores when the vectorized array's
    innermost dimension carries :class:`loopy.kernel.array.VectorArrayDimTag`.
    When an OpenCL kernel has a ``VectorizeTag`` loop ``v`` with provably full
    extent ``W in (2, 4, 8, 16)`` (verified via ISL), this pass promotes every
    vectorizable array whose innermost extent and all subscripts are provably
    ``W``-aligned along ``v`` to ``(..., N // W, W)`` with ``VectorArrayDimTag``
    (or ``(W,)`` for a size-``W`` private/local temporary), emitting real
    ``float4`` / ``double2`` OpenCL vector loads, stores, and arithmetic.
    """
    from loopy.kernel.array import FixedStrideArrayDimTag, VectorArrayDimTag
    from loopy.kernel.data import VectorizeTag
    from loopy.symbolic import IdentityMapper, WalkMapper

    from loopty.isl_reading import declining

    if not hasattr(t_unit, "default_entrypoint"):
        return t_unit
    entry = t_unit.default_entrypoint
    if not isinstance(entry.target, lp.OpenCLTarget):
        return t_unit

    vec_inames = [
        name
        for name, iname in entry.inames.items()
        if any(isinstance(tag, VectorizeTag) for tag in iname.tags)
    ]
    if not vec_inames:
        return t_unit

    with declining():
        vec_widths: dict[str, int] = {}
        for vname in vec_inames:
            w = _vec_iname_full_width(entry, vname)
            if w is not None:
                vec_widths[vname] = w
        if not vec_widths:
            return t_unit

        # Collect all array subscripts across all instructions (incl. reductions).
        subscripts_by_arr: dict[str, list[tuple[Any, ...]]] = {}

        class _SubCollector(WalkMapper):
            def map_subscript(self, expr: Any) -> None:
                if isinstance(expr.aggregate, prim.Variable):
                    subscripts_by_arr.setdefault(expr.aggregate.name, []).append(
                        expr.index_tuple
                    )
                super().map_subscript(expr)

        collector = _SubCollector()
        for insn in entry.instructions:
            if hasattr(insn, "assignee"):
                collector(insn.assignee)
            if hasattr(insn, "expression"):
                collector(insn.expression)

        # Determine which arrays can be safely promoted for each vec_iname.
        # Maps arr_name -> (vec_iname, width, single_vec_temp)
        promotions: dict[str, tuple[str, int, bool]] = {}

        def _check_array(arr: Any, *, is_temp: bool) -> None:
            if arr.name in promotions:
                return
            if arr.shape is None or not isinstance(arr.shape, tuple) or not arr.shape:
                return
            try:
                np_dt = np.dtype(arr.dtype.numpy_dtype)
            except Exception:
                return
            if np_dt not in _OPENCL_VEC_DTYPES:
                return
            dim_tags = getattr(arr, "dim_tags", None)
            if dim_tags is not None:
                if any(isinstance(t, VectorArrayDimTag) for t in dim_tags):
                    return
                last_tag = dim_tags[-1]
                if not (
                    isinstance(last_tag, FixedStrideArrayDimTag)
                    and last_tag.stride == 1
                ):
                    return
            subs = subscripts_by_arr.get(arr.name)
            if not subs:
                return
            for vname, width in vec_widths.items():
                if not any(vname in _names_in(idx[-1]) for idx in subs):
                    continue
                new_outer = _exact_div_expr(arr.shape[-1], width, entry.assumptions)
                if new_outer is None:
                    continue
                ok = True
                for idx in subs:
                    if len(idx) != len(arr.shape):
                        ok = False
                        break
                    if any(vname in _names_in(ax) for ax in idx[:-1]):
                        ok = False
                        break
                    q = _split_vec_subscript(
                        idx[-1], vname, width, entry.assumptions
                    )
                    if q is None:
                        ok = False
                        break
                if ok:
                    single_vec = is_temp and arr.shape == (width,)
                    promotions[arr.name] = (vname, width, single_vec)
                    return

        for arg in entry.args:
            if isinstance(arg, lp.ArrayArg):
                _check_array(arg, is_temp=False)
        for temp in entry.temporary_variables.values():
            _check_array(temp, is_temp=True)

        if not promotions:
            return t_unit

        def _promote_arr(arr: Any, width: int, single_vec: bool) -> Any:
            if single_vec:
                return arr.copy(shape=(width,), dim_tags=(VectorArrayDimTag(),))
            new_outer = _exact_div_expr(arr.shape[-1], width, entry.assumptions)
            new_shape = (*arr.shape[:-1], new_outer, width)
            old_tags = getattr(arr, "dim_tags", None)
            if old_tags is not None and len(old_tags) == len(arr.shape):
                outer_tags = list(old_tags[:-1])
            else:
                outer_tags = _default_outer_strides(arr.shape)
            new_tags = (
                *outer_tags,
                FixedStrideArrayDimTag(width),
                VectorArrayDimTag(),
            )
            return arr.copy(shape=new_shape, dim_tags=new_tags)

        new_args = [
            _promote_arr(arg, promotions[arg.name][1], promotions[arg.name][2])
            if arg.name in promotions
            else arg
            for arg in entry.args
        ]
        new_temps = {
            name: (
                _promote_arr(temp, promotions[name][1], promotions[name][2])
                if name in promotions
                else temp
            )
            for name, temp in entry.temporary_variables.items()
        }

        class _VecSubRewriter(IdentityMapper):
            def map_subscript(self, expr: Any) -> Any:
                agg = self.rec(expr.aggregate)
                if isinstance(agg, prim.Variable) and agg.name in promotions:
                    vname, width, single_vec = promotions[agg.name]
                    idx = tuple(self.rec(i) for i in expr.index_tuple)
                    if single_vec:
                        return prim.Subscript(agg, (prim.Variable(vname),))
                    q = _split_vec_subscript(
                        idx[-1], vname, width, entry.assumptions
                    )
                    assert q is not None
                    return prim.Subscript(
                        agg, (*idx[:-1], q, prim.Variable(vname))
                    )
                return prim.Subscript(agg, self.rec(expr.index))

        rewriter = _VecSubRewriter()
        new_insns = [
            insn.with_transformed_expressions(rewriter)
            for insn in entry.instructions
        ]
        silenced = list(entry.silenced_warnings)
        if "v1_scheduler_fallback" not in silenced:
            silenced.append("v1_scheduler_fallback")
        new_entry = entry.copy(
            args=new_args,
            temporary_variables=new_temps,
            instructions=new_insns,
            silenced_warnings=silenced,
        )
        return t_unit.with_kernel(new_entry)


def _register_term_lowering() -> None:
    """Tell lanky how loopty turns its ``Sum`` term into a loopy reduction.

    lanky owns the reduction term and knows nothing about loopy; the lowering is
    a plugin hook, and this is loopty filling it in. Registered at import so that
    anything holding only lanky's registry can lower a sum.
    """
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
