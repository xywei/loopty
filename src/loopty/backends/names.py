"""Names a generated program can declare, on each target.

A kernel's author names arrays, sizes, loops and scratch arrays in Python, where
``register``, ``M_PI`` and ``uniform`` are ordinary names. The last step before
loopy writes the code gives a name of its own (``v_register``) to every one that
means something else there: a keyword, a type, a macro, a function the kernel
calls, or a name loopy writes itself. Every other name stays as it is written.

:class:`SafeNames` does so for every target of loopty's, at the end of loopy's
preprocessing, so the names that loopy and the schedule made are covered too. A
call of the compiled code goes through :func:`executor`, which takes the
arguments under the names the kernel declares.

The tables below name the document they come from:

* C: ISO/IEC 9899, working draft N3220 (C23), 6.4.1 for the keywords, 7.1.3
  for the identifiers reserved by their spelling, annex B for the headers. The
  constants ``M_PI`` and so on are POSIX's (IEEE Std 1003.1, ``<math.h>``), and
  ``linux`` and ``unix`` are predefined by GCC and clang in their GNU modes (The
  C Preprocessor, 3.7.3, System-specific Predefined Macros).
* OpenCL C: The OpenCL C Specification 3.0 (unified), 6.3 for the types and,
  in 6.3.9, the keywords, 6.15 for the built-in functions and their macros.
* CUDA: CUDA Programming Guide, C/C++ Language Extensions, 5.4.2 for the
  built-in types and variables and 5.4.5 for the atomic functions; C++:
  ISO/IEC 14882, [lex.key] and [lex.digraph], as listed at
  https://en.cppreference.com/w/cpp/keyword.
* WebAssembly: C, and what clang's ``wasm_simd128.h`` declares.
* loopy 2025.2: the names its targets write into device and host code
  (``loopy/target``).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable, Mapping
from typing import Any

import pymbolic.primitives as prim
from loopy.kernel.instruction import CInstruction
from loopy.symbolic import IdentityMapper, TaggedVariable, WalkMapper

from loopty.ir.expr import EXPR_NODE_TYPES
from loopty.ir.library import called_symbols
from loopty.ir.names import rename
from loopty.verify.named import as_isl, domains_of, to_named_set, with_domains

__all__ = [
    "SafeNames",
    "clashes",
    "executor",
    "is_reserved",
    "language_of",
    "meaning",
    "renamed",
    "safe_arguments",
    "unless_declared",
]

# {{{ C

#: The keywords of C, and the macros ``complex.h`` and ``stdnoreturn.h`` give
#: the spelling of one.
C_KEYWORDS = frozenset(
    """
    alignas alignof auto bool break case char const constexpr continue default
    do double else enum extern false float for goto if inline int long nullptr
    register restrict return short signed sizeof static static_assert struct
    switch thread_local true typedef typeof typeof_unqual union unsigned void
    volatile while
    complex imaginary noreturn
    """.split()
)

#: The identifiers C reserves by their spelling rather than by a list: every
#: name that starts with an underscore and a capital letter or with two
#: underscores (7.1.3). Compilers and headers use them.
RESERVED_PREFIX = re.compile(r"_[A-Z_]")

#: The functions of ``math.h`` and ``complex.h``, each also with an ``f`` and an
#: ``l`` at the end.
C_LIBRARY_FUNCTIONS = frozenset(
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
#: function of one of these names is expanded or refused.
C_LIBRARY_MACROS = frozenset(
    """
    fpclassify isfinite isinf isnan isnormal signbit isgreater isgreaterequal
    isless islessequal islessgreater isunordered NAN INFINITY HUGE_VAL
    HUGE_VALF HUGE_VALL FP_INFINITE FP_NAN FP_NORMAL FP_SUBNORMAL FP_ZERO
    FP_FAST_FMA FP_FAST_FMAF FP_FAST_FMAL FP_ILOGB0 FP_ILOGBNAN MATH_ERRNO
    MATH_ERREXCEPT math_errhandling float_t double_t I CMPLX CMPLXF CMPLXL
    intmax_t uintmax_t intptr_t uintptr_t
""".split()
)

STDINT_TYPE = re.compile(
    r"u?int(_least|_fast)?(8|16|32|64)_t$"
    r"|U?INT\w*_(MIN|MAX|C)$|(SIZE|PTRDIFF|SIG_ATOMIC|WCHAR|WINT)_(MIN|MAX)$"
)

#: The macros and types of the C headers that a name alone means, with the
#: header. The other macros of :data:`C_LIBRARY_MACROS` take arguments, and are
#: expanded only in front of a parenthesis, where no variable stands.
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
    **{name: "stddef.h" for name in "size_t ptrdiff_t wchar_t NULL".split()},
}

#: The constants of POSIX's ``math.h``, which OpenCL C has too, with ``_F`` and
#: ``_H`` for the other precisions.
_MATH_CONSTANTS = (
    r"M_(E|LOG2E|LOG10E|LN2|LN10|PI|PI_2|PI_4|1_PI|2_PI|2_SQRTPI|SQRT2|SQRT1_2)"
    r"(_F|_H)?$"
)
_MATH_CONSTANT = re.compile(_MATH_CONSTANTS)

#: Macros GCC and clang predefine as ``1`` in their GNU modes.
_SYSTEM_MACROS = frozenset({"linux", "unix", "i386"})

# }}}

# {{{ OpenCL C

_VECTOR_LENGTHS = ("", *"2 3 4 8 16".split())

#: The keywords of OpenCL C besides C's: the qualifiers and the data types.
OPENCL_KEYWORDS = frozenset(
    """
    kernel global local constant private generic read_only write_only read_write
    uniform pipe half quad uchar ushort uint ulong
    image1d_t image1d_array_t image1d_buffer_t image2d_t image2d_array_t
    image2d_depth_t image2d_array_depth_t image2d_msaa_t image2d_array_msaa_t
    image2d_msaa_depth_t image2d_array_msaa_depth_t image3d_t
    """.split()
) | frozenset(
    f"{scalar}{length}"
    for scalar in "bool char uchar short ushort int uint long ulong half float "
    "double quad".split()
    for length in _VECTOR_LENGTHS[1:]
) | frozenset(
    f"{scalar}{rows}x{columns}"
    for scalar in ("float", "double")
    for rows in _VECTOR_LENGTHS[1:]
    for columns in _VECTOR_LENGTHS[1:]
)

#: What OpenCL C predefines as a macro: ``NULL``, its limits, its constants,
#: its flags, and one per extension.
OPENCL_MACROS = re.compile(
    r"(NULL|MAXFLOAT|CHAR_BIT|[US]?CHAR_MAX|U?(SHRT|INT|LONG)_MAX"
    r"|(S?CHAR|SHRT|INT|LONG)_MIN|FP_FAST_FMA_HALF|ATOMIC_FLAG_INIT"
    r"|MAX_WORK_DIM|IMG_(RO|WO|RW)_AQ)$"
    r"|(FLT|DBL|HALF)_(DIG|MANT_DIG|MAX_10_EXP|MAX_EXP|MIN_10_EXP|MIN_EXP"
    r"|RADIX|MAX|MIN|EPSILON)$"
    rf"|{_MATH_CONSTANTS}"
    r"|CLK_\w+$|CL_VERSION_\d+_\d+$|CL_(COMPLETE|RUNNING|SUBMITTED|QUEUED)$"
    r"|cl_(khr|ext|intel|amd|nv|arm|img|qcom|apple|APPLE|clang|pocl)_\w+$|POCL_\w+$"
)

#: The types OpenCL C declares, and the constants of its enumerations.
OPENCL_TYPES = re.compile(
    r"(size_t|ptrdiff_t|intptr_t|uintptr_t|event_t|sampler_t|queue_t"
    r"|clk_event_t|reserve_id_t|ndrange_t|kernel_enqueue_flags_t"
    r"|clk_profiling_info|cl_mem_fence_flags)$"
    r"|memory_(order|scope)(_\w+)?$"
)

#: OpenCL C's built-in functions, less the families of
#: :data:`OPENCL_FAMILIES` and those it shares with :data:`C_LIBRARY_FUNCTIONS`.
OPENCL_FUNCTIONS = frozenset(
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

#: The families of OpenCL C built-ins named by a pattern: conversions
#: (``convert_int4_sat``), vector loads and stores, atomics, work-group and
#: sub-group functions, images, and the ``half_`` and ``native_`` math.
OPENCL_FAMILIES = re.compile(
    r"(convert|as)_(u?(char|short|int|long)|half|float|double)\d*(_sat)?"
    r"(_rt[ezpn])?$"
    r"|v(load|store)a?(_half)?\d*(_rt[ezpn])?$"
    r"|(atomic|atom)_\w+$|(work_group|sub_group)_\w+$"
    r"|(read|write)_image\w*$|get_image_\w+$"
    r"|(half|native)_(cos|divide|exp|exp2|exp10|log|log2|log10|powr|recip|rsqrt"
    r"|sin|sqrt|tan)$"
)

#: The functions loopy's OpenCL code calls without the kernel asking: on a loop
#: it runs in parallel, to synchronize, and for complex numbers
#: (``pyopencl-complex.h``).
_OPENCL_IMPLICIT = frozenset(
    name for name in OPENCL_FUNCTIONS if name.startswith("get_") and "_id" in name
) | frozenset("get_local_size get_global_size get_num_groups barrier mem_fence".split())
_OPENCL_COMPLEX = re.compile(r"c(float|double)_\w+$")

#: Names no kernel may take: OpenCL C refuses a kernel called ``main``
#: (6.11.1), and a C program has a function of that name.
KERNEL_NAMES_TAKEN = frozenset({"main"})

# }}}

# {{{ CUDA

#: C++'s keywords and alternative tokens, less those that C has too.
CPP_KEYWORDS = frozenset(
    """
    and and_eq asm bitand bitor catch char8_t char16_t char32_t class compl
    concept consteval constinit const_cast contract_assert co_await co_return
    co_yield decltype delete dynamic_cast explicit export friend mutable
    namespace new noexcept not not_eq operator or or_eq private protected public
    reinterpret_cast requires static_cast template this throw try typeid
    typename using virtual wchar_t xor xor_eq
    """.split()
)

#: The built-in types and variables of CUDA (5.4.2).
CUDA_NAMES = frozenset(
    "gridDim blockDim blockIdx threadIdx warpSize dim3 cudaStream_t".split()
) | frozenset(
    f"{scalar}{length}"
    for scalar in "char uchar short ushort int uint long ulong longlong "
    "ulonglong float double".split()
    for length in range(1, 5)
)

#: The functions of CUDA that loopy's code calls, by pattern: atomics (5.4.5)
#: and the constructors of the vector types (5.4.2.3).
_CUDA_FAMILIES = re.compile(r"atomic[A-Z]\w*$|make_[a-z]+[1-4]$")

# }}}

# {{{ WebAssembly, loopy and loopty

#: What ``wasm_simd128.h`` declares: ``v128_t`` and functions ``wasm_...``.
_WASM_NAMES = re.compile(r"v128_t$|wasm_\w+$")

#: The functions, macros and variables loopy and loopty define in the code they
#: generate: the arithmetic of a preamble, and the two values of loopy's
#: compare-and-exchange loop.
HELPER_FUNCTION = re.compile(
    r"loopt?y_(floor_div(_pos_b)?|mod(_pos_b)?|pow|lshift|rshift"
    r"|popcount(32|64)?|clz(32|64)?|from_bf16|from_fp16|isfinite|rint|exp1)"
    r"(_(u?int|float|complex)\d+)+$"
    r"|loopty_(cuda_|ocl_)?subgroup_(lane_id|ballot|size)$"
    r"|_loopty_sg_(ballot|mask_\d+)$"
    r"|loopty_(table|wasm)_\w+$|loopty_fp16_bits$|LOOPTY_\w+$|lpy_(min|max)(_\w+)?$"
    r"|loopy_(old|new)_val$"
)

#: What the Python function that loopy writes to launch a kernel uses: its own
#: arguments (``loopy/target/pyopencl_execution.py``) and Python's built-ins.
_HOST_NAMES = frozenset(
    """
    queue allocator wait_for out_host entrypoint
    isinstance hasattr len tuple range type int abs min max divmod
    TypeError RuntimeError ValueError
    """.split()
)
_HOST_LOCAL = re.compile(r"_lpy_")

# }}}

#: Words no target of loopty's takes for a loop or a variable a schedule makes.
RESERVED_WORDS = C_KEYWORDS | OPENCL_KEYWORDS


def is_reserved(name: str) -> bool:
    """Whether generated C or OpenCL C code cannot declare ``name``."""
    return name in RESERVED_WORDS or RESERVED_PREFIX.match(name) is not None


def language_of(target: Any) -> str:
    """``c``, ``opencl``, ``cuda`` or ``wasm``: what a loopy target's code is in."""
    return getattr(target, "language", "c")


@functools.lru_cache(maxsize=4096)
def meaning(name: str, language: str) -> str | None:
    """What code in ``language`` means by ``name`` wherever it stands, if anything.

    A function is not among them: a variable of its name hides it, which matters
    only where the kernel calls it; see :func:`clashes`.
    """
    if name in C_KEYWORDS:
        return "a keyword of C"
    if RESERVED_PREFIX.match(name):
        return "a spelling C reserves"
    if HELPER_FUNCTION.match(name):
        return "a name loopy or loopty defines in the generated code"
    header = _OBJECT_MACROS.get(name)
    if header is not None:
        return f"a macro or type of {header}"
    if STDINT_TYPE.match(name):
        return "a type or macro of stdint.h"
    if _MATH_CONSTANT.match(name):
        return "a macro of math.h"
    if name in _SYSTEM_MACROS:
        return "a macro the compiler predefines"
    if language == "opencl":
        if name in OPENCL_KEYWORDS:
            return "a keyword of OpenCL C"
        if OPENCL_MACROS.match(name):
            return "a macro of OpenCL C"
        if OPENCL_TYPES.match(name):
            return "a type of OpenCL C"
        if (
            name in _OPENCL_IMPLICIT
            or OPENCL_FAMILIES.match(name)
            or _OPENCL_COMPLEX.match(name)
        ):
            return "a function of OpenCL C"
    elif language == "cuda":
        if name in CPP_KEYWORDS:
            return "a keyword of C++"
        if name in CUDA_NAMES:
            return "a type or variable of CUDA"
        if _CUDA_FAMILIES.match(name):
            return "a function of CUDA"
    elif language == "wasm" and _WASM_NAMES.match(name):
        return "a name of wasm_simd128.h"
    if language in ("opencl", "cuda") and not name.isascii():
        return "a name with letters outside ASCII"
    return None


class _Called(WalkMapper):
    """The functions an expression calls, in the forms a target may write them."""

    def __init__(self) -> None:
        super().__init__()
        self.names: set[str] = set()

    def add(self, function: Any) -> None:
        name = getattr(function, "name", function)
        if not isinstance(name, str):
            return
        self.names |= called_symbols(name)
        # abs is written fabs or cabs, and max is written fmax
        for base in (name, f"c{name}", f"f{name}"):
            self.names |= {base, f"{base}f", f"{base}l"}

    def map_call(self, expr: Any) -> None:
        self.add(expr.function)
        self.rec(expr.parameters)

    def map_call_with_kwargs(self, expr: Any) -> None:
        self.add(expr.function)
        self.rec((expr.parameters, tuple(expr.kw_parameters.values())))

    def map_power(self, expr: Any) -> None:
        self.add("pow")
        self.rec((expr.base, expr.exponent))

    def map_reduction(self, expr: Any) -> None:
        self.add(str(expr.operation))
        self.rec(expr.expr)


def _called(kernel: Any) -> frozenset[str]:
    """The functions the code of ``kernel`` may call by name."""
    found = _Called()
    for insn in kernel.instructions:
        insn.with_transformed_expressions(lambda expr: (found(expr), expr)[1])
    return frozenset(found.names)


def _declared(kernel: Any) -> list[str]:
    """Every name the code of ``kernel`` declares, or may."""
    blocks = (
        getattr(temp, "base_storage", None)
        for temp in kernel.temporary_variables.values()
    )
    names = (
        *(arg.name for arg in kernel.args),
        *kernel.temporary_variables,
        *kernel.inames,
        *(block for block in blocks if block is not None),
    )
    return list(dict.fromkeys(names))


def clashes(kernel: Any, language: str) -> dict[str, str]:
    """The names of ``kernel`` its code cannot declare, and a new one for each.

    Empty for nearly every kernel. ``kernel`` is a loopy kernel, not a unit.
    """
    declared = _declared(kernel)
    functions = _called(kernel)
    wanted = [
        name
        for name in declared
        if name in functions or meaning(name, language) is not None
    ]
    return _fresh(wanted, {*declared, *functions, kernel.name})


def _fresh(names: Iterable[str], taken: set[str]) -> dict[str, str]:
    """``v_<name>`` for each of ``names``, in ASCII and apart from ``taken``."""
    made: dict[str, str] = {}
    for name in names:
        ascii_name = re.sub(
            r"[^0-9A-Za-z_]", lambda letter: f"u{ord(letter[0]):x}", name
        )
        base = new = f"v_{ascii_name.lstrip('_')}"
        count = 2
        while new in taken:
            new = f"{base}_{count}"
            count += 1
        taken.add(new)
        made[name] = new
    return made


class _Renaming(IdentityMapper):
    """An expression with its variables renamed, and its functions left alone."""

    def __init__(self, names: Mapping[str, str]) -> None:
        super().__init__()
        self.names = names

    def map_variable(self, expr: Any) -> Any:
        new = self.names.get(expr.name)
        return expr if new is None else prim.Variable(new)

    def map_tagged_variable(self, expr: Any) -> Any:
        new = self.names.get(expr.name)
        return expr if new is None else TaggedVariable(new, expr.tags)

    def map_call(self, expr: Any) -> Any:
        return type(expr)(expr.function, tuple(map(self.rec, expr.parameters)))

    def map_call_with_kwargs(self, expr: Any) -> Any:
        return type(expr)(
            expr.function,
            tuple(map(self.rec, expr.parameters)),
            type(expr.kw_parameters)(
                {key: self.rec(value) for key, value in expr.kw_parameters.items()}
            ),
        )


def renamed(kernel: Any, names: Mapping[str, str]) -> Any:
    """``kernel`` with its arguments, temporaries and loops renamed, all at once."""
    if not names:
        return kernel
    if kernel.linearization is not None:
        raise ValueError(f"{kernel.name} is scheduled; rename its names before")
    apply = _Renaming(names)

    def of(name: Any) -> Any:
        return names.get(name, name)

    def array(declared: Any) -> Any:
        changes: dict[str, Any] = {"name": of(declared.name)}
        offset = getattr(declared, "offset", None)
        if isinstance(offset, str):
            changes["offset"] = of(offset)
        elif isinstance(offset, EXPR_NODE_TYPES):
            changes["offset"] = apply(offset)
        if getattr(declared, "base_storage", None) is not None:
            changes["base_storage"] = of(declared.base_storage)
        if hasattr(declared, "map_exprs"):
            declared = declared.map_exprs(apply)
        return declared.copy(**changes)

    def instruction(insn: Any) -> Any:
        insn = insn.with_transformed_expressions(apply)
        changes: dict[str, Any] = {
            "within_inames": type(insn.within_inames)(map(of, insn.within_inames))
        }
        if isinstance(insn, CInstruction):
            # The text names an array where ``iname_exprs`` gives no expression.
            own = {name for name, _expr in insn.iname_exprs}
            changes["code"] = re.sub(
                r"\b[^\W\d]\w*\b",
                lambda word: word[0] if word[0] in own else of(word[0]),
                insn.code,
            )
            changes["read_variables"] = frozenset(map(of, insn.read_variables))
        atomicity = getattr(insn, "atomicity", ())
        if atomicity:
            changes["atomicity"] = tuple(
                type(each)(of(each.var_name)) for each in atomicity
            )
        return insn.copy(**changes)

    def isl_names(obj: Any) -> Any:
        return rename(as_isl(obj), names, what=f"{kernel.name}, renamed")

    said = "; ".join(f"{new} is {old}" for old, new in names.items())
    return with_domains(
        kernel,
        [isl_names(domain) for domain in domains_of(kernel)],
        assumptions=to_named_set(isl_names(kernel.assumptions)),
        instructions=[instruction(insn) for insn in kernel.instructions],
        args=[array(arg) for arg in kernel.args],
        temporary_variables={
            of(name): array(temp) for name, temp in kernel.temporary_variables.items()
        },
        inames={
            of(name): iname.copy(name=of(name)) for name, iname in kernel.inames.items()
        },
        loop_priority=frozenset(
            tuple(map(of, loops)) for loops in kernel.loop_priority
        ),
        iname_slab_increments=type(kernel.iname_slab_increments)(
            {of(name): slab for name, slab in kernel.iname_slab_increments.items()}
        ),
        substitutions={
            key: rule.copy(
                expression=_Renaming(
                    {a: b for a, b in names.items() if a not in rule.arguments}
                )(rule.expression)
            )
            for key, rule in kernel.substitutions.items()
        },
        preambles=(*kernel.preambles, ("00_loopty_names", f"// ({said})")),
    )


def unless_declared(mangler: Any) -> Any:
    """A loopy symbol mangler that leaves the names a kernel declares alone.

    loopy reads every OpenCL name that starts with ``M_`` as a constant such as
    ``M_PI``, before it looks at the kernel's own names. It infers types before
    :class:`SafeNames` renames anything, and typed ``M_offset``, the integer
    offset of an array ``M``, as a double.
    """

    def declined(kernel: Any, name: str) -> Any:
        if name in kernel.arg_dict or name in kernel.temporary_variables:
            return None
        return None if name in kernel.all_inames() else mangler(kernel, name)

    return declined


class SafeNames:
    """A target of loopty's, whose code declares only names that it can."""

    #: What the code is written in; see :func:`meaning`.
    language = "c"

    def preprocess(self, kernel: Any) -> Any:
        kernel = super().preprocess(kernel)
        return renamed(kernel, clashes(kernel, self.language))


def safe_arguments(kernel: Any, language: str, *, host: bool = False) -> dict[str, str]:
    """:func:`clashes`, for the arguments of ``kernel`` alone.

    With ``host``, the names that loopy's launching function uses count too.
    """
    names = clashes(kernel, language)
    args = [arg.name for arg in kernel.args]
    if host:
        taken = {*_declared(kernel), *names.values(), kernel.name}
        launching = [n for n in args if n in _HOST_NAMES or _HOST_LOCAL.match(n)]
        names |= _fresh((name for name in launching if name not in names), taken)
    return {name: names[name] for name in args if name in names}


class _Executor:
    """A loopy executor, called with the names the kernel was written with."""

    def __init__(self, inner: Any, names: Mapping[str, str]) -> None:
        self._inner = inner
        self._names = dict(names)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        given = {self._names.get(name, name): value for name, value in kwargs.items()}
        try:
            return self._inner(*args, **given)
        except Exception as error:
            said = ", ".join(f"{old} as {new}" for old, new in self._names.items())
            error.add_note(f"The generated code writes {said}.")
            raise


@functools.lru_cache(maxsize=256)
def _with_safe_arguments(unit: Any, names: tuple[tuple[str, str], ...]) -> Any:
    """``unit`` with arguments renamed, one object for each unit that asks."""
    return unit.with_kernel(renamed(unit.default_entrypoint, dict(names)))


def executor(unit: Any, *context: Any) -> Any:
    """``unit.executor(*context)``, for a kernel whose arguments have any names."""
    names = safe_arguments(
        unit.default_entrypoint, language_of(unit.target), host=True
    )
    if not names:
        return unit.executor(*context)
    safe = _with_safe_arguments(unit, tuple(names.items()))
    return _Executor(safe.executor(*context), names)
