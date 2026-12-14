"""Explicit FP64 vectors for a checked, innermost CPU loop.

The adapter changes the host AST builder only. Loopty and Loopy still check
the scalar accesses, pass the original arguments and generate all boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

import cgen
import loopy as lp
import numpy as np
import pymbolic.primitives as p
from lanky.prelude import Real
from loopy.kernel.array import FixedStrideArrayDimTag
from loopy.library.reduction import SumReductionOperation
from loopy.symbolic import get_dependencies
from pymbolic import substitute
from pymbolic.mapper.dependency import DependencyMapper
from pymbolic.mapper.stringifier import PREC_NONE

from loopty import Schedule
from loopty.executor import emit_code
from loopty.lower import InProcessCTarget, _ExecutableCCode
from loopty.named import as_isl_set
from loopty.term import ArrType

__all__ = ["HostVectors", "vectorize"]


@dataclass(frozen=True)
class HostVectors:
    """A terminal implementation of a schedule. Transform before vectorizing."""

    schedule: Schedule
    width: int
    _implementation: Schedule
    masked: bool = False

    @property
    def source(self) -> str:
        """The C that will be compiled, including any scalar remainder."""
        return emit_code(self._implementation)

    def compiled(self):
        """Compile through the usual host argument and assumption checks."""
        return self._implementation.compiled()


def vectorize(
    schedule: Schedule, loop, width: int, *, masked: bool = False
) -> HostVectors:
    """Vectorize one pointwise assignment or one reassociable FP64 sum.

    By default keep scalar tails. With masked=True, use bounded partial
    vectors and allow a guarded pointwise write. A sum needs explicit
    realize(output, tree=True) on the schedule.
    Inputs must be invariant across lanes or stride one along their last
    axis. Compiler flags, including contraction, come from the schedule.
    """
    if type(width) is not int or width not in (2, 4, 8):
        raise ValueError("width must be 2, 4 or 8 doubles")
    if type(masked) is not bool:
        raise ValueError("masked must be a boolean")
    if schedule.target != "c":
        raise ValueError("explicit host vectors require the C target")
    axis = schedule._loop(loop, "vectorize")
    # This target replaces exactly one bare scalar assignment. Decline any
    # earlier edits that could add control flow, change storage, or insert
    # other instructions. The final AST check below is independent of this.
    allowed = {"with_host_isa", "assume", "parallel", "interchange", "realize"}
    if any(name not in allowed for name, _, _ in schedule._steps):
        raise ValueError("vectorize before any other splits, storage edits or tags")
    entry = schedule.kernel.default_entrypoint
    domain = entry.get_inames_domain(entry.all_inames())
    if (
        len(entry.instructions) != 1
        or not isinstance(entry.instructions[0], lp.Assignment)
        or (
            entry.instructions[0].within_inames
            | entry.instructions[0].reduction_inames()
        )
        != entry.all_inames()
        or entry.instructions[0].atomicity
        or entry.temporary_variables
        or not as_isl_set(domain).is_box()
        or any(
            (a.dtype if isinstance(a, ArrType) else a) not in (Real, Real.reassoc)
            or entry.arg_dict[name].dtype.numpy_dtype != np.float64
            for name, a in schedule.term.params
        )
    ):
        raise ValueError("expected one Real assignment over a box")
    if any(name.startswith("ltv_") for name in entry.all_variable_names()):
        raise ValueError("rename variables starting with the reserved prefix ltv_")
    insn = entry.instructions[0]
    reduction = bool(insn.reduction_inames())
    expression = insn.expression
    if insn.predicates:
        if reduction:
            raise ValueError("a vector sum requires an unguarded update")
        if not masked:
            raise ValueError("expected an unguarded assignment or masked=True")
    if reduction:
        if (
            not isinstance(expression, lp.Reduction)
            or type(expression.operation) is not SumReductionOperation
            or expression.inames != (axis,)
            or insn.reduction_inames() != {axis}
        ):
            raise ValueError("choose the only reduction axis of a single sum")
        if not set(insn.assignee_var_names()) <= schedule.reassociated:
            raise ValueError("vector sums require realize(output, tree=True)")
        expression = expression.expr
    else:
        if not schedule.order or schedule.order[-1] != axis:
            raise ValueError("choose the innermost loop")
        if not _contiguous(entry, axis, insn.assignee):
            raise ValueError("output must advance along its last axis")

    for dep in DependencyMapper(include_calls="descend_args")(expression):
        if isinstance(dep, p.Subscript):
            _contiguous(entry, axis, dep)

    # The reduction target forms lane sums in the original sequential
    # loop. Only a pointwise loop has independent stores to tag SIMD.
    grouped = schedule if reduction else schedule.split(loop, width).simd(loop.inner)
    grouped.require_buildable()
    lane = axis if reduction else grouped._loop(loop.inner, "vectorize")
    unit = grouped.kernel
    target = _VectorTarget(lane, width, masked, reduction)
    # Leave the recipe and its source proofs untouched. Install a distinct
    # code-generation target on a private clone used only for this final build.
    impl = grouped._clone()
    impl._code = unit.with_kernel(unit.default_entrypoint.copy(target=target)).copy(
        target=target
    )
    result = HostVectors(grouped, width, impl, masked)
    # Fail at selection, even for a backend that elides the requested loop.
    if "ltv_result" not in result.source:
        raise ValueError("no explicit vector loop emitted for this schedule")
    return result


def _contiguous(entry, axis, expr):
    if not isinstance(expr, p.Subscript):
        raise ValueError("expected array elements")
    if axis not in get_dependencies(expr):
        return False
    indices = expr.index_tuple
    arg = entry.arg_dict[expr.aggregate.name]
    last = arg.dim_tags[-1]
    if (
        indices[-1] != p.Variable(axis)
        or any(axis in get_dependencies(i) for i in indices[:-1])
        or not isinstance(last, FixedStrideArrayDimTag)
        or last.stride != 1
    ):
        raise ValueError("expected a stride-one access along the last axis")
    return True


class _VectorTarget(InProcessCTarget):
    hash_fields = (
        *InProcessCTarget.hash_fields,
        "lane",
        "width",
        "masked",
        "reduction",
    )
    comparison_fields = (
        *InProcessCTarget.comparison_fields,
        "lane",
        "width",
        "masked",
        "reduction",
    )

    def __init__(self, lane, width, masked, reduction):
        super().__init__()
        self.lane, self.width = lane, width
        self.masked, self.reduction = masked, reduction

    def get_device_ast_builder(self):
        return _VectorBuilder(self)


class _VectorBuilder(_ExecutableCCode):
    """Use Loopy's bounds and verify the final lane body before replacing it."""

    def emit_sequential_loop(
        self, codegen_state, iname, iname_dtype, lbound, ubound, inner, hints
    ):
        scalar = super().emit_sequential_loop(
            codegen_state, iname, iname_dtype, lbound, ubound, inner, hints
        )
        if iname != self.target.lane:
            return scalar
        mapper = codegen_state.expression_to_code_mapper
        lo = mapper(lbound, PREC_NONE, "i")
        hi = mapper(ubound, PREC_NONE, "i")
        width = self.target.width
        masked = self.target.masked
        if type(inner) is cgen.If and masked and not self.target.reduction:
            if type(inner.then_) is not cgen.Assign or inner.else_ is not None:
                raise ValueError("expected one guarded store")
            return _guarded(codegen_state, iname, width, lo, hi, inner)
        if type(inner) is not cgen.Assign:
            raise ValueError("expected a single assignment in the lane loop")
        if self.target.reduction:
            return _reduce(codegen_state, iname, width, lo, hi, inner, masked)
        (insn,) = codegen_state.kernel.instructions
        valid = f"({lo}) == 0 && ({hi}) == {width - 1}"
        if masked:
            valid = f"({lo}) == 0 && ({hi}) >= 0 && ({hi}) < {width}"
        code = [_typedef(width)]
        if masked:
            code.append(f"int ltv_count = 1 + ({hi});")
        code.extend(
            _body(
                codegen_state, iname, width, insn.expression, masked, mode="pointwise"
            )
        )
        out = mapper(substitute(insn.assignee, {iname: 0}), PREC_NONE, "d")
        code.append(f"__builtin_memcpy(&{out}, &ltv_result, {_bytes(masked)});")
        return cgen.If(valid, _block(code), cgen.Block([scalar]))


def _block(code):
    return cgen.Block([cgen.Line(line) for line in code])


def _typedef(width):
    return f"typedef double ltv_vec __attribute__((vector_size({8 * width})));"


def _bytes(masked):
    return "ltv_count * sizeof(double)" if masked else "sizeof(ltv_vec)"


def _guarded(state, lane, width, lo, hi, inner):
    """Compact active positions, evaluate a vector, scatter active stores."""
    (insn,) = state.kernel.instructions
    # Preserve Loopy's predicate and subscripts. Never speculate an inactive
    # load. If no lane qualifies, skip even the loop-invariant operations.
    code = [
        _typedef(width),
        f"int ltv_pos[{width}], ltv_count = 0;",
        f"for (int64_t {lane} = {lo}; {lane} <= ({hi}); ++{lane})",
        f"  if ({inner.condition}) ltv_pos[ltv_count++] = {lane};",
        "if (ltv_count) {",
    ]
    body = _body(state, lane, width, insn.expression, True, mode="guarded")
    code.extend("  " + line for line in body)
    code.extend(
        (
            "  for (int ltv_j = 0; ltv_j < ltv_count; ++ltv_j) {",
            f"    int64_t {lane} = ltv_pos[ltv_j];",
            f"    {inner.then_.lvalue} = ltv_result[ltv_j];",
            "  }",
            "}",
        )
    )
    return _block(code)


def _reduce(state, lane, width, lo, hi, inner, masked):
    """Retain Loopy's init and final store. Replace its sole accumulator update."""
    updates = [insn for insn in state.kernel.instructions if lane in insn.within_inames]
    if len(updates) != 1:
        raise ValueError("expected a single reduction update")
    update = updates[0]
    expr = update.expression
    if (
        not isinstance(update.assignee, p.Variable)
        or not isinstance(expr, p.Sum)
        or len(expr.children) != 2
        or expr.children[0] != update.assignee
        or str(inner.lvalue) != update.assignee.name
    ):
        raise ValueError("expected one scalar sum accumulator update")
    acc = update.assignee.name
    # Loopy's inclusive bounds refer to actual array indices. Widen these
    # before comparing the remaining length against the vector width.
    minimum = 1 if masked else width
    code = [
        _typedef(width),
        "ltv_vec ltv_sum = {0};",
        f"int64_t {lane} = {lo}, ltv_stop = {hi};",
        f"for (; ltv_stop - {lane} + 1 >= {minimum}; {lane} += {width}) {{",
    ]
    if masked:
        code.append(
            f"  int ltv_count = ltv_stop - {lane} + 1 < {width} ? "
            f"ltv_stop - {lane} + 1 : {width};"
        )
    body = _body(state, lane, width, expr.children[1], masked, mode="reduction")
    code.extend("  " + line for line in body)
    if masked:
        code.append(f"  for (int ltv_j = ltv_count; ltv_j < {width}; ++ltv_j)")
        code.append("    ltv_result[ltv_j] = 0.0;")
    code.extend(
        (
            "  ltv_sum += ltv_result;",
            "}",
            f"for (int ltv_j = 0; ltv_j < {width}; ++ltv_j)",
            f"  {acc} += ltv_sum[ltv_j];",
        )
    )
    if not masked:
        code.append(f"for (; {lane} <= ltv_stop; ++{lane})")
        code.append(f"  {inner}")
    return _block(code)


def _body(state, lane, width, expression, masked, *, mode):
    """Generate typed arithmetic over unaligned vector inputs and broadcasts."""
    mapper = state.expression_to_code_mapper
    code = []
    seen = {}

    def element(expr):
        if mode == "pointwise":
            expr = substitute(expr, {lane: 0})
        return mapper(expr, PREC_NONE, "d")

    def emit(expr):
        if isinstance(expr, p.Variable):
            arg = state.kernel.arg_dict.get(expr.name)
            if isinstance(arg, lp.ValueArg) and arg.dtype.numpy_dtype == np.float64:
                return str(mapper(expr, PREC_NONE, "d"))
        if isinstance(expr, p.Subscript):
            if expr not in seen:
                name = f"ltv_x{len(seen)}"
                seen[expr] = name
                if mode == "guarded" and lane in get_dependencies(expr):
                    code.extend(
                        (
                            f"ltv_vec {name};",
                            f"for (int ltv_j = 0; ltv_j < {width}; ++ltv_j) {{",
                            f"  int64_t {lane} = ltv_pos["
                            "ltv_j < ltv_count ? ltv_j : 0];",
                            f"  {name}[ltv_j] = {element(expr)};",
                            "}",
                        )
                    )
                elif lane in get_dependencies(expr):
                    code.append(f"ltv_vec {name} = {{0}};")
                    code.append(
                        f"__builtin_memcpy(&{name}, &{element(expr)}, "
                        f"{_bytes(masked)});"
                    )
                    if masked:
                        # Replicate the first active input tuple. Filling
                        # with zero could create a spurious log(0) or 1/0.
                        code.append(
                            f"for (int ltv_j = ltv_count; ltv_j < {width}; ++ltv_j)"
                        )
                        code.append(f"  {name}[ltv_j] = {name}[0];")
                else:
                    code.append(f"double {name} = {element(expr)};")
            return seen[expr]
        if isinstance(expr, p.Sum | p.Product):
            op = " + " if isinstance(expr, p.Sum) else " * "
            return "(" + op.join(map(emit, expr.children)) + ")"
        if isinstance(expr, p.Quotient):
            return f"({emit(expr.numerator)} / {emit(expr.denominator)})"
        if isinstance(expr, p.Call) and len(expr.parameters) == 1:
            fn = expr.function.name
            if fn in {"sqrt", "abs", "sin", "cos", "exp", "log", "sinh", "cosh"}:
                fn = "fabs" if fn == "abs" else fn
                arg = emit(expr.parameters[0])
                if lane not in get_dependencies(expr):
                    return f"__builtin_{fn}({arg})"
                # Use scalar libm semantics on each lane. The compiler may
                # combine these, e.g. into a packed square root instruction.
                name = f"ltv_math{len(code)}"
                code.append(f"ltv_vec {name} = {arg};")
                code.append(f"for (int ltv_j = 0; ltv_j < {width}; ++ltv_j)")
                code.append(f"  {name}[ltv_j] = __builtin_{fn}({name}[ltv_j]);")
                return name
        if type(expr) in (int, float, np.int32, np.int64, np.float64):
            if np.isfinite(expr) and float(expr) == expr:
                return float(expr).hex()
        raise ValueError(f"unsupported host vector expression {expr!s}")

    value = emit(expression)
    if lane not in get_dependencies(expression):
        value = "{" + ", ".join([value] * width) + "}"
    code.append(f"ltv_vec ltv_result = {value};")
    return code
