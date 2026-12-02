"""Check dense one-dimensional source assignments against a retained Loopy input.

For an assignment to a translated index, equality of the two writes determines
the translation. Check its entire execution domain, its ordered arithmetic and
each read, then compare the reconstructed instance map with the one used by the
source lifetime obligations. This checker does not invoke the kernel lowerer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib.metadata import version
from typing import Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as p
from loopy.tools import LoopyKeyBuilder

from loopty.backend_evidence import InvalidStorageEvidence, _versions
from loopty.term import ArrType


class UnsupportedInput(ValueError):
    """The checker has no correspondence rule for this source fragment."""


def check_substituted_kernel(schedule: Any) -> None:
    """Bind a composed substitution's expanded instructions to the original source."""
    from types import SimpleNamespace

    from lanky.ledger import fact_id

    if schedule._kernel is None:
        raise UnsupportedInput("composed substitutions require an actual kernel")
    request = SimpleNamespace(
        kernel=lp.expand_subst(schedule._kernel),
        target=schedule.target,
        array=None,
        producers=(),
        removed=(),
    )
    reading = fact_id("trace-faithful", **schedule._definition)
    record = InputEvidence.capture(schedule, request, reading)
    record.verify(schedule.term, request, schedule)


def _input_versions() -> tuple[str, ...]:
    return (*_versions(), version("numpy"), version("lanky"), version("loopty"))


class _SourceKey(LoopyKeyBuilder):
    # Source statement domains can be unions, not just Loopy BasicSets.
    update_for_Set = LoopyKeyBuilder.update_for_BasicSet
    update_for__Names = LoopyKeyBuilder.update_for_frozenset


def _require(valid: bool, message: str) -> None:
    if not valid:
        raise InvalidStorageEvidence(message)


def _dense_float(sort: Any) -> Any:
    if getattr(sort, "name", None) == "Real" and sort.exactness == "approx":
        return np.dtype("float64")
    if isinstance(sort, type) and sort in (np.float32, np.float64):
        return np.dtype(sort)
    return None


def _source_fragment(source: Any, *, typed: bool = False) -> None:
    from loopty.flow import statement_accesses

    for scope in source.scopes:
        if not scope.hypotheses:
            continue
        touched = {
            name
            for sid in scope.statements
            for name, *_ in statement_accesses(source.stmt(sid), source)
        }
        # Composition records earlier zero fills even on a call that never
        # touches those temporaries. Check that call for *all* inputs, without
        # using the assumption about their contents.
        temporaries = dict(source.temporaries).keys()
        if not typed or any(
            not h.mentions or not h.mentions <= temporaries or h.mentions & touched
            for h in scope.hypotheses
        ):
            raise UnsupportedInput("input correspondence requires unconditioned calls")
    if (
        len(source.sizes) != 1
        or source.reflected
        or source.offsets
        or source.deferred_offsets
        or source.fibers
        or source.tables
        or source.calls
        or source.requirements
        or source.set_aside
    ):
        raise UnsupportedInput("requires a single dense size and straight assignments")
    (size,) = source.sizes
    for name, array in (*source.params, *source.temporaries):
        if not (
            isinstance(array, ArrType)
            and len(array.axes) == 1
            and isinstance(array.axes[0], p.Variable)
            and array.axes[0].name == size
            and not any(array.ragged)
            and array.domain is None
            and _dense_float(array.dtype) is not None
            and (typed or _dense_float(array.dtype) == np.dtype("float64"))
        ):
            raise UnsupportedInput(f"{name} is outside dense one-axis Real storage")
    for stmt in source.stmts:
        ordinary = stmt.kind == "assign" and not stmt.exactness
        update = typed and stmt.kind == "accumulate" and stmt.exactness == "approx"
        if (
            not (ordinary or update)
            or len(stmt.inames) != 1
            or stmt.unnarrowed
            or stmt.unrolled
        ):
            raise UnsupportedInput(f"{stmt.id} is outside scalar assignment coverage")


def composed_source(source: Any, arrays: tuple[str, ...]) -> Any:
    """Expand pointwise source reads at their logical consumers for a storage check."""
    _source_fragment(source, typed=True)
    if not 1 <= len(arrays) <= 2 or len(set(arrays)) != len(arrays):
        raise UnsupportedInput("requires one or two distinct pointwise producers")
    effective = source
    for array in arrays:
        effective = _expand_source_array(source, effective, array)
    return effective


def _expand_source_array(source: Any, effective: Any, array: str) -> Any:
    from loopy.symbolic import TypeCast
    from loopy.types import NumpyType
    from pymbolic.mapper import IdentityMapper

    from loopty.compose import rename_expr
    from loopty.schedule import _computed_in, _not_pointwise
    from loopty.trace import accesses_in

    writers = [
        stmt
        for stmt in effective.stmts
        if stmt.assignee.array == array and stmt.id != f"{array}.zeros"
    ]
    if len(writers) != 1 or _not_pointwise(writers[0], array, source):
        raise UnsupportedInput(f"{array} requires one pointwise producer")
    (producer,) = writers
    stored = _dense_float(source.array_types[array].dtype)
    computed = _computed_in(source, source.stmt(producer.id))
    if computed not in (np.dtype("float32"), np.dtype("float64")):
        raise UnsupportedInput(f"the stored conversion of {array} needs a rule")
    (axis,) = producer.inames

    class Reads(IdentityMapper):
        def map_subscript(self, expr):
            if isinstance(expr.aggregate, p.Variable) and expr.aggregate.name == array:
                index = _one_index(expr.index, UnsupportedInput)
                value = rename_expr(producer.expr, {}, {axis: index})
                if stored != computed:
                    value = TypeCast(NumpyType(stored), value)
                return value
            return super().map_subscript(expr)

        def map_type_cast(self, expr):
            return TypeCast(expr.type, self.rec(expr.child))

    expand = Reads()
    stmts = []
    for stmt in effective.stmts:
        elsewhere = (stmt.guard, *stmt.assignee.indices)
        if any(a.array == array for e in elsewhere for a in accesses_in(e)):
            raise UnsupportedInput(f"{stmt.id} uses {array} in a guard or write index")
        if any(a.array == array for a in accesses_in(stmt.expr)):
            stmt = replace(stmt, expr=expand(stmt.expr))
        stmts.append(stmt)
    return replace(effective, stmts=tuple(stmts))


@dataclass(frozen=True)
class InputEvidence:
    """A proposed source/Loopy binding. Only verify() decides correspondence."""

    # Source order supplies the statement coordinate of the uniform instance map.
    rows: tuple[tuple[str, str, tuple[str, ...]], ...]
    gone: frozenset[str]
    mapping: isl.Map
    assumptions: tuple[Any, ...]
    prerequisites: tuple[str, ...]
    caller_id: str
    versions: tuple[str, ...]
    substituted: tuple[str, ...] = ()
    key: str = ""
    limit: str | None = None
    schema: int = 1

    @staticmethod
    def _rows(schedule: Any) -> tuple:
        return tuple(
            (
                stmt.id,
                schedule._lowering.insn_ids[stmt.id],
                schedule._layout.coords[stmt.id],
            )
            for stmt in schedule.term.stmts
            if stmt.id in schedule._lowering.insn_ids
        )

    @classmethod
    def capture(cls, schedule: Any, request: Any, reading: str) -> InputEvidence:
        caller = schedule._fact_id("storage-call-contract", ())
        record = cls(
            cls._rows(schedule),
            schedule._gone,
            schedule._reindex,
            tuple(schedule._assumptions),
            (reading, caller, *(fact.id for fact in schedule._facts)),
            caller,
            _input_versions(),
            schedule._substituted,
        )
        try:
            if schedule._rewrites or any(
                kind not in {"fuse", "assume", "substitute"}
                for kind, _, _ in schedule._steps
            ):
                raise UnsupportedInput(
                    "input schedule uses a transformation beyond loop fusion "
                    "and pointwise substitution"
                )
            _source_fragment(schedule.term, typed=bool(record.substituted))
            if record.substituted:
                if request.kernel.default_entrypoint.substitutions:
                    raise UnsupportedInput("storage input retains substitution rules")
                composed_source(schedule.term, record.substituted)
            try:
                key = record.identity(schedule.term, request)
            except TypeError as exc:
                # Some terms carry Python objects without a persistent identity.
                # A normal contraction must still work on those terms.
                raise UnsupportedInput(f"source identity unavailable: {exc}") from exc
            return replace(record, key=key)
        except UnsupportedInput as exc:
            return replace(record, limit=str(exc))

    def identity(self, source: Any, request: Any) -> str:
        return _SourceKey()(
            (
                self.schema,
                self.versions,
                source,
                self.rows,
                self.gone,
                self.substituted,
                self.mapping,
                self.assumptions,
                self.prerequisites,
                request.kernel,
                request.target,
                request.array,
                request.producers,
                request.removed,
            )
        )

    def verify(self, source: Any, request: Any, origin: Any) -> None:
        from lanky.ledger import fact_id

        if self.schema != 1 or self.versions != _input_versions():
            raise UnsupportedInput(
                "storage-input checker schema or tool versions changed"
            )
        if self.limit is not None:
            raise UnsupportedInput(self.limit)
        _source_fragment(source, typed=bool(self.substituted))
        reading = fact_id("trace-faithful", **origin._definition)
        caller = origin._fact_id("storage-call-contract", ())
        _require(
            source is origin.term
            and request.target == origin.target
            and self.rows == self._rows(origin)
            and self.gone == origin._gone
            and self.substituted == origin._substituted
            and self.mapping.is_equal(origin._reindex)
            and self.assumptions == origin._assumptions
            and self.caller_id == caller
            and self.prerequisites
            == (reading, caller, *(fact.id for fact in origin._facts)),
            "input context or prerequisites differ from the originating schedule",
        )
        for name, _ in source.temporaries:
            if f"{name}.zeros" not in self.gone:
                continue
            defined = origin._unseen.get(name)
            _require(
                defined is not None and defined.id in self.prerequisites,
                "omitted initialization lacks its source definedness prerequisite",
            )
        _require(
            self.key == self.identity(source, request),
            "input evidence belongs to a different source, context or kernel",
        )
        effective = (
            composed_source(source, self.substituted) if self.substituted else source
        )
        _check(effective, request, self)


def _one_index(indices: Any, error: type[ValueError]) -> Any:
    if not isinstance(indices, tuple):
        return indices
    if len(indices) != 1:
        raise error("expected one dense array axis")
    return indices[0]


def _offset(expr: Any, axis: str, error: type[ValueError]) -> int:
    """Accept only x + integer constants; no modular or scaled index is a shift."""

    def parts(node: Any) -> tuple[int, int]:
        if isinstance(node, p.Variable) and node.name == axis:
            return 1, 0
        if type(node) is int and -(2**31) <= node < 2**31:
            return 0, node
        if isinstance(node, p.Sum):
            children = [parts(child) for child in node.children]
            return sum(x for x, _ in children), sum(k for _, k in children)
        raise error(f"index {expr} is outside translation of {axis}")

    count, delta = parts(expr)
    if count != 1:
        raise error(f"index {expr} does not translate the loop coordinate {axis}")
    return delta


def _integer(expr: Any, legal: isl.Set, error: type[ValueError]) -> isl.Aff:
    """Read affine integer syntax, checking each intermediate on legal calls."""
    local = isl.LocalSpace.from_space(legal.space)
    zero = isl.Aff.zero_on_domain(local)

    def bounded(value: isl.Aff) -> isl.Aff:
        fits = value.ge_set(zero - 2**31).intersect(value.lt_set(zero + 2**31))
        if not legal.is_subset(fits):
            raise error(f"integer operation {expr} can exceed the target index range")
        return value

    if type(expr) is int:
        return bounded(zero + expr)
    if isinstance(expr, p.Variable):
        slot = legal.space.get_var_dict().get(expr.name)
        if slot is None:
            raise error(f"unbound integer variable {expr.name}")
        return bounded(isl.Aff.var_on_domain(local, *slot))
    if isinstance(expr, p.Sum):
        value = zero
        for child in expr.children:
            value = bounded(value + _integer(child, legal, error))
        return value
    raise error(f"unsupported integer operation in {expr}")


def _guard(
    expr: Any, domain: isl.Set, legal: isl.Set, error: type[ValueError]
) -> isl.Set:
    if isinstance(expr, p.LogicalAnd):
        for child in expr.children:
            # Each conjunct must be safe even when another conjunct is false.
            domain = _guard(child, domain, legal, error)
        return domain
    operators = {
        "<": isl.Aff.lt_set,
        "<=": isl.Aff.le_set,
        ">": isl.Aff.gt_set,
        ">=": isl.Aff.ge_set,
        "==": isl.Aff.eq_set,
    }
    if not isinstance(expr, p.Comparison) or expr.operator not in operators:
        raise error(f"unsupported input guard {expr}")
    left = _integer(expr.left, legal, error)
    right = _integer(expr.right, legal, error)
    return domain.intersect(operators[expr.operator](left, right))


def _cell(index: Any, axis: str, legal: isl.Set, error: type[ValueError]) -> int:
    offset = _offset(index, axis, error)
    actual = _integer(index, legal, error)
    size = p.Variable(legal.get_dim_name(isl.dim_type.param, 0))
    extent = _integer(size, legal, error)
    inside = actual.ge_set(extent - extent).intersect(actual.lt_set(extent))
    if not legal.is_subset(inside):
        raise error(f"access {index} can fall outside the declared array extent")
    return offset


def _value(
    expr: Any,
    axis: str,
    shift: int,
    arrays: set[str],
    legal: isl.Set,
    error: type[ValueError],
) -> tuple:
    """A type-sensitive comparison of the limited arithmetic tree, in source axes."""
    from loopy.symbolic import TypeCast

    if isinstance(expr, TypeCast):
        return (
            "cast",
            str(expr.type.numpy_dtype),
            _value(expr.child, axis, shift, arrays, legal, error),
        )
    if type(expr) is int and -(2**31) <= expr < 2**31:
        return ("integer", expr)
    if type(expr) in (float, np.float64):
        return ("float64", np.float64(expr).tobytes())
    if type(expr) is np.float32:
        return ("float32", expr.tobytes())
    if isinstance(expr, p.Subscript):
        if (
            not isinstance(expr.aggregate, p.Variable)
            or expr.aggregate.name not in arrays
        ):
            raise error("read does not name a declared dense array")
        index = _one_index(expr.index, error)
        offset = _cell(index, axis, legal, error)
        return ("read", expr.aggregate.name, offset + shift)
    if isinstance(expr, p.Sum | p.Product):
        operator = "add" if isinstance(expr, p.Sum) else "multiply"
        children = expr.children
    elif isinstance(expr, p.Quotient):
        operator, children = "divide", (expr.numerator, expr.denominator)
    else:
        raise error(f"unsupported value operation {type(expr).__name__}")
    values = tuple(
        _value(child, axis, shift, arrays, legal, error) for child in children
    )
    if len(values) != 2 or all(value[0] == "integer" for value in values):
        raise error("arithmetic requires a binary operation with a Real operand")
    return (operator, *values)


def _abi(source: Any, request: Any, substituted: tuple[str, ...]) -> Any:
    from loopty.lower import CheckedOpenCLTarget, InKernelOpenCLTarget, InProcessCTarget

    unit = request.kernel
    _require(
        unit.entrypoints == {source.name}
        and set(unit.callables_table) == {source.name},
        "input does not have exactly the traced entry point",
    )
    entry = unit.default_entrypoint
    targets = {
        "c": (InProcessCTarget,),
        "opencl": (CheckedOpenCLTarget, InKernelOpenCLTarget),
    }
    if request.target not in targets:
        raise UnsupportedInput(f"input correspondence on target {request.target}")
    _require(
        type(unit.target) in targets[request.target]
        and type(entry.target) is type(unit.target),
        "input target differs",
    )
    _require(
        entry.index_dtype.numpy_dtype == np.dtype("int32")
        and entry.options.allow_fp_reordering
        and entry.options.build_options
        == (["-fwrapv"] if request.target == "c" else []),
        "input index type or target arithmetic options differ",
    )
    _require(
        not (
            entry.substitutions
            or entry.preambles
            or entry.preamble_generators
            or entry.symbol_manglers
            or entry.tags
            or entry.linearization
            or any(iname.tags for iname in entry.inames.values())
        ),
        "input uses unaccounted instructions or tagged loops",
    )
    (size,) = source.sizes
    shape = (p.Variable(size),)
    written = {stmt.assignee.array for stmt in source.stmts}
    expected = [lp.ValueArg(size, np.int32, is_input=True, is_output=False)]
    expected.extend(
        lp.GlobalArg(
            name,
            _dense_float(array.dtype),
            shape=shape,
            order="C",
            is_input=True,
            is_output=name in written,
        )
        for name, array in source.params
    )
    _require(
        entry.args == expected, "input arguments differ in name, shape, dtype or layout"
    )
    space = (
        lp.AddressSpace.GLOBAL
        if request.target == "opencl"
        else lp.AddressSpace.PRIVATE
    )
    temps = {
        name: lp.TemporaryVariable(
            name,
            _dense_float(array.dtype),
            shape=shape,
            order="C",
            base_indices=(0,),
            address_space=space,
        )
        for name, array in source.temporaries
        if name not in substituted
    }
    _require(entry.temporary_variables == temps, "input temporary declarations differ")
    return entry


def _check(source: Any, request: Any, record: InputEvidence) -> None:
    entry = _abi(source, request, record.substituted)
    (size,) = source.sizes
    arrays = {name for name, _ in (*source.params, *source.temporaries)}
    size_domain = isl.Set(f"[{size}] -> {{ : 0 <= {size} < {2**31} }}")
    assumed = isl.Set.universe(size_domain.space)
    for condition in record.assumptions:
        assumed = _guard(condition, assumed, size_domain, UnsupportedInput)
    _require(
        entry.assumptions.to_set().is_equal(assumed),
        "input parameter assumptions differ",
    )
    legal_sizes = assumed.intersect(size_domain)
    expected_ids = tuple(stmt.id for stmt in source.stmts)
    _require(
        tuple(sid for sid, _, _ in record.rows) == expected_ids
        and len(set(expected_ids)) == len(expected_ids),
        "source statements and supplied bindings differ",
    )
    present = {iid for sid, iid, _ in record.rows if sid not in record.gone}
    _require(
        len(present) == len(record.rows) - len(record.gone)
        and present == set(entry.id_to_insn)
        and len(entry.instructions) == len(present),
        "input contains missing, repeated or unbound instructions",
    )
    zeros = f"{request.array}.zeros"
    omitted = {f"{name}.zeros" for name, _ in source.temporaries}
    omitted.update(
        stmt.id for stmt in source.stmts if stmt.assignee.array in record.substituted
    )
    _require(
        record.gone <= omitted,
        "input omits a source statement other than initialization or substitution",
    )
    if request.array is not None:
        _require(
            request.array in dict(source.temporaries),
            "window does not name a source temporary",
        )
        producers = tuple(
            iid
            for stmt, (_, iid, _) in zip(source.stmts, record.rows, strict=True)
            if stmt.assignee.array == request.array and stmt.id != zeros
        )
        removed = tuple(
            iid
            for sid, iid, _ in record.rows
            if sid == zeros and sid not in record.gone
        )
        _require(
            request.producers == producers and request.removed == removed,
            "selected producer or removed initialization differs from the source",
        )

    axes = {
        axis
        for sid, _, coord in record.rows
        if sid not in record.gone
        for axis in coord
    }
    _require(set(entry.inames) == axes, "input axes differ from the statement binding")
    for domain in entry.domains:
        _require(
            domain.dim(isl.dim_type.param) == 1
            and domain.get_dim_name(isl.dim_type.param, 0) == size
            and domain.dim(isl.dim_type.set) <= 1,
            "input domain has an unbound axis",
        )
        if domain.dim(isl.dim_type.set) == 0:
            # A scalar domain left by removal of a loop can be an independent
            # root. It cannot be intersected into another instruction's domain.
            _require(
                any(
                    domain.to_set()
                    .params()
                    .intersect(assumed)
                    .is_equal(stmt.domain.params().intersect(assumed))
                    for stmt in source.stmts
                ),
                "input scalar domain differs from source iteration parameters",
            )
    observed = isl.Map.empty(record.mapping.space)
    for position, (stmt, (_, iid, coords)) in enumerate(
        zip(source.stmts, record.rows, strict=True)
    ):
        (axis,) = stmt.inames
        logical = stmt.domain.intersect_params(assumed)
        loop = (
            stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
        ).intersect_params(assumed)
        if stmt.guard is not None:
            loop = _guard(
                stmt.guard, loop, loop.intersect_params(legal_sizes), UnsupportedInput
            )
        _require(
            loop.is_equal(logical),
            f"{stmt.id}: source guard and instance domain disagree",
        )
        lhs = _one_index(stmt.assignee.indices, UnsupportedInput)
        source_legal = logical.intersect_params(legal_sizes)
        orig_offset = _cell(lhs, axis, source_legal, UnsupportedInput)
        if stmt.id in omitted and stmt.id == f"{stmt.assignee.array}.zeros":
            dense = isl.Set(
                f"[{size}] -> {{ [x] : 0 <= x < {size} }}"
            ).intersect_params(assumed)
            _require(
                type(stmt.expr) is int
                and stmt.expr == 0
                and stmt.guard is None
                and orig_offset == 0
                and logical.is_equal(dense),
                "source initialization is not the dense zero fill",
            )
        if stmt.id in record.gone:
            continue
        if len(coords) != 1:
            raise UnsupportedInput("requires one translated physical loop axis")
        (physical_axis,) = coords
        insn = entry.id_to_insn[iid]
        _require(
            type(insn) is lp.Assignment
            and not (insn.atomicity or insn.tags)
            and insn.within_inames == {physical_axis},
            f"{iid}: assignment axis or kind differs",
        )
        _require(
            isinstance(insn.assignee, p.Subscript)
            and isinstance(insn.assignee.aggregate, p.Variable)
            and insn.assignee.aggregate.name == stmt.assignee.array,
            f"{iid}: writes a different source array",
        )
        lhs_actual = _one_index(insn.assignee.index, InvalidStorageEvidence)
        shift = orig_offset - _offset(lhs_actual, physical_axis, InvalidStorageEvidence)
        actual = (
            entry.get_inames_domain(insn.within_inames)
            .to_set()
            .intersect_params(assumed)
        )
        unguarded = actual.intersect_params(legal_sizes)
        for predicate in insn.predicates:
            actual = _guard(predicate, actual, unguarded, InvalidStorageEvidence)
        moved = isl.Map(f"{{ [x] -> [y] : y = x + ({shift}) }}").intersect_domain(
            logical
        )
        _require(
            moved.range().is_equal(actual),
            f"{iid}: guarded execution points differ from source",
        )
        actual_legal = actual.intersect_params(legal_sizes)
        _cell(lhs_actual, physical_axis, actual_legal, InvalidStorageEvidence)
        expected = _value(stmt.expr, axis, 0, arrays, source_legal, UnsupportedInput)
        found = _value(
            insn.expression,
            physical_axis,
            shift,
            arrays,
            actual_legal,
            InvalidStorageEvidence,
        )
        _require(expected == found, f"{iid}: value arithmetic or source reads differ")
        for kind in (isl.dim_type.in_, isl.dim_type.out):
            moved = moved.insert_dims(kind, 0, 1).fix_val(kind, 0, position)
        observed = observed.union(moved)
    _require(
        observed.is_equal(record.mapping),
        "observed source-to-input translation differs from the lifetime instance map",
    )
