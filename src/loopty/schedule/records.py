"""Schedule record dataclasses and shared transformation helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.ir.description import MapText, Unstatable, describe, map_text, map_text_of
from loopty.ir.handles import (
    Loop,
    _Index,
    binders_of,
)
from loopty.ir.handles import (
    _index as _handles_of,
)
from loopty.schedule.helpers import (
    _HOST_TAGS,
    _dim_names,
    parse_host_threads_tag,
    refuse_unproved,
)
from loopty.schedule.private_axes import (
    _collapse_private_hw_axes as _collapse_private_hw_axes,
)
from loopty.schedule.private_axes import (
    _linear_terms as _linear_terms,
)
from loopty.schedule.private_axes import (
    _shrink_private_local_axes as _shrink_private_local_axes,
)
from loopty.schedule.private_axes import (
    shrink_private_axes as shrink_private_axes,
)
from loopty.schedule.transforms import (
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (
    _counted as _counted,
)
from loopty.schedule.transforms import (
    _picking,
)

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.ir.term import Stmt, Term
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")
_term_mod: Any = _lazy_module("loopty.ir.term", globals(), "_term_mod")

_C_TARGETS = frozenset({"c", "c-source", "wasm"})

_C99_RESERVED_WORDS = frozenset(
    {
        "auto", "break", "case", "char", "const", "continue", "default", "do",
        "double", "else", "enum", "extern", "float", "for", "goto", "if",
        "inline", "int", "long", "register", "restrict", "return", "short",
        "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
        "unsigned", "void", "volatile", "while", "_Bool", "_Complex",
        "_Imaginary", "bool", "true", "false", "NULL", "size_t", "ptrdiff_t",
        "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t",
        "uint32_t", "uint64_t",
    }
)


def _normalize_target_name(target: Any) -> str:
    """Normalize a Schedule target string without importing ``loopy``."""
    if not isinstance(target, str):
        return _lower.normalize_target_name(target)
    low = target.strip().lower()
    if low in ("c", "c-source", "opencl", "wasm", "cuda"):
        return low
    if low.startswith("cuda:"):
        return "cuda"
    return _lower.normalize_target_name(target)


def _is_reserved_name(name: str) -> bool:
    """Return True if ``name`` is reserved in C99/generated code (zero ``loopy``)."""
    import sys

    if "loopty.backends.lower" in sys.modules:
        return bool(_lower.is_reserved(name))
    if name in _C99_RESERVED_WORDS:
        return True
    if name.startswith("__"):
        return True
    return len(name) >= 2 and name[0] == "_" and name[1].isupper()


def _reduction_nesting_of(expr: Any) -> list[tuple[Any, tuple[int, ...]]]:
    """Every ``Reduction`` in ``expr`` with enclosing indices (zero ``loopy``)."""
    from loopty.ir.term import Reduction
    from loopty.ir.visitor import iter_expr_children

    out: list[tuple[Any, tuple[int, ...]]] = []

    def visit(node: Any, enclosing: tuple[int, ...]) -> None:
        if isinstance(node, Reduction):
            position = len(out)
            out.append((node, enclosing))
            visit(node.body, (*enclosing, position))
            return
        for child in iter_expr_children(node):
            visit(child, enclosing)

    visit(expr, ())
    return out


def _reductions_of_expr(expr: Any) -> tuple[Any, ...]:
    """Every ``Reduction`` in ``expr``, outermost first (zero ``loopy``)."""
    return tuple(red for red, _ in _reduction_nesting_of(expr))


def _plain_expr(expr: Any) -> Any:
    """Convert an index/size expression to plain pymbolic nodes with zero ``loopy``."""
    import pymbolic.primitives as prim

    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, bool | int | float):
        return expr
    cls_name = type(expr).__name__
    if cls_name == "Var" and hasattr(expr, "name"):
        return prim.Variable(expr.name)
    if cls_name == "Const" and hasattr(expr, "value"):
        return expr.value
    if type(expr) is prim.Variable:
        return expr
    if isinstance(expr, VAR_TYPES):
        return prim.Variable(expr.name)
    if isinstance(expr, ADD_TYPES) or (
        hasattr(expr, "children") and cls_name in ("Sum", "Add")
    ):
        return prim.Sum(tuple(_plain_expr(c) for c in expr.children))
    if isinstance(expr, PRODUCT_TYPES) or (
        hasattr(expr, "children") and cls_name in ("Product", "Mul", "ExplicitProduct")
    ):
        return prim.Product(tuple(_plain_expr(c) for c in expr.children))
    if isinstance(expr, FLOORDIV_TYPES):
        return prim.FloorDiv(
            _plain_expr(expr.numerator), _plain_expr(expr.denominator)
        )
    if isinstance(expr, REMAINDER_TYPES):
        return prim.Remainder(
            _plain_expr(expr.numerator), _plain_expr(expr.denominator)
        )
    if isinstance(expr, QUOTIENT_TYPES):
        return prim.Quotient(
            _plain_expr(expr.numerator), _plain_expr(expr.denominator)
        )
    if isinstance(expr, SUBSCRIPT_TYPES):
        idx_part = (
            tuple(_plain_expr(i) for i in expr.index)
            if isinstance(expr.index, tuple)
            else _plain_expr(expr.index)
        )
        return prim.Subscript(_plain_expr(expr.aggregate), idx_part)
    if cls_name == "Access" and hasattr(expr, "array") and hasattr(expr, "indices"):
        var = prim.Variable(expr.array)
        if not expr.indices:
            return var
        return prim.Subscript(var, tuple(_plain_expr(i) for i in expr.indices))
    if hasattr(expr, "left") and hasattr(expr, "right"):
        if cls_name == "Add":
            return prim.Sum((_plain_expr(expr.left), _plain_expr(expr.right)))
        if cls_name == "Sub":
            return prim.Sum(
                (_plain_expr(expr.left), prim.Product((-1, _plain_expr(expr.right))))
            )
        if cls_name == "Mul":
            return prim.Product((_plain_expr(expr.left), _plain_expr(expr.right)))
        if cls_name == "FloorDiv":
            return prim.FloorDiv(_plain_expr(expr.left), _plain_expr(expr.right))
        if cls_name in ("Mod", "Remainder"):
            return prim.Remainder(_plain_expr(expr.left), _plain_expr(expr.right))
    if cls_name == "Neg" and hasattr(expr, "operand"):
        return prim.Product((-1, _plain_expr(expr.operand)))
    import sys

    if "loopty.backends.lower" in sys.modules or sys.modules.get("loopy") is not None:
        return _lower._plain(expr)
    return expr
_GPU_TARGETS = frozenset({"opencl", "cuda"})

if TYPE_CHECKING:
    from loopty.schedule import Schedule
    from loopty.schedule.dependences import _Dep


def _taken_loops(pieces: Iterable[isl.Map], order: Sequence[str]) -> tuple[str, ...]:
    """Every loop some map of ``pieces`` takes, each once, in loop order."""
    names: list[str] = []
    for piece in pieces:
        for name in _dim_names(piece, isl.dim_type.in_):
            if name not in names:
                names.append(name)
    rank = {name: k for k, name in enumerate(order)}
    return tuple(
        sorted(names, key=lambda name: (rank.get(name, len(rank)), names.index(name)))
    )


def _inherited(mapping: isl.Map) -> dict[str, set[str]]:
    """For each new loop, the old loops its value is a function of."""
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    try:
        function = isl.PwMultiAff.from_map(mapping)
    except isl.Error:
        return {name: set(inputs) for name in outputs}
    out: dict[str, set[str]] = {}
    for k, name in enumerate(outputs):
        value = function.get_pw_aff(k)
        out[name] = {
            old
            for position, old in enumerate(inputs)
            if value.involves_dims(isl.dim_type.in_, position, 1)
        }
    return out


def _part(mapping: isl.Map, inside: Sequence[str]) -> isl.Map | None:
    """The part of ``mapping`` over the loops ``inside``, or ``None``."""
    inputs = _dim_names(mapping, isl.dim_type.in_)
    outputs = _dim_names(mapping, isl.dim_type.out)
    inherited = _inherited(mapping)
    mine = [name for name in outputs if inherited[name] <= set(inside)]
    if not mine:
        return None
    others = [name for name in inputs if name not in inside]
    theirs = [name for name in outputs if name not in mine]

    def restricted(ins: Sequence[str], outs: Sequence[str]) -> isl.Map:
        # The map with the other inputs existentially quantified and the other
        # outputs projected out, in the order the names are given.
        pick_in = _picking(len(inputs), [inputs.index(name) for name in ins])
        pick_out = _picking(len(outputs), [outputs.index(name) for name in outs])
        return pick_in.reverse().apply_range(mapping).apply_range(pick_out)

    part = restricted(inside, mine)
    whole = restricted((*inside, *others), (*mine, *theirs))
    if not whole.is_equal(part.flat_product(restricted(others, theirs))):
        return None
    for k, name in enumerate(inside):
        part = part.set_dim_name(isl.dim_type.in_, k, name)
    for k, name in enumerate(mine):
        part = part.set_dim_name(isl.dim_type.out, k, name)
    source = map_text_of(mapping)
    written = None if source is None else source.part(inside, mine)
    return part if written is None else describe(part, written)


def _reindexing(
    inputs: Sequence[str], outputs: Sequence[str], constraints: Sequence[str]
) -> isl.Map:
    """The map from the loops ``inputs`` to the loops ``outputs``."""
    source = ", ".join(f"a{k}" for k in range(len(inputs)))
    target = ", ".join(f"b{k}" for k in range(len(outputs)))
    out = isl.Map(f"{{ [{source}] -> [{target}] : {' and '.join(constraints)} }}")
    for k, name in enumerate(inputs):
        out = out.set_dim_name(isl.dim_type.in_, k, name)
    for k, name in enumerate(outputs):
        out = out.set_dim_name(isl.dim_type.out, k, name)
    # the text the map was written as, for a cast Lean checks (loopty.ir.description)
    return describe(out, MapText(tuple(inputs), tuple(outputs), tuple(constraints)))


def _as_maps(mapping: Any) -> tuple[Any, dict[str, isl.Map] | None]:
    """What ``affine`` was given: one map for every statement, or one each."""
    written: dict[str | None, MapText] = {}
    if isinstance(mapping, str):
        try:
            written = map_text(mapping)
        except Unstatable:
            # isl's reader takes more than loopty's; such a map is checked by
            # isl alone, and a cast after it is not stated for Lean
            written = {}
        try:
            mapping = isl.UnionMap(mapping)
        except isl.Error as exc:
            raise ValueError(f"{mapping!r} is not an isl map: {exc}") from exc
    if isinstance(mapping, isl.BasicMap):
        mapping = isl.Map.from_basic_map(mapping)
    if isinstance(mapping, isl.Map):
        mapping = isl.UnionMap.from_map(mapping)
    if not isinstance(mapping, isl.UnionMap):
        raise TypeError(
            "affine() takes an isl map, a union of maps per statement, or the "
            f"text of either, not {type(mapping).__name__}"
        )
    maps: list[isl.Map] = []
    mapping.foreach_map(maps.append)
    if not maps:
        raise ValueError(f"{mapping} names no loop to replace")
    for piece in maps:
        if piece.has_tuple_name(isl.dim_type.out):
            raise ValueError(
                f"{mapping}: the output tuple {piece.get_tuple_name(isl.dim_type.out)}"
                " is named, and a map makes loops, which its output dimensions "
                "name; leave the tuple unnamed"
            )
    named = [piece.has_tuple_name(isl.dim_type.in_) for piece in maps]
    if not any(named):
        if len(maps) != 1:
            raise ValueError(
                f"{mapping}: these maps take or make different numbers of "
                "loops, and one map moves every statement in its loops; give "
                "one map, or name the statement of each"
            )
        if None in written and len(written) == 1:
            describe(maps[0], written[None])
        return maps[0], None
    if not all(named):
        raise ValueError(
            f"{mapping}: some maps name a statement and some do not; name the "
            "statement of every map, or give one map for every statement"
        )
    pieces: dict[str, isl.Map] = {}
    for piece in maps:
        stmt_id = piece.get_tuple_name(isl.dim_type.in_)
        if stmt_id in pieces:
            # isl keeps maps between different spaces apart, so two maps of
            # one statement take or make different numbers of loops.
            raise ValueError(
                f"{mapping}: {stmt_id} is given two maps, and a statement "
                "moves by one"
            )
        pieces[stmt_id] = piece.reset_tuple_id(isl.dim_type.in_)
        if stmt_id in written:
            describe(pieces[stmt_id], written[stmt_id])
    return mapping, pieces


def definition_of(obj: Any, term: Term) -> dict[str, Any]:
    """What the facts about ``obj`` name it by: its owner, module and line."""
    from loopty.schedule import Schedule

    if isinstance(obj, Schedule):
        return dict(obj._definition)
    qualname = getattr(obj, "qualname", None)
    if isinstance(qualname, str) and qualname and not isinstance(obj, _term_mod.Term):
        line = getattr(obj, "line", None)
        return {
            "owner": qualname,
            "module": getattr(obj, "module", None) or None,
            "line": line if isinstance(line, int) else None,
        }
    return {"owner": term.name, "module": None, "line": None}


def _term_of(obj: Any) -> Term:
    """The term of a kernel, a schedule, or a term."""
    if isinstance(obj, _term_mod.Term):
        refuse_unproved(obj)
        return obj
    term = getattr(obj, "term", None)
    if term is None and hasattr(obj, "trace"):
        term = obj.trace()
    if isinstance(term, _term_mod.Term):
        refuse_unproved(term)
        return term
    raise TypeError(f"{obj!r} is not a kernel and has no term to schedule")


def _with_priority(kernel: Any, orders: Iterable[Sequence[str]]) -> Any:
    """Set loopy's loop priority to exactly these nests."""
    entry = kernel.default_entrypoint
    priorities = frozenset(tuple(order) for order in orders if len(order) > 1)
    return kernel.with_kernel(entry.copy(loop_priority=priorities))


@dataclass
class _Draft:
    """The state one transformation builds, before the checker sees it."""

    coords: dict[str, tuple[str, ...]]
    order: list[str]
    tags: dict[str, str]
    #: The loopy kernel, or ``None`` once a step could not be written as one;
    kernel: Any
    #: Reduction iname -> the key of the reduction it belongs to. A term may
    reductions: dict[str, str] = field(default_factory=dict)
    #: Reduction key -> ``(accumulated array, exactness class)``.
    reduction_info: dict[str, tuple[str, str]] = field(default_factory=dict)
    #: The step's reindexing of each statement it renames, from the loops it
    mappings: dict[str, isl.Map] = field(default_factory=dict)
    reassoc: set[str] = field(default_factory=set)
    #: Loop variables whose extent comes from an array; see
    data_dependent: set[str] = field(default_factory=set)
    #: Why the step could not be written as a loopy kernel, when it could not.
    unbuildable: str | None = None
    #: Reduction key -> the key of the reduction it is nested in, for every
    nested_in: dict[str, str] = field(default_factory=dict)
    #: The target the schedule is written for; what it cannot do at all is
    target: str = "c"
    #: Reduction key -> the loops of the sum, outermost first, as the kernel
    sums: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: A loop of a sum -> the loops of its statement it runs outside of (see
    outside: dict[str, frozenset[str]] = field(default_factory=dict)
    #: The arrays whose updates are atomic (see :meth:`Schedule.atomic`).
    atomic: set[str] = field(default_factory=set)
    #: The arrays two of whose updates this step runs at the same time,
    concurrent: set[str] = field(default_factory=set)
    #: What the step did to the loops, for the handles that name them (see
    renamed: dict[str, str] = field(default_factory=dict)
    children: dict[str, tuple[str, str]] = field(default_factory=dict)
    made: list[str] = field(default_factory=list)
    #: How a message names a loop of the draft, by its path
    shown: Any = None

    #: How a message names an array and a statement of the term.
    array_shown: Any = None
    stmt_shown: Any = None
    #: The instructions that compute a statement's sums once, before it, and
    sum_statements: dict[str, str] = field(default_factory=dict)
    #: Internal ``__local`` temporary names created by :meth:`parallel_reduce`.
    parallel_reduce_temps: list[str] = field(default_factory=list)
    #: Statement id -> local axes ``"l.<k>"`` driven by :meth:`parallel_reduce`.
    parallel_reduce_axes: dict[str, set[str]] = field(default_factory=dict)
    #: ``(stmt_id, axis_num)`` -> ``(tid_iname, width)`` for reusing lane inames.
    parallel_reduce_lanes: dict[tuple[str, int], tuple[str, int]] = field(
        default_factory=dict
    )

    def show(self, name: str) -> str:
        """A loop of the draft by its path, as everything printed names it."""
        return name if self.shown is None else self.shown(name)

    def show_array(self, name: str) -> str:
        """An array of the term by its path, ``l2p.R``."""
        return name if self.array_shown is None else self.array_shown(name)

    def show_stmt(self, stmt_id: str) -> str:
        """A statement as the source writes it, with its line."""
        return stmt_id if self.stmt_shown is None else self.stmt_shown(stmt_id)


@dataclass(frozen=True)
class _Gone:
    """What became of a loop no step left: the step's text and what it made."""

    step: str
    made: tuple[Any, ...] = ()
    why: str = ""


def _defined_at(root: Any) -> str:
    """`` (defined at spmv.py:102)`` for a kernel or a program, or ``""``."""
    where = getattr(root, "where", None) or getattr(_term_of(root), "where", "")
    return f" (defined at {where})" if where else ""


def _first_loops(
    index: _Index,
    term: Term,
    order: Sequence[str],
    reduction_inames: Mapping[str, Sequence[str]],
) -> dict[tuple, tuple[str, ...]]:
    """The loop each loop of the source is before any step, by its handle's key."""
    lowered: dict[str, list[str]] = {}
    for stmt in term.stmts:
        for position, (reduction, _enclosing) in enumerate(
            _reduction_nesting_of(stmt.expr)
        ):
            names = reduction_inames.get(f"{stmt.id}:{position}", reduction.inames)
            for name, low in zip(reduction.inames, names, strict=False):
                if low not in lowered.setdefault(name, []):
                    lowered[name].append(low)
    binders = binders_of(term)
    summed: dict[str, list[Any]] = {}
    for binder in binders:
        if binder.sum:
            summed.setdefault(binder.name, []).append(binder)
    out: dict[tuple, tuple[str, ...]] = {}
    for binder in binders:
        if not binder.sum:
            names: tuple[str, ...] = (binder.name,) if binder.name in order else ()
        else:
            found = lowered.get(binder.name, [])
            same = summed[binder.name]
            if len(same) > 1 and len(found) == len(same):
                names = (found[same.index(binder)],)
            else:
                names = tuple(found)
        if names:
            out[(binder, None, ())] = names
    # the loops of a program's checked points, which no line binds
    for binder in index.check_binders:
        if binder.name in order:
            out[(binder, None, ())] = (binder.name,)
    return out


def _names_index(source: Any, term: Term) -> _Index:
    """The names a handle of what a schedule schedules can have."""
    if isinstance(source, _term_mod.Term):
        return _Index(term, source)
    try:
        index = _handles_of(source)
    except Exception:  # noqa: BLE001 - an object whose term is the one given
        return _Index(term, source)
    return index if index.term is term else _Index(term, source)


def _keep_text(names: Sequence[str]) -> str:
    """``("O", "l")`` or ``"m"``: ``keep=`` as a step's text writes it."""
    if len(names) == 1:
        return repr(names[0])
    return "(" + ", ".join(repr(name) for name in names) + ")"


def _streaming_top(expr: Any) -> list[Any]:
    from loopty.schedule.streaming import _top_reductions

    return _top_reductions(expr)


def _one_first_cell(text: str, shown: str, term: Any, walk: Any) -> tuple[str, Any]:
    """The decided row that each instance has one cell before its row's first block."""
    from loopty.schedule.streaming import first_cells_refuting, output_instances

    return (
        f"{text}: every instance of {shown}'s statement has exactly one cell before "
        "its row's first block",
        first_cells_refuting(walk.first, output_instances(term, walk), walk.t),
    )


def _streaming_shown(expr: Any, spelled: Mapping[str, str]) -> str:
    from loopty.schedule.streaming import _shown

    return _shown(expr, spelled)


def _streaming_project(domain: isl.Set, t: str, inames: Sequence[str]) -> isl.Set:
    """The blocks a nested sum has a key in: its domain, the keys projected out."""
    from loopty.schedule.streaming import _dims, _over

    names = [name for name in _dims(domain) if name not in inames]
    return _over(domain, (*names, t))


class _MadeLoops:
    """The loops the maps of a schedule's steps named: :attr:`Schedule.loops`."""

    def __init__(self, schedule: Schedule) -> None:
        self._schedule = schedule

    def __getattr__(self, name: str) -> Loop:
        if name.startswith("_"):
            raise AttributeError(name)
        schedule = self._schedule
        made = [key[1] for key in schedule._loops if key[0] is None]
        if name not in made:
            listed = ", ".join(made) if made else "none"
            raise AttributeError(
                f"{schedule!r} has no loop {name} a map of affine(...) named; the "
                f"loops its maps named are {listed}, and the loops of the source "
                f"are reached from {schedule._handles.name}"
            )
        return Loop(schedule._handles, None, (), name)

    def __dir__(self) -> list[str]:
        return [key[1] for key in self._schedule._loops if key[0] is None]


def _axis(axis: Any, method: str, loop: Any) -> int:
    """A hardware axis, a whole number from 0, or a ``ValueError``."""
    if isinstance(axis, bool) or not isinstance(axis, int) or axis < 0:
        raise ValueError(
            f"{method}({loop!r}, axis={axis!r}): an axis is a whole number from 0"
        )
    return axis


def _is_power_of_two(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 1
        and (value & (value - 1)) == 0
    )


def _unwrap_device(device: Any) -> Any:
    if hasattr(device, "device"):
        return device.device
    if hasattr(device, "devices") and device.devices:
        return device.devices[0]
    return device


def _resolve_parallel_reduce_width(
    width: int | None, device: Any, target: str, text: str
) -> int:
    """Resolve and validate ``parallel_reduce(..., width=, device=)``."""
    if width is not None:
        if not _is_power_of_two(width):
            raise ValueError(
                f"{text}: width must be a positive power of two, got {width!r}"
            )
        wg = width
        if device is not None and not isinstance(device, str) and wg > 1:
            resolved = _unwrap_device(device)
            max_wg = getattr(resolved, "max_work_group_size", None)
            if isinstance(max_wg, int) and max_wg >= 1 and wg > max_wg:
                wg = 1 << (max_wg.bit_length() - 1)
        return wg
    if isinstance(device, str):
        low = device.lower()
        if low == "cpu":
            return 1
        if low == "gpu":
            return 64
        if low == "auto":
            return 1 if target in _C_TARGETS else 64
        raise ValueError(
            f"{text}: device string must be 'auto', 'cpu', or 'gpu', got {device!r}"
        )
    if device is None:
        return 1 if target in _C_TARGETS else 64
    resolved = _unwrap_device(device)
    dev_type = getattr(resolved, "type", 0)
    # OpenCL CL_DEVICE_TYPE_CPU == 1 << 1 == 2
    if isinstance(dev_type, int) and bool(dev_type & 2):
        return 1
    wg = 64
    for attr in (
        "preferred_work_group_size_multiple",
        "wavefront_width_amd",
        "warp_size_nv",
    ):
        cand = getattr(resolved, attr, None)
        if _is_power_of_two(cand) and cand >= 1:
            wg = cand
            break
    max_wg = getattr(resolved, "max_work_group_size", None)
    if isinstance(max_wg, int) and max_wg >= 1 and wg > max_wg:
        wg = 1 << (max_wg.bit_length() - 1)
    return wg


def _article(word: str) -> str:
    """``a`` or ``an`` before ``word``."""
    return "an" if word[:1] in "aeiou" else "a"


@dataclass(frozen=True, eq=False)
class Step:
    """One step of a schedule as its checker saw it, kept for a cast Lean checks."""

    text: str
    recipe: tuple[str, tuple, dict]
    old: Mapping[str, tuple[str, ...]]
    new: Mapping[str, tuple[str, ...]]
    maps: Mapping[str, MapText | None]
    isl_maps: Mapping[str, Any]
    order: tuple[str, ...]
    tags: Mapping[str, str]
    parent: Any = None
    substitution: bool = False
    assumptions: tuple[Any, ...] = ()
    #: The statements no longer run after this step: a substitution's
    gone: frozenset[str] = frozenset()
    #: The window a contraction keeps an array in (:class:`Window`), whose
    window: Any = None
    #: A substitution's array, its producer and the statements that read it.
    substituted: tuple[str, Any, tuple[Any, ...]] | None = None
    #: Where each instance runs on the launch grid after the step
    work: Any = None
    #: Scratchpad arrays synchronized via work-group local barriers after this step.
    exchange: tuple[str, ...] = ()
    #: Statement loops a prioritized reduction runs outside, which give no order.
    unordered: frozenset[str] = frozenset()


@dataclass(frozen=True, eq=False)
class Window:
    """A window an array is kept in, as :meth:`Schedule.contract` took it."""

    array: str
    placement: Any
    extents: tuple[Any, ...]
    producers: tuple[Stmt, ...]
    readers: tuple[Stmt, ...]
    schedule: Any
    steps: tuple[Any, ...]
    refusal: Any = None
    refuted: bool = False
    private: bool = True
    versioned: bool = False
    scratchpad: bool = False
    pad: tuple[int, ...] = ()

    @property
    def padded_extents(self) -> tuple[Any, ...]:
        """Physical window extents after adding per-axis bank-conflict padding."""
        if not self.pad or not any(self.pad):
            return self.extents
        return tuple(
            ext + p_val if p_val else ext
            for ext, p_val in zip(self.extents, self.pad, strict=True)
        )

    @property
    def producer(self) -> Stmt:
        """The first statement that stores the array, the only one where one does."""
        return self.producers[0]

    def lean_obligation(self) -> Any:
        """How Lean is to check that no read sees its slot overwritten."""
        from loopty.verify.obligations import window_obligation

        return window_obligation(self)

    def __str__(self) -> str:
        return f"the window of {self.array}, {self.placement}"


@dataclass(frozen=True, eq=False)
class Defined:
    """The claim of a strict ``definedness`` fact, for Lean."""

    term: Term
    array: str
    producers: tuple[Stmt, ...]
    readers: tuple[Stmt, ...]

    def written_before(self) -> tuple[list, list, Any]:
        """Read points, eligible source writers and their strict coverage."""
        from loopty.ir import flow
        from loopty.verify.obligations import stated_writers, written_before

        term = self.term
        places = [
            (stmt, tuple(indices), inames, domain)
            for stmt in self.readers
            for name, indices, kind, inames, domain in flow.statement_accesses(
                stmt, term
            )
            if name == self.array and kind in ("read", "acc")
        ]
        writers = stated_writers(term, list(self.producers))
        try:
            found = written_before(term, self.array, writers, places)
        except Exception:  # noqa: BLE001 - a question isl cannot be asked is isl's
            found = None
        return places, writers, found

    def lean_obligation(self) -> Any:
        """How Lean is to check it (see :mod:`lanky.obligations`)."""
        from loopty.verify.obligations import defined_obligation

        term = self.term
        places, writers, found = self.written_before()
        if found is None:
            from loopty.verify.obligations import IslOnly

            return IslOnly(
                f"a read of {self.array} or its write is one isl cannot list, so "
                "the last writer of each read is not known"
            ).lean_obligation()
        return defined_obligation(
            term,
            self.array,
            tuple(writers),
            tuple(places),
            tuple(tuple(per) for per in found[1]),
            _Settled(True),
        )


@dataclass(frozen=True)
class _Definedness:
    """The answer of :meth:`Schedule._defined`, for a fact to be made of."""

    status: str
    witness: Any
    detail: str
    why: str
    term: Any


@dataclass(frozen=True)
class _Settled:
    """isl's verdict on a fact a step decided when it was taken: ``ok``."""

    ok: bool


@dataclass(frozen=True)
class _WorkItemRefusal:
    """A dependence whose two accesses occupy distinct items on this axis."""

    dependence: _Dep
    witness: tuple
    axis: str
    items: tuple[int, int]
    hidden: Mapping[str, int]


@dataclass(frozen=True, eq=False)
class Cast:
    """The claim of a cast fact, for Lean: the schedule's steps up to this one."""

    schedule: Any
    steps: tuple[Step, ...]
    kind: str
    refusal: Any = None
    refuted: bool = False

    def lean_obligation(self) -> Any:
        """How Lean is to check this cast (see :mod:`lanky.obligations`)."""
        from loopty.verify.obligations import cast_obligation

        return cast_obligation(self)

    def __str__(self) -> str:
        steps = ".".join(step.text for step in self.steps)
        return f"{self.kind} cast of {self.schedule._term.name}.{steps}"


#: loopy's warning that it schedules a kernel with its first scheduler, which
_V1_FALLBACK = "v1_scheduler_fallback"


def _expecting_v1_scheduler(kernel: Any) -> Any:
    """``kernel`` with loopy's :data:`_V1_FALLBACK` warning silenced."""
    if isinstance(kernel, lp.TranslationUnit):
        return kernel.with_kernel(_expecting_v1_scheduler(kernel.default_entrypoint))
    silenced = frozenset({*kernel.silenced_warnings, _V1_FALLBACK})
    return kernel.copy(silenced_warnings=silenced)


def _transformed(kernel: Any, transform: Any, *args: Any, **kwargs: Any) -> Any:
    """``transform(kernel, ...)``, or ``None`` when there is no kernel left."""
    return None if kernel is None else transform(kernel, *args, **kwargs)


def _loopy_tag(tag: Any) -> Any:
    """loopy's own reading of a tag, whether it is given as text or not."""
    from loopy.kernel.data import parse_tag

    if isinstance(tag, str):
        parsed_threads = parse_host_threads_tag(tag)
        if parsed_threads is not None:
            sched, chunk = parsed_threads
            if sched is None and chunk is None:
                return _HOST_TAGS["threads"]()
            return _HOST_TAGS["threads"](schedule=sched, chunk_size=chunk)
        if tag in _HOST_TAGS:
            return _HOST_TAGS[tag]()
    return parse_tag(tag)
