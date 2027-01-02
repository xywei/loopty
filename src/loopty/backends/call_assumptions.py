"""What a kernel needs of its callers, and who checks it.

A kernel's facts hold for the calls that keep its conditions. :func:`assumptions_of`
lists them, and says of each one whether it is checked before the kernel runs, proved
for every call, or left to the caller::

    >>> print(assumptions_of(schedule))
    gather, called from Python:
      checked   m >= 8  (isl: the check lets nothing else through)
      checked   every idx[...] is in 0 <= v < m  (tested)
      checked   y shares no storage with another argument  (tested)
      promised  abs(x[...]) <= 3.0  (from precision(bounds=...))

``assumptions_of(schedule).check(idx=idx, x=x, y=y)`` runs all of these checks on one
call, for arrays in host memory. Use it before code that loopty does not call itself.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "Assumption",
    "CallAssumptions",
    "CallCheck",
    "assumptions_of",
    "check_size_condition",
]

Entry = Literal["python", "c", "cuda", "js"]

_ENTRIES = {
    "python": "called from Python",
    "c": "called from C",
    "cuda": "called through its CUDA driver",
    "js": "called from JavaScript",
}

_IMPLIED = "isl: the check lets nothing else through"
_C_REFUSES = "C cannot check it, so the entry check refuses every call"


@dataclass(frozen=True)
class Assumption:
    """One thing a kernel needs of a call."""

    says: str
    #: ``size``, ``values``, ``aliasing``, ``bounds`` or ``numbers``.
    kind: str
    #: ``checked`` at each call, ``proved`` for all calls, or ``promised`` by the
    #: caller, which nobody checks.
    by: Literal["checked", "proved", "promised"]
    #: What shows that the check is enough, or why there is none.
    why: str = ""

    def __str__(self) -> str:
        return f"{self.by:<9} {self.says}" + (f"  ({self.why})" if self.why else "")


@dataclass(frozen=True)
class CallAssumptions:
    """All assumptions of a kernel or pipeline, for one way of calling it."""

    name: str
    entry: str
    rows: tuple[Assumption, ...]
    _check: Callable[[Mapping[str, Any]], None] = field(repr=False, compare=False)

    def _by(self, who: str) -> tuple[Assumption, ...]:
        return tuple(row for row in self.rows if row.by == who)

    @property
    def checked(self) -> tuple[Assumption, ...]:
        return self._by("checked")

    @property
    def proved(self) -> tuple[Assumption, ...]:
        return self._by("proved")

    @property
    def promised(self) -> tuple[Assumption, ...]:
        return self._by("promised")

    def check(self, **arguments: Any) -> None:
        """Refuse a call that breaks an assumption, and say which and with what.

        It also checks what the chosen entry leaves to the caller. It does not check
        facts that were waived, and in a pipeline it reads only the arrays of the call,
        not those that a stage writes.
        """
        self._check(arguments)

    def __str__(self) -> str:
        head = f"{self.name}, {_ENTRIES[self.entry]}:"
        if not self.rows:
            return f"{head} nothing but arrays of the declared shapes"
        return "\n".join([head, *(f"  {row}" for row in self.rows)])


def check_size_condition(condition: Any, *, entry: str = "python") -> str:
    """Why the check of ``condition`` is enough: what an :class:`Assumption` says.

    Raises ``RuntimeError`` where isl finds sizes that pass the check and break the
    condition, which would be a bug in loopty.
    """
    from loopty.verify.check_reading import as_set, check_of_set, implies

    try:
        wanted = condition.constraint()
    except Exception:  # noqa: BLE001 - nothing isl could decide
        wanted = None
    text = condition.text
    if entry == "c":
        from loopty.backends.entry_check import named_sizes_c, size_check_c

        names = tuple(sorted(condition.names))
        code = size_check_c(condition, names)
        if code is None:
            return _C_REFUSES
        text = named_sizes_c(code, names)
    elif entry == "cuda" and wanted is not None:
        text = check_of_set(as_set(wanted))
    if wanted is None:
        return "tested: isl cannot state it"
    found = implies(text, wanted, language="python" if entry == "python" else "c")
    if found.implied is False:
        raise RuntimeError(
            f"the check of {condition.text} accepts {found.why}, which breaks it. "
            "This is a bug in loopty"
        )
    if found.implied is None:
        return f"tested: isl cannot read the check, {found.why}"
    if "LL && " in text:
        return f"{_IMPLIED}, and it refuses sizes that could overflow 64 bits"
    return _IMPLIED


def _host(value: Any) -> Any:
    from loopty.ir.arr import Arr

    if isinstance(value, Arr) or not hasattr(value, "numpy"):
        return value
    return value.numpy()


class CallCheck:
    """The checks of one kernel's calls, for the ways to run it that share no gate."""

    def __init__(
        self,
        term: Any,
        conditions: tuple[Any, ...] = (),
        bounds: Any = None,
    ) -> None:
        from loopty.ir.term import ArrType

        self.term = term
        self.conditions = conditions
        #: A :class:`~loopty.backends._runtime_bounds.RuntimeBoundsChecker`, where an
        #: access is not decided.
        self.bounds = bounds
        self.types = dict(term.params)
        self.written = frozenset(
            stmt.assignee.array
            for stmt in term.stmts
            if isinstance(self.types.get(stmt.assignee.array), ArrType)
        )

    @classmethod
    def of(cls, obj: Any) -> CallCheck:
        """The checks of a kernel or a schedule."""
        from loopty.backends._runtime_bounds import build_runtime_bounds_checker
        from loopty.ir.size_conditions import assumed
        from loopty.verify.decided import basis_of

        term = _term_of(obj)
        return cls(
            term,
            assumed(term, _assumed_by(obj)),
            build_runtime_bounds_checker(obj, basis_of(obj)),
        )

    def check(self, arguments: Mapping[str, Any]) -> None:
        """Refuse ``arguments`` that break a condition of the kernel."""
        from loopty.ir.contract import (
            disjoint_arguments,
            given_sizes,
            ragged_arguments,
            resolve_sizes,
            scalar_parameters,
            shape_checks,
        )
        from loopty.ir.size_conditions import check_size_conditions

        supplied = {name: _host(value) for name, value in arguments.items()}
        disjoint_arguments(supplied, self.written)
        ragged_arguments(
            self.types, supplied, deferred_counts=self.term.deferred_counts
        )
        sizes = {**resolve_sizes(self.types, supplied), **given_sizes(supplied)}
        shape_checks(self.types, supplied, sizes)
        check_size_conditions(self.term.name, self.conditions, sizes)
        check_values(self.types, supplied, sizes)
        scalar_parameters(self.types, supplied, sizes)
        if self.bounds is not None:
            self.bounds.check(supplied, sizes)


def check_values(
    types: Mapping[str, Any], supplied: Mapping[str, Any], sizes: Mapping[str, int]
) -> None:
    """Refuse an array with a value that its declared sort excludes.

    An index array whose bound the sizes do not give is refused as well: a check
    that knows only the lower end would let an index through that is too large.
    """
    from loopty.ir.contract import axis_extents, element_bound, element_types
    from loopty.ir.term import ArrType

    extents = axis_extents(types, supplied)
    for name, typ in types.items():
        if not isinstance(typ, ArrType) or supplied.get(name) is None:
            continue
        limits = element_bound(typ, sizes, extents)
        if limits == (0, None) and _bound_of(typ.dtype) is not None:
            raise ValueError(
                f"{name} holds {typ.dtype}, and the sizes of this call do not say "
                "how large an index may be, so it cannot be checked"
            )
    element_types(types, supplied, sizes, extents)


def _bound_of(sort: Any) -> Any:
    """``m`` of ``Fin[m]`` and ``Distinct[Fin[m]]``, or ``None``."""
    from loopty.ir.contract.storage import _base_sort

    return getattr(_base_sort(sort), "bound", None)


def _says_values(what: str, sort: Any) -> str:
    """What ``sort`` says of the value ``what``, or ``""`` where it says nothing."""
    from lanky.terms import render

    from loopty.ir.contract import integral_sort, truth_sort
    from loopty.ir.contract.storage import _base_sort

    bound = _bound_of(sort)
    if bound is not None:
        shown = bound if isinstance(bound, int) else render(bound)
        once = ", each at most once" if _distinct(sort) else ""
        return f"{what} is in 0 <= v < {shown}{once}"
    if getattr(_base_sort(sort), "name", None) == "Nat":
        return f"{what} is at least 0"
    if integral_sort(sort):
        return f"{what} is a whole number that 64 bits hold"
    if truth_sort(sort):
        return f"{what} is 0 or 1"
    return ""


def _distinct(sort: Any) -> bool:
    from loopty.ir.contract.storage import _base_sort
    from loopty.ir.idx import Distinct

    return isinstance(_base_sort(sort), Distinct)


def _term_of(obj: Any) -> Any:
    origin = getattr(obj, "_origin_schedule", None)
    term = getattr(obj, "term", None)
    if term is None and origin is not None:
        term = origin.term
    if term is None:
        raise TypeError(
            f"assumptions_of() takes a kernel, a schedule or a pipeline, not "
            f"{type(obj).__name__}"
        )
    return term


def _assumed_by(obj: Any) -> tuple[Any, ...]:
    origin = getattr(obj, "_origin_schedule", None)
    return tuple(
        getattr(obj, "_assumptions", ()) or getattr(origin, "_assumptions", ()) or ()
    )


def assumptions_of(obj: Any, *, entry: Entry = "python") -> CallAssumptions:
    """Everything ``obj`` needs of a call, and who checks it.

    ``obj`` is a kernel, a schedule or a pipeline. ``entry`` says how it is called:

    - ``"python"``: through what loopty compiles and runs, ``compile_c()``,
      ``compile_wasm()``, ``compiled()``, a loaded library;
    - ``"c"``: the exported function of a library, by a C caller that first calls
      ``<name>__loopty_entry_check`` and, where there is one,
      ``<name>_loopty_bounds_check``;
    - ``"cuda"``: the driver that ``compile_cuda()`` of a pipeline writes;
    - ``"js"``: the ``.mjs`` module beside a ``.wasm`` file.
    """
    if entry not in _ENTRIES:
        raise ValueError(f"entry is one of {', '.join(_ENTRIES)}, not {entry!r}")
    pipeline = getattr(obj, "_pipeline", None)
    if pipeline is None and hasattr(obj, "_flat_stages"):
        pipeline = obj
    if pipeline is not None:
        return pipeline._call_assumptions(entry)
    term = _term_of(obj)
    on_a_gpu = entry == "cuda" or (
        entry == "python" and getattr(obj, "target", None) == "cuda"
    )
    checks = CallCheck.of(obj)
    rows = [
        *_size_rows(checks.conditions, entry),
        *_value_rows(
            checks.types,
            entry,
            on_a_gpu,
            once=entry == "python"
            and getattr(obj, "target", None) not in ("wasm", "opencl"),
        ),
        *_aliasing_rows(checks.written, len(checks.types) > 1, entry, on_a_gpu),
        *_bounds_rows(obj, entry, on_a_gpu),
        *_number_rows(obj),
    ]

    def check(arguments: Mapping[str, Any]) -> None:
        checks.check(arguments)
        for name, limits in _number_bounds(obj):
            _check_range(term.name, name, limits, arguments.get(name), obj)

    return CallAssumptions(term.name, entry, tuple(rows), check)


_NOT_IN_JS = "the .mjs module passes its arguments on as they are"
_NOT_ON_A_GPU = "loopty does not read arrays that are on the device"


def _size_rows(conditions: tuple[Any, ...], entry: str) -> list[Assumption]:
    rows = []
    for condition in conditions:
        if entry == "js":
            rows.append(Assumption(condition.text, "size", "promised", _NOT_IN_JS))
            continue
        why = check_size_condition(condition, entry=entry)
        rows.append(Assumption(condition.text, "size", "checked", why))
    return rows


def _value_rows(
    types: Mapping[str, Any], entry: str, on_a_gpu: bool, once: bool = False
) -> list[Assumption]:
    from loopty.ir.term import ArrType

    rows = []
    for name, typ in types.items():
        if not isinstance(typ, ArrType):
            if says := _says_values(name, typ):
                by, why = "checked", "tested"
                if entry == "js":
                    by, why = "promised", _NOT_IN_JS
                elif on_a_gpu or entry == "c":
                    by, why = "promised", "only sizes and arrays are checked here"
                rows.append(Assumption(says, "values", by, why))
            continue
        ragged = any(typ.ragged)
        says = [_says_values(f"every {name}[...]", typ.dtype)]
        if ragged:
            says.append(f"the rows of {name} start in order and have their lengths")
        by, why = "checked", "tested"
        if entry == "js":
            by, why = "promised", _NOT_IN_JS
        elif on_a_gpu:
            by, why = "promised", _NOT_ON_A_GPU
        elif entry == "c" and ragged:
            why = _C_REFUSES
        elif entry == "c" and _distinct(typ.dtype):
            why = "tested; an array of more than 512 entries is refused"
        elif once:
            why = (
                "tested; compile_c() checks an array once, "
                "or at every call with checking_once=False"
            )
        rows += [Assumption(each, "values", by, why) for each in says if each]
    return rows


def _aliasing_rows(
    written: frozenset[str], others: bool, entry: str, on_a_gpu: bool
) -> list[Assumption]:
    if not others:
        return []
    rows = []
    for name in sorted(written):
        says = f"{name} shares no storage with another argument"
        if entry == "js":
            row = Assumption(says, "aliasing", "proved", "each array is copied in")
        elif on_a_gpu:
            row = Assumption(says, "aliasing", "promised", _NOT_ON_A_GPU)
        elif entry == "c":
            why = "tested; interleaved arrays are refused too"
            row = Assumption(says, "aliasing", "checked", why)
        else:
            row = Assumption(says, "aliasing", "checked", "tested")
        rows.append(row)
    return rows


def _bounds_rows(obj: Any, entry: str, on_a_gpu: bool) -> list[Assumption]:
    from loopty.verify.decided import basis_of

    basis = basis_of(obj)
    rows = []
    for fact in basis.open:
        if fact.kind != "in-bounds":
            rows.append(
                Assumption(fact.statement, "bounds", "promised", "nobody decided it")
            )
        elif entry == "js":
            rows.append(Assumption(fact.statement, "bounds", "promised", _NOT_IN_JS))
        elif on_a_gpu:
            rows.append(
                Assumption(fact.statement, "bounds", "promised", _NOT_ON_A_GPU)
            )
        elif entry == "c" and not _has_bounds_check_c(obj):
            why = "the library has no bounds check in C for this kernel"
            rows.append(Assumption(fact.statement, "bounds", "promised", why))
        else:
            rows.append(Assumption(fact.statement, "bounds", "checked", "tested"))
    rows += [
        Assumption(fact.statement, "bounds", "promised", f"waived: {reason}")
        for fact, reason in basis.waived
    ]
    return rows


def _has_bounds_check_c(obj: Any) -> bool:
    """Whether a library exports ``<name>_loopty_bounds_check`` for ``obj``."""
    import warnings

    from loopty.backends.aot._bounds_c import emit_aot_bounds_check_c
    from loopty.backends.lir_lower import lower_schedule_to_lir
    from loopty.schedule import Schedule

    try:
        schedule = obj if isinstance(obj, Schedule) else Schedule(obj, target="c")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the rows say what is not proved
            lowered = lower_schedule_to_lir(schedule)
        return emit_aot_bounds_check_c(lowered) is not None
    except Exception:  # noqa: BLE001 - what cannot be shown stays a promise
        return False


# {{{ bounds of the numbers, which precision(bounds=...) and @kernel(bounds=...) take


@dataclass(frozen=True)
class _Range:
    """The numbers that an input may hold, and who said so."""

    low: float
    high: float
    smallest: float | None
    said_by: str


def _number_bounds(obj: Any) -> list[tuple[str, _Range]]:
    """Every stated range, by input. An input can have one from each source."""
    from loopty.verify.tolerance_claim import bounds_of

    origin = getattr(obj, "_origin_schedule", None)
    given = (
        getattr(obj, "_number_bounds", None)
        or getattr(origin, "_number_bounds", None)
        or {}
    )
    ranges = [
        (name, _Range(*bounds, "precision(bounds=...)"))
        for name, bounds in given.items()
    ]
    for name, (low, high) in (bounds_of(obj) or {}).items():
        if given.get(name, ())[:2] != (low, high):
            ranges.append((name, _Range(low, high, None, "@kernel(bounds=...)")))
    return ranges


def _number_rows(obj: Any) -> list[Assumption]:
    return [
        Assumption(
            _says_numbers(name, bounds, types_of=obj),
            "numbers",
            "promised",
            f"from {bounds.said_by}",
        )
        for name, bounds in _number_bounds(obj)
    ]


def _says_numbers(name: str, bounds: _Range, types_of: Any) -> str:
    from loopty.ir.term import ArrType

    typ = dict(_term_of(types_of).params).get(name)
    what = f"{name}[...]" if isinstance(typ, ArrType) else name
    says = (
        f"abs({what}) <= {bounds.high}"
        if bounds.low == -bounds.high
        else f"{bounds.low} <= {what} <= {bounds.high}"
    )
    if bounds.smallest is not None and not (bounds.low > 0 or bounds.high < 0):
        says += f", and abs({what}) >= {bounds.smallest} where it is not 0"
    return says


def _check_range(
    kernel: str, name: str, limits: _Range, value: Any, types_of: Any, where: str = ""
) -> None:
    """Refuse an input with a number outside the range that was stated for it."""
    import numpy as np

    says = _says_numbers(name, limits, types_of) + where
    if value is None:
        raise ValueError(
            f"{kernel} needs {says}, and the call does not give it, so it cannot be "
            "checked"
        )
    flat = np.asarray(_host(value)).reshape(-1)
    low, high, smallest = limits.low, limits.high, limits.smallest
    parts = (flat.real, flat.imag) if np.iscomplexobj(flat) else (flat,)
    if len(parts) > 1 and low == -high:
        parts = (*parts, abs(flat))
    for part in parts:
        # in 64 bits, or numpy rounds the limits to the type of the array; a NaN
        # satisfies no comparison, and is refused
        part = part.astype(np.float64)
        good = (part >= low) & (part <= high)
        if smallest is not None:
            good &= (part == 0) | (abs(part) >= smallest)
        if not good.all():
            at = int(np.flatnonzero(~good)[0])
            found = "the call has" if np.ndim(value) == 0 else f"entry {at} is"
            raise ValueError(f"{kernel} needs {says}, and {found} {flat[at]}")


# }}}
