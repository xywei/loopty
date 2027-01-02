"""One kernel of a verdict: what it assumes, what is proved, and what is not."""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from loopty.backends.verdict.record import (
    EVERY_CALL,
    NOBODY,
    ONCE,
    THROUGH_LOOPTY,
    canonical,
)

__all__ = ["Checks", "Parts", "described", "plain_flag", "plain_text"]


@dataclass(frozen=True)
class Checks:
    """Who checks each kind of condition when the built code runs."""

    #: ``require(...)`` in the kernel.
    requires: str = NOBODY
    #: ``.assume(...)`` on the schedule.
    assumes: str = NOBODY
    #: The values of index arrays and the offsets of rows; by argument where a
    #: build checks some of them only.
    values: str | Mapping[str, str] = NOBODY
    #: The accesses nobody could decide.
    accesses: str = NOBODY
    #: Shapes and element types of the arguments.
    arguments: str = NOBODY
    #: That no written array shares memory with another.
    overlap: str = NOBODY
    #: The symmetry of a matrix that ``fold_symmetric`` halved.
    symmetry: str = NOBODY

    @classmethod
    def all_by(cls, who: str) -> Checks:
        return cls(who, who, who, who, who, who)

    def of_values(self, name: str) -> str:
        if isinstance(self.values, str):
            return self.values
        return self.values.get(name, NOBODY)


# {{{ what an object holds


@dataclass(frozen=True)
class Parts:
    """The term, conditions, facts and steps behind a kernel or a schedule."""

    source: Any
    term: Any
    assumptions: tuple[Any, ...]
    waivers: Mapping[str, str]
    #: The code below the term, where a schedule was lowered to it.
    low: Any = None
    steps: tuple[str, ...] = ()
    settings: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, source: Any) -> Parts:
        """Read ``source``: a kernel, a program, a schedule, a term or LIR."""
        from loopty.backends.verdict.record import VerdictError
        from loopty.ir.term import Term

        # Not getattr: a kernel answers an unknown name with one of its loops.
        held = getattr(source, "__dict__", {})
        kind = type(source).__name__
        low = source if kind in ("LIRKernel", "LIRSchedule") else None
        low = held.get("_lir_schedule") or low
        origin = held.get("_origin_schedule")
        of = source if origin is None else origin
        first = getattr(of, "__dict__", {})
        if isinstance(of, Term):
            term = of
        elif low is of:
            term = None
        else:
            # A kernel that was not traced yet keeps None there.
            term = first.get("_term") or getattr(of, "term", None)
        if term is not None and not isinstance(term, Term):
            term = None
        if term is None and low is None:
            raise VerdictError(
                f"a verdict needs a kernel, a schedule, or what loopty compiled from "
                f"one, and {kind} is none of them"
            )
        steps = [*first.get("_step_texts", ())]
        steps += [
            f"{each.transform}({each.target})" for each in getattr(low, "history", ())
        ]
        settings = {
            "target": str(held.get("_target") or first.get("_target") or ""),
            "sizes": {k: int(v) for k, v in (first.get("_sizes") or {}).items()},
            "layouts": {k: str(v) for k, v in (first.get("_layouts") or {}).items()},
            "hints": [
                str(getattr(hint, "name", hint))
                for hint in (*first.get("_quirks", ()), *held.get("_quirks", ()))
            ],
            "flush subnormals": str(held.get("_ftz_mode", "off")),
        }
        return cls(
            source=of,
            term=term,
            assumptions=tuple(
                held.get("_assumptions") or first.get("_assumptions") or ()
            ),
            waivers={**(first.get("_waivers") or {}), **(held.get("_waivers") or {})},
            low=low,
            steps=tuple(plain_text(step) for step in steps),
            settings=settings,
        )

    @property
    def low_kernel(self) -> Any:
        """The LIR kernel, whether or not it has a schedule."""
        if self.low is None or type(self.low).__name__ == "LIRKernel":
            return self.low
        return self.low.kernel

    @property
    def name(self) -> str:
        return str(self.term.name if self.term is not None else self.low_kernel.name)


# }}}


# {{{ text that is the same in every process and folder

_AT_LINE = re.compile(r"([^\s:()]+)@\d+")
_IN_FILE = re.compile(r" ?\((?:[^()\s]+\.py|<[^<>]*>):\d+\)")
_LINE = re.compile(r"[\w./\\~+-]+\.py:\d+")
_FOLDERS = re.compile(r"(?<![\w.:/])(?:[A-Za-z]:)?(?:[/\\][\w.+~@-]+){2,}")
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def stable_id(identifier: str) -> str:
    """``identifier`` without the module and the line its kernel stands at.

    ``in-bounds:spmv.row@12:S0:read:x`` becomes ``in-bounds:row:S0:read:x``, so that
    a line added above the kernel does not make a new fact.
    """
    return _AT_LINE.sub(lambda found: found[1].rsplit(".", 1)[-1], identifier)


def plain_text(text: Any) -> str:
    """``text`` on one line, without line numbers, folders and addresses."""
    said = _LINE.sub("the source", _IN_FILE.sub("", str(text)))
    said = _ADDRESS.sub("", said)
    said = _FOLDERS.sub(lambda found: re.split(r"[/\\]", found[0])[-1], said)
    return " ".join(said.split())


def plain_flag(flag: Any) -> str:
    """A flag of a compiler without the folder it names: ``-I/home/me/inc``."""
    begin = re.match(r"-[A-Za-z]+(?=[/\\])", str(flag))
    at = begin.end() if begin else 0
    return str(flag)[:at] + plain_text(str(flag)[at:])


class _NoDigest(Exception):
    """A value whose content cannot be named."""


#: Fields that say where something is written, and not what it is.
_PLACES = frozenset({"where", "made_at", "text", "spelled"})


def _content(value: Any) -> Any:
    """``value`` as lists and text that name its content in every process."""
    import numpy as np

    if value is None or isinstance(value, bool | int | float | complex | str | bytes):
        return [type(value).__name__, repr(value)]
    if isinstance(value, np.generic | np.dtype):
        return [type(value).__name__, str(value)]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise _NoDigest(type(value).__name__)
        raw = np.ascontiguousarray(value)
        return [str(raw.dtype), list(raw.shape), hashlib.sha256(raw).hexdigest()]
    if isinstance(value, tuple | list):
        return [_content(each) for each in value]
    if isinstance(value, set | frozenset):
        return sorted((_content(each) for each in value), key=canonical)
    if isinstance(value, Mapping):
        pairs = [[_content(key), _content(one)] for key, one in value.items()]
        return sorted(pairs, key=canonical)
    kind = type(value)
    name = f"{kind.__module__}.{kind.__qualname__}"
    if kind.__module__.startswith("islpy"):
        return [name, str(value)]
    if name == "loopty.ir.table.Table":
        return [name, _content(value._index_sort), _content(value._values)]
    if name == "functools.partial":
        return [name, *map(_content, (value.func, value.args, value.keywords))]
    if isinstance(value, type):
        return [value.__module__, value.__qualname__]
    if callable(value) and hasattr(value, "__qualname__"):
        # The name of a function of someone else does not say what it computes.
        module = (value.__module__ or "builtins").partition(".")[0]
        if module not in ("builtins", "loopty", "math", "numpy") or (
            "<" in value.__qualname__
        ):
            raise _NoDigest(value.__qualname__)
        return [module, value.__qualname__]
    if dataclasses.is_dataclass(value):
        return [name] + [
            [each.name, _content(getattr(value, each.name, None))]
            for each in dataclasses.fields(value)
            if each.name not in _PLACES
        ]
    made_of = getattr(value, "__getinitargs__", None)
    if callable(made_of):
        return [name, *map(_content, made_of())]
    raise _NoDigest(name)


def _digest(value: Any) -> str | None:
    """A SHA-256 of the content of ``value``, or ``None`` where it has no name."""
    try:
        return hashlib.sha256(canonical(_content(value)).encode()).hexdigest()
    except (_NoDigest, RecursionError):
        return None


# }}}


# {{{ the facts


def _all_facts(parts: Parts) -> list[Any]:
    """The facts of the kernel, and those of the steps of its schedule."""
    from loopty.verify.decided import DecidedFact, known_facts, why_not

    if parts.term is None:
        return []
    try:
        found = list(known_facts(parts.term, parts.assumptions))
    except Exception as exc:  # noqa: BLE001 - said as an undecided fact
        found = [
            DecidedFact(
                id=f"facts:{parts.term.name}",
                kind="facts",
                statement=f"the facts of {parts.term.name} can be stated",
                provenance=why_not(exc),
                owner=parts.term.name,
            )
        ]
    if "_step_texts" in getattr(parts.source, "__dict__", {}):
        found += parts.source.facts()
    else:
        from loopty.verify.tolerance_claim import claim_facts

        found += claim_facts(parts.source)
    return list({fact.id: fact for fact in found}.values())


def _tier(fact: Any, heuristic: bool) -> str:
    from lanky.ledger import Status

    if fact.status is Status.ASSUMED:
        return "undecided"
    if fact.status is Status.DECIDED and heuristic:
        return "decided (heuristic)"
    return str(fact.status.value)


def _condition_id(condition: str) -> str:
    return f"assume:{condition}"


def _why(fact: Any) -> str:
    from loopty.verify.decided import as_decided

    said = as_decided(fact).undecided
    if said is not None:
        return plain_text(said)
    reason = fact.provenance.get("reason") or fact.provenance.get("witness") or ""
    return plain_text(reason)


@dataclass
class _Found:
    """The facts of a kernel, sorted into the lists of a verdict."""

    facts: list[dict[str, Any]] = field(default_factory=list)
    not_proved: list[dict[str, Any]] = field(default_factory=list)
    places: dict[str, str] = field(default_factory=dict)
    axioms: set[str] = field(default_factory=set)
    lean: set[str] = field(default_factory=set)


def _sorted_facts(parts: Parts, checks: Checks) -> _Found:
    from lanky.ledger import Ledger

    from loopty.verify.decided import _INFORMATION, Outcome, as_decided, basis_of

    out = _Found()
    rows = _all_facts(parts)
    ledger = Ledger(rows)
    # Two kernels of one file may differ by their line only, so a name that is
    # taken gets a number. The order of the facts is that of the source.
    names: dict[str, str] = {}
    taken: set[str] = set()
    for fact in rows:
        said = fact.provenance.get("condition") if fact.kind == "assumption" else None
        name = _condition_id(said) if said else stable_id(fact.id)
        if not said:
            first, count = name, 1
            while name in taken:
                count += 1
                name = f"{first}#{count}"
            taken.add(name)
        names[fact.id] = name
    needed: set[str] = set()
    accepted = dict(parts.waivers)
    if rows and parts.term is not None:
        basis = basis_of(parts.source)
        # basis_of reads the facts of the kernel. Those of the steps are the rest.
        needed = {fact.id for fact in basis.open} | {
            fact.id for fact in rows
            if fact.id.startswith("cast:") and fact.kind not in _INFORMATION
        }
        for fact, reason in basis.waived:
            needed.add(fact.id)
            accepted[fact.id] = reason
    for fact in rows:
        if fact.kind == "assumption" and fact.provenance.get("condition"):
            continue
        name = names[fact.id]
        tier = _tier(fact, fact.is_heuristic)
        under = {
            names.get(each, stable_id(each)) for each in ledger.support(fact).under
        }
        out.facts.append({
            "id": name,
            "text": plain_text(fact.statement),
            "tier": tier,
            "by": str(fact.decided_by or ""),
            "under": sorted(under - {name}),
        })
        if fact.where:
            out.places[name] = plain_place(fact.where)
        out.axioms |= {str(each) for each in fact.provenance.get("axioms") or ()}
        if fact.provenance.get("lean_version"):
            out.lean.add(plain_text(fact.provenance["lean_version"]))
        outcome = as_decided(fact).outcome
        if outcome is Outcome.PROVED:
            continue
        entry = {
            "id": name,
            "text": plain_text(fact.statement),
            "outcome": tier,
            "why": _why(fact),
            "needed": fact.id in needed,
        }
        if fact.kind == "in-bounds" and outcome is Outcome.UNDECIDED:
            entry["checked_by"] = checks.accesses
        if fact.id in accepted and outcome is not Outcome.REFUTED:
            entry["accepted"] = plain_text(accepted[fact.id])
        out.not_proved.append(entry)
    _steps_below(parts, out)
    return out


#: What a step on the lower code rests on, by its label: how strong that is, and
#: who says so.
_LABELS: Mapping[str, tuple[str, str]] = {
    "ISL-decided": ("decided", "isl"),
    "structural-checked": ("decided", "structure"),
    "readback-checked": ("decided", "readback"),
    "numerically tested": ("tested", "samples"),
}


def _steps_below(parts: Parts, out: _Found) -> None:
    """The steps taken on the lower code, each with the label it was given."""
    from loopty.schedule.certificate.certify import LEAN_PROVED

    labels = {**_LABELS, LEAN_PROVED: ("certified", "lean")}
    for count, step in enumerate(getattr(parts.low, "history", ())):
        said = f"{step.transform}({step.target})"
        name = f"step:{parts.name}:{count}:{said}"
        tier, who = labels.get(step.evidence, ("undecided", ""))
        text = f"{said} keeps what the code computes"
        out.facts.append(
            {"id": name, "text": text, "tier": tier, "by": who, "under": []}
        )
        if tier in ("undecided", "tested"):
            entry = {
                "id": name,
                "text": text,
                "outcome": tier,
                "why": plain_text(step.details or step.evidence),
                "needed": True,
            }
            if step.waiver:
                entry["accepted"] = plain_text(step.waiver)
            out.not_proved.append(entry)
    if parts.term is None:
        name = f"facts:{parts.name}"
        text = f"{parts.name} reads and writes in bounds and in order"
        out.facts.append(
            {"id": name, "text": text, "tier": "undecided", "by": "", "under": []}
        )
        out.not_proved.append({
            "id": name,
            "text": text,
            "outcome": "undecided",
            "why": "it was given as lower code, without the kernel it came from",
            "needed": True,
        })


def plain_place(where: str) -> str:
    """``where`` with the file's name and not its folder."""
    return re.split(r"[/\\]", where)[-1]


# }}}


# {{{ what it assumes, and what it calls


def _assumes(parts: Parts, checks: Checks) -> list[dict[str, Any]]:
    """Every condition the facts hold under, and who checks it."""
    from loopty.backends.device_contract import CallContract
    from loopty.ir.size_conditions import assumed
    from loopty.ir.term import ArrType

    out: list[dict[str, Any]] = []
    if parts.term is None:
        return out
    stated = {condition.text for condition in parts.term.size_conditions}
    for condition in assumed(parts.term, parts.assumptions):
        required = condition.text in stated
        entry = {
            "id": _condition_id(condition.text),
            "text": f"{condition.text}, which "
            + ("the kernel requires" if required else "the schedule assumes"),
            "condition": condition.text,
            "checked_by": checks.requires if required else checks.assumes,
        }
        try:
            entry["isl"] = condition.constraint()
        except Exception:  # noqa: BLE001 - a condition isl has no text for
            pass
        out.append(entry)
    types = dict(parts.term.params)
    contract = CallContract(types)
    for name, typ in types.items():
        said = contract.properties(name)
        if said:
            out.append({
                "id": f"values:{name}",
                "text": f"the values of {name} are {' and '.join(said)}",
                "condition": f"{name} : {plain_text(getattr(typ, 'dtype', typ))}",
                "checked_by": checks.of_values(name),
            })
    for guard in getattr(parts.source, "__dict__", {}).get("_symmetry_guards") or ():
        out.append({
            "id": f"symmetry:{guard.matrix_name}",
            "text": f"{guard.matrix_name} has the symmetry {guard.parity!r}, within "
            f"{guard.rtol if guard.rtol is not None else 'the default tolerance'}",
            "condition": f"{guard.matrix_name} is {guard.parity}",
            "checked_by": checks.symmetry,
        })
    out += _tolerance_takes(parts.source)
    arrays = [name for name, typ in types.items() if isinstance(typ, ArrType)]
    if len(arrays) > 1 and any(s.assignee.array in arrays for s in parts.term.stmts):
        out.append({
            "id": "overlap",
            "text": "no array that is written overlaps another",
            "condition": "no overlap",
            "checked_by": checks.overlap,
        })
    if arrays:
        out.append({
            "id": "arguments",
            "text": "the arrays have their declared shapes and element types",
            "condition": "shapes and element types",
            "checked_by": checks.arguments,
        })
    return out


def _tolerance_takes(source: Any) -> Iterable[dict[str, Any]]:
    """What the claim of ``@kernel(within=..., tie_margin=...)`` takes as given."""
    from loopty.verify.tolerance_claim import bounds_of, has_claim

    if not has_claim(source):
        return
    for name, (low, high) in (bounds_of(source) or {}).items():
        yield {
            "id": f"range:{name}",
            "text": f"the values of {name} are finite and in [{low:g}, {high:g}], for "
            "which the kernel states its tolerance",
            "condition": f"{low!r} <= {name} <= {high!r}",
            "checked_by": NOBODY,
        }
    yield {
        "id": "rounding",
        "text": "each operation rounds as its standard says, on which the tolerance of "
        "the kernel rests",
        "condition": "standard rounding",
        "checked_by": NOBODY,
    }


#: Calls that become operators or moves in every target, and no call of a library.
_INLINE = frozenset({
    "abs", "as_stated", "as_traced", "bit_and", "bit_or", "bit_xor", "cast", "conj",
    "if", "imag", "integer_power", "int_pow", "ipow", "let", "lshift", "max", "min",
    "real", "rshift", "where",
})


def _term_calls(term: Any) -> Iterable[str]:
    from loopty.ir.expr import CALL_TYPES, POWER_TYPES
    from loopty.ir.visitor import walk_expr

    for stmt in term.stmts:
        for expr in (stmt.expr, stmt.guard, *stmt.assignee.indices, *stmt.lets):
            if expr is None:
                continue
            for node in walk_expr(expr):
                if isinstance(node, CALL_TYPES):
                    yield str(getattr(node.function, "name", node.function))
                elif isinstance(node, POWER_TYPES) and not isinstance(
                    node.exponent, int
                ):
                    yield "pow"


def _low_calls(value: Any) -> Iterable[str]:
    """The pure functions LIR calls, wherever they stand."""
    if isinstance(value, tuple | list):
        for each in value:
            yield from _low_calls(each)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        if type(value).__name__ == "LIRForeignCall":
            yield from _low_calls(value.args)
            return
        if type(value).__name__ == "LIRCall":
            yield value.func
        for each in dataclasses.fields(value):
            yield from _low_calls(getattr(value, each.name))


def _calls(parts: Parts) -> list[dict[str, Any]]:
    """The functions of other libraries the code calls, each trusted as it is."""
    from loopty.ir.library import _REGISTRY

    names = set(_term_calls(parts.term)) if parts.term is not None else set()
    out = {}
    low = parts.low_kernel
    if low is not None:
        from loopty.ir.lir._foreign_c import collect_foreign_calls

        callees = tuple(getattr(parts.low, "callees", ()))
        names |= set(_low_calls(low.body))
        for callee in callees:
            names |= set(_low_calls(callee.body))
        for call in collect_foreign_calls(low, callees):
            entry = {
                "name": str(call.spec.c_symbol),
                "kind": "foreign function",
                "library": plain_text(
                    call.spec.library_link_flag
                    or call.spec.library_dlopen_path
                    or call.spec.library_kind
                ),
            }
            if call.spec.external_module_sha256:
                entry["sha256"] = call.spec.external_module_sha256
            out[entry["name"]] = entry
    # A @library function may have the name of one of these.
    for name in names - (_INLINE - set(_REGISTRY)):
        known = _REGISTRY.get(name)
        if known is None:
            out.setdefault(name, {"name": name, "kind": "math function"})
        else:
            out.setdefault(name, {
                "name": name,
                "kind": "library function",
                "within": known.within,
                "sha256": known.identity,
            })
    return [out[name] for name in sorted(out)]


# }}}


def described(
    source: Any,
    checks: Checks,
    *,
    name: str | None = None,
    templates: Iterable[str] = (),
) -> tuple[dict[str, Any], _Found]:
    """The entry of ``source`` in a verdict, and what else its facts say."""
    parts = Parts.of(source)
    found = _sorted_facts(parts, checks)
    kernel = _digest(parts.term if parts.term is not None else parts.low_kernel)
    conditions = _assumes(parts, checks)
    low = None if parts.low is None else _digest(parts.low_kernel)
    chosen = [kernel, low, parts.steps, dict(parts.settings),
              [each["condition"] for each in conditions]]
    entry = {
        "name": name or parts.name,
        "steps": list(parts.steps),
        "kernel_sha256": kernel,
        "schedule_sha256": None if kernel is None else _digest(chosen),
        "assumes": sorted(conditions, key=lambda each: each["id"]),
        "not_proved": sorted(found.not_proved, key=lambda each: each["id"]),
        "facts": sorted(found.facts, key=lambda each: each["id"]),
        "templates": [{"name": each} for each in sorted(set(templates))],
        "calls": _calls(parts),
    }
    return entry, found


#: For a build whose every call goes through loopty.
CALLED_BY_LOOPTY = Checks.all_by(EVERY_CALL)
#: For a library that other programs can call too.
ALSO_CALLED_FROM_C = Checks.all_by(THROUGH_LOOPTY)


def checked_once(once: Iterable[str], names: Iterable[str], who: str) -> dict[str, str]:
    """Who checks the values of each of ``names``, where ``once`` are checked once."""
    first = frozenset(once)
    return {name: ONCE if name in first else who for name in names}
