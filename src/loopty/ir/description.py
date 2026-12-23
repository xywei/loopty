"""loopty's own description of a set it hands isl, kept on the set."""

from __future__ import annotations

import dataclasses
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pymbolic.primitives as prim
from lanky.terms import (
    Add,
    Comparison,
    FloorDiv,
    LogicalAnd,
    LogicalOr,
    Product,
    Remainder,
    Var,
)

__all__ = [
    "Description",
    "Disjunct",
    "MapText",
    "Unstatable",
    "conjunction",
    "describe",
    "described_by_isl",
    "description_of",
    "disjunction",
    "fast_init_args",
    "map_text",
    "map_text_of",
    "parse",
    "substitute",
    "variables_in",
]

#: The attribute an isl set carries its description under.
_ATTRIBUTE = "_loopty_description"


class Unstatable(ValueError):
    """A fact loopty cannot state for Lean from its own description, and why."""


@dataclass(frozen=True)
class Disjunct:
    """One conjunction of a set's text: its constraints and non-negative parameters."""

    constraints: tuple[str, ...]
    nonneg: tuple[str, ...] = ()


@dataclass(frozen=True)
class Description:
    """A set as loopty wrote it for isl; see the module docstring."""

    dims: tuple[str, ...]
    disjuncts: tuple[Disjunct, ...]
    names: tuple[str, ...] = ()
    reflected: tuple[tuple[str, Any], ...] = ()
    renamings: tuple[tuple[tuple[str, Any], ...], ...] = field(default=())
    # A selected row can guard the existence of a whole axis without changing
    # either of its bounds. Remember which loop reads its selector.
    fibers: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.names:
            object.__setattr__(self, "names", tuple(self.dims))
        if len(self.names) != len(self.dims):
            raise ValueError(f"{len(self.names)} names for {len(self.dims)} dimensions")

    # {{{ derived descriptions

    def renamed(
        self, names: Mapping[str, str], exprs: Mapping[str, Any]
    ) -> Description:
        """This set after a call's renaming: names to names, parameters to expressions.
        """
        mapping: dict[str, Any] = {old: Var(new) for old, new in names.items()}
        mapping.update(exprs)
        keyed = tuple(sorted(mapping.items(), key=lambda item: item[0]))
        return replace(
            self, renamings=(*self.renamings, keyed),
            fibers=tuple((names.get(name, name), axis) for name, axis in self.fibers),
        )

    def without_selector(self, name: str) -> Description:
        """The domain that reads a selector, before its value restricts the row."""
        original = name
        for keyed in reversed(self.renamings):
            original = next(
                (old for old, value in keyed
                 if isinstance(value, prim.Variable) and value.name == original),
                original,
            )
        return replace(self, disjuncts=tuple(
            Disjunct(
                tuple(test for test in part.constraints
                      if original not in _names(test)),
                tuple(item for item in part.nonneg if item != original),
            )
            for part in self.disjuncts
        ))

    def outside(self, keep: int) -> Description:
        """The set over its first ``keep`` dimensions, whatever the loops inside do."""
        if keep >= len(self.dims):
            return self
        inner = set(self.dims[keep:])
        disjuncts = tuple(
            Disjunct(
                tuple(
                    text
                    for text in disjunct.constraints
                    if not (_names(text) & inner)
                ),
                disjunct.nonneg,
            )
            for disjunct in self.disjuncts
        )
        return replace(
            self,
            dims=self.dims[:keep],
            names=self.names[:keep],
            disjuncts=disjuncts,
            fibers=tuple((name, axis) for name, axis in self.fibers if axis < keep),
        )

    # }}}

    # {{{ reading it back

    def predicate(
        self, coords: Sequence[Any], others: Mapping[str, Any] | None = None
    ) -> Any:
        """The set as a lanky proposition: that ``coords`` is one of its points."""
        if len(coords) != len(self.dims):
            raise Unstatable(
                f"{len(coords)} coordinates for a set of {len(self.dims)} dimensions"
            )
        # placeholders called like nothing the set, its renamings or what is
        # put in for it mention, so that none stands for a name of the kernel
        taken: set[str] = set(self.dims) | set(self.names)
        for disjunct in self.disjuncts:
            for text in disjunct.constraints:
                taken |= _names(text)
            taken |= set(disjunct.nonneg)
        taken |= _variables(tuple(expr for _, expr in self.reflected))
        for keyed in self.renamings:
            taken |= {old for old, _ in keyed}
            taken |= _variables(tuple(new for _, new in keyed))
        if others:
            taken |= set(others) | _variables(tuple(others.values()))
        taken |= _variables(tuple(coords))
        stem = "__loopty_dim"
        while any(name.startswith(stem) for name in taken):
            stem += "_"
        placeholders = {dim: Var(f"{stem}{k}") for k, dim in enumerate(self.dims)}
        by_name = {
            name: placeholders[dim]
            for name, dim in zip(self.names, self.dims, strict=True)
        }
        reflected = dict(self.reflected)

        def resolve(name: str) -> Any:
            if name in placeholders:
                return placeholders[name]
            if name in reflected:
                return substitute(reflected[name], by_name)
            return Var(name)

        pieces = []
        for disjunct in self.disjuncts:
            parts = [parse(text, resolve) for text in disjunct.constraints]
            parts += [Comparison(resolve(name), ">=", 0) for name in disjunct.nonneg]
            pieces.append(conjunction(parts))
        out = disjunction(pieces)
        for keyed in self.renamings:
            out = substitute(out, dict(keyed))
        if others:
            out = substitute(out, dict(others))
        values = {
            placeholder.name: coord
            for placeholder, coord in zip(placeholders.values(), coords, strict=True)
        }
        return substitute(out, values)

    # }}}


def substitute(expr: Any, mapping: Mapping[str, Any]) -> Any:
    """``expr`` with every variable named in ``mapping`` replaced, by name."""
    if not mapping:
        return expr
    if isinstance(expr, prim.Variable):
        return mapping.get(expr.name, expr)
    if isinstance(expr, prim.ExpressionNode):
        args = init_args(expr)
        new = tuple(substitute(arg, mapping) for arg in args)
        if all(old is changed for old, changed in zip(args, new, strict=True)):
            return expr
        return type(expr)(*new)
    if isinstance(expr, tuple):
        return tuple(substitute(item, mapping) for item in expr)
    return expr


@dataclass(frozen=True)
class MapText:
    """A step's map as loopy's checker was given it: loops in, loops out, constraints.
    """

    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    constraints: tuple[str, ...]
    stems: tuple[str, str] = ("a", "b")

    def part(self, inputs: Sequence[str], outputs: Sequence[str]) -> MapText | None:
        """The original conjuncts on these coordinates, if they describe the projection.
        """
        from pymbolic.mapper.evaluator import EvaluationMapper

        evaluate = EvaluationMapper({})
        renaming: dict[str, str] = {}
        discarded: set[str] = set()
        for stem, full, kept in zip(
            self.stems, (self.inputs, self.outputs), (inputs, outputs), strict=True
        ):
            for index, name in enumerate(full):
                token = f"{stem}{index}"
                if name in kept:
                    renaming[token] = f"{stem}{kept.index(name)}"
                else:
                    discarded.add(token)
        constraints: list[str] = []
        try:
            for constraint in self.constraints:
                names = _names(constraint)
                if names & discarded:
                    if names - discarded or not evaluate(
                        parse(constraint, lambda _: 0)
                    ):
                        return None
                else:
                    constraints.append(
                        " ".join(
                            renaming.get(token, token) for token in _tokens(constraint)
                        )
                    )
        except Unstatable:
            return None
        return MapText(tuple(inputs), tuple(outputs), tuple(constraints), self.stems)

    def relation(self, before: Mapping[str, Any], after: Mapping[str, Any]) -> Any:
        """The map as a proposition: the loops ``before`` go to the loops ``after``."""
        into, out_of = self.stems
        table = {f"{into}{k}": before[name] for k, name in enumerate(self.inputs)}
        table |= {f"{out_of}{k}": after[name] for k, name in enumerate(self.outputs)}

        def resolve(name: str) -> Any:
            return table.get(name, Var(name))

        return conjunction([parse(text, resolve) for text in self.constraints])


def map_text(text: str) -> dict[str | None, MapText]:
    """The maps of an isl map's text, by the statement each names (``None`` for none).
    """
    body = text.strip()
    head = re.match(r"^\[[^\]]*\]\s*->\s*", body)
    if head:
        body = body[head.end() :]
    if not (body.startswith("{") and body.endswith("}")):
        raise Unstatable(f"not the text of a map: {text}")
    # the names the coordinates are written with, apart from every name of
    # the text: a size called a0 stays the size (Codex)
    names = set(re.findall(r"[A-Za-z_][A-Za-z_0-9']*", text))
    into = _fresh_stem("a", names)
    out_of = _fresh_stem("b", names | {into})
    found_pieces: dict[str | None, list[MapText]] = {}
    for piece in body[1:-1].split(";"):
        found = re.match(
            r"^\s*([A-Za-z_][A-Za-z_0-9]*)?\s*\[([^\]]*)\]\s*->\s*\[([^\]]*)\]\s*"
            r"(?::(.*))?$",
            piece.strip(),
            re.S,
        )
        if not found:
            raise Unstatable(f"cannot read the map piece {piece.strip()!r}")
        name = found.group(1)
        ins = tuple(x.strip() for x in found.group(2).split(",") if x.strip())
        outs = tuple(x.strip() for x in found.group(3).split(",") if x.strip())
        pattern = r"[A-Za-z_][A-Za-z_0-9']*"
        if not all(re.fullmatch(pattern, x) for x in (*ins, *outs)):
            raise Unstatable(f"a map piece whose loops are not all names: {piece!r}")
        table = {x: f"{into}{k}" for k, x in enumerate(ins)}
        written = (found.group(4) or "").strip()
        constraints: list[str] = []
        for k, x in enumerate(outs):
            if x in table:
                constraints.append(f"{out_of}{k} = {table[x]}")
        renamed = {**table, **{x: f"{out_of}{k}" for k, x in enumerate(outs)}}
        if written:
            words = []
            for token in _tokens(written):
                words.append(renamed.get(token, token))
            constraints.append(" ".join(words))
        found_pieces.setdefault(name, []).append(
            MapText(ins, outs, tuple(constraints), (into, out_of))
        )
    out: dict[str | None, MapText] = {}
    for name, pieces in found_pieces.items():
        first = pieces[0]
        if len(pieces) == 1:
            out[name] = first
            continue
        if any((p.inputs, p.outputs) != (first.inputs, first.outputs) for p in pieces):
            raise Unstatable(
                f"the pieces of the map of {name or 'every statement'} name its loops "
                "differently"
            )
        either = " or ".join(
            "(" + (" and ".join(f"({c})" for c in p.constraints) or "0 = 0") + ")"
            for p in pieces
        )
        out[name] = MapText(first.inputs, first.outputs, (either,), first.stems)
    return out


def _fresh_stem(stem: str, names: set[str]) -> str:
    """``stem``, or ``stem_``, ``stem__``, ...: one no ``stem<k>`` of ``names`` uses."""
    while any(re.fullmatch(re.escape(stem) + r"\d+", name) for name in names):
        stem += "_"
    return stem


_INIT_GETTERS: dict[type, Callable[[Any], tuple[Any, ...]]] = {}


def fast_init_args(expr: Any) -> tuple[Any, ...]:
    """Cached equivalent of ``lanky.terms.init_args(expr)`` using C attrgetter."""
    cls = type(expr)
    getter = _INIT_GETTERS.get(cls)
    if getter is None:
        if dataclasses.is_dataclass(cls):
            names = tuple(f.name for f in dataclasses.fields(cls))
            if not names:
                getter = lambda _e: ()  # noqa: E731
            elif len(names) == 1:
                g = operator.attrgetter(names[0])
                getter = lambda e, _g=g: (_g(e),)  # noqa: E731
            else:
                getter = operator.attrgetter(*names)
        else:
            getter = lambda e: tuple(e.__getinitargs__())  # noqa: E731
        _INIT_GETTERS[cls] = getter
    return getter(expr)


init_args = fast_init_args


def variables_in(expr: Any) -> set[str]:
    """Every variable name occurring in a pymbolic/lanky term or sequence."""
    out: set[str] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, prim.Variable):
            out.add(node.name)
        elif isinstance(node, prim.ExpressionNode):
            stack.extend(fast_init_args(node))
        elif isinstance(node, tuple | list):
            stack.extend(node)
    return out


_variables = variables_in


def map_text_of(obj: Any) -> MapText | None:
    """The text loopty kept on the isl map ``obj``, or ``None`` for one isl computed."""
    found = getattr(obj, _ATTRIBUTE, None)
    return found if isinstance(found, MapText) else None


def describe(obj: Any, description: Description | MapText) -> Any:
    """Keep ``description`` on the isl set or map ``obj``, and return ``obj``."""
    try:
        setattr(obj, _ATTRIBUTE, description)
    except (AttributeError, TypeError):  # pragma: no cover - an isl without __dict__
        pass
    return obj


def description_of(obj: Any) -> Description | None:
    """The description loopty kept on ``obj``, or ``None`` for a set isl computed."""
    found = getattr(obj, _ATTRIBUTE, None)
    return found if isinstance(found, Description) else None


def described_by_isl(domain: Any) -> Description:
    """A set isl computed, described by isl's own text of it, with the bounds isl finds.
    """
    import islpy as isl

    dims = tuple(domain.get_var_names(isl.dim_type.set))
    pieces = [_isl_constraints(basic) for basic in domain.coalesce().get_basic_sets()]
    extra: list[str] = []
    for position, name in enumerate(dims):
        at_least = isl.Set(
            f"[{', '.join(domain.get_var_names(isl.dim_type.param))}] -> "
            f"{{ [{', '.join(dims)}] : {name} >= 0 }}"
        ).align_params(domain.get_space())
        if domain.is_subset(at_least.align_params(domain.get_space())):
            extra.append(f"0 <= {name}")
        try:
            largest = domain.dim_max(position).get_pieces()
        except Exception:  # noqa: BLE001 - no bound isl gives, none added
            continue
        if len(largest) != 1:
            continue
        found = re.search(r"\{\s*\[(.*)\]\s*(?::[^\]]*)?\}", str(largest[0][1]))
        if found:
            extra.append(f"{name} <= {found.group(1)}")
    disjuncts = tuple(Disjunct(tuple([*found, *extra])) for found in pieces)
    for disjunct in disjuncts:
        for text in disjunct.constraints:
            parse(text)
    read_back = _as_isl(domain, disjuncts)
    if not read_back.is_equal(domain):
        raise Unstatable(
            f"loopty reads isl's text of {domain} as a set isl does not find equal "
            f"to it: {read_back}"
        )
    return Description(dims=dims, disjuncts=disjuncts)


def _isl_constraints(basic: Any) -> list[str]:
    """The constraints of one piece of a set, as isl writes them."""
    text = str(basic)
    inner = text.split("{", 1)[1].rsplit("}", 1)[0].strip()
    head, _, body = inner.partition(":")
    if "exists" in body:
        raise Unstatable(
            f"isl states {text} with an existential, which loopty's reader of a "
            "set does not take"
        )
    constraints = [
        item.strip() for item in head.strip().strip("[]").split(",") if "=" in item
    ]
    constraints += [part.strip() for part in re.split(r"\band\b", body) if part.strip()]
    return constraints


def _as_isl(domain: Any, disjuncts: Sequence[Disjunct]) -> Any:
    """The set ``disjuncts`` say, over ``domain``'s space, as isl reads that text."""
    import islpy as isl

    params = ", ".join(domain.get_var_names(isl.dim_type.param))
    dims = ", ".join(domain.get_var_names(isl.dim_type.set))
    name = domain.get_tuple_name() or ""
    pieces = [
        "(" + " and ".join(disjunct.constraints or ("0 = 0",)) + ")"
        for disjunct in disjuncts
    ]
    body = " or ".join(pieces) if pieces else "1 = 0"
    found = isl.Set(f"[{params}] -> {{ {name}[{dims}] : {body} }}")
    return found.align_params(domain.get_space())


def conjunction(parts: Sequence[Any]) -> Any:
    """``a & b & ...`` as one term; ``True`` for none."""
    parts = [part for part in parts if part is not True]
    if not parts:
        return True
    if len(parts) == 1:
        return parts[0]
    return LogicalAnd(tuple(parts))


def disjunction(parts: Sequence[Any]) -> Any:
    """``a | b | ...`` as one term; ``False`` for none."""
    parts = [part for part in parts if part is not False]
    if not parts:
        return False
    if len(parts) == 1:
        return parts[0]
    return LogicalOr(tuple(parts))


# {{{ reading isl's syntax, as loopty writes it

_TOKEN = re.compile(
    r"\s*(<=|>=|==|!=|=|<|>|\+|-|\*|%|/|\(|\)|,|[A-Za-z_][A-Za-z_0-9']*|\d+)"
)
_RELATIONS = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "=": "==", "==": "=="}
_WORDS = frozenset(
    {"and", "or", "not", "mod", "floord", "floor", "exists", "min", "max"}
)


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    position = 0
    text = text.strip()
    while position < len(text):
        found = _TOKEN.match(text, position)
        if not found or found.end() == position:
            raise Unstatable(f"cannot read {text[position:]!r} in {text!r}")
        out.append(found.group(1))
        position = found.end()
    return out


def _names(text: str) -> set[str]:
    """The names a constraint mentions."""
    return {
        token
        for token in _tokens(text)
        if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9']*", token) and token not in _WORDS
    }


class _Reader:
    """A recursive descent over one constraint, building lanky terms."""

    def __init__(self, text: str, resolve: Any) -> None:
        self.text = text
        self.tokens = _tokens(text)
        self.position = 0
        self.resolve = resolve

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self, wanted: str | None = None) -> str:
        token = self.peek()
        if token is None or (wanted is not None and token != wanted):
            raise Unstatable(f"expected {wanted or 'more'} in {self.text!r}")
        self.position += 1
        return token

    def done(self) -> None:
        if self.peek() is not None:
            rest = " ".join(self.tokens[self.position :])
            raise Unstatable(f"cannot read {rest!r} in {self.text!r}")

    # propositions

    def disjunction(self) -> Any:
        parts = [self.conjunction()]
        while self.peek() == "or":
            self.take()
            parts.append(self.conjunction())
        return disjunction(parts)

    def conjunction(self) -> Any:
        parts = [self.atom()]
        while self.peek() == "and":
            self.take()
            parts.append(self.atom())
        return conjunction(parts)

    def atom(self) -> Any:
        if self.peek() in ("not", "exists"):
            raise Unstatable(f"{self.peek()!r} in {self.text!r}")
        if self.peek() == "(":
            # a bracketed proposition, or the bracketed expression of a comparison
            saved = self.position
            self.take("(")
            try:
                inner = self.disjunction()
                self.take(")")
                if self.peek() not in _RELATIONS:
                    return inner
            except Unstatable:
                pass
            self.position = saved
        return self.comparison()

    def comparison(self) -> Any:
        left = self.expression()
        parts = []
        while self.peek() in _RELATIONS:
            operator = _RELATIONS[self.take()]
            right = self.expression()
            parts.append(Comparison(left, operator, right))
            left = right
        if not parts:
            raise Unstatable(f"{self.text!r} is not a comparison")
        return conjunction(parts)

    # expressions

    def expression(self) -> Any:
        terms = [self.term()]
        while self.peek() in ("+", "-"):
            sign = self.take()
            term = self.term()
            terms.append(term if sign == "+" else _negated(term))
        return terms[0] if len(terms) == 1 else Add(tuple(terms))

    def term(self) -> Any:
        out = self.factor()
        while self.peek() in ("*", "%", "mod") or self._implicit(out):
            # isl writes a multiple as 2 i as well as 2 * i
            operator = "*" if self._implicit(out) else self.take()
            right = self.factor()
            if operator == "*":
                if not (isinstance(out, int) or isinstance(right, int)):
                    raise Unstatable(f"a product of two unknowns in {self.text!r}")
                out = Product((out, right))
            else:
                if not (isinstance(right, int) and right > 0):
                    raise Unstatable(f"a remainder by {right} in {self.text!r}")
                out = Remainder(out, right)
        return out

    def _implicit(self, left: Any) -> bool:
        """Whether a number is followed by what it multiplies: ``2 i``, ``2 (i)``."""
        token = self.peek()
        if not isinstance(left, int) or token is None:
            return False
        if token in ("(", "floord", "floor"):
            return True
        named = re.fullmatch(r"[A-Za-z_][A-Za-z_0-9']*", token) is not None
        return named and token not in _WORDS

    def factor(self) -> Any:
        token = self.peek()
        if token is None:
            raise Unstatable(f"{self.text!r} ends early")
        if token == "floor":
            # isl's floor(e / k), the same as floord(e, k)
            self.take()
            self.take("(")
            numerator = self.expression()
            self.take("/")
            denominator = self.factor()
            self.take(")")
            if not (isinstance(denominator, int) and denominator > 0):
                raise Unstatable(f"floor by {denominator} in {self.text!r}")
            return FloorDiv(numerator, denominator)
        if token == "(":
            self.take()
            inner = self.expression()
            self.take(")")
            return inner
        if token == "-":
            self.take()
            inner = self.factor()
            return -inner if isinstance(inner, int) else _negated(inner)
        if token == "floord":
            self.take()
            self.take("(")
            numerator = self.expression()
            self.take(",")
            denominator = self.expression()
            self.take(")")
            if not (isinstance(denominator, int) and denominator > 0):
                raise Unstatable(f"floord by {denominator} in {self.text!r}")
            return FloorDiv(numerator, denominator)
        if token.isdigit():
            self.take()
            return int(token)
        if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9']*", token) and token not in _WORDS:
            self.take()
            return self.resolve(token)
        raise Unstatable(f"cannot read {token!r} in {self.text!r}")


def _negated(term: Any) -> Any:
    """``-term``, as a product by ``-1`` (what pymbolic builds for a difference)."""
    if isinstance(term, int):
        return -term
    return Product((-1, term))


def parse(text: str, resolve: Any = Var) -> Any:
    """One constraint of loopty's isl text as a lanky proposition."""
    reader = _Reader(text, resolve)
    out = reader.disjunction()
    reader.done()
    return out


# }}}
