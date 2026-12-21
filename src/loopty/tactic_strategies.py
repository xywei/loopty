"""Lanky ``TacticStrategy`` plugins for cubic mixed-radix indexing and identity sums.

Registered under the ``lanky.tactic_strategies`` entry-point group in
``pyproject.toml`` so :mod:`lanky` stays free of domain-specific tensor-index
and identity-matrix proof tactics:

* :class:`RadixTacticStrategy` (``name = "radix"``): integer bounds,
  coordinate recovery, and sum reindexing for cubic flattened arrays
  ``a + n * b + n**2 * c``.
* :class:`IdentitySumStrategy` (``name = "identity-sums"``): finite-sum
  rearrangement and contraction of factors whose rows form an identity matrix.

Zero heavy top-level imports: importing this module never pulls in ``numpy``,
``islpy``, ``loopy``, ``pyopencl``, ``pymbolic``, or ``lanky``.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any

__all__ = [
    "IdentitySumStrategy",
    "RadixTacticStrategy",
    "bounds_proof",
    "bounds_term",
    "decoded",
    "identity_sum_scripts",
    "packed",
    "power_base",
    "radix_scripts",
]


# {{{ 1. Cubic mixed-radix bounds, coordinate recovery, and sum reindexing


def power_base(expr: Any, exponent: int) -> Any | None:
    """Return ``Var`` base if ``expr`` is ``base ** exponent``."""
    import pymbolic.primitives as prim
    from lanky.terms import Var

    if (
        isinstance(expr, prim.Power)
        and type(expr.exponent) is int
        and expr.exponent == exponent
    ):
        return expr.base if isinstance(expr.base, Var) else None
    return None


def packed(expr: Any, base: Any) -> tuple[Any, Any, Any] | None:
    """Read ``a + n*b + n**2*c`` without relying on coordinate names."""
    import pymbolic.primitives as prim
    from lanky.terms import Var, structurally_equal

    addends = []
    todo = [expr]
    while todo:
        term = todo.pop()
        if isinstance(term, prim.Sum):
            todo.extend(term.children)
        else:
            addends.append(term)
    if len(addends) != 3:
        return None
    digits: dict[int, Any] = {}
    for term in addends:
        if isinstance(term, Var):
            degree, digit = 0, term
        elif isinstance(term, prim.Product) and len(term.children) == 2:
            lhs, rhs = term.children
            if structurally_equal(rhs, base) or structurally_equal(
                power_base(rhs, 2), base
            ):
                lhs, rhs = rhs, lhs
            if not isinstance(rhs, Var):
                return None
            if structurally_equal(lhs, base):
                degree, digit = 1, rhs
            elif structurally_equal(power_base(lhs, 2), base):
                degree, digit = 2, rhs
            else:
                return None
        else:
            return None
        if degree in digits:
            return None
        digits[degree] = digit
    return digits[0], digits[1], digits[2]


def decoded(expr: Any) -> tuple[Any, Any, int] | None:
    """The flattened value, base and coordinate of a cubic division or remainder."""
    import pymbolic.primitives as prim
    from lanky.terms import Var, structurally_equal

    if isinstance(expr, prim.FloorDiv):
        base = power_base(expr.denominator, 2)
        return (expr.numerator, base, 2) if base is not None else None
    if isinstance(expr, prim.Remainder) and isinstance(expr.denominator, Var):
        inner, base = expr.numerator, expr.denominator
        if isinstance(inner, prim.FloorDiv) and structurally_equal(
            inner.denominator, base
        ):
            return inner.numerator, base, 1
        return inner, base, 0
    return None


def bounds_term(kind: str) -> Any:
    """The domain certificate reused for each occurrence of the coordinate reading."""
    from lanky.prelude import Fin, Nat
    from lanky.terms import Forall, LogicalAnd, Var

    n, a, b, c, i = (Var(name) for name in "nabci")
    if kind == "packed":
        flat = a + n * b + n**2 * c
        checks = LogicalAnd(
            (
                flat >= 0,
                flat < n**3,
                flat % n == a,
                flat // n % n == b,
                flat // n**2 == c,
            )
        )
        binders: tuple[tuple[Any, Any], ...] = (
            (n, Nat),
            (a, Fin[n]),
            (b, Fin[n]),
            (c, Fin[n]),
        )
    else:
        coordinates = (i % n, i // n % n, i // n**2)
        checks = LogicalAnd(
            tuple((digit >= 0) & (digit < n) for digit in coordinates)
        )
        binders = ((n, Nat), (i, Fin[n**3]))
    return Forall(binders, checks)


def _walk(term: Any) -> Iterator[Any]:
    import pymbolic.primitives as prim
    from lanky.terms import init_args

    if isinstance(term, tuple | list):
        for item in term:
            yield from _walk(item)
    elif isinstance(term, prim.ExpressionNode):
        yield term
        yield from _walk(init_args(term))


_DIGITS = """\
have {name} (n a b c : ℤ) (ha : 0 ≤ a ∧ a < n) (hb : 0 ≤ b ∧ b < n)
    (hc : 0 ≤ c ∧ c < n) :
    0 ≤ a+n*b+n^2*c ∧ a+n*b+n^2*c < n^3 ∧
    _root_.Int.fmod (a+n*b+n^2*c) n = a ∧
    _root_.Int.fmod (_root_.Int.fdiv (a+n*b+n^2*c) n) n = b ∧
    _root_.Int.fdiv (a+n*b+n^2*c) (n^2) = c := by
  have hn : 0 < n := by omega
  have small0 : 0 ≤ a+n*b := by have := ha.1; have := hb.1; positivity
  have small : a+n*b < n^2 := by
    nlinarith [ha.2, mul_nonneg hn.le (show 0 ≤ n-b-1 by omega)]
  have whole0 : 0 ≤ a+n*b+n^2*c := by have := hc.1; positivity
  have whole : a+n*b+n^2*c < n^3 := by
    nlinarith [mul_nonneg (sq_nonneg n) (show 0 ≤ n-c-1 by omega)]
  refine ⟨whole0, whole, ?_, ?_, ?_⟩
  · rw [_root_.Int.fmod_eq_emod_of_nonneg _ hn.le,
        show a+n*b+n^2*c = a+n*(b+n*c) by ring,
        _root_.Int.add_mul_emod_self_left,
        _root_.Int.emod_eq_of_lt ha.1 ha.2]
  · rw [_root_.Int.fmod_eq_emod_of_nonneg _ hn.le,
        _root_.Int.fdiv_eq_ediv_of_nonneg _ hn.le,
        show a+n*b+n^2*c = a+n*(b+n*c) by ring,
        _root_.Int.add_mul_ediv_left _ _ hn.ne',
        _root_.Int.ediv_eq_zero_of_lt ha.1 ha.2, zero_add,
        _root_.Int.add_mul_emod_self_left,
        _root_.Int.emod_eq_of_lt hb.1 hb.2]
  · rw [_root_.Int.fdiv_eq_ediv_of_nonneg _ (sq_nonneg _),
        _root_.Int.add_mul_ediv_left _ _ (by positivity),
        _root_.Int.ediv_eq_zero_of_lt small0 small, zero_add]"""

_FLAT_SUM = """\
have {name} (n m : ℤ) (hn : 0 ≤ n) (f : ℤ → {scalar}) :
    (∑ i ∈ _root_.Finset.Ico 0 (n*m), f i) =
    ∑ a ∈ _root_.Finset.Ico 0 n, ∑ b ∈ _root_.Finset.Ico 0 m, f (a+n*b) := by
  symm
  rw [← _root_.Finset.sum_product']
  refine _root_.Finset.sum_nbij' (fun p : ℤ×ℤ => p.1+n*p.2)
    (fun i : ℤ => (i%n,i/n)) ?_ ?_ ?_ ?_ ?_
  · rintro ⟨a,b⟩ h
    simp only [_root_.Finset.mem_product, _root_.Finset.mem_Ico] at h ⊢
    obtain ⟨⟨ha0,ha⟩,⟨hb0,hb⟩⟩ := h
    exact ⟨by positivity, by nlinarith [mul_nonneg hn (show 0 ≤ m-b-1 by omega)]⟩
  · intro i hi
    simp only [_root_.Finset.mem_product, _root_.Finset.mem_Ico] at hi ⊢
    have hp : 0 < n := by
      by_contra h
      have hz : n=0 := by omega
      simp [hz] at hi
      omega
    exact ⟨⟨_root_.Int.emod_nonneg _ hp.ne', _root_.Int.emod_lt_of_pos _ hp⟩,
           _root_.Int.ediv_nonneg hi.1 hp.le,
           _root_.Int.ediv_lt_of_lt_mul hp (by simpa [mul_comm] using hi.2)⟩
  · rintro ⟨a,b⟩ h
    simp only [_root_.Finset.mem_product, _root_.Finset.mem_Ico] at h
    obtain ⟨⟨ha0,ha⟩,⟨hb0,hb⟩⟩ := h
    have hp : n ≠ 0 := by omega
    simp [_root_.Int.add_mul_ediv_left _ _ hp,
      _root_.Int.ediv_eq_zero_of_lt ha0 ha,
      _root_.Int.emod_eq_of_lt ha0 ha]
  · intro i hi
    exact _root_.Int.emod_add_mul_ediv i n
  · intro p hp
    rfl"""

_UNPACK = """\
have hp : 0 < n := by
  by_contra h
  have hz : n = 0 := by omega
  simp [hz] at h2
  omega
have hs : 0 < n^2 := by positivity
simp only [_root_.Int.fmod_eq_emod_of_nonneg _ hp.le,
  _root_.Int.fdiv_eq_ediv_of_nonneg _ hp.le,
  _root_.Int.fdiv_eq_ediv_of_nonneg _ hs.le]
refine ⟨⟨_root_.Int.emod_nonneg _ hp.ne',
  _root_.Int.emod_lt_of_pos _ hp⟩, ?_, ?_⟩
· exact ⟨_root_.Int.emod_nonneg _ hp.ne', _root_.Int.emod_lt_of_pos _ hp⟩
· exact ⟨_root_.Int.ediv_nonneg h1 hs.le,
    _root_.Int.ediv_lt_of_lt_mul hs (by nlinarith [h2])⟩"""


def bounds_proof(name: str) -> str | None:
    """Return the Lean side-condition proof script for cubic index bounds."""
    if name.endswith("_index_bounds_packed"):
        return _DIGITS.format(name="digits") + (
            "\nexact digits n a b c ⟨by omega, by omega⟩ "
            "⟨by omega, by omega⟩ ⟨by omega, by omega⟩"
        )
    return _UNPACK if name.endswith("_index_bounds_unpacked") else None


def _triples(expr: Any) -> list[tuple[Any, tuple[Any, Any, Any], Any]]:
    from lanky.terms import structurally_equal

    found: list[tuple[Any, tuple[Any, Any, Any], Any]] = []
    for node in _walk(expr):
        view = decoded(node)
        if view is None:
            continue
        index, base, _ = view
        coordinates = packed(index, base)
        if coordinates is not None:
            triple = (base, coordinates, index)
            if not any(structurally_equal(triple, other) for other in found):
                found.append(triple)
    return found


def _fresh(stem: str, used: set[str]) -> str:
    """Return a fresh identifier starting from ``stem`` not in ``used``, adding it."""
    name = stem
    index = 0
    while name in used:
        index += 1
        name = f"{stem}_{index}"
    used.add(name)
    return name


def _rewrite(triples: Any, used: set[str], lemma: str, statement: Any) -> list[str]:
    from lanky.lean import lean_identifier, render_term
    from lanky.terms import structurally_equal

    steps, rewrites = [], []
    for n, coords, original in triples:
        a, b, c = coords
        canonical = a + n * b + n**2 * c
        if not structurally_equal(original, canonical):
            order = _fresh("ordered", used)
            left, right = (
                render_term(
                    term, statement.types, mathlib=True, shadowed=statement.shadowed
                )
                for term in (original, canonical)
            )
            steps.append(f"have {order} : {left} = {right} := by ring")
            rewrites.append(order)
        fact = _fresh("coordinates", used)
        points = " ".join(lean_identifier(var.name) for var in (n, *coords))
        premise = " ⟨by omega, by omega⟩" * 3
        steps.append(f"have {fact} := {lemma} {points}{premise}")
        rewrites.extend((f"{fact}.2.2.1", f"{fact}.2.2.2.1", f"{fact}.2.2.2.2"))
    if rewrites:
        steps.append(f"simp only [{', '.join(rewrites)}]")
    return steps


def _box(expr: Any, base: Any) -> tuple[Any, ...] | None:
    from lanky.prelude import FinType
    from lanky.terms import Sum, structurally_equal

    points = []
    while isinstance(expr, Sum) and expr.guard is None:
        for var, domain in expr.binders:
            if not isinstance(domain, FinType) or not structurally_equal(
                domain.bound, base
            ):
                return None
            points.append(var)
        expr = expr.body
    if len(points) == 3 and len({v.name for v in points}) == 3:
        return tuple(points)
    return None


def _cube_sum(name: str, slab: str, scalar: str) -> str:
    return f"""\
have {name} (n : ℤ) (hn : 0 ≤ n) (f : ℤ → {scalar}) :
    (∑ i ∈ _root_.Finset.Ico 0 (n^3), f i) =
    ∑ a ∈ _root_.Finset.Ico 0 n, ∑ b ∈ _root_.Finset.Ico 0 n,
      ∑ c ∈ _root_.Finset.Ico 0 n, f (a+n*b+n^2*c) := by
  rw [show n^3 = n*(n*n) by ring, {slab} n (n*n) hn]
  refine _root_.Finset.sum_congr rfl fun a _ => ?_
  rw [{slab} n n hn (fun t => f (a+n*t))]
  refine _root_.Finset.sum_congr rfl fun b _ =>
    _root_.Finset.sum_congr rfl fun c _ => ?_
  congr 1
  ring"""


def radix_scripts(statement: Any) -> list[Any]:
    """Generate Lean proof scripts for cubic radix reindexing and digit recovery."""
    import pymbolic.primitives as prim
    from lanky import sums
    from lanky.induction import substitute
    from lanky.lean import lean_identifier, number_type, render_term
    from lanky.outline import Script
    from lanky.prelude import FinType
    from lanky.terms import Sum, Var

    goal = statement.goal_term
    if (
        not statement.mathlib
        or not isinstance(goal, prim.Comparison)
        or goal.operator != "=="
    ):
        return []
    used = (
        sums.mentioned(goal)
        | set(statement.types)
        | {name for name, _ in statement.hypotheses}
    )
    digits = _fresh("radixDigits", used)
    for flat, box, reverse in (
        (goal.left, goal.right, False),
        (goal.right, goal.left, True),
    ):
        if (
            not isinstance(flat, Sum)
            or flat.guard is not None
            or len(flat.binders) != 1
        ):
            continue
        index, domain = flat.binders[0]
        if not isinstance(domain, FinType):
            continue
        base = power_base(domain.bound, 3)
        points = _box(box, base) if base is not None else None
        if points is None:
            continue
        n = lean_identifier(base.name)
        slab, cube = _fresh("slabSum", used), _fresh("cubeSum", used)
        integer = statement.qualified("Int")
        scope = {**statement.types, index.name: domain}
        scalar = number_type(flat.body, scope, mathlib=True)
        fbody = render_term(
            flat.body, scope, mathlib=True, shadowed=statement.shadowed
        )
        cells = tuple(Var(_fresh("coord", used)) for _ in range(3))
        a, b, c = cells
        expanded = substitute(flat.body, {index.name: a + base * b + base**2 * c})
        inside = _triples(expanded)
        steps = [
            *(["symm"] if reverse else []),
            _FLAT_SUM.format(name=slab, scalar=scalar),
            _cube_sum(cube, slab, scalar),
            f"refine ({cube} {n} (by omega) "
            f"(fun {lean_identifier(index.name)} : {integer} => {fbody})).trans ?_",
        ]
        if inside:
            steps.append(_DIGITS.format(name=digits))
        congr = statement.qualified("Finset.sum_congr")
        mem_ico = statement.qualified("Finset.mem_Ico")
        for cell in cells:
            member, decoded_bound = _fresh("member", used), _fresh("bound", used)
            steps.extend(
                (
                    f"refine {congr} rfl fun {cell.name} {member} => ?_",
                    f"have {decoded_bound} := {mem_ico}.mp {member}",
                )
            )
        steps.extend(_rewrite(inside, used, digits, statement))
        steps.append("all_goals first | rfl | ring")
        return [
            Script(
                "\n".join(steps),
                "by the bijection between a flat index and three coordinates",
            )
        ]
    triples = _triples(goal)
    if not triples:
        return []
    steps = [
        _DIGITS.format(name=digits),
        *_rewrite(triples, used, digits, statement),
        "all_goals first | rfl | ring",
    ]
    return [
        Script(
            "\n".join(steps),
            "by recovering the three digits of a flattened coordinate",
        )
    ]


class RadixTacticStrategy:
    """``TacticStrategy`` for cubic mixed-radix index bounds and sum reindexing."""

    name = "radix"

    def scripts(self, statement: Any, /, *, refuting: bool = False) -> list[Any]:
        if refuting or not getattr(statement, "mathlib", False):
            return []
        return radix_scripts(statement)

    def check_domain(
        self, argument: Any, domain: Any, scope: Any
    ) -> tuple[str, Any] | None:
        from lanky.terms import structurally_equal

        base = power_base(domain.bound, 3)
        if base is not None:
            digits = packed(argument, base)
            if digits is not None and all(
                scope.declared_fin(digit, base) for digit in digits
            ):
                return ("index_bounds_packed", bounds_term("packed"))
            if scope.declared_fin(argument, domain.bound):
                return ("", None)
            return None
        view = decoded(argument)
        if view is None:
            return None
        index, base, _axis = view
        if not structurally_equal(base, domain.bound) or not scope.nonnegative(base):
            return None
        digits = packed(index, base)
        if digits is not None and all(
            scope.declared_fin(digit, base) for digit in digits
        ):
            return ("index_bounds_packed", bounds_term("packed"))
        if scope.declared_fin(index, base**3):
            return ("index_bounds_unpacked", bounds_term("unpacked"))
        return None

    def side_condition_proof(self, condition_name: str) -> str | None:
        return bounds_proof(condition_name)


# }}}


# {{{ 2. Finite-sum identity-matrix contraction


@dataclass(frozen=True)
class _Identity:
    diagonal: str
    off_diagonal: str
    row: Any
    column: Any
    domain: Any
    entry: Any

    def at(self, row: Any, column: Any) -> Any:
        from lanky.induction import substitute

        return substitute(
            self.entry, {self.row.name: row, self.column.name: column}
        )


def _identities(statement: Any) -> Iterator[_Identity]:
    """Read hypotheses asserting value one on and value zero off the diagonal."""
    import pymbolic.primitives as prim
    from lanky.induction import substitute
    from lanky.prelude import FinType
    from lanky.terms import Comparison, Forall, structurally_equal

    if len(statement.hypotheses) != len(statement.hypothesis_terms):
        return
    named = [
        (name, hypothesis)
        for (name, _), hypothesis in zip(
            statement.hypotheses, statement.hypothesis_terms, strict=True
        )
        if isinstance(hypothesis, Forall)
        and isinstance(hypothesis.body, prim.Comparison)
        and hypothesis.body.operator == "=="
    ]
    for off_name, off in named:
        if len(off.binders) != 2 or not structurally_equal(off.body.right, 0):
            continue
        (row, domain), (column, other) = off.binders
        if not isinstance(domain, FinType) or domain != other:
            continue
        if not structurally_equal(off.guard, Comparison(row, "!=", column)):
            continue
        for diag_name, diag in named:
            if len(diag.binders) != 1 or diag.guard is not None:
                continue
            ix, size = diag.binders[0]
            if size != domain or not structurally_equal(diag.body.right, 1):
                continue
            diagonal = substitute(off.body.left, {row.name: ix, column.name: ix})
            if structurally_equal(diag.body.left, diagonal):
                yield _Identity(
                    diag_name, off_name, row, column, domain, off.body.left
                )


def _contract(
    statement: Any,
    identity: _Identity,
    rows: tuple[Any, ...],
    expanded: Any,
    rearrange: str,
    used: set[str],
) -> Any:
    from lanky.lean import lean_identifier, number_type, render_term
    from lanky.outline import Script
    from lanky.terms import Var

    chosen = set(used) | {name for name, _ in statement.hypotheses}
    single, row, col, weight, low, high, member, other, pair = (
        _fresh(stem, chosen)
        for stem in (
            "single",
            "row",
            "col",
            "weight",
            "lo",
            "hi",
            "member",
            "other",
            "bounds",
        )
    )
    scope = {**statement.types, row: identity.domain, col: identity.domain}

    def text(term: Any, atomic: bool = False) -> str:
        return render_term(
            term, scope, mathlib=True, shadowed=statement.shadowed, atomic=atomic
        )

    bound = text(identity.domain.bound, atomic=True)
    entry = identity.at(Var(row), Var(col))
    scalar = number_type(entry, scope, mathlib=True)
    interval = f"{statement.qualified('Finset.Ico')} (0 : ℤ) {bound}"
    mem = statement.qualified("Finset.mem_Ico")
    diagonal, off = identity.diagonal, identity.off_diagonal
    steps = [
        f"have {single} ({row} : ℤ) ({low} : 0 ≤ {row}) ({high} : {row} < {bound}) "
        f"({weight} : ℤ → {scalar}) : (∑ {col} ∈ {interval}, {text(entry, True)} "
        f"* {weight} {col}) = {weight} {row} := by",
        f"  rw [{statement.qualified('Finset.sum_eq_single')} {row}]",
        f"  · rw [{diagonal} {row} {low} {high}, _root_.one_mul]",
        f"  · intro {col} {member} {other}",
        f"    have {pair} := {mem}.mp {member}",
        f"    rw [{off} {row} {low} {high} {col} {pair}.1 {pair}.2 "
        f"(_root_.Ne.symm {other})] <;> simp",
        f"  · intro {other}",
        f"    exact ({other} ({mem}.mpr ⟨{low}, {high}⟩)).elim",
        "calc",
        f"  _ = {text(expanded)} := by",
        *(f"    {line}" for line in rearrange.splitlines()),
        "  _ = _ := by",
    ]
    contractions = ", ".join(
        f"{single} {lean_identifier(v.name)} (by omega) (by omega)" for v in rows
    )
    steps.append(f"    rw [{contractions}]")
    return Script(
        "\n".join(steps),
        "by exchanging finite sums and keeping the identity's diagonal",
    )


def identity_sum_scripts(statement: Any, until: float | None = None) -> list[Any]:
    """Insert identity rows on the short side and reuse normal sum-exchange proof."""
    import pymbolic.primitives as prim
    from lanky import sums
    from lanky.induction import substitute
    try:
        from lanky.lean import sum_scripts
    except ImportError:
        from lanky.oracles.lean import sum_scripts
    from lanky.prelude import FinType
    from lanky.terms import Comparison, Sum, Var, free_variables

    goal = statement.goal_term
    if (
        not statement.mathlib
        or not isinstance(goal, prim.Comparison)
        or goal.operator != "=="
    ):
        return []
    for identity in _identities(statement):
        taken = (
            sums.mentioned(goal)
            | sums.mentioned(identity.entry)
            | set(statement.types)
        )
        left = sums.spread(goal.left, set(taken))
        right = sums.spread(goal.right, set(taken))
        entry = sums.spread(identity.entry, set(taken))
        if (
            left is None
            or right is None
            or entry is None
            or len(left.binders) > sums.MAX_SUMS
        ):
            continue
        count, remainder = divmod(
            len(left.binders) - len(right.binders), len(entry.binders) + 1
        )
        if count <= 0 or remainder:
            continue
        free = free_variables(goal.right)
        fixed = [
            Var(name)
            for name, domain in statement.types.items()
            if isinstance(domain, FinType)
            and domain == identity.domain
            and name in free
        ]
        cells = tuple(Var(_fresh("cell", taken)) for _ in range(count))
        for rows in combinations(fixed, count):
            if until is not None and time.monotonic() >= until:
                return []
            expanded = goal.right
            for row, cell in reversed(list(zip(rows, cells, strict=True))):
                weight = substitute(expanded, {row.name: cell})
                expanded = Sum(
                    ((cell, identity.domain),), identity.at(row, cell) * weight
                )
            rearranged = replace(
                statement, goal_term=Comparison(goal.left, "==", expanded)
            )
            scripts = sum_scripts(rearranged, until, products_only=True)
            if scripts:
                return [
                    _contract(statement, identity, rows, expanded, str(script), taken)
                    for script in scripts
                ]
    return []


class IdentitySumStrategy:
    """``TacticStrategy`` for contracting identity rows in finite tensor sums."""

    name = "identity-sums"

    def scripts(self, statement: Any, /, *, refuting: bool = False) -> list[Any]:
        if refuting or not getattr(statement, "mathlib", False):
            return []
        return identity_sum_scripts(statement)


# }}}
