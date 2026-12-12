"""Compare read-only array subscripts on one statement's active domain."""

from __future__ import annotations

from dataclasses import dataclass

import islpy as isl
import pymbolic.primitives as prim
from lanky.terms import Comparison, render

from loopty import flow
from loopty.domain import linear
from loopty.hypotheses import structural_key
from loopty.oracle import _sample_full
from loopty.term import ArrType, Stmt, Term
from loopty.unfolding import _Sections


@dataclass(frozen=True)
class ReadComparison:
    """A differing instance has a witness. Unsupported questions have a reason."""

    equal: bool
    reason: str = ""
    witness: dict[str, int] | None = None


def compare_reads(
    term: Term, stmt: Stmt, left: prim.Subscript, right: prim.Subscript
) -> ReadComparison:
    """Do both reads reach the same cell for every active instance?

    Only an input with no writer has one version everywhere. Restrict indices
    to integer affine expressions in this statement's loops. In particular,
    never equate two widened access relations from non-affine subscripts.
    This result applies only inside the given statement, under its guard.
    """
    if not any(s is stmt for s in term.stmts) or stmt.unnarrowed:
        return ReadComparison(False, "need the term's exact statement domain")
    if not all(
        isinstance(read, prim.Subscript) and isinstance(read.aggregate, prim.Variable)
        for read in (left, right)
    ):
        return ReadComparison(False, "need two direct array reads")
    name = left.aggregate.name
    if name != right.aggregate.name:
        return ReadComparison(False, "different arrays")
    array = dict(term.params).get(name)
    if (
        not isinstance(array, ArrType)
        or any(array.ragged)
        or array.domain is not None
        or any(s.assignee.array == name for s in term.stmts)
    ):
        return ReadComparison(False, "need one read-only dense input")

    domain = stmt.domain
    if (
        tuple(domain.get_var_names(isl.dim_type.set)) != stmt.inames
        or domain.is_empty()
    ):
        return ReadComparison(False, "need a nonempty domain over the named loops")

    try:
        cells = flow.cell_set(array, reflections=term.reflections)
        relations = []
        for read in (left, right):
            indices = read.index_tuple
            if len(indices) != array.ndim:
                return ReadComparison(False, "wrong number of indices")
            if not all(map(linear, indices)) or not flow._names_in(indices).issubset(
                stmt.inames
            ):
                return ReadComparison(False, "need affine indices in these loops")
            relation = flow.access_relation(stmt.inames, domain, indices)
            if not relation.is_single_valued() or not relation.domain().is_equal(
                domain
            ):
                return ReadComparison(False, "need a single cell on every instance")
            if not relation.range().is_subset(cells):
                return ReadComparison(False, "cannot establish in-bounds reads")
            relations.append(relation)

        # Both maps are total functions on the same domain. Subtracting the
        # second graph leaves precisely the instances with different outputs.
        bad = relations[0].subtract(relations[1]).domain()
        sample = _sample_full(bad)
    except (flow.NonAffine, isl.Error):
        return ReadComparison(False, "isl cannot represent these accesses")
    if sample is None:
        return ReadComparison(True)
    point, parameters = sample
    witness = {**parameters, **dict(zip(stmt.inames, point, strict=True))}
    return ReadComparison(False, "different cells", witness)


class ScopedSections(_Sections):
    """Record source index equations for repeated scalar bindings."""

    def __init__(self, term, stmt, scalars, equations, refused):
        super().__init__(set(), set(scalars), frozenset())
        self.term = term
        self.stmt = stmt
        self.equations = equations
        self.refused = refused

    def match(self, pattern, target, sigma, bound):
        if super().match(pattern, target, sigma, bound):
            return True
        if (
            bound
            or not isinstance(pattern, prim.Variable)
            or pattern.name not in self.scalars
            or not isinstance(target, prim.Subscript)
        ):
            return False
        previous = sigma.get(pattern.name)
        if not isinstance(previous, prim.Subscript):
            return False
        result = compare_reads(self.term, self.stmt, previous, target)
        if not result.equal:
            if result.witness is not None and not self.refused:
                point = ", ".join(f"{k}={v}" for k, v in result.witness.items())
                self.refused.append(
                    f"{render(previous)} and {render(target)} read different cells "
                    f"at {point}"
                )
            return False
        self.equations.extend(
            Comparison(a, "==", b)
            for a, b in zip(previous.index_tuple, target.index_tuple, strict=True)
            if structural_key(a) != structural_key(b)
        )
        return True
