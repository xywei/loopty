"""Domain construction, ragged bounds, assumptions, and widening helpers."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim

from loopty.backends.exprs import (
    ExpressionLowerer,
    _children,
    _converted,
    _names_in,
    _same_set,
)
from loopty.backends.targets import LoweringError
from loopty.ir.domain import Union
from loopty.ir.flow import (
    NonAffine,
    access_relation,
    bounds_dimension,
    counts_families,
    expr_text,
)
from loopty.ir.names import check_names, rename
from loopty.ir.term import (
    ArrType,
    FiberSelector,
    Reduction,
    Stmt,
    Term,
)
from loopty.verify.named import to_named_set

if TYPE_CHECKING:
    from loopy.symbolic import Reduction as LoopyReduction

    from loopty.backends.lower.builder import _Builder

def _said(term: Term, stmt_id: str) -> str:
    """A statement as a message names it: ``y[i] = x[i] (f.py:3)``."""
    from loopty.ir.handles import statement_names

    return statement_names(term)(stmt_id)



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
    """``domain`` with its set dimensions named exactly ``inames``."""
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
    """``domain`` with each parameter ``renaming`` names renamed."""
    params = set(_domain_params(domain))
    wanted = {old: new for old, new in renaming.items() if old in params}
    if not wanted:
        return domain
    return rename(domain, wanted, what="a nested sum's domain, its binders renamed")


def _without_loops_ignored(
    domain: isl.Set, nest: isl.Set, known: set[str] | frozenset[str]
) -> isl.Set:
    """``domain``, a sum's, with the loops its points do not depend on left out."""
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
    """Whether the kernel runs ``stmt`` over its loops, its guard a predicate."""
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


def _forget_params(domain: isl.Set, params: Sequence[str]) -> isl.Set:
    """Drop ``params`` from a set, existentially, then remove the dimensions."""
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
    """The ragged row lengths bounding ``stmt``, each with its row's position."""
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
    """Where each statement's domain is cut so that every loop is defined once."""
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


def _outer_part(domain: isl.Set, keep: int, exactly: bool = False) -> isl.Set:
    """``domain`` over its first ``keep`` dimensions: the loops outside the rest.

    It keeps the constraints on those loops alone, unless ``exactly`` is asked.
    """
    total = domain.dim(isl.dim_type.set)
    if keep >= total:
        return domain
    inner = total - keep
    if exactly:
        return domain.project_out(isl.dim_type.set, keep, inner)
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
    exactly: bool = False,
) -> list[isl.Set]:
    """The domains a statement contributes, one per stretch of its loop nest."""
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
        stretch = _outer_part(full, end + 1, exactly)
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
    """Drop constraints from ``inner`` already implied by ``outer_domains``, and r..."""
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
    """Detach independent inner domains only when an instruction branches the tree."""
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
    """Refuse a kernel in which two domains still define one loop."""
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


def _offset_dtype(target: str) -> np.dtype:
    """The type CSR ragged row offsets (``row_ptr``) are stored in.

    64-bit on C, OpenCL, and CUDA by default (#950) so ragged problems scale
    past ``2^31 - 1`` elements without wrapping; 32-bit on WebAssembly.
    """
    return np.dtype(np.int32 if target == "wasm" else np.int64)


def _count_dtype(target: str) -> np.dtype:
    """The type a row's length is kept in: a size's, as the target declares it."""
    return np.dtype(np.int32 if target == "wasm" else np.int64)


def _count_inits(
    term: Term, builder: _Builder, domains: Sequence[isl.Set]
) -> tuple[list[Any], dict[str, str], dict[str, frozenset[str]]]:
    """Instructions assigning the ragged bound parameters, their ids, and reads."""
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
                        within_inames_is_final=True,
                        temp_var_type=lp.Optional(_count_dtype(builder.target)),
                    )
                )
                ids[param] = insn_id
    from loopty.ir.trace import accesses_in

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
    """How many loops of a statement enclose the innermost loop ``param`` bounds."""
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
    """Refuse a row length that a loop inside its row would read stale."""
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
    """Can ``writer`` write a cell its own row's length is read from?"""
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



def _backend_domain(domain: isl.Set) -> Any:
    """``domain`` as loopy keeps a kernel's domain: one piece when it is convex."""
    if domain.n_basic_set() > 1:
        hull = domain.simple_hull().to_set()
        if hull.is_equal(domain):
            domain = hull
    return to_named_set(domain)


def _no_assumptions(domains: Sequence[isl.Set]) -> isl.BasicSet:
    """The kernel's first assumptions: none, over its parameters in a fixed order."""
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
    """What the sorts of the scalar parameters say about them, for loopy."""
    from loopty.ir.contract import sort_bound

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
            from lanky.terms import free_variables

            from loopty.ir import idx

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
    for condition in term.size_conditions:
        if condition.names <= declared:
            pieces.append(condition.constraint())
            names |= condition.names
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
    params = ", ".join(sorted(names))
    return isl.BasicSet(f"[{params}] -> {{ : {' and '.join(pieces)} }}")


def _bounding_box_hull(domain: isl.Set) -> isl.Set:
    """Intersect ``domain.simple_hull()`` with per-dimension min/max bounds."""
    box = isl.Set.from_basic_set(domain.simple_hull())
    n_set = domain.dim(isl.dim_type.set)
    for axis in range(n_set):
        try:
            lo = domain.dim_min(axis)
            hi = domain.dim_max(axis)
        except Exception:  # noqa: BLE001 - best-effort per-axis bound
            continue
        for pw_aff, is_lower in ((lo, True), (hi, False)):
            pieces = pw_aff.get_pieces()
            if len(pieces) != 1:
                continue
            _, aff = pieces[0]
            # Construct constraint: dim >= aff (or dim <= aff) on box's space.
            try:
                aff = aff.align_params(box.get_space())
                ls = isl.LocalSpace.from_space(box.get_space())
                c = isl.Constraint.inequality_alloc(ls)
                sign = 1 if is_lower else -1
                c = c.set_coefficient_val(isl.dim_type.set, axis, sign)
                c = c.set_constant_val(-sign * aff.get_constant_val())
                for p in range(aff.dim(isl.dim_type.param)):
                    coeff = aff.get_coefficient_val(isl.dim_type.param, p)
                    if not coeff.is_zero():
                        pname = aff.get_dim_name(isl.dim_type.param, p)
                        ppos = box.find_dim_by_name(isl.dim_type.param, pname)
                        if ppos >= 0:
                            c = c.set_coefficient_val(
                                isl.dim_type.param, ppos, -sign * coeff
                            )
                box = box.add_constraint(c)
            except Exception:  # noqa: BLE001 - non-affine or div piece
                continue
    return box


def _single_basic_set_hull(union: isl.Set) -> isl.Set:
    """Over-approximate ``union`` by one convex piece without exponential hull blowup.

    ``isl.Set.convex_hull()`` uses exact dual-representation vertex enumeration,
    which can blow up or hang in ``islpy 2026.1`` on banded / sliding-window
    parameterized domains (#805). ``simple_hull()`` is polynomial-time and always
    produces a sound single-``BasicSet`` superset; every instruction whose own
    domain is narrower is predicated back to its exact domain by
    :func:`_restore_narrower_domains`. When ``simple_hull()`` loses boundedness on
    a bounded union, we fall back to a quota-guarded ``convex_hull()`` and then
    per-dimension bounding-box constraints.
    """
    if union.n_basic_set() <= 1:
        return union
    hull = isl.Set.from_basic_set(union.simple_hull())
    if hull.n_basic_set() == 1 and (hull.is_bounded() or not union.is_bounded()):
        return hull
    from loopty.verify.isl_quota import IslQuotaExceeded, isl_quota

    try:
        with isl_quota(
            max_ops=200_000, objects=(union,), label="_merge_domains.convex_hull"
        ):
            convex = isl.Set.from_basic_set(union.convex_hull())
        if convex.n_basic_set() == 1 and (
            convex.is_bounded() or not union.is_bounded()
        ):
            return convex
    except IslQuotaExceeded:
        pass
    box = _bounding_box_hull(union)
    if box.n_basic_set() == 1 and union.is_subset(box):
        return box
    return hull


def _merge_domains(domains: Sequence[isl.Set]) -> list[isl.Set]:
    """One domain per tuple of inames, because loopy defines each iname once."""
    groups: list[tuple[tuple[str, ...], list[isl.Set]]] = []
    for domain in domains:
        names = tuple(domain.get_var_names(isl.dim_type.set))
        for group_names, group_domains in groups:
            if group_names == names:
                group_domains.append(domain)
                break
        else:
            groups.append((names, [domain]))

    merged: list[isl.Set] = []
    for names, group_domains in groups:
        if len(group_domains) == 1:
            merged.append(group_domains[0])
            continue
        acc = group_domains[0]
        extras: list[isl.Set] = []
        changed = False
        for domain in group_domains[1:]:
            try:
                left = acc.align_params(domain.get_space())
                right = domain.align_params(acc.get_space())
            except Exception:  # pragma: no cover - isl declines to align
                extras.append(domain)
                continue
            if left.is_equal(right):
                continue
            acc = left.union(right)
            changed = True
        if changed:
            union = acc.coalesce()
            if union.n_basic_set() > 1:
                union = _single_basic_set_hull(union)
            if union.n_basic_set() > 1:  # pragma: no cover - a hull is one piece
                raise LoweringError(
                    f"two domains over {names} that do not merge into one: "
                    f"{group_domains[0]} and {group_domains[-1]}. loopy gives "
                    "an iname a single domain, so the two loops need different "
                    "inames."
                )
            acc = union
        merged.append(acc)
        merged.extend(extras)
    return merged


def _bounded(merged: Sequence[isl.Set], exact: Sequence[isl.Set]) -> list[isl.Set]:
    """``merged`` with bounds for the loops the merge has left without one.

    A guard such as ``i == 0`` turns the bound ``i < n`` into ``0 < n``, which names
    no loop, so :func:`_outer_part` leaves it out. The hull of ``i == 0`` for every
    ``n`` and of ``0 <= i < n`` has no upper bound. With ``0 < n`` it has.
    """
    out = []
    for domain in merged:
        if not domain.is_bounded():
            names = domain.get_var_names(isl.dim_type.set)
            same = [d for d in exact if d.get_var_names(isl.dim_type.set) == names]
            if same:
                (domain,) = _merge_domains(same)
        out.append(domain)
    return out


def _nest_domains(domains: Sequence[isl.Set]) -> list[isl.Set]:
    """The domains in the order loopy reads their nesting from."""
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


def _outer_param_context(prior: Sequence[isl.Set], target: isl.Set) -> isl.Set:
    """Enclosing parameter constraints on ``target`` from outer domains ``prior``."""
    tparams = set(target.get_var_names(isl.dim_type.param))
    ctx = isl.Set.universe(target.get_space())
    outer_names: set[str] = set()
    for od in prior:
        snames = list(od.get_var_names(isl.dim_type.set))
        outer_names.update(snames)
        if not (set(snames) & tparams):
            continue
        cur = od
        for pos in range(len(snames) - 1, -1, -1):
            if snames[pos] not in tparams:
                cur = cur.project_out(isl.dim_type.set, pos, 1)
            else:
                cur = cur.move_dims(
                    isl.dim_type.param,
                    cur.dim(isl.dim_type.param),
                    isl.dim_type.set,
                    pos,
                    1,
                )
        cparams = list(cur.get_var_names(isl.dim_type.param))
        for pos in range(len(cparams) - 1, -1, -1):
            if cparams[pos] not in tparams:
                cur = cur.project_out(isl.dim_type.param, pos, 1)
        ctx = ctx.intersect_params(cur.params().align_params(target.get_space()))
    # Keep pure parameter constraints on ``target`` that do not involve outer inames.
    pure = target.params()
    pure_params = list(pure.get_var_names(isl.dim_type.param))
    for pos in range(len(pure_params) - 1, -1, -1):
        if pure_params[pos] in outer_names:
            pure = pure.project_out(isl.dim_type.param, pos, 1)
    ctx = ctx.intersect_params(pure.align_params(target.get_space()))
    return ctx


def _widen_outer_guarded_domains(
    merged: Sequence[isl.Set],
    insns: Sequence[Any],
    own_domains: Mapping[str, Sequence[isl.Set]],
    unguarded_domains: Mapping[tuple[str, ...], Sequence[isl.Set]],
    ragged_params: Collection[str],
) -> list[isl.Set]:
    """Leave outer-only guards out of inner loop domains when statements test them.

    When an inner loop's isl domain holds a guard on an outer loop alone (such as
    ``i <= 1`` or ``i == 0``), unrolling the outer loop can leave one unrolled lane
    with no points in the inner loop; loopy's ``pw_aff_to_pw_aff_implemented_by_expr``
    then raises ``IndexError`` on the empty piecewise-affine bound (#924).

    Widening the inner domain to its unguarded loop bounds — only when every
    instruction running inside it has its own domain tracked and can be predicated
    back to its exact domain by :func:`_restore_narrower_domains` — preserves exact
    semantics while keeping every unrolled lane's inner loop bounds well-defined.
    """
    if len(merged) < 2:
        return list(merged)
    ragged = set(ragged_params)
    out = list(merged)
    outer_inames: set[str] = set()
    for idx, dom in enumerate(out):
        names = tuple(dom.get_var_names(isl.dim_type.set))
        name_set = set(names)
        params = set(dom.get_var_names(isl.dim_type.param))
        if not (params & outer_inames) or (params & ragged) or dom.is_empty():
            outer_inames |= name_set
            continue
        users = [
            insn
            for insn in insns
            if (set(insn.within_inames) | set(insn.reduction_inames())) & name_set
        ]
        # Every instruction touching these inames must be tracked in ``own_domains``
        # over ``names`` so ``_restore_narrower_domains`` predicates each one back
        # to its exact domain.
        if not users or not all(
            insn.id in own_domains
            and any(
                tuple(d.get_var_names(isl.dim_type.set)) == names
                for d in own_domains[insn.id]
            )
            for insn in users
        ):
            outer_inames |= name_set
            continue

        outer_ctx = _outer_param_context(out[:idx], dom)
        candidates: list[isl.Set] = []
        raw_unguarded = unguarded_domains.get(names)
        if raw_unguarded:
            try:
                merged_unguarded = _merge_domains(raw_unguarded)
                if len(merged_unguarded) == 1:
                    candidates.append(merged_unguarded[0])
            except LoweringError:
                pass
        dropped = dom.drop_constraints_not_involving_dims(
            isl.dim_type.set, 0, dom.dim(isl.dim_type.set)
        ).intersect(outer_ctx)
        candidates.append(dropped)

        dom_params = dom.params()
        chosen: isl.Set | None = None
        for cand in candidates:
            if cand.n_basic_set() != 1 or not cand.is_bounded():
                continue
            try:
                dom_a = dom.align_params(cand.get_space())
                cand_a = cand.align_params(dom.get_space())
            except Exception:  # noqa: BLE001
                continue
            if not dom_a.is_subset(cand_a) or cand_a.is_equal(dom_a):
                continue
            # Only widen when the candidate actually relaxes outer-parameter
            # constraints (never widen pure inner-loop bounds needlessly).
            cand_params = cand_a.params()
            dp_a = dom_params.align_params(cand_params.get_space())
            cp_a = cand_params.align_params(dp_a.get_space())
            if cp_a.is_subset(dp_a):
                continue
            # Verify that every user instruction's narrowing predicate is
            # expressible as a loopy condition before accepting the widening.
            by_names = {names: cand}
            try:
                for insn in users:
                    _narrowing_predicates(insn.id, own_domains[insn.id], by_names)
            except LoweringError:
                continue
            chosen = cand
            break

        if chosen is not None:
            out[idx] = chosen
        outer_inames |= name_set
    return out


def _restore_narrower_domains(
    insns: Sequence[Any],
    own_domains: Mapping[str, Sequence[isl.Set]],
    merged: Sequence[isl.Set],
) -> list[Any]:
    """Predicate every instruction whose domain :func:`_merge_domains` widened."""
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
            out.append(prim.Comparison(0, ">", 0))
            continue
        extra = narrow.gist(wide)
        if extra.plain_is_universe():  # pragma: no cover - is_equal caught this
            continue
        try:
            from loopty.verify.isl_bridge import set_to_cond_expr

            out.append(set_to_cond_expr(extra))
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

