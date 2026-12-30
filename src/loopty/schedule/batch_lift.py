"""First-class batch-axis lifting for single-RHS kernels and schedules.

Lifts any single-RHS :class:`~loopty.ir.kernel.Kernel` or
:class:`~loopty.schedule.Schedule` (such as a MATVEC or tensor contraction) by a
new batch axis ``axis_name: Fin[size_sym]`` in either ``"trailing"``
(``[..., K]``) or ``"leading"`` (``[K, ...]``) layout, keeping invariant
operator/matrix arrays unbatched so matrix loads are shared across all ``K``
right-hand sides.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.term import Term
    from loopty.schedule import Schedule

__all__ = [
    "BatchMeta",
    "BatchedKernel",
    "TermKernel",
    "batch_kernel",
    "batch_schedule",
]


@dataclass(frozen=True)
class BatchMeta:
    """Metadata recorded on a batch-lifted kernel or schedule."""

    axis_name: str
    size_sym: str | int
    layout: str
    shared_arrays: frozenset[str]
    batched_arrays: frozenset[str]
    fact: Any = None


class TermKernel:
    """Lightweight :class:`~loopty.ir.term.Term`-backed kernel compatible with Schedule.

    Exposes the handle surface (``k.i``, ``k.loops``, ``k.arrays``, ``k.sizes``),
    :attr:`term`, :meth:`trace`, and :meth:`batch` so transformed kernels drop
    cleanly into :class:`~loopty.schedule.Schedule` and
    :class:`~loopty.pipeline.Pipeline`.
    """

    def __init__(
        self,
        term: Term,
        *,
        origin: Any = None,
        qualname: str | None = None,
        where: str | None = None,
        module: str | None = None,
    ) -> None:
        self._term: Term = term
        self._origin: Any = origin
        self.__name__: str = term.name
        self._base_name: str = term.name
        self.qualname: str = qualname or term.name
        self.where: str = (
            where
            if where is not None
            else (term.where or getattr(origin, "where", "<transformed>:1"))
        )
        self.module: str = (
            module if module is not None else getattr(origin, "module", "")
        )
        self.path: str = getattr(origin, "path", "<transformed>")
        self.line: int = getattr(origin, "line", 1)
        self.uses: tuple[Any, ...] = ()
        self._type_bindings: dict[Any, Any] = {}
        self._const_values: dict[str, Any] = {}

    @property
    def term(self) -> Term:
        return self._term

    def trace(self) -> Term:
        return self._term

    @property
    def definition(self) -> str:
        name = f"{self.module}.{self.qualname}" if self.module else self.qualname
        return f"{name}@{self.line}"

    @property
    def is_generic(self) -> bool:
        return False

    @property
    def is_specialized(self) -> bool:
        return False

    @property
    def unbound_type_params(self) -> tuple[Any, ...]:
        return ()

    @property
    def unbound_const_params(self) -> dict[str, Any]:
        return {}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        from loopty.ir.handles import short_name

        return short_name(self, name)

    def __dir__(self) -> list[str]:
        try:
            from loopty.ir.handles import scope

            names = dir(scope(self))
        except Exception:  # noqa: BLE001
            names = []
        return sorted({*object.__dir__(self), *names})

    @property
    def loops(self) -> Any:
        from loopty.ir.handles import scope

        return scope(self).loops

    @property
    def arrays(self) -> Any:
        from loopty.ir.handles import scope

        return scope(self).arrays

    @property
    def calls(self) -> Any:
        from loopty.ir.handles import scope

        return scope(self).calls

    @property
    def sizes(self) -> Any:
        from loopty.ir.handles import scope

        return scope(self).sizes

    def batch(
        self,
        axis_name_or_size: Any,
        size_sym: Any = None,
        *,
        axis_name: str | None = None,
        layout: str | None = None,
        axis: int | None = None,
        shared_arrays: Iterable[Any] | None = None,
        batched_args: Iterable[Any] | None = None,
    ) -> BatchedKernel:
        """Lift this kernel by an additional batch axis ``axis_name: Fin[size_sym]``."""
        return batch_kernel(
            self,
            axis_name_or_size,
            size_sym,
            axis_name=axis_name,
            layout=layout,
            axis=axis,
            shared_arrays=shared_arrays,
            batched_args=batched_args,
        )

    def refine_precision(
        self,
        dtype: Any,
        *,
        accum: Any = None,
        per_array: Mapping[str, Any] | None = None,
    ) -> TermKernel:
        """Return a precision-refined :class:`TermKernel` with ``Real`` -> ``dtype``."""
        import numpy as np

        from loopty.ir.specialize import in_precision, is_complex_sort
        from loopty.ir.term import ArrType, ScopedTemp
        from loopty.schedule import rewrites

        def _is_float_sort(dt: Any) -> bool:
            if getattr(dt, "name", None) == "Real" or is_complex_sort(dt):
                return True
            if isinstance(dt, type) and issubclass(dt, np.floating):
                return True
            if isinstance(dt, np.dtype) and dt.kind == "f":
                return True
            return False

        target_dt = np.dtype(dtype).type if not isinstance(dtype, type) else dtype
        per = dict(per_array or {})

        def _map_arr(name: str, at: ArrType) -> ArrType:
            if name in per:
                ndt = per[name]
                ndt = np.dtype(ndt).type if not isinstance(ndt, type) else ndt
                return dataclasses.replace(at, dtype=in_precision(at.dtype, ndt, name))
            if _is_float_sort(at.dtype):
                return dataclasses.replace(
                    at, dtype=in_precision(at.dtype, target_dt, name)
                )
            return at

        new_params = tuple(
            (n, _map_arr(n, t))
            if isinstance(t, ArrType)
            else (n, in_precision(t, target_dt, n) if _is_float_sort(t) else t)
            for n, t in self._term.params
        )
        new_temps = tuple((n, _map_arr(n, t)) for n, t in self._term.temporaries)
        new_scoped = tuple(
            ScopedTemp(st.name, _map_arr(st.name, st.typ), st.scope, st.memory)
            for st in self._term.scoped_temporaries
        )
        new_term = dataclasses.replace(
            self._term,
            params=new_params,
            temporaries=new_temps,
            scoped_temporaries=new_scoped,
        )
        held = {name for name, _typ in (*self._term.params, *self._term.temporaries)}
        record = rewrites.kept(
            self._term,
            new_term,
            f"refine_precision({np.dtype(target_dt).name})",
            retyped=tuple(sorted(held)),
        )
        refined = rewrites.made_kernel(
            rewrites.rewritten(self._term, new_term, record),
            self._origin,
            qualname=self.qualname,
            where=self.where,
            module=self.module,
        )
        for attr in (
            "_derivation_facts",
            "_derivation_report",
            "_baked_facts",
            "_baked_ring_buffers",
        ):
            if hasattr(self, attr):
                setattr(refined, attr, getattr(self, attr))
        _ = accum
        return refined

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run compiled C on the arguments, by place or by name as in the source."""
        from loopty.backends.compiled import _bind_positional_args
        from loopty.schedule import Schedule

        names = tuple(name for name, _ in self._term.params)
        given = _bind_positional_args(names, args, kwargs, f"{self.__name__}()")
        return Schedule(self, target="c").compiled()(**given)

    def __repr__(self) -> str:
        return f"<kernel {self.__name__} at {self.where}>"


class BatchedKernel(TermKernel):
    """A single-RHS kernel lifted by a batch axis ``axis_name: Fin[size_sym]``."""

    def __init__(
        self,
        term: Term,
        *,
        origin: Any,
        meta: BatchMeta,
    ) -> None:
        origin_qual = getattr(
            origin, "qualname", getattr(origin, "__name__", term.name)
        )
        super().__init__(
            term,
            origin=origin,
            qualname=f"{origin_qual}.batch({meta.axis_name}:{meta.size_sym})",
            where=getattr(origin, "where", term.where),
            module=getattr(origin, "module", ""),
        )
        self.batch_meta: BatchMeta = meta
        self.axis_name: str = meta.axis_name
        self.size_sym: str | int = meta.size_sym
        self.layout: str = meta.layout
        self.shared_arrays: frozenset[str] = meta.shared_arrays
        self.batched_arrays: frozenset[str] = meta.batched_arrays
        self._compiled_host: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Execute natively by slicing across the batch axis into the origin kernel."""
        import numpy as np

        if not callable(self._origin):
            return super().__call__(*args, **kwargs)

        param_names = [name for name, _ in self._term.params]
        if len(args) > len(param_names):
            raise TypeError(
                f"{self.__name__}() takes {len(param_names)} positional arguments "
                f"but {len(args)} were given"
            )
        bound: dict[str, Any] = {}
        for pname, val in zip(param_names, args, strict=False):
            bound[pname] = val
        for pname, val in kwargs.items():
            if pname in bound:
                raise TypeError(f"{self.__name__}() got multiple values for {pname!r}")
            if pname not in param_names:
                raise TypeError(
                    f"{self.__name__}() got unexpected keyword argument {pname!r}"
                )
            bound[pname] = val
        missing = [p for p in param_names if p not in bound]
        if missing:
            raise TypeError(
                f"{self.__name__}() missing required argument(s): {', '.join(missing)}"
            )

        axis_idx = -1 if self.layout == "trailing" else 0
        batch_len: int | None = None
        for pname in self.batched_arrays:
            if pname not in bound:
                continue
            arr = bound[pname]
            raw = arr.numpy() if hasattr(arr, "numpy") else np.asarray(arr)
            if raw.ndim < 1:
                raise ValueError(f"batched argument {pname!r} must have ndim >= 1")
            k_dim = int(raw.shape[axis_idx])
            if batch_len is None:
                batch_len = k_dim
            elif batch_len != k_dim:
                raise ValueError(
                    f"inconsistent batch extent along {self.axis_name!r}: "
                    f"{pname!r} has {k_dim}, expected {batch_len}"
                )
        if isinstance(self.size_sym, int) and batch_len is not None:
            if batch_len != self.size_sym:
                raise ValueError(
                    f"batch axis {self.axis_name!r} expects size {self.size_sym}, "
                    f"got {batch_len}"
                )
        if batch_len is None:
            batch_len = int(self.size_sym) if isinstance(self.size_sym, int) else 0

        for k in range(batch_len):
            slice_kwargs: dict[str, Any] = {}
            for pname in param_names:
                val = bound[pname]
                if pname in self.batched_arrays:
                    raw = val.numpy() if hasattr(val, "numpy") else val
                    slice_kwargs[pname] = (
                        raw[..., k] if self.layout == "trailing" else raw[k, ...]
                    )
                else:
                    slice_kwargs[pname] = val
            self._origin(**slice_kwargs)
        return None


def _normalize_size_sym(
    size_sym: Any, *, forbidden_names: set[str]
) -> tuple[str | int, Any, str | None]:
    """Return ``(canonical_key, axis_expr, symbolic_name_or_None)``."""
    from lanky.terms import Var

    from loopty.ir.expr import VAR_TYPES
    from loopty.ir.flow import is_isl_keyword

    if isinstance(size_sym, bool):
        raise TypeError(f"size_sym cannot be bool, got {size_sym!r}")
    if isinstance(size_sym, int):
        if size_sym <= 0:
            raise ValueError(f"size_sym must be a positive integer, got {size_sym}")
        return int(size_sym), int(size_sym), None
    if isinstance(size_sym, VAR_TYPES):
        sname = size_sym.name
    elif isinstance(size_sym, str):
        sname = size_sym.strip()
    else:
        raise TypeError(
            "size_sym must be a dimension name (str/Dim/Variable) or positive int, "
            f"got {type(size_sym).__name__}"
        )
    if not sname.isidentifier() or is_isl_keyword(sname):
        raise ValueError(
            f"size_sym must be a valid non-keyword identifier, got {size_sym!r}"
        )
    if sname in forbidden_names:
        raise ValueError(
            f"size_sym {sname!r} collides with an existing parameter, temporary, "
            "or loop name"
        )
    return sname, Var(sname), sname


def _validate_axis_name(axis_name: Any, *, forbidden_names: set[str]) -> str:
    from loopty.ir.flow import is_isl_keyword

    if not isinstance(axis_name, str) or not axis_name.isidentifier():
        raise ValueError(
            f"axis_name must be a valid Python identifier, got {axis_name!r}"
        )
    if is_isl_keyword(axis_name):
        raise ValueError(f"axis_name {axis_name!r} is a reserved ISL keyword")
    if axis_name in forbidden_names:
        raise ValueError(
            f"axis_name {axis_name!r} collides with an existing loop, parameter, "
            "temporary, or size name"
        )
    return axis_name


def _structural_arrays(term: Term) -> set[str]:
    """The arrays that say how many times a loop runs, or where a row starts."""
    from loopty.ir.expr import VAR_TYPES
    from loopty.ir.flow import layout_reads
    from loopty.ir.term import ArrType
    from loopty.ir.trace import accesses_in

    out = {array for _family, array in term.offsets if array is not None}
    for name, typ in (*term.params, *term.temporaries):
        if isinstance(typ, ArrType) and any(typ.ragged):
            out |= {axis.name for axis in typ.axes if isinstance(axis, VAR_TYPES)}
    for _name, bound in term.reflected:
        out |= {access.array for access in accesses_in(bound)}
    for stmt in term.stmts:
        out |= {layout.read[0] for layout in layout_reads(stmt, term)}
    return out


def _infer_shared_and_batched(
    term: Term,
    shared_arrays: Iterable[Any] | None,
    *,
    layout: str = "trailing",
) -> tuple[frozenset[str], frozenset[str]]:
    """Determine which arrays stay shared and which receive the batch axis."""
    from loopty.ir.flow import statement_accesses
    from loopty.ir.term import ArrType
    from loopty.ir.trace import accesses_in
    from loopty.schedule.helpers import IllegalCast, _variables

    arr_params = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    temp_names = {name for name, _ in term.temporaries}
    scoped_names = {st.name for st in term.scoped_temporaries}
    # In leading layout, ``axis_name`` is the outermost loop enclosing every
    # statement, so every ScopedTemp is strictly private to one batch lane and
    # stays unlifted (shape unchanged, ``axis_name`` prepended to its scope).
    lifted_temps = (
        temp_names - scoped_names
        if layout == "leading" and term.stmts
        else temp_names
    )
    written: set[str] = set()
    #: The arrays read in a subscript, and those read at an outer loop and at
    #: the binder of a sum.
    indexing: set[str] = set()
    outer_reads: set[str] = set()
    sum_reads: set[str] = set()
    for stmt in term.stmts:
        written.add(stmt.assignee.array)
        for aname, idx, kind, inames, _dom in statement_accesses(stmt, term):
            if kind in ("write", "acc"):
                written.add(aname)
            indexing |= {access.array for access in accesses_in(tuple(idx))}
            # x[col[r, j]] reads x where the table says, not at the row r
            used = {
                part.name
                for index in idx
                if not accesses_in(index)
                for part in _variables(index)
            }
            if used & set(stmt.inames):
                outer_reads.add(aname)
            if used & set(inames[len(stmt.inames) :]):
                sum_reads.add(aname)

    written_params = written & set(arr_params)
    structural = _structural_arrays(term) & set(arr_params)
    ragged = {name for name, typ in arr_params.items() if any(typ.ragged)}

    for name in sorted((ragged | structural) & written_params):
        what = (
            "has rows of different lengths"
            if name in ragged
            else "says how long the rows of another array are"
        )
        raise IllegalCast(
            f"batch(): {term.name} writes {name}, which {what}, so it cannot get "
            "a batch axis, and it cannot be shared either",
            fix=f"write into an array with Fin[...] axes in place of {name}",
        )

    if shared_arrays is not None:
        if isinstance(shared_arrays, str):
            raw_shared = [shared_arrays]
        else:
            raw_shared = list(shared_arrays)
        explicit: set[str] = set()
        for item in raw_shared:
            name = item if isinstance(item, str) else getattr(item, "name", None)
            if not isinstance(name, str) or name not in arr_params:
                raise ValueError(
                    f"shared_arrays entry {item!r} is not an array parameter of "
                    f"{term.name!r}; array parameters are {sorted(arr_params)}"
                )
            if name in written_params:
                raise IllegalCast(
                    f"batch(): array {name!r} is written by {term.name!r} and cannot "
                    "be placed in shared_arrays (distinct batch lanes would race on "
                    "the same output cells)",
                    fix=f"leave {name!r} out of shared_arrays",
                )
            explicit.add(name)
        left = sorted((ragged | structural) - explicit)
        if left:
            every = tuple(name for name in arr_params if name in {*explicit, *left})
            raise IllegalCast(
                f"batch(): {', '.join(left)} "
                f"{'gives' if len(left) == 1 else 'give'} the rows their lengths, "
                "which every copy has in common, and shared_arrays leaves "
                f"{'it' if len(left) == 1 else 'them'} out",
                fix=f"write shared_arrays={every!r}",
            )
        batched = (set(arr_params) - explicit) | lifted_temps
        return frozenset(explicit), frozenset(batched)

    # An array that says where to read, or how much, is a table of the kernel.
    tables = (structural | ragged | indexing) & set(arr_params) - written_params
    readonly = [name for name in arr_params if name not in written_params | tables]

    # Of the others, a read-only array is an operator if it has more axes than
    # every output, or couples a loop of the statement with one of a sum,
    # provided at least one other read-only array has a copy for each lane
    # (x in A @ x). So MATVEC(A, x, y) shares A, and GEMM(A, B, C) nothing.
    max_out_ndim = max((arr_params[w].ndim for w in written_params), default=0)
    candidates = {
        name
        for name in readonly
        if arr_params[name].ndim > max_out_ndim
        or name in outer_reads & sum_reads
    }
    shared = tables | (candidates if len(candidates) < len(readonly) else set())
    return frozenset(shared), frozenset((set(arr_params) - shared) | lifted_temps)


def _lift_isl_set(
    dom: Any,
    axis_name: str,
    size_expr: Any,
    size_name: str | None,
    insert_pos: int,
) -> Any:
    """Insert ``0 <= axis_name < size_expr`` into ``dom`` at ``insert_pos``."""
    import islpy as isl

    if isinstance(dom, isl.BasicSet):
        dom = dom.to_set()

    # Ensure symbolic size parameter exists with non-negativity constraint.
    p_idx = -1
    if size_name is not None:
        p_idx = dom.find_dim_by_name(isl.dim_type.param, size_name)
        if p_idx < 0:
            p_idx = dom.dim(isl.dim_type.param)
            dom = dom.insert_dims(isl.dim_type.param, p_idx, 1)
            dom = dom.set_dim_name(isl.dim_type.param, p_idx, size_name)
            ls_p = isl.LocalSpace.from_space(dom.get_space())
            c_nonneg = isl.Constraint.inequality_alloc(ls_p)
            c_nonneg = c_nonneg.set_coefficient_val(isl.dim_type.param, p_idx, 1)
            dom = dom.add_constraint(c_nonneg)

    n_set = dom.dim(isl.dim_type.set)
    pos = max(0, min(insert_pos, n_set))
    dom = dom.insert_dims(isl.dim_type.set, pos, 1)
    dom = dom.set_dim_name(isl.dim_type.set, pos, axis_name)

    ls = isl.LocalSpace.from_space(dom.get_space())
    # axis_name >= 0
    c_lo = isl.Constraint.inequality_alloc(ls)
    c_lo = c_lo.set_coefficient_val(isl.dim_type.set, pos, 1)
    # axis_name <= size_expr - 1  <=>  size_expr - 1 - axis_name >= 0
    c_hi = isl.Constraint.inequality_alloc(ls)
    c_hi = c_hi.set_coefficient_val(isl.dim_type.set, pos, -1)
    if size_name is not None:
        c_hi = c_hi.set_coefficient_val(isl.dim_type.param, p_idx, 1)
        c_hi = c_hi.set_constant_val(-1)
    else:
        c_hi = c_hi.set_constant_val(int(size_expr) - 1)
    return dom.add_constraint(c_lo).add_constraint(c_hi)


def _rebuild_expr_children(node: Any, map_fn: Any) -> Any:
    """Recursively rebuild a pymbolic/lanky expression node with ``map_fn``."""
    import pymbolic.primitives as prim

    from loopty.ir.expr import (
        ADD_TYPES,
        BITWISE_AND_TYPES,
        BITWISE_NOT_TYPES,
        BITWISE_OR_TYPES,
        BITWISE_XOR_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LEFT_SHIFT_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        RIGHT_SHIFT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Difference, ExplicitProduct, FiberSelector

    if node is None or isinstance(node, int | float | complex | bool | str | bytes):
        return node
    if isinstance(node, tuple):
        return tuple(map_fn(x) for x in node)
    if isinstance(node, VAR_TYPES):
        return node
    if isinstance(node, SUBSCRIPT_TYPES):
        from lanky.ir import Subscript

        return Subscript(map_fn(node.aggregate), map_fn(node.index))
    if isinstance(node, Difference):
        return Difference(tuple(map_fn(c) for c in node.children))
    if isinstance(node, ExplicitProduct):
        return ExplicitProduct(tuple(map_fn(c) for c in node.children))
    if isinstance(
        node,
        ADD_TYPES
        | PRODUCT_TYPES
        | LOGICAL_AND_TYPES
        | LOGICAL_OR_TYPES
        | BITWISE_AND_TYPES
        | BITWISE_OR_TYPES
        | BITWISE_XOR_TYPES
        | prim.Min
        | prim.Max,
    ):
        return type(node)(tuple(map_fn(c) for c in node.children))
    if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
        return type(node)(map_fn(node.numerator), map_fn(node.denominator))
    if isinstance(node, POWER_TYPES):
        return type(node)(map_fn(node.base), map_fn(node.exponent))
    if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        return type(node)(map_fn(node.shiftee), map_fn(node.shift))
    if isinstance(node, COMPARISON_TYPES):
        return type(node)(map_fn(node.left), node.operator, map_fn(node.right))
    if isinstance(node, FiberSelector):
        return FiberSelector(
            map_fn(node.condition), map_fn(node.then), map_fn(node.else_)
        )
    if isinstance(node, IF_TYPES):
        return type(node)(map_fn(node.condition), map_fn(node.then), map_fn(node.else_))
    if isinstance(node, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
        return type(node)(map_fn(node.child))
    if isinstance(node, CALL_TYPES):
        return type(node)(node.function, tuple(map_fn(p) for p in node.parameters))

    cls_name = type(node).__name__
    if cls_name == "Extremum":
        return type(node)(node.function, tuple(map_fn(a) for a in node.arguments))
    if cls_name == "Abs":
        inner = getattr(node, "operand", getattr(node, "child", None))
        return type(node)(map_fn(inner))
    if cls_name == "NumpyArithmetic":
        kids = getattr(node, "children", None)
        return (
            dataclasses.replace(node, children=tuple(map_fn(c) for c in kids))
            if isinstance(kids, tuple)
            else node
        )
    if hasattr(node, "child") and not isinstance(
        getattr(node, "children", None), tuple
    ):
        try:
            return type(node)(map_fn(node.child))
        except Exception:  # noqa: BLE001
            return node
    return node


def _lift_expr(
    expr: Any,
    *,
    batched_arrays: frozenset[str],
    axis_var: Any,
    axis_name: str,
    size_expr: Any,
    size_name: str | None,
    layout: str,
    stmt_orig_ndim: int,
) -> Any:
    """Rewrite subscripts and reduction domains inside ``expr`` for batching."""

    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    def _walk(node: Any) -> Any:
        if isinstance(node, Reduction):
            ins_pos = 0 if layout == "leading" else stmt_orig_ndim
            new_dom = _lift_isl_set(
                node.domain, axis_name, size_expr, size_name, ins_pos
            )
            new_loop_dom = (
                _lift_isl_set(
                    node.loop_domain, axis_name, size_expr, size_name, ins_pos
                )
                if node.loop_domain is not None
                else None
            )
            new_outer = (
                _lift_isl_set(node.outer, axis_name, size_expr, size_name, ins_pos)
                if node.outer is not None
                else None
            )
            return Reduction(
                op=node.op,
                inames=node.inames,
                domain=new_dom,
                body=_walk(node.body),
                exactness=node.exactness,
                loop_domain=new_loop_dom,
                unnarrowed=node.unnarrowed,
                clause=_walk(node.clause) if node.clause is not None else None,
                outer=new_outer,
                dtype=node.dtype,
            )
        if isinstance(node, SUBSCRIPT_TYPES):
            from lanky.ir import Subscript

            new_index = _walk(node.index)
            if (
                isinstance(node.aggregate, VAR_TYPES)
                and node.aggregate.name in batched_arrays
            ):
                idx_t = new_index if isinstance(new_index, tuple) else (new_index,)
                lifted_idx = (
                    (*idx_t, axis_var) if layout == "trailing" else (axis_var, *idx_t)
                )
                return Subscript(node.aggregate, lifted_idx)
            return Subscript(node.aggregate, new_index)
        return _rebuild_expr_children(node, _walk)

    return _walk(expr)


def _bodies(term: Term) -> dict[str, tuple[Any, int]]:
    """The run of statements each one is in, and the place where the run starts.

    A run is what stands in one loop body with no loop in between.
    """
    order = {s.id: s.order or (0,) * (len(s.inames) + 1) for s in term.stmts}
    out: dict[str, tuple[Any, int]] = {}
    for stmt in term.stmts:
        depth, own = len(stmt.inames), order[stmt.id]
        inside = [
            (other, order[other.id][depth])
            for other in term.stmts
            if other.inames[:depth] == stmt.inames
            and order[other.id][:depth] == own[:depth]
        ]
        ends = [at for other, at in inside if len(other.inames) > depth]
        last = max((at for at in ends if at < own[depth]), default=-1)
        first = min(
            at
            for other, at in inside
            if len(other.inames) == depth and last < at <= own[depth]
        )
        out[stmt.id] = ((stmt.inames, own[:depth], first), first)
    return out


def _lift_term(
    term: Term,
    axis_name: str,
    size_sym: Any,
    *,
    layout: str = "trailing",
    shared_arrays: Iterable[Any] | None = None,
    schedule: Schedule | None = None,
) -> tuple[Term, BatchMeta]:
    """Lift a :class:`~loopty.ir.term.Term` by ``axis_name: Fin[size_sym]``."""
    from lanky.ledger import Fact, Status
    from lanky.terms import Var

    from loopty.ir.term import Access, ArrType, Binder, ScopedTemp, Stmt, Term
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast

    if layout not in ("trailing", "leading"):
        raise ValueError(f"layout must be 'trailing' or 'leading', got {layout!r}")

    existing_inames = {iname for stmt in term.stmts for iname in stmt.inames} | {
        b.name for b in term.binders
    }
    existing_params = {name for name, _ in term.params}
    existing_temps = {name for name, _ in term.temporaries}
    existing_sizes = set(term.sizes)

    axis_name = _validate_axis_name(
        axis_name,
        forbidden_names=existing_inames
        | existing_params
        | existing_temps
        | existing_sizes,
    )
    size_key, size_expr, size_name = _normalize_size_sym(
        size_sym,
        forbidden_names=existing_inames
        | existing_params
        | existing_temps
        | {axis_name},
    )

    inferred_shared, batched_arrays = _infer_shared_and_batched(
        term, shared_arrays, layout=layout
    )

    def _lift_arrtype(name: str, typ: ArrType) -> ArrType:
        if typ.domain is not None:
            raise IllegalCast(
                f"batch(): array {name!r} uses a custom polyhedral domain; "
                "batch lifting currently requires dense rectangular Fin[...] axes"
            )
        if any(typ.ragged):
            raise IllegalCast(
                f"batch(): the rows of {name!r} have different lengths, and a "
                "batch axis is only added to an array with Fin[...] axes"
            )
        new_axes = (
            (*typ.axes, size_expr) if layout == "trailing" else (size_expr, *typ.axes)
        )
        new_ragged = (
            (*typ.ragged, False) if layout == "trailing" else (False, *typ.ragged)
        )
        return ArrType(axes=new_axes, dtype=typ.dtype, ragged=new_ragged)

    new_params = tuple(
        (pname, _lift_arrtype(pname, ptype))
        if isinstance(ptype, ArrType) and pname in batched_arrays
        else (pname, ptype)
        for pname, ptype in term.params
    )
    new_temporaries = tuple(
        (tname, _lift_arrtype(tname, ttype))
        if tname in batched_arrays
        else (tname, ttype)
        for tname, ttype in term.temporaries
    )
    new_scoped = tuple(
        ScopedTemp(
            name=st.name,
            typ=_lift_arrtype(st.name, st.typ) if st.name in batched_arrays else st.typ,
            # In the leading layout ``axis_name`` wraps every statement
            # outermost, so even a top-level ScopedTemp (``st.scope == ()``) is
            # private to one lane and keeps its unlifted shape. In the trailing
            # layout each nest has its own innermost batch loop and the array
            # has an axis for it, so its scope stays what it was.
            scope=(
                (axis_name, *st.scope)
                if layout == "leading" and term.stmts
                else st.scope
            ),
            memory=st.memory,
        )
        for st in term.scoped_temporaries
    )
    new_sizes = (
        term.sizes
        if (size_name is None or size_name in term.sizes)
        else (*term.sizes, size_name)
    )

    new_stmts: list[Stmt] = []
    # A trailing batch loop is the innermost one. Statements that follow each
    # other in one loop body share it, and a loop between two of them ends it:
    # a loop with one name cannot be left and entered again.
    all_batch_inames: list[str] = []
    lanes: list[tuple[str, str]] = []
    bodies = _bodies(term)
    loop_of: dict[Any, str] = {}
    run_of: dict[Any, int] = {}
    used = existing_inames | existing_params | existing_temps | existing_sizes

    def _batch_loop(body: Any) -> str:
        if layout == "leading":
            body = None
        if body not in loop_of:
            name, k = axis_name, 0
            while name in used:
                name, k = f"{axis_name}_{k}", k + 1
            used.add(name)
            loop_of[body] = name
            all_batch_inames.append(name)
        return loop_of[body]

    for stmt in term.stmts:
        body, first = bodies[stmt.id]
        stmt_axis = _batch_loop(body)
        stmt_axis_var = Var(stmt_axis)
        lanes.append((stmt.id, stmt_axis))
        orig_ndim = len(stmt.inames)
        own = stmt.order or (0,) * (orig_ndim + 1)
        if layout == "trailing":
            run_of[body] = run_of.get(body, -1) + 1
            own = (*own[:-1], first, run_of[body])
        else:
            own = (0, *own)
        ins_pos = orig_ndim if layout == "trailing" else 0
        new_inames = (
            (*stmt.inames, stmt_axis)
            if layout == "trailing"
            else (stmt_axis, *stmt.inames)
        )
        if stmt.spelled:
            new_spelled = (
                (*stmt.spelled, stmt_axis)
                if layout == "trailing"
                else (stmt_axis, *stmt.spelled)
            )
        else:
            new_spelled = ()
        new_dom = _lift_isl_set(stmt.domain, stmt_axis, size_expr, size_name, ins_pos)
        new_loop_dom = (
            _lift_isl_set(stmt.loop_domain, stmt_axis, size_expr, size_name, ins_pos)
            if stmt.loop_domain is not None
            else None
        )
        new_path = tuple(
            (
                _lift_expr(
                    cond,
                    batched_arrays=batched_arrays,
                    axis_var=stmt_axis_var,
                    axis_name=stmt_axis,
                    size_expr=size_expr,
                    size_name=size_name,
                    layout=layout,
                    stmt_orig_ndim=orig_ndim,
                ),
                _lift_isl_set(pdom, stmt_axis, size_expr, size_name, ins_pos),
            )
            for cond, pdom in stmt.path
        )
        lifted_a_indices = tuple(
            _lift_expr(
                idx,
                batched_arrays=batched_arrays,
                axis_var=stmt_axis_var,
                axis_name=stmt_axis,
                size_expr=size_expr,
                size_name=size_name,
                layout=layout,
                stmt_orig_ndim=orig_ndim,
            )
            for idx in stmt.assignee.indices
        )
        if stmt.assignee.array in batched_arrays:
            lifted_a_indices = (
                (*lifted_a_indices, stmt_axis_var)
                if layout == "trailing"
                else (stmt_axis_var, *lifted_a_indices)
            )
        new_assignee = Access(stmt.assignee.array, lifted_a_indices)
        new_expr = _lift_expr(
            stmt.expr,
            batched_arrays=batched_arrays,
            axis_var=stmt_axis_var,
            axis_name=stmt_axis,
            size_expr=size_expr,
            size_name=size_name,
            layout=layout,
            stmt_orig_ndim=orig_ndim,
        )
        new_guard = (
            _lift_expr(
                stmt.guard,
                batched_arrays=batched_arrays,
                axis_var=stmt_axis_var,
                axis_name=stmt_axis,
                size_expr=size_expr,
                size_name=size_name,
                layout=layout,
                stmt_orig_ndim=orig_ndim,
            )
            if stmt.guard is not None
            else None
        )
        new_lets = tuple(
            _lift_expr(
                le,
                batched_arrays=batched_arrays,
                axis_var=stmt_axis_var,
                axis_name=stmt_axis,
                size_expr=size_expr,
                size_name=size_name,
                layout=layout,
                stmt_orig_ndim=orig_ndim,
            )
            for le in stmt.lets
        )
        new_stmts.append(
            dataclasses.replace(
                stmt,
                inames=new_inames,
                domain=new_dom,
                assignee=new_assignee,
                expr=new_expr,
                guard=new_guard,
                loop_domain=new_loop_dom,
                spelled=new_spelled,
                path=new_path,
                lets=new_lets,
                order=own,
            )
        )

    batch_binders = tuple(
        Binder(name=bname, binder=axis_name, where=term.where, lanes=True)
        for bname in all_batch_inames
    )
    new_binders = (*term.binders, *batch_binders) if term.binders else batch_binders
    new_name = f"{term.name}_batch_{axis_name}"
    batched_term = Term(
        name=new_name,
        params=new_params,
        sizes=new_sizes,
        stmts=tuple(new_stmts),
        post=None,
        reflected=term.reflected,
        temporaries=new_temporaries,
        scratch=term.scratch,
        scoped_temporaries=new_scoped,
        offsets=term.offsets,
        where=term.where,
        temporaries_like=term.temporaries_like,
        tables=term.tables,
        binders=new_binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )

    record = rewrites.kept(
        term,
        batched_term,
        f"batch({axis_name!r}, {size_sym!r})",
        lanes=tuple(lanes),
        lane_count=size_expr,
        lane_axis=-1 if layout == "trailing" else 0,
        widened=tuple(sorted(batched_arrays)),
    )
    rewrites.rewritten(term, batched_term, record, schedule=schedule)

    lift_fact = Fact(
        id=f"batch-lift:{term.name}:{axis_name}:{size_key}:{layout}",
        kind="batch-lift",
        statement=(
            f"lifting {term.name} by {axis_name}: Fin[{size_key}] ({layout}) keeps "
            f"{sorted(inferred_shared)} shared and maps distinct {axis_name} lanes "
            f"to disjoint cells of {sorted(batched_arrays)}"
        ),
        term=None,
        status=Status.DECIDED,
        decided_by="isl",
        provenance={
            "oracle": "isl",
            "axis_name": axis_name,
            "size_sym": size_key,
            "layout": layout,
            "shared_arrays": sorted(inferred_shared),
            "batched_arrays": sorted(batched_arrays),
            "verified_obligations": rewrites.evidence_of(batched_term).proved,
        },
        where=term.where or "<batch>",
        owner=new_name,
    )
    meta = BatchMeta(
        axis_name=axis_name,
        size_sym=size_key,
        layout=layout,
        shared_arrays=inferred_shared,
        batched_arrays=batched_arrays,
        fact=lift_fact,
    )
    return batched_term, meta


def _resolve_batch_args(
    term: Term,
    axis_name_or_size: Any,
    size_sym: Any,
    *,
    axis_name: str | None,
    layout: str | None,
    axis: int | None,
    shared_arrays: Iterable[Any] | None,
    batched_args: Iterable[Any] | None,
) -> tuple[str, Any, str, Iterable[Any] | None]:
    """Normalize both ``batch('rhs', K, ...)`` and ``batch(n_rhs, ...)`` forms."""
    from loopty.ir.expr import VAR_TYPES
    from loopty.ir.term import ArrType

    if size_sym is None:
        resolved_size = axis_name_or_size
        if axis_name is not None:
            resolved_axis_name = axis_name
        else:
            existing = (
                {iname for stmt in term.stmts for iname in stmt.inames}
                | {b.name for b in term.binders}
                | {name for name, _ in term.params}
                | {name for name, _ in term.temporaries}
                | set(term.sizes)
            )
            if isinstance(resolved_size, VAR_TYPES):
                existing.add(resolved_size.name)
            elif isinstance(resolved_size, str):
                existing.add(resolved_size.strip())
            resolved_axis_name = next(
                cand
                for cand in (
                    "r",
                    "rhs",
                    "batch",
                    *(f"r{k}" for k in range(1000)),
                )
                if cand not in existing
            )
    else:
        if axis_name is not None:
            raise TypeError(
                "batch(): got both positional axis_name and keyword axis_name="
            )
        resolved_axis_name = axis_name_or_size
        resolved_size = size_sym

    if axis is not None:
        if isinstance(axis, bool) or axis not in (-1, 0):
            raise ValueError(
                f"batch(): axis must be -1 (trailing) or 0 (leading), got {axis!r}"
            )
        axis_layout = "trailing" if axis == -1 else "leading"
        if layout is not None and layout != axis_layout:
            raise ValueError(
                f"batch(): conflicting layout={layout!r} and axis={axis!r}"
            )
        resolved_layout = axis_layout
    else:
        resolved_layout = "trailing" if layout is None else layout

    if shared_arrays is not None and batched_args is not None:
        raise ValueError(
            "batch(): specify either shared_arrays or batched_args, not both"
        )
    if batched_args is not None:
        arr_params = [name for name, typ in term.params if isinstance(typ, ArrType)]
        raw_batched = (
            [batched_args] if isinstance(batched_args, str) else list(batched_args)
        )
        batched_set: set[str] = set()
        for item in raw_batched:
            name = item if isinstance(item, str) else getattr(item, "name", None)
            if not isinstance(name, str) or name not in arr_params:
                raise ValueError(
                    f"batched_args entry {item!r} is not an array parameter of "
                    f"{term.name!r}; array parameters are {sorted(arr_params)}"
                )
            batched_set.add(name)
        resolved_shared: Iterable[Any] | None = tuple(
            name for name in arr_params if name not in batched_set
        )
    else:
        resolved_shared = shared_arrays

    return resolved_axis_name, resolved_size, resolved_layout, resolved_shared


def batch_kernel(
    kernel: Any,
    axis_name_or_size: Any,
    size_sym: Any = None,
    *,
    axis_name: str | None = None,
    layout: str | None = None,
    axis: int | None = None,
    shared_arrays: Iterable[Any] | None = None,
    batched_args: Iterable[Any] | None = None,
) -> BatchedKernel:
    """Lift a single-RHS ``@kernel`` into a batched :class:`BatchedKernel`."""
    from loopty.schedule import rewrites

    term = kernel.term if hasattr(kernel, "term") else kernel
    r_axis_name, r_size, r_layout, r_shared = _resolve_batch_args(
        term,
        axis_name_or_size,
        size_sym,
        axis_name=axis_name,
        layout=layout,
        axis=axis,
        shared_arrays=shared_arrays,
        batched_args=batched_args,
    )
    batched_term, meta = _lift_term(
        term,
        r_axis_name,
        r_size,
        layout=r_layout,
        shared_arrays=r_shared,
    )
    return rewrites.kernel_of(
        BatchedKernel, batched_term, origin=kernel, meta=meta
    )


def batch_schedule(
    schedule: Schedule,
    axis_name_or_size: Any,
    size_sym: Any = None,
    *,
    axis_name: str | None = None,
    layout: str | None = None,
    axis: int | None = None,
    shared_arrays: Iterable[Any] | None = None,
    batched_args: Iterable[Any] | None = None,
) -> Schedule:
    """Lift a :class:`~loopty.schedule.Schedule` by a new batch axis."""
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast, _called_at, _replaying

    r_axis_name, r_size, r_layout, r_shared = _resolve_batch_args(
        schedule._term,
        axis_name_or_size,
        size_sym,
        axis_name=axis_name,
        layout=layout,
        axis=axis,
        shared_arrays=shared_arrays,
        batched_args=batched_args,
    )

    skip = schedule.__dict__.get("_term_steps", 0)
    taken = [
        hist
        for hist, st in zip(
            schedule._history[skip:], schedule._steps[skip:], strict=False
        )
        if st[0] != "assume"
    ]
    if taken:
        raise IllegalCast(
            f"batch({r_axis_name!r}, {r_size!r}) comes after {taken[0]}: "
            "batch lifting changes array shapes and loop domains, so it must be "
            f"applied before loop transforms; put .batch(...) before {taken[0]}"
        )

    batched_term, meta = _lift_term(
        schedule._term,
        r_axis_name,
        r_size,
        layout=r_layout,
        shared_arrays=r_shared,
        schedule=schedule,
    )
    out = rewrites.scheduled(
        schedule,
        rewrites.kernel_of(
            BatchedKernel, batched_term, origin=schedule._source, meta=meta
        ),
    )
    out._first_source = schedule._first_source
    out._made_at = schedule._made_at
    # Propagate all prior .assume(...) size constraints onto the batched schedule
    # (narrowing ISL domains, dependences, and loopy assumptions while preserving
    # soundness and runtime checks).
    assume_steps = [
        (st, at)
        for st, at in zip(schedule._steps, schedule._steps_at, strict=False)
        if st[0] == "assume"
    ]
    if assume_steps:
        out = _replaying(
            out,
            [st for st, _ in assume_steps],
            [at for _, at in assume_steps],
        )
    # Expose the new batch axis through `out.loops.<axis_name>` as well as
    # `batched_kernel.<axis_name>` and preserve existing binder handles.
    out._loops[(None, r_axis_name, ())] = tuple(
        binder.name for binder in batched_term.binders if binder.lanes
    )
    for binder in schedule._term.binders:
        if binder.name in out._order:
            out._loops.setdefault((binder, None, ()), (binder.name,))

    recipe = (
        "batch",
        (r_axis_name, meta.size_sym),
        {"layout": r_layout, "shared_arrays": tuple(sorted(meta.shared_arrays))},
    )
    text = f"batch({r_axis_name!r}, {meta.size_sym!r}, layout={r_layout!r})"
    out._first_source = schedule._first_source
    out._made_at = schedule._made_at
    out._history = (*schedule._history, text)
    out._steps = (*schedule._steps, recipe)
    out._steps_at = (*schedule._steps_at, _called_at())
    out._term_steps = out._source_steps = len(out._steps)
    out._facts = (*schedule._facts, meta.fact)
    out._batch_meta = meta
    return out
