"""Ergonomic dimension-generic iteration, unrolling, and stencil helpers.

Provides :class:`MultiFin`, compile-time axis unrolling (:func:`unroll_dim`,
:func:`unroll_sum`, :func:`unroll_prod`, :func:`unroll_reduce`,
:func:`unroll_axes`), and dimension-independent stencil / bounds helpers
(:func:`stencil_offsets`, :func:`axis_offset`, :func:`nd_shift`,
:func:`nd_in_bounds`, :func:`nd_is_interior`) so users can author a single
``@kernel`` parameterized by ``dim: Const[int]`` for 1D, 2D, 3D, ..., dD
computations with zero cloned kernels and ``0 REFUTED`` ISL obligations.

Heavy dependencies (``numpy``, ``loopy``, ``islpy``, ``lanky``, ``pymbolic``)
are imported lazily inside functions to preserve Loopty's zero-heavy-import
startup boundary.
"""

from __future__ import annotations

import itertools
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from numbers import Integral
from typing import Any

__all__ = [
    "MultiFin",
    "axis_offset",
    "nd_in_bounds",
    "nd_is_interior",
    "nd_shift",
    "stencil_offsets",
    "unroll_axes",
    "unroll_dim",
    "unroll_prod",
    "unroll_reduce",
    "unroll_sum",
]

_UNSET = object()


def _is_int_literal(x: Any) -> bool:
    return isinstance(x, Integral) and not isinstance(x, bool)


def _is_symbolic_expr(x: Any) -> bool:
    if isinstance(x, (int, bool, float, str, bytes, type(None))):
        return False
    mod = getattr(type(x), "__module__", "")
    return mod.startswith(("lanky.", "pymbolic.", "loopty.ir."))


def _check_concrete_dim(dim: Any, *, context: str = "dim") -> int:
    if not _is_int_literal(dim) or int(dim) < 1:
        raise ValueError(f"{context} must be an integer >= 1, got {dim!r}")
    return int(dim)


def _unwrap_extent(extent: Any) -> Any:
    """Extract the underlying bound from a ``FinType`` if given."""
    bound = getattr(extent, "bound", None)
    if bound is not None and type(extent).__name__.endswith("FinType"):
        return bound
    if bound is not None and type(extent).__module__.startswith(
        ("lanky.", "loopty.ir.idx")
    ):
        return bound
    return int(extent) if _is_int_literal(extent) else extent


def _open_tracer() -> Any:
    trace = sys.modules.get("loopty.ir.trace")
    return None if trace is None else trace.current_tracer()


def _resolve_native_extent(extent: Any) -> int:
    """Evaluate a concrete or symbolic extent during native Python execution."""
    if _is_int_literal(extent):
        return int(extent)
    from loopty.ir.size_conditions import _CALL_SIZES

    find = _CALL_SIZES.get()
    if find is None:
        raise TypeError(
            f"cannot iterate symbolic extent {extent!r} outside a @kernel call; "
            "pass concrete integer extents or array.shape"
        )
    sizes = find()
    from loopty.ir.expr import eval_expr

    val = eval_expr(extent, dict(sizes))
    if not _is_int_literal(val):
        raise TypeError(
            f"extent {extent!r} evaluated to non-integer {val!r} at sizes {sizes!r}"
        )
    return int(val)


def _loop_targets(frame: Any) -> tuple[str, ...] | None:
    from loopty.ir.bytecode import for_targets

    try:
        return for_targets(frame.f_code, frame.f_lasti)
    except Exception:  # pragma: no cover - best-effort bytecode inspection
        return None


class _MultiFinLoopIterator:
    """Tracer iterator entering ``dim`` real nested IR loops for ``MultiFin``."""

    __slots__ = ("_done", "_extents", "_names", "_levels")

    def __init__(
        self,
        extents: tuple[Any, ...],
        names: tuple[str, ...],
    ) -> None:
        self._extents = extents
        self._names = names
        self._done = False
        self._levels = 0

    def __iter__(self) -> _MultiFinLoopIterator:
        return self

    def __next__(self) -> tuple[Any, ...]:
        from lanky.terms import current_trace

        from loopty.ir.expr import Select
        from loopty.ir.trace import TraceError, _location, current_tracer

        tracer = current_tracer()
        frame = sys._getframe(1)
        if self._done:
            if tracer is not None:
                for _ in range(self._levels):
                    tracer.leave_loop(self, frame)
            raise StopIteration
        self._done = True

        if current_trace() is not None:
            raise TraceError(
                f"MultiFin.loop at {_location(frame)} cannot be used directly as "
                "a single reduction binder; use nested `for i in Fin[...]` clauses "
                "or `unroll_sum(dim, ...)` for fixed-size dimension reductions"
            )
        assert tracer is not None
        targets = _loop_targets(frame)
        dim = len(self._extents)
        if targets is not None and len(targets) == dim and all(targets):
            loop_names = tuple(targets)
        elif targets is not None and len(targets) == 1 and targets[0]:
            stem = targets[0]
            loop_names = (
                self._names
                if self._names
                else tuple(f"{stem}_{a}" for a in range(dim))
            )
        else:
            loop_names = self._names or tuple(f"i{a}" for a in range(dim))

        guard = tracer.guard()
        target_names = tuple(t for t in (targets or ()) if t)
        together = tuple(dict.fromkeys((*loop_names, *target_names)))
        vars_out: list[Any] = []
        for bound, lname in zip(self._extents, loop_names, strict=True):
            eff_bound = bound if guard is None else Select(guard, bound, 0)
            var = tracer.enter_loop(
                eff_bound, lname, self, frame, together=together
            )
            vars_out.append(var)
            self._levels += 1
        return tuple(vars_out)


class MultiFin:
    """Dimension-generic ``d``-axis finite index domain ``Fin[e_0] x ... x Fin[e_d]``.

    Works seamlessly in three places so a single ``@kernel`` handles 1D, 2D,
    3D, ..., dD without cloning:

    1. **Array shape annotations** (including symbolic ``dim: Const[int]``)::

           @kernel
           def nd_scale(
               x: Arr[MultiFin(dim, n), T],
               y: Arr[MultiFin(dim, n), T],
               dim: Const[int] = 2,
           ):
               for idx in MultiFin.loop(dim, y.shape):
                   y[idx] = 2.0 * x[idx]

       ``Arr[MultiFin(dim, n), T]`` expands to ``Arr[Fin[n], ..., Fin[n], T]``
       (``dim`` axes) upon specialization, and composes with leading/trailing
       axes such as ``Arr[Fin[batch], MultiFin(dim, q), T]``.

    2. **Real IR loop nests** (``MultiFin(dim, extents)`` / ``MultiFin.loop(...)`` /
       ``MultiFin.of(arr)``): enters ``dim`` real nested Presburger IR loops
       (even for concrete ``int`` extents, avoiding trace-unroll bloat) and
       yields the multi-index tuple ``(i_0, ..., i_{dim-1})``.

    3. **Explicit compile-time unrolling** (``MultiFin.unrolled(dim, extents)``,
       ``MultiFin.orthants(dim)``, ``MultiFin.stencil(dim, ...)``): yields
       concrete ``tuple[int, ...]`` multi-indices at trace time with zero
       unroll warnings.
    """

    __slots__ = (
        "_dim",
        "_raw_extents",
        "_extents",
        "_axis_names",
        "_unrolled",
        "_symbolic_dim",
    )

    def __init__(
        self,
        dim: Any,
        extents: Any,
        *,
        axis_names: Sequence[str] | None = None,
        unrolled: bool = False,
    ) -> None:
        self._unrolled = bool(unrolled)
        if _is_symbolic_expr(dim):
            if self._unrolled:
                raise TypeError(
                    "MultiFin.unrolled requires a concrete integer dim >= 1, "
                    f"got symbolic {dim!r}"
                )
            self._symbolic_dim = True
            self._dim = dim
            is_seq = isinstance(extents, Sequence) and not isinstance(
                extents, (str, bytes)
            )
            self._raw_extents = (
                tuple(_unwrap_extent(e) for e in extents)
                if is_seq
                else _unwrap_extent(extents)
            )
            self._extents: tuple[Any, ...] = ()
            self._axis_names: tuple[str, ...] = (
                tuple(axis_names) if axis_names is not None else ()
            )
            return

        d = _check_concrete_dim(dim, context="MultiFin.dim")
        self._symbolic_dim = False
        self._dim = d
        if isinstance(extents, Sequence) and not isinstance(extents, (str, bytes)):
            raw_seq = tuple(_unwrap_extent(e) for e in extents)
            if len(raw_seq) != d:
                raise ValueError(
                    f"MultiFin(dim={d}) expects {d} extents, got {len(raw_seq)}: "
                    f"{raw_seq!r}"
                )
            ext_tuple = raw_seq
        else:
            single = _unwrap_extent(extents)
            ext_tuple = (single,) * d

        for e in ext_tuple:
            if _is_int_literal(e) and int(e) < 0:
                raise ValueError(f"MultiFin extent must be non-negative, got {e!r}")
            if self._unrolled and not _is_int_literal(e):
                raise TypeError(
                    "MultiFin.unrolled requires concrete non-negative integer "
                    f"extents, got {e!r}. Use MultiFin.loop(...) for symbolic bounds"
                )

        names = tuple(axis_names) if axis_names is not None else ()
        if names:
            if len(names) != d or any(
                not isinstance(n, str) or not n.isidentifier() for n in names
            ):
                raise ValueError(
                    f"MultiFin.axis_names must be {d} valid identifiers, got {names!r}"
                )
            if len(set(names)) != d:
                raise ValueError(f"MultiFin.axis_names must be distinct, got {names!r}")

        self._raw_extents = ext_tuple
        self._extents = ext_tuple
        self._axis_names = names

    @classmethod
    def loop(
        cls,
        dim: Any,
        extents: Any,
        *,
        axis_names: Sequence[str] | None = None,
    ) -> MultiFin:
        """Iterate ``dim`` axes as **real nested IR loops**, even for fixed ``int``."""
        return cls(dim, extents, axis_names=axis_names, unrolled=False)

    @classmethod
    def unrolled(cls, dim: int, extents: Any) -> MultiFin:
        """Explicitly unroll a concrete ``dim``-D hypercube at trace time."""
        return cls(dim, extents, unrolled=True)

    @classmethod
    def hypercube(
        cls,
        dim: Any,
        q: Any,
        *,
        axis_names: Sequence[str] | None = None,
    ) -> MultiFin:
        """Construct a ``q**dim`` hypercube :class:`MultiFin`."""
        return cls(dim, q, axis_names=axis_names, unrolled=False)

    @classmethod
    def of(
        cls,
        arr: Any,
        *,
        axis_names: Sequence[str] | None = None,
    ) -> MultiFin:
        """Build a :class:`MultiFin` matching all axes of ``arr.shape``."""
        shape = arr.shape
        if not shape:
            raise ValueError("MultiFin.of requires an array with ndim >= 1")
        return cls(len(shape), shape, axis_names=axis_names, unrolled=False)

    @classmethod
    def orthants(cls, dim: int, *, signs: bool = False) -> tuple[tuple[int, ...], ...]:
        """Return all ``2**dim`` orthant tuples in ``{0,1}^d`` or ``{-1,+1}^d``."""
        d = _check_concrete_dim(dim, context="MultiFin.orthants dim")
        vals = (-1, 1) if signs else (0, 1)
        return tuple(itertools.product(vals, repeat=d))

    @classmethod
    def stencil(
        cls,
        dim: int,
        radius: int = 1,
        *,
        kind: str = "star",
        include_center: bool = True,
    ) -> tuple[tuple[int, ...], ...]:
        """Return canonical ``dim``-D stencil offsets (``'star'`` or ``'box'``)."""
        return stencil_offsets(
            dim, radius=radius, kind=kind, include_center=include_center
        )

    @classmethod
    def total_degree(cls, dim: int, order: int) -> Any:
        """Return the total-degree :class:`~loopty.ir.dim_generic.MultiIndex`."""
        from loopty.ir.dim_generic import MultiIndex

        return MultiIndex(dim, order)

    @property
    def dim(self) -> Any:
        return self._dim

    @property
    def is_symbolic_dim(self) -> bool:
        return self._symbolic_dim

    @property
    def extents(self) -> tuple[Any, ...]:
        if self._symbolic_dim:
            raise TypeError(
                f"MultiFin(dim={self._dim!r}) has symbolic dim; specialize "
                "the Const[int] parameter first"
            )
        return self._extents

    @property
    def axis_names(self) -> tuple[str, ...]:
        if self._symbolic_dim:
            return self._axis_names
        return self._axis_names or tuple(f"i{a}" for a in range(self._dim))

    @property
    def axes(self) -> tuple[Any, ...]:
        """Tuple ``(Fin[e_0], ..., Fin[e_{d-1}])`` for array annotations."""
        from loopty.ir.idx import Fin

        return tuple(Fin[e] for e in self.extents)

    @property
    def strides(self) -> tuple[Any, ...]:
        from loopty.ir.dim_generic import nd_strides

        return nd_strides(self.extents)

    @property
    def total_size(self) -> Any:
        from loopty.ir.dim_generic import _mul_expr

        acc: Any = 1
        for e in self.extents:
            acc = _mul_expr(acc, e)
        return acc

    def as_dim_spec(self) -> Any:
        """Convert to :class:`~loopty.ir.dim_generic.DimSpec`."""
        from loopty.ir.dim_generic import DimSpec

        return DimSpec(
            dim=int(self.dim),
            extents=self.extents,
            axis_names=self._axis_names,
        )

    def arr_type(self, dtype: Any = None) -> Any:
        """Return ``Arr[Fin[e_0], ..., Fin[e_{d-1}], dtype]``."""
        from loopty import Arr, Real

        dt = Real if dtype is None else dtype
        return Arr[(*self.axes, dt)]

    def resolve(self, int_consts: Mapping[str, int]) -> MultiFin:
        """Substitute ``Const[int]`` values into ``dim`` and ``extents``."""
        from loopty.ir.specialize import _subst_int_expr

        new_dim = _subst_int_expr(self._dim, int_consts)
        if _is_symbolic_expr(new_dim):
            from lanky.terms import evaluate, free_variables

            if not free_variables(new_dim):
                new_dim = evaluate(new_dim, {})
        if isinstance(self._raw_extents, tuple):
            new_ext: Any = tuple(
                _subst_int_expr(e, int_consts) for e in self._raw_extents
            )
        else:
            new_ext = _subst_int_expr(self._raw_extents, int_consts)
        return MultiFin(
            new_dim,
            new_ext,
            axis_names=self._axis_names or None,
            unrolled=self._unrolled,
        )

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        if self._symbolic_dim:
            raise TypeError(
                f"Cannot iterate MultiFin with symbolic dim={self._dim!r}; "
                "specialize the Const[int] parameter first"
            )
        if self._unrolled:
            return itertools.product(*(range(int(e)) for e in self._extents))
        tracer = _open_tracer()
        if tracer is not None:
            return _MultiFinLoopIterator(self._extents, self._axis_names)
        concrete = tuple(_resolve_native_extent(e) for e in self._extents)
        return itertools.product(*(range(n) for n in concrete))

    def __len__(self) -> int:
        if self._symbolic_dim or not all(_is_int_literal(e) for e in self._extents):
            raise TypeError(
                "len(MultiFin) requires concrete integer dim and extents"
            )
        prod = 1
        for e in self._extents:
            prod *= int(e)
        return prod

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MultiFin):
            return NotImplemented
        if self._unrolled != other._unrolled or self._axis_names != other._axis_names:
            return False
        if self._symbolic_dim != other._symbolic_dim:
            return False
        if not self._symbolic_dim:
            if self._dim != other._dim:
                return False
            if all(_is_int_literal(e) for e in (*self._extents, *other._extents)):
                return self._extents == other._extents
        from lanky.terms import structurally_equal

        return structurally_equal(self._dim, other._dim) and structurally_equal(
            self._raw_extents, other._raw_extents
        )

    def __hash__(self) -> int:
        return hash(
            (
                self._symbolic_dim,
                self._dim,
                self._raw_extents,
                self._axis_names,
                self._unrolled,
            )
        )

    def __repr__(self) -> str:
        kind = "MultiFin.unrolled" if self._unrolled else "MultiFin"
        return f"{kind}(dim={self._dim!r}, extents={self._raw_extents!r})"


# ---------------------------------------------------------------------------
# Compile-time axis unrolling & reduction helpers
# ---------------------------------------------------------------------------


def unroll_dim(dim: int) -> Any:
    """Iterate spatial axes ``0 .. dim - 1`` as trace-unrolled Python ``int``s.

    Equivalent to ``Fin.unrolled(dim)`` with ``dim >= 1`` validation; works
    identically in native NumPy execution and traced ``@kernel`` bodies with
    zero unroll warnings.
    """
    d = _check_concrete_dim(dim, context="unroll_dim")
    from loopty.ir.idx import Fin

    return Fin.unrolled(d)


def unroll_axes(dim: int, fn: Callable[[int], Any]) -> tuple[Any, ...]:
    """Evaluate ``fn(axis)`` statically for ``axis = 0 .. dim - 1``."""
    d = _check_concrete_dim(dim, context="unroll_axes dim")
    return tuple(fn(axis) for axis in range(d))


def unroll_reduce(
    dim: int,
    op: Callable[[Any, Any], Any],
    fn: Callable[[int], Any],
    *,
    init: Any = _UNSET,
) -> Any:
    """Compile-time unrolled fold of ``fn(0), ..., fn(dim - 1)`` via ``op``.

    Omitting ``init`` avoids introducing a spurious identity literal (such as
    ``0.0 + ...``), preserving narrow dtypes (e.g. ``float32``) and emitting
    exact ``dim - 1`` binary operations.
    """
    d = _check_concrete_dim(dim, context="unroll_reduce dim")
    if init is _UNSET:
        acc = fn(0)
        for axis in range(1, d):
            acc = op(acc, fn(axis))
        return acc
    acc = init
    for axis in range(d):
        acc = op(acc, fn(axis))
    return acc


def unroll_sum(
    dim: int,
    fn: Callable[[int], Any],
    *,
    init: Any = _UNSET,
) -> Any:
    """Compile-time unrolled sum ``fn(0) + fn(1) + ... + fn(dim - 1)``.

    Preserves operand dtypes (no spurious ``0.0 +`` float64 promotion) and
    emits zero runtime dimension branches.
    """
    return unroll_reduce(dim, lambda a, b: a + b, fn, init=init)


def unroll_prod(
    dim: int,
    fn: Callable[[int], Any],
    *,
    init: Any = _UNSET,
) -> Any:
    """Compile-time unrolled product ``fn(0) * fn(1) * ... * fn(dim - 1)``.

    Preserves operand dtypes (no spurious ``1.0 *``) and emits zero runtime
    dimension branches.
    """
    return unroll_reduce(dim, lambda a, b: a * b, fn, init=init)


# ---------------------------------------------------------------------------
# Stencil offsets, multi-index shifting, and ISL-clean interior/bounds guards
# ---------------------------------------------------------------------------


def axis_offset(dim: int, axis: int, delta: int = 1) -> tuple[int, ...]:
    """Return a length-``dim`` offset with ``delta`` along ``axis``, 0 elsewhere."""
    d = _check_concrete_dim(dim, context="axis_offset dim")
    if not _is_int_literal(axis) or not (0 <= int(axis) < d):
        raise ValueError(f"axis must be in 0 .. {d - 1}, got {axis!r}")
    if not _is_int_literal(delta):
        raise ValueError(f"delta must be an int, got {delta!r}")
    out = [0] * d
    out[int(axis)] = int(delta)
    return tuple(out)


def stencil_offsets(
    dim: int,
    radius: int = 1,
    *,
    kind: str = "star",
    include_center: bool = True,
) -> tuple[tuple[int, ...], ...]:
    """Return canonical ``dim``-D stencil offset tuples.

    Parameters
    ----------
    dim:
        Spatial dimension ``>= 1``.
    radius:
        Integer stencil half-width ``>= 1`` (default ``1``).
    kind:
        ``"star"`` (axis-aligned neighbors: ``2*dim*radius + 1`` points with
        center; e.g. 3 in 1D, 5 in 2D, 7 in 3D for ``radius=1``) or ``"box"``
        (full ``(2*radius + 1)**dim`` hypercube; e.g. 3, 9, 27 for ``radius=1``).
    include_center:
        Whether to include the origin ``(0, ..., 0)``.
    """
    d = _check_concrete_dim(dim, context="stencil_offsets dim")
    if not _is_int_literal(radius) or int(radius) < 1:
        raise ValueError(f"radius must be an integer >= 1, got {radius!r}")
    r = int(radius)
    origin = (0,) * d

    if kind == "star":
        pts: list[tuple[int, ...]] = [origin] if include_center else []
        for axis in range(d):
            for step in range(1, r + 1):
                pts.append(axis_offset(d, axis, -step))
                pts.append(axis_offset(d, axis, step))
        return tuple(pts)
    if kind == "box":
        pts = [
            pt
            for pt in itertools.product(range(-r, r + 1), repeat=d)
            if include_center or pt != origin
        ]
        return tuple(pts)
    raise ValueError(f"stencil kind must be 'star' or 'box', got {kind!r}")


def nd_shift(idx: Sequence[Any], offset: Sequence[int]) -> tuple[Any, ...]:
    """Shift multi-index ``idx`` by integer ``offset``, dropping ``+ 0`` terms."""
    idx_t = tuple(idx)
    off_t = tuple(offset)
    if len(idx_t) != len(off_t) or not idx_t:
        raise ValueError(
            f"idx (len={len(idx_t)}) and offset (len={len(off_t)}) must have "
            "equal length >= 1"
        )
    shifted: list[Any] = []
    for coord, delta in zip(idx_t, off_t, strict=True):
        if not _is_int_literal(delta):
            raise TypeError(f"nd_shift offset entries must be int, got {delta!r}")
        d_int = int(delta)
        if d_int == 0:
            shifted.append(coord)
        elif d_int > 0:
            shifted.append(coord + d_int)
        else:
            shifted.append(coord - (-d_int))
    return tuple(shifted)


def nd_in_bounds(
    idx: Sequence[Any],
    extents: Sequence[Any],
    *,
    low: int | Sequence[int] = 0,
    margin: int | Sequence[int] = 0,
) -> Any:
    """Return affine conjunction ``low_a <= idx[a]`` and ``idx[a] + margin < ext``.

    Returns a plain Python ``bool`` on concrete integer indices (native NumPy
    runs) and a Presburger-affine ``&`` conjunction during Loopty tracing so
    ISL discharges shifted stencil reads with ``0 REFUTED`` facts.
    """
    idx_t = tuple(idx)
    ext_t = tuple(extents)
    if len(idx_t) != len(ext_t) or not idx_t:
        raise ValueError(
            f"idx (len={len(idx_t)}) and extents (len={len(ext_t)}) must have "
            "equal length >= 1"
        )
    d = len(idx_t)
    if isinstance(low, Integral) and not isinstance(low, bool):
        low_t = (int(low),) * d
    else:
        low_t = tuple(int(v) for v in low)
    if isinstance(margin, Integral) and not isinstance(margin, bool):
        margin_t = (int(margin),) * d
    else:
        margin_t = tuple(int(v) for v in margin)
    if len(low_t) != d or len(margin_t) != d:
        raise ValueError(
            f"low (len={len(low_t)}) and margin (len={len(margin_t)}) must match "
            f"dim={d}"
        )

    if _open_tracer() is None and all(_is_int_literal(c) for c in idx_t):
        for coord, ext, lo, m in zip(idx_t, ext_t, low_t, margin_t, strict=True):
            c_int = int(coord)
            e_int = _resolve_native_extent(ext)
            if c_int < lo or c_int + m >= e_int:
                return False
        return True

    cond: Any = None
    for coord, ext, lo, m in zip(idx_t, ext_t, low_t, margin_t, strict=True):
        lo_cmp = coord >= lo
        hi_lhs = coord + m if m > 0 else (coord - (-m) if m < 0 else coord)
        hi_cmp = hi_lhs < ext
        axis_cond = lo_cmp & hi_cmp
        cond = axis_cond if cond is None else (cond & axis_cond)
    return cond


def nd_is_interior(
    idx: Sequence[Any],
    extents: Sequence[Any],
    *,
    margin: int = 1,
) -> Any:
    """Shorthand for ``nd_in_bounds(idx, extents, low=margin, margin=margin)``."""
    return nd_in_bounds(idx, extents, low=margin, margin=margin)
