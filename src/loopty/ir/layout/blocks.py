"""Sub-byte dtypes, ISL bijection transforms, and block/quantized layouts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ir import Comparison as _lanky_Comparison
from lanky.ir import FloorDiv as _lanky_FloorDiv
from lanky.ir import Product as _lanky_Product
from lanky.ir import Remainder as _lanky_Remainder
from lanky.ir import Subscript as _lanky_Subscript
from lanky.ir import Var as _lanky_Var
from lanky.ledger import (
    Fact,
    Status,
    fact_id,
)

from loopty.ir import idx
from loopty.ir.expr import (
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.expr import Select as _loopty_Select

from .poly import LayoutError


@dataclass(frozen=True)
class SubByteDType:
    """Bounded sub-byte integer element type backed by ``Fin[2**bits]``."""

    name: str
    bits: int
    signed: bool
    min_val: int
    max_val: int
    bias: int = 0

    @property
    def bound(self) -> int:
        """Cardinality of the backing ``Fin`` domain (``16`` for 4-bit types)."""
        return 1 << self.bits

    @property
    def fin_type(self) -> Any:
        """Backing bounded index sort (``Fin[16]`` for 4-bit types)."""
        return idx.Fin[self.bound]

    @property
    def values_per_byte(self) -> int:
        return 8 // self.bits

    @property
    def storage_dtype(self) -> Any:
        import numpy as np

        return np.dtype(np.uint8)

    @property
    def unpacked_dtype(self) -> Any:
        import numpy as np

        return np.dtype(np.int8 if self.signed else np.uint8)

    def _validate_range(self, arr: Any) -> Any:
        import numpy as np

        a = np.asarray(arr)
        if not np.issubdtype(a.dtype, np.integer):
            raise ValueError(
                f"{self.name}.pack requires an integer array, got dtype {a.dtype}"
            )
        if a.size > 0:
            lo = int(a.min())
            hi = int(a.max())
            if lo < self.min_val or hi > self.max_val:
                raise ValueError(
                    f"{self.name} values must lie in [{self.min_val}, {self.max_val}], "
                    f"got range [{lo}, {hi}]"
                )
        return a

    def pack(
        self,
        arr: Any,
        *,
        mode: str = "nibble",
        block_size: int = 32,
    ) -> Any:
        """Pack an integer array of ``[min_val, max_val]`` into ``uint8`` bytes."""
        import numpy as np

        a = self._validate_range(arr)
        if a.ndim == 0:
            raise ValueError(f"{self.name}.pack requires at least a 1D array")
        last = a.shape[-1]
        mask = (1 << self.bits) - 1
        u = (a.astype(np.int32) + self.bias).astype(np.uint8) & np.uint8(mask)

        if mode == "nibble":
            if last % 2 != 0:
                raise ValueError(
                    f"{self.name}.pack(mode='nibble') requires an even last-axis "
                    f"length, got {last}"
                )
            pairs = u.reshape(*a.shape[:-1], last // 2, 2)
            packed = (pairs[..., 0] | (pairs[..., 1] << np.uint8(self.bits))).astype(
                np.uint8
            )
            return np.ascontiguousarray(packed)

        if mode == "split_half":
            if block_size <= 0 or block_size % 2 != 0:
                raise ValueError(
                    f"block_size must be a positive even integer, got {block_size}"
                )
            if last % block_size != 0:
                raise ValueError(
                    f"{self.name}.pack(mode='split_half', block_size={block_size}) "
                    f"requires last-axis length divisible by {block_size}, got {last}"
                )
            half = block_size // 2
            n_blocks = last // block_size
            blocks = u.reshape(*a.shape[:-1], n_blocks, block_size)
            lo = blocks[..., :half]
            hi = blocks[..., half:]
            packed = (lo | (hi << np.uint8(self.bits))).astype(np.uint8)
            return np.ascontiguousarray(
                packed.reshape(*a.shape[:-1], n_blocks * half)
            )

        raise ValueError(
            f"unknown packing mode {mode!r}; expected 'nibble' or 'split_half'"
        )

    def unpack(
        self,
        packed: Any,
        *,
        mode: str = "nibble",
        block_size: int = 32,
    ) -> Any:
        """Unpack ``uint8`` bytes back to exact ``[min_val, max_val]`` values."""
        import numpy as np

        p = np.asarray(packed)
        if p.dtype != np.uint8:
            raise ValueError(
                f"{self.name}.unpack requires uint8 input, got dtype {p.dtype}"
            )
        if p.ndim == 0:
            raise ValueError(f"{self.name}.unpack requires at least a 1D array")
        mask = np.uint8((1 << self.bits) - 1)
        shift = np.uint8(self.bits)
        lo = p & mask
        hi = (p >> shift) & mask

        if mode == "nibble":
            out = np.empty((*p.shape[:-1], p.shape[-1] * 2), dtype=np.uint8)
            out[..., 0::2] = lo
            out[..., 1::2] = hi
        elif mode == "split_half":
            if block_size <= 0 or block_size % 2 != 0:
                raise ValueError(
                    f"block_size must be a positive even integer, got {block_size}"
                )
            half = block_size // 2
            if p.shape[-1] % half != 0:
                raise ValueError(
                    f"{self.name}.unpack(mode='split_half', block_size={block_size}) "
                    f"requires packed last-axis length divisible by {half}, got "
                    f"{p.shape[-1]}"
                )
            n_blocks = p.shape[-1] // half
            lo_b = lo.reshape(*p.shape[:-1], n_blocks, half)
            hi_b = hi.reshape(*p.shape[:-1], n_blocks, half)
            out = np.concatenate([lo_b, hi_b], axis=-1).reshape(
                *p.shape[:-1], n_blocks * block_size
            )
        else:
            raise ValueError(
                f"unknown packing mode {mode!r}; expected 'nibble' or 'split_half'"
            )

        if self.signed:
            return (out.astype(np.int16) - self.bias).astype(np.int8)
        return out.astype(np.uint8)


#: Unsigned 4-bit integer in ``[0, 15]``, backed by ``Fin[16]``.
UInt4 = SubByteDType(
    name="UInt4",
    bits=4,
    signed=False,
    min_val=0,
    max_val=15,
    bias=0,
)


#: Signed 4-bit integer in ``[-8, 7]``, stored as biased ``u4 = v + 8`` in ``Fin[16]``.
Int4 = SubByteDType(
    name="Int4",
    bits=4,
    signed=True,
    min_val=-8,
    max_val=7,
    bias=8,
)


def _prove_isl_bijection(
    name: str,
    isl_map: isl.Map,
    packed_domain: isl.Set,
) -> Fact:
    """Formally prove in ISL that ``isl_map`` is a bijection onto ``packed_domain``."""
    from loopty.schedule import IllegalCast

    m = isl_map.align_params(packed_domain.get_space())
    target = packed_domain.align_params(m.get_space())

    # 1. Single-valuedness (well-defined function)
    if not m.is_single_valued():
        raise IllegalCast(
            f"layout {name!r} is not single-valued: {m}",
        )

    # 2. In-bounds: range(m) ⊆ target
    oob = m.range().subtract(target)
    if not oob.is_empty():
        pt = oob.lexmin().sample_point()
        raise IllegalCast(
            f"layout {name!r} maps a logical cell outside its packed buffer "
            f"(ISL counterexample: {pt})",
        )

    # 3. Injectivity: no two distinct logical cells map to the same packed cell
    if not m.is_injective():
        same_addr = m.apply_range(m.reverse())
        ident = isl.Map.identity(same_addr.get_space())
        collision = same_addr.subtract(ident)
        witness = (
            str(collision.wrap().lexmin().sample_point())
            if not collision.is_empty()
            else str(m)
        )
        raise IllegalCast(
            f"layout {name!r} is not injective: two logical cells collide at the "
            f"same packed address (ISL counterexample: {witness})",
        )

    # 4. Surjectivity: target ⊆ range(m)
    uncovered = target.subtract(m.range())
    if not uncovered.is_empty():
        pt = uncovered.lexmin().sample_point()
        raise IllegalCast(
            f"layout {name!r} is not surjective onto its packed domain "
            f"(ISL counterexample uncovered address: {pt})",
        )

    # Final sanity confirmation via isl.Map.is_bijective()
    if not m.is_bijective():
        raise IllegalCast(f"layout {name!r} failed ISL bijectivity check: {m}")

    return Fact(
        id=fact_id("layout-bijective", name, detail="isl"),
        kind="layout-bijective",
        statement=(
            f"layout transform {name} is a bijection over its declared symbolic domain"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=name,
    )


class LayoutTransform:
    """Checked affine layout bijection with ISL proof, host packer, and kernel rem..."""

    def __init__(
        self,
        name: str,
        isl_map: isl.Map | str,
        packed_domain: isl.Set | str,
    ) -> None:
        self.name = name
        self.isl_map: isl.Map = (
            isl.Map(isl_map) if isinstance(isl_map, str) else isl_map
        )
        self.packed_domain: isl.Set = (
            isl.Set(packed_domain)
            if isinstance(packed_domain, str)
            else packed_domain
        )
        self.fact: Fact = _prove_isl_bijection(
            self.name, self.isl_map, self.packed_domain
        )
        self.isl_proved: bool = True

    @property
    def facts(self) -> tuple[Fact, ...]:
        return (self.fact,)

    def pack(self, host_array: Any) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__}.pack must be implemented by a concrete layout"
        )

    def unpack(self, packed_array: Any) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__}.unpack must be implemented by a concrete layout"
        )

    def remap_kernel(
        self,
        kernel: Any,
        arg_name: str,
        *,
        name: str | None = None,
    ) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__}.remap_kernel must be implemented by a subclass"
        )


def _map_term_expr(expr: Any, on_subscript: Any) -> Any:
    """Rewrite a Loopty term expression, applying ``on_subscript(mapper, node)``."""
    from loopty.ir.visitor import ExprRewriter

    class _Mapper(ExprRewriter):
        def rec(self, node: Any) -> Any:
            return self.visit(node)

        def visit_Subscript(self, node: prim.Subscript) -> Any:
            return on_subscript(self, node)

    return _Mapper().visit(expr)


def _rewrite_subscript_for_layout(
    expr: Any,
    arg_name: str,
    index_fn: Any,
) -> Any:
    """Recursively rewrite ``arg_name[r, k]`` reads in ``expr`` via ``index_fn``."""
    def _on_sub(mapper: Any, node: prim.Subscript) -> Any:
        if (
            isinstance(node.aggregate, VAR_TYPES)
            and node.aggregate.name == arg_name
        ):
            raw_idx = node.index if isinstance(node.index, tuple) else (node.index,)
            return index_fn(tuple(mapper.rec(i) for i in raw_idx))
        return mapper.generic_visit(node)

    return _map_term_expr(expr, _on_sub)


class RowBlockLayout(LayoutTransform):
    """Checked 2D row-block / tile-interleaved layout transform."""

    def __init__(
        self,
        tile_r: int = 4,
        block_k: int = 32,
        *,
        order: str = "rt_kb_ri_ki",
        name: str | None = None,
    ) -> None:
        if not isinstance(tile_r, int) or tile_r <= 0:
            raise ValueError(f"tile_r must be a positive integer, got {tile_r!r}")
        if not isinstance(block_k, int) or block_k <= 0:
            raise ValueError(f"block_k must be a positive integer, got {block_k!r}")
        if order not in ("rt_kb_ri_ki", "rt_kb_ki_ri"):
            raise ValueError(
                f"order must be 'rt_kb_ri_ki' or 'rt_kb_ki_ri', got {order!r}"
            )
        self.tile_r = tile_r
        self.block_k = block_k
        self.order = order

        if order == "rt_kb_ri_ki":
            map_str = (
                f"[m_t, k_b] -> {{ [r, k] -> "
                f"[floor(r / {tile_r}), floor(k / {block_k}), "
                f"r mod {tile_r}, k mod {block_k}] : "
                f"m_t >= 0 and k_b >= 0 and "
                f"0 <= r < {tile_r} * m_t and 0 <= k < {block_k} * k_b }}"
            )
            dom_str = (
                f"[m_t, k_b] -> {{ [rt, kb, ri, ki] : "
                f"m_t >= 0 and k_b >= 0 and "
                f"0 <= rt < m_t and 0 <= kb < k_b and "
                f"0 <= ri < {tile_r} and 0 <= ki < {block_k} }}"
            )
        else:
            map_str = (
                f"[m_t, k_b] -> {{ [r, k] -> "
                f"[floor(r / {tile_r}), floor(k / {block_k}), "
                f"k mod {block_k}, r mod {tile_r}] : "
                f"m_t >= 0 and k_b >= 0 and "
                f"0 <= r < {tile_r} * m_t and 0 <= k < {block_k} * k_b }}"
            )
            dom_str = (
                f"[m_t, k_b] -> {{ [rt, kb, ki, ri] : "
                f"m_t >= 0 and k_b >= 0 and "
                f"0 <= rt < m_t and 0 <= kb < k_b and "
                f"0 <= ki < {block_k} and 0 <= ri < {tile_r} }}"
            )

        super().__init__(
            name or f"RowBlockLayout({tile_r}x{block_k},{order})",
            map_str,
            dom_str,
        )

    def packed_shape(self, shape: tuple[int, int]) -> tuple[int, int, int, int]:
        m, k = shape
        if m % self.tile_r != 0 or k % self.block_k != 0:
            raise ValueError(
                f"shape {shape} is not divisible by "
                f"(tile_r={self.tile_r}, block_k={self.block_k})"
            )
        if self.order == "rt_kb_ri_ki":
            return (m // self.tile_r, k // self.block_k, self.tile_r, self.block_k)
        return (m // self.tile_r, k // self.block_k, self.block_k, self.tile_r)

    def pack(self, host_array: Any) -> Any:
        """Repack a 2D logical array ``(M, K)`` into the 4D tiled buffer."""
        import numpy as np

        arr = np.asarray(host_array)
        if arr.ndim != 2:
            raise ValueError(
                f"{self.name}.pack expects a 2D array, got shape {arr.shape}"
            )
        m, k = arr.shape
        if m % self.tile_r != 0 or k % self.block_k != 0:
            raise ValueError(
                f"array shape {arr.shape} is not divisible by "
                f"(tile_r={self.tile_r}, block_k={self.block_k})"
            )
        m_t = m // self.tile_r
        k_b = k // self.block_k
        tiled = arr.reshape(m_t, self.tile_r, k_b, self.block_k)
        if self.order == "rt_kb_ri_ki":
            out = tiled.transpose(0, 2, 1, 3)
        else:
            out = tiled.transpose(0, 2, 3, 1)
        return np.ascontiguousarray(out)

    def unpack(self, packed_array: Any) -> Any:
        """Inverse of :meth:`pack`: restore the original 2D ``(M, K)`` array."""
        import numpy as np

        arr = np.asarray(packed_array)
        if arr.ndim != 4:
            raise ValueError(
                f"{self.name}.unpack expects a 4D packed array, got shape {arr.shape}"
            )
        if self.order == "rt_kb_ri_ki":
            m_t, k_b, tr, bk = arr.shape
            if tr != self.tile_r or bk != self.block_k:
                raise ValueError(
                    f"packed inner tile {(tr, bk)} does not match "
                    f"({self.tile_r}, {self.block_k})"
                )
            restored = arr.transpose(0, 2, 1, 3).reshape(m_t * tr, k_b * bk)
        else:
            m_t, k_b, bk, tr = arr.shape
            if tr != self.tile_r or bk != self.block_k:
                raise ValueError(
                    f"packed inner tile {(bk, tr)} does not match "
                    f"({self.block_k}, {self.tile_r})"
                )
            restored = arr.transpose(0, 3, 1, 2).reshape(m_t * tr, k_b * bk)
        return np.ascontiguousarray(restored)

    def _packed_subscript_expr(
        self, arg_name: str, r_expr: Any, k_expr: Any
    ) -> Any:
        rt = _lanky_FloorDiv(r_expr, self.tile_r)
        kb = _lanky_FloorDiv(k_expr, self.block_k)
        ri = _lanky_Remainder(r_expr, self.tile_r)
        ki = _lanky_Remainder(k_expr, self.block_k)
        if self.order == "rt_kb_ri_ki":
            return _lanky_Subscript(_lanky_Var(arg_name), (rt, kb, ri, ki))
        return _lanky_Subscript(_lanky_Var(arg_name), (rt, kb, ki, ri))

    def _packed_axes(self, m_t_expr: Any, k_b_expr: Any) -> tuple[Any, ...]:
        if self.order == "rt_kb_ri_ki":
            return (m_t_expr, k_b_expr, self.tile_r, self.block_k)
        return (m_t_expr, k_b_expr, self.block_k, self.tile_r)

    def _packed_dtype(self, orig_dtype: Any) -> Any:
        return orig_dtype

    def remap_kernel(
        self,
        kernel: Any,
        arg_name: str,
        *,
        name: str | None = None,
    ) -> Any:
        """Rewrite ``kernel`` so ``arg_name`` is accessed through this packed layout."""
        import numbers

        from loopty.ir.term import ArrType
        from loopty.schedule import IllegalCast
        from loopty.schedule.fusion import (
            FusionError,
            _Body,
            _build_size_to_dom_expr,
            _compile_kernel_from_source,
            _discharge_obligations,
            _ExprSubstitutor,
            _format_conditions,
            _format_local_decls,
            _format_param_sig,
            _render_expr,
            _resolve_loop_iterable,
        )
        from loopty.schedule.rewrites import Origin, kept, rewritten

        term = kernel.term
        param_map = dict(term.params)
        if arg_name not in param_map or not isinstance(param_map[arg_name], ArrType):
            raise LayoutError(
                f"{arg_name!r} is not an array parameter of kernel {term.name!r}"
            )
        target_type = param_map[arg_name]
        if target_type.ndim != 2:
            raise LayoutError(
                f"{self.name}.remap_kernel requires a 2D array parameter, "
                f"but {arg_name!r} is {target_type.ndim}D"
            )

        ax0, ax1 = target_type.axes
        existing_names = (
            set(term.sizes)
            | {p for p, _ in term.params}
            | {t for t, _ in term.temporaries}
        )

        def _fresh(base: str) -> str:
            cand = base
            n = 0
            while cand in existing_names:
                cand = f"{base}_{n}"
                n += 1
            existing_names.add(cand)
            return cand

        # Build size substitution: m -> tile_r * m_t, k -> block_k * k_b
        size_sub: dict[str, Any] = {}
        size_str_sub: dict[str, str] = {}

        if isinstance(ax0, VAR_TYPES):
            m_t_name = _fresh(f"{ax0.name}_t")
            m_t_expr: Any = _lanky_Var(m_t_name)
            size_sub[ax0.name] = _lanky_Product((self.tile_r, m_t_expr))
            size_str_sub[ax0.name] = f"({self.tile_r} * {m_t_name})"
        elif isinstance(ax0, numbers.Integral):
            if int(ax0) % self.tile_r != 0:
                raise IllegalCast(
                    f"static axis 0 extent {int(ax0)} of {arg_name!r} is not "
                    f"divisible by tile_r={self.tile_r}"
                )
            m_t_expr = int(ax0) // self.tile_r
        else:
            raise LayoutError(
                f"unsupported symbolic axis 0 expression {ax0!r} on {arg_name!r}"
            )

        if isinstance(ax1, VAR_TYPES):
            k_b_name = _fresh(f"{ax1.name}_b")
            k_b_expr: Any = _lanky_Var(k_b_name)
            size_sub[ax1.name] = _lanky_Product((self.block_k, k_b_expr))
            size_str_sub[ax1.name] = f"({self.block_k} * {k_b_name})"
        elif isinstance(ax1, numbers.Integral):
            if int(ax1) % self.block_k != 0:
                raise IllegalCast(
                    f"static axis 1 extent {int(ax1)} of {arg_name!r} is not "
                    f"divisible by block_k={self.block_k}"
                )
            k_b_expr = int(ax1) // self.block_k
        else:
            raise LayoutError(
                f"unsupported symbolic axis 1 expression {ax1!r} on {arg_name!r}"
            )

        sub_mapper = _ExprSubstitutor(size_sub)

        # Build remapped parameters and scratch
        new_params: list[tuple[str, Any]] = []
        for pname, ptype in term.params:
            if pname == arg_name:
                new_params.append(
                    (
                        pname,
                        ArrType(
                            axes=self._packed_axes(m_t_expr, k_b_expr),
                            dtype=self._packed_dtype(target_type.dtype),
                            ragged=(False, False, False, False),
                        ),
                    )
                )
            elif isinstance(ptype, ArrType):
                new_params.append(
                    (
                        pname,
                        ArrType(
                            axes=tuple(sub_mapper.rec(ax) for ax in ptype.axes),
                            dtype=ptype.dtype,
                            ragged=ptype.ragged,
                            domain=ptype.domain,
                            layout=ptype.layout,
                        ),
                    )
                )
            else:
                new_params.append((pname, ptype))

        new_scratch = [
            (
                tname,
                ArrType(
                    axes=tuple(sub_mapper.rec(ax) for ax in ttype.axes),
                    dtype=ttype.dtype,
                    ragged=ttype.ragged,
                    domain=ttype.domain,
                    layout=ttype.layout,
                ),
            )
            for tname, ttype in term.temporaries
        ]

        dom_lookup, size_lookup = _build_size_to_dom_expr(new_params, new_scratch)
        # Register original size expressions -> Fin.loop(tile * tiled_dim)
        if isinstance(ax0, VAR_TYPES):
            m_t_size_ref = size_lookup.get(
                _render_expr(m_t_expr), f"{arg_name}.dom.size"
            )
            size_lookup[ax0.name] = f"({self.tile_r} * {m_t_size_ref})"
        if isinstance(ax1, VAR_TYPES):
            k_b_size_ref = size_lookup.get(
                _render_expr(k_b_expr), f"{arg_name}.dom[0].size"
            )
            size_lookup[ax1.name] = f"({self.block_k} * {k_b_size_ref})"

        def _remap_access(indices: tuple[Any, ...]) -> Any:
            if len(indices) != 2:
                raise LayoutError(
                    f"expected 2D access to {arg_name!r}, got {len(indices)}D"
                )
            return self._packed_subscript_expr(arg_name, indices[0], indices[1])

        def _subst_bound_str(bstr: str) -> str:
            def repl(match: re.Match[str]) -> str:
                tok = match.group(0)
                return size_str_sub.get(tok, tok)

            return re.sub(r"\b[A-Za-z_]\w*\b", repl, bstr)

        body_lines = [
            *_format_local_decls(new_scratch),
            *_format_conditions([(term, size_sub)], size_lookup),
        ]
        body = _Body(
            body_lines,
            lambda high: _resolve_loop_iterable(
                _subst_bound_str(high), dom_lookup, size_lookup
            ),
            [(term, {})],
        )
        for stmt in term.stmts:
            if stmt.assignee.array == arg_name and not isinstance(
                self._packed_subscript_expr(arg_name, 0, 0), SUBSCRIPT_TYPES
            ):
                raise LayoutError(
                    f"{term.name} stores into {arg_name}, and {self.name} holds two "
                    f"values of {arg_name} in one byte. Compute the values in an "
                    "array of their own and pack that one"
                )
            try:
                indent = body.enter(term, stmt)
            except FusionError as exc:
                raise LayoutError(str(exc.summary)) from exc

            if stmt.guard is not None:
                g_sub = _rewrite_subscript_for_layout(
                    sub_mapper.rec(stmt.guard), arg_name, _remap_access
                )
                g_s = _render_expr(
                    g_sub, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
                body_lines.append(f"{indent}if {g_s}:")
                indent += "    "

            rhs_sub = _rewrite_subscript_for_layout(
                sub_mapper.rec(stmt.expr), arg_name, _remap_access
            )
            rhs_s = _render_expr(
                rhs_sub, dom_lookup=dom_lookup, size_lookup=size_lookup
            )

            if stmt.assignee.array == arg_name:
                remapped_lhs = _remap_access(
                    tuple(sub_mapper.rec(i) for i in stmt.assignee.indices)
                )
                lhs_s = _render_expr(
                    remapped_lhs, dom_lookup=dom_lookup, size_lookup=size_lookup
                )
            else:
                lhs_idx = ", ".join(
                    _render_expr(
                        sub_mapper.rec(i),
                        dom_lookup=dom_lookup,
                        size_lookup=size_lookup,
                    )
                    for i in stmt.assignee.indices
                )
                lhs_s = f"{stmt.assignee.array}[{lhs_idx}]"
            body_lines.append(f"{indent}{lhs_s} = {rhs_s}")

        remapped_name = name or f"{term.name}_{arg_name}_packed"
        sig_str = _format_param_sig(new_params)
        source = (
            f"@kernel\n"
            f"def {remapped_name}(\n"
            f"{sig_str}\n"
            f"):\n" + "\n".join(body_lines)
        )

        extra_ns: dict[str, Any] = {}
        fn = getattr(kernel, "fn", None)
        if fn is not None and hasattr(fn, "__globals__"):
            for k, v in fn.__globals__.items():
                if not k.startswith("__") and k not in extra_ns:
                    extra_ns[k] = v

        remapped = _compile_kernel_from_source(source, remapped_name, extra_ns)
        obligations = _discharge_obligations(remapped.term)
        refuted = [f for f in obligations if f.status == Status.REFUTED]
        if refuted:
            details = "; ".join(f"{f.id}: {f.statement}" for f in refuted)
            raise IllegalCast(
                f"remapped kernel {remapped_name!r} failed obligation check: {details}"
            )
        row, column = _lanky_Var("_row"), _lanky_Var("_column")
        read = self._packed_subscript_expr(arg_name, row, column)
        step = f"{self.name}.remap_kernel({term.name}, {arg_name!r})"
        if len(term.stmts) != len(remapped.term.stmts):
            raise IllegalCast(f"{step} lost a statement of {term.name}")
        rewritten(
            term,
            remapped.term,
            kept(
                term,
                remapped.term,
                step,
                {
                    new.id: Origin(
                        old.id,
                        tuple(
                            (loop, _lanky_Var(made))
                            for loop, made in zip(old.inames, new.inames, strict=True)
                        ),
                    )
                    for old, new in zip(term.stmts, remapped.term.stmts, strict=True)
                },
                sizes=tuple(size_sub.items()),
                laid=((arg_name, ("_row", "_column"), read),),
                retyped=() if isinstance(read, SUBSCRIPT_TYPES) else (arg_name,),
            ),
        )
        remapped.layout_transform = self
        remapped.layout_source = source
        remapped.layout_obligations = obligations
        remapped.isl_proved = True
        return remapped


class TilePackLayout(RowBlockLayout):
    """Checked 2D tile-packing layout ``(r, c) -> (r // tr, c // tc, r % tr, ...)``."""

    def __init__(
        self,
        tile_r: int = 4,
        tile_c: int = 4,
        *,
        name: str | None = None,
    ) -> None:
        self.tile_c = tile_c
        super().__init__(
            tile_r=tile_r,
            block_k=tile_c,
            order="rt_kb_ri_ki",
            name=name or f"TilePackLayout({tile_r}x{tile_c})",
        )


class QuantBlockLayout(RowBlockLayout):
    """Checked 2D row-block layout with sub-byte ``UInt4`` / ``Int4`` packing."""

    def __init__(
        self,
        tile_r: int = 4,
        block_k: int = 32,
        *,
        element_type: SubByteDType = UInt4,
        pack_mode: str = "split_half",
        name: str | None = None,
    ) -> None:
        if not isinstance(element_type, SubByteDType):
            raise TypeError(
                f"element_type must be a SubByteDType (UInt4 or Int4), "
                f"got {element_type!r}"
            )
        if block_k % 2 != 0:
            raise ValueError(
                f"QuantBlockLayout requires even block_k for 4-bit packing, "
                f"got {block_k}"
            )
        if pack_mode not in ("nibble", "split_half"):
            raise ValueError(
                f"pack_mode must be 'nibble' or 'split_half', got {pack_mode!r}"
            )
        self.element_type = element_type
        self.pack_mode = pack_mode
        super().__init__(
            tile_r=tile_r,
            block_k=block_k,
            order="rt_kb_ri_ki",
            name=name
            or f"QuantBlockLayout({tile_r}x{block_k},{element_type.name},{pack_mode})",
        )

    def pack(self, host_array: Any) -> Any:
        tiled = super().pack(host_array)
        return self.element_type.pack(
            tiled, mode=self.pack_mode, block_size=self.block_k
        )

    def unpack(self, packed_array: Any) -> Any:
        unpacked_tiled = self.element_type.unpack(
            packed_array, mode=self.pack_mode, block_size=self.block_k
        )
        return super().unpack(unpacked_tiled)

    def _packed_axes(self, m_t_expr: Any, k_b_expr: Any) -> tuple[Any, ...]:
        return (m_t_expr, k_b_expr, self.tile_r, self.block_k // 2)

    def _packed_dtype(self, orig_dtype: Any) -> Any:
        import numpy as np

        return np.uint8

    def _packed_subscript_expr(
        self, arg_name: str, r_expr: Any, k_expr: Any
    ) -> Any:
        rt = _lanky_FloorDiv(r_expr, self.tile_r)
        kb = _lanky_FloorDiv(k_expr, self.block_k)
        ri = _lanky_Remainder(r_expr, self.tile_r)
        ki = _lanky_Remainder(k_expr, self.block_k)
        if self.pack_mode == "nibble":
            byte_idx = _lanky_FloorDiv(ki, 2)
            sel = _lanky_Remainder(ki, 2)
        else:
            half = self.block_k // 2
            byte_idx = _lanky_Remainder(ki, half)
            sel = _lanky_FloorDiv(ki, half)
        raw_byte = _lanky_Subscript(
            _lanky_Var(arg_name), (rt, kb, ri, byte_idx)
        )
        # Pure integer arithmetic avoids Loopty's `&` logical-connective rule
        # and lowers to single-cycle shift/mask on uint8_t in C/Wasm.
        nibble = _loopty_Select(
            _lanky_Comparison(sel, "==", 1),
            _lanky_FloorDiv(raw_byte, 16),
            _lanky_Remainder(raw_byte, 16),
        )
        if self.element_type.bias:
            from loopty.ir.term import Difference

            return Difference((nibble, -float(self.element_type.bias)))
        return nibble
