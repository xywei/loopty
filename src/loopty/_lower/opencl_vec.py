"""OpenCL explicit vector-type (float4/float8/...) lowering pass."""

from __future__ import annotations

from typing import Any

import loopy as lp
import numpy as np
import pymbolic.primitives as prim

from loopty._lower.exprs import _names_in
from loopty.named import as_isl, as_isl_set

_OPENCL_VEC_DTYPES: frozenset[np.dtype] = frozenset(
    np.dtype(t)
    for t in (
        np.float32,
        np.float64,
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
    )
)


def _isl_divisible(expr: Any, width: int, assumptions: Any) -> bool:
    """Return True iff ISL proves ``(expr) mod width == 0`` under ``assumptions``."""
    import islpy as isl

    if isinstance(expr, int):
        return expr % width == 0
    if assumptions is None:
        return False
    try:
        a_set = as_isl_set(assumptions)
        param_names = [
            a_set.get_dim_name(isl.dim_type.param, i)
            for i in range(a_set.dim(isl.dim_type.param))
        ]
        names = _names_in(expr)
        if not names.issubset(set(param_names)):
            return False
        param_str = ", ".join(param_names)
        not_div = isl.Set(
            f"[{param_str}] -> {{ : ({expr}) mod {width} != 0 }}"
        )
        return a_set.intersect_params(not_div).is_empty()
    except Exception:
        return False


def _flatten_additive_terms(expr: Any) -> list[Any]:
    """Flatten ``expr`` into additive terms, distributing products over sums."""
    if isinstance(expr, prim.Sum):
        out: list[Any] = []
        for child in expr.children:
            out.extend(_flatten_additive_terms(child))
        return out
    if isinstance(expr, prim.Product):
        acc: list[list[Any]] = [[]]
        for child in expr.children:
            sub_terms = _flatten_additive_terms(child)
            acc = [[*prefix, t] for prefix in acc for t in sub_terms]
        out = []
        for factors in acc:
            coeff = 1
            rest: list[Any] = []
            for f in factors:
                if isinstance(f, int | np.integer):
                    coeff *= int(f)
                elif isinstance(f, prim.Product):
                    for sf in f.children:
                        if isinstance(sf, int | np.integer):
                            coeff *= int(sf)
                        else:
                            rest.append(sf)
                else:
                    rest.append(f)
            if coeff == 0:
                continue
            if not rest:
                out.append(coeff)
            elif coeff == 1:
                out.append(rest[0] if len(rest) == 1 else prim.Product(tuple(rest)))
            else:
                out.append(prim.Product((coeff, *rest)))
        return out or [0]
    return [expr]


def _exact_div_expr(expr: Any, width: int, assumptions: Any) -> Any | None:
    """Divide affine ``expr`` by ``width`` iff every term is provably divisible."""
    terms = _flatten_additive_terms(expr)
    quotients: list[Any] = []
    for term in terms:
        if isinstance(term, int | np.integer):
            ival = int(term)
            if ival % width != 0:
                return None
            if ival != 0:
                quotients.append(ival // width)
            continue
        if isinstance(term, prim.Product):
            factors = list(term.children)
            divided = False
            for idx, factor in enumerate(factors):
                if isinstance(factor, int | np.integer) and int(factor) % width == 0:
                    q_fac = int(factor) // width
                    if q_fac == 1:
                        factors.pop(idx)
                    else:
                        factors[idx] = q_fac
                    divided = True
                    break
            if not divided:
                return None
            if not factors:
                quotients.append(1)
            elif len(factors) == 1:
                quotients.append(factors[0])
            else:
                quotients.append(prim.Product(tuple(factors)))
            continue
        if isinstance(term, prim.Variable) and _isl_divisible(
            term, width, assumptions
        ):
            quotients.append(prim.FloorDiv(term, width))
            continue
        return None
    if not quotients:
        return 0
    return prim.flattened_sum(quotients)


def _split_vec_subscript(
    expr: Any, vec_name: str, width: int, assumptions: Any
) -> Any | None:
    """Decompose ``expr == width * q + vec_name`` and return ``q``, or ``None``."""
    terms = _flatten_additive_terms(expr)
    vec_count = 0
    base_terms: list[Any] = []
    for term in terms:
        if isinstance(term, prim.Variable) and term.name == vec_name:
            vec_count += 1
        else:
            if vec_name in _names_in(term):
                return None
            base_terms.append(term)
    if vec_count != 1:
        return None
    if not base_terms:
        return 0
    return _exact_div_expr(prim.flattened_sum(base_terms), width, assumptions)


def _vec_iname_full_width(entry: Any, vec_iname: str) -> int | None:
    """Return constant width W in (2,4,8,16) if ``vec_iname`` has full lanes [0,W)."""
    import islpy as isl
    from loopy.isl_helpers import static_max_of_pw_aff, static_min_of_pw_aff

    def _const_int(val: Any) -> int | None:
        if isinstance(val, int):
            return val
        raw = as_isl(val)
        if hasattr(raw, "is_cst") and raw.is_cst():
            if hasattr(raw, "get_constant_val"):
                return int(raw.get_constant_val().to_python())
            if hasattr(raw, "as_aff"):
                return int(raw.as_aff().get_constant_val().to_python())
        return None

    try:
        bounds = entry.get_iname_bounds(vec_iname, constants_only=True)
        lo = _const_int(
            static_min_of_pw_aff(bounds.lower_bound_pw_aff, constants_only=True)
        )
        hi = _const_int(
            static_max_of_pw_aff(bounds.upper_bound_pw_aff, constants_only=True)
        )
        if lo is None or hi is None:
            return None
        width = hi - lo + 1
        if lo != 0 or width not in (2, 4, 8, 16):
            return None
    except Exception:
        return None

    # Verify via ISL that no instruction using vec_iname has a partial tail.
    a_set = as_isl_set(entry.assumptions) if entry.assumptions is not None else None
    for insn in entry.instructions:
        if vec_iname not in insn.within_inames:
            continue
        dom_set = as_isl_set(entry.get_inames_domain(insn.within_inames))
        if a_set is not None:
            dom_set, aligned_a = isl.align_two(dom_set, a_set)
            dom_set = dom_set.intersect_params(aligned_a)
        dim_names = [
            dom_set.get_dim_name(isl.dim_type.set, i)
            for i in range(dom_set.dim(isl.dim_type.set))
        ]
        if vec_iname not in dim_names:
            return None
        v_idx = dim_names.index(vec_iname)
        param_names = [
            dom_set.get_dim_name(isl.dim_type.param, i)
            for i in range(dom_set.dim(isl.dim_type.param))
        ]
        projected = dom_set.project_out(isl.dim_type.set, v_idx, 1)
        rebuilt = projected.insert_dims(isl.dim_type.set, v_idx, 1)
        rebuilt = rebuilt.set_dim_name(isl.dim_type.set, v_idx, vec_iname)
        p_str = ", ".join(param_names)
        d_str = ", ".join(dim_names)
        box = isl.Set(
            f"[{p_str}] -> {{ [{d_str}] : 0 <= {vec_iname} < {width} }}"
        )
        if not dom_set.is_equal(rebuilt.intersect(box)):
            return None
    return width


def _default_outer_strides(shape: tuple[Any, ...]) -> list[Any]:
    """Compute C-order element strides for axes ``0 .. len(shape) - 2``."""
    from loopy.kernel.array import FixedStrideArrayDimTag

    strides: list[Any] = []
    for axis in range(len(shape) - 1):
        stride: Any = 1
        for dim in shape[axis + 1 :]:
            stride = dim if stride == 1 else stride * dim
        strides.append(FixedStrideArrayDimTag(stride))
    return strides


def lower_opencl_vector_axes(t_unit: Any) -> Any:
    """Promote aligned unit-stride OpenCL arrays for ``VectorizeTag`` loops."""
    from loopy.kernel.array import FixedStrideArrayDimTag, VectorArrayDimTag
    from loopy.kernel.data import VectorizeTag
    from loopy.symbolic import IdentityMapper, WalkMapper

    from loopty.isl_reading import declining

    if not hasattr(t_unit, "default_entrypoint"):
        return t_unit
    entry = t_unit.default_entrypoint
    if not isinstance(entry.target, lp.OpenCLTarget):
        return t_unit

    vec_inames = [
        name
        for name, iname in entry.inames.items()
        if any(isinstance(tag, VectorizeTag) for tag in iname.tags)
    ]
    if not vec_inames:
        return t_unit

    with declining():
        vec_widths: dict[str, int] = {}
        for vname in vec_inames:
            w = _vec_iname_full_width(entry, vname)
            if w is not None:
                vec_widths[vname] = w
        if not vec_widths:
            return t_unit

        # Collect all array subscripts across all instructions (incl. reductions).
        subscripts_by_arr: dict[str, list[tuple[Any, ...]]] = {}

        class _SubCollector(WalkMapper):
            def map_subscript(self, expr: Any) -> None:
                if isinstance(expr.aggregate, prim.Variable):
                    subscripts_by_arr.setdefault(expr.aggregate.name, []).append(
                        expr.index_tuple
                    )
                super().map_subscript(expr)

        collector = _SubCollector()
        for insn in entry.instructions:
            if hasattr(insn, "assignee"):
                collector(insn.assignee)
            if hasattr(insn, "expression"):
                collector(insn.expression)

        # Determine which arrays can be safely promoted for each vec_iname.
        # Maps arr_name -> (vec_iname, width, single_vec_temp)
        promotions: dict[str, tuple[str, int, bool]] = {}

        def _check_array(arr: Any, *, is_temp: bool) -> None:
            if arr.name in promotions:
                return
            if arr.shape is None or not isinstance(arr.shape, tuple) or not arr.shape:
                return
            try:
                np_dt = np.dtype(arr.dtype.numpy_dtype)
            except Exception:
                return
            if np_dt not in _OPENCL_VEC_DTYPES:
                return
            dim_tags = getattr(arr, "dim_tags", None)
            if dim_tags is not None:
                if any(isinstance(t, VectorArrayDimTag) for t in dim_tags):
                    return
                last_tag = dim_tags[-1]
                if not (
                    isinstance(last_tag, FixedStrideArrayDimTag)
                    and last_tag.stride == 1
                ):
                    return
            subs = subscripts_by_arr.get(arr.name)
            if not subs:
                return
            for vname, width in vec_widths.items():
                if not any(vname in _names_in(idx[-1]) for idx in subs):
                    continue
                new_outer = _exact_div_expr(arr.shape[-1], width, entry.assumptions)
                if new_outer is None:
                    continue
                ok = True
                for idx in subs:
                    if len(idx) != len(arr.shape):
                        ok = False
                        break
                    if any(vname in _names_in(ax) for ax in idx[:-1]):
                        ok = False
                        break
                    q = _split_vec_subscript(
                        idx[-1], vname, width, entry.assumptions
                    )
                    if q is None:
                        ok = False
                        break
                if ok:
                    single_vec = is_temp and arr.shape == (width,)
                    promotions[arr.name] = (vname, width, single_vec)
                    return

        for arg in entry.args:
            if isinstance(arg, lp.ArrayArg):
                _check_array(arg, is_temp=False)
        for temp in entry.temporary_variables.values():
            _check_array(temp, is_temp=True)

        if not promotions:
            return t_unit

        def _promote_arr(arr: Any, width: int, single_vec: bool) -> Any:
            if single_vec:
                return arr.copy(shape=(width,), dim_tags=(VectorArrayDimTag(),))
            new_outer = _exact_div_expr(arr.shape[-1], width, entry.assumptions)
            new_shape = (*arr.shape[:-1], new_outer, width)
            old_tags = getattr(arr, "dim_tags", None)
            if old_tags is not None and len(old_tags) == len(arr.shape):
                outer_tags = list(old_tags[:-1])
            else:
                outer_tags = _default_outer_strides(arr.shape)
            new_tags = (
                *outer_tags,
                FixedStrideArrayDimTag(width),
                VectorArrayDimTag(),
            )
            return arr.copy(shape=new_shape, dim_tags=new_tags)

        new_args = [
            _promote_arr(arg, promotions[arg.name][1], promotions[arg.name][2])
            if arg.name in promotions
            else arg
            for arg in entry.args
        ]
        new_temps = {
            name: (
                _promote_arr(temp, promotions[name][1], promotions[name][2])
                if name in promotions
                else temp
            )
            for name, temp in entry.temporary_variables.items()
        }

        class _VecSubRewriter(IdentityMapper):
            def map_subscript(self, expr: Any) -> Any:
                agg = self.rec(expr.aggregate)
                if isinstance(agg, prim.Variable) and agg.name in promotions:
                    vname, width, single_vec = promotions[agg.name]
                    idx = tuple(self.rec(i) for i in expr.index_tuple)
                    if single_vec:
                        return prim.Subscript(agg, (prim.Variable(vname),))
                    q = _split_vec_subscript(
                        idx[-1], vname, width, entry.assumptions
                    )
                    assert q is not None
                    return prim.Subscript(
                        agg, (*idx[:-1], q, prim.Variable(vname))
                    )
                return prim.Subscript(agg, self.rec(expr.index))

        rewriter = _VecSubRewriter()
        new_insns = [
            insn.with_transformed_expressions(rewriter)
            for insn in entry.instructions
        ]
        silenced = list(entry.silenced_warnings)
        if "v1_scheduler_fallback" not in silenced:
            silenced.append("v1_scheduler_fallback")
        new_entry = entry.copy(
            args=new_args,
            temporary_variables=new_temps,
            instructions=new_insns,
            silenced_warnings=silenced,
        )
        return t_unit.with_kernel(new_entry)
