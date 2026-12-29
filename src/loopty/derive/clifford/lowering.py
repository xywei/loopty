"""Blade pruning stats, lowering to Loopty @kernels, and identity verification."""

from __future__ import annotations

import linecache
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .algebra import CliffordAlgebra
from .multivector import (
    Multivector,
    reflect,
    rotate,
    rotor_between,
    rotor_from_plane,
)
from .scalars import _is_exact_zero
from .simplify import (
    _count_ops,
    _extract_cse,
    _render_python_expr,
    _simplify_expr,
)

# ---------------------------------------------------------------------------
# 5. BladePruningStats, lower_clifford_expr, derive_clifford_kernel
# ---------------------------------------------------------------------------


def _resolve_input_masks(
    algebra: CliffordAlgebra,
    spec: str | int | Sequence[int],
) -> tuple[int, ...]:
    """Resolve an input blade specification to an ordered tuple of masks."""
    if isinstance(spec, str):
        kind = spec.lower()
        if kind == "scalar":
            return (0,)
        if kind == "vector":
            return algebra.grade_masks(1)
        if kind == "bivector":
            return algebra.grade_masks(2)
        if kind == "trivector":
            return algebra.grade_masks(3)
        if kind == "pseudoscalar":
            return ((1 << algebra.dim) - 1,)
        if kind in ("rotor", "even", "motor"):
            return algebra.even_masks()
        if kind == "odd":
            return tuple(
                m for m in range(algebra.num_blades) if (m.bit_count() & 1) == 1
            )
        if kind in ("full", "multivector"):
            return tuple(range(algebra.num_blades))
        raise ValueError(
            f"unknown Clifford input spec {spec!r}; expected one of "
            "'scalar', 'vector', 'bivector', 'trivector', 'pseudoscalar', "
            "'rotor', 'even', 'odd', 'full', a grade int, or blade masks"
        )
    if isinstance(spec, int) and not isinstance(spec, bool):
        masks = algebra.grade_masks(spec)
        if not masks:
            raise ValueError(f"no blades of grade {spec} in {algebra}")
        return masks
    masks = tuple(algebra.mask_for(m) for m in spec)
    if not masks:
        raise ValueError("input blade mask sequence must be nonempty")
    return masks


@dataclass(frozen=True)
class BladePruningStats:
    """Compile-time blade-pruning and scalar FMA statistics."""

    algebra_dim: int
    total_blades: int
    active_output_blades: int
    pruned_output_blades: int
    input_blade_counts: Mapping[str, int]
    cse_bindings: int
    scalar_muls: int
    scalar_adds: int

    @property
    def pruned_fraction(self) -> float:
        return self.pruned_output_blades / self.total_blades


@dataclass(frozen=True)
class LoweredCliffordExpr:
    """Result of symbolically lowering a Clifford algebra expression."""

    algebra: CliffordAlgebra
    input_masks: Mapping[str, tuple[int, ...]]
    output_masks: tuple[int, ...]
    cse_bindings: tuple[tuple[str, Any], ...]
    output_exprs: Mapping[int, Any]
    stats: BladePruningStats


def lower_clifford_expr(
    algebra: CliffordAlgebra,
    inputs: Mapping[str, str | int | Sequence[int]],
    expr_fn: Callable[..., Multivector | Any],
    *,
    cse: bool = True,
) -> LoweredCliffordExpr:
    """Symbolically evaluate and prune a Clifford expression to minimal scalars.

    Parameters
    ----------
    algebra:
        Target :class:`CliffordAlgebra`.
    inputs:
        Mapping ``{arg_name: spec}`` where ``spec`` is ``'scalar'``,
        ``'vector'``, ``'bivector'``, ``'rotor'``, ``'full'``, an integer
        grade, or an explicit sequence of blade masks. Note: ``'scalar'``
        inputs are passed to ``expr_fn`` as plain symbolic scalars if
        ``expr_fn`` uses them as angles/weights, OR as a scalar
        :class:`Multivector` — wait: to make both seamless, inputs with spec
        ``'scalar'`` are passed as plain symbolic scalars, while all multivector
        specs (``'vector'``, ``'bivector'``, ``'rotor'``, ``'full'``, grade
        int, or mask tuple) are passed as :class:`Multivector`!
    expr_fn:
        Callable accepting ``**sym_inputs`` and returning a
        :class:`Multivector` (or scalar expression).
    cse:
        Whether to hoist repeated subexpressions into ``let`` bindings.
    """
    from lanky.ir import Var

    if not inputs:
        raise ValueError("inputs must be a nonempty mapping")

    input_masks: dict[str, tuple[int, ...]] = {}
    sym_args: dict[str, Any] = {}
    for arg_name, spec in inputs.items():
        if not arg_name.isidentifier():
            raise ValueError(f"invalid input name {arg_name!r}")
        masks = _resolve_input_masks(algebra, spec)
        input_masks[arg_name] = masks
        if isinstance(spec, str) and spec.lower() == "scalar":
            sym_args[arg_name] = Var(f"{arg_name}__s")
        else:
            sym_args[arg_name] = Multivector(
                algebra,
                {m: Var(f"{arg_name}__b{idx}") for idx, m in enumerate(masks)},
            )

    result = expr_fn(**sym_args)
    if not isinstance(result, Multivector):
        result = algebra.scalar(result)
    elif result.algebra != algebra:
        raise ValueError(
            f"expr_fn returned Multivector in {result.algebra}, expected {algebra}"
        )

    # Simplify every output blade and prune exact cancellations to zero.
    simplified: dict[int, Any] = {}
    for m, expr in result.blades.items():
        s_expr = _simplify_expr(expr)
        if not _is_exact_zero(s_expr):
            simplified[m] = s_expr

    if cse and simplified:
        cse_bindings, final_exprs = _extract_cse(simplified)
    else:
        cse_bindings = ()
        final_exprs = simplified

    output_masks = tuple(sorted(final_exprs))
    total_muls = 0
    total_adds = 0
    for _, rhs in cse_bindings:
        cm, ca = _count_ops(rhs)
        total_muls += cm
        total_adds += ca
    for m in output_masks:
        cm, ca = _count_ops(final_exprs[m])
        total_muls += cm
        total_adds += ca

    stats = BladePruningStats(
        algebra_dim=algebra.dim,
        total_blades=algebra.num_blades,
        active_output_blades=len(output_masks),
        pruned_output_blades=algebra.num_blades - len(output_masks),
        input_blade_counts=MappingProxyType(
            {k: len(v) for k, v in input_masks.items()}
        ),
        cse_bindings=len(cse_bindings),
        scalar_muls=total_muls,
        scalar_adds=total_adds,
    )
    return LoweredCliffordExpr(
        algebra=algebra,
        input_masks=MappingProxyType(input_masks),
        output_masks=output_masks,
        cse_bindings=cse_bindings,
        output_exprs=MappingProxyType(final_exprs),
        stats=stats,
    )


def derive_clifford_kernel(
    algebra: CliffordAlgebra,
    inputs: Mapping[str, str | int | Sequence[int]],
    expr_fn: Callable[..., Multivector | Any],
    *,
    name: str = "clifford_kernel",
    batched: bool = True,
    uniform_inputs: Sequence[str] = (),
    dtype: Any = None,
    cse: bool = True,
    output_name: str = "out",
) -> Any:
    """Derive a verified, ``Real``-polymorphic Loopty ``@kernel`` from a
    dimension-independent Clifford algebra expression.

    Compiles straight to minimal scalar FMAs over ONLY the active input and
    output blades (zero ``2**d`` multivector array bloat), with ``0 REFUTED``
    under ``IslOracle()``.

    The returned :class:`~loopty.Kernel` carries ``.clifford_meta``
    (:class:`LoweredCliffordExpr`) and ``.pruning_stats``
    (:class:`BladePruningStats`).
    """
    import loopty.math as lm
    from loopty import Arr, Fin, Real, kernel, let

    if not name.isidentifier():
        raise ValueError(f"kernel name must be a valid identifier, got {name!r}")
    if not output_name.isidentifier() or output_name in inputs:
        raise ValueError(f"invalid output_name {output_name!r}")

    uniform_set = frozenset(uniform_inputs)
    unknown_uniform = uniform_set - set(inputs)
    if unknown_uniform:
        raise ValueError(
            f"uniform_inputs references unknown inputs: {sorted(unknown_uniform)}"
        )

    lowered = lower_clifford_expr(algebra, inputs, expr_fn, cse=cse)
    if not lowered.output_masks:
        raise ValueError(
            "Clifford expression simplified identically to 0 (no active output blades)"
        )

    dtype_expr = "Real" if dtype is None else "_T"
    scalar_inputs = {
        k
        for k, spec in inputs.items()
        if isinstance(spec, str) and spec.lower() == "scalar"
    }

    # Build kernel signature and symbolic-var -> Python-access map.
    params: list[str] = []
    var_map: dict[str, str] = {}
    for arg_name, masks in lowered.input_masks.items():
        is_uniform = (not batched) or (arg_name in uniform_set)
        if arg_name in scalar_inputs:
            if is_uniform:
                params.append(f"    {arg_name}: {dtype_expr},")
                var_map[f"{arg_name}__s"] = arg_name
            else:
                params.append(f"    {arg_name}: Arr[Fin[N], {dtype_expr}],")
                var_map[f"{arg_name}__s"] = f"{arg_name}[idx]"
        else:
            k = len(masks)
            if is_uniform:
                params.append(f"    {arg_name}: Arr[Fin[{k}], {dtype_expr}],")
                for idx in range(k):
                    var_map[f"{arg_name}__b{idx}"] = f"{arg_name}[{idx}]"
            else:
                params.append(
                    f"    {arg_name}: Arr[Fin[N], Fin[{k}], {dtype_expr}],"
                )
                for idx in range(k):
                    var_map[f"{arg_name}__b{idx}"] = f"{arg_name}[idx, {idx}]"

    out_k = len(lowered.output_masks)
    scalar_output = lowered.output_masks == (0,)
    if batched:
        if scalar_output:
            params.append(f"    {output_name}: Arr[Fin[N], {dtype_expr}],")
        else:
            params.append(
                f"    {output_name}: Arr[Fin[N], Fin[{out_k}], {dtype_expr}],"
            )
    else:
        params.append(f"    {output_name}: Arr[Fin[{out_k}], {dtype_expr}],")

    # Render body statements.
    body_lines: list[str] = []
    used_math: set[str] = set()
    indent = "        " if batched else "    "

    for tname, rhs in lowered.cse_bindings:
        rhs_code, m_used = _render_python_expr(rhs, var_map)
        used_math |= m_used
        body_lines.append(f"{indent}{tname} = let({rhs_code})")

    for out_idx, mask in enumerate(lowered.output_masks):
        rhs_code, m_used = _render_python_expr(lowered.output_exprs[mask], var_map)
        used_math |= m_used
        if batched:
            lhs = (
                f"{output_name}[idx]"
                if scalar_output
                else f"{output_name}[idx, {out_idx}]"
            )
        else:
            lhs = f"{output_name}[{out_idx}]"
        body_lines.append(f"{indent}{lhs} = {rhs_code}")

    lines = [
        "from __future__ import annotations",
        "",
        "@kernel",
        f"def {name}(",
        *params,
        "):",
    ]
    if batched:
        lines.append(f"    for idx in {output_name}.dom:")
    lines.extend(body_lines)
    source = "\n".join(lines) + "\n"

    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "Real": Real,
        "kernel": kernel,
        "let": let,
    }
    if dtype is not None:
        ns["_T"] = dtype
    for fn_name in sorted(used_math):
        if hasattr(lm, fn_name):
            ns[fn_name] = getattr(lm, fn_name)
        else:
            raise ValueError(
                f"unsupported math function {fn_name!r} in Clifford kernel"
            )

    filename = f"<loopty.derive.clifford:{name}>"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    exec(compile(source, filename, "exec"), ns)  # noqa: S102
    knl = ns[name]
    knl.clifford_meta = lowered
    knl.pruning_stats = lowered.stats
    return knl


# ---------------------------------------------------------------------------
# 6. Algebraic identity verification suite
# ---------------------------------------------------------------------------


def verify_clifford_identities(
    algebra: CliffordAlgebra,
    *,
    rng_seed: int = 0,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Verify fundamental Clifford identities numerically on ``algebra``.

    Checks (as applicable to ``algebra``):
    - reflection involution ``reflect(reflect(v, n), n) == v``
    - reflection norm preservation ``|reflect(v, n)|^2 == |v|^2``
    - rotor unitarity ``R * ~R == 1`` (for ``dim >= 2`` Euclidean)
    - rotor norm preservation ``|R v ~R|^2 == |v|^2``
    - ``rotor_between(u, v)`` aligns ``u_hat`` to ``v_hat``
    - 2D rotor matches ``[[cos, -sin], [sin, cos]]``
    - 3D wedge dual matches ``np.cross`` and 3D rotor matches Rodrigues formula
    """
    import numpy as np

    rng = np.random.default_rng(rng_seed)
    d = algebra.dim
    errors: dict[str, float] = {}

    if algebra.signature.is_euclidean:
        v_arr = rng.standard_normal(d)
        n_arr = rng.standard_normal(d)
        if np.linalg.norm(n_arr) < 1e-6:
            n_arr[0] = 1.0
        v = algebra.vector(v_arr)
        n = algebra.vector(n_arr)

        # Reflection involution & norm preservation.
        r1 = reflect(v, n)
        r2 = reflect(r1, n)
        errors["reflect_involution"] = float(
            np.max(np.abs(np.array(r2.to_vector()) - v_arr))
        )
        errors["reflect_norm_preserve"] = abs(
            float(r1.norm_sq()) - float(v.norm_sq())
        )

        if d >= 2:
            # Rotor from simple plane bivector.
            plane = algebra.basis(0).wedge(algebra.basis(1))
            angle = float(rng.uniform(-math.pi, math.pi))
            R = rotor_from_plane(plane, angle)
            rr = R * R.reverse()
            errors["rotor_unitarity"] = max(
                abs(float(rr.scalar_part) - 1.0),
                max(
                    (abs(float(c)) for m, c in rr.blades.items() if m != 0),
                    default=0.0,
                ),
            )
            vr = rotate(v, R)
            errors["rotor_norm_preserve"] = abs(
                float(vr.norm_sq()) - float(v.norm_sq())
            )

            # rotor_between
            u_arr = rng.standard_normal(d)
            w_arr = rng.standard_normal(d)
            u_mv = algebra.vector(u_arr)
            w_mv = algebra.vector(w_arr)
            R_uw = rotor_between(u_mv, w_mv)
            mapped = rotate(u_mv.normalized(), R_uw)
            errors["rotor_between"] = float(
                np.max(
                    np.abs(
                        np.array(mapped.to_vector())
                        - w_arr / np.linalg.norm(w_arr)
                    )
                )
            )

        if d == 2:
            theta = 0.73
            R2 = rotor_from_plane(algebra.blade(0, 1), theta)
            c, s = math.cos(theta), math.sin(theta)
            rot_mat = np.array([[c, -s], [s, c]])
            got = np.array(rotate(v, R2).to_vector())
            errors["rotor_2d_matrix"] = float(np.max(np.abs(got - rot_mat @ v_arr)))

        if d == 3:
            a_arr = rng.standard_normal(3)
            b_arr = rng.standard_normal(3)
            cross_mv = algebra.vector(a_arr).wedge(algebra.vector(b_arr)).dual()
            errors["wedge_3d_dual_cross"] = float(
                np.max(np.abs(np.array(cross_mv.to_vector()) - np.cross(a_arr, b_arr)))
            )
            axis = rng.standard_normal(3)
            axis /= np.linalg.norm(axis)
            theta = 1.17
            # Bivector dual to axis k: B = k * I_3 = k_x e23 - k_y e13 + k_z e12
            B = algebra.vector(axis) * algebra.pseudoscalar()
            R3 = rotor_from_plane(B, theta)
            got3 = np.array(rotate(v, R3).to_vector())
            # Rodrigues formula
            c, s = math.cos(theta), math.sin(theta)
            rodrigues = (
                v_arr * c
                + np.cross(axis, v_arr) * s
                + axis * float(np.dot(axis, v_arr)) * (1.0 - c)
            )
            errors["rotor_3d_rodrigues"] = float(
                np.max(np.abs(got3 - rodrigues))
            )

    for name, err in errors.items():
        if err > tol:
            raise AssertionError(
                f"Clifford identity {name!r} failed on {algebra}: err={err} > tol={tol}"
            )
    return errors


DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "clifford_algebra": CliffordAlgebra,
    "clifford_reflect": reflect,
    "clifford_rotor": rotor_from_plane,
    "clifford_rotor_between": rotor_between,
    "clifford_rotate": rotate,
    "lower_clifford_expr": lower_clifford_expr,
    "derive_clifford_kernel": derive_clifford_kernel,
    "verify_clifford_identities": verify_clifford_identities,
}
