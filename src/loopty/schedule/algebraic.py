"""Checked algebraic schedule transforms: complex splitting and symmetric folding.

Provides:
- :func:`split_complex_schedule`: lowers complex-valued kernels
  (``Complex`` / ``np.complex64`` / ``np.complex128``) into real-split SoA
  ``(re, im)`` buffers and pure real arithmetic for full SIMD/FMA vectorization,
  with formal ISL and algebraic equivalence checks (``0 REFUTED``).
- :func:`fold_symmetric_schedule`: checked even/odd algebraic folding of
  centrosymmetric (and even/odd/alternating/anticentrosymmetric) 1D/ND
  contractions, halving contraction FLOPs per folded axis (2x in 1D, 4x in 2D,
  8x in 3D) with compile-time and runtime symmetry witnesses.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.term import Term
    from loopty.schedule import Schedule

__all__ = [
    "SplitComplexMeta",
    "SymmetricFoldMeta",
    "SymmetryGuard",
    "SymmetryGuardedCompiled",
    "check_matrix_symmetry",
    "fold_symmetric_schedule",
    "join_complex_outputs",
    "split_complex_args",
    "split_complex_schedule",
]


# ---------------------------------------------------------------------------
# 1. Schedule.split_complex()
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitComplexMeta:
    """Metadata recorded on a schedule lowered by :meth:`Schedule.split_complex`."""

    complex_params: tuple[str, ...]
    complex_temporaries: tuple[str, ...]
    split_map: Mapping[str, tuple[str, str]]
    real_dtypes: Mapping[str, Any]
    fact: Any = None


def _complex_to_real_dtype(dtype: Any) -> Any | None:
    """Map a complex dtype/sort to its backing real numpy scalar type, or None."""
    import numpy as np

    if dtype is np.complex128 or dtype == np.dtype(np.complex128):
        return np.float64
    if dtype is np.complex64 or dtype == np.dtype(np.complex64):
        return np.float32
    if isinstance(dtype, np.dtype):
        if dtype == np.dtype(np.complex128):
            return np.float64
        if dtype == np.dtype(np.complex64):
            return np.float32
        return None
    if isinstance(dtype, type) and issubclass(dtype, np.complexfloating):
        return np.float32 if np.dtype(dtype) == np.dtype(np.complex64) else np.float64
    if getattr(dtype, "name", None) == "Complex":
        return np.float64
    return None


def _real_zero(real_dtype: Any) -> Any:
    import numpy as np

    return np.float32(0.0) if real_dtype is np.float32 else 0.0


def _real_const(val: float, real_dtype: Any) -> Any:
    import numpy as np

    return np.float32(val) if real_dtype is np.float32 else float(val)


def _split_expr(
    expr: Any,
    complex_names: Mapping[str, Any],
    default_real_dtype: Any,
) -> tuple[Any | None, Any | None]:
    """Lower a complex expression to an exact real/imag pair ``(re, im)``.

    ``None`` represents exact algebraic zero so dead ``+ 0`` / ``* 0`` terms
    are never emitted into the lowered real-split kernel.
    """
    import numpy as np
    import pymbolic.primitives as prim
    from lanky.terms import Add, Product, Var

    from loopty.ir.term import Difference, ExplicitProduct, Reduction

    def _neg(a: Any | None) -> Any | None:
        if a is None:
            return None
        if isinstance(a, int | float | np.floating | np.integer):
            return -a
        return Product((-1, a))

    def _add(a: Any | None, b: Any | None) -> Any | None:
        if a is None:
            return b
        if b is None:
            return a
        return Add((a, b))

    def _sub(a: Any | None, b: Any | None) -> Any | None:
        if b is None:
            return a
        if a is None:
            return _neg(b)
        return Difference((a, _neg(b)))

    def _mul(a: Any | None, b: Any | None) -> Any | None:
        if a is None or b is None:
            return None
        return Product((a, b))

    def _cmul(
        pair_a: tuple[Any | None, Any | None], pair_b: tuple[Any | None, Any | None]
    ) -> tuple[Any | None, Any | None]:
        ar, ai = pair_a
        br, bi = pair_b
        if ai is None and bi is None:
            return _mul(ar, br), None
        if ai is None:
            return _mul(ar, br), _mul(ar, bi)
        if bi is None:
            return _mul(ar, br), _mul(ai, br)
        re = _sub(_mul(ar, br), _mul(ai, bi))
        im = _add(_mul(ar, bi), _mul(ai, br))
        return re, im

    def _walk(node: Any) -> tuple[Any | None, Any | None]:
        if node is None:
            return None, None
        if isinstance(node, complex | np.complexfloating):
            r_val = float(node.real)
            i_val = float(node.imag)
            return (
                _real_const(r_val, default_real_dtype) if r_val != 0.0 else None,
                _real_const(i_val, default_real_dtype) if i_val != 0.0 else None,
            )
        if isinstance(node, bool | int | float | np.integer | np.floating):
            if node == 0 and not isinstance(node, bool):
                return None, None
            return node, None
        if type(node).__name__ == "ScalarLiteral":
            val = getattr(node, "value", None)
            if isinstance(val, complex | np.complexfloating):
                return _walk(val)
            return node, None
        if isinstance(node, prim.Variable):
            if node.name in complex_names:
                return Var(f"{node.name}_re"), Var(f"{node.name}_im")
            return node, None
        if isinstance(node, prim.Subscript):
            if (
                isinstance(node.aggregate, prim.Variable)
                and node.aggregate.name in complex_names
            ):
                base = node.aggregate.name
                return (
                    prim.Subscript(Var(f"{base}_re"), node.index),
                    prim.Subscript(Var(f"{base}_im"), node.index),
                )
            return node, None
        if isinstance(node, prim.Sum | Add):
            re_acc: Any | None = None
            im_acc: Any | None = None
            for child in node.children:
                cr, ci = _walk(child)
                re_acc = _add(re_acc, cr)
                im_acc = _add(im_acc, ci)
            return re_acc, im_acc
        if isinstance(node, prim.Product | Product | ExplicitProduct):
            if not node.children:
                return _real_const(1.0, default_real_dtype), None
            acc = _walk(node.children[0])
            for child in node.children[1:]:
                acc = _cmul(acc, _walk(child))
            return acc
        if isinstance(node, prim.Quotient):
            ar, ai = _walk(node.numerator)
            br, bi = _walk(node.denominator)
            if bi is None:
                if br is None:
                    raise ZeroDivisionError("division by zero in split_complex")
                return (
                    prim.Quotient(ar, br) if ar is not None else None,
                    prim.Quotient(ai, br) if ai is not None else None,
                )
            denom = _add(_mul(br, br), _mul(bi, bi))
            re_num = _add(_mul(ar, br), _mul(ai, bi))
            im_num = _sub(_mul(ai, br), _mul(ar, bi))
            return (
                prim.Quotient(re_num, denom) if re_num is not None else None,
                prim.Quotient(im_num, denom) if im_num is not None else None,
            )
        if isinstance(node, prim.Power):
            br, bi = _walk(node.base)
            if bi is None:
                return node, None
            if isinstance(node.exponent, int) and node.exponent >= 0:
                if node.exponent == 0:
                    return _real_const(1.0, default_real_dtype), None
                acc = (br, bi)
                for _ in range(node.exponent - 1):
                    acc = _cmul(acc, (br, bi))
                return acc
            raise ValueError(
                f"split_complex() does not support complex non-integer power {node!r}"
            )
        if isinstance(node, prim.Call):
            fn_name = (
                node.function.name
                if isinstance(node.function, prim.Variable)
                else str(node.function)
            )
            args_split = [_walk(p) for p in node.parameters]
            if fn_name in ("conj", "conjugate") and len(args_split) == 1:
                zr, zi = args_split[0]
                return zr, _neg(zi)
            if fn_name == "real" and len(args_split) == 1:
                return args_split[0][0], None
            if fn_name == "imag" and len(args_split) == 1:
                return args_split[0][1], None
            if fn_name == "abs" and len(args_split) == 1:
                zr, zi = args_split[0]
                if zi is None:
                    return node, None
                mag_sq = _add(_mul(zr, zr), _mul(zi, zi))
                return prim.Call(Var("sqrt"), (mag_sq,)), None
            if fn_name == "exp" and len(args_split) == 1:
                zr, zi = args_split[0]
                if zi is None:
                    return node, None
                mag = prim.Call(Var("exp"), (zr,)) if zr is not None else None
                c = prim.Call(Var("cos"), (zi,))
                s = prim.Call(Var("sin"), (zi,))
                return (_mul(mag, c), _mul(mag, s)) if mag is not None else (c, s)
            if all(ai is None for _, ai in args_split):
                return node, None
            raise ValueError(
                f"split_complex() does not support complex call {fn_name!r}"
            )
        if type(node).__name__ == "Abs":
            inner = getattr(node, "operand", getattr(node, "child", None))
            zr, zi = _walk(inner)
            if zi is None:
                return node, None
            mag_sq = _add(_mul(zr, zr), _mul(zi, zi))
            return prim.Call(Var("sqrt"), (mag_sq,)), None
        if isinstance(node, prim.If):
            tr, ti = _walk(node.then)
            er, ei = _walk(node.else_)
            z = _real_zero(default_real_dtype)
            re_out = (
                None
                if (tr is None and er is None)
                else prim.If(
                    node.condition,
                    tr if tr is not None else z,
                    er if er is not None else z,
                )
            )
            im_out = (
                None
                if (ti is None and ei is None)
                else prim.If(
                    node.condition,
                    ti if ti is not None else z,
                    ei if ei is not None else z,
                )
            )
            return re_out, im_out
        if isinstance(node, Reduction):
            br, bi = _walk(node.body)
            if node.op != "sum":
                if bi is not None:
                    raise ValueError(
                        f"split_complex() cannot apply {node.op!r} reduction "
                        "to complex values"
                    )
                return node, None
            rdt = _complex_to_real_dtype(node.dtype) if node.dtype is not None else None
            out_dt = rdt or node.dtype
            red_re = (
                Reduction(
                    op=node.op,
                    inames=node.inames,
                    domain=node.domain,
                    body=br,
                    exactness=node.exactness,
                    loop_domain=node.loop_domain,
                    unnarrowed=node.unnarrowed,
                    clause=node.clause,
                    outer=node.outer,
                    dtype=out_dt,
                )
                if br is not None
                else None
            )
            red_im = (
                Reduction(
                    op=node.op,
                    inames=node.inames,
                    domain=node.domain,
                    body=bi,
                    exactness=node.exactness,
                    loop_domain=node.loop_domain,
                    unnarrowed=node.unnarrowed,
                    clause=node.clause,
                    outer=node.outer,
                    dtype=out_dt,
                )
                if bi is not None
                else None
            )
            return red_re, red_im
        return node, None

    return _walk(expr)


def _eval_algebraic_probe(
    expr: Any,
    vals: Mapping[str, complex],
    *,
    complex_names: Mapping[str, Any],
) -> complex:
    """Evaluate a Term expression at symbolic probe points for equivalence checking."""
    import cmath
    import math

    import numpy as np
    import pymbolic.primitives as prim
    from lanky.terms import Add, Product

    from loopty.ir.term import ExplicitProduct, Reduction

    if expr is None:
        return 0j
    if isinstance(
        expr, complex | np.complexfloating | float | int | np.floating | np.integer
    ):
        return complex(expr)
    if type(expr).__name__ == "ScalarLiteral":
        return complex(expr.value)
    if isinstance(expr, prim.Variable):
        if expr.name in vals:
            return vals[expr.name]
        # Re/im split variable
        if expr.name.endswith("_re") and expr.name[:-3] in vals:
            return complex(vals[expr.name[:-3]].real)
        if expr.name.endswith("_im") and expr.name[:-3] in vals:
            return complex(vals[expr.name[:-3]].imag)
        return complex(1.37)
    if isinstance(expr, prim.Subscript):
        if isinstance(expr.aggregate, prim.Variable):
            name = expr.aggregate.name
            key = f"{name}[{expr.index!r}]"
            if key in vals:
                return vals[key]
            if name.endswith("_re"):
                base_key = f"{name[:-3]}[{expr.index!r}]"
                if base_key in vals:
                    return complex(vals[base_key].real)
            if name.endswith("_im"):
                base_key = f"{name[:-3]}[{expr.index!r}]"
                if base_key in vals:
                    return complex(vals[base_key].imag)
            if name in vals:
                return vals[name]
            if name.endswith("_re") and name[:-3] in vals:
                return complex(vals[name[:-3]].real)
            if name.endswith("_im") and name[:-3] in vals:
                return complex(vals[name[:-3]].imag)
        return 1.13 + 0.29j
    if isinstance(expr, prim.Sum | Add):
        return sum(
            (
                _eval_algebraic_probe(c, vals, complex_names=complex_names)
                for c in expr.children
            ),
            0j,
        )
    if isinstance(expr, prim.Product | Product | ExplicitProduct):
        acc = 1 + 0j
        for c in expr.children:
            acc *= _eval_algebraic_probe(c, vals, complex_names=complex_names)
        return acc
    if isinstance(expr, prim.Quotient):
        return _eval_algebraic_probe(
            expr.numerator, vals, complex_names=complex_names
        ) / _eval_algebraic_probe(expr.denominator, vals, complex_names=complex_names)
    if isinstance(expr, prim.Power):
        return _eval_algebraic_probe(
            expr.base, vals, complex_names=complex_names
        ) ** _eval_algebraic_probe(expr.exponent, vals, complex_names=complex_names)
    if isinstance(expr, prim.Call):
        fn = (
            expr.function.name
            if isinstance(expr.function, prim.Variable)
            else str(expr.function)
        )
        args = [
            _eval_algebraic_probe(p, vals, complex_names=complex_names)
            for p in expr.parameters
        ]
        if fn in ("conj", "conjugate"):
            return args[0].conjugate()
        if fn == "real":
            return complex(args[0].real)
        if fn == "imag":
            return complex(args[0].imag)
        if fn == "abs":
            return complex(abs(args[0]))
        if fn == "sqrt":
            return cmath.sqrt(args[0])
        if fn == "exp":
            return cmath.exp(args[0])
        if fn == "cos":
            return complex(math.cos(args[0].real))
        if fn == "sin":
            return complex(math.sin(args[0].real))
        return args[0]
    if type(expr).__name__ == "Abs":
        inner = getattr(expr, "operand", getattr(expr, "child", None))
        return complex(
            abs(_eval_algebraic_probe(inner, vals, complex_names=complex_names))
        )
    if isinstance(expr, prim.If):
        return _eval_algebraic_probe(expr.then, vals, complex_names=complex_names)
    if isinstance(expr, Reduction):
        # Linearity of sum: check summand identity directly.
        return _eval_algebraic_probe(expr.body, vals, complex_names=complex_names)
    return 0j


def _verify_split_equivalence(
    orig_expr: Any,
    re_expr: Any | None,
    im_expr: Any | None,
    complex_names: Mapping[str, Any],
) -> float:
    """Verify ``re_expr + 1j * im_expr == orig_expr`` across algebraic probe points."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Reduction

    # Collect leaf keys appearing in orig_expr
    leaves: list[str] = []

    def _collect(node: Any) -> None:
        if node is None or isinstance(node, int | float | complex | bool | str | bytes):
            return
        if isinstance(node, prim.Subscript) and isinstance(
            node.aggregate, prim.Variable
        ):
            key = f"{node.aggregate.name}[{node.index!r}]"
            if key not in leaves:
                leaves.append(key)
            return
        if isinstance(node, prim.Variable):
            if node.name not in leaves:
                leaves.append(node.name)
            return
        if isinstance(node, Reduction):
            _collect(node.body)
            return
        if hasattr(node, "children"):
            for c in node.children:
                _collect(c)
            return
        for attr in (
            "numerator",
            "denominator",
            "base",
            "exponent",
            "child",
            "operand",
            "then",
            "else_",
        ):
            val = getattr(node, attr, None)
            if val is not None:
                _collect(val)
        for seq_attr in ("parameters", "arguments"):
            seq = getattr(node, seq_attr, None)
            if seq is not None:
                for item in seq:
                    _collect(item)

    _collect(orig_expr)
    max_err = 0.0
    for trial in range(3):
        vals: dict[str, complex] = {}
        for idx, leaf in enumerate(leaves):
            base = leaf.split("[", 1)[0]
            r = 0.73 + 0.19 * ((idx + 1) * (trial + 1)) % 3.1
            im = (
                (0.41 + 0.23 * ((idx + 2) * (trial + 3)) % 2.7)
                if base in complex_names
                else 0.0
            )
            vals[leaf] = complex(r, im)
            vals.setdefault(base, complex(r, im))
        lhs = _eval_algebraic_probe(orig_expr, vals, complex_names=complex_names)
        rhs_r = _eval_algebraic_probe(re_expr, vals, complex_names=complex_names)
        rhs_i = _eval_algebraic_probe(im_expr, vals, complex_names=complex_names)
        rhs = complex(rhs_r.real, rhs_i.real)
        err = abs(lhs - rhs) / max(1.0, abs(lhs))
        max_err = max(max_err, err)
    return max_err


def split_complex_args(
    kwargs: Mapping[str, Any],
    meta: SplitComplexMeta,
) -> dict[str, Any]:
    """Split complex NumPy arrays/scalars in ``kwargs`` into SoA ``(_re, _im)``."""
    import numpy as np

    out: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in meta.split_map:
            re_name, im_name = meta.split_map[k]
            rdt = meta.real_dtypes[k]
            if isinstance(v, np.ndarray) or hasattr(v, "numpy"):
                arr = v.numpy() if hasattr(v, "numpy") else v
                out[re_name] = np.ascontiguousarray(arr.real, dtype=rdt)
                out[im_name] = np.ascontiguousarray(arr.imag, dtype=rdt)
            else:
                c = complex(v)
                out[re_name] = rdt(c.real)
                out[im_name] = rdt(c.imag)
        else:
            out[k] = v
    return out


def join_complex_outputs(
    split_kwargs: Mapping[str, Any],
    meta: SplitComplexMeta,
    names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Recombine SoA ``(_re, _im)`` arrays back into complex NumPy arrays."""
    import numpy as np

    targets = meta.complex_params if names is None else names
    out: dict[str, Any] = {}
    for name in targets:
        if name not in meta.split_map:
            continue
        re_name, im_name = meta.split_map[name]
        if re_name in split_kwargs and im_name in split_kwargs:
            cdt = (
                np.complex64 if meta.real_dtypes[name] is np.float32 else np.complex128
            )
            out[name] = (
                np.asarray(split_kwargs[re_name])
                + 1j * np.asarray(split_kwargs[im_name])
            ).astype(cdt)
    return out


def _split_complex_term(
    term: Term, schedule: Schedule | None = None
) -> tuple[Term, SplitComplexMeta]:
    """Lower a complex :class:`~loopty.ir.term.Term` into real-split SoA ``(re, im)``.
    """
    import numpy as np
    import pymbolic.primitives as prim
    from lanky.ledger import Fact, Status
    from lanky.terms import structurally_equal

    from loopty.ir.term import Access, ArrType, ScopedTemp, Stmt, Term, placed
    from loopty.ir.trace import accesses_in
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast

    complex_params: dict[str, Any] = {}
    complex_temps: dict[str, Any] = {}
    all_names = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | set(term.sizes)
    )

    new_params: list[tuple[str, Any]] = []
    for pname, ptype in term.params:
        rdt = (
            _complex_to_real_dtype(ptype.dtype)
            if isinstance(ptype, ArrType)
            else _complex_to_real_dtype(ptype)
        )
        if rdt is not None:
            for sfx in ("_re", "_im"):
                if f"{pname}{sfx}" in all_names:
                    raise IllegalCast(
                        f"split_complex(): generated name {pname + sfx!r} collides "
                        f"with an existing symbol in {term.name!r}"
                    )
            complex_params[pname] = rdt
            if isinstance(ptype, ArrType):
                real_arr = ArrType(
                    axes=ptype.axes,
                    dtype=rdt,
                    ragged=ptype.ragged,
                    domain=ptype.domain,
                    layout=ptype.layout,
                )
                new_params.append((f"{pname}_re", real_arr))
                new_params.append((f"{pname}_im", real_arr))
            else:
                new_params.append((f"{pname}_re", rdt))
                new_params.append((f"{pname}_im", rdt))
        else:
            new_params.append((pname, ptype))

    new_temporaries: list[tuple[str, ArrType]] = []
    for tname, ttype in term.temporaries:
        rdt = _complex_to_real_dtype(ttype.dtype)
        if rdt is not None:
            complex_temps[tname] = rdt
            real_arr = ArrType(
                axes=ttype.axes,
                dtype=rdt,
                ragged=ttype.ragged,
                domain=ttype.domain,
                layout=ttype.layout,
            )
            new_temporaries.append((f"{tname}_re", real_arr))
            new_temporaries.append((f"{tname}_im", real_arr))
        else:
            new_temporaries.append((tname, ttype))

    new_scoped: list[ScopedTemp] = []
    for st in term.scoped_temporaries:
        if st.name in complex_temps:
            rdt = complex_temps[st.name]
            real_arr = ArrType(
                axes=st.typ.axes,
                dtype=rdt,
                ragged=st.typ.ragged,
                domain=st.typ.domain,
                layout=st.typ.layout,
            )
            new_scoped.append(
                ScopedTemp(f"{st.name}_re", real_arr, st.scope, st.memory)
            )
            new_scoped.append(
                ScopedTemp(f"{st.name}_im", real_arr, st.scope, st.memory)
            )
        else:
            new_scoped.append(st)

    complex_tables: dict[str, Any] = {}
    new_tables: list[tuple[str, Any]] = []
    for tname, val in term.tables:
        arr = np.asarray(val)
        if np.iscomplexobj(arr):
            rdt = np.float32 if arr.dtype == np.dtype(np.complex64) else np.float64
            complex_tables[tname] = rdt
            new_tables.append(
                (f"{tname}_re", np.ascontiguousarray(arr.real, dtype=rdt))
            )
            new_tables.append(
                (f"{tname}_im", np.ascontiguousarray(arr.imag, dtype=rdt))
            )
        else:
            new_tables.append((tname, val))

    complex_names: dict[str, Any] = {
        **complex_params,
        **complex_temps,
        **complex_tables,
    }
    if not complex_names:
        raise IllegalCast(
            f"split_complex(): kernel {term.name!r} has no complex arrays or "
            "complex scalars to split"
        )

    default_real_dt = (
        np.float32
        if all(dt is np.float32 for dt in complex_names.values())
        else np.float64
    )

    new_stmts: list[Stmt] = []
    held: list[str] = []
    origins: dict[str, rewrites.Origin | rewrites.Added] = {}
    max_probe_err = 0.0
    for stmt in term.stmts:
        target_arr = stmt.assignee.array
        rdt = complex_names.get(target_arr, default_real_dt)
        re_expr, im_expr = _split_expr(stmt.expr, complex_names, rdt)
        origin = rewrites.Origin(
            stmt.id,
            tuple((loop, prim.Variable(loop)) for loop in stmt.inames),
            rewrites.decided("complex arithmetic in its real and imaginary parts"),
        )
        origins.update(
            (f"{stmt.id}{part}", origin)
            for part in (("_re", "_im") if target_arr in complex_names else ("",))
        )

        if target_arr in complex_names:
            err = _verify_split_equivalence(stmt.expr, re_expr, im_expr, complex_names)
            max_probe_err = max(max_probe_err, err)
            if err > 1e-11:
                raise IllegalCast(
                    f"split_complex(): algebraic equivalence check failed for "
                    f"statement {stmt.id!r} (rel_err={err:.3e})"
                )
            z = _real_zero(rdt)
            re_rhs = re_expr if re_expr is not None else z
            im_rhs = im_expr if im_expr is not None else z
            re_reads_self = any(
                read.array == f"{target_arr}_re"
                and structurally_equal(read.indices, stmt.assignee.indices)
                for read in accesses_in(re_rhs)
            )
            im_reads_self = any(
                read.array == f"{target_arr}_im"
                and structurally_equal(read.indices, stmt.assignee.indices)
                for read in accesses_in(im_rhs)
            )
            re_kind = stmt.kind if re_reads_self else "assign"
            re_exactness = stmt.exactness if re_reads_self else None
            im_kind = stmt.kind if im_reads_self else "assign"
            im_exactness = stmt.exactness if im_reads_self else None
            real_part = dataclasses.replace(
                stmt,
                id=f"{stmt.id}_re",
                assignee=Access(f"{target_arr}_re", stmt.assignee.indices),
                expr=re_rhs,
                kind=re_kind,
                exactness=re_exactness,
                order=(*stmt.order, 0),
            )
            last: tuple[Stmt, ...] = ()
            if im_expr is not None and any(
                read.array == f"{target_arr}_re" for read in accesses_in(im_expr)
            ):
                # ``x[i] = x[i] * a[i]``: the imaginary part needs the old real
                # part, so the new one is kept aside until both are computed
                kept = f"{target_arr}_re_new"
                if kept not in held:
                    if kept in all_names:
                        raise IllegalCast(
                            f"split_complex(): generated name {kept!r} collides "
                            f"with an existing symbol in {term.name!r}"
                        )
                    whole = dict((*term.params, *term.temporaries))[target_arr]
                    new_temporaries.append(
                        (kept, dataclasses.replace(whole, dtype=rdt))
                    )
                    held.append(kept)
                origins[f"{stmt.id}_re_new"] = rewrites.Added(
                    "the new real part, until the old one is no longer read"
                )
                new_stmts.append(
                    dataclasses.replace(
                        real_part,
                        id=f"{stmt.id}_re_new",
                        assignee=Access(kept, stmt.assignee.indices),
                        kind="assign",
                        exactness=None,
                    )
                )
                real_part = dataclasses.replace(
                    real_part,
                    expr=prim.Subscript(prim.Variable(kept), stmt.assignee.indices),
                    kind="assign",
                    exactness=None,
                    order=(*stmt.order, 2),
                )
                last = (real_part,)
            else:
                new_stmts.append(real_part)
            new_stmts.append(
                dataclasses.replace(
                    stmt,
                    id=f"{stmt.id}_im",
                    assignee=Access(f"{target_arr}_im", stmt.assignee.indices),
                    expr=im_rhs,
                    kind=im_kind,
                    exactness=im_exactness,
                    order=(*stmt.order, 1),
                )
            )
            new_stmts.extend(last)
        else:
            if im_expr is not None:
                raise IllegalCast(
                    f"split_complex(): real array {target_arr!r} assigned a "
                    f"complex expression in {stmt.id!r}"
                )
            z = _real_zero(rdt)
            new_stmts.append(
                dataclasses.replace(
                    stmt,
                    expr=re_expr if re_expr is not None else z,
                )
            )

    split_name = f"{term.name}_split_complex"
    split_term = Term(
        name=split_name,
        params=tuple(new_params),
        sizes=term.sizes,
        stmts=placed(new_stmts, term.stmts),
        post=None,
        reflected=term.reflected,
        temporaries=tuple(new_temporaries),
        scratch=(
            *(
                x
                for name in term.scratch
                for x in (
                    (f"{name}_re", f"{name}_im")
                    if name in complex_temps
                    else (name,)
                )
            ),
            *held,
        ),
        scoped_temporaries=tuple(new_scoped),
        offsets=term.offsets,
        where=term.where,
        tables=tuple(new_tables),
        binders=term.binders,
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )

    split_map = {n: (f"{n}_re", f"{n}_im") for n in complex_names}
    record = rewrites.kept(
        term,
        split_term,
        "split_complex()",
        origins,
        arrays=tuple((name, "a real part kept aside") for name in held),
        split=tuple(split_map.items()),
    )
    rewrites.rewritten(
        term, split_term, record, schedule=schedule, recipe=("split_complex", (), {})
    )
    checked = rewrites.evidence_of(split_term).facts
    fact = Fact(
        id=f"split-complex:{term.name}",
        kind="split-complex",
        statement=(
            f"splitting complex symbols {sorted(complex_names)} of {term.name} into "
            "SoA (re, im) real buffers preserves exact complex arithmetic "
            f"(max algebraic probe err {max_probe_err:.2e}; "
            f"{len(checked)} ISL obligations, 0 refuted)"
        ),
        term=None,
        status=Status.DECIDED,
        decided_by="isl+algebraic",
        provenance={
            "oracle": "isl+algebraic",
            "split_map": split_map,
            "max_probe_err": max_probe_err,
            "verified_obligations": rewrites.evidence_of(split_term).proved,
        },
        where=term.where or "<split_complex>",
        owner=split_name,
    )
    meta = SplitComplexMeta(
        complex_params=tuple(complex_params),
        complex_temporaries=tuple(complex_temps),
        split_map=split_map,
        real_dtypes=dict(complex_names),
        fact=fact,
    )
    return split_term, meta


def split_complex_schedule(schedule: Schedule) -> Schedule:
    """Lower a complex-valued :class:`~loopty.schedule.Schedule` to real-split SoA."""
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast, _called_at

    taken = schedule._history[schedule.__dict__.get("_term_steps", 0) :]
    if taken:
        raise IllegalCast(
            f"split_complex() comes after {taken[0]}: splitting complex buffers "
            "changes parameter signatures and statements, so apply .split_complex() "
            f"before {taken[0]}"
        )

    split_term, meta = _split_complex_term(schedule._term, schedule)
    out = rewrites.scheduled(
        schedule,
        rewrites.made_kernel(split_term, schedule._source, "split_complex()"),
    )
    for binder in schedule._term.binders:
        if binder.name in out._order:
            out._loops.setdefault((binder, None, ()), (binder.name,))

    recipe = ("split_complex", (), {})
    text = "split_complex()"
    out._first_source = schedule._first_source
    out._made_at = schedule._made_at
    out._history = (*schedule._history, text)
    out._steps = (*schedule._steps, recipe)
    out._steps_at = (*schedule._steps_at, _called_at())
    out._term_steps = out._source_steps = len(out._steps)
    out._facts = (*schedule._facts, meta.fact)
    out._split_complex_meta = meta
    return out


# ---------------------------------------------------------------------------
# 2. Schedule.fold_symmetric(axis, *, parity="even_odd")
# ---------------------------------------------------------------------------


#: The folds that also pair the output rows, and so split the contraction in two.
_CENTRO_PARITIES = frozenset(
    {"even_odd", "centrosymmetric", "anti_even_odd", "antisymmetric"}
)

_VALID_PARITIES = frozenset(
    {
        "even_odd",
        "centrosymmetric",
        "anti_even_odd",
        "antisymmetric",
        "even",
        "odd",
        "alternating",
    }
)


@dataclass(frozen=True)
class SymmetryGuard:
    """Runtime/compile-time matrix symmetry check attached to a folded schedule."""

    matrix_name: str
    parity: str
    m_k_ax: int
    m_j_ax: int
    rtol: float
    atol: float


@dataclass(frozen=True)
class SymmetricFoldMeta:
    """Metadata describing all folded axes on a schedule."""

    folded_axes: tuple[str, ...]
    matrices: tuple[str, ...]
    parities: tuple[str, ...]
    guards: tuple[SymmetryGuard, ...]
    facts: tuple[Any, ...]

    @property
    def theoretical_flop_reduction(self) -> float:
        return float(2 ** len(self.folded_axes))


def check_matrix_symmetry(
    matrix: Any,
    parity: str = "even_odd",
    *,
    matrix_name: str = "M",
    m_k_ax: int = 0,
    m_j_ax: int = 1,
    rtol: float | None = None,
    atol: float | None = None,
) -> float:
    """Verify matrix symmetry and return max residual; raises ``IllegalCast``."""
    import numpy as np

    from loopty.schedule.helpers import IllegalCast

    if parity not in _VALID_PARITIES:
        raise ValueError(
            f"unsupported parity {parity!r}; expected one of {sorted(_VALID_PARITIES)}"
        )
    raw = matrix.numpy() if hasattr(matrix, "numpy") else np.asarray(matrix)
    if raw.ndim != 2:
        raise IllegalCast(
            f"fold_symmetric(): matrix {matrix_name!r} must be 2D, "
            f"got shape {raw.shape}"
        )
    a = raw if (m_k_ax == 0 and m_j_ax == 1) else raw.T
    is_f32 = a.dtype in (np.dtype(np.float32), np.dtype(np.complex64))
    eff_rtol = (1e-5 if is_f32 else 1e-12) if rtol is None else float(rtol)
    eff_atol = (1e-6 if is_f32 else 1e-13) if atol is None else float(atol)

    if a.size == 0:
        return 0.0
    if parity in ("even_odd", "centrosymmetric"):
        diff = a[::-1, ::-1] - a
    elif parity in ("anti_even_odd", "antisymmetric"):
        diff = a[::-1, ::-1] + a
    elif parity == "even":
        diff = a[:, ::-1] - a
    elif parity == "odd":
        diff = a[:, ::-1] + a
    else:  # alternating: M[k, N-1-j] == (-1)^k M[k, j]
        signs = ((-1.0) ** np.arange(a.shape[0]))[:, None]
        diff = a[:, ::-1] - signs * a

    err = float(np.max(np.abs(diff)))
    scale = max(1.0, float(np.max(np.abs(a))))
    limit = eff_atol + eff_rtol * scale
    if err > limit:
        raise IllegalCast(
            f"fold_symmetric() refused: matrix {matrix_name!r} is not "
            f"{parity!r}-symmetric (max asymmetry {err:.3e} > tolerance {limit:.3e})"
        )
    return err


class SymmetryGuardedCompiled:
    """Wrapper around a compiled schedule that enforces matrix symmetry guards."""

    def __init__(
        self,
        inner: Any,
        guards: tuple[SymmetryGuard, ...],
        param_names: tuple[str, ...],
    ) -> None:
        self._inner = inner
        self._guards = guards
        self._param_names = param_names
        self._checked_once: set[tuple[str, int, tuple[int, ...]]] = set()

    def _check_inputs(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> None:
        bound: dict[str, Any] = {}
        for pname, val in zip(self._param_names, args, strict=False):
            bound[pname] = val
        bound.update(kwargs)
        for guard in self._guards:
            if guard.matrix_name not in bound:
                continue
            mat = bound[guard.matrix_name]
            arr = (
                mat.get() if hasattr(mat, "get") and not hasattr(mat, "numpy") else mat
            )
            key = (guard.matrix_name, id(mat), tuple(getattr(arr, "shape", ())))
            if key in self._checked_once:
                continue
            check_matrix_symmetry(
                arr,
                guard.parity,
                matrix_name=guard.matrix_name,
                m_k_ax=guard.m_k_ax,
                m_j_ax=guard.m_j_ax,
                rtol=guard.rtol,
                atol=guard.atol,
            )

    def checking_once(self, *names: str) -> SymmetryGuardedCompiled:
        inner = (
            self._inner.checking_once(*names)
            if hasattr(self._inner, "checking_once")
            else self._inner
        )
        return SymmetryGuardedCompiled(inner, self._guards, self._param_names)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._check_inputs(args, kwargs)
        return self._inner(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _flatten_product(expr: Any) -> list[Any]:
    import pymbolic.primitives as prim
    from lanky.terms import Product

    from loopty.ir.term import ExplicitProduct

    if isinstance(expr, prim.Product | Product | ExplicitProduct):
        out: list[Any] = []
        for c in expr.children:
            out.extend(_flatten_product(c))
        return out
    return [expr]


def _make_product(factors: Sequence[Any]) -> Any:
    from lanky.terms import Product

    items = list(factors)
    if not items:
        return 1
    if len(items) == 1:
        return items[0]
    return Product(tuple(items))


def _expr_uses_var(expr: Any, name: str) -> bool:
    import pymbolic.primitives as prim

    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | complex | bool | str | bytes):
            continue
        if isinstance(cur, prim.Variable):
            if cur.name == name:
                return True
        elif isinstance(cur, tuple | list):
            stack.extend(cur)
        elif isinstance(cur, prim.Subscript):
            stack.append(cur.index)
        elif hasattr(cur, "children"):
            stack.extend(cur.children)
        else:
            for attr in (
                "numerator",
                "denominator",
                "base",
                "exponent",
                "child",
                "operand",
            ):
                val = getattr(cur, attr, None)
                if val is not None:
                    stack.append(val)
    return False


def _replace_var_in_expr(expr: Any, old: str, repl: Any) -> Any:
    import pymbolic.primitives as prim

    from loopty.schedule.batch_lift import _rebuild_expr_children

    def _walk(node: Any) -> Any:
        if isinstance(node, prim.Variable) and node.name == old:
            return repl
        return _rebuild_expr_children(node, _walk)

    return _walk(expr)


def _rect_isl_set(
    dim_bounds: Sequence[tuple[str, Any]],
    *,
    extra_params: Sequence[str] = (),
    odd_checks: Sequence[Any] = (),
    pinned_dims: Sequence[tuple[str, Any, Any]] = (),
) -> Any:
    """Build an ``isl.Set`` with rectangular bounds, pinned dims, and odd checks."""
    import islpy as isl
    import pymbolic.primitives as prim

    params: list[str] = []
    for p in extra_params:
        if p not in params:
            params.append(p)

    def _collect_params(ext: Any) -> None:
        if isinstance(ext, prim.Variable):
            if ext.name not in params:
                params.append(ext.name)
        elif isinstance(ext, prim.FloorDiv):
            _collect_params(ext.numerator)
        elif hasattr(ext, "children"):
            for c in ext.children:
                _collect_params(c)

    for _d, ext in dim_bounds:
        _collect_params(ext)
    for _d, val_ext, hi_ext in pinned_dims:
        _collect_params(val_ext)
        _collect_params(hi_ext)
    for ext in odd_checks:
        _collect_params(ext)

    def _fmt_ext(ext: Any) -> str:
        if isinstance(ext, int):
            return str(ext)
        if isinstance(ext, prim.Variable):
            return ext.name
        if isinstance(ext, prim.FloorDiv):
            return f"floord({_fmt_ext(ext.numerator)}, {ext.denominator})"
        raise ValueError(f"unsupported extent expression {ext!r}")

    constraints: list[str] = [f"{p} >= 0" for p in params]
    all_dims: list[str] = []
    for d, ext in dim_bounds:
        all_dims.append(d)
        constraints.append(f"0 <= {d} < {_fmt_ext(ext)}")
    for d, val_ext, hi_ext in pinned_dims:
        all_dims.append(d)
        constraints.append(f"{d} = {_fmt_ext(val_ext)}")
        constraints.append(f"0 <= {d} < {_fmt_ext(hi_ext)}")
    for ext in odd_checks:
        constraints.append(f"({_fmt_ext(ext)}) % 2 = 1")

    p_hdr = f"[{', '.join(params)}] -> " if params else ""
    d_hdr = ", ".join(all_dims)
    c_str = " and ".join(constraints) if constraints else "true"
    return isl.Set(f"{p_hdr}{{ [{d_hdr}] : {c_str} }}")


def _half_extent(ext: Any) -> Any:
    import pymbolic.primitives as prim

    if isinstance(ext, int):
        return ext // 2
    return prim.FloorDiv(ext, 2)


def _mirror_index(ext: Any, var: Any) -> Any:
    from lanky.terms import Add, Product

    if isinstance(ext, int):
        return Add((ext - 1, Product((-1, var))))
    return Add((ext, -1, Product((-1, var))))


@dataclass
class _MatchedContraction:
    stmt_index: int
    stmt: Any
    red: Any
    j_name: str
    k_name: str
    N_ext: Any
    M_ext: Any
    M_name: str
    m_k_ax: int
    m_j_ax: int
    X_name: str
    x_indices: tuple[Any, ...]
    x_j_ax: int
    y_indices: tuple[Any, ...]
    y_k_ax: int
    other_factors: tuple[Any, ...]


def _match_contractions(
    term: Term,
    axis_name: str,
) -> list[_MatchedContraction]:
    """Find all contraction statements in ``term`` foldable along ``axis_name``."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Reduction

    arr_types = term.array_types
    matches: list[_MatchedContraction] = []

    for s_idx, stmt in enumerate(term.stmts):
        if stmt.kind != "assign" or stmt.guard is not None:
            continue
        if not isinstance(stmt.expr, Reduction) or stmt.expr.op != "sum":
            continue
        red = stmt.expr
        factors = _flatten_product(red.body)
        if len(factors) < 2 or red.clause is not None:
            continue

        # Identify whether axis_name is a reduction iname (j) or output iname (k).
        cand_j: str | None = None
        cand_k: str | None = None
        if axis_name in red.inames:
            cand_j = axis_name
        elif axis_name in stmt.inames:
            cand_k = axis_name
        else:
            continue

        # Find a 2D matrix factor M[k, j] or M[j, k]
        m_factor_idx: int | None = None
        m_name = ""
        m_k_ax = 0
        m_j_ax = 1
        j_name = ""
        k_name = ""

        for f_idx, fac in enumerate(factors):
            if not (
                isinstance(fac, prim.Subscript)
                and isinstance(fac.aggregate, prim.Variable)
                and isinstance(fac.index, tuple)
                and len(fac.index) == 2
            ):
                continue
            i0, i1 = fac.index
            if not (isinstance(i0, prim.Variable) and isinstance(i1, prim.Variable)):
                continue
            n0, n1 = i0.name, i1.name
            if n0 in stmt.inames and n1 in red.inames:
                if (cand_j is None or n1 == cand_j) and (
                    cand_k is None or n0 == cand_k
                ):
                    m_factor_idx = f_idx
                    m_name = fac.aggregate.name
                    m_k_ax, m_j_ax = 0, 1
                    k_name, j_name = n0, n1
                    break
            elif n1 in stmt.inames and n0 in red.inames:
                if (cand_j is None or n0 == cand_j) and (
                    cand_k is None or n1 == cand_k
                ):
                    m_factor_idx = f_idx
                    m_name = fac.aggregate.name
                    m_k_ax, m_j_ax = 1, 0
                    k_name, j_name = n1, n0
                    break

        if m_factor_idx is None:
            continue

        # Find the unique input factor X[..., j, ...] using j_name (and not k_name)
        x_factor_idx: int | None = None
        x_name = ""
        x_indices: tuple[Any, ...] = ()
        x_j_ax = -1
        bad = False
        for f_idx, fac in enumerate(factors):
            if f_idx == m_factor_idx:
                continue
            uses_j = _expr_uses_var(fac, j_name)
            uses_k = _expr_uses_var(fac, k_name)
            if uses_k:
                bad = True
                break
            if uses_j:
                if x_factor_idx is not None:
                    bad = True
                    break
                if not (
                    isinstance(fac, prim.Subscript)
                    and isinstance(fac.aggregate, prim.Variable)
                ):
                    bad = True
                    break
                idx_t = fac.index if isinstance(fac.index, tuple) else (fac.index,)
                j_positions = [
                    p
                    for p, ix in enumerate(idx_t)
                    if isinstance(ix, prim.Variable) and ix.name == j_name
                ]
                if len(j_positions) != 1 or any(
                    _expr_uses_var(ix, j_name)
                    for p, ix in enumerate(idx_t)
                    if p != j_positions[0]
                ):
                    bad = True
                    break
                x_factor_idx = f_idx
                x_name = fac.aggregate.name
                x_indices = idx_t
                x_j_ax = j_positions[0]

        if bad or x_factor_idx is None:
            continue

        # Check assignee Y[..., k, ...] has k_name at exactly one axis
        y_indices = stmt.assignee.indices
        k_positions = [
            p
            for p, ix in enumerate(y_indices)
            if isinstance(ix, prim.Variable) and ix.name == k_name
        ]
        if len(k_positions) != 1 or any(
            _expr_uses_var(ix, k_name)
            for p, ix in enumerate(y_indices)
            if p != k_positions[0]
        ):
            continue
        y_k_ax = k_positions[0]

        if (
            m_name not in arr_types
            or x_name not in arr_types
            or stmt.assignee.array not in arr_types
        ):
            continue
        m_type = arr_types[m_name]
        x_type = arr_types[x_name]
        y_type = arr_types[stmt.assignee.array]
        if (
            m_type.domain is not None
            or x_type.domain is not None
            or y_type.domain is not None
            or any(m_type.ragged)
            or any(x_type.ragged)
            or any(y_type.ragged)
        ):
            continue

        N_ext = m_type.axes[m_j_ax]
        M_ext = m_type.axes[m_k_ax]
        other_factors = tuple(
            fac
            for f_idx, fac in enumerate(factors)
            if f_idx not in (m_factor_idx, x_factor_idx)
        )
        matches.append(
            _MatchedContraction(
                stmt_index=s_idx,
                stmt=stmt,
                red=red,
                j_name=j_name,
                k_name=k_name,
                N_ext=N_ext,
                M_ext=M_ext,
                M_name=m_name,
                m_k_ax=m_k_ax,
                m_j_ax=m_j_ax,
                X_name=x_name,
                x_indices=x_indices,
                x_j_ax=x_j_ax,
                y_indices=y_indices,
                y_k_ax=y_k_ax,
                other_factors=other_factors,
            )
        )
    return matches


def _fold_symmetric_term(
    term: Term,
    axis_name: str,
    *,
    parity: str = "even_odd",
    matrix: Any = None,
    examples: Mapping[str, Any] | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    schedule: Schedule | None = None,
) -> tuple[Term, tuple[SymmetryGuard, ...], Any]:
    """Apply checked even/odd symmetric folding to ``term`` along ``axis_name``."""
    import numpy as np
    import pymbolic.primitives as prim
    from lanky.ledger import Fact, Status
    from lanky.terms import Add, Product, Var

    from loopty.ir.term import (
        Access,
        ArrType,
        Binder,
        Difference,
        Reduction,
        Stmt,
        Term,
        sequenced,
    )
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast, runs_over

    if parity not in _VALID_PARITIES:
        raise ValueError(
            f"parity must be one of {sorted(_VALID_PARITIES)}, got {parity!r}"
        )

    matches = _match_contractions(term, axis_name)
    if not matches:
        raise IllegalCast(
            f"fold_symmetric({axis_name!r}, parity={parity!r}) found no foldable "
            f"contraction statement along axis {axis_name!r} in {term.name!r}"
        )

    for mc in matches:
        writer = next((s for s in term.stmts if s.assignee.array == mc.M_name), None)
        if writer is not None:
            raise IllegalCast(
                f"fold_symmetric({axis_name!r}, parity={parity!r}) illegal: "
                f"{writer.text or writer.id} writes {mc.M_name}, and the symmetry "
                "of a matrix is checked on the values the kernel is called with"
            )

    arr_types = term.array_types
    tables_map = dict(term.tables)
    examples_map = dict(examples or {})

    # Verify compile-time matrix symmetry wherever concrete values are available,
    # and build runtime guards for every folded matrix.
    guards: list[SymmetryGuard] = []
    seen_guards: set[tuple[str, str, int, int]] = set()
    verified_residuals: dict[str, float] = {}
    for mc in matches:
        m_dt = arr_types[mc.M_name].dtype
        is_f32 = m_dt in (
            np.float32,
            np.dtype(np.float32),
            np.complex64,
            np.dtype(np.complex64),
        )
        eff_rtol = (1e-5 if is_f32 else 1e-12) if rtol is None else float(rtol)
        eff_atol = (1e-6 if is_f32 else 1e-13) if atol is None else float(atol)

        concrete_mat: Any = None
        if matrix is not None:
            if isinstance(matrix, Mapping):
                concrete_mat = matrix.get(mc.M_name)
            else:
                concrete_mat = matrix
        elif mc.M_name in tables_map:
            concrete_mat = tables_map[mc.M_name]
        elif mc.M_name in examples_map:
            concrete_mat = examples_map[mc.M_name]

        if concrete_mat is not None:
            res = check_matrix_symmetry(
                concrete_mat,
                parity,
                matrix_name=mc.M_name,
                m_k_ax=mc.m_k_ax,
                m_j_ax=mc.m_j_ax,
                rtol=eff_rtol,
                atol=eff_atol,
            )
            verified_residuals[mc.M_name] = res

        gkey = (mc.M_name, parity, mc.m_k_ax, mc.m_j_ax)
        if gkey not in seen_guards:
            seen_guards.add(gkey)
            guards.append(
                SymmetryGuard(
                    matrix_name=mc.M_name,
                    parity=parity,
                    m_k_ax=mc.m_k_ax,
                    m_j_ax=mc.m_j_ax,
                    rtol=eff_rtol,
                    atol=eff_atol,
                )
            )

    used_names: set[str] = (
        {n for n, _ in term.params}
        | {n for n, _ in term.temporaries}
        | {n for n, _ in term.tables}
        | {s.id for s in term.stmts}
        | {inm for s in term.stmts for inm in s.inames}
        | {
            r
            for s in term.stmts
            if isinstance(s.expr, Reduction)
            for r in s.expr.inames
        }
        | {b.name for b in term.binders}
        | set(term.sizes)
    )

    def _fresh(base: str) -> str:
        cand = base
        idx = 0
        while cand in used_names:
            idx += 1
            cand = f"{base}_{idx}"
        used_names.add(cand)
        return cand

    new_temporaries: list[tuple[str, ArrType]] = list(term.temporaries)
    new_binders: list[Binder] = list(term.binders)
    match_by_idx = {mc.stmt_index: mc for mc in matches}
    unmatched_inames: set[str] = {
        inm
        for idx, st in enumerate(term.stmts)
        if idx not in match_by_idx
        for inm in st.inames
    }

    # Cache folded inputs (X_name, x_j_ax) -> (u_e_name, u_o_name) and matrices
    folded_inputs: dict[tuple[str, int], tuple[str, str]] = {}
    folded_matrices: dict[tuple[str, int, int, str], tuple[str, str]] = {}
    new_stmts: list[Stmt] = []
    origins: dict[str, rewrites.Origin | rewrites.Added] = {}
    order_seq = 0

    def _next_order() -> tuple[int, ...]:
        nonlocal order_seq
        order_seq += 1
        return (order_seq,)

    # Without a fold of the rows the contraction stays in its loops, beside the
    # statements it was written with. Only the halves of its input are new, and
    # they go before the whole nest.
    in_place = parity not in _CENTRO_PARITIES
    nest_order = 0
    nest_start = 0

    def _own_order(stmt: Stmt, after: int = 0) -> tuple[int, ...]:
        """Where ``stmt`` was in its nest, with room for one statement after it."""
        inner = (*stmt.order[1:], *(0,) * len(stmt.inames))[: len(stmt.inames)]
        doubled = [2 * place for place in inner]
        if doubled:
            doubled[-1] += after
        return (nest_order, *doubled)

    def _runs(made: Stmt, stmt: Stmt, k_name: str, at: Any, part: str) -> None:
        """Add ``made``, which stores ``stmt`` at ``k_name = at``, or a part of it."""
        others = [name for name in made.inames if not _expr_uses_var(at, name)]
        own = [name for name in stmt.inames if name != k_name]
        places = {old: Var(new) for old, new in zip(own, others, strict=True)}
        origins[made.id] = rewrites.Origin(
            stmt.id,
            tuple((name, places.get(name, at)) for name in stmt.inames),
            rewrites.decided(f"the {parity} symmetry, checked on the matrix"),
            part,
        )
        new_stmts.append(made)

    def _before_nest(made: Stmt) -> None:
        """Put a table of the input's halves in front of the open nest."""
        nonlocal nest_order, nest_start
        if not in_place:
            new_stmts.append(made)
            return
        new_stmts.insert(nest_start, made)
        nest_start += 1
        nest_order += 1
        for at in range(nest_start, len(new_stmts)):
            moved = new_stmts[at]
            new_stmts[at] = dataclasses.replace(
                moved, order=(nest_order, *moved.order[1:])
            )

    def _extents_for_inames(
        inames: Sequence[str],
        mc: _MatchedContraction,
        overrides: Mapping[str, Any],
    ) -> list[tuple[str, Any]]:
        # Recover rectangular extent for each iname from array accesses in stmt/red.
        found: dict[str, Any] = dict(overrides)
        found.setdefault(mc.j_name, mc.N_ext)
        found.setdefault(mc.k_name, mc.M_ext)
        y_type = arr_types[mc.stmt.assignee.array]
        for ix, ax in zip(mc.y_indices, y_type.axes, strict=True):
            if isinstance(ix, prim.Variable) and ix.name not in found:
                found[ix.name] = ax
        x_type = arr_types[mc.X_name]
        for ix, ax in zip(mc.x_indices, x_type.axes, strict=True):
            if isinstance(ix, prim.Variable) and ix.name not in found:
                found[ix.name] = ax
        for fac in mc.other_factors:
            if isinstance(fac, prim.Subscript) and isinstance(
                fac.aggregate, prim.Variable
            ):
                ft = arr_types.get(fac.aggregate.name)
                if ft is not None:
                    fidx = fac.index if isinstance(fac.index, tuple) else (fac.index,)
                    for ix, ax in zip(fidx, ft.axes, strict=True):
                        if isinstance(ix, prim.Variable) and ix.name not in found:
                            found[ix.name] = ax
        return [(nm, found[nm]) for nm in inames]

    for s_idx, stmt in enumerate(term.stmts):
        if s_idx:
            # the halves of an input are those of its values before this write
            stored = term.stmts[s_idx - 1].assignee.array
            for in_key in [key for key in folded_inputs if key[0] == stored]:
                del folded_inputs[in_key]
        if in_place and (
            not s_idx
            or not stmt.order
            or stmt.order[:1] != term.stmts[s_idx - 1].order[:1]
        ):
            nest_order += 1
            nest_start = len(new_stmts)
        if s_idx not in match_by_idx:
            placed = _own_order(stmt) if in_place else _next_order()
            new_stmts.append(dataclasses.replace(stmt, order=placed))
            continue

        mc = match_by_idx[s_idx]
        # every statement below runs over whole arrays
        for domain, names in (
            (stmt.domain, stmt.inames),
            (mc.red.domain, (*stmt.inames, *mc.red.inames)),
        ):
            extents = dict(_extents_for_inames(names, mc, {}))
            if not runs_over(term, domain, names, extents):
                raise IllegalCast(
                    f"fold_symmetric({axis_name!r}, parity={parity!r}) illegal: the "
                    f"loops ({', '.join(names)}) of {stmt.text or stmt.id} do not "
                    "run over the whole arrays, and their halves do"
                )
        m_type = arr_types[mc.M_name]
        x_type = arr_types[mc.X_name]
        y_type = arr_types[stmt.assignee.array]
        N_ext = mc.N_ext
        M_ext = mc.M_ext
        H_j = _half_extent(N_ext)
        H_k = _half_extent(M_ext)
        N_even_known = isinstance(N_ext, int) and N_ext % 2 == 0
        M_even_known = isinstance(M_ext, int) and M_ext % 2 == 0
        is_f32 = y_type.dtype in (
            np.float32,
            np.dtype(np.float32),
            np.complex64,
            np.dtype(np.complex64),
        )
        half_c = np.float32(0.5) if is_f32 else 0.5
        need_even = parity in (
            "even_odd",
            "centrosymmetric",
            "anti_even_odd",
            "antisymmetric",
            "even",
            "alternating",
        )
        need_odd = parity in (
            "even_odd",
            "centrosymmetric",
            "anti_even_odd",
            "antisymmetric",
            "odd",
            "alternating",
        )
        is_centro = parity in _CENTRO_PARITIES
        is_anti = parity in ("anti_even_odd", "antisymmetric")

        # 1. Pre-fold input X[..., j, ...] -> u_even / u_odd of half extent H_j
        in_key = (mc.X_name, mc.x_j_ax)
        if in_key not in folded_inputs:
            u_e_name = _fresh(f"u_even_{mc.X_name}") if need_even else ""
            u_o_name = _fresh(f"u_odd_{mc.X_name}") if need_odd else ""
            u_axes = tuple(
                H_j if ax_i == mc.x_j_ax else ax for ax_i, ax in enumerate(x_type.axes)
            )
            u_type = ArrType(u_axes, x_type.dtype, x_type.ragged)
            if need_even:
                new_temporaries.append((u_e_name, u_type))
            if need_odd:
                new_temporaries.append((u_o_name, u_type))

            # Loop over all axes of X with axis x_j_ax restricted to [0, H_j)
            x_inames = tuple(
                _fresh(f"s_{mc.X_name}_{ax_i}") for ax_i in range(len(x_type.axes))
            )
            x_vars = tuple(Var(nm) for nm in x_inames)
            x_dom = _rect_isl_set(
                [(nm, u_axes[ax_i]) for ax_i, nm in enumerate(x_inames)],
                extra_params=term.sizes,
            )
            j_var = x_vars[mc.x_j_ax]
            x_mirror_vars = tuple(
                _mirror_index(N_ext, j_var) if ax_i == mc.x_j_ax else v
                for ax_i, v in enumerate(x_vars)
            )
            x_lhs_sub = prim.Subscript(Var(mc.X_name), x_vars)
            x_mir_sub = prim.Subscript(Var(mc.X_name), x_mirror_vars)
            if need_even:
                _before_nest(
                    Stmt(
                        id=_fresh(f"{stmt.id}_ue"),
                        inames=x_inames,
                        domain=x_dom,
                        assignee=Access(u_e_name, x_vars),
                        expr=Add((x_lhs_sub, x_mir_sub)),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(nest_order,) if in_place else _next_order(),
                    )
                )
            if need_odd:
                _before_nest(
                    Stmt(
                        id=_fresh(f"{stmt.id}_uo"),
                        inames=x_inames,
                        domain=x_dom,
                        assignee=Access(u_o_name, x_vars),
                        expr=Difference((x_lhs_sub, Product((-1, x_mir_sub)))),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=(nest_order,) if in_place else _next_order(),
                    )
                )
            folded_inputs[in_key] = (u_e_name, u_o_name)
        else:
            u_e_name, u_o_name = folded_inputs[in_key]

        # Helper to build M[k_expr, j_expr] respecting (m_k_ax, m_j_ax)
        def _m_sub(name: str, k_expr: Any, j_expr: Any) -> Any:
            idx = (k_expr, j_expr) if mc.m_k_ax == 0 else (j_expr, k_expr)
            return prim.Subscript(Var(name), idx)

        j_v = Var(mc.j_name)
        k_v = Var(mc.k_name)
        other_reds = tuple(r for r in mc.red.inames if r != mc.j_name)
        other_outs = tuple(o for o in stmt.inames if o != mc.k_name)

        if is_centro:
            # 2. Pre-fold operator matrix M -> M_plus, M_minus of shape (H_k, H_j)
            m_key = (mc.M_name, mc.m_k_ax, mc.m_j_ax, parity)
            if m_key not in folded_matrices:
                mp_name = _fresh(f"{mc.M_name}_even")
                mm_name = _fresh(f"{mc.M_name}_odd")
                m_half_axes = (H_k, H_j) if mc.m_k_ax == 0 else (H_j, H_k)
                m_half_type = ArrType(m_half_axes, m_type.dtype, (False, False))
                new_temporaries.append((mp_name, m_half_type))
                new_temporaries.append((mm_name, m_half_type))

                mk_in = _fresh(f"mk_{mc.k_name}")
                mj_in = _fresh(f"mj_{mc.j_name}")
                mk_v, mj_v = Var(mk_in), Var(mj_in)
                m_dom = _rect_isl_set(
                    [(mk_in, H_k), (mj_in, H_j)],
                    extra_params=term.sizes,
                )
                m_orig = _m_sub(mc.M_name, mk_v, mj_v)
                m_mir = _m_sub(mc.M_name, mk_v, _mirror_index(N_ext, mj_v))
                mp_idx = (mk_v, mj_v) if mc.m_k_ax == 0 else (mj_v, mk_v)
                new_stmts.append(
                    Stmt(
                        id=_fresh(f"{stmt.id}_mp"),
                        inames=(mk_in, mj_in),
                        domain=m_dom,
                        assignee=Access(mp_name, mp_idx),
                        expr=Product((half_c, Add((m_orig, m_mir)))),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=_next_order(),
                    )
                )
                new_stmts.append(
                    Stmt(
                        id=_fresh(f"{stmt.id}_mm"),
                        inames=(mk_in, mj_in),
                        domain=m_dom,
                        assignee=Access(mm_name, mp_idx),
                        expr=Product(
                            (half_c, Difference((m_orig, Product((-1, m_mir)))))
                        ),
                        kind="assign",
                        guard=None,
                        where=stmt.where,
                        order=_next_order(),
                    )
                )
                folded_matrices[m_key] = (mp_name, mm_name)
            else:
                mp_name, mm_name = folded_matrices[m_key]

            # 3. Half-length even and odd contractions into e_buf, o_buf
            e_name = _fresh(f"even_{stmt.assignee.array}")
            o_name = _fresh(f"odd_{stmt.assignee.array}")
            eo_axes = tuple(
                H_k if ax_i == mc.y_k_ax else ax for ax_i, ax in enumerate(y_type.axes)
            )
            eo_type = ArrType(eo_axes, y_type.dtype, y_type.ragged)
            new_temporaries.append((e_name, eo_type))
            new_temporaries.append((o_name, eo_type))

            out_bounds_half = _extents_for_inames(stmt.inames, mc, {mc.k_name: H_k})
            red_bounds_half = _extents_for_inames(
                (*stmt.inames, *mc.red.inames),
                mc,
                {mc.k_name: H_k, mc.j_name: H_j},
            )
            if mc.k_name in unmatched_inames:
                ev_k = _fresh(f"{mc.k_name}_ev")
                ev_inames = tuple(
                    ev_k if nm == mc.k_name else nm for nm in stmt.inames
                )
                ev_out_bounds = [
                    (ev_k if nm == mc.k_name else nm, ext)
                    for nm, ext in out_bounds_half
                ]
                ev_red_bounds = [
                    (ev_k if nm == mc.k_name else nm, ext)
                    for nm, ext in red_bounds_half
                ]
                ev_y_idx = tuple(
                    _replace_var_in_expr(ix, mc.k_name, Var(ev_k))
                    for ix in mc.y_indices
                )
                ev_k_v = Var(ev_k)
            else:
                ev_inames = stmt.inames
                ev_out_bounds = out_bounds_half
                ev_red_bounds = red_bounds_half
                ev_y_idx = mc.y_indices
                ev_k_v = k_v
            dom_out_half = _rect_isl_set(ev_out_bounds, extra_params=term.sizes)
            dom_red_half = _rect_isl_set(ev_red_bounds, extra_params=term.sizes)

            u_e_sub = prim.Subscript(Var(u_e_name), mc.x_indices)
            u_o_sub = prim.Subscript(Var(u_o_name), mc.x_indices)
            e_body = _make_product(
                (_m_sub(mp_name, ev_k_v, j_v), *mc.other_factors, u_e_sub)
            )
            o_body = _make_product(
                (_m_sub(mm_name, k_v, j_v), *mc.other_factors, u_o_sub)
            )

            new_stmts.append(
                Stmt(
                    id=_fresh(f"{stmt.id}_even"),
                    inames=ev_inames,
                    domain=dom_out_half,
                    assignee=Access(e_name, ev_y_idx),
                    expr=Reduction(
                        op="sum",
                        inames=mc.red.inames,
                        domain=dom_red_half,
                        body=e_body,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_next_order(),
                )
            )
            # Odd-N center contribution to e_buf (guarded by N % 2 == 1)
            if not N_even_known:
                em_rename = {o: _fresh(f"{o}_em") for o in stmt.inames}
                em_inames = tuple(em_rename[o] for o in stmt.inames)

                def _subst_em(expr: Any) -> Any:
                    out_e = expr
                    for old_o, new_o in em_rename.items():
                        out_e = _replace_var_in_expr(out_e, old_o, Var(new_o))
                    return out_e

                em_y_idx = tuple(_subst_em(ix) for ix in mc.y_indices)
                x_mid_idx = tuple(
                    H_j if ax_i == mc.x_j_ax else _subst_em(ix)
                    for ax_i, ix in enumerate(mc.x_indices)
                )
                em_other_factors = tuple(_subst_em(f) for f in mc.other_factors)
                mid_term = _make_product(
                    (
                        _m_sub(mc.M_name, _subst_em(k_v), H_j),
                        *em_other_factors,
                        prim.Subscript(Var(mc.X_name), x_mid_idx),
                    )
                )
                em_out_bounds = [(em_rename[nm], ext) for nm, ext in out_bounds_half]
                dom_mid = _rect_isl_set(
                    em_out_bounds, extra_params=term.sizes, odd_checks=(N_ext,)
                )
                if other_reds:
                    mid_red_bounds = [
                        *em_out_bounds,
                        *_extents_for_inames(other_reds, mc, {}),
                    ]
                    mid_expr: Any = Reduction(
                        op="sum",
                        inames=other_reds,
                        domain=_rect_isl_set(
                            mid_red_bounds, extra_params=term.sizes, odd_checks=(N_ext,)
                        ),
                        body=mid_term,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    )
                else:
                    mid_expr = mid_term
                new_stmts.append(
                    Stmt(
                        id=_fresh(f"{stmt.id}_even_mid"),
                        inames=em_inames,
                        domain=dom_mid,
                        assignee=Access(e_name, em_y_idx),
                        expr=Add((prim.Subscript(Var(e_name), em_y_idx), mid_expr)),
                        kind="accumulate",
                        guard=prim.Comparison(prim.Remainder(N_ext, 2), "==", 1),
                        where=stmt.where,
                        order=_next_order(),
                        exactness="approx",
                    )
                )

            od_rename = {o: _fresh(f"{o}_od") for o in stmt.inames}
            od_inames = tuple(od_rename[o] for o in stmt.inames)

            def _subst_od(expr: Any) -> Any:
                out_e = expr
                for old_o, new_o in od_rename.items():
                    out_e = _replace_var_in_expr(out_e, old_o, Var(new_o))
                return out_e

            od_out_bounds = [(od_rename[nm], ext) for nm, ext in out_bounds_half]
            od_red_bounds = [
                *od_out_bounds,
                *_extents_for_inames(mc.red.inames, mc, {mc.j_name: H_j}),
            ]
            od_y_idx = tuple(_subst_od(ix) for ix in mc.y_indices)
            od_body = _subst_od(o_body)
            new_stmts.append(
                Stmt(
                    id=_fresh(f"{stmt.id}_odd"),
                    inames=od_inames,
                    domain=_rect_isl_set(od_out_bounds, extra_params=term.sizes),
                    assignee=Access(o_name, od_y_idx),
                    expr=Reduction(
                        op="sum",
                        inames=mc.red.inames,
                        domain=_rect_isl_set(od_red_bounds, extra_params=term.sizes),
                        body=od_body,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_next_order(),
                )
            )

            # 4. Reconstruct Y[..., k, ...] and Y[..., M-1-k, ...] in a clean nest
            rec_rename = {o: _fresh(f"{o}_rc") for o in stmt.inames}
            rec_inames = tuple(rec_rename[o] for o in stmt.inames)

            def _subst_rec(expr: Any) -> Any:
                out_e = expr
                for old_o, new_o in rec_rename.items():
                    out_e = _replace_var_in_expr(out_e, old_o, Var(new_o))
                return out_e

            rec_out_bounds = [(rec_rename[nm], ext) for nm, ext in out_bounds_half]
            dom_rec = _rect_isl_set(rec_out_bounds, extra_params=term.sizes)
            rec_y_idx = tuple(_subst_rec(ix) for ix in mc.y_indices)
            e_sub_rec = prim.Subscript(Var(e_name), rec_y_idx)
            o_sub_rec = prim.Subscript(Var(o_name), rec_y_idx)
            rec_k_v = Var(rec_rename[mc.k_name])
            y_mir_idx = tuple(
                _mirror_index(M_ext, rec_k_v) if ax_i == mc.y_k_ax else ix
                for ax_i, ix in enumerate(rec_y_idx)
            )
            _runs(
                Stmt(
                    id=_fresh(f"{stmt.id}_lo"),
                    inames=rec_inames,
                    domain=dom_rec,
                    assignee=Access(stmt.assignee.array, rec_y_idx),
                    expr=Add((e_sub_rec, o_sub_rec)),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_next_order(),
                ),
                stmt,
                mc.k_name,
                rec_k_v,
                "whole",
            )
            hi_expr = (
                Difference((o_sub_rec, Product((-1, e_sub_rec))))
                if is_anti
                else Difference((e_sub_rec, Product((-1, o_sub_rec))))
            )
            _runs(
                Stmt(
                    id=_fresh(f"{stmt.id}_hi"),
                    inames=rec_inames,
                    domain=dom_rec,
                    assignee=Access(stmt.assignee.array, y_mir_idx),
                    expr=hi_expr,
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_next_order(),
                ),
                stmt,
                mc.k_name,
                _mirror_index(M_ext, rec_k_v),
                "whole",
            )

            # Odd-M center row Y[..., H_k, ...] (guarded by M % 2 == 1 via 1-point loop)
            if not M_even_known:
                k_mid_name = _fresh(f"{mc.k_name}_mid")
                k_mid_v = Var(k_mid_name)
                # Give other_outs fresh names in the odd-M branch so Loopy never
                # merges the odd-M domain with the main half-domain loop nest.
                mr_rename = {o: _fresh(f"{o}_mr") for o in other_outs}
                mr_other_outs = tuple(mr_rename[o] for o in other_outs)
                mrow_inames = (*mr_other_outs, k_mid_name)

                def _subst_mr(expr: Any) -> Any:
                    out_e = expr
                    for old_o, new_o in mr_rename.items():
                        out_e = _replace_var_in_expr(out_e, old_o, Var(new_o))
                    return out_e

                y_mid_idx = tuple(
                    k_mid_v if ax_i == mc.y_k_ax else _subst_mr(ix)
                    for ax_i, ix in enumerate(mc.y_indices)
                )
                mr_other_factors = tuple(_subst_mr(f) for f in mc.other_factors)
                mid_out_bounds = [
                    (mr_rename[nm], ext)
                    for nm, ext in _extents_for_inames(other_outs, mc, {})
                ]
                dom_mrow_out = _rect_isl_set(
                    mid_out_bounds,
                    extra_params=term.sizes,
                    odd_checks=(M_ext,),
                    pinned_dims=((k_mid_name, H_k, M_ext),),
                )
                dom_mrow_red = _rect_isl_set(
                    [*mid_out_bounds],
                    extra_params=term.sizes,
                    odd_checks=(M_ext,),
                    pinned_dims=((k_mid_name, H_k, M_ext),),
                )
                red_only_bounds = _extents_for_inames(
                    mc.red.inames, mc, {mc.j_name: H_j}
                )
                for r_name, r_ext in red_only_bounds:
                    r_set = _rect_isl_set([(r_name, r_ext)], extra_params=term.sizes)
                    dom_mrow_red = dom_mrow_red.align_params(r_set.get_space())
                    r_set = r_set.align_params(dom_mrow_red.get_space())
                    dom_mrow_red = dom_mrow_red.flat_product(r_set)

                mrow_u = _subst_mr(u_o_sub if is_anti else u_e_sub)
                mrow_body = _make_product(
                    (_m_sub(mc.M_name, k_mid_v, j_v), *mr_other_factors, mrow_u)
                )
                m_odd_guard = prim.Comparison(prim.Remainder(M_ext, 2), "==", 1)
                _runs(
                    Stmt(
                        id=_fresh(f"{stmt.id}_mrow"),
                        inames=mrow_inames,
                        domain=dom_mrow_out,
                        assignee=Access(stmt.assignee.array, y_mid_idx),
                        expr=Reduction(
                            op="sum",
                            inames=mc.red.inames,
                            domain=dom_mrow_red,
                            body=mrow_body,
                            exactness=mc.red.exactness,
                            dtype=mc.red.dtype,
                        ),
                        kind="assign",
                        guard=m_odd_guard,
                        where=stmt.where,
                        order=_next_order(),
                    ),
                    stmt,
                    mc.k_name,
                    k_mid_v,
                    "whole",
                )
                if not is_anti and not N_even_known:
                    x_mid_idx = tuple(
                        H_j if ax_i == mc.x_j_ax else _subst_mr(ix)
                        for ax_i, ix in enumerate(mc.x_indices)
                    )
                    m_center_term = _make_product(
                        (
                            _m_sub(mc.M_name, k_mid_v, H_j),
                            *mr_other_factors,
                            prim.Subscript(Var(mc.X_name), x_mid_idx),
                        )
                    )
                    dom_mc_out = _rect_isl_set(
                        mid_out_bounds,
                        extra_params=term.sizes,
                        odd_checks=(M_ext, N_ext),
                        pinned_dims=((k_mid_name, H_k, M_ext),),
                    )
                    if other_reds:
                        dom_mc_red = dom_mc_out
                        for r_name, r_ext in _extents_for_inames(other_reds, mc, {}):
                            r_set = _rect_isl_set(
                                [(r_name, r_ext)], extra_params=term.sizes
                            )
                            dom_mc_red = dom_mc_red.align_params(r_set.get_space())
                            r_set = r_set.align_params(dom_mc_red.get_space())
                            dom_mc_red = dom_mc_red.flat_product(r_set)
                        mc_expr: Any = Reduction(
                            op="sum",
                            inames=other_reds,
                            domain=dom_mc_red,
                            body=m_center_term,
                            exactness=mc.red.exactness,
                            dtype=mc.red.dtype,
                        )
                    else:
                        mc_expr = m_center_term
                    _runs(
                        Stmt(
                            id=_fresh(f"{stmt.id}_mrow_mid"),
                            inames=mrow_inames,
                            domain=dom_mc_out,
                            assignee=Access(stmt.assignee.array, y_mid_idx),
                            expr=Add(
                                (
                                    prim.Subscript(Var(stmt.assignee.array), y_mid_idx),
                                    mc_expr,
                                )
                            ),
                            kind="accumulate",
                            guard=prim.LogicalAnd(
                                (
                                    m_odd_guard,
                                    prim.Comparison(prim.Remainder(N_ext, 2), "==", 1),
                                )
                            ),
                            where=stmt.where,
                            order=_next_order(),
                            exactness="approx",
                        ),
                        stmt,
                        mc.k_name,
                        k_mid_v,
                        "step",
                    )
        else:
            # Pure "even", "odd", or "alternating" column parity
            out_bounds_full = _extents_for_inames(stmt.inames, mc, {})
            red_bounds_half = _extents_for_inames(
                (*stmt.inames, *mc.red.inames), mc, {mc.j_name: H_j}
            )
            dom_out_full = _rect_isl_set(out_bounds_full, extra_params=term.sizes)
            dom_red_half = _rect_isl_set(red_bounds_half, extra_params=term.sizes)
            u_e_sub = prim.Subscript(Var(u_e_name), mc.x_indices) if need_even else None
            u_o_sub = prim.Subscript(Var(u_o_name), mc.x_indices) if need_odd else None

            if parity == "even":
                body = _make_product(
                    (_m_sub(mc.M_name, k_v, j_v), *mc.other_factors, u_e_sub)
                )
            elif parity == "odd":
                body = _make_product(
                    (_m_sub(mc.M_name, k_v, j_v), *mc.other_factors, u_o_sub)
                )
            else:
                sel = prim.If(
                    prim.Comparison(prim.Remainder(k_v, 2), "==", 0),
                    u_e_sub,
                    u_o_sub,
                )
                body = _make_product(
                    (_m_sub(mc.M_name, k_v, j_v), *mc.other_factors, sel)
                )

            _runs(
                Stmt(
                    id=_fresh(f"{stmt.id}_sym"),
                    inames=stmt.inames,
                    domain=dom_out_full,
                    assignee=stmt.assignee,
                    expr=Reduction(
                        op="sum",
                        inames=mc.red.inames,
                        domain=dom_red_half,
                        body=body,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    ),
                    kind="assign",
                    guard=None,
                    where=stmt.where,
                    order=_own_order(stmt),
                ),
                stmt,
                mc.k_name,
                k_v,
                "whole",
            )
            if parity in ("even", "alternating") and not N_even_known:
                x_mid_idx = tuple(
                    H_j if ax_i == mc.x_j_ax else ix
                    for ax_i, ix in enumerate(mc.x_indices)
                )
                mid_term = _make_product(
                    (
                        _m_sub(mc.M_name, k_v, H_j),
                        *mc.other_factors,
                        prim.Subscript(Var(mc.X_name), x_mid_idx),
                    )
                )
                dom_mid = _rect_isl_set(
                    out_bounds_full, extra_params=term.sizes, odd_checks=(N_ext,)
                )
                if parity == "alternating":
                    # Only even k rows have non-zero center term
                    import islpy as isl

                    k_pos = dom_mid.find_dim_by_name(isl.dim_type.set, mc.k_name)
                    if k_pos >= 0:
                        k_even_set = isl.Set(
                            f"{{ [{', '.join(stmt.inames)}] : ({mc.k_name}) % 2 = 0 }}"
                        )
                        dom_mid = dom_mid.intersect(
                            k_even_set.align_params(dom_mid.get_space())
                        )
                if other_reds:
                    mc_red_bounds = _extents_for_inames(
                        (*stmt.inames, *other_reds), mc, {}
                    )
                    mid_expr = Reduction(
                        op="sum",
                        inames=other_reds,
                        domain=_rect_isl_set(
                            mc_red_bounds, extra_params=term.sizes, odd_checks=(N_ext,)
                        ),
                        body=mid_term,
                        exactness=mc.red.exactness,
                        dtype=mc.red.dtype,
                    )
                else:
                    mid_expr = mid_term
                _runs(
                    Stmt(
                        id=_fresh(f"{stmt.id}_sym_mid"),
                        inames=stmt.inames,
                        domain=dom_mid,
                        assignee=stmt.assignee,
                        expr=Add(
                            (
                                prim.Subscript(
                                    Var(stmt.assignee.array), stmt.assignee.indices
                                ),
                                mid_expr,
                            )
                        ),
                        kind="accumulate",
                        guard=None,
                        where=stmt.where,
                        order=_own_order(stmt, 1),
                        exactness="approx",
                    ),
                    stmt,
                    mc.k_name,
                    k_v,
                    "step",
                )

    folded_name = f"{term.name}_fold_{axis_name}"
    folded_term = Term(
        name=folded_name,
        params=term.params,
        sizes=term.sizes,
        stmts=sequenced(new_stmts),
        post=None,
        reflected=term.reflected,
        temporaries=tuple(new_temporaries),
        # the new ones are the kernel's own arrays, as those of its body are
        scratch=(
            *term.scratch,
            *(made for made, _ in new_temporaries[len(term.temporaries) :]),
        ),
        scoped_temporaries=term.scoped_temporaries,
        offsets=term.offsets,
        where=term.where,
        tables=term.tables,
        binders=tuple(new_binders),
        set_aside=term.set_aside,
        temporary_storage=term.temporary_storage,
        stored_counts=term.stored_counts,
        deferred_counts=term.deferred_counts,
        size_conditions=term.size_conditions,
    )

    halves = {made for made, _ in new_temporaries[len(term.temporaries) :]}
    for made in new_stmts:
        if made.assignee.array in halves:
            origins[made.id] = rewrites.Added("the even or odd half of a factor")
    text = f"fold_symmetric({axis_name!r}, parity={parity!r})"
    record = rewrites.kept(
        term,
        folded_term,
        text,
        origins,
        arrays=tuple((name, "a half of a factor") for name in sorted(halves)),
    )
    rewrites.rewritten(
        term,
        folded_term,
        record,
        schedule=schedule,
        recipe=("fold_symmetric", (axis_name,), {"parity": parity}),
    )
    checked = rewrites.evidence_of(folded_term).facts

    fact = Fact(
        id=f"fold-symmetric:{term.name}:{axis_name}:{parity}",
        kind="fold-symmetric",
        statement=(
            f"even/odd folding of {term.name} along axis {axis_name!r} "
            f"(parity={parity!r}, matrices={[g.matrix_name for g in guards]}) "
            f"halves contraction FLOPs with {len(checked)} ISL obligations (0 refuted)"
        ),
        term=None,
        status=Status.DECIDED,
        decided_by="isl+symmetry",
        provenance={
            "oracle": "isl+symmetry",
            "axis": axis_name,
            "parity": parity,
            "matrices": [g.matrix_name for g in guards],
            "verified_residuals": verified_residuals,
            "verified_obligations": rewrites.evidence_of(folded_term).proved,
        },
        where=term.where or "<fold_symmetric>",
        owner=folded_name,
    )
    return folded_term, tuple(guards), fact


def fold_symmetric_schedule(
    schedule: Schedule,
    axis: Any,
    *,
    parity: str = "even_odd",
    matrix: Any = None,
    rtol: float | None = None,
    atol: float | None = None,
) -> Schedule:
    """Apply checked even/odd centrosymmetric folding along ``axis`` on ``schedule``."""
    from loopty.ir.handles import Loop
    from loopty.schedule import rewrites
    from loopty.schedule.helpers import IllegalCast, _called_at

    taken = schedule._history[schedule.__dict__.get("_term_steps", 0) :]
    if taken:
        raise IllegalCast(
            f"fold_symmetric({axis!r}) comes after {taken[0]}: algebraic folding "
            "rewrites the contraction term, so apply .fold_symmetric(...) "
            f"before {taken[0]}"
        )

    if isinstance(axis, str):
        axis_name = axis
    elif isinstance(axis, Loop):
        axis_name = (
            axis.made
            if axis.made is not None
            else (axis.binder.name if axis.binder is not None else str(axis))
        )
    else:
        axis_name = getattr(axis, "name", str(axis))

    folded_term, new_guards, fact = _fold_symmetric_term(
        schedule._term,
        axis_name,
        parity=parity,
        matrix=matrix,
        examples=schedule._examples,
        rtol=rtol,
        atol=atol,
        schedule=schedule,
    )
    out = rewrites.scheduled(
        schedule,
        rewrites.made_kernel(
            folded_term, schedule._source, f"fold_symmetric({axis_name})"
        ),
    )

    prev_meta: SymmetricFoldMeta | None = schedule.__dict__.get("_symmetric_fold_meta")
    prev_guards: tuple[SymmetryGuard, ...] = schedule.__dict__.get(
        "_symmetry_guards", ()
    )
    all_guards = (*prev_guards, *new_guards)
    if prev_meta is not None:
        meta = SymmetricFoldMeta(
            folded_axes=(*prev_meta.folded_axes, axis_name),
            matrices=(*prev_meta.matrices, *(g.matrix_name for g in new_guards)),
            parities=(*prev_meta.parities, parity),
            guards=all_guards,
            facts=(*prev_meta.facts, fact),
        )
    else:
        meta = SymmetricFoldMeta(
            folded_axes=(axis_name,),
            matrices=tuple(g.matrix_name for g in new_guards),
            parities=(parity,),
            guards=all_guards,
            facts=(fact,),
        )

    recipe = ("fold_symmetric", (axis_name,), {"parity": parity})
    text = f"fold_symmetric({axis_name!r}, parity={parity!r})"
    out._first_source = schedule._first_source
    out._made_at = schedule._made_at
    out._history = (*schedule._history, text)
    out._steps = (*schedule._steps, recipe)
    out._steps_at = (*schedule._steps_at, _called_at())
    out._term_steps = out._source_steps = len(out._steps)
    out._facts = (*schedule._facts, fact)
    out._symmetry_guards = all_guards
    out._symmetric_fold_meta = meta
    if schedule._examples is not None:
        out._examples = dict(schedule._examples)
    return out
