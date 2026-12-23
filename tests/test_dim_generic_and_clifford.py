"""Tests for dimension-independent primitives (``loopty.ir.dim_generic``) and
compile-time-pruned Geometric / Clifford Algebra (``loopty.derive.clifford``).
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    IslOracle,
    Real,
    Schedule,
    emit_code,
    facts_for,
    kernel,
)
from loopty.derive import clifford as cl_mod
from loopty.derive.clifford import (
    CliffordAlgebra,
    Signature,
    derive_clifford_kernel,
    lower_clifford_expr,
    reflect,
    rotate,
    rotor_between,
    rotor_from_plane,
    verify_clifford_identities,
)
from loopty.ir import dim_generic as dg_mod
from loopty.ir.dim_generic import (
    DimSpec,
    MultiIndex,
    cone_partition,
    flat_to_multi,
    hypercube_butterfly,
    make_hypercube_butterfly_kernel,
    make_tensor_apply_kernel,
    make_tensor_apply_pipeline,
    multi_to_flat,
    nd_domain,
    nd_strides,
    tensor_apply,
)


def _assert_zero_refuted(sched_or_knl) -> None:
    if hasattr(sched_or_knl, "facts"):
        facts = sched_or_knl.facts()
        refuted = [f for f in facts if f.status == Status.REFUTED]
        assert not refuted, f"Refuted schedule/kernel facts: {refuted}"
        term = sched_or_knl.term
    else:
        term = sched_or_knl
    checked = facts_for(term, IslOracle())
    refuted_isl = [f for f in checked if f.status == Status.REFUTED]
    assert not refuted_isl, f"Refuted ISL facts: {refuted_isl}"


def _dense_kronecker_apply(factors: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    """Reference dense Kronecker product ``(F_0 ⊗ ... ⊗ F_{d-1}) @ vec(x)``."""
    K = factors[0]
    for F in factors[1:]:
        K = np.kron(K, F)
    out_shape = tuple(F.shape[0] for F in factors)
    return (K @ x.reshape(-1)).reshape(out_shape)


# ---------------------------------------------------------------------------
# 0. Lazy-import boundary & DERIVE_METHODS wiring
# ---------------------------------------------------------------------------


def test_lazy_import_boundary_and_derive_methods() -> None:
    """Importing ``dim_generic`` and ``derive.clifford`` loads zero heavy deps."""
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    probe = f"""import sys
sys.path.insert(0, {src_dir!r})
import loopty.ir.dim_generic
import loopty.derive.clifford
heavy = ('loopy', 'islpy', 'numpy', 'pyopencl', 'lanky', 'pymbolic')
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"unexpected eager imports: {{loaded}}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)

    assert isinstance(dg_mod.DERIVE_METHODS, dict)
    assert "tensor_apply" in dg_mod.DERIVE_METHODS
    assert "hypercube_butterfly" in dg_mod.DERIVE_METHODS
    assert "cone_partition" in dg_mod.DERIVE_METHODS
    assert all(callable(fn) for fn in dg_mod.DERIVE_METHODS.values())

    assert isinstance(cl_mod.DERIVE_METHODS, dict)
    assert "clifford_algebra" in cl_mod.DERIVE_METHODS
    assert "lower_clifford_expr" in cl_mod.DERIVE_METHODS
    assert "derive_clifford_kernel" in cl_mod.DERIVE_METHODS
    assert all(callable(fn) for fn in cl_mod.DERIVE_METHODS.values())


# ---------------------------------------------------------------------------
# 1. DimSpec, nd_domain, nd_strides, flat_to_multi, multi_to_flat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extents",
    [
        (5,),
        (3, 4),
        (2, 3, 5),
        (2, 3, 2, 4),
    ],
)
def test_dimspec_strides_and_multi_index_bijection(extents: tuple[int, ...]) -> None:
    d = len(extents)
    spec = nd_domain(d, extents)
    assert spec.dim == d
    assert spec.extents == extents
    assert spec.orthant_count == 2**d
    assert spec.cone_count == 2 * d
    assert spec.total_size == math.prod(extents)
    assert spec.strides == nd_strides(extents)
    assert spec.unroll_axes(lambda a: a * 2) == tuple(a * 2 for a in range(d))

    # Exact bijection between flat indices and row-major multi-indices.
    pts = list(spec.iter_points())
    assert len(pts) == spec.total_size
    for flat, multi in enumerate(pts):
        assert multi_to_flat(multi, extents) == flat
        assert flat_to_multi(flat, extents) == multi
        assert spec.multi_to_flat(multi) == flat
        assert spec.flat_to_multi(flat) == multi


def test_dimspec_hypercube_and_symbolic_extents() -> None:
    from lanky.terms import Var, structurally_equal

    cube = nd_domain(3, 4)
    assert cube == DimSpec.hypercube(3, 4)
    assert cube.total_size == 64
    assert cube.strides == (16, 4, 1)

    q = Var("q")
    sym_cube = DimSpec.hypercube(3, q)
    assert structurally_equal(sym_cube.strides[0], q * q)
    assert structurally_equal(sym_cube.strides[1], q)
    assert sym_cube.strides[2] == 1
    assert sym_cube.arr_type() is not None

    i0, i1, i2 = Var("i0"), Var("i1"), Var("i2")
    flat_expr = sym_cube.multi_to_flat((i0, i1, i2))
    assert "i2" in str(flat_expr)
    decoded = sym_cube.flat_to_multi(Var("k"))
    assert len(decoded) == 3

    with pytest.raises(ValueError, match="dim"):
        nd_domain(0, (3,))
    with pytest.raises(ValueError, match="extents"):
        DimSpec(2, (3,))


# ---------------------------------------------------------------------------
# 2. Separable d-D Kronecker tensor_apply (dim = 1, 2, 3, 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "shapes"),
    [
        (1, [(5, 7)]),
        (2, [(4, 5), (3, 6)]),
        (3, [(3, 4), (4, 3), (5, 4)]),
        (4, [(2, 3), (3, 2), (2, 4), (3, 3)]),
    ],
)
def test_tensor_apply_kernel_and_native_c_parity(
    dim: int, shapes: list[tuple[int, int]]
) -> None:
    rng = np.random.default_rng(100 + dim)
    factors = [rng.standard_normal(s) for s in shapes]
    in_shape = tuple(s[1] for s in shapes)
    x = rng.standard_normal(in_shape)

    knl = make_tensor_apply_kernel(dim)
    _assert_zero_refuted(knl)
    sched = Schedule(knl, target="c")
    _assert_zero_refuted(sched)

    ref = _dense_kronecker_apply(factors, x)

    # Native C execution via tensor_apply
    y_c = tensor_apply(dim, factors, x, backend="c")
    assert y_c.shape == ref.shape
    assert float(np.max(np.abs(y_c - ref))) < 1e-13

    # Native Python reference execution via tensor_apply
    y_py = tensor_apply(dim, factors, x, backend="native")
    assert float(np.max(np.abs(y_py - ref))) < 1e-13

    # Bound callable form (x=None) and flat 1D input
    op = tensor_apply(dim, factors)
    y_flat = op(x.reshape(-1))
    assert y_flat.shape == (ref.size,)
    assert float(np.max(np.abs(y_flat - ref.reshape(-1)))) < 1e-13


def test_tensor_apply_isotropic_fp32_and_pipeline() -> None:
    rng = np.random.default_rng(202)
    F = rng.standard_normal((4, 4)).astype(np.float32)
    x = rng.standard_normal((4, 4, 4)).astype(np.float32)
    y = tensor_apply(3, F, x, backend="c")
    ref = _dense_kronecker_apply([F, F, F], x)
    assert y.dtype == np.float32
    assert float(np.max(np.abs(y - ref))) < 1e-5

    # Multi-stage Pipeline for 3D separable contraction with arena verification.
    pipe = make_tensor_apply_pipeline(3)
    plan = pipe.arena_plan(
        sizes={"M0": 3, "M1": 4, "M2": 2, "N0": 4, "N1": 3, "N2": 5}
    )
    plan.verify_disjoint()
    compiled_pipe = pipe.compile_c()

    F0 = rng.standard_normal((3, 4))
    F1 = rng.standard_normal((4, 3))
    F2 = rng.standard_normal((2, 5))
    x3 = rng.standard_normal((4, 3, 5))
    y3 = np.zeros((3, 4, 2))
    compiled_pipe(F0=F0, F1=F1, F2=F2, x=x3, y=y3)
    ref3 = _dense_kronecker_apply([F0, F1, F2], x3)
    assert float(np.max(np.abs(y3 - ref3))) < 1e-13


# ---------------------------------------------------------------------------
# 3. B_d (2^d-orthant) Walsh-Hadamard Hypercube Butterfly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_hypercube_butterfly_exact_and_native_c(dim: int) -> None:
    bf = hypercube_butterfly(dim)
    n = 1 << dim
    assert bf.size == n
    assert bf.symmetry_factor == n
    assert bf.num_stages == dim
    assert bf.add_count == dim * n
    assert bf.mul_count == 0
    assert len(bf.orthant_signs) == n

    H = bf.matrix()
    # Involutive: H_d^2 == 2^d * I
    assert float(np.max(np.abs(H @ H - float(n) * np.eye(n)))) < 1e-14

    # Verify both single and batched @kernels: 0 REFUTED + C parity
    rng = np.random.default_rng(300 + dim)
    for batched in (False, True):
        knl = make_hypercube_butterfly_kernel(dim, batched=batched)
        _assert_zero_refuted(knl)
        sched = Schedule(knl, target="c")
        _assert_zero_refuted(sched)
        code = emit_code(sched)
        # Zero branches in emitted butterfly C code
        assert "if (" not in code

    x1 = rng.standard_normal(n)
    y1 = bf(x1, backend="c")
    assert float(np.max(np.abs(y1 - H @ x1))) < 1e-13
    # Involution round-trip
    x1_rec = bf(y1, inverse=True, backend="c")
    assert float(np.max(np.abs(x1_rec - x1))) < 1e-13

    # Batched (B, 2^d)
    xb = rng.standard_normal((17, n))
    yb = hypercube_butterfly(dim, xb, backend="c")
    assert float(np.max(np.abs(yb - xb @ H.T))) < 1e-13
    xb_rec = hypercube_butterfly(dim, yb, inverse=True, backend="c")
    assert float(np.max(np.abs(xb_rec - xb))) < 1e-13

    # Also test Schedule.batch composition on the single-vector butterfly kernel.
    if dim <= 3:
        from lanky.terms import Var

        single_knl = make_hypercube_butterfly_kernel(dim, batched=False)
        lifted = Schedule(single_knl, target="c").batch(
            "b", Var("B"), layout="leading"
        )
        _assert_zero_refuted(lifted)
        y_lifted = np.zeros_like(xb)
        lifted.compiled()(x=xb, y=y_lifted)
        assert float(np.max(np.abs(y_lifted - xb @ H.T))) < 1e-13


# ---------------------------------------------------------------------------
# 4. MultiIndex(dim, order) & canonical 2d-cone List-2 cone_partition(dim)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "order"),
    [(1, 5), (2, 4), (3, 4), (4, 3)],
)
def test_multi_index_basis_and_parity_masks(dim: int, order: int) -> None:
    mi = MultiIndex(dim, order)
    assert len(mi) == math.comb(order + dim, dim)
    assert len(mi.parity_masks) == len(mi)

    # Verify ascending total degree & O(1) index_of.
    prev_deg = 0
    for i, alpha in enumerate(mi):
        deg = sum(alpha)
        assert prev_deg <= deg <= order
        prev_deg = deg
        assert mi.index_of(alpha) == i
        assert alpha in mi

    # Verify parity mask matches Walsh-Hadamard orthant reflection signs exactly.
    bf = hypercube_butterfly(dim)
    H = bf.matrix()
    for alpha, pmask in zip(mi, mi.parity_masks, strict=True):
        assert mi.parity_mask(alpha) == pmask
        for omask, signs in enumerate(bf.orthant_signs):
            monomial_sign = math.prod(s**k for s, k in zip(signs, alpha, strict=True))
            assert monomial_sign == int(H[pmask, omask])

    # Parity partition covers full basis disjointly.
    by_p = mi.by_parity()
    assert len(by_p) == 1 << dim
    flattened = [a for items in by_p.values() for a in items]
    assert len(flattened) == len(mi)
    assert set(flattened) == set(mi.indices)

    # Combinatorial helpers
    if dim == 2 and order >= 3:
        assert mi.factorial((2, 3)) == 12
        assert mi.multinomial((2, 1)) == 3
        assert mi.binomial((3, 2), (1, 1)) == 6


@pytest.mark.parametrize(
    ("dim", "expected_cones", "expected_offsets"),
    [
        (1, 2, 4),
        (2, 4, 40),
        (3, 6, 316),
        (4, 8, 2320),
    ],
)
def test_cone_partition_exact_list2_coverage(
    dim: int, expected_cones: int, expected_offsets: int
) -> None:
    part = cone_partition(dim)
    assert part.num_cones == expected_cones
    assert part.total_offsets == expected_offsets
    assert part.verify_exact_coverage() is True

    # Spot-check cone_of and opposite-cone negation symmetry.
    for axis in range(dim):
        c_neg = part.cones[2 * axis]
        c_pos = part.cones[2 * axis + 1]
        assert c_neg.axis == axis and c_neg.sign == -1
        assert c_pos.axis == axis and c_pos.sign == 1
        assert {tuple(-v for v in off) for off in c_pos.offsets} == set(
            c_neg.offsets
        )
        for off in c_pos.offsets[:10]:
            assert part.cone_of(off) == c_pos


# ---------------------------------------------------------------------------
# 5. Clifford Algebra Cl(p, q, r): Euclidean, PGA Cl(3,0,1), Minkowski
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_clifford_euclidean_identities(dim: int) -> None:
    cl = CliffordAlgebra(dim, 0)
    assert cl.dim == dim
    assert cl.num_blades == 1 << dim
    errs = verify_clifford_identities(cl, rng_seed=42 + dim, tol=1e-12)
    assert errs["reflect_involution"] < 1e-12
    assert errs["reflect_norm_preserve"] < 1e-12
    if dim >= 2:
        assert errs["rotor_unitarity"] < 1e-12
        assert errs["rotor_norm_preserve"] < 1e-12
        assert errs["rotor_between"] < 1e-12
    if dim == 2:
        assert errs["rotor_2d_matrix"] < 1e-12
    if dim == 3:
        assert errs["wedge_3d_dual_cross"] < 1e-12
        assert errs["rotor_3d_rodrigues"] < 1e-12


def test_clifford_operations_contractions_and_antiparallel_rotor() -> None:
    cl3 = CliffordAlgebra(3, 0)
    e1, e2, e3 = cl3.e(1), cl3.e(2), cl3.e(3)

    # Anticommutativity & pseudoscalar square
    assert (e1 * e2 + e2 * e1).is_zero
    assert (e1 * e2).wedge(e3) == cl3.pseudoscalar() or (
        ((e1 * e2).wedge(e3) - cl3.pseudoscalar()).is_zero
    )
    I3 = cl3.pseudoscalar()
    assert float((I3 * I3).scalar_part) == -1.0

    # Involutions on mixed multivector
    mv = cl3.scalar(2.0) + 3.0 * e1 + 4.0 * (e1 ^ e2) + 5.0 * I3
    assert float(mv.reverse()["1"]) == 2.0
    assert float(mv.reverse()["e1"]) == 3.0
    assert float(mv.reverse()["e12"]) == -4.0
    assert float(mv.reverse()["e123"]) == -5.0
    assert float(mv.involute()["e1"]) == -3.0
    assert float(mv.involute()["e12"]) == 4.0
    assert float(mv.conjugate()["e1"]) == -3.0
    assert float(mv.conjugate()["e12"]) == -4.0
    assert float(mv.conjugate()["e123"]) == 5.0

    # Left/right contraction and fat dot
    assert float((e1.left_contract(e1 ^ e2))["e2"]) == 1.0
    assert float(((e1 ^ e2).right_contract(e2))["e1"]) == 1.0
    assert float((e1 | (e1 ^ e2))["e2"]) == 1.0

    # Antiparallel rotor_between(u, -u)
    u = cl3.vector((1.0, 2.0, -3.0))
    R_180 = rotor_between(u, -u)
    rotated = rotate(u, R_180)
    err_180 = np.max(np.abs(np.array(rotated.to_vector()) + np.array(u.to_vector())))
    assert float(err_180) < 1e-12


def test_clifford_pga_3d_rigid_motions_and_minkowski() -> None:
    # 3D PGA: Cl(3, 0, 1), e1^2=e2^2=e3^2=+1, e4^2=0 (degenerate e0)
    pga = CliffordAlgebra(3, 0, 1)
    assert pga.signature == Signature(3, 0, 1)
    assert pga.signature.is_degenerate
    e1, e2, e3, e0 = pga.e(1), pga.e(2), pga.e(3), pga.e(4)
    assert (e0 * e0).is_zero

    # Pure translation motor T = 1 - 0.5 * (tx e0e1 + ty e0e2 + tz e0e3)
    tx, ty, tz = 1.5, -2.0, 3.25
    T = pga.one() - 0.5 * (tx * (e0 ^ e1) + ty * (e0 ^ e2) + tz * (e0 ^ e3))
    assert ((T * T.reverse()) - pga.one()).is_zero
    # Translate plane P = nx e1 + ny e2 + nz e3 + d e0 -> d' = d - n.t
    nx, ny, nz, d = 0.0, 1.0, 0.0, 5.0
    plane = nx * e1 + ny * e2 + nz * e3 + d * e0
    moved = T * plane * T.reverse()
    assert abs(float(moved["e1"]) - nx) < 1e-13
    assert abs(float(moved["e2"]) - ny) < 1e-13
    assert abs(float(moved["e3"]) - nz) < 1e-13
    assert abs(float(moved["e4"]) - (d - (nx * tx + ny * ty + nz * tz))) < 1e-13

    # General PGA screw motor M = T * R has Study-number inverse M * M.inv() == 1
    R = rotor_from_plane(e1 ^ e2, 0.8)
    M = T * R
    ident = (M * M.inv()).simplify()
    assert abs(float(ident.scalar_part) - 1.0) < 1e-12
    assert all(abs(float(c)) < 1e-12 for m, c in ident.blades.items() if m != 0)

    # Minkowski Cl(1, 3): signature (+, -, -, -)
    mink = CliffordAlgebra(1, 3)
    g0, g1, g2, g3 = mink.e(1), mink.e(2), mink.e(3), mink.e(4)
    assert float((g0 * g0).scalar_part) == 1.0
    assert float((g1 * g1).scalar_part) == -1.0
    # Null vector cannot be inverted
    null_v = g0 + g1
    assert float(null_v.norm_sq()) == 0.0
    with pytest.raises(ZeroDivisionError):
        null_v.inv()
    # Lorentz boost in (t, x) plane: B = cosh(phi/2) + sinh(phi/2) * g0*g1
    phi = 0.65
    B = mink.scalar(math.cosh(phi / 2.0)) + math.sinh(phi / 2.0) * (g0 ^ g1)
    event = 2.5 * g0 + 1.1 * g1 - 0.7 * g2 + 0.3 * g3
    boosted = B * event * B.reverse()
    assert abs(float(boosted.norm_sq()) - float(event.norm_sq())) < 1e-12

    # Minkowski Cl(3, 1): signature (+, +, +, -)
    mink31 = CliffordAlgebra(3, 1)
    assert mink31.metric == (1, 1, 1, -1)
    v31 = mink31.vector((1.0, 2.0, 3.0, 5.0))
    assert float(v31.norm_sq()) == 1.0 + 4.0 + 9.0 - 25.0


# ---------------------------------------------------------------------------
# 6. Transparent Multivector tracing inside @kernel & blade-pruned lowering
# ---------------------------------------------------------------------------


_CL3_DIRECT = CliffordAlgebra(3, 0)


@kernel
def _reflect_3d_direct_kernel(
    v: Arr[Fin[N], Fin[3], Real],  # noqa: F821
    n: Arr[Fin[N], Fin[3], Real],  # noqa: F821
    out: Arr[Fin[N], Fin[3], Real],  # noqa: F821
):
    for i in out.dom:
        mv_v = _CL3_DIRECT.vector((v[i, 0], v[i, 1], v[i, 2]))
        mv_n = _CL3_DIRECT.vector((n[i, 0], n[i, 1], n[i, 2]))
        res = _CL3_DIRECT.reflect(mv_v, mv_n)
        r0, r1, r2 = res.to_vector()
        out[i, 0] = r0
        out[i, 1] = r1
        out[i, 2] = r2


def test_multivector_transparent_inside_user_kernel() -> None:
    """``Multivector`` works directly inside a Loopty ``@kernel`` body."""
    _assert_zero_refuted(_reflect_3d_direct_kernel)
    sched = Schedule(_reflect_3d_direct_kernel, target="c")
    _assert_zero_refuted(sched)

    rng = np.random.default_rng(77)
    V = rng.standard_normal((16, 3))
    Nvec = rng.standard_normal((16, 3))
    out = np.zeros((16, 3))
    sched.compiled()(v=V, n=Nvec, out=out)

    # Exact Householder reference
    dots = np.sum(V * Nvec, axis=1, keepdims=True)
    nnsq = np.sum(Nvec * Nvec, axis=1, keepdims=True)
    ref = V - 2.0 * (dots / nnsq) * Nvec
    assert float(np.max(np.abs(out - ref))) < 1e-13


def test_lower_clifford_expr_cancels_spurious_blades() -> None:
    """Raw ``R * v * ~R`` cancels ``e123`` identically to 0 at compile time."""
    cl3 = CliffordAlgebra(3, 0)
    # Use raw geometric product `R * v * R.reverse()` (NOT `rotate`) to prove
    # polynomial cancellation prunes the `e123` blade automatically!
    lowered = lower_clifford_expr(
        cl3,
        inputs={"v": "vector", "R": "rotor"},
        expr_fn=lambda v, R: R * v * R.reverse(),
    )
    assert lowered.output_masks == (1, 2, 4)
    assert lowered.stats.total_blades == 8
    assert lowered.stats.active_output_blades == 3
    assert lowered.stats.pruned_output_blades == 5
    assert lowered.stats.pruned_fraction == pytest.approx(5 / 8)


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_derive_clifford_reflection_kernel_native_c_all_dims(dim: int) -> None:
    """Dimension-independent ``reflect(v, n)`` lowers cleanly in 1D, 2D, 3D, 4D."""
    cl = CliffordAlgebra(dim, 0)
    knl = derive_clifford_kernel(
        cl,
        inputs={"v": "vector", "n": "vector"},
        expr_fn=lambda v, n: reflect(v, n),
        name=f"householder_reflect_{dim}d",
        batched=True,
    )
    _assert_zero_refuted(knl)
    sched = Schedule(knl, target="c")
    _assert_zero_refuted(sched)

    # Verify compile-time blade pruning: only `dim` vector blades survive out of 2^dim!
    assert knl.pruning_stats.active_output_blades == dim
    assert knl.pruning_stats.pruned_output_blades == (1 << dim) - dim
    code = emit_code(sched)
    assert f"householder_reflect_{dim}d" in code

    rng = np.random.default_rng(500 + dim)
    V = rng.standard_normal((24, dim))
    Nvec = rng.standard_normal((24, dim))
    Nvec[np.linalg.norm(Nvec, axis=1) < 1e-3] = 1.0
    out1 = np.zeros_like(V)
    out2 = np.zeros_like(V)

    comp = sched.compiled()
    comp(v=V, n=Nvec, out=out1)
    comp(v=out1, n=Nvec, out=out2)

    dots = np.sum(V * Nvec, axis=1, keepdims=True)
    nnsq = np.sum(Nvec * Nvec, axis=1, keepdims=True)
    ref = V - 2.0 * (dots / nnsq) * Nvec

    assert float(np.max(np.abs(out1 - ref))) < 1e-13
    # Reflection involution in Native C: reflect(reflect(v, n), n) == v
    assert float(np.max(np.abs(out2 - V))) < 1e-13


def test_derive_clifford_2d_3d_4d_rotors_and_3d_cross_native_c() -> None:
    rng = np.random.default_rng(909)

    # 1. 2D rotor from angle theta (uniform scalar) -> matches [[cos, -sin], [sin, cos]]
    cl2 = CliffordAlgebra(2, 0)
    rot2_knl = derive_clifford_kernel(
        cl2,
        inputs={"v": "vector", "theta": "scalar"},
        expr_fn=lambda v, theta: rotate(v, rotor_from_plane(cl2.blade(0, 1), theta)),
        name="rotate_2d_angle",
        batched=True,
        uniform_inputs=("theta",),
    )
    _assert_zero_refuted(rot2_knl)
    s2 = Schedule(rot2_knl, target="c")
    _assert_zero_refuted(s2)
    assert rot2_knl.pruning_stats.pruned_output_blades == 2  # 2 of 4 blades pruned

    V2 = rng.standard_normal((20, 2))
    theta = 0.91
    out2 = np.zeros_like(V2)
    s2.compiled()(v=V2, theta=theta, out=out2)
    c, s = math.cos(theta), math.sin(theta)
    Rmat = np.array([[c, -s], [s, c]])
    assert float(np.max(np.abs(out2 - V2 @ Rmat.T))) < 1e-13

    # 2. 3D uniform rotor rotation (4 rotor blades, 3 vector blades -> 5/8 pruned)
    cl3 = CliffordAlgebra(3, 0)
    rot3_knl = derive_clifford_kernel(
        cl3,
        inputs={"v": "vector", "R": "rotor"},
        expr_fn=lambda v, R: rotate(v, R),
        name="rotate_3d_rotor",
        batched=True,
        uniform_inputs=("R",),
    )
    _assert_zero_refuted(rot3_knl)
    s3 = Schedule(rot3_knl, target="c")
    _assert_zero_refuted(s3)
    assert rot3_knl.pruning_stats.active_output_blades == 3
    assert rot3_knl.pruning_stats.pruned_output_blades == 5

    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    ang = 1.23
    R3_mv = rotor_from_plane(cl3.vector(axis) * cl3.pseudoscalar(), ang)
    R3_arr = np.array(
        [float(R3_mv[m]) for m in rot3_knl.clifford_meta.input_masks["R"]],
        dtype=np.float64,
    )
    V3 = rng.standard_normal((32, 3))
    out3 = np.zeros_like(V3)
    s3.compiled()(v=V3, R=R3_arr, out=out3)

    # Rodrigues formula reference
    c3, s3_val = math.cos(ang), math.sin(ang)
    rodrigues = (
        V3 * c3
        + np.cross(axis[None, :], V3) * s3_val
        + axis[None, :] * np.sum(V3 * axis[None, :], axis=1, keepdims=True) * (1.0 - c3)
    )
    assert float(np.max(np.abs(out3 - rodrigues))) < 1e-13
    # Norm preservation
    norm_err3 = np.max(np.abs(np.sum(out3**2, axis=1) - np.sum(V3**2, axis=1)))
    assert float(norm_err3) < 1e-12

    # 3. 3D cross product via (a ^ b).dual() in Native C
    cross_knl = derive_clifford_kernel(
        cl3,
        inputs={"a": "vector", "b": "vector"},
        expr_fn=lambda a, b: a.wedge(b).dual(),
        name="cross_3d_clifford",
        batched=True,
    )
    _assert_zero_refuted(cross_knl)
    sc = Schedule(cross_knl, target="c")
    _assert_zero_refuted(sc)
    A3 = rng.standard_normal((16, 3))
    B3 = rng.standard_normal((16, 3))
    C3 = np.zeros_like(A3)
    sc.compiled()(a=A3, b=B3, out=C3)
    assert float(np.max(np.abs(C3 - np.cross(A3, B3)))) < 1e-13

    # 4. 4D simple planar rotation in e12 plane: 12/16 (75%) blades pruned!
    cl4 = CliffordAlgebra(4, 0)
    rot4_knl = derive_clifford_kernel(
        cl4,
        inputs={"v": "vector", "theta": "scalar"},
        expr_fn=lambda v, theta: rotate(v, rotor_from_plane(cl4.blade(0, 1), theta)),
        name="rotate_4d_plane",
        batched=True,
        uniform_inputs=("theta",),
    )
    _assert_zero_refuted(rot4_knl)
    s4 = Schedule(rot4_knl, target="c")
    _assert_zero_refuted(s4)
    assert rot4_knl.pruning_stats.active_output_blades == 4
    assert rot4_knl.pruning_stats.pruned_output_blades == 12
    assert rot4_knl.pruning_stats.pruned_fraction == pytest.approx(0.75)

    V4 = rng.standard_normal((16, 4))
    out4 = np.zeros_like(V4)
    s4.compiled()(v=V4, theta=theta, out=out4)
    ref4 = V4.copy()
    ref4[:, :2] = V4[:, :2] @ Rmat.T
    assert float(np.max(np.abs(out4 - ref4))) < 1e-13
    norm_err4 = np.max(np.abs(np.sum(out4**2, axis=1) - np.sum(V4**2, axis=1)))
    assert float(norm_err4) < 1e-12
