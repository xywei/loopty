"""High-impact cross-domain mathematical & numerical tricks.

Curated gems spanning ML/statistics, signal/algebra, computational geometry,
graphics/CAD, robotics/linear algebra, spatial hashing/FMM, and finance:

- **ML & Statistics**:
  - :func:`online_softmax`: single-pass max-shifted running monoid softmax
    (Milakov-Gimelshein / FlashAttention), overflow-free for arbitrary logits.
  - :func:`welford_variance` & :func:`chan_parallel_merge`: single-pass
    cancellation-free variance + Chan-Golub-LeVeque parallel block combiner.
- **Algebra & Signal**:
  - :func:`gauss_3m`: 3-multiplication complex product with explicit Higham
    stability comparison vs 4M.
  - :func:`winograd_conv1d`: Winograd ``F(2, 3)`` minimal-multiplication 1D
    convolution (4 muls per 2 outputs, exact over R, handles even & odd lengths).
  - :func:`karatsuba_poly`: recursive minimal-multiplication polynomial product
    with exact rational verification.
  - :func:`factor_butterfly`: radix-2 Walsh-Hadamard Kronecker butterfly
    factoring (``O(N log N)`` adds/subs, zero multiplies).
- **Geometry, Graphics, Robotics & Finance**:
  - :func:`kahan_vector_angle`: stable ``2 * atan2(|| ||v||u - ||u||v ||, ...)``
    accurate to machine epsilon at ``theta = 1e-8`` and ``pi - 1e-8``.
  - :func:`kahan_heron_area`: sorted-side cancellation-free triangle area for
    extreme needle triangles.
  - :func:`stable_givens`: overflow/underflow-safe Givens rotation ``(c, s, r)``.
  - :func:`morton_encode` & :func:`morton_decode`: branchless magic-bit-mask
    2D/3D Z-order curve interleaving/de-interleaving.
  - :func:`decasteljau`: numerically stable De Casteljau / Bernstein-Bezier
    polynomial evaluation.
  - :func:`erfcx_tail_safe`: tail-stabilized scaled complementary error function
    ``erfcx(x) = exp(x^2) * erfc(x)`` accurate up to ``x = 1e200`` without NaN.
"""

from __future__ import annotations

from collections.abc import Callable

from loopty.derive.accuracy import (
    DerivationError,
    DerivedKernel,
    DerivedResult,
    TransformEvidence,
)
from loopty.derive.accuracy import (
    _all_term_names as _all_term_names,
)
from loopty.derive.accuracy import (
    _domain_iname_extent as _domain_iname_extent,
)
from loopty.derive.accuracy import (
    _dtype_info as _dtype_info,
)
from loopty.derive.accuracy import (
    _find_reduction_in_expr as _find_reduction_in_expr,
)
from loopty.derive.accuracy import (
    _fresh_name as _fresh_name,
)
from loopty.derive.accuracy import (
    _is_call as _is_call,
)
from loopty.derive.accuracy import (
    _is_const_number as _is_const_number,
)
from loopty.derive.accuracy import (
    _make_abs as _make_abs,
)
from loopty.derive.accuracy import (
    _make_add as _make_add,
)
from loopty.derive.accuracy import (
    _make_call as _make_call,
)
from loopty.derive.accuracy import (
    _make_mul as _make_mul,
)
from loopty.derive.accuracy import (
    _make_sub as _make_sub,
)
from loopty.derive.accuracy import (
    _make_sub_expr as _make_sub_expr,
)
from loopty.derive.accuracy import (
    _make_where as _make_where,
)
from loopty.derive.accuracy import (
    _matches_target as _matches_target,
)
from loopty.derive.accuracy import (
    _outer_temp_spec as _outer_temp_spec,
)
from loopty.derive.accuracy import (
    _rebuild_term as _rebuild_term,
)
from loopty.derive.accuracy import (
    _resolve_target_name as _resolve_target_name,
)
from loopty.derive.accuracy import (
    _resolve_term as _resolve_term,
)
from loopty.derive.accuracy import (
    _split_signed_sum_terms as _split_signed_sum_terms,
)
from loopty.derive.accuracy import (
    _typed_const as _typed_const,
)
from loopty.derive.accuracy import (
    _verify_and_wrap as _verify_and_wrap,
)
from loopty.derive.accuracy import (
    _walk_bottom_up as _walk_bottom_up,
)
from loopty.derive.approx import (
    _build_poly_expr_horner as _build_poly_expr_horner,
)
from loopty.derive.approx import (
    _fit_rational_sk as _fit_rational_sk,
)
from loopty.derive.approx import (
    _scalar_erfcx as _scalar_erfcx,
)

from .algebraic import (
    _karatsuba_exprs as _karatsuba_exprs,
)
from .algebraic import (
    _verify_karatsuba_exact as _verify_karatsuba_exact,
)
from .algebraic import (
    _verify_winograd_f23_exact as _verify_winograd_f23_exact,
)
from .algebraic import (
    factor_butterfly,
    gauss_3m,
    karatsuba_poly,
    winograd_conv1d,
)
from .geometry import (
    kahan_heron_area,
    kahan_vector_angle,
    stable_givens,
)
from .spatial_curves import (
    _INV_SQRT_PI as _INV_SQRT_PI,
)
from .spatial_curves import (
    _compact1by1_expr as _compact1by1_expr,
)
from .spatial_curves import (
    _compact1by2_expr as _compact1by2_expr,
)
from .spatial_curves import (
    _part1by1_expr as _part1by1_expr,
)
from .spatial_curves import (
    _part1by2_expr as _part1by2_expr,
)
from .spatial_curves import (
    decasteljau,
    erfcx_tail_safe,
    morton_decode,
    morton_encode,
)
from .statistics import (
    chan_parallel_merge,
    online_softmax,
    welford_variance,
)

__all__ = [
    "DERIVE_METHODS",
    "DerivationError",
    "DerivedKernel",
    "DerivedResult",
    "TransformEvidence",
    "chan_parallel_merge",
    "decasteljau",
    "erfcx_tail_safe",
    "factor_butterfly",
    "gauss_3m",
    "kahan_heron_area",
    "kahan_vector_angle",
    "karatsuba_poly",
    "morton_decode",
    "morton_encode",
    "online_softmax",
    "stable_givens",
    "welford_variance",
    "winograd_conv1d",
]

# ---------------------------------------------------------------------------
# Registry for zero-conflict Derivation wiring
# ---------------------------------------------------------------------------

DERIVE_METHODS: dict[str, Callable[..., DerivedResult]] = {
    "online_softmax": online_softmax,
    "welford_variance": welford_variance,
    "chan_parallel_merge": chan_parallel_merge,
    "gauss_3m": gauss_3m,
    "winograd_conv1d": winograd_conv1d,
    "karatsuba_poly": karatsuba_poly,
    "factor_butterfly": factor_butterfly,
    "kahan_vector_angle": kahan_vector_angle,
    "kahan_heron_area": kahan_heron_area,
    "stable_givens": stable_givens,
    "morton_encode": morton_encode,
    "morton_decode": morton_decode,
    "decasteljau": decasteljau,
    "erfcx_tail_safe": erfcx_tail_safe,
}
