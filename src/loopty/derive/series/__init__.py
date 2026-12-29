"""Classical evaluation, continued-fraction, acceleration, and DLMF/NR transforms.

Distilled from **NIST DLMF (Ch. 2, 3, 19)** and **Numerical Recipes (Ch. 4, 5, 6, 12)**,
this module provides standalone functional derivation transforms that lower classical
special-function and series algorithms into ``Real``-polymorphic Loopty ``@kernel``s
with structured evidence metadata (``tier``, ``verified``, ``max_error_bound``,
``ledger_facts``) and zero ``REFUTED`` ISL obligations. isl checks the indexing. The
mathematics is taken from those books, and a fact says ``assumed`` where nothing here
checks it.

Exports both standalone functions and :data:`DERIVE_METHODS` for clean wiring into
``loopty.derive.Derivation``.

Heavy dependencies (``numpy``, ``loopy``, ``islpy``, ``lanky``, ``sympy``, ``scipy``)
remain strictly lazy so importing this module preserves Loopty's fast startup boundary.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .continued_fraction import (
    CFRecipe as CFRecipe,
)
from .continued_fraction import (
    _contract_cf_fns as _contract_cf_fns,
)
from .continued_fraction import (
    bessel_ratio_cf as bessel_ratio_cf,
)
from .continued_fraction import (
    continued_fraction as continued_fraction,
)
from .continued_fraction import (
    erfc_cf as erfc_cf,
)
from .continued_fraction import (
    exp1_cf as exp1_cf,
)
from .continued_fraction import (
    incomplete_beta_cf as incomplete_beta_cf,
)
from .continued_fraction import (
    incomplete_gamma_cf as incomplete_gamma_cf,
)
from .core import (
    _DEFAULT_TINY as _DEFAULT_TINY,
)
from .core import (
    _EULER_GAMMA as _EULER_GAMMA,
)
from .core import (
    _INV_SQRT_PI as _INV_SQRT_PI,
)
from .core import (
    SeriesDerivationResult as SeriesDerivationResult,
)
from .core import (
    SeriesRefusal as SeriesRefusal,
)
from .core import (
    SoundnessTierName as SoundnessTierName,
)
from .core import (
    _kernel_fact as _kernel_fact,
)
from .core import (
    _make_fact as _make_fact,
)
from .core import (
    _run_loopy_kernel as _run_loopy_kernel,
)
from .core import (
    _validate_positive_int as _validate_positive_int,
)
from .core import (
    _validate_tol as _validate_tol,
)
from .core import (
    _verify_kernel_isl as _verify_kernel_isl,
)
from .polynomial import (
    _chebyshev_to_monomial_exact as _chebyshev_to_monomial_exact,
)
from .polynomial import (
    _exact_shift_scale_monomials as _exact_shift_scale_monomials,
)
from .polynomial import (
    _monomial_to_chebyshev_exact as _monomial_to_chebyshev_exact,
)
from .polynomial import (
    accelerate as accelerate,
)
from .polynomial import (
    economize as economize,
)
from .polynomial import (
    horner_with_derivs as horner_with_derivs,
)
from .regimes import (
    IntervalGuard as IntervalGuard,
)
from .regimes import (
    RegimeSpec as RegimeSpec,
)
from .regimes import (
    _make_interval_guard_class as _make_interval_guard_class,
)
from .regimes import (
    _point_error as _point_error,
)
from .regimes import (
    _sample_interval as _sample_interval,
)
from .regimes import (
    derive_erfc_stitched as derive_erfc_stitched,
)
from .regimes import (
    derive_exp1_stitched as derive_exp1_stitched,
)
from .regimes import (
    stitch_regimes as stitch_regimes,
)
from .special import (
    _compute_de_nodes_weights as _compute_de_nodes_weights,
)
from .special import (
    _olver_find_truncation as _olver_find_truncation,
)
from .special import (
    agm_reduce as agm_reduce,
)
from .special import (
    bessel_j_olver as bessel_j_olver,
)
from .special import (
    carlson_rf as carlson_rf,
)
from .special import (
    de_quadrature as de_quadrature,
)
from .special import (
    olver_recurrence as olver_recurrence,
)
from .special import (
    real_fft_pack as real_fft_pack,
)
from .special import (
    spherical_bessel_i_olver as spherical_bessel_i_olver,
)
from .special import (
    two_real_fft as two_real_fft,
)

# {{{ Derivation extension registry (DERIVE_METHODS)


def _derive_method_wrapper(
    fn: Callable[..., SeriesDerivationResult],
) -> Callable[..., SeriesDerivationResult]:
    """Adapt a standalone series transform for ``loopty.derive.Derivation``."""

    def _method(
        self_or_first: Any, *args: Any, **kwargs: Any
    ) -> SeriesDerivationResult:
        # When called as ``derivation.method(...)``, ignore leading Derivation self if
        # the underlying standalone function does not take a Derivation.
        if type(self_or_first).__name__ == "Derivation" and type(
            self_or_first
        ).__module__.startswith("loopty.derive"):
            return fn(*args, **kwargs)
        return fn(self_or_first, *args, **kwargs)

    _method.__name__ = fn.__name__
    _method.__doc__ = fn.__doc__
    return _method


DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "continued_fraction": _derive_method_wrapper(continued_fraction),
    "economize": _derive_method_wrapper(economize),
    "horner_with_derivs": _derive_method_wrapper(horner_with_derivs),
    "accelerate": _derive_method_wrapper(accelerate),
    "stitch_regimes": _derive_method_wrapper(stitch_regimes),
    "olver_recurrence": _derive_method_wrapper(olver_recurrence),
    "agm_reduce": _derive_method_wrapper(agm_reduce),
    "carlson_rf": _derive_method_wrapper(carlson_rf),
    "real_fft_pack": _derive_method_wrapper(real_fft_pack),
    "two_real_fft": _derive_method_wrapper(two_real_fft),
    "de_quadrature": _derive_method_wrapper(de_quadrature),
}

# }}}

__all__ = [
    "CFRecipe",
    "DERIVE_METHODS",
    "IntervalGuard",
    "RegimeSpec",
    "SeriesDerivationResult",
    "SeriesRefusal",
    "accelerate",
    "agm_reduce",
    "bessel_j_olver",
    "bessel_ratio_cf",
    "carlson_rf",
    "continued_fraction",
    "de_quadrature",
    "derive_erfc_stitched",
    "derive_exp1_stitched",
    "economize",
    "erfc_cf",
    "exp1_cf",
    "horner_with_derivs",
    "incomplete_beta_cf",
    "incomplete_gamma_cf",
    "olver_recurrence",
    "real_fft_pack",
    "spherical_bessel_i_olver",
    "stitch_regimes",
    "two_real_fft",
]
