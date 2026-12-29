# SPDX-License-Identifier: MIT
"""Checked special-function and polynomial recurrence LIR builders.

Every builder emits typed :class:`~loopty.ir.lir.LIRKernel` AST nodes verified
by :func:`~loopty.ir.lir.verify_lir` (zero raw C strings, zero ``loopy``
imports, CPU/OpenMP/GPU/WASM portable):

- :func:`barycentric_lagrange_val_deriv`: cancellation-free barycentric
  Lagrange basis evaluation and differentiation-matrix derivative safe down to
  ``d = 0`` and ``1e-15`` node proximity.
- :func:`piecewise_chebyshev_eval`: binary-search panel lookup + Clenshaw
  Chebyshev series evaluation on arbitrary intervals ``[a, b]``.
- :func:`solid_harmonics`: trig-free 3D regular (``R_n^m``) and singular
  (``S_n^m``) Cartesian solid harmonics (orthonormal & Schmidt normalizations).
- :func:`miller_sph_bessel`: downward Miller spherical Bessel ``j_n(x)``,
  modified ``i_n(x)`` / ``k_n(x)``, and spherical Neumann ``y_n(x)``.
- :func:`hankel_01`: FP64-accurate 2D cylindrical Hankel ``H_0^(1), H_1^(1)``
  and Bessel ``J_0, J_1, Y_0, Y_1`` via Chebyshev + modulus-phase expansions.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.special.bessel import miller_sph_bessel as miller_sph_bessel
    from loopty.special.hankel import hankel_01 as hankel_01
    from loopty.special.harmonics import (
        solid_harmonic_count as solid_harmonic_count,
    )
    from loopty.special.harmonics import (
        solid_harmonic_index as solid_harmonic_index,
    )
    from loopty.special.harmonics import (
        solid_harmonics as solid_harmonics,
    )
    from loopty.special.harmonics import (
        solid_harmonics_regular as solid_harmonics_regular,
    )
    from loopty.special.harmonics import (
        solid_harmonics_singular as solid_harmonics_singular,
    )
    from loopty.special.polynomials import (
        barycentric_lagrange_val_deriv as barycentric_lagrange_val_deriv,
    )
    from loopty.special.polynomials import (
        barycentric_weights_and_diff_matrix as barycentric_weights_and_diff_matrix,
    )
    from loopty.special.polynomials import (
        piecewise_chebyshev_eval as piecewise_chebyshev_eval,
    )

_EXPORTS: dict[str, str] = {
    "barycentric_lagrange_val_deriv": "loopty.special.polynomials",
    "barycentric_weights_and_diff_matrix": "loopty.special.polynomials",
    "hankel_01": "loopty.special.hankel",
    "miller_sph_bessel": "loopty.special.bessel",
    "piecewise_chebyshev_eval": "loopty.special.polynomials",
    "solid_harmonic_count": "loopty.special.harmonics",
    "solid_harmonic_index": "loopty.special.harmonics",
    "solid_harmonics": "loopty.special.harmonics",
    "solid_harmonics_regular": "loopty.special.harmonics",
    "solid_harmonics_singular": "loopty.special.harmonics",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})
