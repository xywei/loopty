"""Matrix symmetry guards, parity constants, and runtime symmetry wrappers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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


def _symmetrise(
    given: Mapping[str, Any], guards: Sequence[SymmetryGuard]
) -> None:
    """Give each guarded matrix among the drawn arguments the symmetry it needs."""
    import numpy as np

    for guard in guards:
        if guard.matrix_name not in given:
            continue
        held = given[guard.matrix_name].numpy()
        a = held if (guard.m_k_ax, guard.m_j_ax) == (0, 1) else held.T
        if guard.parity in ("even_odd", "centrosymmetric"):
            a[...] = (a + a[::-1, ::-1]) / 2
        elif guard.parity in ("anti_even_odd", "antisymmetric"):
            a[...] = (a - a[::-1, ::-1]) / 2
        elif guard.parity == "even":
            a[...] = (a + a[:, ::-1]) / 2
        elif guard.parity == "odd":
            a[...] = (a - a[:, ::-1]) / 2
        else:
            signs = ((-1.0) ** np.arange(a.shape[0]))[:, None]
            a[...] = (a + signs * a[:, ::-1]) / 2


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
