"""Composable, pipeable mathematical derivation rules for ``loopty.derive``.

Example::

    from loopty import derive
    from loopty.derive import rules

    recipe = (
        rules.stabilize()
        | rules.clenshaw("w_re", axis="m")
        | rules.compensated_sum("acc")
    )
    derived = derive(kernel) | recipe

Zero heavy dependencies are imported when importing ``loopty.derive.rules``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from loopty.derive._core import Derivation, derive

__all__ = [
    "Rule",
    "RulePipeline",
    "accelerate",
    "approximate",
    "butterfly",
    "cancellation_rescue",
    "christoffel_darboux",
    "clenshaw",
    "cody_waite",
    "compensated_dot",
    "compensated_sum",
    "double_double",
    "economize",
    "equilibrate",
    "erfcx",
    "estrin",
    "evaluate",
    "factor",
    "fold_symmetric",
    "gauss_3m",
    "halley",
    "horner",
    "integrate",
    "kahan_fma",
    "karatsuba",
    "log_semiring",
    "minimax",
    "newton",
    "online_softmax",
    "ozaki",
    "pade",
    "parallelize_math",
    "paterson_stockmeyer",
    "qr",
    "recurrence",
    "reduce_domain",
    "shewchuk",
    "solve_structured",
    "sparsify",
    "split_complex",
    "stabilize",
    "stitch",
    "to_recurrence",
    "welford",
    "winograd",
]


@dataclass(frozen=True)
class Rule:
    """First-class composable rewrite rule applied to a :class:`Derivation`.

    Rules compose left-to-right with ``|`` into an immutable
    :class:`RulePipeline`, and apply to a :class:`Derivation` (or raw
    ``@kernel``) via ``derive(k) | rule``.
    """

    name: str
    fn: Callable[[Derivation], Derivation]
    args_repr: str = ""

    def apply(self, derivation: Derivation | Any) -> Derivation:
        """Apply this rule to ``derivation`` and return a new :class:`Derivation`."""
        d = derivation if isinstance(derivation, Derivation) else derive(derivation)
        return self.fn(d)

    def __call__(self, derivation: Derivation | Any) -> Derivation:
        return self.apply(derivation)

    def __or__(self, other: Rule | RulePipeline) -> RulePipeline:
        if isinstance(other, RulePipeline):
            return RulePipeline((self, *other.rules))
        if isinstance(other, Rule):
            return RulePipeline((self, other))
        return NotImplemented

    def __ror__(self, other: Any) -> Derivation:
        if isinstance(other, Derivation):
            return self.apply(other)
        if hasattr(other, "term") or callable(getattr(other, "trace", None)):
            return self.apply(derive(other))
        return NotImplemented

    def __repr__(self) -> str:
        return f"{self.name}({self.args_repr})"


@dataclass(frozen=True)
class RulePipeline:
    """Ordered, immutable composition of :class:`Rule` objects (``r1 | r2``)."""

    rules: tuple[Rule, ...] = field(default_factory=tuple)

    def apply(self, derivation: Derivation | Any) -> Derivation:
        """Apply every rule left-to-right on ``derivation``."""
        cur = (
            derivation
            if isinstance(derivation, Derivation)
            else derive(derivation)
        )
        for rule in self.rules:
            cur = rule.apply(cur)
        return cur

    def __call__(self, derivation: Derivation | Any) -> Derivation:
        return self.apply(derivation)

    def __or__(self, other: Rule | RulePipeline) -> RulePipeline:
        if isinstance(other, RulePipeline):
            return RulePipeline((*self.rules, *other.rules))
        if isinstance(other, Rule):
            return RulePipeline((*self.rules, other))
        return NotImplemented

    def __ror__(self, other: Any) -> Derivation:
        if isinstance(other, Derivation):
            return self.apply(other)
        if hasattr(other, "term") or callable(getattr(other, "trace", None)):
            return self.apply(derive(other))
        return NotImplemented

    def __len__(self) -> int:
        return len(self.rules)

    def __repr__(self) -> str:
        return " | ".join(repr(r) for r in self.rules)


def _fmt_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    parts = [repr(a) for a in args]
    parts.extend(f"{k}={v!r}" for k, v in kwargs.items())
    return ", ".join(parts)


def _method_rule(method_name: str, *args: Any, **kwargs: Any) -> Rule:
    def _apply(d: Derivation) -> Derivation:
        return getattr(d, method_name)(*args, **kwargs)

    return Rule(name=method_name, fn=_apply, args_repr=_fmt_args(args, kwargs))


# ---------------------------------------------------------------------------
# The 9 Orthogonal Verbs (+ parallelize_math) as Pipeable Rules
# ---------------------------------------------------------------------------


def evaluate(
    target: Any = None,
    axis: Any = None,
    *,
    method: str = "horner",
    **kwargs: Any,
) -> Rule:
    return _method_rule("evaluate", target, axis, method=method, **kwargs)


def recurrence(
    target: Any = None,
    axis: Any = None,
    *,
    family: Any = None,
    solver: str = "auto",
    direction: str | None = None,
    verify: str = "cas",
    domain: Any = None,
    **kwargs: Any,
) -> Rule:
    return _method_rule(
        "recurrence",
        target,
        axis,
        family=family,
        solver=solver,
        direction=direction,
        verify=verify,
        domain=domain,
        **kwargs,
    )


def stabilize(
    target: Any = None,
    *,
    method: str = "auto",
    **kwargs: Any,
) -> Rule:
    return _method_rule("stabilize", target, method=method, **kwargs)


def approximate(
    target: Any = None,
    tol: float | None = None,
    *,
    method: str = "auto",
    **kwargs: Any,
) -> Rule:
    return _method_rule("approximate", target, tol, method=method, **kwargs)


def factor(
    target: Any = None,
    *,
    method: str = "symmetric",
    **kwargs: Any,
) -> Rule:
    return _method_rule("factor", target, method=method, **kwargs)


def accelerate(
    target: Any = None,
    *,
    method: str = "auto",
    **kwargs: Any,
) -> Rule:
    return _method_rule("accelerate", target, method=method, **kwargs)


def reduce_domain(
    target: Any = None,
    *,
    rule: str = "kummer",
    **kwargs: Any,
) -> Rule:
    return _method_rule("reduce_domain", target, rule=rule, **kwargs)


def solve_structured(
    target: Any = None,
    *,
    structure: str = "low_rank",
    **kwargs: Any,
) -> Rule:
    return _method_rule(
        "solve_structured", target, structure=structure, **kwargs
    )


def integrate(
    target: Any = None,
    *,
    method: str = "de_tanh_sinh",
    **kwargs: Any,
) -> Rule:
    return _method_rule("integrate", target, method=method, **kwargs)


def parallelize_math(
    target: Any = None,
    *,
    method: str = "counter_rng",
    **kwargs: Any,
) -> Rule:
    return _method_rule("parallelize_math", target, method=method, **kwargs)


# ---------------------------------------------------------------------------
# Iconic Direct Shortcuts & Named Rules
# ---------------------------------------------------------------------------


def horner(target: Any, axis: Any, *, verify: str = "cas") -> Rule:
    return _method_rule("horner", target, axis, verify=verify)


def estrin(target: Any, axis: Any, *, verify: str = "cas") -> Rule:
    return _method_rule("estrin", target, axis, verify=verify)


def paterson_stockmeyer(
    target: Any,
    axis: Any,
    *,
    block_size: int | None = None,
    verify: str = "cas",
) -> Rule:
    return _method_rule(
        "paterson_stockmeyer",
        target,
        axis,
        block_size=block_size,
        verify=verify,
    )


def clenshaw(
    target: Any,
    axis: Any,
    *,
    family: Any = None,
    verify: str = "cas",
) -> Rule:
    return _method_rule("clenshaw", target, axis, family=family, verify=verify)


def to_recurrence(
    target: Any,
    axis: Any,
    *,
    family: Any = None,
    direction: str = "auto",
    verify: str = "cas",
    domain: Any = None,
) -> Rule:
    return _method_rule(
        "to_recurrence",
        target,
        axis,
        family=family,
        direction=direction,
        verify=verify,
        domain=domain,
    )


def fold_symmetric(
    axis: Any,
    *,
    parity: str = "even_odd",
    matrix: Any = None,
    rtol: float | None = None,
    atol: float | None = None,
) -> Rule:
    return _method_rule(
        "fold_symmetric",
        axis,
        parity=parity,
        matrix=matrix,
        rtol=rtol,
        atol=atol,
    )


def split_complex() -> Rule:
    return _method_rule("split_complex")


def compensated_sum(
    target: Any = None,
    *,
    method: str = "neumaier",
    n_est: int = 1024,
) -> Rule:
    return _method_rule(
        "compensated_sum", target, method=method, n_est=n_est
    )


def compensated_dot(target: Any = None, *, n_est: int = 1024) -> Rule:
    return stabilize(target, method="dot2", n_est=n_est)


def cancellation_rescue(target: Any = None, *, rules: Any = "all") -> Rule:
    return stabilize(target, method="cancellation", rules=rules)


def kahan_fma(target: Any = None) -> Rule:
    return stabilize(target, method="kahan_fma")


def cody_waite(
    target: Any = None, *, period: str | float = "pi_over_2", parts: int = 3
) -> Rule:
    return stabilize(target, method="cody_waite", period=period, parts=parts)


def double_double(target: Any = None, **kwargs: Any) -> Rule:
    return stabilize(target, method="double_double", **kwargs)


def shewchuk(target: Any = "orient2d", **kwargs: Any) -> Rule:
    return stabilize(target, method="shewchuk", **kwargs)


def log_semiring(target: Any = None, **kwargs: Any) -> Rule:
    return stabilize(target, method="log_semiring", **kwargs)


def qr(target: Any = None, **kwargs: Any) -> Rule:
    return stabilize(target, method="qr", **kwargs)


def welford(target: Any = None, **kwargs: Any) -> Rule:
    return stabilize(target, method="welford", **kwargs)


def online_softmax(target: Any = None) -> Rule:
    return stabilize(target, method="online_softmax")


def erfcx(target: Any = None, **kwargs: Any) -> Rule:
    return stabilize(target, method="erfcx", **kwargs)


def equilibrate(target: Any = None, **kwargs: Any) -> Rule:
    return stabilize(target, method="equilibrate", **kwargs)


def minimax(target: Any = None, tol: float | None = None, **kwargs: Any) -> Rule:
    return approximate(target, tol, method="minimax", **kwargs)


def pade(target: Any = None, tol: float | None = None, **kwargs: Any) -> Rule:
    return approximate(target, tol, method="pade", **kwargs)


def economize(
    target: Any = None, tol: float | None = None, **kwargs: Any
) -> Rule:
    return approximate(target, tol, method="economize", **kwargs)


def newton(target: Any = None, tol: float | None = None, **kwargs: Any) -> Rule:
    return approximate(target, tol, method="newton", **kwargs)


def halley(target: Any = None, tol: float | None = None, **kwargs: Any) -> Rule:
    return approximate(target, tol, method="halley", **kwargs)


def stitch(target: Any = None, tol: float | None = None, **kwargs: Any) -> Rule:
    return approximate(target, tol, method="stitch", **kwargs)


def sparsify(target: Any = None, tol: float | None = None, **kwargs: Any) -> Rule:
    return approximate(target, tol, method="sparsify", **kwargs)


def gauss_3m(target: Any = None) -> Rule:
    return factor(target, method="gauss_3m")


def winograd(target: Any = None, **kwargs: Any) -> Rule:
    return factor(target, method="winograd", **kwargs)


def karatsuba(target: Any = None, **kwargs: Any) -> Rule:
    return factor(target, method="karatsuba", **kwargs)


def butterfly(target: Any = None, **kwargs: Any) -> Rule:
    return factor(target, method="butterfly", **kwargs)


def ozaki(target: Any = None, **kwargs: Any) -> Rule:
    return factor(target, method="ozaki", **kwargs)


def christoffel_darboux(target: Any = None, **kwargs: Any) -> Rule:
    return factor(target, method="christoffel_darboux", **kwargs)
