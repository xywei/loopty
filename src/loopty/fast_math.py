"""Shared exactness-driven fast-math policy, preambles, flags, and ledger facts.

This module sits in core :mod:`loopty` with zero top-level imports of
``loopy``, ``islpy``, ``pyopencl``, or ``lanky`` so importing :mod:`loopty`
stays lazy.

Provides:
- :class:`MathPolicy`: immutable floating-point policy derived from a
  schedule's or kernel's exactness class (``"exact"``, ``"reassoc"``, or
  ``"approx"``).
- :func:`math_policy_for`: derive a :class:`MathPolicy` from a
  :class:`~loopty.schedule.Schedule`, :class:`~loopty.kernel.Kernel`,
  :class:`~loopty.term.Term`, or exactness name.
- :func:`c_compiler_flags`: target-appropriate C/Wasm compiler flags
  preserving ``INFINITY``/``NaN`` semantics for ``reduce_max`` and online
  softmax.
- :func:`fp_contract_pragma` / :func:`opencl_fp_pragma`: source-level
  floating-point contraction pragmas for C, Wasm, and OpenCL.
- :func:`freestanding_math_preamble`: branchless, vectorizable,
  ``INFINITY``-safe C/Wasm/OpenCL math helpers (``expf``, ``tanhf``,
  ``rsqrtf``, ``sigmoidf``, ``siluf``) emitted strictly on demand.
- :func:`fast_math_facts`: lanky ledger facts documenting the active math
  policy and ULP bounds transparently.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

__all__ = [
    "EXACTNESS_LEVELS",
    "OP_ULP_BOUNDS",
    "MathPolicy",
    "c_compiler_flags",
    "fast_math_facts",
    "fp_contract_pragma",
    "freestanding_math_preamble",
    "math_policy_for",
    "opencl_fp_pragma",
]

EXACTNESS_LEVELS: tuple[str, ...] = ("exact", "reassoc", "approx")

#: Documented per-operation float32 ULP upper bounds by exactness class.
OP_ULP_BOUNDS: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        "exact": MappingProxyType(
            {
                "fma": 0.0,
                "sqrtf": 0.5,
                "rsqrtf": 0.5,
                "expf": 0.5,
                "exp2f": 0.5,
                "tanhf": 0.5,
                "sigmoidf": 0.5,
                "siluf": 0.5,
            }
        ),
        "reassoc": MappingProxyType(
            {
                "fma": 0.5,
                "sqrtf": 0.5,
                "rsqrtf": 1.0,
                "expf": 1.0,
                "exp2f": 1.0,
                "tanhf": 1.0,
                "sigmoidf": 1.0,
                "siluf": 1.0,
            }
        ),
        "approx": MappingProxyType(
            {
                "fma": 0.5,
                "sqrtf": 0.5,
                "rsqrtf": 1.5,
                "expf": 4.0,
                "exp2f": 4.0,
                "tanhf": 4.0,
                "sigmoidf": 4.0,
                "siluf": 4.0,
            }
        ),
    }
)

_DEFAULT_MAX_ULP: Mapping[str, float] = MappingProxyType(
    {
        "exact": 0.5,
        "reassoc": 1.0,
        "approx": 4.0,
    }
)

_CANONICAL_OP: Mapping[str, str] = MappingProxyType(
    {
        "exp": "expf",
        "expf": "expf",
        "exp2": "exp2f",
        "exp2f": "exp2f",
        "tanh": "tanhf",
        "tanhf": "tanhf",
        "rsqrt": "rsqrtf",
        "rsqrtf": "rsqrtf",
        "sigmoid": "sigmoidf",
        "sigmoidf": "sigmoidf",
        "silu": "siluf",
        "siluf": "siluf",
    }
)

_OP_DEPS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "expf": (),
        "exp2f": ("expf",),
        "tanhf": ("expf",),
        "rsqrtf": (),
        "sigmoidf": ("expf",),
        "siluf": ("expf",),
    }
)

_GCC_NO_CONTRACTION_PRAGMA = (
    "#if defined(__GNUC__) && !defined(__clang__)\n"
    '#pragma GCC optimize ("fp-contract=off")\n'
    "#endif"
)


@dataclass(frozen=True)
class MathPolicy:
    """Exactness-driven floating-point lowering policy for a target backend."""

    exactness: str
    target: str = "c"
    allow_fma: bool = False
    fast_transcendentals: bool = False
    max_ulp_bound: float = 0.5
    op_ulp_bounds: Mapping[str, float] = field(
        default_factory=lambda: OP_ULP_BOUNDS["exact"]
    )

    def __post_init__(self) -> None:
        if self.exactness not in EXACTNESS_LEVELS:
            raise ValueError(
                f"exactness must be one of {EXACTNESS_LEVELS}, got {self.exactness!r}"
            )
        if not isinstance(self.op_ulp_bounds, MappingProxyType):
            object.__setattr__(
                self, "op_ulp_bounds", MappingProxyType(dict(self.op_ulp_bounds))
            )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "exactness": self.exactness,
            "target": self.target,
            "allow_fma": self.allow_fma,
            "fast_transcendentals": self.fast_transcendentals,
            "max_ulp_bound": self.max_ulp_bound,
            "op_ulp_bounds": dict(self.op_ulp_bounds),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            if key == "op_ulp_bounds":
                value = MappingProxyType(dict(value))
            object.__setattr__(self, key, value)

    def ulp_bound_for(self, op: str) -> float:
        """Return the documented ULP bound for ``op`` under this policy."""
        canonical = _CANONICAL_OP.get(op, op)
        if canonical in self.op_ulp_bounds:
            return float(self.op_ulp_bounds[canonical])
        return float(self.max_ulp_bound)


def _policy_from_exactness(exactness: str, target: str) -> MathPolicy:
    if exactness not in EXACTNESS_LEVELS:
        raise ValueError(
            f"exactness must be one of {EXACTNESS_LEVELS}, got {exactness!r}"
        )
    if exactness == "exact":
        return MathPolicy(
            exactness="exact",
            target=target,
            allow_fma=False,
            fast_transcendentals=False,
            max_ulp_bound=_DEFAULT_MAX_ULP["exact"],
            op_ulp_bounds=OP_ULP_BOUNDS["exact"],
        )
    if exactness == "reassoc":
        return MathPolicy(
            exactness="reassoc",
            target=target,
            allow_fma=True,
            fast_transcendentals=False,
            max_ulp_bound=_DEFAULT_MAX_ULP["reassoc"],
            op_ulp_bounds=OP_ULP_BOUNDS["reassoc"],
        )
    return MathPolicy(
        exactness="approx",
        target=target,
        allow_fma=True,
        fast_transcendentals=True,
        max_ulp_bound=_DEFAULT_MAX_ULP["approx"],
        op_ulp_bounds=OP_ULP_BOUNDS["approx"],
    )


def _written_array_names(term: Any) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for stmt in getattr(term, "stmts", ()):
        arr = getattr(getattr(stmt, "assignee", None), "array", None)
        if arr and arr not in seen_set:
            seen_set.add(arr)
            seen.append(arr)
    return seen


def _infer_term_exactness(term: Any, schedule: Any = None) -> str:
    """Return the strictest exactness class across all arrays written by ``term``."""
    from loopty.tolerance import output_class

    written = _written_array_names(term)
    if not written:
        return "exact"
    reassoc = (
        getattr(schedule, "reassociated", frozenset())
        if schedule is not None
        else frozenset()
    )
    rewritten = (
        getattr(schedule, "rewritten", frozenset())
        if schedule is not None
        else frozenset()
    )
    classes = [output_class(term, name, reassoc, rewritten) for name in written]
    known = [c for c in classes if c in EXACTNESS_LEVELS]
    if not known:
        return "exact"
    # Strictest output governs kernel-wide compiler flags and pragmas.
    return min(known, key=EXACTNESS_LEVELS.index)


def math_policy_for(
    source: Any,
    *,
    target: str | None = None,
    exactness: str | None = None,
) -> MathPolicy:
    """Derive a :class:`MathPolicy` from a Schedule, Kernel, Term, or exactness str.

    Parameters
    ----------
    source:
        A :class:`~loopty.schedule.Schedule`, :class:`~loopty.kernel.Kernel`,
        :class:`~loopty.term.Term`, :class:`MathPolicy`, or an exactness string
        (``"exact"``, ``"reassoc"``, or ``"approx"``).
    target:
        Optional backend target override (``"c"``, ``"c-source"``, ``"wasm"``,
        ``"opencl"``, ``"cuda"``). Defaults to ``source.target`` when available,
        otherwise ``"c"``.
    exactness:
        Optional exactness override. Tightening (e.g. ``"approx"`` -> ``"reassoc"``
        or ``"exact"``) is always permitted; weakening an ``"exact"`` kernel/schedule
        raises :class:`ValueError`.
    """
    if isinstance(source, MathPolicy):
        eff_target = target or source.target
        if exactness is None:
            if eff_target == source.target:
                return source
            return MathPolicy(
                exactness=source.exactness,
                target=eff_target,
                allow_fma=source.allow_fma,
                fast_transcendentals=source.fast_transcendentals,
                max_ulp_bound=source.max_ulp_bound,
                op_ulp_bounds=source.op_ulp_bounds,
            )
        if source.exactness == "exact" and exactness != "exact":
            raise ValueError(
                f"cannot weaken an 'exact' MathPolicy to {exactness!r}"
            )
        return _policy_from_exactness(exactness, eff_target)

    if isinstance(source, str):
        eff_exactness = exactness if exactness is not None else source
        return _policy_from_exactness(eff_exactness, target or "c")

    # Schedule, Kernel, or Term
    eff_target = target or getattr(source, "target", None) or "c"
    schedule = (
        source
        if hasattr(source, "reassociated") and hasattr(source, "term")
        else None
    )
    term = getattr(source, "term", source)
    if not hasattr(term, "stmts"):
        raise TypeError(
            "math_policy_for expects a Schedule, Kernel, Term, MathPolicy, or "
            f"exactness string, got {type(source).__name__}"
        )
    inferred = _infer_term_exactness(term, schedule)
    if exactness is not None:
        if exactness not in EXACTNESS_LEVELS:
            raise ValueError(
                f"exactness must be one of {EXACTNESS_LEVELS}, got {exactness!r}"
            )
        if inferred == "exact" and exactness != "exact":
            kname = getattr(term, "name", "")
            raise ValueError(
                f"cannot weaken an 'exact' kernel/schedule ({kname!r}) "
                f"to {exactness!r}"
            )
        eff_exactness = exactness
    else:
        eff_exactness = inferred

    return _policy_from_exactness(eff_exactness, eff_target)


def c_compiler_flags(policy: MathPolicy) -> tuple[str, ...]:
    """Return C/Wasm compiler math flags corresponding to ``policy``.

    - ``"exact"``: ``("-fno-fast-math", "-ffp-contract=off")``
    - ``"reassoc"``: ``("-ffp-contract=fast",)``
    - ``"approx"``: ``("-ffast-math", "-fno-finite-math-only")``
      (preserving ``INFINITY`` and ``NaN`` for ``reduce_max`` / online softmax)
    """
    if policy.exactness == "exact" or not policy.allow_fma:
        return ("-fno-fast-math", "-ffp-contract=off")
    if policy.exactness == "reassoc" or not policy.fast_transcendentals:
        return ("-ffp-contract=fast",)
    return ("-ffast-math", "-fno-finite-math-only")


def opencl_fp_pragma(policy: MathPolicy) -> str:
    """Return the OpenCL C ``FP_CONTRACT`` pragma for ``policy``."""
    return (
        "#pragma OPENCL FP_CONTRACT ON"
        if policy.allow_fma
        else "#pragma OPENCL FP_CONTRACT OFF"
    )


def fp_contract_pragma(policy: MathPolicy) -> str | None:
    """Return the target-appropriate source-level ``FP_CONTRACT`` pragma."""
    t = (policy.target or "c").lower()
    if t == "opencl":
        return opencl_fp_pragma(policy)
    if t in ("c", "c-source"):
        if policy.allow_fma:
            return "#pragma STDC FP_CONTRACT ON"
        return f"#pragma STDC FP_CONTRACT OFF\n{_GCC_NO_CONTRACTION_PRAGMA}"
    if t == "wasm":
        return (
            "#pragma STDC FP_CONTRACT ON"
            if policy.allow_fma
            else "#pragma STDC FP_CONTRACT OFF"
        )
    return None


def _resolve_used_ops(used_ops: Collection[str]) -> list[str]:
    """Canonicalize ``used_ops`` and return them in topological dependency order."""
    requested: list[str] = []
    for raw in used_ops:
        canon = _CANONICAL_OP.get(str(raw).strip().lower())
        if canon is not None and canon not in requested:
            requested.append(canon)

    ordered: list[str] = []
    visited: set[str] = set()

    def _visit(op: str) -> None:
        if op in visited:
            return
        visited.add(op)
        for dep in _OP_DEPS.get(op, ()):
            _visit(dep)
        ordered.append(op)

    for op in requested:
        _visit(op)
    return ordered


def _render_c_wasm_helper(op: str, prefix: str) -> str:
    p = prefix
    if op == "expf":
        return (
            f"static inline float {p}expf(float x) {{\n"
            "  float xc = x < -87.336545f ? -87.336545f :\n"
            "             (x > 88.722839f ? 88.722839f : x);\n"
            "  float kf = __builtin_rintf(xc * 1.4426950408889634f);\n"
            "  int32_t k = (int32_t)kf;\n"
            "  float r = (xc - kf * 0.693145751953125f)\n"
            "            - (float)k * 1.428606765330187045e-6f;\n"
            "  float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (\n"
            "      0.041666668f + r * (0.0083333338f + r * 0.0013888889f)))));\n"
            "  union { uint32_t u; float f; } pbits;\n"
            "  pbits.f = poly;\n"
            "  pbits.u += ((uint32_t)k) << 23;\n"
            "  float res = pbits.f;\n"
            "  res = x < -87.336545f ? 0.0f : res;\n"
            "  res = x > 88.722839f ? __builtin_inff() : res;\n"
            "  return res;\n"
            "}"
        )
    if op == "exp2f":
        return (
            f"static inline float {p}exp2f(float x) {{\n"
            f"  return {p}expf(x * 0.6931471805599453f);\n"
            "}"
        )
    if op == "tanhf":
        return (
            f"static inline float {p}tanhf(float x) {{\n"
            "  float ax = __builtin_fabsf(x);\n"
            "  float x2 = x * x;\n"
            "  float poly = x + x * x2 * (-0.33333334f + x2 * (0.13333334f + x2 * (\n"
            "      -0.053968254f + x2 * 0.021869488f)));\n"
            f"  float e = {p}expf(-2.0f * ax);\n"
            "  float t = (1.0f - e) / (1.0f + e);\n"
            "  float signed_t = x < 0.0f ? -t : t;\n"
            "  return ax <= 0.25f ? poly : signed_t;\n"
            "}"
        )
    if op == "rsqrtf":
        return (
            f"static inline float {p}rsqrtf(float x) {{\n"
            "  return 1.0f / __builtin_sqrtf(x);\n"
            "}"
        )
    if op == "sigmoidf":
        return (
            f"static inline float {p}sigmoidf(float x) {{\n"
            f"  return 1.0f / (1.0f + {p}expf(-x));\n"
            "}"
        )
    if op == "siluf":
        return (
            f"static inline float {p}siluf(float x) {{\n"
            f"  return x < -88.722839f ? 0.0f : x / (1.0f + {p}expf(-x));\n"
            "}"
        )
    raise ValueError(f"unsupported fast-math op: {op!r}")


def _render_opencl_helper(op: str, prefix: str) -> str:
    p = prefix
    if op == "expf":
        return (
            f"static inline float {p}expf(float x) {{\n"
            "  float xc = clamp(x, -87.336545f, 88.722839f);\n"
            "  float kf = rint(xc * 1.4426950408889634f);\n"
            "  int k = (int)kf;\n"
            "  float r = (xc - kf * 0.693145751953125f)\n"
            "            - (float)k * 1.428606765330187045e-6f;\n"
            "  float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (\n"
            "      0.041666668f + r * (0.0083333338f + r * 0.0013888889f)))));\n"
            "  float res = as_float(as_uint(poly) + (((uint)k) << 23));\n"
            "  res = x < -87.336545f ? 0.0f : res;\n"
            "  res = x > 88.722839f ? INFINITY : res;\n"
            "  return res;\n"
            "}"
        )
    if op == "exp2f":
        return (
            f"static inline float {p}exp2f(float x) {{\n"
            f"  return {p}expf(x * 0.6931471805599453f);\n"
            "}"
        )
    if op == "tanhf":
        return (
            f"static inline float {p}tanhf(float x) {{\n"
            "  float ax = fabs(x);\n"
            "  float x2 = x * x;\n"
            "  float poly = x + x * x2 * (-0.33333334f + x2 * (0.13333334f + x2 * (\n"
            "      -0.053968254f + x2 * 0.021869488f)));\n"
            f"  float e = {p}expf(-2.0f * ax);\n"
            "  float t = (1.0f - e) / (1.0f + e);\n"
            "  float signed_t = x < 0.0f ? -t : t;\n"
            "  return ax <= 0.25f ? poly : signed_t;\n"
            "}"
        )
    if op == "rsqrtf":
        return (
            f"static inline float {p}rsqrtf(float x) {{\n"
            "  return 1.0f / sqrt(x);\n"
            "}"
        )
    if op == "sigmoidf":
        return (
            f"static inline float {p}sigmoidf(float x) {{\n"
            f"  return 1.0f / (1.0f + {p}expf(-x));\n"
            "}"
        )
    if op == "siluf":
        return (
            f"static inline float {p}siluf(float x) {{\n"
            f"  return x < -88.722839f ? 0.0f : x / (1.0f + {p}expf(-x));\n"
            "}"
        )
    raise ValueError(f"unsupported fast-math op: {op!r}")


def freestanding_math_preamble(
    policy: MathPolicy,
    used_ops: Collection[str],
    *,
    name_prefix: str | None = None,
) -> str:
    """Emit freestanding, vectorizable math helpers for ``used_ops`` under ``policy``.

    Returns an empty string when ``policy.fast_transcendentals`` is ``False``
    (``"exact"`` and ``"reassoc"`` never emit approximate transcendentals) or
    when ``used_ops`` contains no supported fast-math ops.

    Only the operations actually referenced in ``used_ops`` (plus their direct
    dependencies) are emitted.
    """
    if not policy.fast_transcendentals or not used_ops:
        return ""
    ordered = _resolve_used_ops(used_ops)
    if not ordered:
        return ""

    target = (policy.target or "c").lower()
    if name_prefix is None:
        prefix = "" if target == "wasm" else "loopty_fast_"
    else:
        prefix = name_prefix

    render = _render_opencl_helper if target == "opencl" else _render_c_wasm_helper
    blocks = [render(op, prefix) for op in ordered]
    header = (
        f"/* loopty fast_math ({policy.exactness}, target={policy.target}, "
        f"max_ulp<={policy.max_ulp_bound:g}) */\n"
    )
    return header + "\n\n".join(blocks) + "\n"


def _detect_used_ops_from_source(source: Any) -> list[str]:
    """Inspect a Schedule/Kernel/Term for math calls matching fast-math ops."""
    term = getattr(source, "term", source)
    stmts = getattr(term, "stmts", None)
    if not stmts:
        return []
    found: list[str] = []
    stack: list[Any] = []
    for stmt in stmts:
        stack.append(getattr(stmt, "expr", None))
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        fn = getattr(cur, "function", None)
        if fn is not None:
            fname = getattr(fn, "name", None) or (fn if isinstance(fn, str) else None)
            if isinstance(fname, str):
                canon = _CANONICAL_OP.get(fname.lower())
                if canon is not None and canon not in found:
                    found.append(canon)
            params = getattr(cur, "parameters", ())
            stack.extend(params)
            continue
        if hasattr(cur, "children"):
            stack.extend(cur.children)
        elif hasattr(cur, "expr"):
            stack.append(cur.expr)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
        else:
            for attr in (
                "numerator",
                "denominator",
                "base",
                "exponent",
                "then",
                "else_",
            ):
                val = getattr(cur, attr, None)
                if val is not None:
                    stack.append(val)
    return found


def fast_math_facts(
    schedule: Any,
    policy: MathPolicy | None = None,
    *,
    used_ops: Collection[str] | None = None,
) -> tuple[Any, ...]:
    """Emit lanky ledger :class:`~lanky.ledger.Fact` entries for ``policy``.

    Transparently documents the exact floating-point policy, FMA allowance,
    compiler flags, overall ``max_ulp``, and per-op ULP bounds so relaxed math
    is never hidden silently.
    """
    from lanky.ledger import Fact, Status, fact_id

    eff_policy = policy if policy is not None else math_policy_for(schedule)
    term = getattr(schedule, "term", schedule)
    owner = getattr(term, "name", None) or getattr(schedule, "name", None) or "kernel"
    where = getattr(term, "where", "") or ""
    if not where:
        stmts = getattr(term, "stmts", ())
        if stmts:
            where = getattr(stmts[0], "where", "") or ""

    ops = (
        _resolve_used_ops(used_ops)
        if used_ops is not None
        else _detect_used_ops_from_source(schedule)
    )
    flags = list(c_compiler_flags(eff_policy))
    pragma = fp_contract_pragma(eff_policy)

    facts: list[Any] = [
        Fact(
            id=fact_id(
                "exactness",
                owner,
                detail=f"fast_math:{eff_policy.target}:{eff_policy.exactness}",
            ),
            kind="exactness",
            statement=(
                f"{owner} math policy on {eff_policy.target}: "
                f"exactness={eff_policy.exactness!r}, "
                f"allow_fma={eff_policy.allow_fma}, "
                f"fast_transcendentals={eff_policy.fast_transcendentals}, "
                f"max_ulp={eff_policy.max_ulp_bound:g}"
            ),
            term=None,
            status=Status.DECIDED,
            decided_by="fast_math_policy",
            provenance={
                "exactness": eff_policy.exactness,
                "target": eff_policy.target,
                "allow_fma": eff_policy.allow_fma,
                "fast_transcendentals": eff_policy.fast_transcendentals,
                "max_ulp": eff_policy.max_ulp_bound,
                "op_ulp_bounds": dict(eff_policy.op_ulp_bounds),
                "compiler_flags": flags,
                "fp_contract_pragma": pragma,
                "used_ops": ops,
            },
            where=where,
            owner=owner,
        )
    ]

    if eff_policy.fast_transcendentals:
        for op in ops:
            op_ulp = eff_policy.ulp_bound_for(op)
            facts.append(
                Fact(
                    id=fact_id(
                        "exactness",
                        owner,
                        detail=f"fast_math:{eff_policy.target}:{op}",
                    ),
                    kind="exactness",
                    statement=(
                        f"{owner} lowers {op} via approx fast-math helper on "
                        f"{eff_policy.target} (max_ulp<={op_ulp:g})"
                    ),
                    term=None,
                    status=Status.DECIDED,
                    decided_by="fast_math_policy",
                    provenance={
                        "exactness": eff_policy.exactness,
                        "target": eff_policy.target,
                        "op": op,
                        "max_ulp": op_ulp,
                    },
                    where=where,
                    owner=owner,
                )
            )

    return tuple(facts)
