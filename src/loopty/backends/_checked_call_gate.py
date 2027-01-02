# SPDX-License-Identifier: MIT
"""Unified pre-call soundness gate shared across all Loopty C execution wrappers.

Consolidates the call-time validation sequence previously duplicated across:
- :class:`~loopty.backends.loopy_c_cache.CachedLoopyCKernel`
- :class:`~loopty.backends.c_cache.CachedLIRCKernel`
- :class:`~loopty.backends.native_c.NativeCKernel` (and :class:`BoundNativeCKernel`)
- :class:`~loopty.backends.stage_bundle.StageBundle` stage handles
- :class:`~loopty.backends.aot.runtime.AOTKernelHandle`

Design invariants:
- **Zero strong references to user arrays**: :class:`CheckedCallGate` stores only
  immutable metadata (size-condition expressions, typed value-check specs,
  :class:`~loopty.backends._runtime_bounds.RuntimeBoundsChecker`, and optional
  C bounds-check function pointers).
- **Zero hot-path overhead when clean**: when no runtime bounds checker, C bounds
  checker, concrete-bounds requirement, or standalone value-check spec is active,
  :attr:`fast_dispatch_allowed` is ``True`` so wrappers keep the C ``FastPlan``
  hot path untouched.
- **Zero eager ``loopy``, ``islpy``, or ``loopty.schedule`` imports** at module
  load time (preserves zero-loopy AOT/LIR startup and import layering).
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CheckedCallGate",
    "ValueCheckSpec",
    "check_size_conditions_unified",
    "eval_size_bool_ast",
    "eval_size_int_ast",
]


@dataclass(frozen=True)
class ValueCheckSpec:
    """Immutable descriptor for call-time typed array value validation.

    Used by standalone wrappers (such as :class:`AOTKernelHandle`) that enforce
    ``Fin``, ``Nat``, or ``Distinct`` element invariants without an attached
    :class:`~loopty.backends.device_contract.CallContract`.
    """

    name: str
    kind: str  # "fin" | "nat" | "distinct"
    bound_expr: str | None = None


# ---------------------------------------------------------------------------
# Safe String-Expression Size-Condition Evaluator (zero-loopy / standalone AOT)
# ---------------------------------------------------------------------------


def eval_size_int_ast(node: ast.AST, sizes: Mapping[str, int]) -> int | None:
    """Safely evaluate an integer arithmetic expression AST against ``sizes``."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            return None
        return int(node.value)
    if isinstance(node, ast.Name):
        val = sizes.get(node.id)
        return int(val) if val is not None else None
    if isinstance(node, ast.UnaryOp):
        inner = eval_size_int_ast(node.operand, sizes)
        if inner is None:
            return None
        if isinstance(node.op, ast.USub):
            return -inner
        if isinstance(node.op, ast.UAdd):
            return inner
        return None
    if isinstance(node, ast.BinOp):
        lv = eval_size_int_ast(node.left, sizes)
        rv = eval_size_int_ast(node.right, sizes)
        if lv is None or rv is None:
            return None
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, (ast.FloorDiv, ast.Div)):
            return None if rv == 0 else lv // rv
        if isinstance(node.op, ast.Mod):
            return None if rv == 0 else lv % rv
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if (
            node.func.id in ("min", "max")
            and len(node.args) >= 2
            and not node.keywords
        ):
            vals = [eval_size_int_ast(a, sizes) for a in node.args]
            if any(v is None for v in vals):
                return None
            ints = [int(v) for v in vals if v is not None]
            return min(ints) if node.func.id == "min" else max(ints)
    return None


def eval_size_bool_ast(node: ast.AST, sizes: Mapping[str, int]) -> bool | None:
    """Safely evaluate a boolean size-condition AST against ``sizes``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = eval_size_bool_ast(node.operand, sizes)
        return None if inner is None else (not inner)
    if isinstance(node, ast.BoolOp):
        vals = [eval_size_bool_ast(v, sizes) for v in node.values]
        if any(v is None for v in vals):
            return None
        if isinstance(node.op, ast.And):
            return all(bool(v) for v in vals)
        if isinstance(node.op, ast.Or):
            return any(bool(v) for v in vals)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
        lb = eval_size_bool_ast(node.left, sizes)
        rb = eval_size_bool_ast(node.right, sizes)
        if lb is None or rb is None:
            return None
        return (lb and rb) if isinstance(node.op, ast.BitAnd) else (lb or rb)
    if isinstance(node, ast.Compare):
        left = eval_size_int_ast(node.left, sizes)
        if left is None:
            return None
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = eval_size_int_ast(comp, sizes)
            if right is None:
                return None
            if isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            elif isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            else:
                return None
            if not ok:
                return False
            left = right
        return True
    return None


def _check_string_size_conditions(
    kernel_name: str,
    conditions: Sequence[str],
    sizes: Mapping[str, int],
) -> None:
    """Validate string-form size conditions (used by standalone AOT manifests)."""
    for cond_text in conditions:
        try:
            tree = ast.parse(cond_text.strip(), mode="eval").body
        except SyntaxError as exc:
            raise ValueError(
                f"{kernel_name} needs {cond_text}, which could not be parsed for "
                f"call-time validation"
            ) from exc
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - {
            "min",
            "max",
        }
        missing = sorted(names - set(sizes))
        if missing:
            raise ValueError(
                f"{kernel_name} needs {cond_text}, and the arguments do not say "
                f"what {', '.join(missing)} is, so it cannot be checked"
            )
        verdict = eval_size_bool_ast(tree, sizes)
        if verdict is None:
            raise ValueError(
                f"{kernel_name} needs {cond_text}, which could not be evaluated "
                f"against sizes {dict(sorted(sizes.items()))}"
            )
        if not verdict:
            given = ", ".join(
                f"{nm} = {sizes[nm]}" for nm in sorted(names) if nm in sizes
            )
            raise ValueError(
                f"{kernel_name} needs {cond_text}, and this call has {given}"
            )


def check_size_conditions_unified(
    kernel_name: str,
    size_conditions: Sequence[Any],
    sizes: Mapping[str, int],
) -> None:
    """Check ``.assume(...)`` / ``require(...)`` size conditions (IR or string)."""
    if not size_conditions:
        return
    str_conds: list[str] = []
    ir_conds: list[Any] = []
    for cond in size_conditions:
        if isinstance(cond, str):
            str_conds.append(cond)
        else:
            ir_conds.append(cond)
    if ir_conds:
        from loopty.ir.size_conditions import check_size_conditions

        check_size_conditions(kernel_name, tuple(ir_conds), sizes)
    if str_conds:
        _check_string_size_conditions(kernel_name, str_conds, sizes)


# ---------------------------------------------------------------------------
# Single Unified CheckedCallGate
# ---------------------------------------------------------------------------


class CheckedCallGate:
    """Single pre-call soundness choke-point for all compiled C wrappers.

    Enforces, in one shared place before entering native C code:
    1. ``.assume(...)`` / ``require(...)`` ``size_conditions`` (both IR
       :class:`~loopty.ir.term.SizeCondition` and serialized AOT strings).
    2. Typed ``Fin`` / ``Nat`` / ``Distinct`` index-array value checks (for
       standalone wrappers without a :class:`CallContract`).
    3. For a loaded library, that a written array shares no storage with another
       one (the other wrappers check this with their argument contract).
    4. Undecided indirect/guarded/non-affine array subscript checks via
       :class:`~loopty.backends._runtime_bounds.RuntimeBoundsChecker` (fast
       vectorized ``min``/``max`` and isolated concrete-value fallback), plus
       optional compiled C ``*_loopty_bounds_check`` execution and fail-closed
       refusal when concrete bounds verification is required but unavailable.

    Retains **zero** strong references to any user array.
    """

    __slots__ = (
        "_bounds_checker",
        "_c_bounds_check_fn",
        "_kernel_name",
        "_requires_concrete_bounds_check",
        "_size_conditions",
        "_value_specs",
        "_written",
    )

    def __init__(
        self,
        kernel_name: str,
        *,
        size_conditions: Sequence[Any] = (),
        value_specs: Sequence[ValueCheckSpec] = (),
        bounds_checker: Any = None,
        c_bounds_check_fn: Any = None,
        requires_concrete_bounds_check: bool = False,
        written: Sequence[str] = (),
    ) -> None:
        self._kernel_name = str(kernel_name)
        self._size_conditions = tuple(size_conditions)
        self._value_specs = tuple(value_specs)
        self._bounds_checker = bounds_checker
        self._c_bounds_check_fn = c_bounds_check_fn
        self._requires_concrete_bounds_check = bool(requires_concrete_bounds_check)
        self._written = frozenset(written)

    @classmethod
    def for_compiled_kernel(
        cls,
        kernel_name: str,
        *,
        size_conditions: Sequence[Any] = (),
        bounds_checker: Any = None,
    ) -> CheckedCallGate:
        """Build a gate for ``CachedLoopyCKernel``, ``CachedLIRCKernel``,
        ``NativeCKernel``, or ``StageBundle`` stage handles."""
        return cls(
            kernel_name,
            size_conditions=size_conditions,
            bounds_checker=bounds_checker,
        )

    @classmethod
    def from_aot_evidence(
        cls,
        evidence: Any,
        *,
        bounds_checker: Any = None,
        c_bounds_check_fn: Any = None,
    ) -> CheckedCallGate:
        """Build a gate for an :class:`AOTKernelHandle` from manifest evidence."""
        from loopty.backends.aot.models import AOTKernelEvidence

        is_kernel = isinstance(evidence, AOTKernelEvidence)
        size_conditions: tuple[str, ...] = (
            tuple(evidence.size_conditions) if is_kernel else ()
        )
        requires_concrete = bool(
            is_kernel and evidence.requires_concrete_bounds_check
        )
        value_specs = tuple(
            ValueCheckSpec(
                name=p.name,
                kind=p.value_check_kind,
                bound_expr=p.value_bound_expr,
            )
            for p in evidence.params
            if p.is_buffer and p.value_check_kind in ("fin", "nat", "distinct")
        )
        resolved_bc = bounds_checker
        if resolved_bc is None and is_kernel and evidence.runtime_bounds_checks:
            from loopty.backends._runtime_bounds import (
                FastIndirectCheck,
                RuntimeBoundsChecker,
            )

            resolved_bc = RuntimeBoundsChecker(
                None,
                tuple(
                    FastIndirectCheck(
                        stmt_id=c.stmt_id,
                        target_array=c.target_array,
                        axis=c.axis,
                        index_array=c.index_array,
                        offset=c.offset,
                        scale=c.scale,
                    )
                    for c in evidence.runtime_bounds_checks
                ),
                term_name=evidence.name,
            )
        return cls(
            evidence.name,
            size_conditions=size_conditions,
            value_specs=value_specs,
            bounds_checker=resolved_bc,
            c_bounds_check_fn=c_bounds_check_fn,
            requires_concrete_bounds_check=requires_concrete,
            written=(
                [p.name for p in evidence.params if p.is_buffer and not p.readonly]
                if is_kernel
                else ()
            ),
        )

    @property
    def kernel_name(self) -> str:
        return self._kernel_name

    @property
    def size_conditions(self) -> tuple[Any, ...]:
        return self._size_conditions

    @property
    def value_specs(self) -> tuple[ValueCheckSpec, ...]:
        return self._value_specs

    @property
    def bounds_checker(self) -> Any:
        return self._bounds_checker

    @property
    def c_bounds_check_fn(self) -> Any:
        return self._c_bounds_check_fn

    @property
    def requires_concrete_bounds_check(self) -> bool:
        return self._requires_concrete_bounds_check

    @property
    def has_runtime_bounds_check(self) -> bool:
        """Whether per-call dynamic subscript bounds verification is active."""
        return (
            self._bounds_checker is not None
            or self._c_bounds_check_fn is not None
            or self._requires_concrete_bounds_check
        )

    @property
    def has_pre_call_checks(self) -> bool:
        """Whether any pre-call gate check is configured."""
        return bool(
            self._size_conditions
            or self._value_specs
            or self.has_runtime_bounds_check
        )

    @property
    def fast_dispatch_allowed(self) -> bool:
        """Whether the zero-overhead C ``FastPlan`` path may run directly."""
        return not self.has_runtime_bounds_check and not self._value_specs

    def fast_try_call_for(self, call_plan: Any) -> Any:
        """Return ``call_plan._fast_plan.try_call`` iff safe to bypass gate."""
        if (
            self.fast_dispatch_allowed
            and call_plan._fast_plan is not None
            and not call_plan._has_once_value_checks
        ):
            return call_plan._fast_plan.try_call
        return None

    def check_size_conditions(self, sizes: Mapping[str, int]) -> None:
        """Enforce all attached ``.assume(...)`` / ``require(...)`` conditions."""
        if self._size_conditions:
            check_size_conditions_unified(
                self._kernel_name, self._size_conditions, sizes
            )

    def check_disjoint(self, supplied: Mapping[str, Any]) -> None:
        """Refuse a written array that shares storage with another argument.

        Only a gate made by :meth:`from_aot_evidence` knows what is written. The
        other wrappers check this with their argument contract.
        """
        if not self._written:
            return
        import numpy as np

        arrays = [
            (name, value)
            for name, value in supplied.items()
            if isinstance(value, np.ndarray) and value.size
        ]
        for at, (first, left) in enumerate(arrays):
            for second, right in arrays[at + 1 :]:
                if self._written.isdisjoint((first, second)):
                    continue
                if np.shares_memory(left, right):
                    from loopty.ir.contract.storage import shared_storage_message

                    raise ValueError(shared_storage_message(first, second))

    def check_typed_values(
        self,
        supplied: Mapping[str, Any],
        sizes: Mapping[str, int],
    ) -> None:
        """Enforce typed ``Fin`` / ``Nat`` / ``Distinct`` index-array bounds."""
        if not self._value_specs:
            return
        import numpy as np

        from loopty.ir._lir_shapes import eval_shape_str_expr

        for spec in self._value_specs:
            arr = supplied.get(spec.name)
            if not isinstance(arr, np.ndarray) or arr.size == 0:
                continue
            mn = int(arr.min())
            mx = int(arr.max())
            if spec.kind == "nat":
                if mn < 0:
                    raise ValueError(
                        f"{self._kernel_name}(): argument {spec.name!r} has "
                        f"negative value {mn} for Nat element sort"
                    )
            elif spec.kind in ("fin", "distinct"):
                hi: int | None = None
                if spec.bound_expr is not None:
                    hi = eval_shape_str_expr(spec.bound_expr, sizes)
                    if hi is None:
                        raise ValueError(
                            f"{self._kernel_name}(): cannot resolve bound "
                            f"{spec.bound_expr!r} for index array {spec.name!r}"
                        )
                if mn < 0 or (hi is not None and mx >= hi):
                    bad = mn if mn < 0 else mx
                    raise IndexError(
                        f"{self._kernel_name}(): argument {spec.name!r} has "
                        f"index {bad} out of bounds for Fin({hi})"
                    )
                if spec.kind == "distinct":
                    flat = arr.reshape(-1)
                    if np.unique(flat).size != flat.size:
                        raise ValueError(
                            f"{self._kernel_name}(): argument {spec.name!r} has "
                            "duplicate entries for Distinct element sort"
                        )

    def check_runtime_bounds(
        self,
        supplied: Mapping[str, Any],
        sizes: Mapping[str, int],
    ) -> None:
        """Run fast + concrete undecided-subscript bounds validation."""
        if self._bounds_checker is not None:
            self._bounds_checker.check(supplied, sizes)
        elif (
            self._c_bounds_check_fn is None
            and self._requires_concrete_bounds_check
        ):
            from loopty.backends.aot.models import AOTVerificationError

            raise AOTVerificationError(
                f"{self._kernel_name}(): kernel has unwaived non-affine/guarded "
                "in-bounds facts that require concrete call-time verification "
                "and cannot be checked from a standalone shared library without "
                "its originating schedule"
            )

    def check_c_bounds(
        self,
        c_args: Sequence[Any],
        *,
        supplied: Mapping[str, Any] | None = None,
        sizes: Mapping[str, int] | None = None,
    ) -> None:
        """Invoke compiled companion ``*_loopty_bounds_check(...)`` if present."""
        if self._c_bounds_check_fn is None:
            return
        rc = int(self._c_bounds_check_fn(*c_args))
        if rc != 0:
            if rc == 2:
                raise MemoryError(
                    f"{self._kernel_name}(): temporary allocation failed during "
                    "runtime bounds verification"
                )
            if (
                self._bounds_checker is not None
                and supplied is not None
                and sizes is not None
            ):
                self._bounds_checker.check(supplied, sizes)
            raise IndexError(
                f"{self._kernel_name}(): index out of bounds during runtime "
                "bounds verification"
            )

    def validate_pre_call(
        self,
        supplied: Mapping[str, Any],
        sizes: Mapping[str, int],
        *,
        check_sizes: bool = True,
        check_values: bool = True,
        check_bounds: bool = True,
    ) -> None:
        """Execute the full unified pre-call soundness validation sequence."""
        if check_sizes and self._size_conditions:
            self.check_size_conditions(sizes)
        if check_values and self._value_specs:
            self.check_typed_values(supplied, sizes)
        if check_bounds and self.has_runtime_bounds_check:
            self.check_runtime_bounds(supplied, sizes)

    def wrap_bound_plan(
        self,
        bound_plan: Any,
        *,
        term_params: Mapping[str, Any],
        bound_supplied: Mapping[str, Any],
        sizes: Mapping[str, int],
    ) -> Any:
        """Wrap ``bound_plan`` with :class:`CheckedBoundCallPlan` iff needed."""
        if not self.has_runtime_bounds_check:
            return bound_plan
        from loopty.backends._runtime_bounds import CheckedBoundCallPlan

        return CheckedBoundCallPlan(
            bound_plan,
            self,
            term_params=term_params,
            bound_supplied=bound_supplied,
            sizes=sizes,
        )

    def __repr__(self) -> str:
        return (
            f"CheckedCallGate(kernel_name={self._kernel_name!r}, "
            f"size_conditions={len(self._size_conditions)}, "
            f"value_specs={len(self._value_specs)}, "
            f"bounds_checker={self._bounds_checker is not None}, "
            f"c_bounds_check={self._c_bounds_check_fn is not None})"
        )
