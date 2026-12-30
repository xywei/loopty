# SPDX-License-Identifier: MIT
"""``LIRTarget``: ``loopy`` target lowering polyhedral kernels directly to ``LIR``.

Subclasses :class:`loopy.CTarget` (which subclasses :class:`loopy.CFamilyTarget`
and :class:`loopy.TargetBase`) so ``loopy``'s C99 dtype registry, math
callables, type inference, preprocessing, linearization, and persistent
codegen cache work cleanly across both ``loopy 2025.2`` and ``loopy main``
with zero forks.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from loopy.target.c import CTarget

from loopty.backends.lir_target.ast_builder import LIRASTBuilder
from loopty.backends.lir_target.tags import (
    IntrinsicSpec,
    normalize_intrinsics,
)

__all__ = ["LIRTarget"]


class LIRTarget(CTarget):
    """``loopy.TargetBase`` implementation targeting :class:`~loopty.ir.lir.LIRKernel`.

    Parameters
    ----------
    intrinsics:
        Built-in intrinsic names (``"fma"``, ``"rsqrt"``, ``"avx512_dpbf16_ps"``,
        ``"cuda_mma_sync"``, ``"wasm_f64x2_fma"``, ...) and/or custom
        :class:`~loopty.backends.lir_target.tags.IntrinsicSpec` definitions to
        expose on the device AST builder.
    include_builtin_intrinsics:
        When ``True`` (default), automatically exposes Loopty's built-in
        mangled intrinsic catalog (``fma``, ``rsqrt``, ISA/GPU/WASM hooks).
    lir_callees:
        Tuple of :class:`~loopty.backends.lir_target.compose.LIRCalleeCallable`
        instances enabling outer ``loopy`` loops to call inner non-polyhedral
        :class:`~loopty.ir.lir.LIRKernel` helpers cleanly.
    extra_preamble_generators:
        Optional picklable ``loopy`` preamble generator callables.
    """

    hash_fields = (
        *CTarget.hash_fields,
        "schema_version",
        "intrinsics",
        "lir_callees",
        "extra_preamble_generators",
    )
    comparison_fields = (
        *CTarget.comparison_fields,
        "schema_version",
        "intrinsics",
        "lir_callees",
        "extra_preamble_generators",
    )

    schema_version: str = "lir-target-v7"

    def __init__(
        self,
        *,
        intrinsics: Iterable[IntrinsicSpec | str] | Mapping[str, IntrinsicSpec] = (),
        include_builtin_intrinsics: bool = True,
        lir_callees: Sequence[Any] = (),
        extra_preamble_generators: Sequence[Any] = (),
        fortran_abi: bool = False,
    ) -> None:
        super().__init__(fortran_abi=fortran_abi)
        self.schema_version = "lir-target-v7"
        self.intrinsics: tuple[IntrinsicSpec, ...] = normalize_intrinsics(
            intrinsics, include_builtins=include_builtin_intrinsics
        )
        self.lir_callees: tuple[Any, ...] = tuple(lir_callees)
        self.extra_preamble_generators: tuple[Any, ...] = tuple(
            extra_preamble_generators
        )

    def get_device_ast_builder(self) -> LIRASTBuilder:
        return LIRASTBuilder(self)

    def with_intrinsics(
        self,
        intrinsics: Iterable[IntrinsicSpec | str] | Mapping[str, IntrinsicSpec],
    ) -> LIRTarget:
        """Return a new :class:`LIRTarget` with additional intrinsics registered."""
        merged = (
            *self.intrinsics,
            *normalize_intrinsics(intrinsics, include_builtins=False),
        )
        return LIRTarget(
            intrinsics=merged,
            include_builtin_intrinsics=False,
            lir_callees=self.lir_callees,
            extra_preamble_generators=self.extra_preamble_generators,
            fortran_abi=self.fortran_abi,
        )

    def with_lir_callees(self, callees: Sequence[Any]) -> LIRTarget:
        """Return a new :class:`LIRTarget` with additional LIR callees registered."""
        by_name = {c.name: c for c in self.lir_callees}
        for c in callees:
            by_name[c.name] = c
        return LIRTarget(
            intrinsics=self.intrinsics,
            include_builtin_intrinsics=False,
            lir_callees=tuple(by_name[k] for k in sorted(by_name)),
            extra_preamble_generators=self.extra_preamble_generators,
            fortran_abi=self.fortran_abi,
        )
