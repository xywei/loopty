"""Composable schedules for one fixed-size FP64 matrix product."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import loopy as lp
    import numpy as np


@dataclass(frozen=True, kw_only=True)
class Simd:
    """Independent rows of CPU vectors, optionally sharing a packed B panel."""

    rows: int = 4
    width: int = 4
    pack: bool = False


@dataclass(frozen=True, kw_only=True)
class Mma:
    """FP64 m8n8k4 on the given NVIDIA architecture."""

    sm: int
    warps: int = 1


@dataclass(frozen=True)
class Gemm:
    """C[m,n] = A[m,k] @ B[k,n] in dense row-major FP64.

    Set allow_mma only when the application permits Tensor Core arithmetic.
    This permission is independent of the candidates proposed by search.
    """

    m: int
    n: int
    k: int
    transpose_a: bool = field(default=False, kw_only=True)
    transpose_b: bool = field(default=False, kw_only=True)
    allow_mma: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.m, self.n, self.k)):
            raise ValueError("m, n and k must be positive integers")
        if type(self.transpose_a) is not bool or type(self.transpose_b) is not bool:
            raise ValueError("transpose_a and transpose_b must be boolean")
        if type(self.allow_mma) is not bool:
            raise ValueError("allow_mma must be a boolean")

    def build(self, schedule: Simd | Mma) -> Kernel:
        """Lower one proposal and replay logical index checks before returning it."""
        from . import coverage

        shape = self.m, self.n, self.k
        layout = dict(transpose_a=self.transpose_a, transpose_b=self.transpose_b)
        if isinstance(schedule, Simd):
            from . import cpu

            opts = dict(
                rows=schedule.rows, width=schedule.width, pack=schedule.pack, **layout
            )
            unit = cpu.gemm(*shape, **opts)
            facts = coverage.check_cpu(*shape, **opts, unit=unit)
            return Kernel(self, schedule, unit, facts, None)
        if isinstance(schedule, Mma):
            from . import cuda

            if type(schedule.sm) is not int or schedule.sm < 80:
                raise ValueError("FP64 MMA needs sm >= 80")
            if not self.allow_mma:
                raise ValueError(
                    "MMA changes rounding. Use Simd or explicitly permit "
                    "Tensor Core arithmetic with Gemm(..., allow_mma=True)"
                )
            unit = cuda.gemm(*shape, warps=schedule.warps, **layout)
            facts = coverage.check_cuda(
                *shape, warps=schedule.warps, unit=unit, **layout
            )
            launch = cuda.launch(self.m, self.n, warps=schedule.warps)
            return Kernel(self, schedule, unit, facts, launch)
        raise TypeError("expected Simd(...) or Mma(...)")

    def explore(self, proposals: Iterable[Simd | Mma]) -> Iterator[Kernel | Refusal]:
        """Yield each candidate or an actionable refusal in proposal order."""
        for schedule in proposals:
            try:
                candidate = self.build(schedule)
            except ValueError as exc:
                yield Refusal(schedule, str(exc))
            else:
                yield candidate


@dataclass(frozen=True)
class Refusal:
    schedule: Simd | Mma
    reason: str


@dataclass(frozen=True)
class Kernel:
    """A checked index layout. Opaque arithmetic still needs numerical testing."""

    problem: Gemm
    schedule: Simd | Mma
    unit: lp.TranslationUnit = field(repr=False)
    checks: tuple[str, ...]
    launch: tuple[int, int] | None

    def source(self) -> str:
        """Export C or CUDA. See compiler_flags for the matching FP contract."""
        import loopy as lp

        return lp.generate_code_v2(self.unit).device_code()

    @property
    def compiler_flags(self) -> tuple[str, ...]:
        if isinstance(self.schedule, Mma):
            return (f"-arch=sm_{self.schedule.sm}",)
        return ("-fno-fast-math", "-ffp-contract=off")

    def run(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Execute the CPU kernel, refusing silent layout or dtype conversions."""
        import numpy as np

        if self.launch is not None:
            raise ValueError(
                "CUDA requires an external launch using source() and launch"
            )
        m, n, k = self.problem.m, self.problem.n, self.problem.k
        left = (k, m) if self.problem.transpose_a else (m, k)
        right = (n, k) if self.problem.transpose_b else (k, n)
        for name, x, shape in (("A", a, left), ("B", b, right)):
            if not (
                isinstance(x, np.ndarray)
                and x.shape == shape
                and x.dtype == np.float64
                and x.flags.c_contiguous
                and x.flags.aligned
            ):
                raise ValueError(f"{name} must be aligned C-contiguous float64 {shape}")
        if np.shares_memory(a, b):
            raise ValueError("A and B must use disjoint buffers")
        _, (result,) = self.unit.executor()(A=a, B=b)
        return result
