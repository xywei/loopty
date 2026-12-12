"""Composable schedules for one fixed-size FP64 matrix product."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import loopy as lp

    from .tuning import Selection


@dataclass(frozen=True, kw_only=True)
class Simd:
    """Independent rows of CPU vectors, optionally sharing a packed B panel."""

    rows: int = 4
    width: int = 4
    vectors: int = 1
    pack: bool = False
    block_k: int | None = None
    contract: bool = False
    native: bool = False


@dataclass(frozen=True, kw_only=True)
class Mma:
    """FP64 m8n8k4 on the given NVIDIA architecture."""

    sm: int
    warps: int = 1
    stage_a: bool = False
    tiles_m: int = 1
    tiles_n: int = 1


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
    allow_fma: bool = field(default=False, kw_only=True)
    allow_mma: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.m, self.n, self.k)):
            raise ValueError("m, n and k must be positive integers")
        if type(self.transpose_a) is not bool or type(self.transpose_b) is not bool:
            raise ValueError("transpose_a and transpose_b must be boolean")
        if type(self.allow_fma) is not bool:
            raise ValueError("allow_fma must be a boolean")
        if type(self.allow_mma) is not bool:
            raise ValueError("allow_mma must be a boolean")

    def build(self, schedule: Simd | Mma) -> Kernel:
        """Lower one proposal and replay logical index checks before returning it."""
        from . import coverage

        shape = self.m, self.n, self.k
        layout = dict(transpose_a=self.transpose_a, transpose_b=self.transpose_b)
        if isinstance(schedule, Simd):
            from . import cpu

            if schedule.contract and not self.allow_fma:
                raise ValueError(
                    "FMA may change rounding. Use Simd(contract=False) or "
                    "permit contraction with Gemm(..., allow_fma=True)"
                )
            opts = dict(
                block_k=schedule.block_k,
                contract=schedule.contract,
                rows=schedule.rows,
                width=schedule.width,
                vectors=schedule.vectors,
                pack=schedule.pack,
                **layout,
            )
            unit = cpu.gemm(*shape, native=schedule.native, **opts)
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
            if type(schedule.stage_a) is not bool:
                raise ValueError("stage_a must be boolean")
            tiles = schedule.tiles_m, schedule.tiles_n
            if any(type(t) is not int or t not in (1, 2, 4) for t in tiles):
                raise ValueError("tiles_m and tiles_n must be 1, 2 or 4")
            if tiles != (1, 1):
                from . import fragments
                from .fragment_checks import check_fragments

                if schedule.stage_a:
                    raise ValueError("multiple fragments require stage_a=False")
                tile_opts = dict(
                    warps=schedule.warps, tiles_m=tiles[0], tiles_n=tiles[1]
                )
                unit = fragments.gemm(*shape, **tile_opts, **layout)
                facts = check_fragments(*shape, unit=unit, **tile_opts, **layout)
                launch = fragments.launch(self.m, self.n, **tile_opts)
                return Kernel(self, schedule, unit, facts, launch)
            gpu_opts = dict(warps=schedule.warps, stage_a=schedule.stage_a, **layout)
            unit = cuda.gemm(*shape, **gpu_opts)
            facts = coverage.check_cuda(*shape, unit=unit, **gpu_opts)
            launch = cuda.launch(self.m, self.n, warps=schedule.warps)
            return Kernel(self, schedule, unit, facts, launch)
        raise TypeError("expected Simd(...) or Mma(...)")

    def tune(
        self,
        proposals: Iterable[Simd | Mma],
        a,
        b,
        *,
        reference,
        budget=8,
        rounds=5,
        batch=1,
        rtol=0.0,
        atol=0.0,
        include_blas=False,
        seed=0,
    ) -> Selection:
        """Check and time a bounded stream of proposals on one example.

        Supply a finite reference on the same backend as A and B.
        Defaults require elementwise equality. include_blas=True explicitly
        permits the backend's matmul arithmetic as an additional candidate.
        Results and timings apply to these buffers and this device only.
        """
        from .tuning import tune

        return tune(
            self,
            proposals,
            a,
            b,
            reference=reference,
            budget=budget,
            rounds=rounds,
            batch=batch,
            rtol=rtol,
            atol=atol,
            include_blas=include_blas,
            seed=seed,
        )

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
    schedule: Simd | Mma | str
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
        from .cpu import compiler_flags

        return compiler_flags(
            contract=self.schedule.contract, native=self.schedule.native
        )

    def prepare(self, a, b, *, out=None):
        """Bind contiguous arrays once. Each call reuses the same output buffer.

        CPU accepts NumPy arrays. CUDA accepts CuPy arrays on the active
        device and enqueues work on the current stream. Keep the arrays'
        storage and metadata unchanged while using the returned callable.
        """
        from .runtime import prepare

        return prepare(self, a, b, out=out)

    def run(self, a, b, *, out=None):
        """Compute the product on the arrays' device without implicit transfers."""
        return self.prepare(a, b, out=out)()
