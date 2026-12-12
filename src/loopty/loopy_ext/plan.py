"""Composable schedules for one fixed-size FP64 matrix product."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import loopy as lp

    from .evolution import Evolution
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

    def packed(self, *, block_k: int | None = None) -> Simd:
        """Return a copy that packs B, optionally bounding its reduction panel."""
        return replace(self, pack=True, block_k=block_k)

    def _lower(self, problem: Gemm) -> Kernel:
        from . import cpu
        from .coverage import check_cpu

        if self.contract and not problem.allow_fma:
            raise ValueError(
                "FMA may change rounding. Use Simd(contract=False) or "
                "permit contraction with Gemm(..., allow_fma=True)"
            )
        opts = asdict(self)
        native = opts.pop("native")
        unit = cpu.gemm(*problem.shape, native=native, **opts, **problem.layout)
        facts = check_cpu(*problem.shape, unit=unit, **opts, **problem.layout)
        return Kernel(problem, self, unit, facts, None)


@dataclass(frozen=True, kw_only=True)
class Mma:
    """FP64 warp instructions, register tiles and shared operand panels."""

    sm: int
    warps: int | tuple[int, int] = 1
    stage_a: bool = False
    stage_b: bool = False
    tiles_m: int = 1
    tiles_n: int = 1
    instruction: str = "m8n8k4"

    @property
    def grid(self) -> tuple[int, int]:
        """Warp rows and columns per block. A count is a single warp row."""
        grid = (1, self.warps) if type(self.warps) is int else self.warps
        if (
            not isinstance(grid, tuple)
            or len(grid) != 2
            or any(type(v) is not int or v < 1 for v in grid)
            or grid[0] * grid[1] > 32
        ):
            raise ValueError("warps must be a count or (rows, cols) with 1 to 32 warps")
        return grid

    def stage(self, *operands: str) -> Mma:
        """Add shared-memory staging for A, B or both to this schedule."""
        if not operands or any(x not in ("A", "B") for x in operands):
            raise ValueError('stage expects "A", "B" or both')
        return replace(
            self,
            stage_a=self.stage_a or "A" in operands,
            stage_b=self.stage_b or "B" in operands,
        )

    def _lower(self, problem: Gemm) -> Kernel:
        from . import fragments
        from .fragment_checks import check_fragments

        if type(self.sm) is not int or self.sm < 80:
            raise ValueError("FP64 MMA needs sm >= 80")
        if self.instruction == "m16n8k8" and self.sm < 90:
            raise ValueError("FP64 m16n8k8 requires sm >= 90")
        if not problem.allow_mma:
            raise ValueError(
                "MMA changes rounding. Use Simd or explicitly permit "
                "Tensor Core arithmetic with Gemm(..., allow_mma=True)"
            )
        rows, cols = self.grid
        tile = dict(
            warps=rows * cols,
            warp_rows=rows,
            tiles_m=self.tiles_m,
            tiles_n=self.tiles_n,
            instruction=self.instruction,
        )
        opts = dict(
            **tile, stage_a=self.stage_a, stage_b=self.stage_b, **problem.layout
        )
        launch = fragments.launch(problem.m, problem.n, **tile)
        unit = fragments.gemm(*problem.shape, **opts)
        facts = check_fragments(*problem.shape, unit=unit, **opts)
        return Kernel(problem, self, unit, facts, launch)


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

    @property
    def shape(self) -> tuple[int, int, int]:
        """Logical M, N and K, independent of physical transposes."""
        return self.m, self.n, self.k

    @property
    def layout(self) -> dict[str, bool]:
        return dict(transpose_a=self.transpose_a, transpose_b=self.transpose_b)

    def build(self, schedule: Simd | Mma) -> Kernel:
        """Lower one proposal and replay logical index checks before returning it."""
        if not isinstance(schedule, (Simd, Mma)):
            raise TypeError("expected Simd(...) or Mma(...)")
        return schedule._lower(self)

    def tune(
        self,
        proposals: Iterable[Simd | Mma] | Evolution,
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

    def explain(self) -> str:
        """Summarize data movement and checked properties before compilation."""
        s = self.schedule
        m, n, k = self.problem.shape
        lines = [f"FP64 ({m}, {k}) @ ({k}, {n})"]
        if isinstance(s, Simd):
            cols = s.width * s.vectors
            lines.append(f"{s.rows} × {cols} output tile, {s.rows * s.vectors} vectors")
            if s.pack:
                depth = min(s.block_k or k, k)
                lines.append(
                    f"Pack B in {depth} × {cols} panels ({8 * depth * cols} bytes)"
                )
                lines.append(f"{(k + depth - 1) // depth} sequential K blocks")
            else:
                lines.append("Read both inputs directly")
        else:
            from .fragments import instruction_shape

            mi, ni, ki = instruction_shape(s.instruction)
            rows, cols = s.grid
            lines.append(
                f"{rows} × {cols} warps, "
                f"{mi * s.tiles_m} × {ni * s.tiles_n} output per warp ({s.instruction})"
            )
            size = (
                8
                * ki
                * (
                    mi * rows * s.tiles_m * s.stage_a
                    + ni * cols * s.tiles_n * s.stage_b
                )
            )
            panels = " and ".join(
                x for x, on in (("A", s.stage_a), ("B", s.stage_b)) if on
            )
            lines.append(
                f"Stage {panels} ({size} shared bytes, 2 barriers per K step)"
                if panels
                else "Read both inputs directly"
            )
        lines.extend(f"Checked {fact}" for fact in self.checks)
        return "\n".join(lines)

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
