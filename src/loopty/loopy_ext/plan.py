"""Composable schedules for one fixed-size FP64 matrix product."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING

from .async_program import AsyncProgram
from .epilogue import Epilogue

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import loopy as lp

    from .execution import ExecutionPlan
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
                "permit contraction with allow_fma=True"
            )
        opts = asdict(self)
        native = opts.pop("native")
        unit = cpu.gemm(*problem.shape, native=native, **opts, **problem.layout)
        facts = check_cpu(*problem.shape, unit=unit, **opts, **problem.layout)
        return Kernel(problem, self, unit, facts, None)


@dataclass(frozen=True, kw_only=True)
class AsyncCopy:
    """Cooperative FP64 transfers. Depth and padding count elements."""

    stages: int = 2
    depth: int = 8
    padding: tuple[int, int] = (2, 8)
    bytes: int = 16
    swizzle: tuple[str, ...] = ()
    unroll: int = 1

    def program(
        self,
        problem: Gemm,
        *,
        group_rows: int = 1,
        tiles_m: int = 4,
        tiles_n: int = 4,
        warp_rows: int = 2,
    ) -> AsyncProgram:
        if type(self.bytes) is not int or self.bytes != 16:
            raise ValueError("asynchronous copies require 16 bytes per transfer")
        if type(self.depth) is not int or type(self.stages) is not int:
            raise ValueError("depth and stages must be integers")
        if (
            type(self.padding) is not tuple
            or len(self.padding) != 2
            or any(type(x) is not int or x < 0 or x % 2 for x in self.padding)
        ):
            raise ValueError("padding must be two nonnegative even element counts")
        if problem.transpose_a or problem.transpose_b:
            raise ValueError("asynchronous copies require non-transposed A and B")
        if type(warp_rows) is not int or warp_rows not in (1, 2, 4):
            raise ValueError("warp_rows must be 1, 2 or 4")
        return AsyncProgram(
            *problem.shape,
            self.depth,
            self.stages,
            self.depth + self.padding[0],
            8 * (4 // warp_rows) * tiles_n + self.padding[1],
            self.stages - 1,
            swizzle=self.swizzle,
            group_rows=group_rows,
            tiles_m=tiles_m,
            tiles_n=tiles_n,
            warp_rows=warp_rows,
            unroll=self.unroll,
            epilogue=problem.epilogue,
        )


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
    movement: AsyncCopy | None = None
    group_rows: int = 1
    split_before: str | None = None

    def split_epilogue(self, *, before: str) -> Mma:
        """Move this operation and its successors to one in-place launch."""
        return replace(self, split_before=before)

    def group_blocks(self, *, rows: int) -> Mma:
        """Visit this many block rows in one column before advancing."""
        return replace(self, group_rows=rows)

    @property
    def supports_async(self) -> bool:
        """Whether this warp and instruction geometry admits paired copies."""
        return (
            type(self.sm) is int
            and self.sm >= 90
            and self.instruction == "m16n8k8"
            and self.grid in ((1, 4), (2, 2), (4, 1))
            and type(self.tiles_m) is type(self.tiles_n) is int
            and self.tiles_m in (2, 4)
            and self.tiles_n in (2, 4)
        )

    def copy_async(
        self,
        *,
        bytes: int = 16,
        depth: int = 8,
        padding: tuple[int, int] = (2, 8),
        swizzle: tuple[str, ...] = (),
    ) -> Mma:
        """Configure transfers for staged panels, double buffered by default."""
        movement = replace(
            self.movement or AsyncCopy(),
            bytes=bytes,
            depth=depth,
            padding=padding,
            swizzle=swizzle,
        )
        return replace(self, movement=movement)

    def pipeline(self, *, stages: int, unroll: int | None = None) -> Mma:
        """Set live panel pairs and optionally the panel-loop unroll hint."""
        if self.movement is None:
            raise ValueError("call copy_async() before pipeline()")
        factor = self.movement.unroll if unroll is None else unroll
        return replace(
            self, movement=replace(self.movement, stages=stages, unroll=factor)
        )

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

    @property
    def block_shape(self) -> tuple[int, int]:
        """Output rows and columns covered by the complete block of warps."""
        from .fragments import instruction_shape

        m, n, _ = instruction_shape(self.instruction)
        rows, cols = self.grid
        return m * self.tiles_m * rows, n * self.tiles_n * cols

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
                "Tensor Core arithmetic with allow_mma=True"
            )
        if type(self.group_rows) is not int or self.group_rows < 1:
            raise ValueError("group_rows must be a positive integer")
        if self.group_rows != 1 and self.movement is None:
            raise ValueError("group_blocks currently requires copy_async()")
        prefix, suffix = problem.epilogue.partition(self.split_before)
        if self.movement is not None:
            from .async_checks import check

            if not isinstance(self.movement, AsyncCopy):
                raise ValueError("movement must be an AsyncCopy")
            if not self.supports_async:
                raise ValueError(
                    "asynchronous copies need SM90+, m16n8k8, four warps, "
                    "tiles_m and tiles_n each 2 or 4"
                )
            if self.stage_a is not True or self.stage_b is not True:
                raise ValueError('asynchronous copies require .stage("A", "B")')
            program = self.movement.program(
                replace(problem, epilogue=prefix),
                group_rows=self.group_rows,
                warp_rows=self.grid[0],
                tiles_m=self.tiles_m,
                tiles_n=self.tiles_n,
            )
            facts = check(program)
            launch = (
                problem.m // program.block_m * (problem.n // program.block_n),
                128,
            )
            if not suffix.identity:
                facts += ("epilogue order and parameters preserved across launches",)
            return Kernel(problem, self, program, facts, launch, suffix)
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
    """Dense row-major FP64 product with an optional output epilogue.

    Set allow_mma only when the application permits Tensor Core arithmetic.
    This permission is independent of the candidates proposed by search.
    """

    m: int
    n: int
    k: int
    transpose_a: bool = field(default=False, kw_only=True)
    transpose_b: bool = field(default=False, kw_only=True)
    exact: bool = field(default=False, kw_only=True)
    allow_fma: bool = field(default=False, kw_only=True)
    allow_mma: bool = field(default=False, kw_only=True)
    epilogue: Epilogue = field(default=Epilogue(), kw_only=True)

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.m, self.n, self.k)):
            raise ValueError("m, n and k must be positive integers")
        if type(self.transpose_a) is not bool or type(self.transpose_b) is not bool:
            raise ValueError("transpose_a and transpose_b must be boolean")
        if type(self.epilogue) is not Epilogue:
            raise ValueError("expected Epilogue(...)")
        if type(self.allow_fma) is not bool:
            raise ValueError("allow_fma must be a boolean")
        if type(self.allow_mma) is not bool:
            raise ValueError("allow_mma must be a boolean")
        if type(self.exact) is not bool:
            raise ValueError("exact must be a boolean")
        if self.exact and (self.allow_fma or self.allow_mma):
            raise ValueError("product requires exact accumulation")

    @property
    def shape(self) -> tuple[int, int, int]:
        """Logical M, N and K, independent of physical transposes."""
        return self.m, self.n, self.k

    @property
    def layout(self) -> dict[str, bool]:
        return dict(transpose_a=self.transpose_a, transpose_b=self.transpose_b)

    def placements(self, schedule: Mma) -> Iterator[Mma]:
        """Enumerate full fusion followed by every ordered two-kernel split."""
        if not isinstance(schedule, Mma) or schedule.movement is None:
            raise ValueError("placements require an asynchronous MMA schedule")
        yield replace(schedule, split_before=None)
        for name, _ in self.epilogue.steps:
            yield schedule.split_epilogue(before=name)

    def build(self, schedule: Simd | Mma) -> Kernel:
        """Lower one proposal and replay logical index checks before returning it."""
        if not isinstance(schedule, (Simd, Mma)):
            raise TypeError("expected Simd(...) or Mma(...)")
        if not self.epilogue.identity and (
            not isinstance(schedule, Mma) or schedule.movement is None
        ):
            raise ValueError(
                "a fused epilogue currently requires an async MMA schedule"
            )
        return schedule._lower(self)

    def tune(
        self,
        proposals: Iterable[Simd | Mma],
        a,
        b,
        *,
        reference,
        bias=None,
        budget=8,
        rounds=5,
        batch=1,
        rtol=0.0,
        atol=0.0,
        include_blas=False,
        execution="eager",
        resources=False,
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
            bias=bias,
            budget=budget,
            rounds=rounds,
            batch=batch,
            rtol=rtol,
            atol=atol,
            include_blas=include_blas,
            execution=execution,
            resources=resources,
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
    unit: lp.TranslationUnit | AsyncProgram = field(repr=False)
    checks: tuple[str, ...]
    launch: tuple[int, int] | None
    post: Epilogue = Epilogue()

    @property
    def shared_bytes(self) -> int:
        """Dynamic shared memory requested on each CUDA launch."""
        return self.unit.shared_bytes if isinstance(self.unit, AsyncProgram) else 0

    @property
    def entrypoint(self) -> str:
        if isinstance(self.unit, AsyncProgram):
            return "mma_gemm"
        return self.unit.default_entrypoint.name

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
            if isinstance(self.unit, AsyncProgram):
                p = self.unit
                lines.append(
                    f"Async A and B, 16-byte copies, K depth {p.depth}, "
                    f"{p.block_m} × {p.block_n} block tile, "
                    f"{p.stages} stages ({p.shared_bytes} dynamic shared bytes, "
                    f"pitches {p.pitch_a}/{p.pitch_b}, 2 barriers per panel)"
                )
                if p.unroll > 1:
                    lines.append(f"Panel loop unroll hint: {p.unroll}")
                if p.group_rows > 1:
                    lines.append(f"Visit up to {p.group_rows} block rows per column")
                if not p.epilogue.identity:
                    lines.append(f"Fused store: {p.epilogue}")
                if not self.post.identity:
                    lines.append(f"In-place second launch: {self.post}")
                if p.swizzle:
                    lines.append("XOR shared columns of " + " and ".join(p.swizzle))
            else:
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
        if not self.post.identity:
            raise ValueError("two launches required, use cuda_stages() or prepare()")
        return self._primary_source()

    def plan(self, *, left="A", right="B", output="C", bias=None) -> ExecutionPlan:
        """Start a checked CUDA plan with named inputs and a single writer."""
        from .execution import ExecutionPlan, GemmStep

        return ExecutionPlan((GemmStep(self, left, right, output, bias),))

    def cuda_stages(self):
        """Return ordered CUDA launches, including grid, block and argument names."""
        from .stages import stages

        return stages(self)

    def _primary_source(self):
        import loopy as lp

        if isinstance(self.unit, AsyncProgram):
            from .async_cuda import source

            return source(self.unit)
        return lp.generate_code_v2(self.unit).device_code()

    @property
    def compiler_flags(self) -> tuple[str, ...]:
        if isinstance(self.schedule, Mma):
            return (f"-arch=sm_{self.schedule.sm}",)
        from .cpu import compiler_flags

        return compiler_flags(
            contract=self.schedule.contract, native=self.schedule.native
        )

    def prepare(self, a, b, *, bias=None, out=None):
        """Bind contiguous arrays once. Each call reuses the same output buffer.

        CPU accepts NumPy arrays. CUDA accepts CuPy arrays on the active
        device and enqueues work on the current stream. Keep the arrays'
        storage and metadata unchanged while using the returned callable.
        """
        from .runtime import prepare

        return prepare(self, a, b, bias=bias, out=out)

    def run(self, a, b, *, bias=None, out=None):
        """Compute the product on the arrays' device without implicit transfers."""
        return self.prepare(a, b, bias=bias, out=out)()
