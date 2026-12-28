"""Identify individual dense matrix products in a Loopty term."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .epilogue import Epilogue
from .plan import Gemm, Mma, Simd

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Any

    from loopty.ir.term import Term
    from loopty.schedule import Schedule

    from .execution import ExecutionPlan
    from .tuning import Selection


@dataclass(frozen=True)
class Product:
    """One whole statement with its input and result names."""

    output: str
    left: str
    right: str
    problem: Gemm
    exact: bool = False
    bias: str | None = None

    def _problem(self, allow_fma, allow_mma):
        if self.exact and (allow_fma or allow_mma):
            raise ValueError(f"{self.output} requires exact accumulation")
        return replace(
            self.problem,
            exact=self.exact or self.problem.exact,
            allow_fma=allow_fma,
            allow_mma=allow_mma,
        )

    def _inputs(self, buffers):
        if self.output in buffers and buffers[self.output] is None:
            raise ValueError(f"expected an output array for {self.output}")
        for name in (self.left, self.right, self.bias):
            if name is None:
                continue
            if name not in buffers:
                raise ValueError(f"{self.output} needs input buffer {name}")
        return buffers[self.left], buffers[self.right]

    def prepare(
        self,
        buffers: Mapping[str, Any],
        schedule: Simd | Mma,
        *,
        allow_fma: bool = False,
        allow_mma: bool = False,
    ) -> Callable[[], Any]:
        """Bind inputs by name. A missing output is allocated once."""
        call, _ = self._bind(buffers, schedule, allow_fma, allow_mma)
        return call

    def _bind(self, buffers, schedule, allow_fma, allow_mma):
        from .runtime import _bind

        a, b = self._inputs(buffers)
        try:
            kernel = self._problem(allow_fma, allow_mma).build(schedule)
            return _bind(
                kernel,
                a,
                b,
                out=buffers.get(self.output),
                bias=None if self.bias is None else buffers[self.bias],
            )
        except ValueError as exc:
            raise ValueError(
                f"{self.output} (A={self.left}, B={self.right}): {exc}"
            ) from exc

    def tune(
        self,
        buffers: Mapping[str, Any],
        proposals: Iterable[Simd | Mma],
        *,
        reference: Any,
        allow_fma: bool = False,
        allow_mma: bool = False,
        **options,
    ) -> Selection:
        """Tune this pass with its own reference and separate scratch output."""
        if self.exact and options.get("include_blas"):
            raise ValueError(f"{self.output} requires exact accumulation")
        problem = self._problem(allow_fma, allow_mma)
        if "bias" in options:
            raise ValueError("bind the bias by name in buffers")
        inputs = self._inputs(buffers)
        if self.bias is not None:
            options["bias"] = buffers[self.bias]
        return problem.tune(proposals, *inputs, reference=reference, **options)


@dataclass(frozen=True)
class GemmChain(Sequence[Product]):
    """Products in term order with one writer per result."""

    products: tuple[Product, ...]

    def __post_init__(self):
        pending = {p.output for p in self}
        if not self or len(pending) != len(self):
            raise ValueError("need at least one product and one writer per output")
        for p in self:
            if pending.intersection((p.left, p.right, p.bias)):
                raise ValueError(f"{p.output} reads a result before it is written")
            pending.remove(p.output)

    def __getitem__(self, index):
        return self.products[index]

    def __len__(self):
        return len(self.products)

    def _schedules(self, schedules):
        if not isinstance(schedules, Mapping):
            schedules = {p.output: schedules for p in self}
        if set(schedules) != {p.output for p in self}:
            raise ValueError("provide one schedule for each output")
        gpu = isinstance(schedules[self[0].output], Mma)
        if not all(isinstance(s, Mma if gpu else Simd) for s in schedules.values()):
            raise ValueError("all passes must use the same backend")
        return schedules, gpu

    def plan(
        self, schedules: Mma | Mapping[str, Mma], *, allow_mma: bool = False
    ) -> ExecutionPlan:
        """Build a named CUDA plan from matched products in term order."""
        from .execution import ExecutionPlan, GemmStep

        schedules, gpu = self._schedules(schedules)
        if not gpu:
            raise ValueError("a CUDA plan requires Mma schedules")
        return ExecutionPlan(
            tuple(
                GemmStep(
                    p._problem(False, allow_mma).build(schedules[p.output]),
                    p.left,
                    p.right,
                    p.output,
                    p.bias,
                )
                for p in self
            )
        )

    def prepare(
        self,
        buffers: Mapping[str, Any],
        schedules: Simd | Mma | Mapping[str, Simd | Mma],
        *,
        allow_fma: bool = False,
        allow_mma: bool = False,
    ) -> Callable[[], Mapping[str, Any]]:
        """Bind one schedule or one per output and return a reusable call.

        Missing outputs, including intermediates, are allocated once.
        Calling runs all passes in order and returns a read-only mapping of
        their output buffers. Keep arrays and their storage unchanged.
        """
        from .execution import _prepare_sequence

        schedules, gpu = self._schedules(schedules)

        def bind(p, bound):
            return p._bind(bound, schedules[p.output], allow_fma, allow_mma)

        return _prepare_sequence(self, buffers, bind, gpu=gpu)


def match_gemms(term: Term, **sizes: int) -> tuple[Product, ...]:
    """Identify dense Real products in statement order, including retained passes.

    Match only whole rectangular, unguarded sums with named extents. This
    describes individual statements. The caller owns graph ordering, layout
    conversions, rewrite permissions and checking the assembled result.
    """
    import math

    import islpy as isl
    from lanky.prelude import Real
    from lanky.terms import Add, Comparison, Var, structurally_equal
    from lanky.terms import Product as Multiply

    from loopty.ir.expr import SUBSCRIPT_TYPES
    from loopty.ir.term import Reduction
    from loopty.ir.trace import Chosen

    if set(sizes) != set(term.sizes) or any(
        type(v) is not int or v <= 0 for v in sizes.values()
    ):
        raise ValueError(f"provide positive integer sizes for {term.sizes}")

    def box(domain, axes, shape):
        if tuple(domain.get_var_names(isl.dim_type.set)) != axes:
            return False
        for i, name in enumerate(domain.get_var_names(isl.dim_type.param)):
            if name not in sizes:
                return False
            domain = domain.fix_val(isl.dim_type.param, i, sizes[name])
        bounds = " and ".join(f"0<=x{i}<{n}" for i, n in enumerate(shape))
        coords = ",".join(f"x{i}" for i in range(len(shape)))
        return domain.project_out_all_params().is_equal(
            isl.Set(f"{{[{coords}]:{bounds}}}")
        )

    def shape_of(name, rank=2):
        typ = term.array_types[name]
        if (
            typ.dtype != Real
            or typ.domain is not None
            or any(typ.ragged)
            or len(typ.axes) != rank
            or any(type(x) is not Var or x.name not in sizes for x in typ.axes)
        ):
            kind = "matrix" if rank == 2 else "vector"
            raise ValueError(f"{name} needs a dense Real {kind} with named extents")
        return tuple(sizes[x.name] for x in typ.axes)

    def product(stmt, total, *, relu=False):
        output = stmt.assignee.array
        bias = None
        if type(total) is Add and len(total.children) == 2:
            total, read = total.children
            if (
                len(stmt.inames) != 2
                or not isinstance(read, SUBSCRIPT_TYPES)
                or type(read.aggregate) is not Var
                or not structurally_equal(read.index_tuple, (Var(stmt.inames[1]),))
                or shape_of(read.aggregate.name, 1) != shape_of(output)[1:]
            ):
                raise ValueError(
                    f"{output} needs a column bias indexed by the second axis"
                )
            bias = read.aggregate.name
        if (
            stmt.kind != "assign"
            or stmt.guard is not None
            or stmt.unnarrowed
            or len(stmt.inames) != 2
            or not structurally_equal(
                stmt.assignee.indices, tuple(map(Var, stmt.inames))
            )
            or not isinstance(total, Reduction)
            or total.op != "sum"
            or len(total.inames) != 1
            or total.loop_domain is not None
            or total.unnarrowed
            or type(total.body) is not Multiply
            or len(total.body.children) != 2
        ):
            raise ValueError(
                f"{output} needs an unguarded single-axis sum of two reads"
            )
        i, j = stmt.inames
        (s,) = total.inames
        m, n = shape_of(output)
        reads = {}
        for read in total.body.children:
            if (
                not isinstance(read, SUBSCRIPT_TYPES)
                or type(read.aggregate) is not Var
                or read.aggregate.name == output
                or len(read.index_tuple) != 2
                or any(type(x) is not Var for x in read.index_tuple)
            ):
                raise ValueError(f"{output} needs direct matrix reads")
            name = read.aggregate.name
            axes = tuple(x.name for x in read.index_tuple)
            reads[frozenset(axes)] = (name, axes, shape_of(name))

        def operand(pair):
            if frozenset(pair) not in reads:
                raise ValueError(f"{output} needs an operand over {pair}")
            name, axes, shape = reads[frozenset(pair)]
            return name, axes != pair, shape if axes == pair else shape[::-1]

        left, ta, (a, k) = operand((i, s))
        right, tb, (b, c) = operand((s, j))
        if (
            (a, b, c) != (m, k, n)
            or not box(stmt.domain, stmt.inames, (m, n))
            or not box(total.domain, (i, j, s), (m, n, k))
        ):
            raise ValueError(f"{output} requires a full rectangular product")
        return Product(
            output,
            left,
            right,
            Gemm(
                m,
                n,
                k,
                transpose_a=ta,
                transpose_b=tb,
                exact=total.exactness == "exact",
                epilogue=Epilogue(bias=bias is not None, relu=relu),
            ),
            exact=total.exactness == "exact",
            bias=bias,
        )

    def positive_zero(x):
        return type(x) is float and x == 0 and math.copysign(1, x) > 0

    def match(stmt):
        expr = stmt.expr
        if not isinstance(expr, Chosen):
            return product(stmt, expr)
        cond = expr.condition
        if (
            type(cond) is Comparison
            and cond.operator == "<"
            and positive_zero(cond.right)
            and positive_zero(expr.then)
        ):
            # Tracing may clone the reductions. Check both full domains and
            # compare their normalized operands, precision and bias bindings.
            result = product(stmt, expr.else_, relu=True)
            if result == product(stmt, cond.left, relu=True):
                return result
        raise ValueError(f"{stmt.assignee.array} needs ReLU of the same product")

    return tuple(match(stmt) for stmt in term.stmts)


def specialize(
    schedule: Schedule,
    *,
    allow_fma: bool = False,
    allow_mma: bool = False,
    minimum_rewrite: str = "tested",
    **sizes: int,
) -> Gemm:
    """Infer a single dense product and its output operations for SIMD or MMA.

    Supply concrete extents and only the arithmetic permissions the
    application allows. Use gemms() for named bindings or multiple passes.
    """
    chain = gemms(schedule, minimum_rewrite=minimum_rewrite, **sizes)
    if len(chain) != 1:
        raise ValueError("use gemms() for multiple products")
    return chain[0]._problem(allow_fma, allow_mma)


def gemms(
    schedule: Schedule, *, minimum_rewrite: str = "tested", **sizes: int
) -> GemmChain:
    """Specialize dense FP64 products in term order before scheduling loops.

    Sizes override the hints on this schedule. As in search, rewrites must
    pass the proof gate. Give a rewritten schedule an example including
    output arrays for the comparison. The returned chain can be unpacked
    into individual products or bound as a whole with its prepare method.
    """
    import islpy as isl

    if minimum_rewrite not in ("tested", "decided", "proved", "certified"):
        raise ValueError("invalid minimum_rewrite evidence level")
    if len(schedule.history) != len(schedule.rewrites) or schedule.assumptions:
        raise ValueError("call gemms() after rewriting and before other steps")
    term = schedule.term
    if term.calls or term.evaluations or term.requirements or term.tables:
        raise ValueError("gemms() requires standalone matrix assignments")
    products = match_gemms(term, **(schedule.sizes | sizes))
    # Coordinate zero is the statement number. Executing whole products
    # in source order must preserve every dependence between instances.
    deps = schedule._deps_total
    if (
        deps is not None
        and not deps.order_ge(isl.dim_type.in_, 0, isl.dim_type.out, 0).is_empty()
    ):
        raise ValueError("GEMM pass order would violate a dependence")
    if schedule.rewrites:
        from loopty.verify.proof_gate import proof_gate

        reason, _, _ = proof_gate(schedule, (), minimum=minimum_rewrite)
        if reason:
            raise ValueError(
                f"cannot specialize rewrite: {reason}. For comparisons give "
                ".example(...) all input and output arrays"
            )
    return GemmChain(products)
