"""Ordered CUDA products with named, single-writer buffers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from .plan import Kernel, Mma

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Any

    from .stages import CudaStage


@dataclass(frozen=True)
class GemmStep:
    """A checked product with its argument names in the enclosing plan."""

    kernel: Kernel
    left: str
    right: str
    output: str
    bias: str | None = None

    def __post_init__(self):
        k = self.kernel
        if not isinstance(k, Kernel) or not isinstance(k.schedule, Mma):
            raise ValueError("a CUDA step needs a kernel built with Mma")
        if k.problem.epilogue.bias != (self.bias is not None):
            raise ValueError("bias name must match the epilogue")
        names = tuple(self._arguments.values())
        if any(type(n) is not str or not n.strip() for n in names):
            raise ValueError("expected nonempty buffer names")
        if len(set(names)) != len(names):
            raise ValueError("product operands and output need distinct names")
        # Re-lower the recipe rather than trusting launch metadata, source
        # or an asserted check list on a user-constructed Kernel.
        checked = k.problem.build(k.schedule)
        if k != checked:
            raise ValueError(f"{self.output} disagrees with the checked kernel")
        object.__setattr__(self, "kernel", checked)

    @property
    def _arguments(self):
        names = {"A": self.left, "B": self.right, "C": self.output}
        if self.bias is not None:
            names["bias"] = self.bias
        return names

    def _inputs(self):
        p = self.kernel.problem
        m, n, k = p.shape
        yield self.left, (k, m) if p.transpose_a else (m, k)
        yield self.right, (n, k) if p.transpose_b else (k, n)
        if self.bias is not None:
            yield self.bias, (n,)

    def _bind(self, bound):
        from .runtime import _bind

        try:
            return _bind(
                self.kernel,
                bound[self.left],
                bound[self.right],
                bias=None if self.bias is None else bound[self.bias],
                out=bound.get(self.output),
            )
        except ValueError as exc:
            raise ValueError(f"{self.output}: {exc}") from exc


@dataclass(frozen=True)
class ExecutionPlan:
    """A sequence of named products with one writer per logical result.

    Products may read previous results and reuse external inputs. Each
    product owns its epilogue, including any in-place suffix. All launches
    use the current stream, so each suffix completes before the next read.
    """

    steps: tuple[GemmStep, ...]

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))
        if not self.steps or any(type(s) is not GemmStep for s in self.steps):
            raise ValueError("an execution plan needs one or more GemmStep objects")
        pending = set(self.outputs)
        if len(pending) != len(self.steps):
            raise ValueError("need one writer per output")
        shapes = {}
        for step in self.steps:
            for name, shape in step._inputs():
                if name in pending:
                    raise ValueError(f"{step.output} reads {name} before it is written")
                if shapes.setdefault(name, shape) != shape:
                    raise ValueError(
                        f"{step.output} needs {name} shaped {shape}, got {shapes[name]}"
                    )
            pending.remove(step.output)
            shapes[step.output] = step.kernel.problem.shape[:2]
        object.__setattr__(self, "_shapes", MappingProxyType(shapes))

    @property
    def shapes(self) -> Mapping[str, tuple[int, ...]]:
        """Physical FP64 buffer shapes including external inputs and outputs."""
        return self._shapes

    @property
    def inputs(self) -> tuple[str, ...]:
        """Required external input names in order of first use."""
        written = set(self.outputs)
        return tuple(name for name in self.shapes if name not in written)

    @property
    def outputs(self) -> tuple[str, ...]:
        """All results, including intermediates, in producer order."""
        return tuple(s.output for s in self.steps)

    def then(
        self,
        kernel: Kernel,
        *,
        left: str,
        right: str,
        output: str,
        bias: str | None = None,
    ) -> ExecutionPlan:
        """Append another product and check the resulting dataflow."""
        return ExecutionPlan((*self.steps, GemmStep(kernel, left, right, output, bias)))

    def egraph_variants(
        self, output: str, *, rounds: int = 3
    ) -> tuple[ExecutionPlan, ...]:
        """Move one named product's epilogue boundary, preserving its consumers."""
        from .placement_search import egraph_placements

        if output not in self.outputs:
            raise ValueError(f"unknown plan output {output}")
        index = self.outputs.index(output)
        step = self.steps[index]
        problem = step.kernel.problem
        plans = []
        for schedule in egraph_placements(problem, step.kernel.schedule, rounds=rounds):
            updated = replace(step, kernel=problem.build(schedule))
            plans.append(
                ExecutionPlan((*self.steps[:index], updated, *self.steps[index + 1 :]))
            )
        return tuple(plans)

    def cuda_stages(self) -> tuple[CudaStage, ...]:
        """Flatten each product and its suffix with plan-level buffer names.

        Compile each stage separately. Different stages can share an
        entrypoint name even when their CUDA source differs.
        """
        launches = []
        for step in self.steps:
            names = step._arguments
            for stage in step.kernel.cuda_stages():
                arguments = tuple(names[key] for key in stage.arguments)
                launches.append(replace(stage, arguments=arguments))
        return tuple(launches)

    def prepare(
        self, buffers: Mapping[str, Any], *, execution: str = "eager"
    ) -> Callable[[], Mapping[str, Any]]:
        """Bind arrays once and allocate any omitted result on the device.

        CUDA graph setup runs a warmup that writes all outputs. Keep the
        returned binding and its buffers live until enqueued work finishes.
        """
        for name in self.inputs:
            if name not in buffers or buffers[name] is None:
                raise ValueError(f"missing input buffer {name}")
        for name in buffers:
            if name not in self.shapes:
                raise ValueError(f"unknown buffer {name}")
            if buffers[name] is None:
                raise ValueError(f"expected an output array for {name}")
        return _prepare_sequence(
            self.steps, buffers, GemmStep._bind, gpu=True, execution=execution
        )


def _prepare_sequence(products, buffers, bind, *, gpu, execution="eager"):
    """Share allocation and cross-pass alias checks with matched GEMM chains."""
    from .runtime import _span

    if execution not in ("eager", "cuda_graph") or (
        execution == "cuda_graph" and not gpu
    ):
        raise ValueError("expected eager execution or cuda_graph on CUDA")
    bound = dict(buffers)
    calls = []
    results = {}
    used = set()
    for p in products:
        call, out = bind(p, bound)
        results[p.output] = bound[p.output] = out
        calls.append(call)
        used.update((p.left, p.right, p.output))
        if getattr(p, "bias", None) is not None:
            used.add(p.bias)

    # Per-product checks guarantee dense buffers on the same device.
    # Also reject overlap between names that never meet in a single pass.
    spans = sorted((*_span(bound[name], gpu), name) for name in used)
    for (_, end, name), (start, _, other) in zip(spans, spans[1:]):
        if start < end:
            raise ValueError(f"{name} and {other} must use disjoint buffers")

    outputs = MappingProxyType(results)

    def submit():
        for fn in calls:
            fn()

    if execution == "cuda_graph":
        from .graph import capture

        submit = capture(submit, out=out)

    def run():
        submit()
        return outputs

    return run
