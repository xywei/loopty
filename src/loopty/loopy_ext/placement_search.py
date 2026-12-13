"""Move a single launch boundary over an ordered FP64 epilogue with egglog."""

from __future__ import annotations

from dataclasses import replace

from .epilogue import Epilogue
from .plan import Gemm, Mma


def _tokens(op: Epilogue) -> tuple[str, ...]:
    # No arithmetic is represented in egglog. Keep scale opaque and distinguish
    # signed zeros, even though -0.0 == 0.0 in Python.
    return tuple(
        f"scale={value.hex()}" if name == "scale" else name for name, value in op.steps
    )


def _boundaries(prefix, suffix, rounds):
    try:
        from egglog import (
            EGraph,
            Expr,
            String,
            get_callable_args,
            get_literal_value,
            rewrite,
            var,
        )
    except ImportError as exc:
        raise ImportError("epilogue placement search needs egglog 14") from exc

    class Ops(Expr):
        def __init__(self) -> None: ...
        def push(self, op: String) -> Ops: ...

    class Boundary(Expr):
        def __init__(self, fused: Ops, post: Ops) -> None: ...

    def stack(tokens):
        result = Ops()
        for token in tokens:
            result = result.push(token)
        return result

    # The top of each stack touches the boundary. Both directions preserve
    # the ordered sequence. The root class has at most len(steps) + 1 nodes.
    source = Boundary(stack(prefix), stack(reversed(suffix)))
    a, b, op = var("a", Ops), var("b", Ops), var("op", String)
    left, right = Boundary(a.push(op), b), Boundary(a, b.push(op))
    graph = EGraph()
    graph.register(source, rewrite(left).to(right), rewrite(right).to(left))
    size = len(prefix) + len(suffix)
    for _ in range(min(rounds, size)):
        if not graph.run(1).updated:
            break

    def read(expr):
        tokens = []
        for _ in range(size + 1):
            if get_callable_args(expr, Ops) == ():
                return tuple(tokens)
            pair = get_callable_args(expr, Ops.push)
            if pair is None:
                break
            expr, token = pair
            tokens.append(get_literal_value(token))
        raise ValueError("invalid extracted operation stack")

    for expr in graph.extract_multiple(source, size + 1):
        parts = get_callable_args(expr, Boundary)
        if parts is None:
            raise ValueError("invalid extracted launch boundary")
        yield read(parts[0])[::-1], read(parts[1])


def egraph_placements(
    problem: Gemm, schedule: Mma, *, rounds: int = 3
) -> tuple[Mma, ...]:
    """Propose a bounded neighborhood of a fused or split asynchronous schedule.

    One round can move one active operation into or out of the GEMM. Return
    the seed first, followed by progressively more distant alternatives,
    preferring more fusion on ties. Three rounds cover the current epilogue.
    Requires egglog 14. Build or tune each schedule to check the tile, device
    and numerical permissions independently.
    """
    if not isinstance(problem, Gemm):
        raise TypeError("expected Gemm(...)")
    if not isinstance(schedule, Mma) or schedule.movement is None:
        raise ValueError("placements require an asynchronous MMA schedule")
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    op = problem.epilogue
    prefix, suffix = op.partition(schedule.split_before)
    start = len(prefix.steps)
    candidates = {start: schedule}
    for left, right in _boundaries(_tokens(prefix), _tokens(suffix), rounds):
        cut = len(left)
        if left + right != _tokens(op) or abs(cut - start) > rounds:
            raise ValueError("placement violates the ordered epilogue or round limit")
        before = op.steps[cut][0] if right else None
        # Replay the boundary in the ordinary builder's representation. Never
        # translate extracted expressions into code or operation parameters.
        replay = op.partition(before)
        if tuple(map(_tokens, replay)) != (left, right):
            raise ValueError("epilogue boundary failed replay")
        candidates[cut] = replace(schedule, split_before=before)
    order = sorted(candidates, key=lambda cut: (abs(cut - start), -cut))
    return tuple(candidates[cut] for cut in order)
