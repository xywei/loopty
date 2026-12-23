"""Emit a four-warp CUDA comparison from the neighbor exchange example."""

from pathlib import Path

from examples.execution.exchange import direct, scratchpad

from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.instructions import Group

BLOCK = Group("block", tuple(map(str, range(128))))
WARPS = tuple(
    BLOCK.subgroup(f"warp{i // 32}", BLOCK.members[i : i + 32])
    for i in range(0, 128, 32)
)


def plan(method):
    if method == "block":
        return scratchpad(BLOCK)
    if method not in ("warp", "shuffle"):
        raise ValueError("unknown exchange method")
    operation = scratchpad if method == "warp" else direct
    result = ExecutionPlan(())
    for warp in WARPS:
        result = result.then(operation(warp))
    return result


def emit(method, candidate):
    """Recognize the complete template, including masks and lane ownership."""

    def render(checked):
        expected = plan(method)
        if checked.events != expected.events or checked.syncs != expected.syncs:
            raise ValueError("unsupported exchange plan")
        if method == "shuffle":
            body = "y[i] = __shfl_xor_sync(0xffffffffu, x[i], 1);"
        else:
            fence = "__syncthreads()" if method == "block" else "__syncwarp()"
            body = f"""__shared__ double tile[128];
    tile[t] = x[i];
    {fence};
    y[i] = tile[t ^ 1];"""
        return f"""extern "C" __global__ void {method}_swap(
    const double *x, double *y) {{
    const int t = threadIdx.x, i = 128 * blockIdx.x + t;
    {body}
}}"""

    return candidate.lower(render)


if __name__ == "__main__":
    for method in ("block", "warp", "shuffle"):
        print(emit(method, plan(method)))
    print(Path(__file__).with_suffix(".cu").read_text())
