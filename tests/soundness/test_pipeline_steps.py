"""Random pipelines before and after a step that makes another pipeline.

Each step has a small generator that writes two or three kernels, some of which
the step must refuse. Where it does not refuse, the outputs are compared with
those of the old pipeline. The kernels run as Python, so no compiler is needed.
"""

from __future__ import annotations

import random
from collections import Counter
from unittest import mock

import numpy as np

from loopty import IllegalCast
from loopty.pipeline.arena import Pipeline, Stage
from loopty.verify.random_kernels.kernels import load

#: How many pipelines are written for each step, and how many of them the step has
#: to take, and to refuse.
PIPELINES, TAKEN, REFUSED = 40, 15, 8

#: Methods that make another pipeline and have no generator here, and why.
ELSEWHERE = {
    "fuse_stages": "test_pipeline_auto_buffers",
    "precision": "test_mixed_precision_tools",
    "prune_dead_slices": "test_slice_budget_blocks",
}


def run(pipe: Pipeline, x: np.ndarray, shapes: dict) -> dict[str, np.ndarray]:
    """The outputs of the kernels, called one after the other."""
    held = {"x": x.copy()}
    for name, spec in pipe.buffer_specs.items():
        # What nobody wrote is not a number, unless the buffer starts as zeros.
        if name != "x":
            start = 0 if name in pipe.outputs or spec.zero_init else np.nan
            held[name] = np.full(shapes[name], start, x.dtype)
    for flat in pipe._flat_stages:
        kernel = getattr(flat.stage.schedule, "_source", flat.stage.schedule)
        # A body that says `n` reads the module's, if it runs as Python.
        scope = getattr(getattr(kernel, "fn", None), "__globals__", {})
        with mock.patch.dict(scope, n=len(x)):
            kernel(**{param: held[name] for param, name in flat.resolved_args.items()})
    return {name: held[name] for name in pipe.outputs}


# {{{ equilibrate_edges


def _table(rng: random.Random, sort: str) -> str:
    """A 3x3 table whose rows, or columns, have scales of their own."""
    shift = rng.randint(-20, 20)
    scales = [2.0 ** (shift + rng.randint(-6, 6)) for _ in range(3)]
    flip = rng.random() < 0.5
    rows = [
        [rng.choice((0.0, 1.1, -0.7, 1.3)) * scales[i if flip else j]
         for i in range(3)]
        for j in range(3)
    ]
    return f"table(np.array({rows}, dtype=np.{sort}))"


def cliffs(rng: random.Random) -> list[str]:
    """``u`` from ``x`` and ``y`` from ``u``, in ways that a scaling may pass."""
    sort = rng.choice(("float32", "float64"))
    array = f"Arr[Fin[n], Fin[3], np.{sort}]"
    entry = rng.choice(("A[j, k]", "A[j, k]", "A[k, j]"))
    write = rng.choice((
        [f"    u[i, j] = reduce_sum({entry} * x[i, k] for k in Fin[3])"],
        [f"    u[i, j] = reduce_sum({entry} * x[i, k] for k in Fin[j + 1])"],
        ["    u[i, j] = A[j, j] * x[i, j]"],
        ["    u[i, j] = 0.0", "    for k in Fin[3]:",
         f"        u[i, j] += {entry} * x[i, k]"],
        ["    u[i, j] = A[j, 0] * x[i, j] - x[i, 0] * A[j, 1]"],
        ["    u[i, j] = A[j, 0] * x[i, j] if j > 0 else 0.0"],
        ["    u[i, j] = A[j, 0] * x[i, j] + x[i, 0]"],
    ))
    entry = rng.choice(("B[j, k]", "B[j, k]", "B[k, j]"))
    read = rng.choice((
        f"reduce_sum({entry} * u[i, k] for k in Fin[3])",
        f"reduce_sum({entry} * u[i, k] for k in Fin[3])",
        "u[i, j] * B[0, j] / 2.0",
        "B[j, 0] * u[i, 0] + 3.0 * (u[i, 2] * B[j, 2])",
        "reduce_max(B[0, k] * u[i, k] for k in Fin[3])",
        "reduce_sum(B[j, k] * u[i, k] * u[i, k] for k in Fin[3])",
        "reduce_sum(B[j, k] * u[i, 2 - k] for k in Fin[3])",
        "B[j, 0] * u[i, j] + u[i, 0]",
    ))
    store = rng.choice(("=", "+="))
    texts = [
        [f"A = {_table(rng, sort)}", "@kernel", f"def first(x: {array}, u: {array}):",
         "    for i, j in u.dom:", *("    " + line for line in write)],
        [f"B = {_table(rng, sort)}", "@kernel", f"def second(u: {array}, y: {array}):",
         "    for i, j in y.dom:", f"        y[i, j] {store} {read}"],
    ]
    if rng.random() < 0.3:
        texts.append([
            f"C = {_table(rng, sort)}", "@kernel",
            f"def third(u: {array}, y: {array}):", "    for i, j in y.dom:",
            "        y[i, j] += reduce_sum(C[k, j] * u[i, k] for k in Fin[3])",
        ])
    if rng.random() < 0.3:
        texts.append([
            f"D = {_table(rng, sort)}", "@kernel",
            f"def fourth(x: {array}, u: {array}, y: {array}):",
            "    for i, j in y.dom:", "        a = let(D[j, 0] * x[i, j])",
            "        y[i, j] += a * u[i, j]", "        if D[j, 0] > 0:",
            "            y[i, j] += a + a / 4",
        ])
    head = "from loopty import let, table\n"
    return [head + "\n".join(lines) + "\n" for lines in texts]


def test_a_scaled_pipeline_gives_the_same_bits() -> None:
    seen: Counter[str] = Counter()
    for seed in range(PIPELINES):
        rng = random.Random(seed)
        texts = cliffs(rng)
        pipe = Pipeline(
            "random", [Stage(load(text)) for text in texts],
            inputs=("x",), outputs=("y",),
        )
        sort = np.float32 if "float32" in texts[0] else np.float64
        try:
            out = pipe.equilibrate_edges(threshold=4)
        except IllegalCast:
            seen["refused"] += 1
            continue
        if out is pipe:
            seen["no cliff"] += 1
            continue
        seen["taken"] += 1
        for size in (0, 3):
            x = np.random.default_rng(seed).uniform(-2, 2, (size, 3)).astype(sort)
            shapes = dict.fromkeys("uy", (size, 3))
            np.testing.assert_array_equal(
                run(out, x, shapes)["y"], run(pipe, x, shapes)["y"],
                err_msg=f"seed {seed}\n" + "\n".join(texts),
            )
    assert seen["taken"] >= TAKEN and seen["refused"] >= REFUSED, seen


# }}}


# {{{ propagate_layouts


def copies(rng: random.Random) -> tuple[list[str], list[int]]:
    """``u`` from ``x``, a copy ``v`` of it in tiles, and ``y`` from ``v``."""
    axes = ["(n + 3) // 4", "3", "4"]
    order = rng.sample(range(3), 3)

    def tiled(*index: str) -> str:
        return ", ".join(index[at] for at in order)

    plain = "Arr[Fin[n], Fin[3], np.float32]"
    tiles = f"Arr[{', '.join(f'Fin[{axes[at]}]' for at in order)}, np.float32]"
    row = rng.choice(("i", "i", "n - 1 - i"))
    write = rng.choice((
        [f"    u[{row}, c] = 2.0 * x[i, c] + c"],
        [f"    u[{row}, c] = 1.0", f"    u[{row}, c] += x[i, c]"],
        [f"    if i > {rng.randint(0, 1)}:", f"        u[{row}, c] = x[i, c]"],
    ))
    lane = rng.choice(("i % 4", "i % 4", "3 - i % 4"))
    cell = tiled("g", "c", "t")
    loops = f"    for {cell} in v.dom:"
    at = "4 * g + t"
    copy = rng.choice((
        ["    for i, c in u.dom:",
         f"        v[{tiled('i // 4', 'c', lane)}] = u[i, c]"],
        [loops, f"        if {at} < n:", f"            v[{cell}] = u[{at}, c]"],
        [loops, f"        v[{cell}] = u[{at}, c] if {at} < n else 0.0"],
        [loops, f"        v[{cell}] = u[{at}, 2 - c] if {at} < n else 0.0"],
        [loops, "        if g < n:", f"            v[{cell}] = u[g, c]"],
        ["    for i, c in u.dom:", "        if i > 0:",
         f"            v[{tiled('i // 4', 'c', 'i % 4')}] = u[i, c]"],
    ))
    read = rng.choice((
        ["    for i, c in y.dom:",
         f"        y[i, c] += v[{tiled('i // 4', 'c', 'i % 4')}]"],
        ["    for i, c in y.dom:",
         f"        y[i, c] = reduce_sum(v[{tiled('i // 4', 'c', 't')}]"
         " for t in Fin[4])"],
    ))
    texts = [
        ["@kernel", f"def first(x: {plain}, u: {plain}):", "    for i, c in u.dom:",
         *("    " + line for line in write)],
        ["@kernel", f"def copy(u: {plain}, v: {tiles}):", *copy],
        ["@kernel", f"def last(v: {tiles}, y: {plain}):", *read],
    ]
    if rng.random() < 0.15:
        texts.append(["@kernel", f"def more(u: {plain}, y: {plain}):",
                      "    for i, c in y.dom:", "        y[i, c] += u[i, c]"])
    return ["\n".join(lines) + "\n" for lines in texts], order


def test_a_pipeline_without_the_copy_gives_the_same_bits() -> None:
    seen: Counter[str] = Counter()
    for seed in range(PIPELINES):
        texts, order = copies(random.Random(seed))
        pipe = Pipeline(
            "random", [Stage(load(text)) for text in texts],
            inputs=("x",), outputs=("y",),
        )
        try:
            out = pipe.propagate_layouts()
        except IllegalCast:
            seen["refused"] += 1
            continue
        assert len(out.stages) == len(pipe.stages) - 1
        seen["taken"] += 1
        for size in (0, 3, 4, 6):
            x = np.random.default_rng(seed).uniform(-2, 2, (size, 3)).astype("f4")
            sizes = ((size + 3) // 4, 3, 4)
            shapes = {
                **dict.fromkeys("uy", (size, 3)), "v": tuple(sizes[a] for a in order)
            }
            want, got = run(pipe, x, shapes)["y"], run(out, x, shapes)["y"]
            # Where the old pipeline reads what nobody wrote, any value is right.
            np.testing.assert_array_equal(
                np.where(np.isnan(want), want, got), want,
                err_msg=f"seed {seed}\n" + "\n".join(texts),
            )
    assert seen["taken"] >= TAKEN and seen["refused"] >= REFUSED, seen


# }}}


def test_every_step_of_a_pipeline_is_tried() -> None:
    makes = {
        name for name, method in vars(Pipeline).items()
        if not name.startswith("_") and callable(method)
        and "Pipeline" in getattr(method, "__annotations__", {}).get("return", "")
        .replace("PipelineConditioning", "")
    }
    assert makes == {"equilibrate_edges", "propagate_layouts", *ELSEWHERE}
