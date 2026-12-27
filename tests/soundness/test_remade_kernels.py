"""Kernels that are made again outside a schedule compute what they did.

``remap_kernel``, ``fuse_kernels`` and ``Pipeline.prune_dead_slices`` take a
kernel and return another. Each is tried on random kernels whose statements
depend on each other inside a shared loop, and the result is compared with the
first kernel, run by Python. A refusal is an answer too, but not to everything.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from loopty import Schedule
from loopty.ir.layout import LayoutError, RowBlockLayout, TilePackLayout
from loopty.pipeline import BufferSpec
from loopty.pipeline.arena import Pipeline, Stage, compile_pipeline
from loopty.schedule import IllegalCast
from loopty.schedule.fusion import fuse_kernels
from loopty.verify.random_kernels.kernels import load

ARRAYS = {
    "a": "Arr[Fin[n], Fin[m], Real]", "b": "Arr[Fin[n], Real]",
    "z": "Arr[Fin[n + 1], Real]", "y": "Arr[Fin[n], Real]",
    "t": "Arr[Fin[n], Real]",
}
#: Statements of a loop over ``i``. Several carry a value to a later round.
STATEMENTS = (
    "y[i] = reduce_sum(a[i, j] for j in a.dom[i]) + z[i]",
    "z[i + 1] = 2 * y[i] + z[i + 1]",
    "z[i] = y[i] - b[i]",
    "y[i] = b[i] + z[i + 1]",
    "y[i] += b[i]",
    "if i > 0:\n            y[i] = y[i - 1] + b[i]",
    "if b[i] > 2:\n            z[i] = y[i]",
    "for j in a.dom[i]:\n            z[i + 1] += a[i, j]",
    "for j in Fin.loop(i):\n            z[i] += b[j]",
    "b[i] = z[i + 1]",
    "for j in a.dom[i]:\n            a[i, j] = a[i, j] + z[i]",
)
SEEDS = range(40)


def kernel_text(name: str, lines: str) -> str:
    """The kernel with this body, and the arrays the body has."""
    held = [f"{array}: {typ}" for array, typ in ARRAYS.items() if f"{array}[" in lines]
    rows = next(array for array in "ybta" if f"{array}[" in lines)
    lines = lines.replace("in Fin[n]:", f"in {rows}.dom:")
    return f"@kernel\ndef {name}({', '.join(held)}):\n{lines}"


def body(rng: random.Random) -> str:
    loops = []
    for _ in range(rng.choice((1, 1, 2))):
        inside = rng.sample(STATEMENTS, rng.choice((1, 2, 3)))
        loops += ["    for i in Fin[n]:\n", *(f"        {s}\n" for s in inside)]
    return "".join(loops)


def values(n: int, m: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "a": rng.integers(-3, 4, (n, m)).astype(float),
        "b": rng.integers(0, 5, n).astype(float),
        "z": rng.integers(-3, 4, n + 1).astype(float),
        "y": rng.integers(-3, 4, n).astype(float),
    }


def run(knl, given: dict[str, np.ndarray], compiled: bool = False) -> dict:
    held = {name for name, _typ in knl.term.params}
    mine = {name: array.copy() for name, array in given.items() if name in held}
    (Schedule(knl).compiled() if compiled else knl)(**mine)
    return {**given, **mine}


def agree(got: dict, want: dict, names: str, text: str) -> None:
    for name in names:
        np.testing.assert_array_equal(got[name], want[name], err_msg=f"{name}: {text}")


def remapped(seed: int) -> bool:
    rng = random.Random(seed)
    lines = body(rng)
    knl = load(kernel_text("f", lines))
    layout = rng.choice((
        RowBlockLayout(2, 3), RowBlockLayout(2, 3, order="rt_kb_ki_ri"),
        TilePackLayout(4, 2),
    ))
    if "a[" not in lines:
        return False
    try:
        packed = layout.remap_kernel(knl, "a")
    except (IllegalCast, LayoutError):
        return False
    for n, m in ((0, 6), (4, 6), (8, 12)):
        given = values(n, m, seed)
        want = run(knl, given)
        got = run(packed, {**given, "a": layout.pack(given["a"])}, compiled=n == 8)
        got["a"] = layout.unpack(got["a"])
        agree(got, want, "abzy", packed.layout_source)
    return True


PRODUCERS = (
    "t[i] = b[i] + 1", "t[i] = b[i] * y[i]",
    "t[i] = reduce_sum(a[i, j] for j in a.dom[i])",
    "if b[i] > 2:\n            t[i] = b[i]",
)
READS = ("y[i] = t[i] + z[i]", "z[i + 1] = t[i] - y[i]", "z[i] += t[i]",
         "if t[i] > 1:\n            y[i] = 7")


def fused(seed: int) -> bool:
    rng = random.Random(seed)
    first = load(kernel_text(
        "first", f"    for i in Fin[n]:\n        {rng.choice(PRODUCERS)}\n"
    ))
    where, extra = body(rng), rng.choice(READS)
    at = where.index("\n") + 1
    if rng.random() < 0.5:
        at = len(where)
    then = load(kernel_text("then", f"{where[:at]}        {extra}\n{where[at:]}"))
    whole = rng.random() < 0.6
    try:
        one = fuse_kernels(first, then, buffer="t", contract_intermediate=whole)
    except IllegalCast:
        return False
    for n, m in ((0, 3), (1, 1), (5, 3)):
        # The kernel's own t starts as zeros, like the buffer of a pipeline.
        given = {**values(n, m, seed), "t": np.zeros(n)}
        want = run(then, run(first, given))
        agree(run(one.kernel, given), want, "abzy", one.source)
    return True


def sliced(seed: int) -> bool:
    rng = random.Random(seed)
    lines = body(rng)
    knl = load(kernel_text("f", lines))
    if all(stmt.assignee.array != "y" for stmt in knl.term.stmts):
        return False
    sizes = {"z": ("n + 1",), "y": ("n",), "b": ("n",), "a": ("n", "m")}
    held = [name for name in sizes if f"{name}[" in lines]
    fills = [
        Stage(load(
            f"@kernel\ndef fill(c: {ARRAYS[name]}, {name}: {ARRAYS[name]}):\n"
            + ("    for i in a.dom:\n        for j in a.dom[i]:\n"
               "            a[i, j] = c[i, j]\n" if name == "a" else
               f"    for i in {name}.dom:\n        {name}[i] = c[i]\n")
        ), args={"c": f"{name}_in", name: name})
        for name in held
    ]
    pipe = Pipeline(
        "p", [*fills, Stage(knl)], inputs=[f"{name}_in" for name in held],
        outputs=["y"], size_hints={"n": 6, "m": 3},
        buffers={n: BufferSpec("float64", sizes[n]) for n in held if n != "y"},
    )
    low = rng.randrange(5)
    cut, _report = pipe.prune_dead_slices({"y": {0: (low, low + 2)}})
    given = {f"{k}_in": v for k, v in values(6, 3, seed).items() if k in held}
    out = [np.zeros(6), np.zeros(6)]
    for one, y in zip((pipe, cut), out, strict=True):
        compile_pipeline(one, target="c")(**given, y=y)
    want, got = (y[low:low + 2] for y in out)
    np.testing.assert_array_equal(got, want, err_msg=lines)
    return True


#: What makes a kernel from a kernel outside a schedule, and how many of the
#: random kernels it has to accept. ``Schedule.quantize`` takes one plain product
#: and refuses the rest, and ``launch_plan`` cuts no loop two statements share.
REMADE = {remapped: 15, fused: 12, sliced: 15}


@pytest.mark.parametrize("make", list(REMADE), ids=lambda make: make.__name__)
def test_a_kernel_made_again_computes_the_same(make) -> None:
    accepted = sum(make(seed) for seed in SEEDS)
    assert accepted >= REMADE[make], f"{accepted} of {len(SEEDS)} were accepted"
