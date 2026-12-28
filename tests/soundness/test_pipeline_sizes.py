"""Random pipelines at sizes that were not planned for, on every way to run them.

The hints a pipeline is compiled with plan its memory. The lengths of the arrays
decide what is computed, and lengths that contradict each other are refused.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pytest

from loopty.backends.wasm import detect_wasm_runtime, detect_wasm_toolchain
from loopty.pipeline import BufferSpec
from loopty.pipeline.arena import Pipeline, Stage, compile_pipeline
from loopty.verify.random_kernels.kernels import load

#: Lengths of a buffer, as the annotation of a kernel has them.
LENGTHS = ("n", "n + 1", "2 * n", "(n + 3) // 4", "n // 2")
SEEDS = range(12)


def chain(rng: random.Random, hint: int) -> tuple[Pipeline, list, list[str]]:
    """``y = h(g(f(x)))``, every stage over the shorter of its two arrays."""
    lengths = ["n", rng.choice(LENGTHS), rng.choice(LENGTHS), "n"]
    names = ["x", "s", "t", "y"]
    stages, kernels = [], []
    for k, (old, new) in enumerate(zip(lengths, lengths[1:], strict=False)):
        knl = load(
            f"@kernel\ndef f{k}(p: Arr[Fin[{old}], Real], q: Arr[Fin[{new}], Real]):\n"
            f"    for i in q.dom:\n        q[i] = {k + 1}\n"
            f"        if i < p.dom.size:\n            q[i] = 2 * p[i] + {k}\n"
        )
        kernels.append(knl)
        stages.append(Stage(knl, args={"p": names[k], "q": names[k + 1]}))
    pipe = Pipeline(
        "chain", stages, inputs=["x"], outputs=["y"], size_hints={"n": hint},
        buffers={
            name: BufferSpec("float64", (length,))
            for name, length in zip(names[1:3], lengths[1:3], strict=True)
        },
    )
    return pipe, kernels, lengths


def runs(pipe: Pipeline) -> dict[str, Any]:
    """Every way there is here to run ``pipe``."""
    out = {
        "compile_pipeline": compile_pipeline(pipe, target="c"),
        "compile_c": pipe.compile_c(),
    }
    if detect_wasm_toolchain() and detect_wasm_runtime():
        out["compile_wasm"] = pipe.compile_wasm(weight_table_arg=False).run
    try:
        import pyopencl as cl

        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except Exception:  # noqa: BLE001 - no device here
        return out
    out["compile_opencl"] = pipe.compile_opencl(queue)
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_the_arrays_decide_and_not_the_hint(seed: int) -> None:
    rng = random.Random(seed)
    hint = rng.choice((1, 4, 7))
    pipe, kernels, lengths = chain(rng, hint)
    for how, run in runs(pipe).items():
        for n in (0, 1, hint, 11):
            x = np.arange(1.0, n + 1)
            want = x
            for knl, length in zip(kernels, lengths[1:], strict=True):
                q = np.zeros(eval(length, {"n": n}))  # noqa: S307 - our own text
                knl(want, q)
                want = q
            y = np.full(n, -1.0)
            if how == "compile_wasm" and n > hint:
                with pytest.raises(ValueError, match=r"with size_hints=\{'n': 11\}"):
                    run(x=x, y=y)
                continue
            run(x=x, y=y)
            np.testing.assert_array_equal(y, want, err_msg=f"{how}: {n}, not {hint}")
        for wrong in (hint, 5):
            with pytest.raises(ValueError, match="have to agree"):
                run(x=np.zeros(3 + hint), y=np.zeros(wrong if wrong != 3 + hint else 6))
