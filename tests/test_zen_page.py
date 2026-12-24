# ruff: noqa: F821
"""The examples of docs/zen.md run, in the order of the page.

A reader brings some of the names: the kernels of their solver, their weights.
They are here, and everything else an example uses has to be on the page.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, Complex, Fin, Real, Schedule, dims, kernel, reduce_sum
from loopty.math import cos, sin

PAGE = Path(__file__).resolve().parents[1] / "docs" / "zen.md"
BLOCK = re.compile(r"^```python\n(.*?)^```$", re.M | re.S)

m, n, k, seq, d = dims("m n k seq d")


@kernel
def matvec(A: Arr[Fin[m], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def cmatvec(
    A: Arr[Fin[m], Fin[n], Complex], x: Arr[Fin[n], Complex], y: Arr[Fin[m], Complex]
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def azimuthal_t2e(
    a: Arr[Fin[k], Real],
    b: Arr[Fin[k], Real],
    phi: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
):
    for i in out.dom:
        out[i] = reduce_sum(
            a[m] * cos(m * phi[i]) + b[m] * sin(m * phi[i]) for m in a.dom
        )


@kernel
def stage_a(
    x: Arr[Fin[seq], Fin[d], Real],
    w: Arr[Fin[d], Fin[d], Real],
    out: Arr[Fin[seq], Fin[d], Real],
):
    for i, j in out.dom:
        out[i, j] = reduce_sum(x[i, e] * w[j, e] for e in x.dom[i])


@kernel
def stage_b(x: Arr[Fin[seq], Fin[d], Real], out: Arr[Fin[seq], Fin[d], Real]):
    for i, j in out.dom:
        out[i, j] = 2 * x[i, j]


@kernel
def gemm(
    a: Arr[Fin[seq], Fin[k], Real],
    b: Arr[Fin[k], Fin[d], Real],
    c: Arr[Fin[seq], Fin[d], Real],
):
    for m, n in c.dom:
        c[m, n] = reduce_sum(a[m, e] * b[e, n] for e in a.dom[m])


@kernel
def per_row(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 2 * x[i]


def brought() -> dict:
    """What the page leaves to its reader."""
    rng = np.random.default_rng(0)
    return {
        "w_fp32": rng.standard_normal((8, 32)).astype(np.float32),
        "x_fp32": rng.standard_normal((4, 32)).astype(np.float32),
        "matvec": matvec, "cmatvec": cmatvec, "azimuthal_t2e": azimuthal_t2e,
        "stage_a": stage_a, "stage_b": stage_b, "stage_c": stage_a, "gemm": gemm,
        **{f"sched_{name}": Schedule(per_row) for name in ("p2p", "m2l", "l2p")},
    }


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
@pytest.mark.filterwarnings("ignore:.*Scratch:DeprecationWarning")
def test_the_examples_of_the_page_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    text = PAGE.read_text(encoding="utf-8")
    names = brought()
    found = list(BLOCK.finditer(text))
    assert len(found) > 15
    for block in found:
        line = text.count("\n", 0, block.start(1))
        code = compile("\n" * line + block[1], str(PAGE), "exec")
        exec(code, names)  # noqa: S102 - our own page
