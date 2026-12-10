"""A compiled call is built once and called at any sizes.

What a call asks of its sizes is found when the call is compiled, as far as
it is the same at every size: the walk that refuses where the native run
does types every operation once (:func:`loopty.refusal.walk_of`), the
in-bounds facts the sizes leave open are found once, and a program's
executor with its arrays on the heap is built once for each set of arrays
moved. A call at a new size asks only what the sizes decide, and answers as
before.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

import loopty.compiled as compiled_module
from loopty import Arr, Fin, Schedule, kernel, program, reduce_sum
from loopty.executor import LoopyExecutor
from loopty.refusal import RefusedNatively

pytest.importorskip("loopy")


@kernel
def gathered(
    pt: Arr[Fin[na], Fin[nt]],  # noqa: F821
    c: Arr[Fin[nt], Fin[4], Real],  # noqa: F821
    w: Arr[Fin[4], Real],
    t: Arr[Fin[na], Real],  # noqa: F821
    y: Arr[Fin[na], Real],  # noqa: F821
):
    for a in y.dom:
        y[a] = reduce_sum(c[pt[a], j] * w[j] for j in w.dom) * t[a] + t[a]


@kernel
def numbered(y: Arr[Fin[n], np.int8]):  # noqa: F821
    for i in y.dom:
        y[i] = i


@kernel
def square(u: Arr[Fin[n], Real], f: Arr[Fin[n], Real]):  # noqa: F821
    for j in u.dom:
        f[j] = u[j] * u[j]


@kernel
def smooth(f: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
    for i in out.dom:
        if i > 0 and i + 1 < out.dom.size:
            out[i] = 0.25 * f[i - 1] + 0.5 * f[i] + 0.25 * f[i + 1]


@program
def smoothed_square(u, out):
    f = Arr.zeros_like(u)
    square(u, f)
    smooth(f, out)


def _gathered_at(size: int, call) -> dict:
    rng = np.random.default_rng(size)
    nt = max(2, size // 3)
    return {
        "pt": rng.integers(0, nt, size).astype(call.dtypes["pt"]),
        "c": rng.standard_normal((nt, 4)),
        "w": rng.standard_normal(4),
        "t": rng.standard_normal(size),
        "y": np.zeros(size),
    }


def _smoothed(u: np.ndarray) -> np.ndarray:
    f = u * u
    out = np.zeros_like(u)
    out[1:-1] = 0.25 * f[:-2] + 0.5 * f[1:-1] + 0.25 * f[2:]
    return out


@pytest.fixture
def promotions(monkeypatch):
    """Count the term typings made: one per walk of the refusal, before."""
    import loopty.promotion as promotion

    made = []
    real = promotion.Promotion.__init__

    def counting(self, *args, **kwargs):
        made.append(1)
        real(self, *args, **kwargs)

    monkeypatch.setattr(promotion.Promotion, "__init__", counting)
    return made


@pytest.fixture
def executors(monkeypatch):
    """Count the loopy executors made."""
    import loopy

    made = []
    real = loopy.TranslationUnit.executor

    def counting(self, *args, **kwargs):
        made.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(loopy.TranslationUnit, "executor", counting)
    return made


def test_a_call_at_a_new_size_does_not_type_the_kernel_again(promotions) -> None:
    call = Schedule(gathered).compiled()
    typed = len(promotions)
    for size in (5, 17, 40, 41, 3, 90):
        args = _gathered_at(size, call)
        call(**args)
        pt, c, w, t = args["pt"], args["c"], args["w"], args["t"]
        want = (c[pt] @ w) * t + t
        assert np.allclose(args["y"], want)
    assert len(promotions) == typed


def test_the_typing_is_done_when_the_call_is_compiled() -> None:
    call = Schedule(gathered).compiled()
    term = call._term
    assert "_refusal_walk" in term.__dict__
    assert "access_check_sizes" in term.__dict__


def test_what_the_sizes_decide_is_asked_at_every_new_size() -> None:
    call = Schedule(numbered).compiled()
    dtype = call.dtypes["y"]
    y = np.zeros(100, dtype)
    call(y=y)
    assert np.array_equal(y, np.arange(100))
    for _ in range(2):
        # A refusal is never kept: asked again, it refuses again.
        with pytest.raises(RefusedNatively, match="128"):
            call(y=np.zeros(200, dtype))
    y = np.zeros(128, dtype)
    call(y=y)
    assert np.array_equal(y, np.arange(128))
    with pytest.raises(RefusedNatively, match="128"):
        LoopyExecutor().run(numbered, y=np.zeros(129, dtype))


def test_a_program_builds_its_heap_executor_once(executors) -> None:
    call = Schedule(smoothed_square).compiled()
    built = len(executors)
    for size in (6, 11, 30, 7, 64):
        u = np.linspace(0.0, 1.0, size)
        out = np.zeros(size)
        call(u=u, out=out)
        assert np.allclose(out, _smoothed(u))
    assert len(executors) == built
    kept = {id(sized["executor"]) for sized in call._sized.values()}
    assert len(kept) == 1


def test_a_run_of_a_program_at_a_new_size_reuses_its_executor(executors) -> None:
    run = LoopyExecutor().run
    u = np.linspace(0.0, 1.0, 9)
    run(smoothed_square, u=u, out=np.zeros(9))
    built = len(executors)
    for size in (5, 12, 33):
        u = np.linspace(0.0, 1.0, size)
        out = run(smoothed_square, u=u, out=np.zeros(size))["out"]
        assert np.allclose(out, _smoothed(u))
    assert len(executors) == built


def test_a_compiled_call_keeps_a_bounded_number_of_sizes(monkeypatch) -> None:
    monkeypatch.setattr(compiled_module, "_SIZED_KEPT", 4)
    call = Schedule(gathered).compiled()
    for size in range(3, 13):
        args = _gathered_at(size, call)
        call(**args)
        assert len(call._sized) <= 4
