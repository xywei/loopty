# ruff: noqa: F821
"""Steps that rebuild a kernel's statements keep the order its cells need.

Each kernel here gave wrong numbers under the step before the step was checked.
It is refused with the two instances that share a cell, or it runs and gives
what a direct computation gives. Beside each is a kernel the step must accept.
"""

from __future__ import annotations

import numpy as np
import pytest
from examples.steps.step_6 import two_passes
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, dims, kernel, reduce_sum
from loopty._schedule.algebraic import join_complex_outputs, split_complex_args
from loopty.schedule import IllegalCast

pytest.importorskip("loopy")

n, m = dims("n m")
C = np.complex128
N = 7


@pytest.fixture(scope="module")
def cl_ctx():
    cl = pytest.importorskip("pyopencl")
    try:
        return cl.create_some_context(interactive=False)
    except cl.Error as exc:
        pytest.skip(f"no OpenCL device: {exc}")


@pytest.fixture(params=["c", "opencl"])
def run(request):
    """``run(step, kernel, **arrays)``: the arrays after the kernel that ran."""
    target = request.param
    queue = None
    if target == "opencl":
        context = request.getfixturevalue("cl_ctx")
        queue = pytest.importorskip("pyopencl").CommandQueue(context)

    def call(schedule, **arrays):
        arrays = {name: np.array(value) for name, value in arrays.items()}
        if queue is None:
            schedule.compiled()(**arrays)
            return arrays
        import pyopencl.array as cla

        device = {name: cla.to_device(queue, v) for name, v in arrays.items()}
        schedule.compiled(queue)(**device)
        queue.finish()
        return {name: value.get() for name, value in device.items()}

    call.target = target
    return call


def _refused(step, *names: str) -> IllegalCast:
    with pytest.raises(IllegalCast) as caught:
        step()
    error = caught.value
    assert error.fact.status is Status.REFUTED
    assert error.fact.kind == "monotone"
    assert len(error.instances) == 2
    for name in names:
        assert name in str(error), str(error)
    return error


def _matrix(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((N, N))


# {{{ expand_reduction


@kernel
def overwritten_local(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[1], Real]
    for i in Fin[n]:
        t[0] = 1.0 * i + 1.0
        y[i] = reduce_sum(t[0] * x[i, j] for j in Fin[m])


@kernel
def overwritten_parameter(
    x: Arr[Fin[n], Fin[m], Real], t: Arr[Fin[1], Real], y: Arr[Fin[n], Real]
):
    for i in Fin[n]:
        t[0] = 1.0 * i + 1.0
        y[i] = reduce_sum(t[0] * x[i, j] for j in Fin[m])


@kernel
def one_cell_each(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[n], Real]
    for i in Fin[n]:
        t[i] = 1.0 * i + 1.0
        y[i] = reduce_sum(t[i] * x[i, j] for j in Fin[m])


@kernel
def sum_into_one_cell(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[1], Real]
    for i in Fin[n]:
        t[0] = reduce_sum(x[i, j] for j in Fin[m])
        y[i] = 2.0 * t[0]


@pytest.mark.parametrize("knl", [overwritten_local, overwritten_parameter])
def test_expand_reduction_refuses_a_cell_overwritten_in_the_loop(knl) -> None:
    error = _refused(
        lambda: Schedule(knl).expand_reduction(knl.y),
        "expand_reduction",
        "at i=0 reads t[0], overwritten by",
        "at i=1, scheduled earlier",
    )
    assert error.instances[0].endswith("at i=0")


def test_expand_reduction_refuses_a_sum_that_overwrites_its_own_cell() -> None:
    k = sum_into_one_cell
    _refused(
        lambda: Schedule(k).expand_reduction(k.t),
        "at i=0 writes t[0], also written by the same statement at i=1",
    )


@pytest.mark.parametrize("knl", [overwritten_local, overwritten_parameter])
def test_interchange_with_accumulate_goes_through_the_same_check(knl) -> None:
    _refused(
        lambda: Schedule(knl).interchange(knl.j, knl.i, accumulate=True),
        "reads t[0], overwritten by",
    )


def test_expand_reduction_keeps_accepting_one_cell_per_iteration(run) -> None:
    k = one_cell_each
    x = _matrix()
    want = (np.arange(N) + 1) * x.sum(1)
    base = Schedule(k, target=run.target)
    for schedule in (
        base.expand_reduction(k.y),
        base.interchange(k.j, k.i, accumulate=True),
    ):
        (fact,) = (f for f in schedule.facts() if "expand_reduction" in f.statement
                   and f.kind == "monotone")
        assert fact.status is Status.DECIDED
        got = run(schedule, x=x, y=np.zeros(N))["y"]
        np.testing.assert_allclose(got, want, rtol=1e-13)


# }}}


# {{{ fold_symmetric

PARITIES = ("even_odd", "even", "odd", "alternating")


def _folding(parity: str) -> np.ndarray:
    """A matrix ``fold_symmetric`` takes for ``parity``."""
    a = _matrix(1)
    if parity == "even_odd":
        return a + a[::-1, ::-1]
    if parity == "alternating":
        return a + ((-1.0) ** np.arange(N))[:, None] * a[:, ::-1]
    return a + (1 if parity == "even" else -1) * a[:, ::-1]


@kernel
def twice_applied(W: Arr[Fin[n], Fin[n], np.float64], x: Arr[Fin[n], np.float64],
                  y: Arr[Fin[n], np.float64]):
    for i in Fin[n]:
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n])
    for k in Fin[n]:
        x[k] = y[k]
    for p in Fin[n]:
        y[p] = reduce_sum(W[p, j] * x[j] for j in Fin[n])


@kernel
def scaled_rows(W: Arr[Fin[n], Fin[n], np.float64], x: Arr[Fin[n], np.float64],
                t: Arr[Fin[1], np.float64], y: Arr[Fin[n], np.float64]):
    for i in Fin[n]:
        t[0] = 1.0 * i + 1.0
        y[i] = reduce_sum(W[i, j] * t[0] * x[j] for j in Fin[n])


@kernel
def sweep(W: Arr[Fin[n], Fin[n], np.float64], x: Arr[Fin[n], np.float64],
          y: Arr[Fin[n], np.float64]):
    for i in Fin[n]:
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n])
        x[i] = y[i] * 0.1


@kernel
def own_matrix(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    W: Arr[Fin[n], Fin[n], np.float64]
    for p in Fin[n]:
        for q in Fin[n]:
            W[p, q] = 1.0 * p
    for i in Fin[n]:
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n])


@pytest.mark.parametrize("parity", PARITIES)
def test_a_fold_reads_the_input_again_after_it_is_written(run, parity) -> None:
    a = _folding(parity)
    x = _matrix(2)[0]
    schedule = Schedule(twice_applied, target=run.target).fold_symmetric(
        "j", parity=parity, matrix=a
    )
    got = run(schedule, W=a, x=x, y=np.zeros(N))["y"]
    np.testing.assert_allclose(got, a @ (a @ x), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("parity", PARITIES)
def test_a_fold_refuses_an_input_its_own_nest_changes(parity) -> None:
    _refused(
        lambda: Schedule(sweep).fold_symmetric("j", parity=parity),
        "at i=0 writes x[0], read by",
        "at i=1, scheduled earlier",
    )


def test_a_fold_of_the_rows_refuses_a_cell_overwritten_per_row() -> None:
    from loopty import derive

    for step in (
        lambda: Schedule(scaled_rows).fold_symmetric("j"),
        lambda: derive(scaled_rows).fold_symmetric("j"),
    ):
        _refused(step, "at i=0 reads t[0], overwritten by")


@pytest.mark.parametrize("parity", PARITIES[1:])
def test_a_fold_of_the_columns_alone_keeps_the_rows_in_order(run, parity) -> None:
    a = _folding(parity)
    x = _matrix(2)[0]
    schedule = Schedule(scaled_rows, target=run.target).fold_symmetric(
        "j", parity=parity, matrix=a
    )
    got = run(schedule, W=a, x=x, t=np.zeros(1), y=np.zeros(N))["y"]
    np.testing.assert_allclose(
        got, (np.arange(N) + 1) * (a @ x), rtol=1e-12, atol=1e-12
    )


def test_a_fold_refuses_a_matrix_the_kernel_writes() -> None:
    with pytest.raises(IllegalCast, match="writes W, and the symmetry"):
        Schedule(own_matrix).fold_symmetric("j")


# }}}


# {{{ split_complex


@kernel
def times_in_place(a: Arr[Fin[n], C], x: Arr[Fin[n], C]):
    for i in Fin[n]:
        x[i] = x[i] * a[i]


@kernel
def add_times_in_place(a: Arr[Fin[n], C], x: Arr[Fin[n], C]):
    for i in Fin[n]:
        x[i] += x[i] * a[i]


@kernel
def add_in_place(a: Arr[Fin[n], C], x: Arr[Fin[n], C]):
    for i in Fin[n]:
        x[i] = x[i] + a[i]


@pytest.mark.parametrize(
    ("knl", "want", "statements"),
    [
        (times_in_place, lambda a, x: x * a, 3),
        (add_times_in_place, lambda a, x: x + x * a, 3),
        (add_in_place, lambda a, x: x + a, 2),
    ],
)
def test_split_complex_computes_both_parts_before_storing(
    run, knl, want, statements
) -> None:
    a = _matrix(3)[0] + 1j * _matrix(4)[0]
    x = _matrix(5)[0] + 1j * _matrix(6)[0]
    schedule = Schedule(knl, target=run.target).split_complex()
    # the new real part waits in an array of its own only where it has to
    assert len(schedule.term.stmts) == statements
    meta = schedule._split_complex_meta
    got = join_complex_outputs(
        run(schedule, **split_complex_args({"a": a, "x": x}, meta)), meta
    )["x"]
    np.testing.assert_allclose(got, want(a, x), rtol=1e-13)


# }}}


# {{{ rewrite(keep=)


@kernel
def tensor_apply(
    A: Arr[Fin[m], Fin[n], Real], B: Arr[Fin[n], Fin[m], Real],
    U: Arr[Fin[n], Fin[m], Real], Y: Arr[Fin[m], Fin[n], Real],
):
    for i in Fin[m]:
        for j in Fin[n]:
            Y[i, j] = reduce_sum(
                A[i, r] * B[j, s] * U[r, s] for r in Fin[n] for s in Fin[m]
            )


@kernel
def tensor_sweep(
    A: Arr[Fin[n], Fin[n], Real], B: Arr[Fin[n], Fin[n], Real],
    U: Arr[Fin[n], Fin[n], Real], Y: Arr[Fin[n], Fin[n], Real],
):
    for i in Fin[n]:
        for j in Fin[n]:
            Y[i, j] = reduce_sum(
                A[i, r] * B[j, s] * U[r, s] for r in Fin[n] for s in Fin[n]
            )
        U[0, i] = 0.5 * Y[i, 0]


def test_a_kept_sum_is_refused_where_the_nest_changes_what_it_reads() -> None:
    k = tensor_sweep
    _refused(
        lambda: Schedule(k).rewrite(k.Y, by=two_passes, keep=("V",)),
        "writes U[0, 0], read by",
        "scheduled earlier",
    )
    # without keep= the statement stays where it is
    assert "Y" in Schedule(k).rewrite(k.Y, by=two_passes).rewritten


def test_a_kept_sum_is_accepted_where_its_inputs_stay(run) -> None:
    k = tensor_apply
    a, b, u = _matrix(7), _matrix(8), _matrix(9)
    schedule = Schedule(k, target=run.target).rewrite(
        k.Y, by=two_passes, keep=("V",)
    )
    got = run(schedule, A=a, B=b, U=u, Y=np.zeros((N, N)))["Y"]
    np.testing.assert_allclose(got, a @ u @ b.T, rtol=1e-12)


# }}}
