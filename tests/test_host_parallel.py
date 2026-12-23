"""The C target's own concurrency: ``parallel``, ``simd`` and ``with_host_isa``.

loopy 2025.2's C code runs in one thread, for a generic processor. These
steps put a loop's iterations on OpenMP threads or in vector lanes, checked
as a work group axis is checked on a device (two iterations run in no order,
so a dependence between them is refused), and build for the host's own
instruction set where the kernel's types allow it.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, IllegalCast, Schedule, kernel, reduce_sum
from loopty.backends.executor import LoopyExecutor, emit_code

pytest.importorskip("loopy")


@kernel
def scaled_rows(
    A: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    s: Arr[Fin[m], Real],  # noqa: F821
    B: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    """Each row of A times its own factor: rows that share nothing."""
    for i, j in B.dom:
        B[i, j] = s[i] * A[i, j] + 1.0


@kernel
def spmv(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    col: Arr[Fin[n], Fin[cnt], Fin[m]],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """The sparse product: each row's sum in an accumulator of its own."""
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def running(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """A prefix sum: each step reads the one before."""
    for i in y.dom:
        if i == 0:
            y[i] = x[i]
        else:
            y[i] = y[i - 1] + x[i]


@kernel
def exact_copy(x: Arr[Fin[n], Real.exact], y: Arr[Fin[n], Real.exact]):  # noqa: F821
    for i in y.dom:
        y[i] = 2.0 * x[i] + 1.0


def sparse(rows: int = 40, columns: int = 30, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 6, rows)
    total = int(counts.sum())
    return {
        "cnt": counts,
        "col": Arr.ragged(
            counts, values=rng.integers(0, columns, total), dtype=np.int64
        ),
        "val": Arr.ragged(counts, values=rng.normal(size=total)),
        "x": rng.normal(size=columns),
        "y": np.zeros(rows),
    }


def test_parallel_rows_run_on_threads_and_agree() -> None:
    schedule = Schedule(scaled_rows).parallel(scaled_rows.i)
    code = emit_code(schedule)
    assert "#pragma omp parallel for" in code
    assert "-fopenmp" in schedule.kernel.default_entrypoint.options.build_options
    rng = np.random.default_rng(1)
    A, s = rng.normal(size=(37, 5)), rng.normal(size=37)
    inputs = {"A": Arr.from_numpy(A), "s": Arr.from_numpy(s), "B": Arr.zeros((37, 5))}
    fact = LoopyExecutor().differential(scaled_rows, schedule, inputs)
    assert fact.status is Status.TESTED, fact.provenance
    out = LoopyExecutor().run(schedule, A=A, s=s, B=np.zeros((37, 5)))["B"]
    assert np.array_equal(out, s[:, None] * A + 1.0)


def test_each_thread_keeps_its_own_accumulator() -> None:
    schedule = Schedule(spmv).parallel(spmv.r)
    code = emit_code(schedule)
    pragma = next(line for line in code.splitlines() if "omp parallel for" in line)
    assert "private(" in pragma and "acc" in pragma
    native = sparse()
    spmv(**native)
    out = LoopyExecutor().run(schedule, **sparse())["y"]
    assert np.array_equal(out, native["y"])


def test_a_dependence_between_iterations_is_refused_with_the_pair() -> None:
    with pytest.raises(IllegalCast) as caught:
        Schedule(running).parallel(running.i)
    message = str(caught.value)
    assert "parallel(running.i) illegal" in message
    assert "y[i - 1]" in message or "y[" in message


def test_a_sums_loop_is_refused() -> None:
    with pytest.raises(ValueError, match="loop of a sum"):
        Schedule(spmv).parallel(spmv.j)


def test_threads_are_the_c_targets() -> None:
    with pytest.raises(ValueError, match="on_groups"):
        Schedule(scaled_rows, target="opencl").parallel(scaled_rows.i)


def test_simd_lanes_on_the_inner_loop() -> None:
    schedule = Schedule(scaled_rows).simd(scaled_rows.j)
    code = emit_code(schedule)
    assert "#pragma omp simd" in code
    assert "-fopenmp-simd" in schedule.kernel.default_entrypoint.options.build_options
    with pytest.raises(IllegalCast):
        Schedule(running).simd(running.i)
    rng = np.random.default_rng(2)
    A, s = rng.normal(size=(6, 33)), rng.normal(size=6)
    out = LoopyExecutor().run(schedule, A=A, s=s, B=np.zeros((6, 33)))["B"]
    assert np.array_equal(out, s[:, None] * A + 1.0)


def test_threads_and_lanes_together() -> None:
    schedule = Schedule(scaled_rows).parallel(scaled_rows.i).simd(scaled_rows.j)
    code = emit_code(schedule)
    assert "#pragma omp parallel for" in code and "#pragma omp simd" in code
    rng = np.random.default_rng(3)
    A, s = rng.normal(size=(19, 9)), rng.normal(size=19)
    out = LoopyExecutor().run(schedule, A=A, s=s, B=np.zeros((19, 9)))["B"]
    assert np.array_equal(out, s[:, None] * A + 1.0)


def test_threads_inside_lanes_are_refused_before_the_compiler() -> None:
    # OpenMP allows no `parallel for` inside a `simd` loop, and the C compiler
    # refuses such code. The rows' loop is written first, so it is the outer
    # one: lanes on it and threads on the columns' loop put threads in lanes.
    schedule = Schedule(scaled_rows).simd(scaled_rows.i).parallel(scaled_rows.j)
    with pytest.raises(ValueError, match="runs on the host's threads inside") as caught:
        emit_code(schedule)
    assert "vector lanes" in str(caught.value) and "simd()" in str(caught.value)
    inputs = {"A": np.ones((4, 3)), "s": np.ones(4), "B": np.zeros((4, 3))}
    with pytest.raises(ValueError, match="runs on the host's threads inside"):
        LoopyExecutor().run(schedule, **inputs)


def test_a_compiled_call_keeps_the_threads_and_the_host_build() -> None:
    schedule = Schedule(scaled_rows).parallel(scaled_rows.i).with_host_isa()
    call = schedule.compiled()
    flags = call._kernel.default_entrypoint.options.build_options
    assert "-fopenmp" in flags and "-march=native" in flags
    rng = np.random.default_rng(5)
    A, s = rng.normal(size=(23, 7)), rng.normal(size=23)
    B = np.zeros((23, 7))
    call(A=A, s=s, B=B)
    # Contracted to a fused multiply-add where the host has one.
    np.testing.assert_allclose(B, s[:, None] * A + 1.0, rtol=1e-14, atol=1e-14)


def test_host_isa_build_keeps_exact_kernels_uncontracted() -> None:
    approx = Schedule(scaled_rows).with_host_isa()
    flags = approx.kernel.default_entrypoint.options.build_options
    assert "-march=native" in flags and "-ffp-contract=fast" in flags
    exact = Schedule(exact_copy).with_host_isa()
    flags = exact.kernel.default_entrypoint.options.build_options
    assert "-march=native" in flags and "-ffp-contract=off" in flags
    assert "-ffp-contract=fast" not in flags
    x = np.linspace(-1.0, 1.0, 11)
    out = LoopyExecutor().run(exact, x=x, y=np.zeros(11))["y"]
    assert np.array_equal(out, 2.0 * x + 1.0)
    rng = np.random.default_rng(4)
    A, s = rng.normal(size=(8, 8)), rng.normal(size=8)
    inputs = {"A": Arr.from_numpy(A), "s": Arr.from_numpy(s), "B": Arr.zeros((8, 8))}
    fact = LoopyExecutor().differential(scaled_rows, approx, inputs)
    assert fact.status is Status.TESTED, fact.provenance


def test_host_rounding_choice_is_replayable_and_reversible():
    base = Schedule(scaled_rows)
    separate = base.with_host_isa(contract=False)
    flags = separate.kernel.default_entrypoint.options.build_options
    assert "-ffp-contract=off" in flags and "-ffp-contract=fast" not in flags
    assert "FP_CONTRACT OFF" in emit_code(separate)
    assert separate.key != base.with_host_isa().key
    assert "contract=False" in separate.history[-1]
    fused = separate.with_host_isa(contract=True)
    assert "FP_CONTRACT OFF" not in emit_code(fused)
    options = fused.kernel.default_entrypoint.options
    assert "-ffp-contract=off" not in options.build_options
    with pytest.raises(ValueError, match="exact"):
        Schedule(exact_copy).with_host_isa(contract=True)
    with pytest.raises(TypeError, match="contract"):
        base.with_host_isa(contract="off")


def test_report_uses_actual_host_flags_and_private_arguments():
    import warnings

    from loopty.verify.artifact import vectorization_report

    s = Schedule(scaled_rows).simd(scaled_rows.j).with_host_isa(contract=False)
    args = dict(A=np.ones((3, 16)), s=np.ones(3), B=np.zeros((3, 16)))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", ".*Toolchain.copy.*", DeprecationWarning)
        report = vectorization_report(s, args)
    assert "-ffp-contract=off" in report.flags
    assert "scaled_rows" in report.source
    assert "kernel.c" in report.remarks
    assert not args["B"].any()
