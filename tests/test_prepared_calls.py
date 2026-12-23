"""A compiled host call checks once what it need not check again.

An ordinary call whose arguments are numpy arrays and numbers whose values
the contract does not check passes its checks on what its layout key holds
(addresses, shapes, strides, dtypes, writability, numbers), so a call with
the key of the last one that passed skips them. :meth:`Compiled.prepare`
checks a call once and returns one that runs the kernel alone.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

import loopty.backends.compiled as compiled_module
from loopty import Arr, Fin, Schedule, kernel

pytest.importorskip("loopy")


@kernel
def axpy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):  # noqa: F821
    for i in z.dom:
        z[i] = 2.0 * x[i] + y[i]


@kernel
def gather(
    idx: Arr[Fin[k], Fin[n]],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[k], Real],  # noqa: F821
):
    for f in y.dom:
        y[f] = x[idx[f]]


@kernel
def gather_wider(
    idx: Arr[Fin[k], Fin[300]],  # noqa: F821
    x: Arr[Fin[240], Real],  # noqa: F821
    y: Arr[Fin[k], Real],  # noqa: F821
):
    for f in y.dom:
        y[f] = x[idx[f]]


@pytest.fixture
def counted(monkeypatch):
    import loopty.ir.contract as contract

    calls = []
    real = contract.check_arguments

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(contract, "check_arguments", counting)
    return calls


def test_a_repeated_call_on_the_same_arrays_is_checked_once(counted) -> None:
    call = Schedule(axpy).compiled()
    x, y, z = np.arange(8.0), np.ones(8), np.zeros(8)
    for step in range(4):
        x[:] = step
        call(x=x, y=y, z=z)
        assert np.array_equal(z, 2.0 * x + y)
    assert len(counted) == 1


def test_another_array_is_checked_again(counted) -> None:
    call = Schedule(axpy).compiled()
    x, y, z = np.arange(8.0), np.ones(8), np.zeros(8)
    call(x=x, y=y, z=z)
    call(x=x, y=y, z=z)
    other = np.zeros(8)
    call(x=x, y=y, z=other)
    assert len(counted) == 2
    with pytest.raises(ValueError):
        call(x=np.arange(5.0), y=y, z=z)
    with pytest.raises(ValueError):
        call(x=np.arange(5.0), y=y, z=z)
    assert len(counted) == 4


def test_storage_an_output_shares_is_still_refused() -> None:
    call = Schedule(axpy).compiled()
    x, y, z = np.arange(8.0), np.ones(8), np.zeros(8)
    call(x=x, y=y, z=z)
    with pytest.raises(ValueError):
        call(x=z, y=y, z=z)
    with pytest.raises(ValueError):
        call(x=z, y=y, z=z)


def test_an_index_array_is_checked_at_every_call(counted) -> None:
    call = Schedule(gather).compiled()
    idx = np.array([0, 3, 2], dtype=call.dtypes["idx"])
    x, y = np.arange(4.0), np.zeros(3)
    call(idx=idx, x=x, y=y)
    assert np.array_equal(y, x[idx])
    idx[1] = 7
    with pytest.raises(ValueError):
        call(idx=idx, x=x, y=y)
    assert len(counted) == 2


def test_a_prepared_call_runs_the_kernel_alone(counted) -> None:
    call = Schedule(axpy).compiled()
    x, y, z = np.arange(8.0), np.ones(8), np.zeros(8)
    step = call.prepare(x=x, y=y, z=z)
    assert isinstance(step, compiled_module.Prepared)
    assert not hasattr(step, "run")
    assert np.array_equal(z, 2.0 * x + y)
    checked = len(counted)
    for k in range(5):
        x[:] = np.arange(8.0) * k
        out = step()
        assert out["z"] is z
        assert np.array_equal(z, 2.0 * x + y)
    assert len(counted) == checked
    assert "prepared" in repr(step)


def test_a_prepared_gather_reads_its_index_array_once(counted) -> None:
    call = Schedule(gather).compiled()
    idx = np.array([0, 3, 2], dtype=call.dtypes["idx"])
    x, y = np.arange(4.0), np.zeros(3)
    step = call.prepare(idx=idx, x=x, y=y)
    x[:] = [10.0, 11.0, 12.0, 13.0]
    step()
    assert np.array_equal(y, x[idx])
    assert len(counted) == 1


def test_a_prepared_call_is_checked_when_it_is_made() -> None:
    call = Schedule(gather).compiled()
    idx = np.array([0, 9], dtype=call.dtypes["idx"])
    with pytest.raises(ValueError):
        call.prepare(idx=idx, x=np.arange(4.0), y=np.zeros(2))


def test_a_call_whose_safety_the_values_decide_is_not_prepared() -> None:
    call = Schedule(gather_wider).compiled()
    idx = np.arange(4, dtype=call.dtypes["idx"])
    with pytest.raises(ValueError, match="ordinary call"):
        call.prepare(idx=idx, x=np.arange(240.0), y=np.zeros(4))


def test_prepared_host_binding_checks_layout_before_reusing_pointers():
    x, y, z = np.arange(4.0), np.ones(4), np.zeros(4)
    step = Schedule(axpy).compiled().prepare(x=x, y=y, z=z)
    assert step._bound is not None
    x[:] = 5
    step()
    np.testing.assert_array_equal(z, np.full(4, 11.0))
    z.flags.writeable = False
    with pytest.raises(ValueError, match="prepare again"):
        step()


def test_prepared_empty_arrays_fall_back_to_executor():
    x, y, z = (np.zeros(0) for _ in range(3))
    step = Schedule(axpy).compiled().prepare(x=x, y=y, z=z)
    assert step._bound is None
    assert step()["z"] is z


def test_prepared_readonly_input_and_changed_shape():
    x, y, z = np.arange(4.0), np.ones(4), np.zeros(4)
    x.flags.writeable = False
    step = Schedule(axpy).compiled().prepare(x=x, y=y, z=z)
    assert step._bound is not None
    y[:] = 4
    step()
    np.testing.assert_array_equal(z, 2 * x + y)
    y.resize((2, 2))
    with pytest.raises(ValueError, match="prepare again"):
        step()


@pytest.mark.filterwarnings(
    "ignore:Setting the dtype on a NumPy array:DeprecationWarning"
)
def test_plain_binding_checks_every_array_before_writing():
    x, y, z = np.arange(5.0), np.ones(5), np.zeros(5)
    run = Schedule(axpy).compiled().prepare(x=x, y=y, z=z)
    z.fill(-1)
    x.flags.writeable = False
    with pytest.raises(ValueError, match="prepare again"):
        run()
    x.flags.writeable = True
    # A different type of the same item size keeps the address and shape.
    y.dtype = np.int64
    with pytest.raises(ValueError, match="prepare again"):
        run()
    y.dtype = np.float64
    np.testing.assert_array_equal(z, np.full(5, -1))
    run()
    np.testing.assert_array_equal(z, 2 * x + y)


def test_nonempty_checks_and_heap_run_even_on_bound_path():
    flag = np.ones(1, dtype=np.int32)
    heap = np.ones(1)

    def bound():
        assert heap[0] == flag[0] == 0
        heap[0] = flag[0] = 1

    run = compiled_module.Prepared(
        "guarded",
        None,
        {"temp": heap},
        {"bad": flag},
        {"bad": "checked point failed"},
        ("temp",),
        {},
        (None,) * 4,
    )
    run._bound = bound
    for _ in range(2):
        with pytest.raises(ValueError, match="checked point failed"):
            run()
