"""A compiled call: built once, called on arrays where they are
(``loopty.backends.compiled``).

The first part runs on the C target, as CI does: a compiled call computes what
``LoopyExecutor.run`` computes on the examples, keeps its build between calls,
uses the caller's numpy arrays as they are, and refuses one it would have to
convert or copy, by name. The second part needs pyopencl and an OpenCL device,
and skips without them: device arrays in, outputs written in place, nothing
copied to the host, the caller's context used, and the argument contract
checked on the device with the host's messages.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Bool, Int, Nat, Real

from loopty import Arr, Distinct, Fin, Rows, Schedule, kernel, program, reduce_sum
from loopty.backends.executor import LoopyExecutor

pytest.importorskip("loopy")

ROOT = Path(__file__).resolve().parent.parent


def load(path: Path):
    """Import an example as a module of its own."""
    name = f"compiled_{path.parent.name}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


class _Example:
    """An example, imported the first time a test uses it.

    Not at collection: an example's kernels join the registry of every kernel
    defined when they are imported, whose order other test modules read.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._module = None

    def __getattr__(self, attribute: str):
        if attribute.startswith("_"):
            # what pytest asks of every name a test module binds
            raise AttributeError(attribute)
        if self._module is None:
            self._module = load(ROOT / "examples" / f"{self._name}.py")
        return getattr(self._module, attribute)


SPMV = _Example("spmv")
P2P = _Example("p2p")
L2P = _Example("l2p")
ASSEMBLY = _Example("assembly")


def copies(inputs: dict) -> dict:
    """Private copies of a call's arguments, for a run to write into."""
    return {
        name: value.copy() if isinstance(value, Arr | np.ndarray) else value
        for name, value in inputs.items()
    }


def as_read(call, inputs: dict, place=lambda array: array) -> dict:
    """``inputs`` as ``call`` reads them: its dtypes, contiguous, ragged as Rows.

    ``place`` puts each array where the call runs (on a device, for one).
    """
    out = {}
    for name, value in inputs.items():
        if isinstance(value, Arr) and value.is_ragged:
            values = np.ascontiguousarray(value.numpy(), dtype=call.dtypes[name])
            offsets = value.offsets.astype(call.offsets_dtypes[name])
            out[name] = Rows(place(values), offsets=place(offsets))
        elif isinstance(value, Arr | np.ndarray):
            array = value.numpy() if isinstance(value, Arr) else value
            out[name] = place(np.ascontiguousarray(array, dtype=call.dtypes[name]))
        else:
            out[name] = value
    return out


def flat(value) -> np.ndarray:
    """An output as numpy: a Rows' values, a device array's copy."""
    if isinstance(value, Rows):
        value = value.values
    if isinstance(value, Arr):
        value = value.numpy()
    return value.get() if hasattr(value, "get") else np.asarray(value)


def refusal(call, *args, **kwargs) -> str:
    """What ``call`` says when it refuses its arguments."""
    with pytest.raises((ValueError, TypeError)) as caught:
        call(*args, **kwargs)
    return str(caught.value)


# {{{ kernels of the checks


@kernel
def scatter(p: Arr[Fin[n], Distinct[Fin[n]]], x: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):  # noqa: F821
    for i in x.dom:
        y[p[i]] = x[i]


@kernel
def halves(x: Arr[Fin[n], Real], lo: Arr[Fin[n], Real], hi: Arr[Fin[n], Real]):  # noqa: F821
    for i in x.dom:
        lo[i] = 0.5 * x[i]
        hi[i] = 2.0 * x[i]


@kernel
def number(perm: Arr[Fin[n], Fin[n]]):  # noqa: F821
    """Write a permutation, off by one at the end: ``perm[n - 1]`` is ``n``."""
    for i in perm.dom:
        perm[i] = i + 1


@kernel
def gather(perm: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = x[perm[i]]


@program
def permuted(perm, x, y):
    number(perm)
    gather(perm, x, y)


@kernel
def truncate(u: Arr[Fin[n], Real], c: Arr[Fin[n], Nat]):  # noqa: F821
    """Every entry as a natural number, which drops its fraction."""
    for i in u.dom:
        c[i] = u[i]


@kernel
def count(c: Arr[Fin[n], Nat], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in c.dom:
        y[i] = 1.0 * c[i]


@program
def counted(u, c, y):
    truncate(u, c)
    count(c, y)


@kernel
def seed_last(a: Nat, off: Arr[Fin[n + 2], Nat]):  # noqa: F821
    """An ``off`` of one cell would make ``n`` -1, which no size is."""
    off[off.dom.size - 1] = a


@kernel
def kept(keep: Arr[Fin[n], Bool], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in x.dom:
        if keep[i]:
            y[i] = x[i]


@kernel
def row_sums(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    off: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Each row's sum, read through the offsets the kernel declares."""
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])


@kernel
def relabel(p: Arr[Fin[n], Fin[m]], y: Arr[Fin[n], Real]):  # noqa: F821
    """No argument gives ``m``, so only the width of ``p``'s storage bounds it."""
    for i in y.dom:
        y[i] = 1.0 * p[i]


# }}}


# {{{ the C target


#: Each case's schedule and inputs, made when a test asks for them.
C_CASES = {
    "spmv": lambda: (SPMV.rows_split, lambda: SPMV.example_inputs()["spmv"]),
    "p2p": lambda: (P2P.split_targets, P2P.scene),
    "l2p-fused": lambda: (L2P.fused, lambda: L2P.example_inputs()["l2p"]),
    "l2p-contracted": lambda: (
        L2P.contracted, lambda: L2P.example_inputs()["l2p"]
    ),
    "assembly": lambda: (
        ASSEMBLY.vectorized,
        lambda: ASSEMBLY.inputs_on(ASSEMBLY.square_mesh()),
    ),
}


@pytest.mark.parametrize("case", sorted(C_CASES))
def test_a_compiled_c_call_computes_what_run_computes(case) -> None:
    schedule, inputs = C_CASES[case]()
    want = LoopyExecutor().run(schedule, **copies(inputs()))
    call = schedule.compiled()
    args = as_read(call, inputs())
    got = call(**args)
    assert set(got) == set(want)
    for name, value in got.items():
        # the very array passed, written in place
        assert value is args[name]
        np.testing.assert_array_equal(
            flat(value).reshape(-1), np.asarray(want[name]).reshape(-1)
        )


@pytest.mark.parametrize("case", ["spmv", "l2p-contracted"])
def test_a_compiled_call_is_built_once(case, monkeypatch) -> None:
    import loopy as lp

    import loopty.backends.executor as executor_module

    schedule, inputs = C_CASES[case]()
    call = schedule.compiled()
    first = call(**as_read(call, inputs()))
    kept = {name: flat(value).copy() for name, value in first.items()}

    def rebuilt(*args, **kwargs):
        raise AssertionError("a compiled call lowered or built its kernel again")

    monkeypatch.setattr(executor_module, "_resolve", rebuilt)
    monkeypatch.setattr(lp.TranslationUnit, "executor", rebuilt)
    for _ in range(3):
        again = call(**as_read(call, inputs()))
        for name, value in again.items():
            np.testing.assert_array_equal(flat(value), kept[name])


def test_a_compiled_c_call_refuses_what_it_would_have_to_copy() -> None:
    call = SPMV.rows_split.compiled()
    good = as_read(call, SPMV.example_inputs()["spmv"])

    strided = dict(good, y=np.zeros(2 * good["y"].size)[::2])
    with pytest.raises(TypeError, match=r"argument y is strided"):
        call(**strided)

    single = dict(good, x=good["x"].astype(np.float32))
    with pytest.raises(TypeError, match=r"argument x holds float32, and the kernel "
                       r"reads x as float64"):
        call(**single)

    col = good["col"]
    narrow = dict(good, col=Rows(col.values.astype(np.int16), offsets=col.offsets))
    with pytest.raises(TypeError, match=r"col holds int16, and the kernel reads col "
                       r"as int32.*col\.astype\(np\.int32\)"):
        call(**narrow)

    offsets = dict(good, col=Rows(col.values, offsets=col.offsets.astype(np.int64)))
    with pytest.raises(TypeError, match=r"offsets of col are int64.*as int32"):
        call(**offsets)

    dense = dict(good, col=col.values)
    with pytest.raises(TypeError, match=r"col is ragged.*Rows\(values, offsets"):
        call(**dense)

    with pytest.raises(TypeError, match="spmv needs y"):
        call(**{name: value for name, value in good.items() if name != "y"})
    with pytest.raises(TypeError, match="no parameter z"):
        call(**good, z=1)


def test_a_compiled_c_call_checks_the_contract_in_the_hosts_words() -> None:
    inputs = SPMV.example_inputs()["spmv"]
    columns = inputs["col"].numpy().copy()
    columns[0] = 5  # x has five entries
    inputs["col"] = Arr(columns, inputs["col"].offsets)
    with pytest.raises(ValueError) as native:
        LoopyExecutor().run(SPMV.rows_split, **copies(inputs))
    call = SPMV.rows_split.compiled()
    with pytest.raises(ValueError) as compiled:
        call(**as_read(call, inputs))
    assert str(compiled.value) == str(native.value)
    assert "which is not a value of Fin(m)" in str(native.value)


def test_a_compiled_c_call_makes_the_hosts_shape_checks(monkeypatch) -> None:
    import loopty.ir.contract as contract

    # an off of one cell for Fin[n + 2] would make n -1
    host = refusal(
        contract.check_arguments,
        seed_last.arg_types,
        {"a": 1, "off": np.zeros(1, np.int64)},
    )
    call = Schedule(seed_last).compiled()
    assert refusal(call, a=1, off=np.zeros(1, call.dtypes["off"])) == host
    assert "which would make the size n -1" in host

    # A check of shapes added to the contract later reaches a compiled call
    # without a word about it: the two share one list of them.
    def added_later(types, supplied, sizes):
        raise ValueError("a shape check added later")

    monkeypatch.setattr(contract, "shape_checks", added_later)
    inputs = SPMV.example_inputs()["spmv"]
    host = refusal(LoopyExecutor().run, SPMV.rows_split, **copies(inputs))
    call = SPMV.rows_split.compiled()
    assert host == "a shape check added later"
    assert refusal(call, **as_read(call, inputs)) == host


def test_checking_once_checks_a_buffer_once_and_says_so() -> None:
    call = P2P.split_targets.compiled()
    args = as_read(call, P2P.scene())
    once = call.checking_once("lst")
    once(**args)
    once(**args)
    runs = once._contract.runs
    assert runs["lst"] == 1 and runs["contribution"] == 2
    # a new array for lst is checked again
    lst = args["lst"]
    once(**dict(args, lst=Rows(lst.values.copy(), offsets=lst.offsets)))
    assert runs["lst"] == 2
    rows = {line.split(":")[0]: line for line in once.contract}
    assert rows["lst"].endswith(
        "checked on first use of this buffer, assumed unchanged since (assumed)"
    )
    assert rows["contribution"].endswith("checked on the host at every call (tested)")
    statuses = {fact.statement.split(":")[0]: fact.status for fact in once.facts()}
    assert statuses["lst"] is Status.ASSUMED and statuses["cnt"] is Status.TESTED
    with pytest.raises(ValueError, match="x is not an argument of p2p whose values"):
        call.checking_once("x")


def test_checking_once_with_no_names_checks_every_argument_once() -> None:
    # l2p has a scalar, rscale, and three ragged arguments of one family
    call = L2P.contracted.compiled()
    args = as_read(call, L2P.example_inputs()["l2p"])
    once = call.checking_once()
    for _ in range(2):
        once(**args)
    assert dict(once._contract.runs) == {"cnt": 1, "tx": 1, "ty": 1, "pot": 1}
    assert all(line.endswith("(assumed)") for line in once.contract)


def test_run_and_a_native_call_refuse_a_compiled_calls_arguments() -> None:
    inputs = SPMV.example_inputs()["spmv"]
    call = SPMV.rows_split.compiled()
    rows = as_read(call, inputs)["col"]
    with pytest.raises(TypeError, match="col is a Rows, which a compiled call takes"):
        LoopyExecutor().run(SPMV.rows_split, **dict(copies(inputs), col=rows))
    with pytest.raises(TypeError, match="pass col.numpy()"):
        SPMV.spmv(**dict(copies(inputs), col=rows))
    host = rows.numpy()
    assert isinstance(host, Arr) and host.is_ragged
    np.testing.assert_array_equal(host.offsets, inputs["col"].offsets)


def test_a_c_call_and_a_queue_do_not_mix() -> None:
    with pytest.raises(TypeError, match="runs on the host, where no queue is needed"):
        SPMV.rows_split.compiled(object())
    with pytest.raises(ValueError, match="give the queue to an executor for target"):
        LoopyExecutor(target="c", queue=object())


def test_a_child_made_by_fork_makes_its_own_queue(monkeypatch) -> None:
    """A child of ``fork`` never runs on its parent's OpenCL context.

    A stand-in for pyopencl makes the queues, so that no OpenCL runtime is
    forked here.
    """
    import os
    import types
    import warnings

    import loopty.backends.executor as executor_module

    if not hasattr(os, "fork"):
        pytest.skip("no fork on this platform")
    made = []

    def create_some_context(interactive=False):
        made.append(os.getpid())
        return object()

    stand_in = types.SimpleNamespace(
        create_some_context=create_some_context,
        CommandQueue=lambda context: (os.getpid(), context),
    )
    monkeypatch.setitem(sys.modules, "pyopencl", stand_in)
    monkeypatch.setattr(executor_module, "_PROCESS_QUEUE", [])
    monkeypatch.setattr(executor_module, "_INHERITED_QUEUES", [])
    parent = executor_module.process_queue()
    assert executor_module.process_queue() is parent and made == [os.getpid()]

    read, write = os.pipe()
    with warnings.catch_warnings():
        # Python warns of a fork in a process with threads, which an OpenCL
        # runtime of an earlier test starts; the child runs none of them.
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        try:
            child = executor_module.process_queue()
            mine = child is not parent and child[0] == os.getpid()
            # the parent's is set aside, not released in the child
            kept = any(q is parent for _, q in executor_module._INHERITED_QUEUES)
            os.write(write, b"1" if mine and kept else b"0")
        finally:
            os._exit(0)
    os.close(write)
    answer = os.read(read, 1)
    os.close(read)
    os.waitpid(pid, 0)
    assert answer == b"1", "the child ran on its parent's queue"
    assert executor_module.process_queue() is parent and len(made) == 1


def test_a_checked_point_of_a_compiled_c_call_raises_runs_error() -> None:
    schedule = Schedule(permuted)
    with pytest.raises(ValueError) as native:
        LoopyExecutor().run(
            schedule, perm=Arr.zeros(4, dtype=np.int64), x=Arr.zeros(4), y=Arr.zeros(4)
        )
    call = schedule.compiled()
    perm = np.zeros(4, call.dtypes["perm"])
    y = np.zeros(4)
    with pytest.raises(ValueError) as compiled:
        call(perm=perm, x=np.zeros(4), y=y)
    assert str(compiled.value) == str(native.value)
    assert list(perm) == [1, 2, 3, 4] and not y.any()


# }}}


# {{{ an OpenCL device


@pytest.fixture(scope="module")
def queue():
    cl = pytest.importorskip("pyopencl")
    try:
        context = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001 - no platform, no device
        pytest.skip(f"no OpenCL device: {exc}")
    made = cl.CommandQueue(context)
    if not made.device.double_fp_config:
        pytest.skip("the OpenCL device lacks binary64")
    return made


def on(queue):
    import pyopencl.array as cla

    return lambda array: cla.to_device(queue, array)


@pytest.fixture
def p2p_on_device(queue):
    return Schedule(P2P.p2p, target="opencl").on_groups(P2P.p2p.t).compiled(queue)


def test_device_arrays_in_outputs_written_in_place(
    queue, p2p_on_device, monkeypatch
) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    import loopty.backends.executor as executor_module

    native = copies(P2P.scene())
    P2P.p2p(**native)
    args = as_read(p2p_on_device, P2P.scene(), on(queue))

    def never(*args, **kwargs):
        raise AssertionError("converted or copied to the host, or made a context")

    real_get = cla.Array.get

    def scalars_only(self, *args, **kwargs):
        # what a call reads back is a count or a flag, never an array
        assert self.size <= 1, "a compiled call copied an array to the host"
        return real_get(self, *args, **kwargs)

    monkeypatch.setattr(executor_module, "_as_numpy", never)
    monkeypatch.setattr(cl, "create_some_context", never)
    monkeypatch.setattr(cla.Array, "get", scalars_only)
    marker = cl.enqueue_marker(queue)
    got = p2p_on_device(wait_for=[marker], **args)
    assert isinstance(p2p_on_device.last_event, cl.Event)
    monkeypatch.undo()
    p2p_on_device.last_event.wait()
    assert got["pot"] is args["pot"] and got["contribution"] is args["contribution"]
    np.testing.assert_allclose(
        args["pot"].get(), native["pot"].numpy(), rtol=1e-13, atol=1e-13
    )


def test_run_uses_the_executors_queue(queue, monkeypatch) -> None:
    import pyopencl as cl

    def never(*args, **kwargs):
        raise AssertionError("made a context of its own")

    schedule = Schedule(P2P.p2p, target="opencl").on_groups(P2P.p2p.t)
    monkeypatch.setattr(cl, "create_some_context", never)
    out = LoopyExecutor(queue=queue).run(schedule, **P2P.scene())
    native = copies(P2P.scene())
    P2P.p2p(**native)
    np.testing.assert_allclose(
        out["pot"], native["pot"].numpy(), rtol=1e-13, atol=1e-13
    )


def test_runs_without_a_queue_share_one_context(queue, monkeypatch) -> None:
    import pyopencl as cl

    import loopty.backends.executor as executor_module

    made = []

    def counted(*args, **kwargs):
        made.append(1)
        return queue.context

    monkeypatch.setattr(executor_module, "_PROCESS_QUEUE", [])
    monkeypatch.setattr(cl, "create_some_context", counted)
    schedule = Schedule(P2P.p2p, target="opencl").on_groups(P2P.p2p.t)
    for _ in range(2):
        LoopyExecutor(target="opencl").run(schedule, **P2P.scene())
    assert len(made) == 1


def test_the_device_refuses_an_index_out_of_range_in_the_hosts_words(
    queue, p2p_on_device
) -> None:
    scene = P2P.scene()
    values = scene["lst"].numpy().copy()
    values[7] = len(scene["x"].numpy())
    scene["lst"] = Arr(values, scene["lst"].offsets)
    host = refusal(LoopyExecutor().run, P2P.split_targets, **copies(scene))
    device = refusal(p2p_on_device, **as_read(p2p_on_device, scene, on(queue)))
    assert device == host
    assert "which is not a value of Fin(n)" in host


def test_the_device_refuses_a_float_index_array_by_its_dtype(
    queue, p2p_on_device
) -> None:
    import pyopencl.array as cla

    args = as_read(p2p_on_device, P2P.scene(), on(queue))
    lst = args["lst"]
    floats = Rows(lst.values.astype(np.float64), offsets=lst.offsets)
    message = refusal(p2p_on_device, **dict(args, lst=floats))
    assert "lst holds float64" in message and "whole numbers" in message
    # the contract refuses it too, where an array of floats reaches it
    from loopty.backends.device_contract import CallContract

    contract = CallContract(dict(P2P.p2p.term.params), queue)
    from loopty.ir.contract import check_arguments

    with pytest.raises(ValueError, match="lst holds float64.*whole numbers"):
        check_arguments(
            dict(P2P.p2p.term.params), dict(args, lst=floats), checks=contract
        )
    assert isinstance(lst.values, cla.Array)


def test_the_device_refuses_rows_that_disagree_with_their_counts(
    queue, p2p_on_device
) -> None:
    scene = P2P.scene()
    counts = np.diff(scene["lst"].offsets)
    swapped = counts.copy()
    swapped[[0, 1]] = counts[[1, 0]]
    assert (swapped != counts).any()
    offsets = np.concatenate([[0], np.cumsum(swapped)])
    for name in ("lst", "contribution"):
        scene[name] = Arr(scene[name].numpy(), offsets)
    host = refusal(LoopyExecutor().run, P2P.split_targets, **copies(scene))
    device = refusal(p2p_on_device, **as_read(p2p_on_device, scene, on(queue)))
    assert device == host
    assert "has row counts" in host


def test_the_device_refuses_offsets_that_do_not_start_at_zero(
    queue, p2p_on_device
) -> None:
    scene = P2P.scene()
    offsets = scene["lst"].offsets.copy()
    offsets[0] = 1
    with pytest.raises(ValueError) as host:
        Arr(scene["lst"].numpy(), offsets)
    args = as_read(p2p_on_device, scene, on(queue))
    lst = args["lst"]
    shifted = on(queue)(offsets.astype(lst.offsets.dtype))
    device = refusal(
        p2p_on_device,
        **dict(
            args,
            lst=Rows(lst.values, offsets=shifted),
            contribution=Rows(args["contribution"].values, offsets=shifted),
        ),
    )
    assert device == str(host.value)


@pytest.mark.parametrize("fault", ["decreasing", "short"])
def test_the_device_refuses_offsets_out_of_order_or_short_of_the_values(
    queue, p2p_on_device, fault
) -> None:
    scene = P2P.scene()
    offsets = scene["lst"].offsets.copy()
    if fault == "decreasing":
        # every row holds its own target, so the second start is above the first
        offsets[[1, 2]] = offsets[[2, 1]]
    else:
        offsets[-1] -= 1
    with pytest.raises(ValueError) as host:
        Arr(scene["lst"].numpy(), offsets)
    args = as_read(p2p_on_device, scene, on(queue))
    bad = on(queue)(offsets.astype(args["lst"].offsets.dtype))
    device = refusal(
        p2p_on_device,
        **dict(
            args,
            lst=Rows(args["lst"].values, offsets=bad),
            contribution=Rows(args["contribution"].values, offsets=bad),
        ),
    )
    assert device == str(host.value)
    assert ("non-decreasing" if fault == "decreasing" else "offsets end at") in device


def test_the_device_refuses_two_layouts_of_one_family_in_the_hosts_words(
    queue, p2p_on_device
) -> None:
    """Two ragged arguments of one counts family hold one layout.

    Where the counts judge each argument, a second layout disagrees with them
    first. They do not where a program writes the counts before it reads the
    rows (the contract's ``deferred_counts``), and the two layouts are then
    compared with each other.
    """
    from loopty.backends.device_contract import CallContract
    from loopty.ir.contract import check_arguments

    scene = P2P.scene()
    lengths = np.diff(scene["lst"].offsets)
    lengths[[0, 1]] = lengths[[1, 0]]
    other = np.concatenate([[0], np.cumsum(lengths)])
    assert (other != scene["lst"].offsets).any()
    scene["contribution"] = Arr(scene["contribution"].numpy(), other)
    types = dict(P2P.p2p.term.params)
    host = refusal(check_arguments, types, copies(scene), deferred_counts=("cnt",))
    device = refusal(
        check_arguments,
        types,
        as_read(p2p_on_device, scene, on(queue)),
        deferred_counts=("cnt",),
        checks=CallContract(types, queue),
    )
    assert device == host
    assert "lst and contribution are both laid out over the counts family" in host


def test_the_device_refuses_offsets_that_are_not_the_rows_own(queue) -> None:
    call = Schedule(row_sums, target="opencl").on_groups(row_sums.r).compiled(queue)
    inputs = {
        "cnt": np.array([2, 1, 3]),
        "off": np.array([0, 1, 3, 6]),  # val's own are [0, 2, 3, 6]
        "val": Arr.ragged([2, 1, 3], values=np.arange(6.0)),
        "y": np.zeros(3),
    }
    host = refusal(LoopyExecutor().run, row_sums, **copies(inputs))
    device = refusal(call, **as_read(call, inputs, on(queue)))
    assert device == host
    assert "the offsets argument off holds [0, 1, 3, 6]" in host


def test_the_device_refuses_a_truth_value_other_than_0_or_1(queue) -> None:
    call = Schedule(kept, target="opencl").on_groups(kept.i).compiled(queue)
    inputs = {
        "keep": np.array([1, 2, 0], np.int8),
        "x": np.arange(3.0),
        "y": np.zeros(3),
    }
    host = refusal(LoopyExecutor().run, kept, **copies(inputs))
    device = refusal(call, **as_read(call, inputs, on(queue)))
    assert device == host
    assert "keep[1] is 2, which is not a value of Bool" in host


def test_the_device_refuses_a_negative_natural_number(queue) -> None:
    call = Schedule(count, target="opencl").on_groups(count.i).compiled(queue)
    inputs = {"c": np.array([1, -2, 0]), "y": np.zeros(3)}
    host = refusal(LoopyExecutor().run, count, **copies(inputs))
    device = refusal(call, **as_read(call, inputs, on(queue)))
    assert device == host
    assert "c[1] is -2, which is not a value of Nat" in host


def test_the_device_refuses_an_index_wider_than_32_bits(queue) -> None:
    """An index array held in 64 bits holds a ``Fin[m]`` the 32-bit one cannot.

    A compiled call takes such an array where a program checks it between two
    calls; nothing bounds ``m`` here, so the width is the check that refuses.
    """
    import pyopencl.array as cla

    from loopty.backends.device_contract import CallContract
    from loopty.ir.contract import check_arguments

    p = np.array([0, 2**31 + 5, 1])
    types = relabel.arg_types
    host = refusal(check_arguments, types, {"p": p, "y": np.zeros(3)})
    device = refusal(
        check_arguments,
        types,
        {"p": cla.to_device(queue, p), "y": cla.zeros(queue, 3, np.float64)},
        checks=CallContract(types, queue),
    )
    assert device == host
    assert "p[1] is 2147483653" in host and "32-bit integers" in host


def test_the_device_makes_the_hosts_shape_checks(
    queue, p2p_on_device, monkeypatch
) -> None:
    import pyopencl.array as cla

    import loopty.ir.contract as contract

    call = Schedule(seed_last, target="opencl").compiled(queue)
    host = refusal(
        contract.check_arguments,
        seed_last.arg_types,
        {"a": 1, "off": np.zeros(1, np.int64)},
    )
    device = refusal(call, a=1, off=cla.zeros(queue, 1, call.dtypes["off"]))
    assert device == host
    assert "which would make the size n -1" in host

    def added_later(types, supplied, sizes):
        raise ValueError("a shape check added later")

    monkeypatch.setattr(contract, "shape_checks", added_later)
    args = as_read(p2p_on_device, P2P.scene(), on(queue))
    assert refusal(p2p_on_device, **args) == "a shape check added later"


def test_the_device_refuses_a_repeated_distinct_index(queue) -> None:
    schedule = Schedule(scatter, target="opencl").on_groups(scatter.i)
    call = schedule.compiled(queue)
    inputs = {
        "p": np.array([2, 0, 2]), "x": np.arange(3), "y": np.zeros(3, np.int64)
    }
    host = refusal(LoopyExecutor().run, scatter, **copies(inputs))
    device = refusal(call, **as_read(call, inputs, on(queue)))
    assert device == host
    assert "index 2 occurs in more than one cell" in host
    good = as_read(call, dict(inputs, p=np.array([2, 0, 1])), on(queue))
    call(**good)
    np.testing.assert_array_equal(good["y"].get(), [1, 2, 0])


def test_the_device_refuses_two_outputs_in_one_buffer(queue) -> None:
    import pyopencl.array as cla

    call = Schedule(halves, target="opencl").on_groups(halves.i).compiled(queue)
    x = np.arange(4.0)
    shared = np.zeros(4)
    host = refusal(LoopyExecutor().run, halves, x=x, lo=shared, hi=shared)
    out = cla.zeros(queue, 4, np.float64)
    device = refusal(call, x=cla.to_device(queue, x), lo=out, hi=out)
    assert device == host
    assert "the arguments lo and hi share storage" in host
    # two views of one buffer that overlap are still refused
    both = cla.zeros(queue, 8, np.float64)
    overlap = refusal(call, x=cla.to_device(queue, x), lo=both[:4], hi=both[2:6])
    assert "the arguments lo and hi share storage" in overlap
    # two views of one buffer that do not overlap are disjoint buffers and run zero-copy
    lo, hi = both[:4], both[4:]
    assert hi.offset == 32
    got = call(x=cla.to_device(queue, x), lo=lo, hi=hi)
    assert got["lo"] is lo and got["hi"] is hi
    np.testing.assert_allclose(both.get(), [0.0, 0.5, 1.0, 1.5, 0.0, 2.0, 4.0, 6.0])


def test_a_checked_point_on_the_device_raises_runs_error(queue) -> None:
    import pyopencl.array as cla

    # count's contract checks that c holds naturals, and truncate wrote it, so
    # the program checks c between the calls; -2.5 truncates to -2
    u = np.array([1.5, -2.5, 0.25])
    schedule = Schedule(counted, target="opencl")
    c, y = Arr.zeros(3, dtype=np.int64), Arr.zeros(3)
    host = refusal(LoopyExecutor(queue=queue).run, schedule, u=u, c=c, y=y)
    assert "stops before count" in host
    call = schedule.compiled(queue)
    c_d = cla.zeros(queue, 3, call.dtypes["c"])
    y_d = cla.zeros(queue, 3, np.float64)
    device = refusal(call, u=cla.to_device(queue, u), c=c_d, y=y_d)
    assert device == host
    # what truncate wrote is where the caller looks; count never ran
    assert list(c_d.get()) == list(c.numpy()) == [1, -2, 0]
    assert not y_d.get().any()
    # c still holds what the failed call wrote, which count's contract refuses
    assert "c[1] is -2, which is not a value of Nat" in refusal(
        call, u=cla.to_device(queue, u), c=c_d, y=y_d
    )
    c_d.fill(0)
    call(u=cla.to_device(queue, np.abs(u)), c=c_d, y=y_d)
    assert list(y_d.get()) == [1.0, 2.0, 0.0]


def test_a_device_call_refuses_where_values_decide_its_safety(queue) -> None:
    """permuted's later call reads through what its earlier call wrote.

    Natively the body is run on the arguments to see that no access leaves
    its array before the program's checked point; on the host a compiled call
    does the same, and on a device it would have to copy them there.
    """
    import pyopencl.array as cla

    call = Schedule(permuted, target="opencl").compiled(queue)
    message = refusal(
        call,
        perm=cla.zeros(queue, 4, call.dtypes["perm"]),
        x=cla.zeros(queue, 4, np.float64),
        y=cla.zeros(queue, 4, np.float64),
    )
    assert "whose safety its argument values decide" in message
    assert "LoopyExecutor(queue=queue).run" in message


def test_checking_once_on_the_device(queue, p2p_on_device) -> None:
    args = as_read(p2p_on_device, P2P.scene(), on(queue))
    once = p2p_on_device.checking_once("lst", "cnt")
    for _ in range(3):
        once(**args)
    runs = once._contract.runs
    assert runs["lst"] == 1 and runs["cnt"] == 1 and runs["contribution"] == 3
    lst = args["lst"]
    once(**dict(args, lst=Rows(lst.values.copy(), offsets=lst.offsets)))
    assert runs["lst"] == 2
    rows = {line.split(":")[0]: line for line in once.contract}
    assert rows["lst"] == (
        "lst: rows laid out by its offsets, rows as long as cnt says, in bounds, "
        "checked on first use of this buffer, assumed unchanged since (assumed)"
    )
    assert rows["contribution"].endswith(
        "checked on the device at every call (tested)"
    )


def test_the_compiled_call_agrees_with_plain_loopy_on_p2p(
    queue, p2p_on_device
) -> None:
    """The same loops written in loopy by hand, on the same device arrays."""
    import loopy as lp

    knl = lp.make_kernel(
        ["{ [t] : 0 <= t < n }", "{ [j] : start <= j < stop }"],
        """
        for t
            <> start = off[t]
            <> stop = off[t + 1]
            <> acc = 0.0 {id=init}
            for j
                <> s = lst[j]
                <> dx = x[t] - x[s]
                <> dy = y[t] - y[s]
                <> term = q[s] * (1.0 / sqrt(dx * dx + dy * dy)) if s != t else 0.0
                acc = acc + term {id=add, dep=init}
            end
            pot[t] = acc {dep=add}
        end
        """,
        [
            lp.GlobalArg("off", np.int32, shape=("n + 1",)),
            lp.GlobalArg("lst", np.int32, shape=("nvalues",)),
            lp.GlobalArg("x,y,q,pot", np.float64, shape=("n",)),
            lp.ValueArg("n, nvalues", np.int32),
        ],
        target=lp.PyOpenCLTarget(),
        name="p2p_by_hand",
        lang_version=(2018, 2),
    )
    knl = lp.tag_inames(knl, {"t": "g.0"})
    args = as_read(p2p_on_device, P2P.scene(), on(queue))
    p2p_on_device(**args)
    pot = args["pot"].get()
    hand = args["pot"].copy()
    hand.fill(0)
    knl.executor(queue.context)(
        queue, off=args["lst"].offsets, lst=args["lst"].values, x=args["x"],
        y=args["y"], q=args["q"], pot=hand, nvalues=args["lst"].values.size,
    )
    np.testing.assert_allclose(pot, hand.get(), rtol=1e-13, atol=1e-13)
    native = copies(P2P.scene())
    P2P.p2p(**native)
    np.testing.assert_allclose(pot, native["pot"].numpy(), rtol=1e-13, atol=1e-13)


def test_l2p_on_the_device_agrees_with_run(queue) -> None:
    schedule = L2P.on_a_gpu
    inputs = L2P.example_inputs()["l2p"]
    want = LoopyExecutor(queue=queue).run(schedule, **copies(inputs))
    call = schedule.compiled(queue)
    args = as_read(call, inputs, on(queue))
    call(**args)
    np.testing.assert_allclose(
        args["pot"].values.get(), np.asarray(want["pot"]).reshape(-1),
        rtol=1e-13, atol=1e-13,
    )


def test_a_device_call_needs_its_queue_and_its_device_arrays(queue) -> None:
    schedule = Schedule(P2P.p2p, target="opencl").on_groups(P2P.p2p.t)
    with pytest.raises(TypeError, match=r"compiled\(queue\)"):
        schedule.compiled()
    call = schedule.compiled(queue)
    host = as_read(call, P2P.scene())
    assert "pyopencl.array.to_device(queue, cnt)" in refusal(call, **host)


def test_only_pocl_on_a_cpu_is_tried_for_known_faults(monkeypatch) -> None:
    cl = pytest.importorskip("pyopencl")
    from types import SimpleNamespace

    from loopty.backends import executor, known_faults

    tried = []

    def examine(device):
        tried.append(device.title)
        return ("a finding",)

    monkeypatch.setattr(known_faults, "examine_opencl_device", examine)
    monkeypatch.setattr(executor, "_DEVICE_FAULTS", {})

    def faults(runtime: str, kind: int) -> tuple:
        platform = SimpleNamespace(name=runtime, version="OpenCL 3.0 PoCL 7.2  Linux")
        device = SimpleNamespace(
            type=kind, platform=platform, name="x", driver_version="1",
            int_ptr=(runtime, kind), extensions="cl_khr_fp64",
        )
        platform.get_devices = lambda: [device]
        monkeypatch.setattr(cl, "get_platforms", lambda: [platform])
        return executor._device_faults(device)[1]

    pocl = "Portable Computing Language"
    cpu, gpu = cl.device_type.CPU, cl.device_type.GPU
    assert faults(pocl, cpu) == ("a finding",)
    assert faults(pocl, gpu) == ()
    assert faults("Intel(R) OpenCL", cpu) == ()
    assert tried == ["PoCL 7.2, CPU"]


# }}}
