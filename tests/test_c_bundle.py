"""``compile_c_bundle``: many schedules in one library, each as with ``compile_c()``."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

import numpy as np
import pytest

from loopty import (
    Arr,
    Complex,
    Const,
    Fin,
    Int,
    Ragged,
    Real,
    Rows,
    Schedule,
    compile_c_bundle,
    dims,
    kernel,
    reduce_sum,
    table,
)
from loopty.backends import native_c
from loopty.verify.read_back import read_back

pytestmark = pytest.mark.skipif(
    not native_c.native_c_available(), reason="needs a C compiler"
)

n, m, size = dims("n m size")
rows = Ragged("rows")
FIRST = table([1.0, 2.0, 4.0])


# {{{ kernels that would meet in one file: tables, helpers and names of one spelling


@kernel
def tabled(y: Annotated[Arr, Fin[n], Real], k: Annotated[Arr, Fin[n], Fin[3]]):
    for i in y.dom:
        y[i] = FIRST[k[i]] + (i // 3)


def another_tabled():
    FIRST = table([10.0, 20.0, 40.0])

    @kernel
    def tabled(y: Annotated[Arr, Fin[n], Real], k: Annotated[Arr, Fin[n], Fin[3]]):
        for i in y.dom:
            y[i] = FIRST[k[i]] - (i % 5)

    return tabled


@kernel
def turned(
    z: Complex, x: Annotated[Arr, Fin[n], Complex], y: Annotated[Arr, Fin[n], Complex]
):
    for i in y.dom:
        y[i] = z * x[i]


@kernel
def row_sums(v: Annotated[Arr, Fin[n], rows, Real], y: Annotated[Arr, Fin[n], Real]):
    for r in y.dom:
        y[r] = reduce_sum(v[r, j] for j in v.dom[r])


@kernel
def counted(x: Annotated[Arr, Fin[n], Int], y: Annotated[Arr, Fin[n], Int]):
    for i in y.dom:
        y[i] = 3 * x[i] + i


@kernel
def sized(
    x: Annotated[Arr, Fin[n], Fin[size], Real],
    y: Annotated[Arr, Fin[n], Real],
    *,
    size: Const[int] = 4,
):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])


@kernel
def left_over(x: Annotated[Arr, Fin[n], Real], y: Annotated[Arr, Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i] * x[i] - y[i]


def schedules() -> dict[str, Schedule]:
    return {
        "tabled": Schedule(tabled),
        "other": Schedule(another_tabled()),
        "turned": Schedule(turned),
        "rows": Schedule(row_sums),
        "counted": Schedule(counted),
        "threads": Schedule(counted).parallel(counted.i),
        "four": Schedule(sized).split(sized.i, 3),
        "nine": Schedule(sized.specialize(size=9)),
    }


def arguments(name: str, count: int) -> dict:
    rng = np.random.default_rng(count)
    if name in ("tabled", "other"):
        return {"y": np.zeros(count), "k": rng.integers(0, 3, count)}
    if name == "turned":
        x = rng.random(count) + 1j * rng.random(count)
        return {"z": 0.5 - 2j, "x": x, "y": np.zeros(count, complex)}
    if name == "rows":
        offsets = np.concatenate([[0], np.cumsum(rng.integers(0, 4, count))])
        values = rng.random(offsets[-1])
        return {"v": Rows(values, offsets=offsets), "y": np.zeros(count)}
    if name in ("counted", "threads"):
        return {"x": rng.integers(-9, 9, count), "y": np.zeros(count, np.int64)}
    return {
        "x": rng.random((count, {"four": 4, "nine": 9}[name])), "y": np.zeros(count)
    }


# }}}


@pytest.fixture
def fresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An empty cache on disk; called, it gives a process that has loaded nothing."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("LOOPTY_CROSS_CHECK", raising=False)

    def another_process() -> None:
        monkeypatch.setattr(native_c, "_LOADED_LIB_CACHE", {})

    another_process()
    native_c.probe_c_compiler()
    return another_process


@pytest.fixture
def commands(fresh, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The compilers started from here on."""
    seen: list[list[str]] = []
    run = subprocess.run

    def logged(command, *args, **options):
        seen.append(list(command))
        return run(command, *args, **options)

    Schedule(counted).compile_c(opt_level=0)  # examines the compiler
    monkeypatch.setattr(native_c.subprocess, "run", logged)
    return seen


def other_processes(count: int, tmp_path: Path) -> list[str]:
    """What ``count`` processes compute at once, and the library they use."""
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent(f"""
        import sys
        sys.path[:0] = [{str(Path(__file__).parent)!r}, *{sys.path!r}]
        from test_c_bundle import arguments, compile_c_bundle, schedules
        bundle = compile_c_bundle(schedules(), jobs=1)
        given = arguments("nine", 7)
        bundle["nine"](**given)
        print(given["y"].tobytes().hex(), bundle["nine"].so_path)
    """))
    running = [
        subprocess.Popen(
            [sys.executable, str(probe)], stdout=subprocess.PIPE, text=True
        )
        for _ in range(count)
    ]
    said = [process.communicate(timeout=180)[0] for process in running]
    assert [process.returncode for process in running] == [0] * count
    return said


# {{{ a handle is what compile_c() gives


def test_every_handle_is_as_alone(fresh) -> None:
    bundle = compile_c_bundle(schedules())
    fresh()
    assert list(bundle) == list(schedules())
    assert len({handle.so_path for handle in bundle.values()}) == 1
    for name, schedule in schedules().items():
        ours, alone = bundle[name], schedule.compile_c()
        assert ours.so_path != alone.so_path
        for what in (
            "name", "c_source", "c_params", "compile_flags", "startup", "basis",
        ):
            assert getattr(ours, what) == getattr(alone, what), (name, what)
        assert ours.contract.types == alone.contract.types
        assert ours.contract.once == alone.contract.once
        assert read_back(schedule, ours.c_source).verdict == (
            read_back(schedule, alone.c_source).verdict
        )
        for count in (0, 1, 7, 64):
            first, second = arguments(name, count), arguments(name, count)
            ours(**first)
            alone(**second)
            assert first["y"].tobytes() == second["y"].tobytes(), (name, count)


def test_a_handle_binds_and_refuses_as_alone(fresh) -> None:
    bundle = compile_c_bundle(schedules())
    outside = {"y": np.zeros(2), "k": np.array([0, 3])}
    with pytest.raises(ValueError, match=r"k\[1\] is 3"):
        bundle["tabled"](**outside)
    with pytest.raises(ValueError, match=r"states 4 \(with size=4\)"):
        bundle["four"](x=np.zeros((2, 9)), y=np.zeros(2))
    given = arguments("four", 5)
    step = bundle["four"].bind(**given)
    given["x"][:] = 2
    step()
    assert (given["y"] == 8).all()
    with pytest.raises(TypeError, match="compiled with size=9"):
        bundle["nine"](x=np.zeros((2, 9)), y=np.zeros(2), size=4)


def test_a_kernel_named_like_a_function_of_the_math_library(fresh) -> None:
    from loopty import math

    def cos_user():
        @kernel
        def waves(x: Annotated[Arr, Fin[n], Real], y: Annotated[Arr, Fin[n], Real]):
            for i in y.dom:
                y[i] = math.cos(x[i])

        return waves

    def named_cos():
        @kernel
        def cos(x: Annotated[Arr, Fin[n], Real], y: Annotated[Arr, Fin[n], Real]):
            for i in y.dom:
                y[i] = 2.0 * x[i]

        return cos

    bundle = compile_c_bundle([Schedule(named_cos()), Schedule(cos_user())])
    x = np.linspace(0, 1, 5)
    doubled, waved = np.zeros(5), np.zeros(5)
    bundle["cos"](x=x, y=doubled)
    bundle["waves"](x=x, y=waved)
    np.testing.assert_array_equal(doubled, 2 * x)
    np.testing.assert_allclose(waved, np.cos(x), rtol=1e-15)


# }}}


# {{{ each kernel has its own flags


def test_no_flag_of_one_kernel_reaches_another(commands) -> None:
    once = Schedule(left_over).with_host_isa(contract=True)
    twice = Schedule(left_over).with_host_isa(contract=False)
    bundle = compile_c_bundle({"once": once, "twice": twice, **schedules()})
    *units, link = commands
    assert "-c" not in link and not any("fast" in f or "-march" in f for f in link)
    assert len(units) == 10
    built_with = {}
    for command in units:
        text = next(word for word in command if word.endswith(".c"))
        built_with[text.split("_", 2)[1]] = command
    for name, handle in bundle.items():
        key = handle._c_fn.__name__.removeprefix("__loopty_abi_").split("_", 2)[1]
        flags = [f for f in handle.compile_flags if f != "-shared"]
        assert built_with[key][1 : 1 + len(flags)] == flags, name
    assert "-ffp-contract=fast" in bundle["once"].compile_flags
    assert "-ffp-contract=off" in bundle["twice"].compile_flags
    assert "-fopenmp" in bundle["threads"].compile_flags
    assert "-fopenmp" not in bundle["counted"].compile_flags
    # x * x rounds, and only a fused multiply and add sees by how much.
    x = np.full(9, 1 + 2.0**-30)
    y = x * x
    bundle["twice"](x=x, y=y)
    assert not y.any()


# }}}


# {{{ one build, kept


def test_a_second_process_builds_nothing(commands, fresh) -> None:
    first = compile_c_bundle(schedules())
    assert len(commands) == len(first) + 1
    commands.clear()
    assert compile_c_bundle(schedules())["four"]._lib is first["four"]._lib
    fresh()
    again = compile_c_bundle(dict(reversed(schedules().items())))
    assert not commands
    assert {h.so_path for h in again.values()} == {first["four"].so_path}
    fresh()
    fewer = schedules()
    fewer.pop("four")
    compile_c_bundle(fewer)
    assert len(commands) == len(fewer) + 1


def test_one_schedule_under_two_names_is_compiled_once(commands) -> None:
    bundle = compile_c_bundle({"a": Schedule(counted), "b": Schedule(counted)})
    assert len(commands) == 2
    assert bundle["a"] is not bundle["b"]


@pytest.mark.parametrize("damage", ["cut", "no flags"])
def test_a_damaged_library_is_built_again(
    commands, tmp_path: Path, damage: str
) -> None:
    [said] = other_processes(1, tmp_path)
    path = Path(said.split()[1])
    if damage == "cut":
        path.write_bytes(path.read_bytes()[:200])
    else:
        path.with_suffix(".meta.json").unlink()
    commands.clear()
    given = arguments("four", 7)
    compile_c_bundle(schedules())["four"](**given)
    np.testing.assert_allclose(given["y"], given["x"].sum(1))
    assert len(commands) == len(schedules()) + 1


def test_without_a_cache_on_disk(fresh, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOPTY_NO_DISK_CACHE", "1")
    # Kernels of its own: one first used without a cache is never kept later.
    of_size = {str(k): Schedule(sized.specialize(size=k)) for k in (5, 6)}
    x, y = np.arange(12.0).reshape(2, 6), np.zeros(2)
    compile_c_bundle(of_size)["6"](x=x, y=y)
    np.testing.assert_array_equal(y, x.sum(1))


def test_a_kernel_kept_after_a_bundle_is_found_again(fresh) -> None:
    compile_c_bundle([Schedule(turned), Schedule(counted)])
    for each in (turned, counted):
        made = each.compile_c()
        fresh()
        kept = each.kept_c()
        assert kept is not None, made.startup
        given = arguments(each.__name__, 5)
        expected = arguments(each.__name__, 5)
        kept(**given)
        each(**expected)
        np.testing.assert_allclose(given["y"], expected["y"], rtol=1e-15)


def test_threads_that_ask_at_once(fresh) -> None:
    ours = schedules()  # one thread reads the kernels, and four compile them

    def ask(_k: int) -> bytes:
        bundle = compile_c_bundle(ours, jobs=1)
        given = arguments("nine", 7)
        bundle["nine"](**given)
        return given["y"].tobytes()

    with ThreadPoolExecutor(4) as pool:
        assert len(set(pool.map(ask, range(4)))) == 1


def test_processes_that_ask_at_once(fresh, tmp_path: Path) -> None:
    assert len(set(other_processes(3, tmp_path))) == 1


# }}}


# {{{ what is refused, and by which name


def test_the_kernels_that_do_not_compile_are_named(
    fresh, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    emit = native_c._emit_schedule_c_source

    def broken(schedule, **options):
        text = emit(schedule, **options)
        return text.replace("y[i] =", "y[i] ==== ", 1) if (
            schedule.term.name == "tabled"
        ) else text

    monkeypatch.setattr(native_c, "_emit_schedule_c_source", broken)
    kept = set(tmp_path.rglob("*.so"))
    with pytest.raises(RuntimeError, match="Of the 8 kernels, these") as said:
        compile_c_bundle(schedules())
    assert "'tabled', with" in str(said.value) and "'other', with" in str(said.value)
    assert "'counted', with" not in str(said.value)
    assert "error:" in str(said.value)
    assert set(tmp_path.rglob("*.so")) == kept


def test_an_error_of_a_schedule_says_whose_it_is(fresh) -> None:
    with pytest.raises(ValueError, match="exact output forbids") as said:
        compile_c_bundle(
            {"a": Schedule(left_over), "b": Schedule(counted)}, contract=True
        )
    assert "This is about 'b', given to compile_c_bundle." in said.value.__notes__


def test_what_it_takes(fresh) -> None:
    same = [Schedule(tabled), Schedule(another_tabled())]
    with pytest.raises(ValueError, match="two of the schedules .* named tabled"):
        compile_c_bundle(same)
    with pytest.raises(TypeError, match=r"write Schedule\(kernel\)"):
        compile_c_bundle([counted])
    with pytest.raises(TypeError, match=r"one alone has compile_c\(\)"):
        compile_c_bundle(Schedule(counted))
    with pytest.raises(ValueError, match="jobs is how many"):
        compile_c_bundle(same, jobs=0)
    assert compile_c_bundle([]) == {}


# }}}


def test_each_handle_is_cross_checked_with_its_own_flags(
    fresh, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loopty.backends import cross_check

    asked = []

    def at_first_call(schedule, in_use):
        return lambda: asked.append((schedule.term.name, in_use))

    monkeypatch.setenv("LOOPTY_CROSS_CHECK", "1")
    monkeypatch.setattr(cross_check, "at_first_call", at_first_call)
    bundle = compile_c_bundle(schedules())
    assert not asked
    for name in ("four", "four", "threads"):
        bundle[name](**arguments(name, 7))
    assert [name for name, _in_use in asked] == ["sized", "counted"]
    for name, (_kernel, in_use) in zip(("four", "threads"), asked, strict=True):
        flags = tuple(f for f in bundle[name].compile_flags if f != "-shared")
        assert in_use.flags == flags
