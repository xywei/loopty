"""Builds kept across processes (:mod:`loopty.build_cache`).

A schedule's start (the lowering of its term, the dependences and their
cross-check with loopty.flow) is written to the build cache under a digest
of the term's content, the target, the layouts, the library functions and
the versions, and a schedule of the same term in another process reads it
back: the same kernel, the same facts.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, build_cache, kernel, reduce_sum

pytest.importorskip("loopy")


@kernel
def gathered(
    pt: Arr[Fin[na], Fin[nt]],  # noqa: F821
    c: Arr[Fin[nt], Fin[4], Real],  # noqa: F821
    w: Arr[Fin[4], Real],
    y: Arr[Fin[na], Real],  # noqa: F821
):
    for a in y.dom:
        y[a] = reduce_sum(c[pt[a], j] * w[j] for j in w.dom)


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    where = tmp_path / "builds"
    monkeypatch.setenv("LOOPTY_BUILD_CACHE", str(where))
    return where


def _code(schedule: Schedule) -> str:
    import loopy as lp

    from loopty.isl_reading import declining

    with declining():
        return lp.generate_code_v2(schedule.kernel).device_code()


def _facts(schedule: Schedule) -> list[tuple]:
    return sorted(
        (fact.id, str(fact.status), fact.statement, repr(fact.provenance))
        for fact in schedule.facts()
    )


def test_a_schedule_of_a_term_built_before_is_read_back(cache) -> None:
    first = Schedule(gathered)
    assert not first.cached
    assert len(list(cache.glob("*.pickle"))) == 1
    again = Schedule(gathered)
    assert again.cached
    assert _code(again) == _code(first)
    assert _facts(again) == _facts(first)
    split = again.split(gathered.a, 4)
    assert _code(split) == _code(first.split(gathered.a, 4))


def test_a_schedule_read_back_runs_as_one_built(cache) -> None:
    Schedule(gathered)
    call = Schedule(gathered).with_host_isa().compiled()
    rng = np.random.default_rng(0)
    pt = rng.integers(0, 5, 20).astype(call.dtypes["pt"])
    c, w, y = rng.standard_normal((5, 4)), rng.standard_normal(4), np.zeros(20)
    call(pt=pt, c=c, w=w, y=y)
    assert np.allclose(y, c[pt] @ w)


def test_another_target_is_another_build(cache) -> None:
    Schedule(gathered)
    assert not Schedule(gathered, target="opencl").cached
    assert len(list(cache.glob("*.pickle"))) == 2


def test_another_loopy_target_is_another_build(cache, monkeypatch) -> None:
    # "opencl" makes a target that is checked and not run where pyopencl is
    # not installed, and a test may make loopy's plain one; a build read back
    # keeps the target it was made with, so another target is another build.
    import loopy as lp

    from loopty import lower

    term = gathered.term
    monkeypatch.setattr(lower, "pyopencl_installed", lambda: False)
    checked = build_cache.key(term, "opencl", {})
    plain = lower.target_for
    monkeypatch.setattr(
        lower,
        "target_for",
        lambda target="c": lp.OpenCLTarget() if target == "opencl" else plain(target),
    )
    other = build_cache.key(term, "opencl", {})
    assert checked is not None
    assert other is not None
    assert checked != other


def test_the_cache_switched_off_keeps_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOOPTY_BUILD_CACHE", "off")
    assert build_cache.location() is None
    Schedule(gathered)
    assert not Schedule(gathered).cached


def test_its_default_place_is_the_users_cache(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("LOOPTY_BUILD_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert build_cache.location() == tmp_path / "loopty" / "builds"


def test_an_entry_that_cannot_be_read_is_built_again(cache) -> None:
    Schedule(gathered)
    (entry,) = cache.glob("*.pickle")
    entry.write_bytes(b"not a build")
    rebuilt = Schedule(gathered)
    assert not rebuilt.cached
    assert Schedule(gathered).cached


def test_clear_empties_it(cache) -> None:
    Schedule(gathered)
    assert build_cache.clear() == 1
    assert not Schedule(gathered).cached


def _in_a_process(directory: Path, source: str, cache: Path, seed: str) -> dict:
    module = directory / "kernels_for_the_cache.py"
    module.write_text(textwrap.dedent(source))
    probe = textwrap.dedent(
        f"""
        import json, sys
        sys.path.insert(0, {str(directory)!r})
        import loopy as lp
        from loopty import Schedule, build_cache
        from loopty.isl_reading import declining
        import kernels_for_the_cache as k
        s = Schedule(k.scaled)
        with declining():
            code = lp.generate_code_v2(s.kernel).device_code()
        print(json.dumps({{
            "cached": s.cached,
            "code": code,
            "key": build_cache.key(s.term, "c", {{}}),
        }}))
        """
    )
    env = {
        **os.environ,
        "LOOPTY_BUILD_CACHE": str(cache),
        "PYTHONHASHSEED": seed,
        # The module is written again with the same length within a second.
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env,
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


SCALED = """
from __future__ import annotations

from lanky.prelude import Real
from loopty import Arr, Fin, kernel

@kernel
def scaled(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    for i in z.dom:
        if i > 0:
            z[i] = SCALE * x[i] + y[i - 1]
"""


def test_another_process_reads_the_build_back(tmp_path, cache) -> None:
    source = SCALED.replace("SCALE", "2.0")
    first = _in_a_process(tmp_path, source, cache, "1")
    again = _in_a_process(tmp_path, source, cache, "2")
    assert not first["cached"]
    assert again["cached"]
    assert again["key"] == first["key"]
    assert again["code"] == first["code"]


def test_a_changed_kernel_is_built_again(tmp_path, cache) -> None:
    first = _in_a_process(tmp_path, SCALED.replace("SCALE", "2.0"), cache, "1")
    changed = _in_a_process(tmp_path, SCALED.replace("SCALE", "3.0"), cache, "1")
    assert not changed["cached"]
    assert changed["key"] != first["key"]
    assert "3.0" in changed["code"]
