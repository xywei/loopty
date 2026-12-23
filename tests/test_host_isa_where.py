"""A ``where`` that holds a division is vectorized in a host build.

loopy writes ``where`` as C's conditional expression. GCC vectorizes it by
computing both arms in vector lanes, which it does not do with a division
under its default ``-ftrapping-math`` ("not vectorized: unsupported control
flow in loop"). ``with_host_isa()`` builds with ``-fno-trapping-math``,
which changes no value (note 36 in ``docs/loopy-notes.md``). The inverse
root below stays scalar without the flag; the plain ratio vectorizes without
it where the vector instructions mask lanes (AVX-512), so on such a CPU its
case passes either way and the inverse root is the one that tells.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import emit_code
from loopty.math import sqrt, where

pytest.importorskip("loopy")


@kernel
def guarded_ratio(
    w: Arr[Fin[n], Real],  # noqa: F821
    r: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``w / r`` where ``r`` is not zero, and zero there."""
    for i in y.dom:
        y[i] = where(r[i] != 0.0, w[i] / r[i], 0.0)


@kernel
def guarded_inverse_root(
    w: Arr[Fin[n], Real],  # noqa: F821
    r: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``w / sqrt(r)`` where ``r`` is positive, and zero elsewhere."""
    for i in y.dom:
        ok = r[i] > 1e-300
        y[i] = where(ok, w[i] * (1.0 / sqrt(where(ok, r[i], 1.0))), 0.0)


KERNELS = [guarded_ratio, guarded_inverse_root]
NAMES = ["ratio", "inverse_root"]


def vectorizer_report(source: str, flags: list[str], tmp_path) -> str:
    """What GCC's vectorizer says of ``source`` built with ``flags``."""
    gcc = shutil.which("gcc")
    if gcc is None:  # pragma: no cover - depends on the local toolchain
        pytest.skip("no gcc here to compile the emitted source with")
    path = tmp_path / "emitted.c"
    path.write_text(source, encoding="utf-8")
    done = subprocess.run(
        [gcc, "-O3", "-std=gnu99", *flags, "-fopt-info-vec-optimized",
         "-c", "-o", str(tmp_path / "emitted.o"), str(path)],
        capture_output=True,
        text=True,
    )
    if done.returncode:  # pragma: no cover - depends on the local toolchain
        pytest.skip(f"gcc {' '.join(flags)} cannot compile here: {done.stderr}")
    return done.stderr


def test_a_host_build_says_floating_point_does_not_trap() -> None:
    schedule = Schedule(guarded_ratio).with_host_isa()
    flags = schedule.kernel.default_entrypoint.options.build_options
    assert "-fno-trapping-math" in flags
    plain = Schedule(guarded_ratio).kernel.default_entrypoint.options.build_options
    assert "-fno-trapping-math" not in plain


@pytest.mark.parametrize("kern", KERNELS, ids=NAMES)
def test_the_where_loop_is_vectorized_in_a_host_build(kern, tmp_path) -> None:
    schedule = Schedule(kern).with_host_isa()
    flags = list(schedule.kernel.default_entrypoint.options.build_options)
    report = vectorizer_report(emit_code(schedule), flags, tmp_path)
    assert "loop vectorized" in report, report


@pytest.mark.parametrize("kern", KERNELS, ids=NAMES)
def test_the_host_build_keeps_the_native_values(kern) -> None:
    rng = np.random.default_rng(11)
    count = 257
    r = rng.random(count)
    r[::5] = 0.0
    r[1::7] = -r[1::7]
    w = rng.normal(size=count)
    native = {"w": w, "r": r, "y": np.full(count, np.nan)}
    with np.errstate(divide="ignore", invalid="ignore"):
        kern(**native)
    call = Schedule(kern).with_host_isa().compiled()
    compiled = {"w": w.copy(), "r": r.copy(), "y": np.full(count, np.nan)}
    call(**compiled)
    assert np.array_equal(
        native["y"].view(np.uint64), compiled["y"].view(np.uint64)
    )
