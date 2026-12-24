"""The C target counts its loops in 64 bits, so GCC vectorizes under ``-fwrapv``.

Every C kernel is built with ``-fwrapv``. With loopy's 32-bit loop counters a
subscript such as ``out[n * ro[t] + i]`` may wrap round in 32 bits, so GCC
cannot prove the address affine in ``i`` and left the update loop scalar.
With 64-bit counters it is vectorized, and no value changes: a counter stays
below its loop's bound.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import LoopyExecutor, emit_code

pytest.importorskip("loopy")


@kernel
def update(
    ro: Arr[Fin[nt], Fin[nr]],  # noqa: F821
    ja: Arr[Fin[nt], Fin[na]],  # noqa: F821
    A: Arr[Fin[na], Fin[n], Real],  # noqa: F821
    K: Arr[Fin[nt], Fin[n], Real],  # noqa: F821
    out: Arr[Fin[nr], Fin[n], Real],  # noqa: F821
):
    """Rows of ``A`` times rows of ``K``, added into the ``out`` rows ``ro`` names."""
    for t, i in K.dom:
        out[ro[t], i] += A[ja[t], i] * K[t, i]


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


def test_the_c_target_counts_its_loops_in_64_bits() -> None:
    schedule = Schedule(update)
    code = emit_code(schedule)
    assert "for (int64_t t = 0;" in code and "for (int64_t i = 0;" in code
    assert "int64_t const n," in code, code
    assert "-fwrapv" in schedule.kernel.default_entrypoint.options.build_options
    # loopy still types a loop variable in its index type: only the
    # declaration is wider, and every operation it writes is the one it wrote.
    assert schedule.kernel.default_entrypoint.index_dtype.numpy_dtype == np.int32


def test_a_device_kernel_counts_in_64_bits_unless_a_size_is_bounded() -> None:
    plan = Schedule(update, target="opencl")
    assert "for (long t = 0;" in emit_code(plan), emit_code(plan)
    plan = plan.assume(update.nt <= 1000)
    assert "for (int t = 0;" in emit_code(plan), emit_code(plan)


@pytest.mark.parametrize("host", [False, True], ids=["plain", "host_isa"])
def test_the_update_loop_is_vectorized_under_wrapping(host, tmp_path) -> None:
    schedule = Schedule(update)
    if host:
        schedule = schedule.with_host_isa()
    flags = list(schedule.kernel.default_entrypoint.options.build_options)
    assert "-fwrapv" in flags
    report = vectorizer_report(emit_code(schedule), flags, tmp_path)
    assert "loop vectorized" in report, report


def _arrays(seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    count, rows, extent = 97, 13, 37
    return {
        "ro": rng.integers(0, rows, count).astype(np.int32),
        "ja": rng.integers(0, 11, count).astype(np.int32),
        "A": rng.normal(size=(11, extent)),
        "K": rng.normal(size=(count, extent)),
        "out": rng.normal(size=(rows, extent)),
    }


def test_the_compiled_run_keeps_the_native_values() -> None:
    native = _arrays()
    update(**native)
    compiled = _arrays()
    LoopyExecutor().run(update, **compiled)
    assert np.array_equal(
        native["out"].view(np.uint64), compiled["out"].view(np.uint64)
    )
    call = Schedule(update).compiled()
    again = _arrays()
    call(**{k: (v.astype(call.dtypes[k]) if k in ("ro", "ja") else v)
            for k, v in again.items()})
    assert np.array_equal(native["out"].view(np.uint64), again["out"].view(np.uint64))
