"""The estimate of the registers a tile needs, and the compiler's own report (#861)."""

from __future__ import annotations

import shutil
import warnings

import numpy as np
import pytest

from loopty import Arr, Schedule, dims, kernel, reduce_sum
from loopty.perf import profiler
from loopty.perf.cost_model import PerformanceWarning, analyze_schedule
from loopty.perf.evolve import diff_roofline
from loopty.perf.profiler import (
    CompilerFeedback,
    inspect_compiler_feedback,
    parse_clang_rpass,
)
from loopty.stdlib.transforms import outer_product_tile
from loopty.verify.contracts import (
    PerformanceContractError,
    assert_zero_spills,
    check_contracts,
    enforce_contracts,
)

m, n, k = dims("m n k")


def _gemm(dtype):
    @kernel
    def gemm(a: Arr[m, k, dtype], b: Arr[k, n, dtype], c: Arr[m, n, dtype]):
        for i, j in c.dom:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])

    return gemm


def _distances(dtype):
    @kernel
    def distances(x: Arr[m, k, dtype], y: Arr[n, k, dtype], c: Arr[m, n, dtype]):
        for i, j in c.dom:
            c[i, j] = reduce_sum(
                (x[i, r] - y[j, r]) * (x[i, r] - y[j, r]) for r in x.dom[i]
            )

    return distances


KERNELS = {
    "gemm f4": _gemm(np.float32),
    "gemm f8": _gemm(np.float64),
    "gemm c16": _gemm(np.complex128),
    "distances f4": _distances(np.float32),
    "distances f8": _distances(np.float64),
    "distances c16": _distances(np.complex128),
}


def _tile(name: str, tile_m: int, tile_n: int, **options) -> Schedule:
    kern = KERNELS[name]
    s = Schedule(kern, target="cuda:sm_90a")
    if name.endswith("c16"):
        s = s.split_complex()
    s = outer_product_tile(
        s, row=kern.c.i, col=kern.c.j, reduce=kern.c.r, tile_m=tile_m,
        tile_n=tile_n, **options,
    )
    return s.assume(kern.m % (8 * tile_m) == 0).assume(kern.n % (8 * tile_n) == 0)


# {{{ how good the estimate is

#: What ptxas 13.1 reported for sm_90a: registers, and whether it spilled.
MEASURED = {
    ("gemm f4", 4, 4): (40, False),
    ("gemm f4", 8, 8): (96, False),
    ("gemm f4", 16, 8): (168, False),
    ("gemm f8", 4, 4): (64, False),
    ("gemm f8", 8, 8): (168, False),
    ("gemm f8", 12, 8): (252, False),
    ("gemm f8", 16, 8): (255, True),
    ("gemm c16", 4, 4): (112, False),
    ("gemm c16", 8, 4): (210, False),
    ("gemm c16", 8, 8): (255, True),
    ("distances f4", 8, 8): (96, False),
    ("distances f8", 8, 8): (168, False),
    ("distances f8", 16, 8): (255, True),
    ("distances c16", 4, 4): (122, False),
    ("distances c16", 8, 8): (255, True),
}


@pytest.mark.filterwarnings("ignore::loopty.perf.cost_model.PerformanceWarning")
@pytest.mark.parametrize(("case", "ptxas"), MEASURED.items(), ids=str)
def test_the_estimate_against_what_ptxas_reported(case, ptxas):
    registers, spilled = ptxas
    estimate = analyze_schedule(_tile(*case)).estimated_registers_per_item
    assert (estimate > 255) == spilled
    if not spilled:
        assert abs(estimate - registers) <= 0.15 * registers


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc, no device")
@pytest.mark.filterwarnings("ignore::loopty.perf.cost_model.PerformanceWarning")
@pytest.mark.parametrize("case", [("gemm f8", 8, 8), ("gemm f8", 16, 8)], ids=str)
def test_the_estimate_against_ptxas_here(case):
    s = _tile(*case)
    said = inspect_compiler_feedback(s)
    assert said.failure is None and said.registers
    estimate = analyze_schedule(s).estimated_registers_per_item
    assert said.zero_spills == (estimate <= 255)


# }}}


# {{{ the gate


def test_a_tile_that_fits_says_nothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerformanceWarning)
        _tile("gemm f8", 8, 8)
        _tile("gemm f4", 16, 8)


def test_a_tile_that_does_not_fit_warns_and_names_one_that_does():
    with pytest.warns(PerformanceWarning) as said:
        _tile("gemm f8", 16, 8)
    message = str(said[0].message)
    assert "about 322 registers in each thread (an estimate)" in message
    assert "a thread has 255" in message
    assert "tile_m=8, tile_n=8, tile_k=1 (about 178)" in message
    assert said[0].filename == __file__


@pytest.mark.filterwarnings("ignore::loopty.perf.cost_model.PerformanceWarning")
def test_the_comparison_of_two_schedules_has_the_same_limit():
    """``diff_roofline`` called more than 128 registers a risk; a thread has 255."""
    small, fits, over = (_tile("gemm f8", *t) for t in ((4, 4), (8, 8), (16, 8)))
    options = {"target": "cuda:sm_90a", "shapes": {"m": 256, "n": 256, "k": 256}}
    delta = diff_roofline(small, fits, **options)
    assert 128 < delta.est_regs_b < 255
    assert (delta.spill_risk_a, delta.spill_risk_b) == (False, False)
    assert delta.spill_risk_delta == "unchanged (low)"
    delta = diff_roofline(fits, over, **options)
    assert delta.est_regs_b > 255
    assert delta.spill_risk_delta == "introduced (low -> high)"
    for schedule, spills in ((fits, False), (over, True)):
        assert check_contracts(schedule, [assert_zero_spills()]).passed != spills


def test_refuse_and_shrink():
    with pytest.raises(ValueError, match="A tile that fits: tile_m=8, tile_n=8"):
        _tile("gemm f8", 16, 8, on_spill="refuse")
    small = _tile("gemm f8", 16, 8, on_spill="shrink")
    assert "tile(gemm.c.i, gemm.c.j, 64, 64)" in repr(small)
    assert analyze_schedule(small).estimated_registers_per_item == 178
    with pytest.raises(ValueError, match="'warn', 'refuse' or 'shrink', got 'no'"):
        _tile("gemm f8", 4, 4, on_spill="no")


def test_shrink_keeps_the_vector_width():
    kern = KERNELS["gemm f8"]
    s = outer_product_tile(
        Schedule(kern, target="opencl"), row=kern.c.i, col=kern.c.j,
        reduce=kern.c.r, tile_m=8, tile_n=16, vec_width=8, on_spill="shrink",
    )
    assert analyze_schedule(s).estimated_registers_per_item <= 255


# }}}


# {{{ assert_zero_spills


@pytest.mark.filterwarnings("ignore::loopty.perf.cost_model.PerformanceWarning")
def test_the_contract_refuses_a_tile_that_does_not_fit(monkeypatch):
    big = _tile("gemm f8", 16, 8)
    with pytest.raises(PerformanceContractError, match="estimate"):
        enforce_contracts(big, [assert_zero_spills()])
    enforce_contracts(_tile("gemm f8", 8, 8), [assert_zero_spills()])
    # What a compiler said replaces the estimate, in both directions.
    none = {"spill_stores": 0, "spill_loads": 0}
    enforce_contracts(big, [assert_zero_spills()], compiler_stats=none)

    def reports(**said):
        monkeypatch.setattr(
            profiler, "inspect_compiler_feedback",
            lambda sched: CompilerFeedback(compiler="ptxas", **said),
        )
        return check_contracts(big, [assert_zero_spills(ask_compiler=True)])

    assert reports(registers=250).passed
    bad = reports(registers=255, spill_stores_bytes=568, spill_loads_bytes=432)
    assert "568 B of spill stores" in bad.violations[0].actual
    silent = reports(failure="no nvcc on PATH")
    assert not silent.passed
    assert "only the estimate: no nvcc on PATH" in silent.details["compiler"]


@pytest.mark.filterwarnings("ignore::loopty.perf.cost_model.PerformanceWarning")
@pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc, no device")
def test_the_contract_asks_ptxas():
    ask = [assert_zero_spills(ask_compiler=True)]
    assert check_contracts(_tile("gemm f8", 8, 8), ask).passed
    big = check_contracts(_tile("gemm f8", 16, 8), ask)
    assert not big.passed
    assert "ptxas reports 255 registers" in big.details["compiler"]


# }}}


# {{{ a report that is missing is not a report of zero spills


def test_a_compiler_that_fails_did_not_say_zero_spills(monkeypatch, tmp_path):
    fake = tmp_path / "clang"
    fake.write_text("#!/bin/sh\necho 'kernel.c:1:1: error: no' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setattr(profiler, "_find_clang_binary", lambda: str(fake))
    said = inspect_compiler_feedback("void f(void) {}")
    assert said.zero_spills is None
    assert "clang refused the source (exit 1): kernel.c:1:1: error" in said.summary()
    monkeypatch.setattr(profiler, "_find_clang_binary", lambda: None)
    said = inspect_compiler_feedback("void f(void) {}")
    assert said.zero_spills is None and "no clang on PATH" in said.summary()


#: As clang 21 prints it for a loop that keeps 24 doubles alive.
REGALLOC = """\
k.c:26:1: remark: 15 spills 3.000000e+02 total spills cost 18 reloads 3.600000e+02 \
total reloads cost 3 folded reloads 6.000000e+01 total folded reloads cost generated \
in loop [-Rpass-missed=regalloc]
k.c:1:1: remark: 39 spills 3.120000e+02 total spills cost 30 reloads 3.720000e+02 \
total reloads cost 3 folded reloads 6.000000e+01 total folded reloads cost generated \
in function [-Rpass-missed=regalloc]
"""


def test_the_spills_that_clang_reports():
    said = parse_clang_rpass(REGALLOC)
    assert (said.spills, said.reloads, said.zero_spills) == (39, 33, False)
    assert "**39** stores / **33** loads" in said.summary()
    copies = "k.c:1:1: remark: 2 virtual registers copies 1.0e+00 total copies cost " \
        "generated in function [-Rpass-missed=regalloc]"
    assert parse_clang_rpass(copies).zero_spills is True


@pytest.mark.skipif(profiler._find_clang_binary() is None, reason="needs clang")
def test_clang_here_reports_spills():
    # A call may change the registers, so what is needed after it goes to the stack.
    # The cells do not lie side by side: a processor with wide registers would keep
    # all of the numbers in a few of them.
    live = range(48)
    source = (
        "void g(void); void f(double *restrict c, const double *a) {"
        + "".join(f"double s{i} = a[{i * i}];" for i in live) + "g();"
        + "".join(f"c[{i * i}] = s{i};" for i in live) + "}"
    )
    assert inspect_compiler_feedback(source).zero_spills is False
    small = "void g(double *c, int n) { for (int i = 0; i < n; i++) c[i] += 1; }"
    assert inspect_compiler_feedback(small).zero_spills is True


# }}}
