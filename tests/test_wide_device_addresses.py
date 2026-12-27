# ruff: noqa: F821
"""OpenCL and CUDA count cells in 64 bits, and in 32 only where isl bounds them (#862).

Nothing here needs a GPU. The generated text is read by a reader that knows C's
types, OpenCL runs on the CPU, and CUDA text is built by the host's C++ compiler,
which gives one block at a time its number. The large arrays are never touched beyond
a few pages.
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import sys

import loopy as lp
import numpy as np
import pytest

from loopty import Arr, Fin, Real, Schedule, kernel
from loopty.backends import widths
from loopty.backends.cuda import launcher
from loopty.backends.executor import emit_code
from loopty.pipeline import BufferSpec
from loopty.pipeline.arena import Pipeline, Stage
from loopty.verify.address_reader import (
    NarrowAddress,
    NotParsed,
    narrow_addresses,
    read_addresses,
)
from loopty.verify.isl_reading import declining
from test_wide_addresses import M, N, corners, heads, rows_at

needs_room = pytest.mark.skipif(
    sys.platform == "win32" or sys.maxsize < 2**32,
    reason="reserves 2.3 GiB of addresses",
)
DEVICES = ("opencl", "cuda:sm_80")


@kernel
def rows(a: Arr[Fin[n], Fin[m], np.float32], y: Arr[Fin[n], Fin[m], np.float32]):
    """Every cell, tiled over groups and items."""
    for i, j in y.dom:
        y[i, j] = 2 * a[i, j]


@kernel
def tile64(a: Arr[Fin[64], Fin[32], np.float32], y: Arr[Fin[64], Fin[32], np.float32]):
    for i, j in y.dom:
        y[i, j] = 2 * a[i, j]


@kernel
def product(
    a: Arr[Fin[n], Fin[m], np.float32], b: Arr[Fin[m], Fin[k], np.float32],
    c: Arr[Fin[n], Fin[k], np.float32],
):
    """A matrix product."""
    for i, j in c.dom:
        c[i, j] = 0
        for l in b.dom:  # noqa: E741
            c[i, j] += a[i, l] * b[l, j]


@kernel
def weighted(z: Arr[Fin[n], np.int32], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        if z[i] * i < 7:
            y[i] = 1


@kernel
def weighted_unsigned(z: Arr[Fin[n], np.uint32], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = z[i] * i


def tiled(source, target: str) -> Schedule:
    plan = Schedule(source, target=target).tile(source.i, source.j, 8, 4)
    plan = plan.on_groups(source.i.outer).on_groups(source.j.outer, axis=1)
    return plan.on_items(source.i.inner).on_items(source.j.inner, axis=1)


# {{{ the types in the text


@pytest.mark.parametrize("target", ["c", *DEVICES])
@pytest.mark.parametrize("source", [corners, rows_at, heads, rows, product])
def test_open_sizes_are_counted_in_64_bits(source, target: str) -> None:
    code = emit_code(source, target)
    wide = "int64_t" if target == "c" else "long"
    sizes = widths.widths_of(
        Schedule(source, target=target).kernel.default_entrypoint
    ).sizes
    for size in sizes:
        assert not re.search(rf"\bint(32_t)? const {size}\b", code), code
    assert re.search(rf"for \({wide} \w+ = 0", code), code
    assert read_addresses(source, target) == ()


@pytest.mark.parametrize("target", DEVICES)
def test_groups_and_items_are_widened_before_the_product(target: str) -> None:
    plan = tiled(rows, target)
    code = emit_code(plan)
    group = "(long) get_group_id(0)" if target == "opencl" else "(long) blockIdx.x"
    assert group in code, code
    assert read_addresses(plan) == ()


@pytest.mark.parametrize("target", DEVICES)
def test_fixed_sizes_keep_32_bits(target: str) -> None:
    plan = tiled(tile64, target)
    code = emit_code(plan)
    assert "long" not in code, code
    assert read_addresses(plan) == ()


@pytest.mark.parametrize("target", DEVICES)
@pytest.mark.parametrize("source", [rows, product])
def test_assumed_sizes_keep_32_bits(source, target: str) -> None:
    plan = Schedule(source, target=target)
    for size in source.sizes:
        plan = plan.assume(getattr(source, size) <= 4096)
    code = emit_code(plan)
    assert "long" not in code, code
    assert read_addresses(plan) == ()


@pytest.mark.parametrize("target", DEVICES)
def test_each_size_may_fit_and_their_product_not(target: str) -> None:
    """65,536 rows of 65,536: each counter fits 32 bits and the address does not."""
    plan = Schedule(rows, target=target)
    plan = plan.assume(rows.n <= 2**16).assume(rows.m <= 2**16)
    code = emit_code(plan)
    assert "int const n" in code and "for (int i = 0" in code, code
    assert "(long) (" in code, code
    assert read_addresses(plan) == ()
    less = Schedule(rows, target=target)
    less = less.assume(rows.n <= 2**15).assume(rows.m <= 2**15)
    assert "long" not in emit_code(less), emit_code(less)


def test_a_counter_fits_32_bits_one_step_past_its_end_too() -> None:
    at = Schedule(rows, target="opencl").assume(rows.m <= 1)
    last = at.assume(rows.n <= 2**31 - 2)
    assert "for (int i = 0" in emit_code(last), emit_code(last)
    past = at.assume(rows.n <= 2**31)
    assert "for (long i = 0" in emit_code(past), emit_code(past)


# }}}


def test_a_product_with_32_bit_data_is_taken_in_32_bits() -> None:
    assert "z[i] * (int) (i) < 7" in emit_code(weighted, "cuda:sm_80")
    assert "z[i] * (unsigned) (i)" in emit_code(weighted_unsigned, "cuda:sm_80")


# {{{ planted narrowings


def _narrowed(code: str) -> str:
    """The text as it was before: 32-bit sizes, counters and addresses."""
    for wide, narrow in (("ulong", "uint"), ("long", "int"), ("int64_t", "int32_t")):
        code = re.sub(rf"(?<![A-Za-z]){wide}\b|(?<=_){wide}\b", narrow, code)
    return re.sub(r"(?<=\d)l\b", "", code)


@pytest.mark.parametrize("target", ["c", *DEVICES])
@pytest.mark.parametrize("source", [corners, rows_at, rows, product])
def test_a_planted_narrowing_is_found(source, target: str) -> None:
    code = emit_code(source, target)
    found = read_addresses(source, target, _narrowed(code))
    assert found and "int32" in str(found[0]), _narrowed(code)


@pytest.mark.parametrize("target", DEVICES)
def test_a_printer_that_narrows_without_a_proof_is_found(target, monkeypatch) -> None:
    plan = Schedule(corners, target=target).on_groups(corners.i)
    # neither read nor kept: the honest printer's code has the same key
    with declining(), lp.CacheMode(False), monkeypatch.context() as patch:
        patch.setattr(widths.Widths, "of", lambda self, name: (0, 100))
        code = lp.generate_code_v2(plan.kernel).device_code()
    assert "int const n" in code, code
    assert read_addresses(plan, code=code)


SMALL = """
void f({size} const n, {size} const m, float const *x, float *y)
{{
  for ({counter} i = 0; i < n; ++i)
    for ({counter} j = 0; j < m; ++j)
      y[{address}] = x[{address}];
}}
"""


@pytest.mark.parametrize(
    ("size", "counter", "address", "says"),
    [
        ("long", "long", "m * i + j", None),
        ("int", "long", "m * i + j", None),
        ("int", "int", "(long) m * i + j", None),
        ("int", "int", "(size_t) m * i + j", None),
        ("int", "int", "m * i + j", "'*' in int32 may reach"),
        # widened after the product, which is too late
        ("int", "int", "(long) (m * i) + j", "'*' in int32 may reach"),
        ("long", "long", "(int) (m * i + j)", "converted to int32"),
        ("long", "int", "m * i + j", "i, a counter in int32, may pass"),
        ("int", "int", "f(m, i)", "the reader has no type for it"),
    ],
)
def test_the_reader_knows_the_rules_of_c(size, counter, address, says) -> None:
    code = SMALL.format(size=size, counter=counter, address=address)
    found = narrow_addresses(code, {"n": (0, 2**63 - 1), "m": (0, 2**63 - 1)})
    if says is None:
        assert found == ()
    else:
        assert says in str(found[0])


def test_the_reader_follows_a_value_through_names_and_calls() -> None:
    code = """
    static inline long row(int i, int n) { return i * n; }
    void f(int const n, int const *at, float *y)
    {
      int const base = n * 4;
      y[(long) base] = 0;
      y[at[0] + 1] = 0;
      float *z = y + n * n;
      y[row(n, n)] = 0;
    }
    """
    found = narrow_addresses(code)
    assert len(found) == 4, "\n".join(map(str, found))


def test_the_reader_refuses_what_it_cannot_parse() -> None:
    with pytest.raises(NotParsed, match="line 2"):
        narrow_addresses("void f(int n)\n{ n = = 3; }")


# }}}


# {{{ runs


@pytest.fixture(scope="module")
def queue():
    cl = pytest.importorskip("pyopencl")
    try:
        devices = [d for p in cl.get_platforms()
                   for d in p.get_devices(cl.device_type.CPU)]
    except cl.Error as error:
        pytest.skip(f"no OpenCL platform: {error}")
    if not devices:
        pytest.skip("no OpenCL device runs in the host's memory")
    return cl.CommandQueue(cl.Context([devices[0]]))


@needs_room
@pytest.mark.parametrize("grouped", [False, True])
def test_opencl_reads_past_two_to_the_31_cells(grouped: bool, queue) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    x, y = np.zeros((9, M, N), np.int8), np.zeros(9, np.int8)
    if queue.device.max_mem_alloc_size < x.nbytes:
        pytest.skip("the device takes no buffer of 2.3 GiB")
    x[:, 0, 0] = range(1, 10)
    flags = cl.mem_flags
    held = cl.Buffer(
        queue.context, flags.READ_ONLY | flags.USE_HOST_PTR, hostbuf=x
    )
    plan = Schedule(corners, target="opencl")
    if grouped:
        plan = plan.on_groups(corners.i)
    out = cla.to_device(queue, y)
    plan.compiled(queue)(x=cla.Array(queue, x.shape, x.dtype, data=held), y=out)
    np.testing.assert_array_equal(out.get(), range(1, 10))


@pytest.mark.parametrize("n", [0, 1, 7, 8, 17])
@pytest.mark.parametrize("m", [0, 3, 4])
@pytest.mark.parametrize("most", [None, 64])
def test_opencl_agrees_with_python(n: int, m: int, most: int | None, queue) -> None:
    import pyopencl.array as cla

    plan = Schedule(rows, target="opencl")
    if most:
        plan = plan.assume(rows.n <= most).assume(rows.m <= most)
    plan = plan.split(rows.i, 8).on_groups(rows.i.outer).on_items(rows.i.inner)
    a = np.arange(n * m, dtype=np.float32).reshape(n, m)
    want, y = np.zeros_like(a), cla.zeros(queue, (n, m), np.float32)
    rows(a=a, y=want)
    plan.compiled(queue)(a=cla.to_device(queue, a), y=y)
    np.testing.assert_array_equal(y.get(), want)


@pytest.mark.parametrize("source", [weighted, weighted_unsigned])
def test_32_bit_data_wraps_as_in_numpy(source, queue) -> None:
    import pyopencl.array as cla

    if "cl_khr_fp64" not in queue.device.extensions:
        pytest.skip("the device has no double")
    kind = np.uint32 if source is weighted_unsigned else np.int32
    z = np.full(4097, 2**20, kind)
    want, y = np.zeros(4097), cla.zeros(queue, 4097, np.float64)
    with np.errstate(over="ignore"):
        source(z=z, y=want)
    Schedule(source, target="opencl").compiled(queue)(z=cla.to_device(queue, z), y=y)
    np.testing.assert_array_equal(y.get(), want)
    assert want[4096] in (0, 1)  # 2**20 * 4096 is 2**32


@kernel
def from_the_end(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], Real.exact]):
    for i in y.dom:
        y[i] = x[i] * x[i] + (i + x.dom.size)


def test_an_exact_kernel_adds_wide_counters_in_64_bits() -> None:
    """Its sums are written by other code, where nvcc may not fuse them."""
    plan = Schedule(from_the_end, target="cuda:sm_80").assume(
        from_the_end.n <= 2_000_000_000
    )
    code = emit_code(plan)
    assert "int const n" in code and "__dadd_rn(" in code, code
    assert "(long) (i) + (long) (n)" in code, code


def test_a_call_past_the_assumed_size_is_refused(queue) -> None:
    import pyopencl.array as cla

    plan = Schedule(rows, target="opencl").assume(rows.n <= 4).assume(rows.m <= 4)
    call = plan.compiled(queue)
    big = cla.zeros(queue, (5, 2), np.float32)
    with pytest.raises(ValueError, match="assumes .* here n = 5"):
        call(a=big, y=cla.zeros(queue, (5, 2), np.float32))


ON_THE_HOST = """
#define __global__
#define __launch_bounds__(n)
static struct {{ unsigned x, y, z; }} blockIdx, threadIdx;
extern "C" void at_block(unsigned x) {{ blockIdx.x = x; }}
{code}
"""


@needs_room
@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_cuda_reads_past_two_to_the_31_cells(tmp_path) -> None:
    code = emit_code(Schedule(corners, target="cuda:sm_80").on_groups(corners.i))
    (tmp_path / "k.cpp").write_text(ON_THE_HOST.format(code=code), encoding="utf-8")
    subprocess.run(
        ["g++", "-O1", "-shared", "-fPIC", "-o", tmp_path / "k.so", tmp_path / "k.cpp"],
        check=True,
    )
    built = ctypes.CDLL(str(tmp_path / "k.so"))
    x, y = np.zeros((9, M, N), np.int8), np.zeros(9, np.int8)
    x[:, 0, 0] = range(1, 10)
    given = {"x": x.ctypes.data_as(ctypes.c_void_p),
             "y": y.ctypes.data_as(ctypes.c_void_p),
             "k": ctypes.c_int64(9), "m": ctypes.c_int64(M), "n": ctypes.c_int64(N)}
    names = re.findall(r"(\w+)(?=[,)])", code[code.index("corners("):].split("{")[0])
    for block in range(9):
        built.at_block(block)
        built.corners(*(given[name] for name in names))
    np.testing.assert_array_equal(y, range(1, 10))


# }}}


# {{{ what is launched


def test_a_cuda_driver_counts_in_64_bits_and_checks_what_it_assumes() -> None:
    plan = Schedule(rows, target="cuda").assume(rows.m <= 4096).on_groups(rows.i)
    shape = ("p", "q")
    pipe = Pipeline(
        "doubled",
        [Stage(plan, args={"a": "a", "y": "y"})],
        inputs={"a": BufferSpec("a", shape=shape, dtype=np.float32)},
        outputs={"y": BufferSpec("y", shape=shape, dtype=np.float32)},
    )
    source = pipe.emit_cuda_driver().cuda_source
    assert "int64_t const p" in source and "int64_t const q" in source, source
    assert "m <= 4096" in source and "loopty_refuse(" in source, source
    assert "dim3(loopty_extent(" in source, source
    assert narrow_addresses(source, {"m": (0, 4096)}) == ()
    # the reader does not read the refusal, so without the bound it reports m
    assert "converted to int32" in str(narrow_addresses(source)[0])


def test_a_template_refuses_an_extent_past_int() -> None:
    with pytest.raises(ValueError, match="attn takes n_kv as int, .* it is 4294967301"):
        launcher._size("attn", "n_kv", 2**32 + 5)
    assert launcher._size("attn", "n_kv", 5).value == 5


# }}}


# {{{ the prepared CUDA templates


def _read(name: str) -> tuple[NarrowAddress, ...]:
    """The addresses of one template that may not fit, by what its launch checks."""
    import test_cuda_templates_refuse_other_kernels as attention
    import test_fp64_dmma_and_spill_check as gemm
    import test_gen7_cuda_and_attention as half
    import test_sota_cuda_primitives as sota

    if name in ("wmma_f64", "wmma_f64_batched", "wmma_f16"):
        source, tile, kind = {
            "wmma_f64": (gemm._gemm_f64, (8, 8, 4), np.float64),
            "wmma_f64_batched": (gemm._batched_gemm_f64_both, (8, 8, 4), np.float64),
            "wmma_f16": (half._mm_f16, (16, 16, 16), "float16"),
        }[name]
        plan = Schedule(source, target="cuda:sm_80")
        for size, by in zip("mnk", tile, strict=True):
            plan = plan.assume(getattr(source, size) % by == 0)
        m, n, k = tile
        plan = plan.mma_tile(source.c, m=m, n=n, k=k, dtype=kind)
        return read_addresses(plan)
    if name == "wmma_attention":
        plan = attention._fused(attention._attention(SCORES=attention.CAUSAL))
        return read_addresses(plan)
    made = {
        "fa2": lambda: sota.emit_fa2_mma_sync_cuda(sota._causal_attn, stages=2),
        "fa2_window": lambda: sota.emit_fa2_mma_sync_cuda(
            sota._sliding_window_attn, stages=3
        ),
        "fa3": lambda: sota.emit_fa3_wgmma_cuda(sota._causal_attn, arch="sm_90a"),
        "decode": lambda: sota.emit_decode_fp16_gqa_cuda(
            sota._sliding_window_attn, group_size=4
        ),
        "dmma": lambda: sota.emit_dmma_multiwarp_cuda(
            sota._batched_gemm_nt_f64, trans_b=True, batched=True
        ),
    }[name]()
    most = launcher._LARGEST_EXTENT
    sizes = ("n_q", "n_kv", "M", "N", "K", "lda", "ldb", "ldc")
    bounds = {size: (0, most) for size in sizes}
    # a row of blocks covers the extent: ceil(extent / rows of a block)
    bounds["blockIdx.x"] = (0, most // 64)
    return narrow_addresses(made.source, bounds)


TEMPLATES = ("wmma_f64", "wmma_f64_batched", "wmma_f16", "wmma_attention",
             "fa2", "fa2_window", "fa3", "decode", "dmma")


@pytest.mark.parametrize("name", TEMPLATES)
def test_a_template_widens_before_the_product(name: str) -> None:
    found = _read(name)
    assert found == (), "\n".join(map(str, found))


# }}}
