"""``Schedule.use_tensor_core``: a sum of products of bytes on ``vpdpbusd`` (#861)."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, IllegalCast, Schedule, dims, kernel, reduce_sum
from loopty.backends.executor import emit_code
from loopty.schedule import tensor_core
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

m, n, k = dims("m n k")
I32 = np.int32
CC = shutil.which("gcc") or shutil.which("cc")


def _product(left, right, out=np.int32):
    @kernel
    def product(a: Arr[m, k, left], b: Arr[n, k, right], c: Arr[m, n, out]):
        for i, j in c.dom:
            c[i, j] = reduce_sum(
                (I32(0) + a[i, r]) * (I32(0) + b[j, r]) for r in a.dom[i]
            )

    return product


BYTES = {
    f"{x.__name__} x {y.__name__}": (x, y)
    for x in (np.uint8, np.int8)
    for y in (np.uint8, np.int8)
}


def _bytes(rng, shape, dtype):
    limits = np.iinfo(dtype)
    return rng.integers(limits.min, limits.max + 1, shape).astype(dtype)


def _wrapped(a, b):
    """The sum in int32, which wraps, from one in int64, which does not here."""
    return (a.astype(np.int64) @ b.astype(np.int64).T).astype(np.int32)


# {{{ the result


@pytest.mark.parametrize("pair", BYTES)
def test_the_same_numbers_as_the_kernel_in_python(pair) -> None:
    knl = _product(*BYTES[pair])
    s = Schedule(knl, target="c").use_tensor_core(knl.c)
    assert all(fact.status is not Status.REFUTED for fact in s.facts())
    assert "tensor-core" in {fact.kind for fact in s.facts()}
    run = s.compiled()
    rng = np.random.default_rng(861)
    for rows, cols, terms in ((0, 3, 5), (3, 2, 0), (3, 5, 1), (4, 3, 63), (2, 2, 64),
                              (2, 3, 65), (2, 2, 256), (3, 2, 600)):
        a = _bytes(rng, (rows, terms), BYTES[pair][0])
        b = _bytes(rng, (cols, terms), BYTES[pair][1])
        plain, fast = np.zeros((2, rows, cols), np.int32)
        knl(a, b, plain)
        run(a=a, b=b, c=fast)
        assert np.array_equal(plain, fast)


#: So many that the sum in one of the 64 lanes in use leaves 32 bits too.
TERMS = 4_500_003
#: The largest product of each pair.
WRAPS = {
    "uint8 x uint8": (255, 255), "uint8 x int8": (255, -128),
    "int8 x uint8": (-128, 255), "int8 x int8": (-128, -128),
}


def _where_it_wraps(pair):
    left, right = BYTES[pair]
    a = np.full((1, TERMS), WRAPS[pair][0], left)
    b = np.full((1, TERMS), WRAPS[pair][1], right)
    true = int(a[0, 0]) * int(b[0, 0]) * a.shape[1]
    assert not -(2**31) <= true < 2**31
    return a, b


@pytest.mark.parametrize("pair", BYTES)
def test_a_sum_that_leaves_int32_wraps_as_in_the_kernel(pair) -> None:
    knl = _product(*BYTES[pair])
    a, b = _where_it_wraps(pair)
    fast = np.zeros((1, 1), np.int32)
    Schedule(knl, target="c").use_tensor_core(knl.c).compiled()(a=a, b=b, c=fast)
    assert np.array_equal(fast, _wrapped(a, b))


def test_an_int64_array_gets_the_int32_sum_as_in_the_kernel() -> None:
    knl = _product(np.uint8, np.int8, np.int64)
    a, b = _where_it_wraps("uint8 x int8")
    s = Schedule(knl, target="c")
    plain, fast = np.zeros((2, 1, 1), np.int64)
    s.compiled()(a=a, b=b, c=plain)
    s.use_tensor_core(knl.c).compiled()(a=a, b=b, c=fast)
    assert plain[0, 0] == fast[0, 0] == _wrapped(a, b)[0, 0]


def test_a_sum_over_a_part_of_a_row() -> None:
    @kernel
    def shifted(a: Arr[m, k, np.uint8], b: Arr[k, np.int8], c: Arr[m, np.int32]):
        for i in c.dom:
            c[i] = reduce_sum(
                (I32(0) + a[i, r + 2]) * (I32(0) + b[r]) for r in Fin[k - 2]
            )

    s = Schedule(shifted, target="c").assume(shifted.k >= 2)
    run = s.use_tensor_core(shifted.c).compiled()
    rng = np.random.default_rng(8)
    for terms in (2, 3, 66, 90, 300):
        a, b = _bytes(rng, (3, terms), np.uint8), _bytes(rng, (terms,), np.int8)
        fast = np.zeros(3, np.int32)
        run(a=a, b=b, c=fast)
        assert np.array_equal(fast, _wrapped(a[:, 2:], b[None, :terms - 2])[:, 0])


def test_loop_steps_before_and_after() -> None:
    knl = _product(np.int8, np.int8)
    c = knl.c
    s = Schedule(knl, target="c")
    rng = np.random.default_rng(3)
    a, b = _bytes(rng, (9, 70), np.int8), _bytes(rng, (5, 70), np.int8)
    for steps in (
        s.split(c.i, 4).parallel(c.i.outer).use_tensor_core(c),
        s.use_tensor_core(c).tile(c.i, c.j, 4, 2).parallel(c.i.outer),
        s.use_tensor_core(c).split(c.j, 4).unroll(c.j.inner),
        s.use_tensor_core(c).interchange(c.j, c.i),
    ):
        fast = np.zeros((9, 5), np.int32)
        steps.compiled()(a=a, b=b, c=fast)
        assert np.array_equal(fast, _wrapped(a, b)), steps


def test_a_place_in_an_array_and_a_size_stay_in_64_bits() -> None:
    knl = _product(np.uint8, np.int8)
    c = knl.c
    code = emit_code(Schedule(knl, target="c").split(c.i, 8).use_tensor_core(c))
    assert "int64_t dot_x = (i_inner + i_outer * 8) * k;" in code
    assert "i_outer <= -1 + (7 + m) / 8" in code


# }}}


# {{{ the instruction


def _c_program(tmp_path, pair, flags, source=None):
    """The helper of ``pair`` alone, as a function of a shared library."""
    import ctypes

    types = [t.__name__ for t in BYTES[pair]]
    name, text = tensor_core.dot_helper(*types)
    text = source(text) if source else text
    x, y = types
    (tmp_path / "dot.c").write_text(
        f"{text}\nint32_t run({x}_t const *x, {y}_t const *y, int64_t n)"
        f" {{ return {name}(x, y, n); }}\n"
    )
    library = tmp_path / "dot.so"
    subprocess.run(
        [CC, "-std=gnu99", "-O2", "-shared", "-fPIC", *flags, "-o", library,
         tmp_path / "dot.c"], check=True, capture_output=True,
    )

    def run(a, b):
        call = ctypes.CDLL(str(library)).run
        call.restype = ctypes.c_int32
        return call(
            a.ctypes.data_as(ctypes.c_void_p), b.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(a.size),
        )

    return run


VNNI = ("-mavx512f", "-mavx512bw", "-mavx512vnni")
#: The pairs that go straight to the helpers: the unsigned operand is the first.
HELPERS = ("uint8 x int8", "int8 x int8", "uint8 x uint8")


def _has_vnni() -> bool:
    from loopty.backends.c_isa_simd import preferred_c_vnni_isa

    return preferred_c_vnni_isa() == "avx512_vnni"


@pytest.mark.skipif(CC is None, reason="needs a C compiler")
@pytest.mark.parametrize("pair", HELPERS)
def test_a_processor_without_the_instruction_runs_the_loop(pair, tmp_path) -> None:
    run = _c_program(tmp_path, pair, ())
    a, b = _where_it_wraps(pair)
    assert run(a, b) == _wrapped(a, b)[0, 0]
    rng = np.random.default_rng(5)
    a, b = (_bytes(rng, (1, 77), t) for t in BYTES[pair])
    assert run(a, b) == _wrapped(a, b)[0, 0]


@pytest.mark.skipif(not _has_vnni(), reason="needs a processor with AVX-512 VNNI")
def test_the_instruction_is_what_runs_here(tmp_path) -> None:
    knl = _product(np.uint8, np.int8)
    (tmp_path / "k.c").write_text(
        emit_code(Schedule(knl, target="c").use_tensor_core(knl.c))
    )
    built = subprocess.run(
        [CC, "-std=c99", "-O3", "-march=native", "-S", "-o", "-", tmp_path / "k.c"],
        check=True, capture_output=True, text=True,
    ).stdout
    assert "vpdpbusd" in built
    assert "vpdpbusds" not in built


#: A wrong helper, and the pair that shows it.
PLANTED = {
    "a sum that saturates": (
        "uint8 x int8", lambda c: c.replace("_mm512_dpbusd_", "_mm512_dpbusds_"),
    ),
    "operands in the wrong order": (
        "uint8 x int8", lambda c: c.replace("vx, vy);", "vy, vx);"),
    ),
    "a signed first operand that is not shifted": (
        "int8 x int8", lambda c: c.replace("_mm512_xor_si512(vx, one128)", "vx"),
    ),
    "a shift that is not taken off": (
        "uint8 x uint8", lambda c: c.replace("off[lane]))", "one128))"),
    ),
    "a tail that is left out": (
        "uint8 x int8", lambda c: c.replace("; r < n;", "; r + 64 <= n;", 1),
    ),
}


@pytest.mark.skipif(not _has_vnni(), reason="needs a processor with AVX-512 VNNI")
@pytest.mark.parametrize("fault", PLANTED)
def test_the_comparison_sees_a_wrong_helper(fault, tmp_path) -> None:
    pair, wrong = PLANTED[fault]
    a, b = _where_it_wraps(pair)
    right = _wrapped(a, b)[0, 0]
    for name, source, same in (("good", None, True), ("bad", wrong, False)):
        (tmp_path / name).mkdir()
        run = _c_program(tmp_path / name, pair, VNNI, source)
        assert bool(run(a, b) == right) is same


# }}}


# {{{ what the instruction does not compute


@kernel
def _by_columns(a: Arr[m, k, np.uint8], b: Arr[k, n, np.int8], c: Arr[m, n, np.int32]):
    for i, j in c.dom:
        c[i, j] = reduce_sum((I32(0) + a[i, r]) * (I32(0) + b[r, j]) for r in a.dom[i])


@kernel
def _narrow(a: Arr[m, k, np.uint8], b: Arr[n, k, np.int8], c: Arr[m, n, np.int32]):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[j, r] for r in a.dom[i])


@kernel
def _wide(a: Arr[m, k, np.uint8], b: Arr[n, k, np.int8], c: Arr[m, n, np.int64]):
    for i, j in c.dom:
        c[i, j] = reduce_sum(
            (np.int64(0) + a[i, r]) * (I32(0) + b[j, r]) for r in a.dom[i]
        )


@kernel
def _more(a: Arr[m, k, np.uint8], b: Arr[n, k, np.int8], c: Arr[m, n, np.int32]):
    for i, j in c.dom:
        c[i, j] = I32(1) + reduce_sum(
            (I32(0) + a[i, r]) * (I32(0) + b[j, r]) for r in a.dom[i]
        )


@kernel
def _floats(
    a: Arr[m, k, np.float32], b: Arr[n, k, np.float32], c: Arr[m, n, np.float32]
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[j, r] for r in a.dom[i])


@kernel
def _backwards(a: Arr[m, k, np.uint8], b: Arr[k, np.int8], c: Arr[m, np.int32]):
    for i in c.dom:
        c[i] = reduce_sum(
            (I32(0) + a[i, r]) * (I32(0) + b[k - 1 - r]) for r in a.dom[i]
        )


@pytest.mark.parametrize(("knl", "why", "fix"), [
    (_by_columns, "b[r, j] is not contiguous along r", "with r as its last axis"),
    (_backwards, "is not contiguous along r", "with r as its last axis"),
    (_narrow, "the sum is taken in int16, as NumPy does", "(np.int32(0) + a[i, r])"),
    (_wide, "the sum is taken in int64", "if int32 is what you mean"),
    (_more, "is not written as one sum", "Give the sum a statement of its own"),
    (_floats, "a is float32, and vpdpbusd multiplies int8 and uint8", "Store the"),
], ids=lambda x: getattr(x, "__name__", None))
def test_a_kernel_that_means_something_else_is_refused(knl, why, fix) -> None:
    with pytest.raises(IllegalCast) as said:
        Schedule(knl, target="c").use_tensor_core(knl.c)
    assert why in str(said.value)
    assert fix in str(said.value).partition("Fix:")[2]
    assert said.value.fact.status is Status.REFUTED


def test_the_int16_sum_is_really_another_number() -> None:
    """The reason for the refusal of ``_narrow``, on the kernel in Python."""
    a, b = np.full((1, 2), 255, np.uint8), np.full((1, 2), 127, np.int8)
    c = np.zeros((1, 1), np.int32)
    with np.errstate(over="ignore"):
        _narrow(a, b, c)
    assert c[0, 0] != 2 * 255 * 127


def test_a_condition_in_the_sum_is_refused() -> None:
    @kernel
    def lower(a: Arr[m, k, np.uint8], b: Arr[m, k, np.int8], c: Arr[m, np.int32]):
        for i in c.dom:
            c[i] = reduce_sum(
                (I32(0) + a[i, r]) * (I32(0) + b[i, r]) for r in a.dom[i] if r <= i
            )

    with pytest.raises(UnsupportedTemplateLowering, match="r <= i"):
        Schedule(lower, target="c").use_tensor_core(lower.c)


def test_what_else_it_says_no_to() -> None:
    knl = _product(np.uint8, np.int8)
    s = Schedule(knl, target="c")
    with pytest.raises(ValueError, match="no array of a kernel is bfloat16"):
        s.use_tensor_core(knl.c, isa="avx512_bf16")
    with pytest.raises(ValueError, match="emit_fa3_wgmma_cuda"):
        s.use_tensor_core(knl.c, isa="wgmma")
    with pytest.raises(ValueError, match="isa is 'avx512_vnni', got 'sse'"):
        s.use_tensor_core(knl.c, isa="sse")
    with pytest.raises(ValueError, match="target='c'"):
        Schedule(knl, target="opencl").use_tensor_core(knl.c)
    with pytest.raises(IllegalCast, match="computed by an instruction already"):
        s.use_tensor_core(knl.c).use_tensor_core(knl.c)
    lanes = s.split(knl.c.j, 8).simd(knl.c.j.inner)
    with pytest.raises(IllegalCast, match="is unrolled or in vector lanes"):
        lanes.use_tensor_core(knl.c)
    assert not s.use_tensor_core(knl.c).certify().certified


# }}}
