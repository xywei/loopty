"""A CUDA call's checks on the arrays it is given, without a device.

What a call reads of an array (:class:`~loopty.backends.cuda.executor.ArrayView`: its
address, shape, strides, element size, whether it may be written and on
which device) is made here by hand, and the build is a stand-in, so these
tests need neither nvcc, ``cuda.core`` nor a GPU. They hold the sizes read
off the shapes, the bfloat16 arrays read as ``uint4``, and every refusal,
in words.
"""

from __future__ import annotations

import numpy as np
import pytest
from examples.cuda import gemm_bf16

from loopty.backends.cuda import executor
from loopty.backends.cuda.build import Build
from loopty.backends.cuda.executor import ArrayView, CudaKernel


@pytest.fixture
def gemm(monkeypatch: pytest.MonkeyPatch) -> CudaKernel:
    import loopty.backends.cuda.build

    fake = Build("k", None, b"cubin bytes", (), "", "", cached=False)
    monkeypatch.setattr(
        loopty.backends.cuda.build, "build_kernel", lambda t_unit, **kwargs: fake)
    return CudaKernel(gemm_bf16.gemm_kernel())


def _array(shape: tuple[int, ...], itemsize: int, kind: str = "u", *,
           pointer: int = 1 << 20, device: int | None = 0, readonly: bool = False,
           strides: tuple[int, ...] | None = None) -> ArrayView:
    if strides is None:
        strides = tuple(int(s) for s in np.cumprod((1, *shape[:0:-1]))[::-1])
    return ArrayView(pointer, shape, strides, itemsize, kind, readonly, device)


def _inputs(m: int = 256, n: int = 384, k: int = 128) -> dict[str, ArrayView]:
    return {"A4": _array((m, k), 2), "B4": _array((n, k), 2),
            "C": _array((m, n), 4, "f")}


def test_the_sizes_are_read_off_the_bfloat16_arrays(gemm: CudaKernel) -> None:
    packed = gemm.pack(_inputs(), {}, device=0)
    assert packed.sizes == {"nbi": 2, "nbj": 3, "nkt": 2}
    assert packed.values[:3] == (np.uint64(1 << 20),) * 3
    assert [type(v) for v in packed.values[3:]] == [np.int32] * 3
    assert gemm.launch_shape(packed.sizes) == ((3, 2, 1), (256, 1, 1))
    assert gemm.cubin_sha256 == Build("k", None, b"cubin bytes", (), "", "",
                                      False).sha256


def test_a_size_given_by_name_must_agree(gemm: CudaKernel) -> None:
    with pytest.raises(ValueError, match=r"reads A4 of shape \(384, 16\)"):
        gemm.pack(_inputs(), {"nbi": 3}, device=0)


def test_an_array_of_the_wrong_type_is_refused(gemm: CudaKernel) -> None:
    arrays = {**_inputs(), "C": _array((256, 384), 2, "f")}
    with pytest.raises(ValueError, match="reads C as float32; .* 2-byte elements"):
        gemm.pack(arrays, {}, device=0)


def test_a_k_that_does_not_pack_into_uint4_is_refused(gemm: CudaKernel) -> None:
    arrays = {**_inputs(), "A4": _array((256, 100), 2)}
    with pytest.raises(ValueError, match="reads A4 as uint4 .* multiple of 8"):
        gemm.pack(arrays, {}, device=0)


def test_a_k_that_is_not_whole_tiles_is_refused(gemm: CudaKernel) -> None:
    arrays = {**_inputs(), "A4": _array((256, 72), 2), "B4": _array((384, 72), 2)}
    with pytest.raises(ValueError, match="extent 8[*]nkt; .* 9, which is not a whole"):
        gemm.pack(arrays, {}, device=0)


def test_a_transposed_array_is_refused(gemm: CudaKernel) -> None:
    arrays = {**_inputs(), "C": _array((256, 384), 4, "f", strides=(1, 256))}
    with pytest.raises(ValueError, match=r"reads C with strides \(384, 1\)"):
        gemm.pack(arrays, {}, device=0)


def test_a_misaligned_start_is_refused(gemm: CudaKernel) -> None:
    arrays = {**_inputs(), "A4": _array((256, 128), 2, pointer=(1 << 20) + 8)}
    with pytest.raises(ValueError, match="16-byte boundary; .* 8 bytes past one"):
        gemm.pack(arrays, {}, device=0)


def test_a_read_only_output_is_refused(gemm: CudaKernel) -> None:
    arrays = {**_inputs(), "C": _array((256, 384), 4, "f", readonly=True)}
    with pytest.raises(ValueError, match="writes C; the array passed is read-only"):
        gemm.pack(arrays, {}, device=0)


def test_host_memory_is_refused(gemm: CudaKernel) -> None:
    arrays = {**_inputs(), "B4": _array((384, 128), 2, device=None)}
    with pytest.raises(ValueError, match="reads B4 on device 0; .* on the host"):
        gemm.pack(arrays, {}, device=0)


def test_a_missing_array_is_refused(gemm: CudaKernel) -> None:
    arrays = _inputs()
    del arrays["C"]
    with pytest.raises(TypeError, match="needs the array C"):
        gemm.pack(arrays, {}, device=0)


def test_an_unknown_argument_is_refused_before_anything_is_loaded(
        gemm: CudaKernel) -> None:
    with pytest.raises(TypeError, match="it has no argument D"):
        gemm(D=1)


def test_without_cuda_core_the_extra_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real = builtins.__import__

    def no_cuda(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("cuda"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cuda)
    with pytest.raises(ImportError, match=r'pip install "loopty\[cuda\]"'):
        executor._cuda_core()


def _kernel_with_an_unread_argument() -> object:
    """``y = 2 x``, declared ``(nout, x, unused, n, y)``; the body reads x, n, y."""
    import loopy as lp

    from loopty.backends.cuda import CudaTarget

    knl = lp.make_kernel(
        "{[i]: 0 <= i < n}",
        "y[i] = 2 * x[i]",
        [lp.ValueArg("nout", np.int32),
         lp.GlobalArg("x", np.float64, shape=("n",)),
         lp.GlobalArg("unused", np.float64, shape=("nout",)),
         lp.ValueArg("n", np.int32),
         lp.GlobalArg("y", np.float64, shape=("n",))],
        target=CudaTarget("sm_90"), lang_version=(2018, 2))
    return lp.split_iname(knl, "i", 128, outer_tag="g.0", inner_tag="l.0")


def _fake_build(monkeypatch: pytest.MonkeyPatch) -> None:
    import loopty.backends.cuda.build

    fake = Build("k", None, b"cubin bytes", (), "", "", cached=False)
    monkeypatch.setattr(
        loopty.backends.cuda.build, "build_kernel", lambda t_unit, **kwargs: fake)


def test_the_launch_values_follow_the_generated_signature(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # loopy writes the device function with the arguments its body reads:
    # (x, n, y). A launch lays out exactly those, in that order.
    _fake_build(monkeypatch)
    kernel = CudaKernel(_kernel_with_an_unread_argument())
    arrays = {"x": _array((256,), 8, "f", pointer=1 << 20),
              "unused": _array((8,), 8, "f", pointer=2 << 20),
              "y": _array((256,), 8, "f", pointer=3 << 20)}
    packed = kernel.pack(arrays, {}, device=0)
    assert packed.values == (np.uint64(1 << 20), np.int32(256), np.uint64(3 << 20))
    assert kernel.signature == ("x", "n", "y")
    assert [type(v) for v in packed.values] == [np.uint64, np.int32, np.uint64]
    assert packed.sizes == {"n": 256, "nout": 8}
    # An argument the body does not read is still checked as declared.
    bad = {**arrays, "unused": _array((8,), 4, "f", pointer=2 << 20)}
    with pytest.raises(ValueError, match="reads unused as float64"):
        kernel.pack(bad, {}, device=0)


def test_every_declared_argument_is_in_the_gemm_signature(gemm: CudaKernel) -> None:
    assert gemm.signature == tuple(a.name for a in gemm.arguments)


def test_a_parameter_no_argument_fills_is_refused_when_built(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # A temporary in global memory is a parameter of loopy's device function
    # that its caller allocates; a call of loopty's has nothing to pass there.
    import loopy as lp

    from loopty.backends.cuda import CudaTarget

    knl = lp.make_kernel(
        "{[i]: 0 <= i < n}",
        """
        t[i] = 2 * x[i]
        y[i] = t[i] + 1
        """,
        [lp.GlobalArg("x", np.float64, shape=("n",)),
         lp.GlobalArg("y", np.float64, shape=("n",)),
         lp.TemporaryVariable("t", np.float64, shape=("n",),
                              address_space=lp.AddressSpace.GLOBAL),
         lp.ValueArg("n", np.int32)],
        target=CudaTarget("sm_90"), lang_version=(2018, 2))
    knl = lp.split_iname(knl, "i", 128, outer_tag="g.0", inner_tag="l.0")
    _fake_build(monkeypatch)
    with pytest.raises(ValueError, match=r"takes t, which is not an argument") as err:
        CudaKernel(knl)
    assert "void loopy_kernel(double const *__restrict__ x" in str(err.value)


def test_a_launch_refuses_sizes_its_code_is_not_for(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import loopy as lp

    _fake_build(monkeypatch)
    kernel = CudaKernel(lp.assume(_kernel_with_an_unread_argument(), "n <= 128"))

    def arrays(n: int) -> dict[str, ArrayView]:
        return {"x": _array((n,), 8, "f"), "unused": _array((8,), 8, "f"),
                "y": _array((n,), 8, "f")}

    assert kernel.pack(arrays(128), {}, device=0).sizes["n"] == 128
    with pytest.raises(ValueError, match="generated for sizes in .* here n = 256"):
        kernel.pack(arrays(256), {}, device=0)


def test_a_loopy_kernel_with_32_bit_indices_refuses_more_cells(
        monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_build(monkeypatch)
    kernel = CudaKernel(_kernel_with_an_unread_argument())
    arrays = {"x": _array((256,), 8, "f"), "unused": _array((2**31,), 8, "f"),
              "y": _array((256,), 8, "f")}
    with pytest.raises(ValueError, match="unused spans 2147483648 cells, and this"):
        kernel.pack(arrays, {}, device=0)


def test_loopty_s_own_kernels_are_launched_with_64_bit_sizes(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from loopty import Arr, Fin, Schedule, kernel

    @kernel
    def double(x: Arr[Fin[n], np.int8], y: Arr[Fin[n], np.int8]):  # noqa: F821
        for i in y.dom:
            y[i] = 2 * x[i]

    _fake_build(monkeypatch)
    much = {name: _array((2**32,), 1, "i") for name in "xy"}
    wide = CudaKernel(Schedule(double, target="cuda:sm_80").kernel)
    packed = wide.pack(much, {}, device=0)
    assert [v for v in packed.values if type(v) is np.int64] == [2**32]
    plan = Schedule(double, target="cuda:sm_80").assume(double.n <= 4096)
    with pytest.raises(ValueError, match="here n = 4294967296"):
        CudaKernel(plan.kernel).pack(much, {}, device=0)
