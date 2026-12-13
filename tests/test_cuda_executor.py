"""A CUDA call's checks on the arrays it is given, without a device.

What a call reads of an array (:class:`~loopty.cuda.executor.ArrayView`: its
address, shape, strides, element size, whether it may be written and on
which device) is made here by hand, and the build is a stand-in, so these
tests need neither nvcc, ``cuda.core`` nor a GPU. They hold the sizes read
off the shapes, the bfloat16 arrays read as ``uint4``, and every refusal,
in words.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from loopty.cuda import executor
from loopty.cuda.build import Build
from loopty.cuda.executor import ArrayView, CudaKernel


def _example() -> object:
    path = Path(__file__).resolve().parent.parent / "examples" / "cuda" / "gemm_bf16.py"
    spec = importlib.util.spec_from_file_location("gemm_bf16_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def gemm(monkeypatch: pytest.MonkeyPatch) -> CudaKernel:
    import loopty.cuda.build

    fake = Build("k", None, b"cubin bytes", (), "", "", cached=False)
    monkeypatch.setattr(loopty.cuda.build, "build_kernel", lambda t_unit: fake)
    return CudaKernel(_example().gemm_kernel())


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
