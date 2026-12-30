"""Host-runnable unit tests for CUDA executor & launcher interop fast paths.

Verifies without requiring a GPU, nvcc, PyTorch, or ``cuda.core``:
1. Native ``bfloat16``, ``float8_e4m3fn``, and ``float8_e5m2`` support in
   ``ArrayView`` / ``_view()`` / ``_as_read()`` and ``launcher.py``, plus strict
   refusal of ``float16`` <-> ``bfloat16`` and ``float8_e4m3fn`` <-> ``float8_e5m2``
   aliasing while preserving explicit 16-byte ``uint4`` vector rereading.
2. Direct acceptance of ``torch.cuda.Stream`` (``.cuda_stream``), CuPy
   ``Stream`` (``.ptr``), ``__cuda_stream__``, ``cuda.core.Stream``, and raw
   integer stream handles.
3. Compile-time ISL ``AstExpr`` -> Python bytecode predicate compilation and
   compile-time ``launch_shape`` / layout codegen: ZERO ``islpy`` or
   ``eval_expr`` calls across 100+ unseen ``seq_len`` values, with 100% exact
   parity against ISL on valid and invalid inputs.
4. CUDA-Graph-safe ``_kernel()`` idempotency (no repeated ``device.set_current()``),
   ``prepare_launch()`` / ``launch_raw()``, and ``CompiledCudaKernel.prepare()``.
"""

from __future__ import annotations

import ctypes
import sys
import types
from dataclasses import dataclass
from typing import Any, cast

import islpy as isl
import loopy as lp
import numpy as np
import pytest
from examples.cuda import gemm_bf16

from loopty.backends.cuda import CudaTarget, executor, launcher
from loopty.backends.cuda.build import Build
from loopty.backends.cuda.executor import ArrayView, CudaKernel, PreparedLaunch
from loopty.backends.cuda.launcher import CompiledCudaKernel
from loopty.backends.cuda.mma_ptx import EmittedCudaKernel

# {{{ Helpers & mocks


def _fake_build(monkeypatch: pytest.MonkeyPatch) -> None:
    import loopty.backends.cuda.build

    fake = Build("k", None, b"cubin bytes", (), "", "", cached=False)
    monkeypatch.setattr(
        loopty.backends.cuda.build,
        "build_kernel",
        lambda t_unit, **kwargs: fake,
    )


def _c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    return tuple(int(s) for s in np.cumprod((1, *shape[:0:-1]))[::-1])


def _view_of(
    shape: tuple[int, ...],
    itemsize: int,
    kind: str,
    *,
    dtype_name: str = "",
    pointer: int = 1 << 20,
    device: int | None = 0,
    readonly: bool = False,
    strides: tuple[int, ...] | None = None,
) -> ArrayView:
    return ArrayView(
        pointer,
        shape,
        _c_strides(shape) if strides is None else strides,
        itemsize,
        kind,
        readonly,
        device,
        dtype_name=dtype_name,
    )


def _make_1d_kernel(
    dtype: Any,
    *,
    assumptions: str = "",
    name: str = "scale_1d",
) -> lp.TranslationUnit:
    knl = lp.make_kernel(
        "{[i]: 0 <= i < seq_len}",
        "y[i] = x[i]",
        [
            lp.GlobalArg("x", dtype, shape=("seq_len",)),
            lp.GlobalArg("y", dtype, shape=("seq_len",)),
            lp.ValueArg("seq_len", np.int32),
        ],
        target=CudaTarget("sm_90"),
        name=name,
        lang_version=(2018, 2),
    )
    knl = lp.split_iname(knl, "i", 128, outer_tag="g.0", inner_tag="l.0")
    if assumptions:
        knl = lp.assume(knl, assumptions)
    return knl


def _make_2param_kernel(
    assumptions: str = "",
    *,
    name: str = "decode_step",
) -> lp.TranslationUnit:
    knl = lp.make_kernel(
        "[seq_len, max_len] -> {[i]: 0 <= i < seq_len}",
        "y[i] = x[i]",
        [
            lp.GlobalArg("x", np.float16, shape=("seq_len",)),
            lp.GlobalArg("y", np.float16, shape=("seq_len",)),
            lp.ValueArg("seq_len", np.int32),
            lp.ValueArg("max_len", np.int32),
        ],
        target=CudaTarget("sm_90"),
        name=name,
        lang_version=(2018, 2),
    )
    knl = lp.split_iname(knl, "i", 128, outer_tag="g.0", inner_tag="l.0")
    if assumptions:
        knl = lp.assume(knl, assumptions)
    return knl


class _FakeTorchDType:
    def __init__(self, text: str) -> None:
        self._text = text

    def __str__(self) -> str:
        return self._text


@dataclass
class _FakeTorchDevice:
    type: str = "cuda"
    index: int = 0


class _FakeTorchTensor:
    def __init__(
        self,
        ptr: int,
        shape: tuple[int, ...],
        dtype_str: str,
        *,
        strides: tuple[int, ...] | None = None,
        device_type: str = "cuda",
        device_index: int = 0,
        contiguous: bool = True,
    ) -> None:
        self._ptr = ptr
        self.shape = shape
        self.dtype = _FakeTorchDType(dtype_str)
        self._strides = _c_strides(shape) if strides is None else strides
        self.device = _FakeTorchDevice(device_type, device_index)
        self.is_cuda = device_type == "cuda"
        self._contiguous = contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def stride(self) -> tuple[int, ...]:
        return self._strides

    def is_contiguous(self) -> bool:
        return self._contiguous


class _FakeStridedMemoryView:
    def __init__(
        self,
        *,
        ptr: int,
        shape: tuple[int, ...],
        strides: tuple[int, ...] | None,
        dtype: Any,
        readonly: bool = False,
        device_id: int = 0,
        is_device_accessible: bool = True,
    ) -> None:
        self.ptr = ptr
        self.shape = shape
        self.strides = strides
        self.dtype = dtype
        self.readonly = readonly
        self.device_id = device_id
        self.is_device_accessible = is_device_accessible


def _install_fake_cuda_core(
    monkeypatch: pytest.MonkeyPatch,
    *,
    view_factory: Any = None,
    with_from_handle: bool = True,
) -> dict[str, Any]:
    """Install a lightweight fake ``cuda.core`` into ``sys.modules``."""
    events: dict[str, Any] = {
        "set_current": 0,
        "from_cubin": 0,
        "create_stream": [],
        "from_handle": [],
        "view_streams": [],
        "launches": [],
    }

    class FakeStream:
        def __init__(self, handle: int) -> None:
            self.handle = handle

    if with_from_handle:

        def _from_handle(cls: type[FakeStream], ptr: int) -> FakeStream:
            events["from_handle"].append(ptr)
            return cls(ptr)

        setattr(FakeStream, "from_handle", classmethod(_from_handle))

    class FakeDevice:
        def __init__(self, device_id: int) -> None:
            self.device_id = device_id

        def set_current(self) -> None:
            events["set_current"] += 1

        def create_stream(self, obj: Any) -> FakeStream:
            proto = obj.__cuda_stream__()
            events["create_stream"].append(proto)
            return FakeStream(int(proto[1]))

    class FakeObjectCode:
        def __init__(self, cubin: bytes, name: str) -> None:
            self.cubin = cubin
            self.name = name

        @classmethod
        def from_cubin(cls, cubin: bytes, *, name: str) -> FakeObjectCode:
            events["from_cubin"] += 1
            return cls(cubin, name)

        def get_kernel(self, name: str) -> str:
            return f"fn:{name}"

    class FakeLaunchConfig:
        def __init__(
            self, *, grid: tuple[int, ...], block: tuple[int, ...]
        ) -> None:
            self.grid = grid
            self.block = block

    class FakeSMV:
        @classmethod
        def from_any_interface(cls, value: Any, *, stream_ptr: int) -> Any:
            events["view_streams"].append(stream_ptr)
            if view_factory is None:
                raise TypeError("no view_factory configured")
            return view_factory(value, stream_ptr)

    def fake_launch(
        stream: FakeStream, config: FakeLaunchConfig, fn: str, *args: Any
    ) -> None:
        events["launches"].append((stream.handle, config.grid, config.block, fn, args))

    cuda_pkg: Any = types.ModuleType("cuda")
    core_mod: Any = types.ModuleType("cuda.core")
    utils_mod: Any = types.ModuleType("cuda.core.utils")

    core_mod.Device = FakeDevice
    core_mod.Stream = FakeStream
    core_mod.ObjectCode = FakeObjectCode
    core_mod.LaunchConfig = FakeLaunchConfig
    core_mod.LEGACY_DEFAULT_STREAM = FakeStream(0)
    core_mod.launch = fake_launch
    core_mod.utils = utils_mod
    utils_mod.StridedMemoryView = FakeSMV
    cuda_pkg.core = core_mod

    monkeypatch.setitem(sys.modules, "cuda", cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.core", core_mod)
    monkeypatch.setitem(sys.modules, "cuda.core.utils", utils_mod)
    return events


# }}}


# {{{ 1. Native bfloat16 & float8_e4m3fn / float8_e5m2 support & strictness


@pytest.mark.parametrize(
    ("view_dtype", "torch_dtype", "expected_size", "expected_name"),
    [
        # Direct PyTorch dtype object
        (_FakeTorchDType("torch.bfloat16"), "torch.bfloat16", 2, "bfloat16"),
        (
            _FakeTorchDType("torch.float8_e4m3fn"),
            "torch.float8_e4m3fn",
            1,
            "float8_e4m3fn",
        ),
        (
            _FakeTorchDType("torch.float8_e5m2"),
            "torch.float8_e5m2",
            1,
            "float8_e5m2",
        ),
        # DLPack (code, bits, lanes) tuples
        ((4, 16, 1), "torch.bfloat16", 2, "bfloat16"),
        ((10, 8, 1), "torch.float8_e4m3fn", 1, "float8_e4m3fn"),
        ((12, 8, 1), "torch.float8_e5m2", 1, "float8_e5m2"),
        # view.dtype is None (must NOT fall into np.dtype(None) -> float64!)
        (None, "torch.bfloat16", 2, "bfloat16"),
        (None, "torch.float8_e4m3fn", 1, "float8_e4m3fn"),
        (None, "torch.float8_e5m2", 1, "float8_e5m2"),
        # cuda.core opaque void fallback upgraded via value.dtype
        (np.dtype("V2"), "torch.bfloat16", 2, "bfloat16"),
        (np.dtype("V1"), "torch.float8_e4m3fn", 1, "float8_e4m3fn"),
        (np.dtype("V1"), "torch.float8_e5m2", 1, "float8_e5m2"),
        # String aliases
        ("bfloat16", "torch.bfloat16", 2, "bfloat16"),
        ("bf16", "torch.bfloat16", 2, "bfloat16"),
        ("fp8_e4m3fn", "torch.float8_e4m3fn", 1, "float8_e4m3fn"),
        ("fp8_e5m2", "torch.float8_e5m2", 1, "float8_e5m2"),
    ],
)
def test_view_recognizes_bfloat16_and_float8_without_ml_dtypes(
    monkeypatch: pytest.MonkeyPatch,
    view_dtype: Any,
    torch_dtype: str,
    expected_size: int,
    expected_name: str,
) -> None:
    tensor = _FakeTorchTensor(0x40000, (16, 64), torch_dtype)
    _install_fake_cuda_core(
        monkeypatch,
        view_factory=lambda val, sp: _FakeStridedMemoryView(
            ptr=val.data_ptr(),
            shape=val.shape,
            strides=None,
            dtype=view_dtype,
            device_id=0,
        ),
    )
    av = executor._view(tensor, 1)
    assert av.pointer == 0x40000
    assert av.shape == (16, 64)
    assert av.strides == (64, 1)
    assert av.itemsize == expected_size
    assert av.kind == "f"
    assert av.dtype_name == expected_name
    assert av.device == 0


def test_view_torch_fallback_when_strided_memory_view_rejects_narrow_float(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _reject(val: Any, sp: int) -> Any:
        raise TypeError("unsupported DLPack dtype")

    _install_fake_cuda_core(monkeypatch, view_factory=_reject)
    bf16_gpu = _FakeTorchTensor(0x80000, (8, 32), "torch.bfloat16", device_index=1)
    av = executor._view(bf16_gpu, 1)
    assert av == ArrayView(
        0x80000, (8, 32), (32, 1), 2, "f", False, 1, dtype_name="bfloat16"
    )

    fp8_gpu = _FakeTorchTensor(0x90000, (4, 16), "torch.float8_e4m3fn")
    av8 = executor._view(fp8_gpu, 1)
    assert av8.itemsize == 1 and av8.kind == "f" and av8.dtype_name == "float8_e4m3fn"

    # Host tensor must still report device=None so _as_read refuses it.
    bf16_cpu = _FakeTorchTensor(0xA0000, (8, 32), "torch.bfloat16", device_type="cpu")
    assert executor._view(bf16_cpu, 1).device is None


def test_view_ml_dtypes_if_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    ml_dtypes = pytest.importorskip("ml_dtypes")
    for raw, size, name in (
        (ml_dtypes.bfloat16, 2, "bfloat16"),
        (ml_dtypes.float8_e4m3fn, 1, "float8_e4m3fn"),
        (ml_dtypes.float8_e5m2, 1, "float8_e5m2"),
    ):
        _install_fake_cuda_core(
            monkeypatch,
            view_factory=lambda val, sp, dt=np.dtype(raw): _FakeStridedMemoryView(
                ptr=0x10000, shape=(32,), strides=(1,), dtype=dt, device_id=0
            ),
        )
        av = executor._view(object(), 1)
        assert av.itemsize == size
        assert av.kind == "f"
        assert av.dtype_name == name


def test_as_read_strictly_distinguishes_float16_bfloat16_int16_uint16_and_fp8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_build(monkeypatch)
    fp16_kernel = CudaKernel(_make_1d_kernel(np.float16, name="fp16_copy"))

    # float16 kernel accepts float16 (tagged and legacy untagged)
    fp16_ok = _view_of((64,), 2, "f", dtype_name="float16")
    fp16_legacy = _view_of((64,), 2, "f")
    assert fp16_kernel.pack({"x": fp16_ok, "y": fp16_ok}, {}, device=0).sizes == {
        "seq_len": 64
    }
    legacy_packed = fp16_kernel.pack(
        {"x": fp16_legacy, "y": fp16_legacy}, {}, device=0
    )
    assert legacy_packed.sizes == {"seq_len": 64}

    # float16 kernel MUST REFUSE bfloat16, int16, uint16 (all 2-byte!)
    bf16_view = _view_of((64,), 2, "f", dtype_name="bfloat16")
    bf16_void_kind = _view_of((64,), 2, "V", dtype_name="bfloat16")
    int16_view = _view_of((64,), 2, "i", dtype_name="int16")
    uint16_view = _view_of((64,), 2, "u", dtype_name="uint16")
    for bad in (bf16_view, bf16_void_kind, int16_view, uint16_view):
        with pytest.raises(ValueError, match="reads x as float16"):
            fp16_kernel.pack({"x": bad, "y": fp16_ok}, {}, device=0)

    # bfloat16 argument MUST ACCEPT bfloat16 and REFUSE float16 / int16 / uint16
    bf16_arg = executor._Argument(
        "x", np.dtype("V2"), True, ("seq_len",), (1,), False, dtype_name="bfloat16"
    )
    assert fp16_kernel._as_read(bf16_arg, bf16_view, 0) == bf16_view
    assert fp16_kernel._as_read(bf16_arg, bf16_void_kind, 0) == bf16_void_kind
    for bad in (fp16_ok, fp16_legacy, int16_view, uint16_view):
        with pytest.raises(ValueError, match="reads x as bfloat16"):
            fp16_kernel._as_read(bf16_arg, bad, 0)

    # float8_e4m3fn vs float8_e5m2 vs int8 / uint8: zero silent aliasing!
    fp8_e4_arg = executor._Argument(
        "w", np.dtype("V1"), True, ("seq_len",), (1,), False, dtype_name="float8_e4m3fn"
    )
    fp8_e5_arg = executor._Argument(
        "w", np.dtype("V1"), True, ("seq_len",), (1,), False, dtype_name="float8_e5m2"
    )
    e4_view = _view_of((64,), 1, "f", dtype_name="float8_e4m3fn")
    e5_view = _view_of((64,), 1, "f", dtype_name="float8_e5m2")
    u8_view = _view_of((64,), 1, "u", dtype_name="uint8")
    i8_view = _view_of((64,), 1, "i", dtype_name="int8")

    assert fp16_kernel._as_read(fp8_e4_arg, e4_view, 0) == e4_view
    for bad in (e5_view, u8_view, i8_view):
        with pytest.raises(ValueError, match="reads w as float8_e4m3fn"):
            fp16_kernel._as_read(fp8_e4_arg, bad, 0)

    assert fp16_kernel._as_read(fp8_e5_arg, e5_view, 0) == e5_view
    for bad in (e4_view, u8_view, i8_view):
        with pytest.raises(ValueError, match="reads w as float8_e5m2"):
            fp16_kernel._as_read(fp8_e5_arg, bad, 0)

    # uint8 kernel MUST REFUSE float8_e4m3fn / float8_e5m2
    u8_kernel = CudaKernel(_make_1d_kernel(np.uint8, name="u8_copy"))
    for bad in (e4_view, e5_view):
        with pytest.raises(ValueError, match="reads x as uint8"):
            u8_kernel.pack({"x": bad, "y": u8_view}, {}, device=0)


def test_uint4_vector_rereading_accepts_bfloat16_and_fp8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_build(monkeypatch)
    gemm = CudaKernel(gemm_bf16.gemm_kernel())
    c_view = _view_of((256, 384), 4, "f", dtype_name="float32")

    # 8x bfloat16 (2 bytes each) packs into 16-byte uint4
    a_bf16 = _view_of((256, 128), 2, "f", dtype_name="bfloat16")
    b_bf16 = _view_of((384, 128), 2, "f", dtype_name="bfloat16")
    packed_bf16 = gemm.pack({"A4": a_bf16, "B4": b_bf16, "C": c_view}, {}, device=0)
    assert packed_bf16.sizes == {"nbi": 2, "nbj": 3, "nkt": 2}

    # 16x float8_e4m3fn / float8_e5m2 (1 byte each) packs into 16-byte uint4
    a_e4 = _view_of((256, 256), 1, "f", dtype_name="float8_e4m3fn")
    b_e5 = _view_of((384, 256), 1, "f", dtype_name="float8_e5m2")
    packed_fp8 = gemm.pack({"A4": a_e4, "B4": b_e5, "C": c_view}, {}, device=0)
    assert packed_fp8.sizes == {"nbi": 2, "nbj": 3, "nkt": 2}


def test_launcher_type_checks_bfloat16_and_float8_strictly() -> None:
    class _FakeArray:
        def __init__(
            self,
            shape: tuple[int, ...],
            dtype: str,
            strides_bytes: tuple[int, ...] | None = None,
        ) -> None:
            self.shape = shape
            self.dtype = dtype
            self.strides = strides_bytes
            self.data = types.SimpleNamespace(ptr=0x20000)

    bf16_torch = _FakeTorchTensor(0x10000, (4, 8), "torch.bfloat16")
    fp16_torch = _FakeTorchTensor(0x10000, (4, 8), "torch.float16")
    e4_arr = _FakeArray((4, 8), "float8_e4m3fn", (8, 1))
    e5_arr = _FakeArray((4, 8), "float8_e5m2", (8, 1))
    noncontig_e4 = _FakeArray((4, 8), "float8_e4m3fn", (1, 4))

    assert launcher._cptr("k", "Q", bf16_torch, "bfloat16").value == 0x10000
    assert launcher._cptr("k", "W", e4_arr, "float8_e4m3fn").value == 0x20000
    assert launcher._cptr("k", "W", e5_arr, "float8_e5m2").value == 0x20000

    with pytest.raises(ValueError, match="reads Q as float16.*bfloat16"):
        launcher._cptr("k", "Q", bf16_torch, "float16")
    with pytest.raises(ValueError, match="reads Q as bfloat16.*float16"):
        launcher._cptr("k", "Q", fp16_torch, "bfloat16")
    with pytest.raises(ValueError, match="reads W as float8_e4m3fn.*float8_e5m2"):
        launcher._cptr("k", "W", e5_arr, "float8_e4m3fn")
    with pytest.raises(ValueError, match="C-contiguous"):
        launcher._cptr("k", "W", noncontig_e4, "float8_e4m3fn")


# }}}


# {{{ 2. Direct torch.cuda.Stream / CuPy Stream / raw stream handle acceptance


class _FakeTorchStream:
    def __init__(self, cuda_stream: int) -> None:
        self.cuda_stream = cuda_stream


class _FakeCupyStream:
    def __init__(self, ptr: int) -> None:
        self.ptr = ptr


class _FakeCudaStreamProto:
    def __init__(self, ptr: int) -> None:
        self._ptr = ptr

    def __cuda_stream__(self) -> tuple[int, int]:
        return (0, self._ptr)


@pytest.mark.parametrize(
    "extract", [executor._extract_stream_ptr, launcher._extract_stream_ptr]
)
def test_extract_stream_ptr_supports_all_ecosystems_and_rejects_bad(
    extract: Any,
) -> None:
    assert extract(None) == 0
    assert extract(0) == 0
    assert extract(0x1234) == 0x1234
    assert extract(np.int64(0x5678)) == 0x5678
    assert extract(_FakeTorchStream(0xCAFE)) == 0xCAFE
    assert extract(_FakeTorchStream(0)) == 0
    assert extract(_FakeCupyStream(0xBEEF)) == 0xBEEF
    assert extract(_FakeCudaStreamProto(0xDEAD)) == 0xDEAD
    assert extract(types.SimpleNamespace(handle=0xF00D)) == 0xF00D

    with pytest.raises(TypeError, match="bool"):
        extract(True)
    with pytest.raises(ValueError, match="non-negative"):
        extract(-1)
    with pytest.raises(TypeError, match="cannot extract CUDA stream handle"):
        extract("not_a_stream")


@pytest.mark.parametrize("with_from_handle", [True, False])
def test_cuda_kernel_call_accepts_torch_cupy_proto_and_int_streams(
    monkeypatch: pytest.MonkeyPatch,
    with_from_handle: bool,
) -> None:
    _fake_build(monkeypatch)
    events = _install_fake_cuda_core(
        monkeypatch,
        view_factory=lambda val, sp: _FakeStridedMemoryView(
            ptr=val.data_ptr(), shape=val.shape, strides=None, dtype=np.float16
        ),
        with_from_handle=with_from_handle,
    )
    knl = CudaKernel(_make_1d_kernel(np.float16, name="stream_test"))
    x = _FakeTorchTensor(0x10000, (128,), "torch.float16")
    y = _FakeTorchTensor(0x20000, (128,), "torch.float16")

    knl(x=x, y=y, stream=_FakeTorchStream(0xCAFE))
    knl(x=x, y=y, stream=_FakeCupyStream(0xBEEF))
    knl(x=x, y=y, stream=_FakeCudaStreamProto(0xDEAD))
    knl(x=x, y=y, stream=0xABCD)
    knl(x=x, y=y, stream=_FakeTorchStream(0))
    knl(x=x, y=y, stream=None)

    launched_handles = [entry[0] for entry in events["launches"]]
    assert launched_handles == [0xCAFE, 0xBEEF, 0xDEAD, 0xABCD, 0, 0]
    # DLPack stream_ptr receives the exact handle (and 1 for legacy default stream 0).
    assert events["view_streams"] == [
        0xCAFE, 0xCAFE,
        0xBEEF, 0xBEEF,
        0xDEAD, 0xDEAD,
        0xABCD, 0xABCD,
        1, 1,
        1, 1,
    ]
    if with_from_handle:
        assert events["from_handle"] == [0xCAFE, 0xBEEF, 0xDEAD, 0xABCD]
    else:
        assert events["create_stream"] == [
            (0, 0xCAFE),
            (0, 0xBEEF),
            (0, 0xDEAD),
            (0, 0xABCD),
        ]


# }}}


# {{{ 3. Zero-ISL compile-time codegen across 100+ unseen seq_len values


def _isl_oracle_allows(assumed_set: isl.Set, sizes: dict[str, int]) -> bool:
    here = assumed_set
    for name, value in sizes.items():
        at = assumed_set.find_dim_by_name(isl.dim_type.param, name)
        if at >= 0:
            here = here.fix_val(
                isl.dim_type.param, at, isl.Val.int_from_si(here.get_ctx(), value)
            )
    return not here.is_empty()


def test_zero_isl_and_zero_eval_expr_across_100_plus_unseen_seq_lens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Across 100+ unseen decode seq_lens, ZERO islpy or eval_expr calls occur."""
    import loopty.ir.expr as expr_mod
    import loopty.verify.named as named_mod

    _fake_build(monkeypatch)
    # Realistic LLM decode constraint:
    # seq_len >= 1, seq_len <= max_len, seq_len % 16 == 0
    t_unit = _make_2param_kernel(
        "seq_len >= 1 and seq_len <= max_len and seq_len mod 16 = 0"
    )
    oracle_set = named_mod.as_isl_set(t_unit.default_entrypoint.assumptions).params()
    kernel = CudaKernel(t_unit)
    assert kernel._assumed_pred is not None

    invalid_cases = [
        (1, 128),    # not divisible by 16
        (15, 128),   # not divisible by 16
        (17, 128),   # not divisible by 16
        (144, 128),  # seq_len > max_len
        (0, 128),    # seq_len < 1
        (256, 64),   # seq_len > max_len
    ]
    # Verify oracle agrees on every invalid case BEFORE arming ISL tripwire.
    for seq_len, max_len in invalid_cases:
        assert not _isl_oracle_allows(
            oracle_set, {"seq_len": seq_len, "max_len": max_len}
        )

    # Arm tripwires: any runtime ISL or eval_expr call MUST fail immediately!
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("runtime ISL / eval_expr must NOT be called on fast path")

    monkeypatch.setattr(named_mod, "as_isl_set", _boom)
    monkeypatch.setattr(isl.Val, "int_from_si", _boom)
    monkeypatch.setattr(expr_mod, "eval_expr", _boom)

    # 120 distinct unseen valid seq_len values: 16, 32, ..., 1920
    for step in range(1, 121):
        seq_len = step * 16
        max_len = seq_len + (step % 5) * 32
        x = _view_of((seq_len,), 2, "f", dtype_name="float16")
        y = _view_of((seq_len,), 2, "f", dtype_name="float16")
        packed = kernel.pack({"x": x, "y": y}, {"max_len": max_len}, device=0)
        assert packed.sizes == {"seq_len": seq_len, "max_len": max_len}
        grid, block = kernel.launch_shape(packed.sizes)
        assert grid == ((seq_len + 127) // 128, 1, 1)
        assert block == (128, 1, 1)

    # Invalid unseen seq_len values MUST raise exact ValueError (also zero ISL!)
    for seq_len, max_len in invalid_cases:
        x = _view_of((seq_len,), 2, "f", dtype_name="float16")
        y = _view_of((seq_len,), 2, "f", dtype_name="float16")
        pat = (
            rf"generated for sizes in .* here max_len = {max_len}, seq_len = {seq_len}"
        )
        with pytest.raises(ValueError, match=pat):
            kernel.pack({"x": x, "y": y}, {"max_len": max_len}, device=0)


@pytest.mark.parametrize(
    "assumption",
    [
        "",
        "seq_len >= 0",
        "seq_len >= 1 and seq_len <= 128",
        "seq_len >= 1 and seq_len mod 16 = 0",
        "exists k : seq_len = 3*k + 1 and seq_len >= 1 and seq_len <= 100",
        "seq_len >= 1 and seq_len <= max_len and (max_len - seq_len) mod 4 = 0",
    ],
)
def test_compiled_assumed_predicate_matches_isl_oracle_exhaustively(
    monkeypatch: pytest.MonkeyPatch,
    assumption: str,
) -> None:
    import loopty.verify.named as named_mod

    _fake_build(monkeypatch)
    t_unit = _make_2param_kernel(assumption)
    oracle_set = named_mod.as_isl_set(t_unit.default_entrypoint.assumptions).params()
    kernel = CudaKernel(t_unit)
    assert kernel._assumed_pred is not None

    # Compute oracle truth table BEFORE arming ISL tripwire
    seq_vals = (
        -4, -1, 0, 1, 2, 3, 4, 7, 8, 10, 15, 16, 31, 32, 33, 64, 72, 97, 100, 128, 129
    )
    test_points = [
        {"seq_len": s, "max_len": m}
        for s in seq_vals
        for m in (0, 16, 64, 100, 128)
    ]
    expected = [_isl_oracle_allows(oracle_set, pt) for pt in test_points]

    # Arm ISL tripwire: zero ISL allowed when evaluating compiled predicate
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("runtime ISL must NOT be called")

    monkeypatch.setattr(named_mod, "as_isl_set", _boom)
    monkeypatch.setattr(isl.Val, "int_from_si", _boom)

    for pt, want_ok in zip(test_points, expected, strict=True):
        if want_ok:
            kernel._check_assumed(pt)
        else:
            with pytest.raises(ValueError, match="generated for sizes in"):
                kernel._check_assumed(pt)


def test_compiled_disjunctive_and_floor_div_isl_ast_predicates() -> None:
    """Disjunctions, min/max, and floor-div ISL sets compile to exact bytecode."""
    sets = [
        "[n, m] -> { : (n >= 1 and n <= 32) or (n >= 64 and n <= m and n mod 8 = 0) }",
        "[n, m] -> { : n >= -6 and (n + 2) mod 3 = 0 and n <= min(m, 40) }",
        "[n, m] -> { : floor(n / 4) >= 2 and floor(m / 3) <= 10 and n <= m }",
    ]
    pts = [
        {"n": n, "m": m}
        for n in (-6, -5, -4, -2, 0, 1, 7, 8, 16, 32, 33, 40, 64, 72, 80, 96)
        for m in (0, 16, 30, 33, 64, 80)
    ]
    for set_str in sets:
        st = isl.Set(set_str).params().coalesce()
        build = isl.AstBuild.from_context(isl.Set.universe(st.get_space()))
        py_ast = executor._isl_ast_expr_to_py_ast(build.expr_from_set(st))
        fn = executor._compile_py_expr_fn(
            executor._call_builtin_ast("bool", [py_ast]),
            fn_name="_pred",
            filename="<test:isl>",
        )
        for pt in pts:
            assert bool(fn(pt)) == _isl_oracle_allows(st, pt), (set_str, pt)


# }}}


# {{{ 4. CUDA-Graph-safe _kernel(), prepare_launch(), launch_raw(), prepare()


def test_kernel_idempotency_and_prepare_launch_cuda_graph_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import loopty.ir.expr as expr_mod
    import loopty.verify.named as named_mod

    _fake_build(monkeypatch)
    events = _install_fake_cuda_core(
        monkeypatch,
        view_factory=lambda val, sp: _FakeStridedMemoryView(
            ptr=val.data_ptr(), shape=val.shape, strides=None, dtype=val.dtype
        ),
    )
    knl = CudaKernel(
        _make_1d_kernel(np.float16, assumptions="seq_len >= 1", name="g_knl")
    )
    x = _FakeTorchTensor(0x10000, (256,), "torch.float16")
    y = _FakeTorchTensor(0x20000, (256,), "torch.float16")

    # Pre-load & validate BEFORE CUDA Graph capture
    prepared = knl.prepare_launch(x=x, y=y, stream=_FakeTorchStream(0xAAA))
    assert isinstance(prepared, PreparedLaunch)
    assert prepared.kernel_name == "g_knl"
    assert prepared.grid == (2, 1, 1)
    assert prepared.block == (128, 1, 1)
    assert prepared.sizes == {"seq_len": 256}
    assert not prepared.empty
    assert events["set_current"] == 1
    assert events["from_cubin"] == 1

    # Inside simulated CUDA Graph capture: ZERO set_current, ZERO from_cubin,
    # ZERO ISL, ZERO eval_expr!
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("forbidden side effect inside CUDA Graph capture")

    monkeypatch.setattr(named_mod, "as_isl_set", _boom)
    monkeypatch.setattr(isl.Val, "int_from_si", _boom)
    monkeypatch.setattr(expr_mod, "eval_expr", _boom)

    capture_stream = _FakeTorchStream(0xBBB)
    for _ in range(10):
        knl.launch_raw(prepared, stream=capture_stream)
    # Regular __call__ after initial load also NEVER calls device.set_current() again!
    knl(x=x, y=y, stream=capture_stream)

    assert events["set_current"] == 1
    assert events["from_cubin"] == 1
    assert len(events["launches"]) == 11
    for handle, grid, block, fn, args in events["launches"]:
        assert handle == 0xBBB
        assert grid == (2, 1, 1)
        assert block == (128, 1, 1)
        assert fn == "fn:g_knl"
        assert args == prepared.values


def test_prepare_launch_host_only_and_launch_raw_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_build(monkeypatch)
    knl = CudaKernel(_make_1d_kernel(np.float16, name="host_prep"))
    x = _view_of((64,), 2, "f", dtype_name="float16", pointer=0x10000)
    y = _view_of((64,), 2, "f", dtype_name="float16", pointer=0x20000)

    # load=False works with zero cuda.core installed!
    prep = knl.prepare_launch({"x": x, "y": y}, load=False)
    assert prep.grid == (1, 1, 1)
    assert prep.block == (128, 1, 1)
    assert prep.values == (np.uint64(0x10000), np.uint64(0x20000), np.int32(64))

    # Empty shape produces empty=True and launch_raw is a no-op
    x0 = _view_of((0,), 2, "f", dtype_name="float16", pointer=0x10000)
    y0 = _view_of((0,), 2, "f", dtype_name="float16", pointer=0x20000)
    prep0 = knl.prepare_launch({"x": x0, "y": y0}, load=False)
    assert prep0.empty is True
    knl.launch_raw(prep0)  # must not even attempt to load cuda.core

    # Duplicate key between dict and kwargs refused
    with pytest.raises(TypeError, match="duplicate arguments: x"):
        knl.prepare_launch({"x": x}, x=x, y=y, load=False)

    # Wrong-kernel PreparedLaunch refused
    other_prep = PreparedLaunch(
        kernel_name="other_kernel",
        signature=prep.signature,
        values=prep.values,
        grid=prep.grid,
        block=prep.block,
        sizes=prep.sizes,
    )
    with pytest.raises(ValueError, match="other_kernel.*host_prep"):
        knl.launch_raw(other_prep)

    # Raw values without grid/block or with wrong arity refused
    with pytest.raises(TypeError, match="requires grid and block"):
        knl.launch_raw(prep.values)
    with pytest.raises(ValueError, match="expects 3 launch values.*got 2"):
        knl.launch_raw(prep.values[:2], grid=(1, 1, 1), block=(128, 1, 1))

    # Explicit raw values launch works cleanly
    events = _install_fake_cuda_core(monkeypatch)
    knl.launch_raw(prep.values, grid=(1, 1, 1), block=(128, 1, 1), stream=0x777)
    assert len(events["launches"]) == 1
    assert events["launches"][0][0] == 0x777


def test_compiled_cuda_kernel_prepare_preloads_symbols_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[tuple[str, int]] = []
    emitted = EmittedCudaKernel(
        name="decode_gqa",
        source="",
        arch="sm_90",
        certificate=cast(Any, None),
        block_dim=(128, 1, 1),
        smem_bytes=65536,
        metadata={
            "template": "decode_fp16_gqa",
            "stage1_name": "decode_s1",
            "stage2_name": "decode_s2",
            "stage2_block_dim": (128, 1, 1),
            "head_dim": 128,
            "group_size": 4,
            "dtype": "bfloat16",
        },
    )
    ck = CompiledCudaKernel(emitted)

    def _fake_ensure_loaded(sym: str, smem: int) -> ctypes.c_void_p:
        loaded.append((sym, smem))
        return ctypes.c_void_p(1)

    monkeypatch.setattr(ck, "_ensure_loaded", _fake_ensure_loaded)
    ck.prepare()
    assert loaded == [("decode_s1", 65536), ("decode_s2", 0)]
    ck.prepare("custom_sym", smem_bytes=1024)
    assert loaded[-1] == ("custom_sym", 1024)


# }}}
